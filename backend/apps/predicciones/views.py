import json
import os
import shutil
import subprocess
import tempfile
from django.http import HttpResponse
from rest_framework import viewsets, permissions
from rest_framework.decorators import action
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from django.contrib.gis.geos import Point
from .models import (
    ModeloPredictivo,
    EjecucionModelo,
    Prediccion,
    SimulacionPropagacion,
    ResultadoPropagacion,
)
from .serializers import (
    ModeloPredictivoSerializer,
    EjecucionModeloSerializer,
    PrediccionSerializer,
    SimulacionPropagacionSerializer,
    ResultadoPropagacionSerializer,
)


class PrediccionViewSet(viewsets.ReadOnlyModelViewSet):
    """
    Consulta de predicciones de peligro de incendio (Índice FWI) para la App Móvil y Web.
    """
    queryset = Prediccion.objects.select_related('ejecucion__modelo').all()
    serializer_class = PrediccionSerializer
    permission_classes = [permissions.AllowAny]
    filterset_fields = ['nivel']

    @action(detail=False, methods=['get'])
    def actual(self, request):
        """
        Retorna la predicción de riesgo FWI más reciente para Coracora.
        Calcula o actualiza en tiempo real consumiendo Open-Meteo.
        """
        from django.utils import timezone
        refrescar = request.query_params.get('refresco') in ['1', 'true', 'True']
        pred = Prediccion.objects.filter(
            ejecucion__modelo__nombre__icontains="FWI"
        ).order_by('-creada_en').first()

        ahora = timezone.now()
        # Si no existe, si se solicita refresco o si tiene más de 20 minutos de antigüedad:
        if not pred or refrescar or (ahora - pred.creada_en).total_seconds() > 1200:
            from .tasks import calcular_riesgo_fwi_task
            try:
                res = calcular_riesgo_fwi_task()
                if res.get("id_prediccion"):
                    pred = Prediccion.objects.get(id_prediccion=res["id_prediccion"])
            except Exception:
                pass

        if not pred:
            pred = Prediccion.objects.filter(
                ejecucion__modelo__nombre__icontains="FWI"
            ).order_by('-creada_en').first() or Prediccion.objects.order_by('-creada_en').first()

        if not pred:
            return Response({"mensaje": "No hay predicciones registradas."}, status=404)
        return Response(PrediccionSerializer(pred).data)

    @action(detail=False, methods=['get'])
    def riesgo_ocurrencia(self, request):
        """
        Retorna la grilla GeoJSON de probabilidad calibrada y nivel de riesgo
        de ocurrencia de incendios forestales para Parinacochas / Coracora,
        evaluada por el modelo Random Forest entrenado con NASA FIRMS y Open-Meteo.
        """
        from .ml_ocurrencia import generar_grilla_riesgo_ocurrencia
        try:
            grilla = generar_grilla_riesgo_ocurrencia()
            return Response(grilla)
        except Exception as e:
            return Response({"error": f"Error al generar grilla de riesgo: {str(e)}"}, status=500)

    @action(detail=False, methods=['post'])
    def entrenar_ocurrencia(self, request):
        """
        Dispara el re-entrenamiento del modelo de Machine Learning de riesgo de ocurrencia
        utilizando las detecciones satelitales de NASA FIRMS, meteorología de Open-Meteo
        y validación temporal estricta.
        """
        from .tasks import entrenar_y_generar_ocurrencia_task
        test_ratio = float(request.data.get('test_ratio', 0.30))
        res = entrenar_y_generar_ocurrencia_task(test_ratio=test_ratio)
        if res.get("status") == "ok":
            return Response({
                "mensaje": "Modelo ML de ocurrencia re-entrenado exitosamente.",
                "id_prediccion": res["id_prediccion"],
                "nivel_pico": res["nivel_pico"],
                "probabilidad_max": res["probabilidad_max"],
                "metricas": res["metricas"],
                "total_celdas": res["total_celdas"]
            })
        else:
            return Response({"error": res.get("error", "Error desconocido")}, status=500)

    @action(detail=False, methods=['get'])
    def reporte_calibracion_fwi(self, request):
        """
        Retorna el reporte de calibración empírica del Sistema Canadiense FWI
        para el Pajonal Altoandino (PR-AUC, ROC-AUC y Brier Score vs NASA FIRMS + SERFOR).
        """
        ruta_artefacto = os.path.join(
            os.path.dirname(__file__), "artefactos", "calibracion_fwi_altoandino.json"
        )
        if os.path.exists(ruta_artefacto):
            with open(ruta_artefacto, "r", encoding="utf-8") as f:
                return Response(json.load(f))

        from .calibrador_fwi import CalibradorFWI
        calibrador = CalibradorFWI(dias=180)
        rep = calibrador.calibrar(guardar_artefacto=True)
        return Response(rep)


class ModeloPredictivoViewSet(viewsets.ReadOnlyModelViewSet):
    """
    Catálogo de algoritmos y modelos predictivos registrados.
    """
    queryset = ModeloPredictivo.objects.all()
    serializer_class = ModeloPredictivoSerializer
    permission_classes = [permissions.AllowAny]


class SimulacionPropagacionViewSet(viewsets.ModelViewSet):
    """
    Simulaciones de propagación de incendios forestales estilo Cell2Fire (modelo elíptico andino).
    Permite solicitar nuevas simulaciones y consultar las isócronas 1h, 3h, 6h en GeoJSON.
    """
    queryset = SimulacionPropagacion.objects.select_related('modelo_motor', 'incidente').prefetch_related('resultados').all()
    serializer_class = SimulacionPropagacionSerializer
    permission_classes = [permissions.AllowAny]

    def create(self, request, *args, **kwargs):
        data = request.data

        # Soporte flexible y robusto de coordenadas: acepta 'lat', 'latitud', 'lon', 'longitud', 'lng'
        lat_val = data.get('lat') if data.get('lat') is not None else data.get('latitud')
        lon_val = data.get('lon') if data.get('lon') is not None else (data.get('longitud') if data.get('longitud') is not None else data.get('lng'))

        lat = float(lat_val) if lat_val is not None else -15.0189
        lon = float(lon_val) if lon_val is not None else -73.7806
        horizonte_horas = int(data.get('horizonte_horas', 6))

        # Modelo de propagación (CA_ELIPTICO_ANDINO_V1)
        modelo_id = data.get('modelo_motor_id') or data.get('modelo_motor')
        if modelo_id:
            try:
                modelo_motor = ModeloPredictivo.objects.get(id_modelo=modelo_id)
            except ModeloPredictivo.DoesNotExist:
                modelo_motor = None
        else:
            modelo_motor = None

        if not modelo_motor:
            modelo_motor, _ = ModeloPredictivo.objects.get_or_create(
                nombre="CA_ELIPTICO_ANDINO_V1",
                version="1.0.0",
                defaults={
                    "algoritmo": "Cellular Automata Eliptico Andino con Corrección FWI y DEM",
                    "descripcion": "Propagación celular elíptica en UTM 18S con balance Rothermel, viento vectorial y aceleración por pendiente andina.",
                    "estado": ModeloPredictivo.EstadoModelo.VALIDADO,
                    "metricas_validacion": {"resolucion": "30m", "zona": "Parinacochas"}
                }
            )

        incidente_id = data.get('incidente')
        parametros = data.get('parametros_entrada', {})
        for param_key in ['viento_kmh', 'dir_viento_grados', 'ffmc', 'dem_path', 'ruta_dem', 'combustible_path', 'ruta_combustible', 'grid_size', 'alfa_r0', 'alfa_viento', 'alfa_pendiente', 'ensamble_viento']:
            if param_key in data and param_key not in parametros:
                parametros[param_key] = data[param_key]

        # Guardar latitud y longitud explícitas en los metadatos de entrada
        parametros['latitud_ignicion'] = lat
        parametros['longitud_ignicion'] = lon

        punto = Point(lon, lat, srid=4326)

        simulacion = SimulacionPropagacion.objects.create(
            incidente_id=incidente_id,
            modelo_motor=modelo_motor,
            punto_ignicion=punto,
            horizonte_horas=horizonte_horas,
            estado=SimulacionPropagacion.EstadoSimulacion.PENDIENTE,
            parametros_entrada=parametros,
            requiere_revision_humana=True,
            nivel_incertidumbre="CALIBRADO_LOFO_ALTOANDINO",
        )

        # Disparar tarea asíncrona de Celery
        from .tasks import ejecutar_simulacion_propagacion_task
        ejecutar_simulacion_propagacion_task.delay(simulacion.id_simulacion)

        # Refrescar desde BD
        simulacion.refresh_from_db()
        serializer = self.get_serializer(simulacion)
        return Response(serializer.data, status=201)

    @action(detail=True, methods=['get'])
    def geojson(self, request, pk=None):
        """
        Retorna las isócronas de propagación (1h, 3h, 6h) como un FeatureCollection GeoJSON
        listo para ser renderizado en capas Leaflet en el Centro de Mando Web.
        """
        simulacion = self.get_object()
        resultados = simulacion.resultados.all().order_by('hora_paso')

        colores = {
            1: "#FBBF24",  # Amarillo 1h
            3: "#F97316",  # Naranja 3h
            6: "#EF4444",  # Rojo 6h
        }

        features = []
        for r in resultados:
            if not r.perimetro:
                continue
            geom_json = json.loads(r.perimetro.geojson)
            color = colores.get(r.hora_paso, "#B91C1C")
            features.append({
                "type": "Feature",
                "id": r.id_resultado,
                "geometry": geom_json,
                "properties": {
                    "hora_paso": r.hora_paso,
                    "area_hectareas": r.area_hectareas,
                    "etiqueta": f"Isócrona +{r.hora_paso}h ({r.area_hectareas:.1f} ha)",
                    "velocidad_max_m_min": r.metadatos.get("velocidad_maxima_m_min"),
                    "celdas_quemadas": r.metadatos.get("celdas_quemadas"),
                    "color": color,
                    "fillColor": color,
                    "fillOpacity": 0.35,
                    "weight": 2,
                }
            })

        fc = {
            "type": "FeatureCollection",
            "simulacion_id": simulacion.id_simulacion,
            "estado": simulacion.estado,
            "punto_ignicion": json.loads(simulacion.punto_ignicion.geojson) if simulacion.punto_ignicion else None,
            "requiere_revision_humana": simulacion.requiere_revision_humana,
            "features": features
        }
        return Response(fc)

    @action(detail=True, methods=['get'])
    def terreno_3d(self, request, pk=None):
        """
        Retorna la malla topográfica 3D real (Copernicus DEM 30m), clasificación de
        combustibles/cortafuegos (vías, ríos, bofedales), matriz continua de tiempos de
        arribo del fuego (minutos) y viviendas rurales para visualización WebGL/Three.js.
        """
        simulacion = self.get_object()
        try:
            mesh_size = int(request.query_params.get('mesh_size', 160))
        except (TypeError, ValueError):
            mesh_size = 160

        from .services import generar_terreno_3d_simulacion
        try:
            datos_3d = generar_terreno_3d_simulacion(simulacion, mesh_size=mesh_size)
            return Response(datos_3d)
        except Exception as exc:
            return Response(
                {"error": f"Error al generar malla topográfica 3D: {str(exc)}"},
                status=500,
            )

    @action(detail=False, methods=['post'], parser_classes=[MultiPartParser, FormParser])
    def convertir_video_mp4(self, request):
        """
        Transcodifica un clip grabado desde WebGL MediaRecorder (WebM o fMP4)
        a un archivo MP4 H.264 (yuv420p, +faststart, dimensiones pares) 100% compatible
        con WhatsApp, iOS, Android y PowerPoint.
        """
        archivo = request.FILES.get('video')
        if not archivo:
            return Response({"error": "No se recibió el archivo de video."}, status=400)

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return Response({"error": "ffmpeg no está instalado en el servidor."}, status=503)

        in_path = None
        out_path = None
        try:
            ext = os.path.splitext(archivo.name or '')[1] or '.webm'
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f_in:
                for chunk in archivo.chunks():
                    f_in.write(chunk)
                in_path = f_in.name

            out_path = in_path + ".whatsapp.mp4"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i", in_path,
                "-c:v", "libx264",
                "-profile:v", "main",
                "-level", "4.0",
                "-pix_fmt", "yuv420p",
                "-r", "30",
                "-crf", "21",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-movflags", "+faststart",
                "-an",
                out_path,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0 or not os.path.exists(out_path):
                return Response(
                    {"error": f"Error al convertir video con ffmpeg: {proc.stderr[-300:]}"},
                    status=500,
                )

            with open(out_path, "rb") as f_out:
                mp4_bytes = f_out.read()

            resp = HttpResponse(mp4_bytes, content_type="video/mp4")
            resp["Content-Disposition"] = 'attachment; filename="willai-simulacion-3d.mp4"'
            return resp
        except Exception as exc:
            return Response({"error": f"Error en transcodificación MP4: {str(exc)}"}, status=500)
        finally:
            for p in (in_path, out_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    @action(detail=False, methods=['get'])
    def reporte_validacion_dnbr(self, request):
        """
        Retorna el reporte de validación empírica frente a verdad terreno
        (Sentinel-2 dNBR e IoU) sobre los incendios históricos FIRMS.
        """
        ruta_artefacto = os.path.join(
            os.path.dirname(__file__), "artefactos", "validacion_dnbr_iou.json"
        )
        if os.path.exists(ruta_artefacto):
            with open(ruta_artefacto, "r", encoding="utf-8") as f:
                reporte = json.load(f)
            return Response(reporte)

        from .validador_dnbr import ValidadorVerdadTerrenoDNBR
        validador = ValidadorVerdadTerrenoDNBR()
        reporte = validador.evaluar_todos(guardar_artefacto=True)
        return Response(reporte)

    @action(detail=False, methods=['get'])
    def reporte_calibracion_lofo(self, request):
        """
        Retorna el reporte de calibración física Leave-One-Fire-Out (LOFO) y validación cruzada 3-Fold.
        """
        ruta_3fold = os.path.join(
            os.path.dirname(__file__), "artefactos", "calibracion_lofo_3fold.json"
        )
        if os.path.exists(ruta_3fold):
            with open(ruta_3fold, "r", encoding="utf-8") as f:
                return Response(json.load(f))

        ruta_artefacto = os.path.join(
            os.path.dirname(__file__), "artefactos", "calibracion_lofo_iou.json"
        )
        if os.path.exists(ruta_artefacto):
            with open(ruta_artefacto, "r", encoding="utf-8") as f:
                return Response(json.load(f))

        from .calibrador_lofo import CalibradorLOFO
        calibrador = CalibradorLOFO()
        rep = calibrador.calibrar_3fold_cv()
        return Response(rep)

    @action(detail=False, methods=['get'])
    def reporte_calibracion_fwi(self, request):
        """
        Retorna el reporte de calibración empírica del Sistema Canadiense FWI
        para el Pajonal Altoandino (PR-AUC, ROC-AUC y Brier Score vs NASA FIRMS + SERFOR).
        """
        ruta_artefacto = os.path.join(
            os.path.dirname(__file__), "artefactos", "calibracion_fwi_altoandino.json"
        )
        if os.path.exists(ruta_artefacto):
            with open(ruta_artefacto, "r", encoding="utf-8") as f:
                return Response(json.load(f))

        from .calibrador_fwi import CalibradorFWI
        calibrador = CalibradorFWI(dias=180)
        rep = calibrador.calibrar(guardar_artefacto=True)
        return Response(rep)


class HuaycoViewSet(viewsets.ViewSet):
    """
    Simulador físico de Huaycos (Flujos de Detritos / Post-Incendio) en quebradas
    de Coracora y Parinacochas sobre Copernicus DEM 30m + Open-Meteo + NASA FIRMS.
    """
    permission_classes = [permissions.AllowAny]

    QUEBRADAS_PRESET = [
        {
            "id": "santa_barbara_coracora",
            "nombre": "Quebrada Santa Bárbara — Coracora (ANA Crítica)",
            "lat": -15.0164,
            "lon": -73.7760,
            "descripcion": "Punto crítico oficial ANA recurrente (2019–2024) en sector Ccochapata / Coracora.",
        },
        {
            "id": "coracora_norte",
            "nombre": "Quebrada Coracora Norte (Ladera Alta)",
            "lat": -15.0045,
            "lon": -73.7765,
            "descripcion": "Cabecera empinada con drenaje directo hacia zona urbana norte de Coracora.",
        },
        {
            "id": "chavina_deslizamiento",
            "nombre": "Quebrada Chaviña (Histórico ANA 2022)",
            "lat": -14.9795,
            "lon": -73.8374,
            "descripcion": "Zona de deslizamientos por lluvias intensas registrados por ANA en marzo 2022.",
        },
        {
            "id": "chumpi_ladera",
            "nombre": "Quebrada Chumpi — Acceso Vial",
            "lat": -15.1120,
            "lon": -73.7580,
            "descripcion": "Pendiente pronunciada con cruce sobre red vial departamental.",
        },
    ]

    _CACHE_ANA = {"ts": 0.0, "data": None}

    @action(detail=False, methods=['get'])
    def quebradas_criticas(self, request):
        return Response({"quebradas": self.QUEBRADAS_PRESET})

    @action(detail=False, methods=['get'])
    def historico_ana(self, request):
        """
        Consulta en vivo (con caché de 15 min) los servicios geoespaciales oficiales de la
        Autoridad Nacional del Agua (ANA - SNIRH) para Parinacochas y su entorno:
        1. Puntos Críticos de Quebradas / Ríos (FeatureServer/125).
        2. Eventos Históricos de Emergencias Hídricas: Huaycos y Deslizamientos (FeatureServer/107).
        """
        import time
        import urllib.request

        ahora = time.time()
        refrescar = request.query_params.get('refresco') in ['1', 'true', 'True']
        if not refrescar and self._CACHE_ANA["data"] and (ahora - self._CACHE_ANA["ts"]) < 900:
            return Response(self._CACHE_ANA["data"])

        bbox = "-74.30,-15.65,-72.85,-14.50"
        url_pc = (
            "https://geosnirh.ana.gob.pe/server/rest/services/P%C3%BAblico/PuntosCriticos/FeatureServer/125/query"
            f"?where=1%3D1&geometry={bbox}&geometryType=esriGeometryEnvelope&inSR=4326"
            "&spatialRel=esriSpatialRelIntersects&outFields=*&outSR=4326&f=json"
        )
        url_ev = (
            "https://geosnirh.ana.gob.pe/server/rest/services/P%C3%BAblico/EventosEmergenciasHidricas/FeatureServer/107/query"
            f"?where=1%3D1&geometry={bbox}&geometryType=esriGeometryEnvelope&inSR=4326"
            "&spatialRel=esriSpatialRelIntersects&outFields=*&outSR=4326&f=json"
        )

        # Cobertura del DEM local Copernicus 30m de Coracora
        dem_w, dem_s, dem_e, dem_n = -74.0021, -15.2526, -73.5469, -14.7976
        peligro_rank = {"Muy Alto": 4, "Alto": 3, "Medio": 2, "Bajo": 1}

        puntos_agrupados = {}
        try:
            req_pc = urllib.request.Request(url_pc, headers={"User-Agent": "WillAI-Parinacochas/1.0"})
            raw_pc = json.loads(urllib.request.urlopen(req_pc, timeout=12).read().decode("utf-8"))
            for feat in raw_pc.get("features", []):
                a = feat.get("attributes") or {}
                g = feat.get("geometry") or {}
                lat = g.get("y")
                lon = g.get("x")
                if lat is None or lon is None:
                    continue

                prov = (a.get("Provincia") or "").strip()
                dist = (a.get("Distrito") or "").strip()
                tipo = (a.get("Tipo") or "Quebrada").strip()
                nombre_rio = (a.get("Rio_QDA") or "Quebrada sin nombre").strip()
                nombre_rio = nombre_rio.replace("Qda.", "").replace("QDA.", "").strip()
                sector = (a.get("Sector") or dist or "Sector Rural").strip()
                peligro = (a.get("Peligro") or "Sin Especificar").strip()
                periodo = a.get("Periodo")
                enlace = (a.get("Enlace") or "").strip()
                actividad = (a.get("ACTIVIDAD") or "").strip()

                es_parinacochas = "parinacochas" in prov.lower()
                # Agrupar registros multi-año de la misma quebrada/sector para evitar pines encimados
                clave = f"{nombre_rio.lower()}|{dist.lower()}|{round(float(lat), 2)}|{round(float(lon), 2)}"
                if clave not in puntos_agrupados:
                    puntos_agrupados[clave] = {
                        "id": f"ANA-PC-{a.get('OBJECTID')}",
                        "tipo": tipo,
                        "nombre": f"{tipo} {nombre_rio}" if not nombre_rio.lower().startswith(tipo.lower()) else nombre_rio,
                        "provincia": prov or "Parinacochas",
                        "distrito": dist or "Coracora",
                        "sector": sector,
                        "cuenca": (a.get("Nombre_UH5") or "Cuenca Andina").strip(),
                        "peligro": peligro,
                        "periodos": [int(periodo)] if periodo else [],
                        "recurrencia": 1,
                        "actividad": actividad,
                        "viviendas_referencia": int(a.get("Viviendas") or 0),
                        "familias_referencia": int(a.get("Familias") or 0),
                        "enlace_ficha_pdf": enlace,
                        "lat": round(float(lat), 6),
                        "lon": round(float(lon), 6),
                        "es_parinacochas": es_parinacochas,
                        "dentro_dem_3d": (dem_w <= float(lon) <= dem_e) and (dem_s <= float(lat) <= dem_n),
                    }
                else:
                    entry = puntos_agrupados[clave]
                    entry["recurrencia"] += 1
                    if periodo and int(periodo) not in entry["periodos"]:
                        entry["periodos"].append(int(periodo))
                    if peligro_rank.get(peligro, 0) > peligro_rank.get(entry["peligro"], 0):
                        entry["peligro"] = peligro
                    if enlace and (not entry["enlace_ficha_pdf"] or (periodo and int(periodo) >= max(entry["periodos"]))):
                        entry["enlace_ficha_pdf"] = enlace
                    if actividad and len(actividad) > len(entry["actividad"]):
                        entry["actividad"] = actividad
        except Exception:
            pass

        puntos_criticos = list(puntos_agrupados.values())
        for pc in puntos_criticos:
            pc["periodos"].sort()
        puntos_criticos.sort(
            key=lambda x: (
                not x["es_parinacochas"],
                not x["dentro_dem_3d"],
                -peligro_rank.get(x["peligro"], 0),
                -x["recurrencia"],
            )
        )

        eventos_historicos = []
        try:
            req_ev = urllib.request.Request(url_ev, headers={"User-Agent": "WillAI-Parinacochas/1.0"})
            raw_ev = json.loads(urllib.request.urlopen(req_ev, timeout=12).read().decode("utf-8"))
            for feat in raw_ev.get("features", []):
                a = feat.get("attributes") or {}
                g = feat.get("geometry") or {}
                lat = g.get("y")
                lon = g.get("x")
                if lat is None or lon is None:
                    continue
                tipo_ev = (a.get("TipoEvento") or "").strip()
                # Excluir heladas/descensos de temperatura: conservar solo huaycos, deslizamientos, inundaciones y lluvias
                if "temperatura" in tipo_ev.lower() or "helada" in (a.get("Evento") or "").lower():
                    continue
                eventos_historicos.append({
                    "id": f"ANA-EV-{a.get('ID_EEH') or a.get('OBJECTID')}",
                    "tipo_evento": tipo_ev or "Flujo / Huayco",
                    "fecha_hora": (a.get("FechaHora") or "").strip(),
                    "evento": (a.get("Evento") or "").strip(),
                    "afectacion": (a.get("Afectacion") or "").strip(),
                    "unidad_hidrografica": (a.get("unidad_hidrografica") or "").strip(),
                    "lat": round(float(lat), 6),
                    "lon": round(float(lon), 6),
                    "dentro_dem_3d": (dem_w <= float(lon) <= dem_e) and (dem_s <= float(lat) <= dem_n),
                })
        except Exception:
            pass

        payload = {
            "fuente": "ANA Perú — SNIRH (Puntos Críticos + Emergencias Hídricas Oficiales)",
            "total_puntos_criticos": len(puntos_criticos),
            "total_parinacochas": sum(1 for p in puntos_criticos if p["es_parinacochas"]),
            "total_eventos_historicos": len(eventos_historicos),
            "puntos_criticos": puntos_criticos,
            "eventos_historicos": eventos_historicos,
        }
        self._CACHE_ANA["ts"] = ahora
        self._CACHE_ANA["data"] = payload
        return Response(payload)

    @action(detail=False, methods=['post'])
    def simular(self, request):
        from datetime import timedelta
        from django.utils import timezone
        from .motor_huaycos import SimuladorHuaycoAndino

        data = request.data or {}
        lat = float(data.get('lat', -15.0045))
        lon = float(data.get('lon', -73.7765))
        lluvia_mm_h = float(data.get('lluvia_mm_h', 40.0))
        lluvia_previa_72h_mm = float(data.get('lluvia_previa_72h_mm', 60.0))
        horizonte_min = int(data.get('horizonte_min', 60))
        mesh_size = int(data.get('mesh_size', 160))
        usar_post_incendio = bool(data.get('usar_post_incendio', True))

        focos_cercanos = 0
        factor_post_incendio = 1.0

        if usar_post_incendio:
            try:
                from apps.firms.models import DeteccionSatelital
                hace_180d = timezone.now() - timedelta(days=180)
                delta_deg = 0.04  # ~4.4 km alrededor de la cabecera
                focos_cercanos = DeteccionSatelital.objects.filter(
                    fecha_observacion__gte=hace_180d,
                    latitud__gte=lat - delta_deg,
                    latitud__lte=lat + delta_deg,
                    longitud__gte=lon - delta_deg,
                    longitud__lte=lon + delta_deg,
                ).count()
                if focos_cercanos > 0:
                    factor_post_incendio = min(1.65, 1.15 + 0.04 * min(focos_cercanos, 12))
                else:
                    # Permite también override manual o suelo semi-degradado
                    factor_post_incendio = float(data.get('factor_post_incendio', 1.15))
            except Exception:
                factor_post_incendio = float(data.get('factor_post_incendio', 1.15))

        if 'factor_post_incendio' in data and data.get('factor_post_incendio') is not None:
            try:
                override_f = float(data.get('factor_post_incendio'))
                if override_f >= 1.0:
                    factor_post_incendio = override_f
            except (TypeError, ValueError):
                pass

        try:
            sim = SimuladorHuaycoAndino(
                lat=lat,
                lon=lon,
                lluvia_mm_h=lluvia_mm_h,
                lluvia_previa_72h_mm=lluvia_previa_72h_mm,
                horizonte_min=horizonte_min,
                factor_post_incendio=factor_post_incendio,
            )
            resultado = sim.simular_completo(
                mesh_size=mesh_size,
                focos_firms_cercanos=focos_cercanos,
            )
            return Response(resultado)
        except Exception as exc:
            return Response(
                {"error": f"Error al ejecutar simulación de huayco: {str(exc)}"},
                status=500,
            )



