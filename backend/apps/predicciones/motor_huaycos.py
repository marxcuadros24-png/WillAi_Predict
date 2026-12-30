"""
Motor de Simulación Física de Huaycos (Flujos de Detritos / Post-Incendio) para los Andes.
SimuladorHuaycoAndino:
- Relleno hidrológico de depresiones (Priority-Flood) sobre Copernicus DEM GLO-30 (30m).
- Propagación gravitacional multi-flujo (MFD) con modelo de movilidad tipo Voellmy-Salm.
- Acoplamiento científico post-incendio: suelo quemado/hidrofóbico (NASA FIRMS / Sentinel-2)
  incrementa escorrentía, arrastre de sedimentos y alcance del flujo de lodo.
- Salida dual en una sola corrida:
  1. GeoJSON 2D de zonas de amenaza por profundidad (Crítica, Alta, Moderada) para Leaflet.
  2. Malla topográfica 3D focalizada (160x160 bicúbica) con tiempos de arribo, profundidad del lodo,
     vectores 3D de vías/ríos y viviendas rurales expuestas para Three.js WebGL.
"""
import heapq
import json
import math
import os
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import rasterio.features
from affine import Affine
from rasterio.warp import transform, transform_geom
import shapely
from shapely.geometry import shape, box
from shapely.ops import unary_union


class SimuladorHuaycoAndino:
    """
    Simulador físico de flujos de detritos (huaycos) en quebradas altoandinas.
    """

    def __init__(
        self,
        lat: float = -15.0085,
        lon: float = -73.7745,
        lluvia_mm_h: float = 38.0,
        lluvia_previa_72h_mm: float = 55.0,
        horizonte_min: int = 60,
        factor_post_incendio: float = 1.0,
        resolucion_m: float = 30.0,
        grid_size: int = 240,
        dem_path: Optional[str] = None,
        combustible_path: Optional[str] = None,
    ):
        self.lat = float(lat)
        self.lon = float(lon)
        self.lluvia_mm_h = max(0.0, min(120.0, float(lluvia_mm_h)))
        self.lluvia_previa_72h_mm = max(0.0, min(250.0, float(lluvia_previa_72h_mm)))
        self.horizonte_min = max(10, min(180, int(horizonte_min)))
        self.factor_post_incendio = max(1.0, min(1.8, float(factor_post_incendio)))
        self.resolucion_m = float(resolucion_m)
        self.grid_size = int(grid_size)

        # Proyectar cabecera de quebrada a UTM 18S (EPSG:32718)
        xs, ys = transform('EPSG:4326', 'EPSG:32718', [self.lon], [self.lat])
        self.x0 = xs[0]
        self.y0 = ys[0]

        self.r0 = self.grid_size // 2
        self.c0 = self.grid_size // 2

        self.x_min = self.x0 - self.c0 * self.resolucion_m
        self.y_max = self.y0 + self.r0 * self.resolucion_m
        self.affine_transform = Affine.translation(self.x_min, self.y_max) * Affine.scale(
            self.resolucion_m, -self.resolucion_m
        )

        self.dem = self._cargar_dem(dem_path)
        self.cobertura_r0 = self._cargar_cobertura(combustible_path)
        self._vias_geoms_utm: List[Tuple[Any, str, str]] = []
        self._rios_geoms_utm: List[Tuple[Any, str, str]] = []
        self._cargar_vectores_contexto()

    def _resolver_ruta(self, rel_paths: List[str]) -> Optional[str]:
        base_dirs = [""]
        try:
            from django.conf import settings as dj_settings
            if getattr(dj_settings, "BASE_DIR", None):
                base_dirs.append(str(dj_settings.BASE_DIR))
                base_dirs.append(str(dj_settings.BASE_DIR.parent))
        except Exception:
            pass

        for bd in base_dirs:
            for rp in rel_paths:
                cand = os.path.join(bd, rp) if bd else rp
                if os.path.exists(cand):
                    return cand
        return None

    def _cargar_dem(self, dem_path: Optional[str]) -> np.ndarray:
        path_real = dem_path if (dem_path and os.path.exists(dem_path)) else self._resolver_ruta([
            "data/coracora_dem_utm18s.tif",
            "../data/coracora_dem_utm18s.tif",
        ])
        if path_real:
            try:
                import rasterio
                import rasterio.windows
                with rasterio.open(path_real) as src:
                    py, px = src.index(self.x0, self.y0)
                    half = self.grid_size // 2
                    window = rasterio.windows.Window(px - half, py - half, self.grid_size, self.grid_size)
                    data = src.read(1, window=window, boundless=True, fill_value=3250.0)
                    if data.shape == (self.grid_size, self.grid_size):
                        return data.astype(np.float32)
            except Exception:
                pass

        # Fallback sintético inclinado (quebrada en V) si faltase el archivo DEM en un entorno aislado
        rr, cc = np.mgrid[0:self.grid_size, 0:self.grid_size]
        slope_ns = (self.grid_size - rr) * 3.2
        canyon = np.abs(cc - self.c0) * 1.4
        return (3100.0 + slope_ns + canyon).astype(np.float32)

    def _cargar_cobertura(self, comb_path: Optional[str]) -> np.ndarray:
        path_real = comb_path if (comb_path and os.path.exists(comb_path)) else self._resolver_ruta([
            "data/coracora_combustible_utm18s.tif",
            "../data/coracora_combustible_utm18s.tif",
        ])
        if path_real:
            try:
                import rasterio
                import rasterio.windows
                with rasterio.open(path_real) as src:
                    py, px = src.index(self.x0, self.y0)
                    half = self.grid_size // 2
                    window = rasterio.windows.Window(px - half, py - half, self.grid_size, self.grid_size)
                    data = src.read(1, window=window, boundless=True, fill_value=0.65)
                    if data.shape == (self.grid_size, self.grid_size):
                        return data.astype(np.float32)
            except Exception:
                pass
        return np.full((self.grid_size, self.grid_size), 0.65, dtype=np.float32)

    def _cargar_vectores_contexto(self):
        try:
            x_max = self.x_min + self.grid_size * self.resolucion_m
            y_min = self.y_max - self.grid_size * self.resolucion_m
            bbox_utm = box(self.x_min, y_min, x_max, self.y_max)
            lons_c, lats_c = transform('EPSG:32718', 'EPSG:4326', [self.x_min, x_max], [y_min, self.y_max])
            bbox_wgs = box(min(lons_c), min(lats_c), max(lons_c), max(lats_c))

            ruta_vias = self._resolver_ruta([
                "data/carreteras_parinacochas.geojson",
                "../data/carreteras_parinacochas.geojson",
                "frontend/public/data/carreteras_parinacochas.geojson",
                "../frontend/public/data/carreteras_parinacochas.geojson",
            ])
            if ruta_vias:
                with open(ruta_vias, "r", encoding="utf-8") as f:
                    for feat in json.load(f).get("features", []):
                        g_wgs = shape(feat["geometry"])
                        if not bbox_wgs.intersects(g_wgs):
                            continue
                        try:
                            g_utm = shape(transform_geom('EPSG:4326', 'EPSG:32718', feat["geometry"]))
                            if bbox_utm.intersects(g_utm):
                                props = feat.get("properties", {})
                                nombre = props.get("nombre") or props.get("codigo") or "Vía"
                                cat = props.get("categoria") or "Trocha"
                                self._vias_geoms_utm.append((g_utm, nombre, cat))
                        except Exception:
                            continue

            ruta_rios = self._resolver_ruta([
                "data/rios_parinacochas.geojson",
                "../data/rios_parinacochas.geojson",
                "frontend/public/data/rios_parinacochas.geojson",
                "../frontend/public/data/rios_parinacochas.geojson",
            ])
            if ruta_rios:
                with open(ruta_rios, "r", encoding="utf-8") as f:
                    for feat in json.load(f).get("features", []):
                        g_wgs = shape(feat["geometry"])
                        if not bbox_wgs.intersects(g_wgs):
                            continue
                        try:
                            g_utm = shape(transform_geom('EPSG:4326', 'EPSG:32718', feat["geometry"]))
                            if bbox_utm.intersects(g_utm):
                                props = feat.get("properties", {})
                                nombre = props.get("nombre") or "Quebrada"
                                tipo = props.get("tipo") or "Quebrada"
                                self._rios_geoms_utm.append((g_utm, nombre, tipo))
                        except Exception:
                            continue
        except Exception:
            pass

    @staticmethod
    def _rellenar_depresiones_dem(dem: np.ndarray) -> np.ndarray:
        """
        Relleno hidrológico ligero (Priority-Flood, Barnes 2014) para eliminar micro-pozos
        de ruido en el DEM 30m y garantizar drenaje continuo a lo largo de la quebrada.
        """
        rows, cols = dem.shape
        filled = dem.astype(np.float64).copy()
        visited = np.zeros((rows, cols), dtype=np.bool_)
        pq: List[Tuple[float, int, int]] = []

        for r in range(rows):
            for c in (0, cols - 1):
                visited[r, c] = True
                heapq.heappush(pq, (float(filled[r, c]), r, c))
        for c in range(1, cols - 1):
            for r in (0, rows - 1):
                visited[r, c] = True
                heapq.heappush(pq, (float(filled[r, c]), r, c))

        eps = 0.015
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        while pq:
            elev, r, c = heapq.heappop(pq)
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                    visited[nr, nc] = True
                    n_elev = float(filled[nr, nc])
                    if n_elev <= elev:
                        n_elev = elev + eps
                        filled[nr, nc] = n_elev
                    heapq.heappush(pq, (n_elev, nr, nc))

        return filled.astype(np.float32)

    def _evaluar_umbral_detonacion(self, dem_hidro: np.ndarray) -> Dict[str, Any]:
        """
        Evalúa el umbral hidrometeorológico y geotécnico de activación de quebrada
        (Caine 1980 + humedad antecedente Guzzetti 2008 + criterios SENAMHI ISAAC Perú).
        Si la lluvia no supera la capacidad de infiltración/umbral crítico local,
        el suelo absorbe el agua y NO se detona huayco.
        """
        rows, cols = dem_hidro.shape
        r0_w, r1_w = max(0, self.r0 - 2), min(rows, self.r0 + 3)
        c0_w, c1_w = max(0, self.c0 - 2), min(cols, self.c0 + 3)
        sub_dem = dem_hidro[r0_w:r1_w, c0_w:c1_w]
        gy, gx = np.gradient(sub_dem, self.resolucion_m)
        pendientes_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        pendiente_local_deg = float(np.percentile(pendientes_deg, 75)) if pendientes_deg.size > 0 else 15.0

        # 1. Umbral base de suelo seco en Sierra Sur del Perú (Ayacucho, tormenta 1h)
        umbral_base_seco_mm_h = 26.0

        # 2. Reducción del umbral por saturación antecedente de 72h (presión de poros)
        # 0 mm -> factor 1.00 (26 mm/h); 50 mm -> 0.69 (~18 mm/h); >=95 mm -> 0.42 (~11 mm/h)
        factor_saturacion = max(0.42, 1.0 - 0.58 * min(1.0, self.lluvia_previa_72h_mm / 95.0))

        # 3. Modulador por pendiente de la quebrada
        if pendiente_local_deg >= 22.0:
            factor_pendiente = 0.88
        elif pendiente_local_deg >= 12.0:
            factor_pendiente = 1.0
        elif pendiente_local_deg >= 6.0:
            factor_pendiente = 1.25
        else:
            factor_pendiente = 1.65

        # 4. Suelo hidrofóbico post-incendio reduce infiltración
        umbral_mm_h = (umbral_base_seco_mm_h * factor_saturacion * factor_pendiente) / self.factor_post_incendio
        umbral_mm_h = round(max(8.0, umbral_mm_h), 1)

        exceso_mm_h = self.lluvia_mm_h - umbral_mm_h
        if pendiente_local_deg < 4.0:
            activado = False
            motivo = (
                f"Terreno casi plano (pendiente {pendiente_local_deg:.1f}° < 4°): sin energía gravitacional "
                "para detonar un flujo de detritos (solo posible encharcamiento superficial)."
            )
        elif exceso_mm_h <= 0.0 or self.lluvia_mm_h < 5.0:
            activado = False
            motivo = (
                f"Sin activación de quebrada: lluvia de {self.lluvia_mm_h:.1f} mm/h "
                f"(con {self.lluvia_previa_72h_mm:.0f} mm previos en 72h) está por debajo del umbral "
                f"crítico local de {umbral_mm_h:.1f} mm/h (SENAMHI/Caine-Guzzetti). "
                "El suelo infiltra la precipitación sin generar huayco ni daños."
            )
        else:
            activado = True
            motivo = (
                f"Quebrada activada: lluvia de {self.lluvia_mm_h:.1f} mm/h supera en "
                f"+{exceso_mm_h:.1f} mm/h el umbral crítico local ({umbral_mm_h:.1f} mm/h, "
                f"pendiente {pendiente_local_deg:.1f}°)."
            )

        return {
            "activado": activado,
            "umbral_detonacion_mm_h": umbral_mm_h,
            "exceso_lluvia_mm_h": round(max(0.0, exceso_mm_h), 1),
            "pendiente_cabecera_deg": round(pendiente_local_deg, 1),
            "motivo_estado": motivo,
        }

    def _calcular_flujo_detritos(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Ejecuta el modelo gravitacional multi-flujo (MFD) con umbral físico real de detonación
        (infiltración/saturación SENAMHI + Caine/Guzzetti), atenuación por fricción basal
        y dispersión lateral en abanicos aluviales.
        Retorna (tiempo_arribo_min, profundidad_m, velocidad_m_s, info_umbral).
        """
        dem_hidro = self._rellenar_depresiones_dem(self.dem)
        rows, cols = dem_hidro.shape

        info_umbral = self._evaluar_umbral_detonacion(dem_hidro)
        if not info_umbral["activado"]:
            return (
                np.full((rows, cols), np.inf, dtype=np.float64),
                np.zeros((rows, cols), dtype=np.float64),
                np.zeros((rows, cols), dtype=np.float64),
                np.zeros((rows, cols), dtype=np.float32),
                info_umbral,
            )

        # Volumen proporcional estrictamente al EXCESO de lluvia sobre la infiltración
        exceso = info_umbral["exceso_lluvia_mm_h"]
        volumen_relativo = min(
            3.8,
            (0.16 + (exceso / 22.0)) * (1.0 + self.lluvia_previa_72h_mm / 150.0) * self.factor_post_incendio,
        )

        # Fricción basal efectiva (menor cuando hay más agua o suelo hidrofóbico post-incendio)
        pendiente_deposicion = max(0.018, 0.062 / math.sqrt(max(0.15, volumen_relativo)))

        flujo_masa = np.zeros((rows, cols), dtype=np.float64)
        tiempo_arribo_min = np.full((rows, cols), np.inf, dtype=np.float64)
        velocidad_m_s = np.zeros((rows, cols), dtype=np.float64)

        # Sembrar cabecera de quebrada (celda central + vecindad inmediata más alta/canal)
        semillas = [(self.r0, self.c0, 1.0)]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = self.r0 + dr, self.c0 + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    semillas.append((nr, nc, 0.35))

        masa_base = 140.0 * volumen_relativo
        # Cola ordenada por elevación descendente (barrido topológico hidrológico)
        pq: List[Tuple[float, int, int]] = []
        enqueued = np.zeros((rows, cols), dtype=np.bool_)

        for sr, sc, peso in semillas:
            flujo_masa[sr, sc] += masa_base * peso
            tiempo_arribo_min[sr, sc] = 0.0
            velocidad_m_s[sr, sc] = 3.5 * math.sqrt(volumen_relativo)
            if not enqueued[sr, sc]:
                enqueued[sr, sc] = True
                heapq.heappush(pq, (-float(dem_hidro[sr, sc]), sr, sc))

        vecinos = [
            (-1, 0, self.resolucion_m),
            (1, 0, self.resolucion_m),
            (0, -1, self.resolucion_m),
            (0, 1, self.resolucion_m),
            (-1, -1, self.resolucion_m * 1.41421356),
            (-1, 1, self.resolucion_m * 1.41421356),
            (1, -1, self.resolucion_m * 1.41421356),
            (1, 1, self.resolucion_m * 1.41421356),
        ]

        umbral_masa_min = 3.8

        while pq:
            neg_elev, r, c = heapq.heappop(pq)
            elev_curr = -neg_elev
            masa_curr = flujo_masa[r, c]
            t_curr = tiempo_arribo_min[r, c]

            if masa_curr < umbral_masa_min or t_curr > self.horizonte_min:
                continue

            # Altura de ola de lodo local permite ligero desborde lateral en el cauce
            h_local = min(4.2, 0.22 * math.sqrt(masa_curr))
            superficie_flujo = elev_curr + h_local * 0.65

            salidas = []
            suma_pesos = 0.0
            max_tan = 0.0

            for dr, dc, dist_m in vecinos:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    elev_n = float(dem_hidro[nr, nc])
                    if elev_n < elev_curr:
                        dz = elev_curr - elev_n
                        tan_s = dz / dist_m
                        # Exponente MFD 1.55: concentra el huayco en el cañón pero abre abanico en zonas planas
                        w = (tan_s ** 1.55) + 0.002
                        salidas.append((nr, nc, dist_m, tan_s, w))
                        suma_pesos += w
                        if tan_s > max_tan:
                            max_tan = tan_s
                    elif elev_n < superficie_flujo and masa_curr > 28.0:
                        # Desborde lateral leve en curvas o gargantas estrechas
                        dz_lat = superficie_flujo - elev_n
                        tan_lat = dz_lat / dist_m
                        w = (tan_lat ** 2.0) * 0.14
                        if w > 0.0005:
                            salidas.append((nr, nc, dist_m, max(0.015, tan_lat), w))
                            suma_pesos += w

            if not salidas or suma_pesos <= 0.0:
                continue

            # Erosión en laderas empinadas / deposición en zonas planas
            # Si la pendiente supera la de deposición, el huayco mantiene o arrastra sedimentos
            if max_tan >= 0.18:
                retencion = min(1.015, 0.985 + 0.018 * self.factor_post_incendio)
            elif max_tan >= pendiente_deposicion:
                retencion = 0.965
            else:
                # Zona de abanico aluvial: deposita material y se frena progresivamente
                retencion = 0.78 + 0.16 * (max_tan / max(0.001, pendiente_deposicion))

            masa_transmitida = masa_curr * retencion

            for nr, nc, dist_m, tan_s, w in salidas:
                frac = w / suma_pesos
                aporte = masa_transmitida * frac
                if aporte < 0.85:
                    continue

                # Velocidad tipo Voellmy-Salm (m/s)
                sin_theta = tan_s / math.sqrt(1.0 + tan_s * tan_s)
                vel = 6.8 * math.sqrt(max(0.012, h_local * sin_theta)) * (0.85 + 0.15 * self.factor_post_incendio)
                vel = max(0.45, min(13.5, vel))

                dt_min = (dist_m / vel) / 60.0
                t_llegada = t_curr + dt_min

                if t_llegada <= self.horizonte_min:
                    flujo_masa[nr, nc] += aporte
                    if t_llegada < tiempo_arribo_min[nr, nc]:
                        tiempo_arribo_min[nr, nc] = t_llegada
                    if vel > velocidad_m_s[nr, nc]:
                        velocidad_m_s[nr, nc] = vel

                    if not enqueued[nr, nc]:
                        enqueued[nr, nc] = True
                        heapq.heappush(pq, (-float(dem_hidro[nr, nc]), nr, nc))

        # Convertir masa acumulada en profundidad física estimada del flujo de lodo (metros)
        profundidad_m = np.where(
            (flujo_masa >= umbral_masa_min) & np.isfinite(tiempo_arribo_min),
            np.clip(0.18 * np.sqrt(flujo_masa), 0.15, 4.5),
            0.0,
        )
        tiempo_arribo_min = np.where(profundidad_m >= 0.15, tiempo_arribo_min, np.inf)

        # Calcular deformación real del terreno (delta_terreno_m):
        # - Negativo (< 0): desprendimiento / socavación en cabecera y gargantas empinadas
        # - Positivo (> 0): deposición / acumulación de lodo en zonas planas / abanico aluvial
        gy_all, gx_all = np.gradient(dem_hidro, self.resolucion_m)
        slope_deg = np.degrees(np.arctan(np.hypot(gx_all, gy_all)))
        rr_idx, cc_idx = np.indices((rows, cols))
        dist_cabecera_m = np.hypot((rr_idx - self.r0) * self.resolucion_m, (cc_idx - self.c0) * self.resolucion_m)

        delta_terreno_m = np.zeros((rows, cols), dtype=np.float32)
        active = profundidad_m >= 0.15
        if np.any(active):
            # Zona de arranque / cabecera (desprendimiento profundo de suelo y rocas)
            en_cabecera = active & (dist_cabecera_m <= 210.0)
            peso_cabecera = np.clip(1.0 - (dist_cabecera_m / 240.0), 0.0, 1.0)
            desp_cabecera = -np.clip(profundidad_m * (0.95 + 0.45 * peso_cabecera), 0.4, 4.5)

            # Garganta empinada (> 13°): socavación del cauce (la tierra se hunde al ser arrastrada)
            en_socavacion = active & (~en_cabecera) & (slope_deg >= 13.0)
            factor_pend = np.clip((slope_deg - 11.0) / 18.0, 0.25, 1.15)
            desp_garganta = -np.clip(profundidad_m * 0.72 * factor_pend, 0.25, 3.6)

            # Zona de transición / deposición en abanico aluvial (< 13°): el material se acumula
            en_deposicion = active & (~en_cabecera) & (slope_deg < 13.0)
            deposito = np.clip(profundidad_m * 0.58 * np.clip(1.0 - slope_deg / 16.0, 0.2, 1.0), 0.15, 2.8)

            delta_terreno_m = np.where(en_cabecera, desp_cabecera, delta_terreno_m)
            delta_terreno_m = np.where(en_socavacion, desp_garganta, delta_terreno_m)
            delta_terreno_m = np.where(en_deposicion, deposito, delta_terreno_m)

        return tiempo_arribo_min, profundidad_m, velocidad_m_s, delta_terreno_m, info_umbral

    def _vectorizar_mascara_wgs84(self, mask: np.ndarray) -> Tuple[Optional[dict], float, Optional[Any]]:
        if int(np.sum(mask)) == 0:
            return None, 0.0, None

        polys = []
        for geom, _val in rasterio.features.shapes(
            mask.astype(np.uint8), mask=(mask == 1), transform=self.affine_transform
        ):
            s = shape(geom)
            if s.is_valid and not s.is_empty:
                polys.append(s)

        if not polys:
            return None, 0.0, None

        union_utm = unary_union(polys)
        if not union_utm.is_valid:
            union_utm = union_utm.buffer(0)

        area_m2 = float(union_utm.area)

        def to_wgs(coords):
            lons, lats = transform('EPSG:32718', 'EPSG:4326', coords[:, 0], coords[:, 1])
            return np.column_stack([lons, lats])

        geom_wgs = shapely.transform(union_utm, to_wgs)
        return shapely.geometry.mapping(geom_wgs), area_m2, union_utm

    def simular_completo(
        self,
        mesh_size: int = 160,
        focos_firms_cercanos: int = 0,
    ) -> Dict[str, Any]:
        """
        Ejecuta la simulación completa de huayco y retorna:
        - geojson: zonas de amenaza 2D por profundidad (Crítica, Alta, Moderada)
        - resumen: métricas físicas, carreteras cortadas y viviendas expuestas
        - terreno_3d: malla 3D focalizada estrictamente a la quebrada afectada
        """
        tiempo_arribo, profundidad_m, velocidad_m_s, delta_terreno_m, info_umbral = self._calcular_flujo_detritos()

        # 1. Zonas 2D por nivel de profundidad del lodo
        zonas_def = [
            ("moderado", "Abanico / Inundación Moderada (0.15–0.6m)", (profundidad_m >= 0.15), "#d97706", 0.34),
            ("alto", "Flujo Activo de Detritos (0.6–1.5m)", (profundidad_m >= 0.60), "#c2410c", 0.50),
            ("critico", "Cauce Principal / Impacto Crítico (>1.5m)", (profundidad_m >= 1.50), "#7c2d12", 0.68),
        ]

        features_2d = []
        union_total_utm = None
        area_total_m2 = 0.0

        for codigo, etiqueta, mask_z, color_hex, opacidad in zonas_def:
            geom_wgs, area_m2, poly_utm = self._vectorizar_mascara_wgs84(mask_z)
            if geom_wgs is None:
                continue
            if codigo == "moderado":
                union_total_utm = poly_utm
                area_total_m2 = area_m2
            features_2d.append({
                "type": "Feature",
                "properties": {
                    "nivel": codigo,
                    "etiqueta": etiqueta,
                    "area_m2": round(area_m2, 1),
                    "area_ha": round(area_m2 / 10000.0, 2),
                    "color": color_hex,
                    "fillOpacity": opacidad,
                },
                "geometry": geom_wgs,
            })

        # 2. Calcular distancia recorrida, velocidad y profundidad máximas
        afectada_mask = profundidad_m >= 0.15
        distancia_max_m = 0.0
        vel_max = 0.0
        prof_max = 0.0
        if np.any(afectada_mask):
            rr_a, cc_a = np.where(afectada_mask)
            dists = np.hypot((rr_a - self.r0) * self.resolucion_m, (cc_a - self.c0) * self.resolucion_m)
            distancia_max_m = float(np.max(dists))
            vel_max = float(np.max(velocidad_m_s[afectada_mask]))
            prof_max = float(np.max(profundidad_m[afectada_mask]))

        # 3. Cruce con carreteras/trochas cortadas por el huayco
        carreteras_cortadas = []
        if union_total_utm is not None:
            nombres_vistos = set()
            for g_utm, nombre, cat in self._vias_geoms_utm:
                try:
                    if union_total_utm.intersects(g_utm):
                        clave = f"{nombre}|{cat}"
                        if clave not in nombres_vistos:
                            nombres_vistos.add(clave)
                            carreteras_cortadas.append({"nombre": nombre, "categoria": cat})
                except Exception:
                    continue

        # 4. Construcción de Malla 3D CEÑIDA estrictamente a la quebrada del huayco
        if np.any(afectada_mask):
            rr_a, cc_a = np.where(afectada_mask)
            r_center = int(round((int(rr_a.min()) + int(rr_a.max())) / 2.0))
            c_center = int(round((int(cc_a.min()) + int(cc_a.max())) / 2.0))
            span = max(int(rr_a.max() - rr_a.min()), int(cc_a.max() - cc_a.min()), 26)
            crop_size = min(self.grid_size, max(46, int(span * 1.38)))
        else:
            r_center, c_center = self.r0, self.c0
            crop_size = min(self.grid_size, 64)

        half_crop = crop_size // 2
        r_start = max(0, min(self.grid_size - crop_size, r_center - half_crop))
        c_start = max(0, min(self.grid_size - crop_size, c_center - half_crop))
        r_end = r_start + crop_size
        c_end = c_start + crop_size

        dem_crop = self.dem[r_start:r_end, c_start:c_end]
        tiempo_crop = tiempo_arribo[r_start:r_end, c_start:c_end]
        prof_crop = profundidad_m[r_start:r_end, c_start:c_end]
        delta_crop = delta_terreno_m[r_start:r_end, c_start:c_end]

        target_n = max(40, min(180, int(mesh_size)))

        # Sanitizar posibles celdas nodata/inválidas antes de interpolar
        dem_valid = dem_crop.astype(np.float32).copy()
        valid_mask = np.isfinite(dem_valid) & (dem_valid > 100.0)
        if np.any(valid_mask) and not np.all(valid_mask):
            med_elev = float(np.median(dem_valid[valid_mask]))
            dem_valid[~valid_mask] = med_elev

        try:
            from scipy.ndimage import map_coordinates, gaussian_filter

            coords_1d = np.linspace(0.0, float(crop_size - 1), target_n, dtype=np.float32)
            grid_r, grid_c = np.meshgrid(coords_1d, coords_1d, indexing='ij')
            coords = np.array([grid_r, grid_c])

            dem_mesh = map_coordinates(dem_valid, coords, order=3, mode='nearest')
            dem_mesh = gaussian_filter(dem_mesh, sigma=0.75, mode='nearest')
            # Garantizar que el spline cúbico nunca sobrepase drásticamente el rango real del DEM
            dem_mesh = np.clip(dem_mesh, float(np.min(dem_valid)) - 2.0, float(np.max(dem_valid)) + 2.0)

            tiempo_finito = np.where(
                np.isfinite(tiempo_crop) & (tiempo_crop <= self.horizonte_min),
                tiempo_crop,
                self.horizonte_min + 30.0,
            ).astype(np.float32)
            tiempo_mesh = map_coordinates(tiempo_finito, coords, order=1, mode='nearest')

            prof_mesh = map_coordinates(prof_crop.astype(np.float32), coords, order=1, mode='nearest')
            prof_mesh = np.clip(prof_mesh, 0.0, 4.5)

            delta_mesh = map_coordinates(delta_crop.astype(np.float32), coords, order=1, mode='nearest')
            delta_mesh = gaussian_filter(delta_mesh, sigma=0.7, mode='nearest')
            delta_mesh = np.clip(delta_mesh, -4.8, 3.5)
        except Exception:
            idx = np.linspace(0, crop_size - 1, target_n).round().astype(int)
            dem_mesh = dem_valid[np.ix_(idx, idx)]
            tiempo_mesh = tiempo_crop[np.ix_(idx, idx)]
            prof_mesh = prof_crop[np.ix_(idx, idx)]
            delta_mesh = delta_crop[np.ix_(idx, idx)]

        crop_x_min = self.x_min + c_start * self.resolucion_m
        crop_x_max = self.x_min + c_end * self.resolucion_m
        crop_y_max = self.y_max - r_start * self.resolucion_m
        crop_y_min = self.y_max - r_end * self.resolucion_m
        extent_m = crop_size * self.resolucion_m
        cell_size_m = extent_m / float(max(1, target_n - 1))

        lons_b, lats_b = transform(
            'EPSG:32718',
            'EPSG:4326',
            [crop_x_min, crop_x_max, crop_x_min, crop_x_max],
            [crop_y_min, crop_y_min, crop_y_max, crop_y_max],
        )
        bounds_wgs84 = {
            "west": round(float(min(lons_b)), 6),
            "east": round(float(max(lons_b)), 6),
            "south": round(float(min(lats_b)), 6),
            "north": round(float(max(lats_b)), 6),
        }

        crop_box_utm = box(crop_x_min, crop_y_min, crop_x_max, crop_y_max)

        def sample_elev_norm(nx: float, nz: float) -> float:
            fi = max(0.0, min(float(target_n - 1), nz * (target_n - 1)))
            fj = max(0.0, min(float(target_n - 1), nx * (target_n - 1)))
            r0_i, c0_j = int(math.floor(fi)), int(math.floor(fj))
            r1_i, c1_j = min(target_n - 1, r0_i + 1), min(target_n - 1, c0_j + 1)
            dr_f, dc_f = fi - r0_i, fj - c0_j
            return (
                float(dem_mesh[r0_i, c0_j]) * (1 - dr_f) * (1 - dc_f)
                + float(dem_mesh[r0_i, c1_j]) * (1 - dr_f) * dc_f
                + float(dem_mesh[r1_i, c0_j]) * dr_f * (1 - dc_f)
                + float(dem_mesh[r1_i, c1_j]) * dr_f * dc_f
            )

        def extraer_vectores(lista_geoms, campo_tipo: str):
            salida = []
            paso_m = max(18.0, extent_m / 90.0)
            for g_utm, nombre, cat in lista_geoms:
                if not crop_box_utm.intersects(g_utm):
                    continue
                try:
                    clipped = g_utm.intersection(crop_box_utm)
                    if clipped.is_empty:
                        continue
                    lines = (
                        [clipped]
                        if clipped.geom_type == 'LineString'
                        else list(clipped.geoms)
                        if clipped.geom_type == 'MultiLineString'
                        else [g for g in clipped.geoms if g.geom_type == 'LineString']
                        if clipped.geom_type == 'GeometryCollection'
                        else []
                    )
                    for ln in lines:
                        if ln.length < 15.0:
                            continue
                        n_pts = max(2, min(80, int(math.ceil(ln.length / paso_m)) + 1))
                        pts = []
                        for k in range(n_pts):
                            pt = ln.interpolate(k / float(n_pts - 1), normalized=True)
                            nx = max(0.0, min(1.0, (pt.x - crop_x_min) / max(1.0, extent_m)))
                            nz = max(0.0, min(1.0, (crop_y_max - pt.y) / max(1.0, extent_m)))
                            pts.append([round(nx, 5), round(nz, 5), round(sample_elev_norm(nx, nz), 1)])
                        salida.append({"nombre": nombre, campo_tipo: cat, "puntos": pts})
                except Exception:
                    continue
            return salida

        vias_3d = extraer_vectores(self._vias_geoms_utm, "categoria")
        rios_3d = extraer_vectores(self._rios_geoms_utm, "tipo")

        # 5. Evaluar viviendas rurales activas dentro del bloque 3D
        viviendas_3d = []
        viviendas_en_riesgo = 0
        try:
            from apps.meteorologia.models import Vivienda
            qs_viv = Vivienda.objects.select_related('comunidad').filter(
                activa=True,
                latitud__gte=bounds_wgs84["south"],
                latitud__lte=bounds_wgs84["north"],
                longitud__gte=bounds_wgs84["west"],
                longitud__lte=bounds_wgs84["east"],
            )[:60]
            for viv in qs_viv:
                v_lat, v_lon = float(viv.latitud), float(viv.longitud)
                vxs, vys = transform('EPSG:4326', 'EPSG:32718', [v_lon], [v_lat])
                col_f = (vxs[0] - crop_x_min) / self.resolucion_m
                row_f = (crop_y_max - vys[0]) / self.resolucion_m
                if 0 <= col_f < crop_size and 0 <= row_f < crop_size:
                    ci = int(min(crop_size - 1, max(0, round(col_f))))
                    ri = int(min(crop_size - 1, max(0, round(row_f))))
                    r0_w, r1_w = max(0, ri - 2), min(crop_size, ri + 3)
                    c0_w, c1_w = max(0, ci - 2), min(crop_size, ci + 3)
                    sub_t = tiempo_crop[r0_w:r1_w, c0_w:c1_w]
                    sub_p = prof_crop[r0_w:r1_w, c0_w:c1_w]
                    t_min_local = float(np.min(sub_t))
                    p_max_local = float(np.max(sub_p))
                    t_imp = round(t_min_local, 1) if (np.isfinite(t_min_local) and t_min_local <= self.horizonte_min) else None
                    if t_imp is not None:
                        viviendas_en_riesgo += 1
                    nx_v = col_f / float(max(1, crop_size - 1))
                    nz_v = row_f / float(max(1, crop_size - 1))
                    viviendas_3d.append({
                        "id": viv.id_vivienda,
                        "codigo": viv.codigo or f"VIV-{viv.id_vivienda}",
                        "referencia": viv.referencia or "Vivienda rural",
                        "comunidad": viv.comunidad.nombre if viv.comunidad else "Coracora",
                        "habitantes": int(viv.habitantes or 4),
                        "norm_x": round(nx_v, 5),
                        "norm_z": round(nz_v, 5),
                        "elev_m": round(sample_elev_norm(nx_v, nz_v), 1),
                        "tiempo_impacto_min": t_imp,
                        "profundidad_impacto_m": round(p_max_local, 2) if t_imp is not None else 0.0,
                        "en_riesgo": t_imp is not None,
                    })
        except Exception:
            pass

        # Nivel de riesgo global alineado a umbrales SENAMHI / COEN
        if not info_umbral["activado"] or area_total_m2 <= 0.0:
            nivel_riesgo = "sin_activacion"
        elif prof_max >= 1.8 or viviendas_en_riesgo > 0 or len(carreteras_cortadas) >= 2:
            nivel_riesgo = "critico"
        elif prof_max >= 0.8 or len(carreteras_cortadas) >= 1:
            nivel_riesgo = "alto"
        else:
            nivel_riesgo = "moderado"

        tiempo_clean = np.where(
            (tiempo_mesh <= self.horizonte_min) & (prof_mesh >= 0.12) & np.isfinite(tiempo_mesh),
            np.round(tiempo_mesh, 1),
            -1.0,
        )

        orig_nx = max(0.0, min(1.0, (self.c0 - c_start) / float(max(1, crop_size - 1))))
        orig_nz = max(0.0, min(1.0, (self.r0 - r_start) / float(max(1, crop_size - 1))))

        # Resumen cronológico cada 10/15 minutos
        pasos_min = sorted(list(set([5, 15, 30, self.horizonte_min])))
        pasos_min = [m for m in pasos_min if m <= self.horizonte_min]
        celda_area_m2 = self.resolucion_m * self.resolucion_m
        prof_desprendimiento_max_m = round(float(abs(np.min(delta_terreno_m))) if np.any(delta_terreno_m < 0) else 0.0, 2)
        volumen_desprendido_m3 = round(float(np.sum(np.maximum(0.0, -delta_terreno_m)) * celda_area_m2), 0)
        resumen_minutos = []
        for pm in pasos_min:
            c_m = int(np.sum((tiempo_arribo <= pm) & (profundidad_m >= 0.15)))
            a_m2 = round(c_m * celda_area_m2, 1)
            resumen_minutos.append({
                "minuto": pm,
                "area_m2": a_m2,
                "area_ha": round(a_m2 / 10000.0, 2),
            })

        return {
            "resumen": {
                "lat": round(self.lat, 6),
                "lon": round(self.lon, 6),
                "activado": bool(info_umbral["activado"] and area_total_m2 > 0.0),
                "nivel_riesgo": nivel_riesgo,
                "umbral_detonacion_mm_h": info_umbral["umbral_detonacion_mm_h"],
                "exceso_lluvia_mm_h": info_umbral["exceso_lluvia_mm_h"],
                "pendiente_cabecera_deg": info_umbral["pendiente_cabecera_deg"],
                "motivo_estado": info_umbral["motivo_estado"],
                "lluvia_mm_h": round(self.lluvia_mm_h, 1),
                "lluvia_previa_72h_mm": round(self.lluvia_previa_72h_mm, 1),
                "factor_post_incendio": round(self.factor_post_incendio, 2),
                "focos_firms_cercanos": int(focos_firms_cercanos),
                "horizonte_min": self.horizonte_min,
                "area_afectada_m2": round(area_total_m2, 1),
                "area_afectada_ha": round(area_total_m2 / 10000.0, 2),
                "distancia_recorrida_m": round(distancia_max_m, 1),
                "velocidad_max_m_s": round(vel_max, 2),
                "profundidad_max_m": round(prof_max, 2),
                "profundidad_desprendimiento_max_m": prof_desprendimiento_max_m,
                "volumen_desprendido_m3": volumen_desprendido_m3,
                "viviendas_en_riesgo": viviendas_en_riesgo,
                "carreteras_cortadas": carreteras_cortadas,
                "recomendacion_evacuacion": (
                    "Sin riesgo de activación de huayco bajo estas condiciones de lluvia. Mantener monitoreo preventivo."
                    if nivel_riesgo == "sin_activacion"
                    else "Evacuar en sentido lateral hacia zonas altas (laderas fuera del cauce de quebrada)."
                ),
            },
            "geojson": {
                "type": "FeatureCollection",
                "punto_activacion": {
                    "type": "Point",
                    "coordinates": [round(self.lon, 6), round(self.lat, 6)],
                },
                "features": features_2d,
            },
            "terreno_3d": {
                "grid_size": target_n,
                "cell_size_m": round(cell_size_m, 2),
                "extent_m": round(extent_m, 1),
                "min_elev_m": round(float(np.min(dem_mesh)), 1),
                "max_elev_m": round(float(np.max(dem_mesh)), 1),
                "elevaciones": np.round(dem_mesh, 1).flatten().tolist(),
                "tiempo_arribo_min": tiempo_clean.flatten().tolist(),
                "profundidades_m": np.round(prof_mesh, 2).flatten().tolist(),
                "delta_terreno_m": np.round(delta_mesh, 2).flatten().tolist(),
                "profundidad_desprendimiento_max_m": prof_desprendimiento_max_m,
                "volumen_desprendido_m3": volumen_desprendido_m3,
                "origen": {
                    "lat": round(self.lat, 6),
                    "lon": round(self.lon, 6),
                    "norm_x": round(orig_nx, 5),
                    "norm_z": round(orig_nz, 5),
                    "elev_m": round(sample_elev_norm(orig_nx, orig_nz), 1),
                },
                "horizonte_min": self.horizonte_min,
                "lluvia_mm_h": round(self.lluvia_mm_h, 1),
                "lluvia_previa_72h_mm": round(self.lluvia_previa_72h_mm, 1),
                "factor_post_incendio": round(self.factor_post_incendio, 2),
                "velocidad_max_m_s": round(vel_max, 2),
                "profundidad_max_m": round(prof_max, 2),
                "bounds_wgs84": bounds_wgs84,
                "resumen_minutos": resumen_minutos,
                "vias_3d": vias_3d,
                "rios_3d": rios_3d,
                "viviendas": viviendas_3d,
            },
        }
