import React, { useEffect, useRef, useState, useCallback, useMemo } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  X,
  Play,
  Pause,
  RotateCcw,
  Flame,
  Wind,
  Mountain,
  Home,
  Layers,
  Eye,
  EyeOff,
  Compass,
  AlertTriangle,
  Gauge,
  RefreshCw,
  Satellite,
  Map as MapIcon,
  SlidersHorizontal,
  Video,
  Square,
} from 'lucide-react';
import type { SimulacionTerreno3D } from '../types';
import { fetchSimulacionTerreno3D, API_BASE } from '../services/api';

interface FireSimulation3DModalProps {
  simulacionId: number;
  isOpen: boolean;
  onClose: () => void;
}

const WORLD_SIZE = 110;
const FRONT_DURATION_MIN = 22;
const MAX_EMBER_PARTICLES = 260;
const MAX_SMOKE_PARTICLES = 360;

interface ParticleState {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  maxAge: number;
  baseSize: number;
}

const TERRAIN_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;

  void main() {
    vUv = uv;
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uSatTex;
  uniform sampler2D uDataTex;
  uniform float uSatLoaded;
  uniform float uUseSatellite;
  uniform float uCurrentMin;
  uniform float uHorizonteMin;
  uniform float uTime;
  uniform float uShowContours;
  uniform float uElevRange;
  uniform vec3 uSunDir;

  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 3; i++) {
      v += amp * valueNoise(p);
      p *= 2.05;
      amp *= 0.5;
    }
    return v;
  }

  vec3 topographicColor(float elevNorm, float fuelNorm) {
    vec3 rock = mix(vec3(0.28, 0.30, 0.34), vec3(0.46, 0.48, 0.52), elevNorm);
    vec3 bofedal = vec3(0.14, 0.44, 0.30);
    vec3 tolar = mix(vec3(0.32, 0.36, 0.24), vec3(0.44, 0.42, 0.28), elevNorm);
    vec3 ichu = mix(vec3(0.50, 0.45, 0.27), vec3(0.62, 0.55, 0.34), elevNorm);

    if (fuelNorm < 0.12) return rock;
    if (fuelNorm < 0.65 && fuelNorm > 0.48) return bofedal;
    if (fuelNorm < 0.85) return tolar;
    return ichu;
  }

  void main() {
    vec2 dataUv = vec2(vUv.x, 1.0 - vUv.y);
    vec4 dataSample = texture2D(uDataTex, dataUv);

    // Arrival time decoded from [0..1] -> [0 .. 1.2 * horizonte_min]
    float tNorm = dataSample.r * 1.2;
    float tArrMin = tNorm * uHorizonteMin;
    float elevNorm = dataSample.g;
    float fuelNorm = dataSample.b;

    vec3 N = normalize(vNormalWorld);
    float ndl = max(dot(N, normalize(uSunDir)), 0.0);
    float hemi = 0.5 + 0.5 * N.y;
    float shade = 0.42 + 0.52 * ndl + 0.14 * hemi;

    // Base surface: Real ESRI Satellite OR Clean Topographic Andean Relief
    vec3 satCol = texture2D(uSatTex, vUv).rgb;
    vec3 topoCol = topographicColor(elevNorm, fuelNorm);

    float satMix = uUseSatellite * uSatLoaded;
    vec3 baseCol = mix(topoCol * shade, satCol * (0.68 + 0.42 * shade), satMix);

    // Anti-aliased topographic contour lines every ~40m of real elevation
    if (uShowContours > 0.5) {
      float elevMeters = elevNorm * max(uElevRange, 10.0);
      float contourCoord = elevMeters / 40.0;
      float df = max(fwidth(contourCoord), 0.0005);
      float lineDist = abs(fract(contourCoord - 0.5) - 0.5) / df;
      float contourMask = 1.0 - smoothstep(0.0, 1.35, lineDist);
      vec3 contourCol = mix(vec3(0.55, 0.78, 0.96), vec3(0.92, 0.96, 1.0), satMix);
      baseCol = mix(baseCol, contourCol, contourMask * mix(0.24, 0.16, satMix));
    }

    // Organic flame front & realistic burn scar
    vec3 finalCol = baseCol;
    bool isBurnable = tNorm < 1.02;

    if (isBurnable && uCurrentMin > 0.1) {
      float nNoise = fbm(vUv * 46.0 + vec2(uTime * 0.18, -uTime * 0.12)) - 0.5;
      float ageMin = (uCurrentMin - tArrMin) + nNoise * 4.2;

      if (ageMin > -4.5) {
        float flicker = 0.90 + 0.10 * sin(uTime * 11.0 + vUv.x * 80.0 + vUv.y * 65.0);

        // Soft radiant preheat halo right ahead of flame
        float halo = smoothstep(-4.5, 0.0, ageMin) * (1.0 - smoothstep(0.0, 3.0, ageMin));
        finalCol += vec3(0.45, 0.14, 0.02) * halo * 0.55;

        if (ageMin >= 0.0) {
          // Charred earth retaining subtle terrain hillshade
          vec3 charred = mix(vec3(0.075, 0.07, 0.075), baseCol * 0.22, 0.35) * (0.65 + 0.45 * shade);

          // Active flame palette: white-gold -> molten orange -> glowing crimson -> ash
          vec3 coreHot = vec3(1.0, 0.95, 0.68) * (1.25 * flicker);
          vec3 midFlame = vec3(1.0, 0.40, 0.04) * (1.12 * flicker);
          vec3 emberRed = vec3(0.70, 0.10, 0.03);

          vec3 fireCol;
          if (ageMin < 4.5) {
            fireCol = mix(coreHot, midFlame, ageMin / 4.5);
          } else if (ageMin < 13.5) {
            fireCol = mix(midFlame, emberRed, (ageMin - 4.5) / 9.0);
          } else if (ageMin < 23.0) {
            fireCol = mix(emberRed, charred, smoothstep(13.5, 23.0, ageMin));
          } else {
            fireCol = charred;
          }

          float edgeBlend = smoothstep(0.0, 1.4, ageMin);
          finalCol = mix(finalCol, fireCol, edgeBlend);
        }
      }
    }

    // Subtle atmospheric depth fade at far edges
    float distCam = length(cameraPosition - vWorldPos);
    float fogFactor = smoothstep(170.0, 420.0, distCam);
    finalCol = mix(finalCol, vec3(0.055, 0.09, 0.155), fogFactor * 0.65);

    gl_FragColor = vec4(finalCol, 1.0);
  }
`;

const PARTICLE_VERTEX_SHADER = /* glsl */ `
  attribute float aSize;
  attribute float aAlpha;
  varying float vAlpha;

  void main() {
    vAlpha = aAlpha;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * (220.0 / max(10.0, -mvPos.z));
    gl_Position = projectionMatrix * mvPos;
  }
`;

const PARTICLE_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColorInner;
  uniform vec3 uColorOuter;
  varying float vAlpha;

  void main() {
    if (vAlpha <= 0.005) discard;
    vec2 c = gl_PointCoord - vec2(0.5);
    float r = length(c) * 2.0;
    if (r > 1.0) discard;
    float soft = pow(1.0 - r, 1.85);
    vec3 col = mix(uColorOuter, uColorInner, soft);
    gl_FragColor = vec4(col, soft * vAlpha);
  }
`;

function formatMinutes(totalMinutes: number): string {
  const clamped = Math.max(0, Math.round(totalMinutes));
  const h = Math.floor(clamped / 60);
  const m = clamped % 60;
  return `+${String(h).padStart(2, '0')}h ${String(m).padStart(2, '0')}m`;
}

function formatCompassBearing(deg: number): string {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'];
  const idx = Math.round((((deg % 360) + 360) % 360) / 45) % 8;
  return `${dirs[idx]} (${Math.round(deg)}°)`;
}

function buildEsriSatelliteUrl(bounds: SimulacionTerreno3D['bounds_wgs84']): string {
  const bbox = `${bounds.west},${bounds.south},${bounds.east},${bounds.north}`;
  return `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=${bbox}&bboxSR=4326&imageSR=4326&size=1024,1024&format=jpg&f=image`;
}

export const FireSimulation3DModal: React.FC<FireSimulation3DModalProps> = ({
  simulacionId,
  isOpen,
  onClose,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);

  const [data, setData] = useState<SimulacionTerreno3D | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState<number>(0);
  const [satReady, setSatReady] = useState<boolean>(false);

  const [currentMinute, setCurrentMinute] = useState<number>(45);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);
  const [verticalExaggeration, setVerticalExaggeration] = useState<number>(1.8);
  const [useSatellite, setUseSatellite] = useState<boolean>(true);
  const [showContours, setShowContours] = useState<boolean>(true);
  const [showParticles, setShowParticles] = useState<boolean>(true);
  const [showFirebreaks, setShowFirebreaks] = useState<boolean>(true);
  const [showViviendas3D, setShowViviendas3D] = useState<boolean>(true);
  const [autoRotate, setAutoRotate] = useState<boolean>(false);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [isTranscoding, setIsTranscoding] = useState<boolean>(false);
  const [recordElapsedSec, setRecordElapsedSec] = useState<number>(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordTimerRef = useRef<number | null>(null);
  const cinematicRecRef = useRef<{
    active: boolean;
    startMs: number;
    durationSec: number;
  }>({ active: false, startMs: 0, durationSec: 14 });

  const currentMinuteRef = useRef<number>(currentMinute);
  const isPlayingRef = useRef<boolean>(isPlaying);
  const playbackSpeedRef = useRef<number>(playbackSpeed);
  const exaggerationRef = useRef<number>(verticalExaggeration);
  const useSatelliteRef = useRef<boolean>(useSatellite);
  const showContoursRef = useRef<boolean>(showContours);
  const showParticlesRef = useRef<boolean>(showParticles);
  const showFirebreaksRef = useRef<boolean>(showFirebreaks);
  const showViviendasRef = useRef<boolean>(showViviendas3D);
  const autoRotateRef = useRef<boolean>(autoRotate);

  const cameraControlsRef = useRef<{
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
  } | null>(null);

  useEffect(() => {
    currentMinuteRef.current = currentMinute;
  }, [currentMinute]);
  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);
  useEffect(() => {
    playbackSpeedRef.current = playbackSpeed;
  }, [playbackSpeed]);
  useEffect(() => {
    exaggerationRef.current = verticalExaggeration;
  }, [verticalExaggeration]);
  useEffect(() => {
    useSatelliteRef.current = useSatellite;
  }, [useSatellite]);
  useEffect(() => {
    showContoursRef.current = showContours;
  }, [showContours]);
  useEffect(() => {
    showParticlesRef.current = showParticles;
  }, [showParticles]);
  useEffect(() => {
    showFirebreaksRef.current = showFirebreaks;
  }, [showFirebreaks]);
  useEffect(() => {
    showViviendasRef.current = showViviendas3D;
  }, [showViviendas3D]);
  useEffect(() => {
    autoRotateRef.current = autoRotate;
  }, [autoRotate]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      if (e.key === ' ') {
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!isOpen || !simulacionId) return;
    let cancelled = false;

    Promise.resolve().then(async () => {
      if (cancelled) return;
      setLoading(true);
      setErrorMsg(null);
      setSatReady(false);
      try {
        const payload = await fetchSimulacionTerreno3D(simulacionId, 160);
        if (cancelled) return;
        setData(payload);
        setCurrentMinute(20);
        setIsPlaying(true);
      } catch (err: unknown) {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : 'Error al cargar datos topográficos 3D.';
        setErrorMsg(msg);
      } finally {
        if (!cancelled) setLoading(false);
      }
    });

    return () => {
      cancelled = true;
    };
  }, [isOpen, simulacionId, reloadKey]);

  const liveTelemetry = useMemo(() => {
    if (!data) {
      return {
        burnedAreaM2: 0,
        burnedAreaHa: 0,
        threatenedHouses: 0,
        impactedHouses: 0,
      };
    }
    const cellAreaM2 = data.cell_size_m * data.cell_size_m;
    let burnedCount = 0;
    const tNow = currentMinute;
    const times = data.tiempo_arribo_min;

    for (let i = 0; i < times.length; i++) {
      const tArr = times[i];
      if (tArr >= 0 && tArr <= tNow) {
        burnedCount++;
      }
    }

    const burnedAreaM2 = Math.round(burnedCount * cellAreaM2);
    const burnedAreaHa = Number((burnedAreaM2 / 10000).toFixed(2));

    let threatenedHouses = 0;
    let impactedHouses = 0;
    for (const v of data.viviendas) {
      if (v.tiempo_impacto_min !== null) {
        if (tNow >= v.tiempo_impacto_min) {
          impactedHouses++;
        } else if (tNow >= v.tiempo_impacto_min - 45) {
          threatenedHouses++;
        }
      }
    }

    return {
      burnedAreaM2,
      burnedAreaHa,
      threatenedHouses,
      impactedHouses,
    };
  }, [data, currentMinute]);

  const setCameraPreset = useCallback((preset: 'orbital' | 'slope' | 'top') => {
    const ref = cameraControlsRef.current;
    if (!ref) return;
    const { camera, controls } = ref;
    if (preset === 'orbital') {
      camera.position.set(74, 58, 76);
      controls.target.set(0, 6, 0);
    } else if (preset === 'slope') {
      camera.position.set(-66, 26, 58);
      controls.target.set(0, 9, 0);
    } else {
      camera.position.set(0, 128, 0.1);
      controls.target.set(0, 0, 0);
    }
    controls.update();
  }, []);

  const stopRecordingVideo = useCallback(() => {
    cinematicRecRef.current.active = false;
    if (recordTimerRef.current !== null) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== 'inactive') {
      rec.stop();
    }
    mediaRecorderRef.current = null;
    setIsRecording(false);
    setRecordElapsedSec(0);
  }, []);

  const startRecordingVideo = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data || isRecording) return;
    if (typeof MediaRecorder === 'undefined' || typeof canvas.captureStream !== 'function') {
      alert('Tu navegador no soporta grabación directa de video WebGL.');
      return;
    }

    const candidates = [
      { mime: 'video/webm;codecs=vp9', ext: 'webm' },
      { mime: 'video/webm;codecs=vp8', ext: 'webm' },
      { mime: 'video/webm', ext: 'webm' },
      { mime: 'video/mp4', ext: 'mp4' },
    ];
    const chosen = candidates.find((c) => MediaRecorder.isTypeSupported(c.mime)) || { mime: '', ext: 'webm' };

    const stream = canvas.captureStream(30);
    const chunks: BlobPart[] = [];
    const options: MediaRecorderOptions = { videoBitsPerSecond: 6_000_000 };
    if (chosen.mime) options.mimeType = chosen.mime;

    const recorder = new MediaRecorder(stream, options);
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunks.push(ev.data);
    };
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const rawBlob = new Blob(chunks, { type: chosen.mime || 'video/webm' });

      const triggerDownload = (blobToSave: Blob, filename: string) => {
        const url = URL.createObjectURL(blobToSave);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 5000);
      };

      setIsTranscoding(true);
      try {
        const formData = new FormData();
        formData.append('video', rawBlob, `clip.${chosen.ext}`);
        const res = await fetch(`${API_BASE}/predicciones/simulaciones/convertir_video_mp4/`, {
          method: 'POST',
          body: formData,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const mp4Blob = await res.blob();
        triggerDownload(mp4Blob, `willai-simulacion-3d-sim${simulacionId}.mp4`);
      } catch {
        triggerDownload(rawBlob, `willai-simulacion-3d-sim${simulacionId}.${chosen.ext}`);
      } finally {
        setIsTranscoding(false);
      }
    };

    const durationSec = 14;
    currentMinuteRef.current = 0;
    setCurrentMinute(0);
    setIsPlaying(true);
    cinematicRecRef.current = {
      active: true,
      startMs: performance.now(),
      durationSec,
    };

    mediaRecorderRef.current = recorder;
    recorder.start(250);
    setIsRecording(true);
    setRecordElapsedSec(0);

    recordTimerRef.current = window.setInterval(() => {
      const elapsed = (performance.now() - cinematicRecRef.current.startMs) / 1000;
      setRecordElapsedSec(Math.min(durationSec, Math.floor(elapsed)));
      if (elapsed >= durationSec) {
        stopRecordingVideo();
      }
    }, 200);
  }, [data, isRecording, simulacionId, stopRecordingVideo]);

  const handleCloseModal = useCallback(() => {
    stopRecordingVideo();
    onClose();
  }, [onClose, stopRecordingVideo]);

  useEffect(() => {
    return () => {
      cinematicRecRef.current.active = false;
      if (recordTimerRef.current !== null) {
        window.clearInterval(recordTimerRef.current);
        recordTimerRef.current = null;
      }
      const rec = mediaRecorderRef.current;
      if (rec && rec.state !== 'inactive') {
        rec.stop();
      }
      mediaRecorderRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!isOpen || !data || !mountRef.current) return;

    const container = mountRef.current;
    const width = container.clientWidth || 960;
    const height = container.clientHeight || 600;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0c1524');

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.5, 900);
    camera.position.set(74, 58, 76);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    canvasRef.current = renderer.domElement;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.maxPolarAngle = Math.PI / 2 - 0.04;
    controls.minDistance = 22;
    controls.maxDistance = 220;
    controls.target.set(0, 6, 0);
    controls.update();
    cameraControlsRef.current = { camera, controls };

    // Clean atmospheric studio lighting for 3D markers & plinth
    const ambientLight = new THREE.AmbientLight('#b8d0eb', 0.8);
    scene.add(ambientLight);
    const sunDir = new THREE.Vector3(0.55, 0.78, 0.35).normalize();
    const sunLight = new THREE.DirectionalLight('#fff6e8', 1.3);
    sunLight.position.copy(sunDir).multiplyScalar(140);
    scene.add(sunLight);

    const n = data.grid_size;
    const totalVerts = n * n;
    const elevRange = Math.max(1, data.max_elev_m - data.min_elev_m);
    const unitsPerMeter = WORLD_SIZE / Math.max(100, data.extent_m);

    // Pack DataTexture (UnsignedByteType for 100% hardware LinearFilter smoothness on all GPUs)
    const texBuffer = new Uint8Array(totalVerts * 4);
    const maxMin = Math.max(1, data.horizonte_min);
    for (let i = 0; i < totalVerts; i++) {
      const tArr = data.tiempo_arribo_min[i];
      const tNorm = tArr >= 0 && tArr <= maxMin ? tArr / maxMin : 1.15;
      const rVal = Math.max(0, Math.min(255, Math.round((tNorm / 1.2) * 255)));
      const gVal = Math.max(
        0,
        Math.min(255, Math.round(((data.elevaciones[i] - data.min_elev_m) / elevRange) * 255))
      );
      const bVal = Math.max(0, Math.min(255, Math.round((data.combustibles[i] / 5.0) * 255)));
      texBuffer[i * 4] = rVal;
      texBuffer[i * 4 + 1] = gVal;
      texBuffer[i * 4 + 2] = bVal;
      texBuffer[i * 4 + 3] = 255;
    }

    const dataTex = new THREE.DataTexture(texBuffer, n, n, THREE.RGBAFormat, THREE.UnsignedByteType);
    dataTex.magFilter = THREE.LinearFilter;
    dataTex.minFilter = THREE.LinearFilter;
    dataTex.wrapS = THREE.ClampToEdgeWrapping;
    dataTex.wrapT = THREE.ClampToEdgeWrapping;
    dataTex.needsUpdate = true;

    // Fallback 1x1 dark texture before ESRI imagery finishes loading
    const placeholderSat = new THREE.DataTexture(new Uint8Array([40, 48, 42, 255]), 1, 1, THREE.RGBAFormat);
    placeholderSat.needsUpdate = true;

    const terrainUniforms = {
      uSatTex: { value: placeholderSat as THREE.Texture },
      uDataTex: { value: dataTex },
      uSatLoaded: { value: 0.0 },
      uUseSatellite: { value: useSatelliteRef.current ? 1.0 : 0.0 },
      uCurrentMin: { value: currentMinuteRef.current },
      uHorizonteMin: { value: maxMin },
      uTime: { value: 0.0 },
      uShowContours: { value: showContoursRef.current ? 1.0 : 0.0 },
      uElevRange: { value: elevRange },
      uSunDir: { value: sunDir },
    };

    // Load exact orthorectified ESRI World Imagery matching bounds_wgs84
    let loadedSatTex: THREE.Texture | null = null;
    const texLoader = new THREE.TextureLoader();
    texLoader.setCrossOrigin('anonymous');
    const esriUrl = buildEsriSatelliteUrl(data.bounds_wgs84);
    texLoader.load(
      esriUrl,
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;
        loadedSatTex = tex;
        terrainUniforms.uSatTex.value = tex;
        terrainUniforms.uSatLoaded.value = 1.0;
        setSatReady(true);
      },
      undefined,
      () => {
        setSatReady(false);
      }
    );

    // High-resolution smooth DEM terrain mesh
    const terrainGeo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, n - 1, n - 1);
    terrainGeo.rotateX(-Math.PI / 2);
    const posAttr = terrainGeo.attributes.position as THREE.BufferAttribute;

    const terrainMat = new THREE.ShaderMaterial({
      vertexShader: TERRAIN_VERTEX_SHADER,
      fragmentShader: TERRAIN_FRAGMENT_SHADER,
      uniforms: terrainUniforms,
    });
    const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
    scene.add(terrainMesh);

    // Matte architectural cutaway plinth under the focused burning hillside
    const skirtBaseY = -3.8;
    const buildSkirtGeometry = () => {
      const positions: number[] = [];
      const addEdge = (getIdx: (k: number) => number, reverse: boolean) => {
        for (let k = 0; k < n - 1; k++) {
          const i0 = getIdx(k);
          const i1 = getIdx(k + 1);
          const x0 = posAttr.getX(i0);
          const y0 = posAttr.getY(i0);
          const z0 = posAttr.getZ(i0);
          const x1 = posAttr.getX(i1);
          const y1 = posAttr.getY(i1);
          const z1 = posAttr.getZ(i1);
          if (!reverse) {
            positions.push(x0, y0, z0, x0, skirtBaseY, z0, x1, y1, z1);
            positions.push(x1, y1, z1, x0, skirtBaseY, z0, x1, skirtBaseY, z1);
          } else {
            positions.push(x0, y0, z0, x1, y1, z1, x0, skirtBaseY, z0);
            positions.push(x1, y1, z1, x1, skirtBaseY, z1, x0, skirtBaseY, z0);
          }
        }
      };
      addEdge((c) => c, true);
      addEdge((c) => (n - 1) * n + c, false);
      addEdge((r) => r * n, false);
      addEdge((r) => r * n + (n - 1), true);

      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      g.computeVertexNormals();
      return g;
    };

    const skirtMat = new THREE.MeshStandardMaterial({
      color: '#111b2e',
      roughness: 0.92,
      metalness: 0.08,
      side: THREE.DoubleSide,
    });
    const skirtMesh = new THREE.Mesh(new THREE.BufferGeometry(), skirtMat);
    scene.add(skirtMesh);

    // Thin glowing border frame along base plinth
    const baseFrameGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(WORLD_SIZE + 0.1, 0.25, WORLD_SIZE + 0.1));
    const baseFrameMat = new THREE.LineBasicMaterial({ color: '#334155', transparent: true, opacity: 0.5 });
    const baseFrame = new THREE.LineSegments(baseFrameGeo, baseFrameMat);
    baseFrame.position.y = skirtBaseY;
    scene.add(baseFrame);

    const getElevationY = (elevM: number, exag: number) =>
      (elevM - data.min_elev_m) * unitsPerMeter * exag;

    const normToWorldXZ = (nx: number, nz: number): [number, number] => [
      (nx - 0.5) * WORLD_SIZE,
      (nz - 0.5) * WORLD_SIZE,
    ];

    // Vector 3D Firebreaks Group (Crisp elevated TubeGeometry for Roads & Rivers)
    const firebreaksGroup = new THREE.Group();
    const roadMat = new THREE.MeshStandardMaterial({
      color: '#f59e0b',
      emissive: '#78350f',
      emissiveIntensity: 0.35,
      roughness: 0.55,
    });
    const riverMat = new THREE.MeshStandardMaterial({
      color: '#22d3ee',
      emissive: '#0e7490',
      emissiveIntensity: 0.45,
      roughness: 0.35,
    });

    const rebuildFirebreakVectors = (exag: number) => {
      while (firebreaksGroup.children.length > 0) {
        const child = firebreaksGroup.children.pop();
        if (child && child instanceof THREE.Mesh) {
          child.geometry.dispose();
        }
      }

      const addPolylines = (
        list: Array<{ puntos: Array<[number, number, number]> }> | undefined,
        mat: THREE.Material,
        radius: number,
        liftY: number
      ) => {
        if (!list) return;
        for (const item of list) {
          if (!item.puntos || item.puntos.length < 2) continue;
          const pts: THREE.Vector3[] = item.puntos.map(([nx, nz, ev]) => {
            const [wx, wz] = normToWorldXZ(nx, nz);
            return new THREE.Vector3(wx, getElevationY(ev, exag) + liftY, wz);
          });
          const curve = new THREE.CatmullRomCurve3(pts);
          const tubularSegs = Math.min(96, Math.max(8, pts.length * 2));
          const tubeGeo = new THREE.TubeGeometry(curve, tubularSegs, radius, 5, false);
          firebreaksGroup.add(new THREE.Mesh(tubeGeo, mat));
        }
      };

      addPolylines(data.vias_3d, roadMat, 0.22, 0.24);
      addPolylines(data.rios_3d, riverMat, 0.26, 0.22);
    };
    firebreaksGroup.visible = showFirebreaksRef.current;
    scene.add(firebreaksGroup);

    // Clean subtle Ignition Marker
    const ignGroup = new THREE.Group();
    const [ignX, ignZ] = normToWorldXZ(data.ignicion.norm_x, data.ignicion.norm_z);
    const ignPinGeo = new THREE.CylinderGeometry(0.1, 0.1, 5.5, 10);
    const ignPinMat = new THREE.MeshBasicMaterial({ color: '#fb923c', transparent: true, opacity: 0.7 });
    const ignPin = new THREE.Mesh(ignPinGeo, ignPinMat);
    ignPin.position.y = 2.75;
    ignGroup.add(ignPin);

    const ignRingGeo = new THREE.RingGeometry(0.85, 1.3, 28);
    ignRingGeo.rotateX(-Math.PI / 2);
    const ignRingMat = new THREE.MeshBasicMaterial({
      color: '#fef08a',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    });
    const ignRing = new THREE.Mesh(ignRingGeo, ignRingMat);
    ignRing.position.y = 0.28;
    ignGroup.add(ignRing);
    ignGroup.position.set(ignX, 0, ignZ);
    scene.add(ignGroup);

    // 3D Rural Houses
    const housesGroup = new THREE.Group();
    const houseEntries: Array<{
      group: THREE.Group;
      bodyMat: THREE.MeshStandardMaterial;
      roofMat: THREE.MeshStandardMaterial;
      beacon: THREE.Mesh;
      elevM: number;
      impactMin: number | null;
    }> = [];

    const houseBodyGeo = new THREE.BoxGeometry(1.15, 0.8, 1.15);
    const houseRoofGeo = new THREE.ConeGeometry(1.0, 0.65, 4);
    houseRoofGeo.rotateY(Math.PI / 4);
    const houseBeaconGeo = new THREE.CylinderGeometry(0.08, 0.08, 5.2, 8);

    for (const viv of data.viviendas) {
      const g = new THREE.Group();
      const bodyMat = new THREE.MeshStandardMaterial({ color: '#f8fafc', roughness: 0.55 });
      const roofMat = new THREE.MeshStandardMaterial({ color: '#f59e0b', roughness: 0.55 });
      const body = new THREE.Mesh(houseBodyGeo, bodyMat);
      body.position.y = 0.4;
      g.add(body);
      const roof = new THREE.Mesh(houseRoofGeo, roofMat);
      roof.position.y = 1.12;
      g.add(roof);

      const beaconMat = new THREE.MeshBasicMaterial({ color: '#ef4444', transparent: true, opacity: 0.78 });
      const beacon = new THREE.Mesh(houseBeaconGeo, beaconMat);
      beacon.position.y = 3.5;
      beacon.visible = false;
      g.add(beacon);

      const [hx, hz] = normToWorldXZ(viv.norm_x, viv.norm_z);
      g.position.set(hx, 0, hz);
      housesGroup.add(g);
      houseEntries.push({
        group: g,
        bodyMat,
        roofMat,
        beacon,
        elevM: viv.elev_m,
        impactMin: viv.tiempo_impacto_min,
      });
    }
    housesGroup.visible = showViviendasRef.current;
    scene.add(housesGroup);

    // Subtle 3D Wind Direction Vector floating above corner
    const windRad = (data.viento.rumbo_avance_grados * Math.PI) / 180;
    const windDirX = Math.sin(windRad);
    const windDirZ = -Math.cos(windRad);
    const windArrow = new THREE.ArrowHelper(
      new THREE.Vector3(windDirX, 0, windDirZ).normalize(),
      new THREE.Vector3(-WORLD_SIZE * 0.36, 18, -WORLD_SIZE * 0.36),
      15,
      0x38bdf8,
      3.8,
      2.4
    );
    scene.add(windArrow);

    // Refined Volumetric Smoke & Subtle Ember Particles (Custom smooth ShaderMaterial)
    const createParticleSystem = (
      count: number,
      innerHex: string,
      outerHex: string,
      additive: boolean
    ) => {
      const positions = new Float32Array(count * 3);
      const sizes = new Float32Array(count);
      const alphas = new Float32Array(count);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
      geo.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

      const mat = new THREE.ShaderMaterial({
        vertexShader: PARTICLE_VERTEX_SHADER,
        fragmentShader: PARTICLE_FRAGMENT_SHADER,
        uniforms: {
          uColorInner: { value: new THREE.Color(innerHex) },
          uColorOuter: { value: new THREE.Color(outerHex) },
        },
        transparent: true,
        depthWrite: false,
        blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      });

      const points = new THREE.Points(geo, mat);
      points.frustumCulled = false;
      return { points, geo, mat, positions, sizes, alphas };
    };

    const emberSys = createParticleSystem(MAX_EMBER_PARTICLES, '#fef08a', '#f97316', true);
    const smokeSys = createParticleSystem(MAX_SMOKE_PARTICLES, '#cbd5e1', '#475569', false);
    scene.add(smokeSys.points);
    scene.add(emberSys.points);

    const embers: ParticleState[] = Array.from({ length: MAX_EMBER_PARTICLES }, () => ({
      active: false,
      x: 0,
      y: -999,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      age: 0,
      maxAge: 0.9,
      baseSize: 2.2,
    }));

    const smokes: ParticleState[] = Array.from({ length: MAX_SMOKE_PARTICLES }, () => ({
      active: false,
      x: 0,
      y: -999,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      age: 0,
      maxAge: 3.4,
      baseSize: 5.5,
    }));

    // Pre-extract burnable vertex indices (sampled stride=2 for ultra-fast active front lookup)
    const burnableVertices: Array<{ idx: number; tArr: number }> = [];
    for (let r = 0; r < n; r += 2) {
      for (let c = 0; c < n; c += 2) {
        const idx = r * n + c;
        const tArr = data.tiempo_arribo_min[idx];
        if (tArr >= 0 && tArr <= maxMin) {
          burnableVertices.push({ idx, tArr });
        }
      }
    }

    let lastExaggeration = -1;
    const applyElevationExaggeration = (exag: number) => {
      for (let i = 0; i < totalVerts; i++) {
        posAttr.setY(i, getElevationY(data.elevaciones[i], exag));
      }
      posAttr.needsUpdate = true;
      terrainGeo.computeVertexNormals();

      skirtMesh.geometry.dispose();
      skirtMesh.geometry = buildSkirtGeometry();

      rebuildFirebreakVectors(exag);

      const ignY = getElevationY(data.ignicion.elev_m, exag);
      ignGroup.position.y = ignY;
      windArrow.position.y = getElevationY(data.max_elev_m, exag) + 7;

      for (const h of houseEntries) {
        h.group.position.y = getElevationY(h.elevM, exag);
      }

      lastExaggeration = exag;
    };

    applyElevationExaggeration(exaggerationRef.current);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth || 960;
      const h = container.clientHeight || 600;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    let lastTimeMs = performance.now();
    let uiSyncAccum = 0;
    const windSpeedFactor = Math.max(0.45, Math.min(3.2, data.viento.velocidad_kmh / 12.0));
    let activeFrontPool: number[] = [];

    const animate = (nowMs: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, (nowMs - lastTimeMs) / 1000);
      lastTimeMs = nowMs;
      const clockSec = nowMs / 1000;

      if (Math.abs(lastExaggeration - exaggerationRef.current) > 0.001) {
        applyElevationExaggeration(exaggerationRef.current);
      }

      // Sync shader uniforms & visibility toggles
      terrainUniforms.uUseSatellite.value = useSatelliteRef.current ? 1.0 : 0.0;
      terrainUniforms.uShowContours.value = showContoursRef.current ? 1.0 : 0.0;
      terrainUniforms.uTime.value = clockSec;
      firebreaksGroup.visible = showFirebreaksRef.current;
      housesGroup.visible = showViviendasRef.current;
      emberSys.points.visible = showParticlesRef.current;
      smokeSys.points.visible = showParticlesRef.current;
      if (cinematicRecRef.current.active) {
        const elapsed = (nowMs - cinematicRecRef.current.startMs) / 1000;
        const dur = cinematicRecRef.current.durationSec;
        const prog = Math.max(0, Math.min(1, elapsed / dur));
        // Smooth ease-in-out cinematic camera sweep around the burning hillside
        const eased = prog < 0.5 ? 2 * prog * prog : 1 - Math.pow(-2 * prog + 2, 2) / 2;
        const angle = 0.72 + eased * 2.25;
        const radius = 104 - eased * 22;
        const camY = 66 - eased * 22;
        camera.position.set(Math.cos(angle) * radius, camY, Math.sin(angle) * radius);
        controls.target.set(0, 6, 0);
        controls.autoRotate = false;

        // Advance fire smoothly 0 -> horizonte_min across first 88% of clip, hold at peak for final 12%
        const fireProg = Math.min(1, prog / 0.88);
        currentMinuteRef.current = fireProg * maxMin;
        uiSyncAccum += dt;
        if (uiSyncAccum >= 0.08) {
          uiSyncAccum = 0;
          setCurrentMinute(currentMinuteRef.current);
        }
      } else {
        controls.autoRotate = autoRotateRef.current;
        controls.autoRotateSpeed = 0.7;

        if (isPlayingRef.current) {
          let nextMin = currentMinuteRef.current + dt * 16.0 * playbackSpeedRef.current;
          if (nextMin > maxMin) nextMin = 0;
          currentMinuteRef.current = nextMin;
          uiSyncAccum += dt;
          if (uiSyncAccum >= 0.08) {
            uiSyncAccum = 0;
            setCurrentMinute(nextMin);
          }
        }
      }

      const tNow = currentMinuteRef.current;
      terrainUniforms.uCurrentMin.value = tNow;

      // Update ignition ring pulse
      const ringScale = 1.0 + 0.2 * Math.sin(clockSec * 4.0);
      ignRing.scale.set(ringScale, ringScale, 1);

      // Update house alert states
      for (const h of houseEntries) {
        if (h.impactMin !== null && tNow >= h.impactMin) {
          h.bodyMat.color.set('#ef4444');
          h.roofMat.color.set('#fef08a');
          h.beacon.visible = true;
          h.beacon.scale.y = 0.85 + 0.25 * Math.sin(clockSec * 6);
        } else if (h.impactMin !== null && tNow >= h.impactMin - 45) {
          h.bodyMat.color.set('#fb923c');
          h.roofMat.color.set('#ef4444');
          h.beacon.visible = true;
          h.beacon.scale.y = 0.65 + 0.2 * Math.sin(clockSec * 4);
        } else {
          h.bodyMat.color.set('#f8fafc');
          h.roofMat.color.set('#f59e0b');
          h.beacon.visible = false;
        }
      }

      // Update active front pool & volumetric plume particles
      if (showParticlesRef.current) {
        activeFrontPool = [];
        for (let i = 0; i < burnableVertices.length; i++) {
          const item = burnableVertices[i];
          const age = tNow - item.tArr;
          if (age >= 0 && age <= FRONT_DURATION_MIN * 0.75) {
            activeFrontPool.push(item.idx);
          }
        }
        const frontLen = activeFrontPool.length;

        // Crisp rising flame sparks along active burning ridge
        for (let i = 0; i < MAX_EMBER_PARTICLES; i++) {
          const p = embers[i];
          p.age += dt;
          if (!p.active || p.age >= p.maxAge) {
            if (frontLen > 0) {
              const vIdx = activeFrontPool[Math.floor(Math.random() * frontLen)];
              p.active = true;
              p.x = posAttr.getX(vIdx) + (Math.random() - 0.5) * 0.65;
              p.y = posAttr.getY(vIdx) + 0.2;
              p.z = posAttr.getZ(vIdx) + (Math.random() - 0.5) * 0.65;
              p.vx = windDirX * windSpeedFactor * 1.1 + (Math.random() - 0.5) * 0.6;
              p.vy = 2.0 + Math.random() * 2.2;
              p.vz = windDirZ * windSpeedFactor * 1.1 + (Math.random() - 0.5) * 0.6;
              p.age = 0;
              p.maxAge = 0.45 + Math.random() * 0.55;
              p.baseSize = 1.6 + Math.random() * 1.5;
            } else {
              p.active = false;
              emberSys.alphas[i] = 0;
              continue;
            }
          } else {
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.z += p.vz * dt;
          }
          const life = p.age / p.maxAge;
          emberSys.positions[i * 3] = p.x;
          emberSys.positions[i * 3 + 1] = p.y;
          emberSys.positions[i * 3 + 2] = p.z;
          emberSys.sizes[i] = p.baseSize * (1.0 - life * 0.55);
          emberSys.alphas[i] = Math.sin(life * Math.PI) * 0.85;
        }
        (emberSys.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (emberSys.geo.attributes.aSize as THREE.BufferAttribute).needsUpdate = true;
        (emberSys.geo.attributes.aAlpha as THREE.BufferAttribute).needsUpdate = true;

        // Soft billowing convective smoke plume drifting with Open-Meteo wind
        for (let i = 0; i < MAX_SMOKE_PARTICLES; i++) {
          const p = smokes[i];
          p.age += dt;
          if (!p.active || p.age >= p.maxAge) {
            if (frontLen > 0 && Math.random() < 0.38) {
              const vIdx = activeFrontPool[Math.floor(Math.random() * frontLen)];
              p.active = true;
              p.x = posAttr.getX(vIdx) + (Math.random() - 0.5) * 1.1;
              p.y = posAttr.getY(vIdx) + 1.1;
              p.z = posAttr.getZ(vIdx) + (Math.random() - 0.5) * 1.1;
              p.vx = windDirX * windSpeedFactor * 4.2 + (Math.random() - 0.5) * 1.0;
              p.vy = 2.4 + Math.random() * 2.0;
              p.vz = windDirZ * windSpeedFactor * 4.2 + (Math.random() - 0.5) * 1.0;
              p.age = 0;
              p.maxAge = 2.6 + Math.random() * 2.4;
              p.baseSize = 4.2 + Math.random() * 3.2;
            } else {
              p.active = false;
              smokeSys.alphas[i] = 0;
              continue;
            }
          } else {
            const life = p.age / p.maxAge;
            p.x += p.vx * dt * (1.0 + life * 0.35);
            p.y += p.vy * dt * (1.0 - life * 0.5);
            p.z += p.vz * dt * (1.0 + life * 0.35);
          }
          const life = p.age / p.maxAge;
          smokeSys.positions[i * 3] = p.x;
          smokeSys.positions[i * 3 + 1] = p.y;
          smokeSys.positions[i * 3 + 2] = p.z;
          smokeSys.sizes[i] = p.baseSize * (0.75 + life * 2.2);
          // Smooth fade-in then long gentle fade-out
          const fadeIn = Math.min(1.0, life * 4.5);
          const fadeOut = Math.pow(1.0 - life, 1.5);
          smokeSys.alphas[i] = fadeIn * fadeOut * 0.24;
        }
        (smokeSys.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (smokeSys.geo.attributes.aSize as THREE.BufferAttribute).needsUpdate = true;
        (smokeSys.geo.attributes.aAlpha as THREE.BufferAttribute).needsUpdate = true;
      }

      controls.update();
      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      controls.dispose();
      terrainGeo.dispose();
      terrainMat.dispose();
      dataTex.dispose();
      placeholderSat.dispose();
      if (loadedSatTex) loadedSatTex.dispose();
      skirtMesh.geometry.dispose();
      skirtMat.dispose();
      baseFrameGeo.dispose();
      baseFrameMat.dispose();
      while (firebreaksGroup.children.length > 0) {
        const ch = firebreaksGroup.children.pop();
        if (ch && ch instanceof THREE.Mesh) ch.geometry.dispose();
      }
      roadMat.dispose();
      riverMat.dispose();
      ignPinGeo.dispose();
      ignPinMat.dispose();
      ignRingGeo.dispose();
      ignRingMat.dispose();
      houseBodyGeo.dispose();
      houseRoofGeo.dispose();
      houseBeaconGeo.dispose();
      houseEntries.forEach((h) => {
        h.bodyMat.dispose();
        h.roofMat.dispose();
        (h.beacon.material as THREE.Material).dispose();
      });
      emberSys.geo.dispose();
      emberSys.mat.dispose();
      smokeSys.geo.dispose();
      smokeSys.mat.dispose();
      renderer.dispose();
      canvasRef.current = null;
      cameraControlsRef.current = null;
    };
  }, [isOpen, data]);

  if (!isOpen) return null;

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 9990,
        background: 'radial-gradient(circle at 50% 35%, #16243a 0%, #0b1322 65%, #060b14 100%)',
        display: 'flex',
        flexDirection: 'column',
        color: '#f8fafc',
        fontFamily: 'var(--font-sans, Inter, system-ui, sans-serif)',
      }}
    >
      {/* Fullscreen 3D Canvas */}
      <div style={{ position: 'relative', flex: 1, overflow: 'hidden' }}>
        <div ref={mountRef} style={{ width: '100%', height: '100%' }} />

        {/* Minimal Floating Top Bar */}
        <div
          style={{
            position: 'absolute',
            top: 14,
            left: 16,
            right: 16,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '10px',
            pointerEvents: 'none',
            flexWrap: 'wrap',
          }}
        >
          {/* Left Identity Pill */}
          <div
            style={{
              pointerEvents: 'auto',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
              background: 'rgba(10, 18, 32, 0.78)',
              backdropFilter: 'blur(14px)',
              border: '1px solid rgba(255, 255, 255, 0.12)',
              borderRadius: '10px',
              padding: '7px 12px',
              boxShadow: '0 8px 28px rgba(0, 0, 0, 0.45)',
            }}
          >
            <Flame size={16} color="#fb923c" />
            <span style={{ fontSize: '13px', fontWeight: 800, letterSpacing: '0.02em', color: '#ffffff' }}>
              Zona de Incendio 3D
            </span>
            <span
              style={{
                fontSize: '10.5px',
                fontWeight: 700,
                fontFamily: 'var(--font-mono)',
                color: '#fb923c',
                background: 'rgba(234, 88, 12, 0.2)',
                border: '1px solid rgba(249, 115, 22, 0.4)',
                padding: '1px 7px',
                borderRadius: '5px',
              }}
            >
              SIM #{simulacionId}
            </span>
            {data && (
              <span style={{ fontSize: '11px', color: '#94a3b8' }}>
                Sector focalizado {(data.extent_m / 1000).toFixed(2)} × {(data.extent_m / 1000).toFixed(2)} km
              </span>
            )}
          </div>

          {/* Right Quick Actions Pill */}
          <div
            style={{
              pointerEvents: 'auto',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              background: 'rgba(10, 18, 32, 0.78)',
              backdropFilter: 'blur(14px)',
              border: '1px solid rgba(255, 255, 255, 0.12)',
              borderRadius: '10px',
              padding: '5px 8px',
              boxShadow: '0 8px 28px rgba(0, 0, 0, 0.45)',
            }}
          >
            {/* Satellite vs Topographic Switch */}
            <button
              type="button"
              onClick={() => setUseSatellite(true)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '5px',
                padding: '5px 9px',
                borderRadius: '6px',
                fontSize: '11px',
                fontWeight: 700,
                cursor: 'pointer',
                background: useSatellite ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                color: useSatellite ? '#38bdf8' : '#94a3b8',
                border: useSatellite ? '1px solid rgba(56, 189, 248, 0.5)' : '1px solid transparent',
              }}
              title="Foto satelital real ESRI World Imagery sobre el relieve 3D"
            >
              <Satellite size={13} />
              Satélite {useSatellite && !satReady && data ? '...' : ''}
            </button>

            <button
              type="button"
              onClick={() => setUseSatellite(false)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '5px',
                padding: '5px 9px',
                borderRadius: '6px',
                fontSize: '11px',
                fontWeight: 700,
                cursor: 'pointer',
                background: !useSatellite ? 'rgba(249, 115, 22, 0.22)' : 'transparent',
                color: !useSatellite ? '#fb923c' : '#94a3b8',
                border: !useSatellite ? '1px solid rgba(249, 115, 22, 0.5)' : '1px solid transparent',
              }}
              title="Relieve topográfico andino y combustibles Sentinel-2"
            >
              <MapIcon size={13} />
              Topográfico
            </button>

            <div style={{ width: 1, height: 18, background: 'rgba(255,255,255,0.12)', margin: '0 2px' }} />

            <button
              type="button"
              className="btn-admin btn-admin-outline"
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setCameraPreset('orbital')}
              title="Vista orbital 3D"
            >
              <Compass size={13} />
              Orbital
            </button>
            <button
              type="button"
              className="btn-admin btn-admin-outline"
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setCameraPreset('slope')}
              title="Vista rasante sobre la ladera"
            >
              <Mountain size={13} />
              Ladera
            </button>
            <button
              type="button"
              className="btn-admin btn-admin-outline"
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setCameraPreset('top')}
              title="Vista superior cenital"
            >
              <Eye size={13} />
              Planta
            </button>
            <button
              type="button"
              className={`btn-admin ${autoRotate ? 'btn-admin-primary' : 'btn-admin-outline'}`}
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setAutoRotate((v) => !v)}
              title="Auto-rotar cámara"
            >
              <RefreshCw size={13} />
            </button>

            <div style={{ width: 1, height: 18, background: 'rgba(255,255,255,0.12)', margin: '0 2px' }} />

            {isTranscoding ? (
              <button
                type="button"
                disabled
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '5px',
                  padding: '5px 10px',
                  borderRadius: '6px',
                  fontSize: '11px',
                  fontWeight: 700,
                  background: 'rgba(56, 189, 248, 0.2)',
                  color: '#38bdf8',
                  border: '1px solid rgba(56, 189, 248, 0.5)',
                }}
              >
                <RefreshCw size={12} />
                Optimizando MP4...
              </button>
            ) : !isRecording ? (
              <button
                type="button"
                onClick={startRecordingVideo}
                disabled={!data || loading}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '5px',
                  padding: '5px 10px',
                  borderRadius: '6px',
                  fontSize: '11px',
                  fontWeight: 700,
                  cursor: 'pointer',
                  background: 'linear-gradient(135deg, #dc2626, #ea580c)',
                  color: '#ffffff',
                  border: '1px solid rgba(251, 146, 60, 0.7)',
                  boxShadow: '0 2px 10px rgba(220, 38, 38, 0.35)',
                }}
                title="Graba un video cinematográfico de 14s en MP4 H.264 compatible con WhatsApp"
              >
                <Video size={13} />
                Grabar Video 3D
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecordingVideo}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  padding: '5px 10px',
                  borderRadius: '6px',
                  fontSize: '11px',
                  fontWeight: 800,
                  fontFamily: 'var(--font-mono)',
                  cursor: 'pointer',
                  background: 'rgba(239, 68, 68, 0.25)',
                  color: '#fca5a5',
                  border: '1px solid #ef4444',
                }}
                title="Detener y descargar video ahora"
              >
                <Square size={11} fill="#ef4444" color="#ef4444" />
                REC 00:{String(recordElapsedSec).padStart(2, '0')} / 00:14
              </button>
            )}

            <button
              type="button"
              className="btn-admin btn-admin-outline"
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setHudVisible((v) => !v)}
              title={hudVisible ? 'Ocultar paneles para vista limpia' : 'Mostrar paneles tácticos'}
            >
              {hudVisible ? <EyeOff size={13} /> : <SlidersHorizontal size={13} />}
              {hudVisible ? 'Limpiar HUD' : 'Paneles'}
            </button>

            <button
              type="button"
              onClick={handleCloseModal}
              style={{
                width: 30,
                height: 30,
                borderRadius: '6px',
                background: 'rgba(239, 68, 68, 0.16)',
                border: '1px solid rgba(239, 68, 68, 0.45)',
                color: '#fca5a5',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
              title="Cerrar (Esc)"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        {/* Loading Overlay */}
        {loading && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'rgba(8, 14, 26, 0.85)',
              gap: '10px',
            }}
          >
            <Flame size={34} color="#fb923c" />
            <div style={{ fontSize: '14px', fontWeight: 700 }}>
              Recortando zona de incendio en 3D (DEM Copernicus + Satélite)...
            </div>
            <div style={{ fontSize: '12px', color: '#94a3b8' }}>
              Aplicando suavizado bicúbico 160×160 y vectores de cortafuegos
            </div>
          </div>
        )}

        {/* Error Overlay */}
        {errorMsg && !loading && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'rgba(8, 14, 26, 0.9)',
              gap: '10px',
              padding: '24px',
            }}
          >
            <AlertTriangle size={34} color="#ef4444" />
            <div style={{ fontSize: '15px', fontWeight: 700, color: '#fca5a5' }}>
              No se pudo generar la simulación 3D
            </div>
            <div style={{ fontSize: '12px', color: '#cbd5e1', maxWidth: '440px', textAlign: 'center' }}>
              {errorMsg}
            </div>
            <button
              type="button"
              className="btn-admin btn-admin-primary"
              style={{ marginTop: '6px' }}
              onClick={() => setReloadKey((k) => k + 1)}
            >
              Reintentar
            </button>
          </div>
        )}

        {/* Collapsible Minimal Side HUDs */}
        {data && !loading && hudVisible && (
          <>
            {/* Left Compact Telemetry Card */}
            <div
              style={{
                position: 'absolute',
                top: 72,
                left: 16,
                width: 248,
                background: 'rgba(10, 18, 32, 0.76)',
                backdropFilter: 'blur(14px)',
                border: '1px solid rgba(255, 255, 255, 0.11)',
                borderRadius: '10px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
                boxShadow: '0 10px 30px rgba(0, 0, 0, 0.4)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span style={{ fontSize: '10px', fontWeight: 800, color: '#94a3b8', letterSpacing: '0.07em' }}>
                  IMPACTO EN VIVO
                </span>
                <span
                  style={{
                    fontSize: '12px',
                    fontWeight: 800,
                    fontFamily: 'var(--font-mono)',
                    color: '#fb923c',
                  }}
                >
                  {formatMinutes(currentMinute)}
                </span>
              </div>

              <div>
                <div style={{ fontSize: '21px', fontWeight: 800, color: '#ffffff', fontFamily: 'var(--font-mono)', lineHeight: 1.1 }}>
                  {liveTelemetry.burnedAreaM2.toLocaleString('es-PE')} m²
                </div>
                <div style={{ fontSize: '11.5px', color: '#38bdf8', fontWeight: 700, marginTop: '2px' }}>
                  {liveTelemetry.burnedAreaHa} hectáreas quemadas
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px', fontSize: '10.5px', paddingTop: '4px', borderTop: '1px solid rgba(255,255,255,0.08)' }}>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Wind size={11} color="#38bdf8" /> Viento
                  </span>
                  <strong style={{ color: '#f8fafc' }}>{data.viento.velocidad_kmh} km/h</strong>
                  <div style={{ fontSize: '9.5px', color: '#38bdf8' }}>
                    {formatCompassBearing(data.viento.rumbo_avance_grados)}
                  </div>
                </div>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Gauge size={11} color="#fb923c" /> Velocidad Máx.
                  </span>
                  <strong style={{ color: '#f8fafc' }}>{data.velocidad_max_m_min} m/min</strong>
                  <div style={{ fontSize: '9.5px', color: '#fb923c' }}>FFMC {data.ffmc}</div>
                </div>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Mountain size={11} color="#10b981" /> Altitud DEM
                  </span>
                  <strong style={{ color: '#f8fafc' }}>
                    {Math.round(data.min_elev_m)}–{Math.round(data.max_elev_m)} m
                  </strong>
                </div>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Home size={11} color={liveTelemetry.impactedHouses > 0 ? '#ef4444' : '#f59e0b'} /> Viviendas
                  </span>
                  <strong style={{ color: liveTelemetry.impactedHouses > 0 ? '#ef4444' : '#f8fafc' }}>
                    {liveTelemetry.impactedHouses} impacto / {data.viviendas.length}
                  </strong>
                </div>
              </div>
            </div>

            {/* Right Compact Controls Card */}
            <div
              style={{
                position: 'absolute',
                top: 72,
                right: 16,
                width: 224,
                background: 'rgba(10, 18, 32, 0.76)',
                backdropFilter: 'blur(14px)',
                border: '1px solid rgba(255, 255, 255, 0.11)',
                borderRadius: '10px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '9px',
                boxShadow: '0 10px 30px rgba(0, 0, 0, 0.4)',
              }}
            >
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', marginBottom: '4px' }}>
                  <span style={{ color: '#cbd5e1' }}>Relieve Vertical</span>
                  <strong style={{ color: '#38bdf8', fontFamily: 'var(--font-mono)' }}>
                    {verticalExaggeration.toFixed(1)}x
                  </strong>
                </div>
                <input
                  type="range"
                  min={1.0}
                  max={3.0}
                  step={0.1}
                  value={verticalExaggeration}
                  onChange={(e) => setVerticalExaggeration(parseFloat(e.target.value))}
                  style={{ width: '100%', accentColor: '#38bdf8', cursor: 'pointer' }}
                />
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '11px' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: '7px', cursor: 'pointer', color: '#e2e8f0' }}>
                  <input type="checkbox" checked={showParticles} onChange={(e) => setShowParticles(e.target.checked)} />
                  <Flame size={12} color="#fb923c" />
                  <span>Humo y Chispas 3D</span>
                </label>

                <label style={{ display: 'flex', alignItems: 'center', gap: '7px', cursor: 'pointer', color: '#e2e8f0' }}>
                  <input type="checkbox" checked={showFirebreaks} onChange={(e) => setShowFirebreaks(e.target.checked)} />
                  <Layers size={12} color="#f59e0b" />
                  <span>Vías y Ríos 3D</span>
                </label>

                <label style={{ display: 'flex', alignItems: 'center', gap: '7px', cursor: 'pointer', color: '#e2e8f0' }}>
                  <input type="checkbox" checked={showContours} onChange={(e) => setShowContours(e.target.checked)} />
                  <Mountain size={12} color="#38bdf8" />
                  <span>Curvas de Nivel (40m)</span>
                </label>

                <label style={{ display: 'flex', alignItems: 'center', gap: '7px', cursor: 'pointer', color: '#e2e8f0' }}>
                  <input type="checkbox" checked={showViviendas3D} onChange={(e) => setShowViviendas3D(e.target.checked)} />
                  <Home size={12} color="#f59e0b" />
                  <span>Viviendas ({data.viviendas.length})</span>
                </label>
              </div>

              <div
                style={{
                  borderTop: '1px solid rgba(255,255,255,0.08)',
                  paddingTop: '7px',
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: '5px',
                  fontSize: '10px',
                  color: '#cbd5e1',
                }}
              >
                <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: '#fb923c' }} />
                  Frente
                </span>
                <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: '#27272a', border: '1px solid #52525b' }} />
                  Ceniza
                </span>
                <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: '#f59e0b' }} />
                  Vía 3D
                </span>
                <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: '#22d3ee' }} />
                  Río 3D
                </span>
              </div>
            </div>
          </>
        )}

        {/* Sleek Floating Bottom Playback Bar */}
        {data && !loading && (
          <div
            style={{
              position: 'absolute',
              bottom: 16,
              left: '50%',
              transform: 'translateX(-50%)',
              width: 'min(920px, calc(100% - 32px))',
              background: 'rgba(10, 18, 32, 0.84)',
              backdropFilter: 'blur(16px)',
              border: '1px solid rgba(255, 255, 255, 0.14)',
              borderRadius: '12px',
              padding: '9px 14px',
              display: 'flex',
              alignItems: 'center',
              gap: '12px',
              flexWrap: 'wrap',
              boxShadow: '0 12px 36px rgba(0, 0, 0, 0.5)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <button
                type="button"
                className="btn-admin btn-admin-primary"
                style={{
                  padding: '6px 12px',
                  fontSize: '11.5px',
                  background: isPlaying ? '#0284c7' : '#ea580c',
                  borderColor: isPlaying ? '#38bdf8' : '#f97316',
                }}
                onClick={() => setIsPlaying((prev) => !prev)}
              >
                {isPlaying ? <Pause size={13} /> : <Play size={13} />}
                {isPlaying ? 'Pausar' : 'Reproducir'}
              </button>

              <button
                type="button"
                className="btn-admin btn-admin-outline"
                style={{ padding: '6px 8px' }}
                onClick={() => {
                  setCurrentMinute(0);
                  currentMinuteRef.current = 0;
                  setIsPlaying(true);
                }}
                title="Reiniciar desde t = 0"
              >
                <RotateCcw size={13} />
              </button>

              <div style={{ display: 'flex', gap: '3px' }}>
                {[1, 2, 4].map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => setPlaybackSpeed(spd)}
                    style={{
                      padding: '4px 7px',
                      fontSize: '10.5px',
                      fontWeight: 700,
                      fontFamily: 'var(--font-mono)',
                      borderRadius: '5px',
                      cursor: 'pointer',
                      background: playbackSpeed === spd ? 'rgba(56, 189, 248, 0.25)' : 'rgba(255,255,255,0.05)',
                      color: playbackSpeed === spd ? '#38bdf8' : '#94a3b8',
                      border: playbackSpeed === spd ? '1px solid #38bdf8' : '1px solid rgba(255,255,255,0.1)',
                    }}
                  >
                    {spd}x
                  </button>
                ))}
              </div>
            </div>

            <div style={{ flex: 1, minWidth: '180px', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#fb923c', fontWeight: 700, minWidth: '58px' }}>
                {formatMinutes(currentMinute)}
              </span>
              <input
                type="range"
                min={0}
                max={data.horizonte_min}
                step={1}
                value={Math.round(currentMinute)}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setIsPlaying(false);
                  setCurrentMinute(val);
                  currentMinuteRef.current = val;
                }}
                style={{ flex: 1, accentColor: '#f97316', cursor: 'pointer' }}
              />
              <span style={{ fontSize: '10.5px', fontFamily: 'var(--font-mono)', color: '#94a3b8' }}>
                {formatMinutes(data.horizonte_min)}
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              {data.resumen_horas.map((rh) => (
                <button
                  key={rh.hora}
                  type="button"
                  onClick={() => {
                    const targetMin = rh.hora * 60;
                    setIsPlaying(false);
                    setCurrentMinute(targetMin);
                    currentMinuteRef.current = targetMin;
                  }}
                  style={{
                    padding: '4px 7px',
                    fontSize: '10.5px',
                    fontWeight: 700,
                    borderRadius: '5px',
                    cursor: 'pointer',
                    background:
                      Math.abs(currentMinute - rh.hora * 60) < 8
                        ? 'rgba(249, 115, 22, 0.28)'
                        : 'rgba(255, 255, 255, 0.05)',
                    color: Math.abs(currentMinute - rh.hora * 60) < 8 ? '#fb923c' : '#cbd5e1',
                    border:
                      Math.abs(currentMinute - rh.hora * 60) < 8
                        ? '1px solid #f97316'
                        : '1px solid rgba(255, 255, 255, 0.1)',
                  }}
                  title={`${rh.area_m2.toLocaleString('es-PE')} m² (${rh.area_ha} ha)`}
                >
                  +{rh.hora}h
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
