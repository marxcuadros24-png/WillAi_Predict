import React, { useEffect, useRef, useState, useCallback, useMemo } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  X,
  Play,
  Pause,
  RotateCcw,
  CloudRain,
  Waves,
  Mountain,
  Home,
  Layers,
  Eye,
  EyeOff,
  Compass,
  Gauge,
  RefreshCw,
  Satellite,
  Map as MapIcon,
  SlidersHorizontal,
  Video,
  Square,
  Flame,
  ShieldAlert,
} from 'lucide-react';
import type { HuaycoTerreno3D } from '../types';
import { API_BASE } from '../services/api';

interface HuaycoSimulation3DModalProps {
  data: HuaycoTerreno3D | null;
  isOpen: boolean;
  onClose: () => void;
}

const WORLD_SIZE = 110;
const MAX_SPRAY_PARTICLES = 260;

interface SprayParticle {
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

const HUAYCO_VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uDataTex;
  uniform float uCurrentMin;
  uniform float uHorizonteMin;
  uniform float uUnitsPerMeter;
  uniform float uExaggeration;

  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;
  varying float vActiveDeltaM;
  varying float vFlowAgeMin;

  void main() {
    vUv = uv;
    vec2 dataUv = vec2(uv.x, 1.0 - uv.y);
    vec4 d = texture2D(uDataTex, dataUv);
    float tNorm = d.r * 1.2;
    float tArrMin = tNorm * uHorizonteMin;
    float depthM = d.b * 4.5;
    float deltaM = (d.a * 255.0 - 128.0) / 25.4;

    vec3 displaced = position;
    float activeDeltaM = 0.0;
    float ageMin = -1.0;

    if (tNorm < 1.02 && (depthM > 0.08 || abs(deltaM) > 0.08) && uCurrentMin > tArrMin) {
      ageMin = uCurrentMin - tArrMin;
      float ramp = smoothstep(0.0, 1.8, ageMin);
      float vertScale = uUnitsPerMeter * (0.95 + 0.95 * uExaggeration);
      activeDeltaM = deltaM * ramp;

      if (deltaM < -0.05) {
        // Physically lower the terrain by the calculated detachment/scouring depth.
        // A transient surge layer rides down during the first ~2.5 min, leaving the carved scar sunken.
        float transientMudM = depthM * 0.35 * exp(-ageMin * 0.65) * ramp;
        displaced.y += (activeDeltaM + transientMudM) * vertScale;
      } else if (deltaM > 0.05) {
        // Alluvial fan deposition: terrain rises as mud & boulders accumulate
        float surfaceMudM = depthM * 0.42 * ramp;
        displaced.y += (activeDeltaM + surfaceMudM) * vertScale;
      } else if (depthM > 0.08) {
        displaced.y += depthM * 0.55 * uUnitsPerMeter * (0.9 + 0.35 * uExaggeration) * ramp;
      }
    }

    vActiveDeltaM = activeDeltaM;
    vFlowAgeMin = ageMin;

    vec4 worldPos = modelMatrix * vec4(displaced, 1.0);
    vWorldPos = worldPos.xyz;
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const HUAYCO_FRAGMENT_SHADER = /* glsl */ `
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
  varying float vActiveDeltaM;
  varying float vFlowAgeMin;

  float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.23);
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

  void main() {
    vec2 dataUv = vec2(vUv.x, 1.0 - vUv.y);
    vec4 dataSample = texture2D(uDataTex, dataUv);

    float tNorm = dataSample.r * 1.2;
    float tArrMin = tNorm * uHorizonteMin;
    float elevNorm = dataSample.g;
    float depthM = dataSample.b * 4.5;

    // Recompute screen-space geometric normal so lowered detachment walls catch real sunlight & shadows
    vec3 baseN = normalize(vNormalWorld);
    vec3 geomN = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
    if (dot(geomN, baseN) < 0.0) geomN = -geomN;
    float deformNormalBlend = smoothstep(0.08, 0.55, abs(vActiveDeltaM));
    vec3 N = normalize(mix(baseN, geomN, deformNormalBlend * 0.88));

    vec3 L = normalize(uSunDir);
    float ndl = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.y;
    float shade = 0.40 + 0.52 * ndl + 0.14 * hemi;

    vec3 satCol = texture2D(uSatTex, vUv).rgb;
    vec3 topoCol = mix(vec3(0.24, 0.30, 0.25), vec3(0.50, 0.47, 0.38), elevNorm);
    float satMix = uUseSatellite * uSatLoaded;
    vec3 baseCol = mix(topoCol * shade, satCol * (0.68 + 0.42 * shade), satMix);

    if (uShowContours > 0.5) {
      float elevMeters = elevNorm * max(uElevRange, 10.0);
      float contourCoord = elevMeters / 40.0;
      float df = max(fwidth(contourCoord), 0.0005);
      float lineDist = abs(fract(contourCoord - 0.5) - 0.5) / df;
      float contourMask = 1.0 - smoothstep(0.0, 1.35, lineDist);
      vec3 contourCol = mix(vec3(0.55, 0.80, 0.96), vec3(0.92, 0.96, 1.0), satMix);
      baseCol = mix(baseCol, contourCol, contourMask * mix(0.22, 0.14, satMix));
    }

    vec3 finalCol = baseCol;

    // 1. Exposed detached headscarp & carved gorge subsoil where earth physically dropped (vActiveDeltaM < 0)
    float detachMask = smoothstep(-0.12, -1.35, vActiveDeltaM);
    if (detachMask > 0.01) {
      float strataNoise = fbm(vUv * 58.0 + vec2(0.0, vWorldPos.y * 0.35));
      float strataBands = 0.5 + 0.5 * sin(vWorldPos.y * 7.5 + strataNoise * 3.8);
      vec3 rawClay = vec3(0.49, 0.28, 0.15);
      vec3 fracturedRock = vec3(0.29, 0.26, 0.24);
      vec3 scarCol = mix(fracturedRock, rawClay, 0.35 + 0.55 * strataBands);
      // Cavity AO darkening inside the carved depression
      float cavityAo = mix(1.0, 0.66, smoothstep(-0.25, -3.2, vActiveDeltaM));
      scarCol *= (0.52 + 0.68 * shade) * cavityAo;
      finalCol = mix(finalCol, scarCol, clamp(detachMask * 0.92, 0.0, 0.95));
    }

    bool hasFlow = tNorm < 1.02 && depthM > 0.10;

    if (hasFlow && uCurrentMin > 0.05) {
      float waveNoise = fbm(vUv * 44.0 + vec2(uTime * 0.42, -uTime * 0.58));
      float ageMin = (uCurrentMin - tArrMin) + (waveNoise - 0.5) * 1.4;

      if (ageMin >= 0.0) {
        // Turbulent mud/debris flow palette by depth + glossy wet water specular
        float depthNorm = clamp(depthM / 2.6, 0.0, 1.0);
        vec3 shallowSilt = vec3(0.54, 0.38, 0.22);
        vec3 midMud = vec3(0.38, 0.23, 0.12);
        vec3 deepCore = vec3(0.22, 0.12, 0.07);
        vec3 foamFront = vec3(0.84, 0.78, 0.68);

        vec3 mudCol = mix(shallowSilt, midMud, smoothstep(0.0, 0.55, depthNorm));
        mudCol = mix(mudCol, deepCore, smoothstep(0.5, 1.0, depthNorm));

        // Swirling sediment ripples
        float ripple = fbm(vUv * 68.0 - vec2(uTime * 0.65, uTime * 0.85));
        mudCol *= (0.78 + 0.44 * ripple);

        // Wet glossy specular reflection on moving slurry
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), 28.0) * (0.28 + 0.35 * ripple);
        mudCol = mudCol * (0.72 + 0.42 * shade) + vec3(0.75, 0.82, 0.90) * spec;

        // Frothy turbulent surge edge at leading front (first 2.2 min)
        float frontMask = 1.0 - smoothstep(0.0, 2.2, ageMin);
        mudCol = mix(mudCol, foamFront * (0.75 + 0.35 * ripple), frontMask * 0.72);

        // In deep detachment/headscarp zones, once the initial surge clears (>2.2 min),
        // thin the mud overlay slightly so the carved sunken earth & rock walls remain unmistakably visible.
        float scarReveal = detachMask * smoothstep(1.8, 4.5, max(0.0, vFlowAgeMin));
        float mudOpacity = mix(0.94, 0.42, scarReveal);

        float edgeAlpha = smoothstep(0.0, 0.6, ageMin) * smoothstep(0.10, 0.32, depthM);
        finalCol = mix(finalCol, mudCol, clamp(edgeAlpha * mudOpacity, 0.0, 0.96));
      }
    }

    float distCam = length(cameraPosition - vWorldPos);
    float fogFactor = smoothstep(175.0, 420.0, distCam);
    finalCol = mix(finalCol, vec3(0.055, 0.09, 0.145), fogFactor * 0.65);

    gl_FragColor = vec4(finalCol, 1.0);
  }
`;

const SPRAY_VERTEX_SHADER = /* glsl */ `
  attribute float aSize;
  attribute float aAlpha;
  varying float vAlpha;

  void main() {
    vAlpha = aAlpha;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * (210.0 / max(10.0, -mvPos.z));
    gl_Position = projectionMatrix * mvPos;
  }
`;

const SPRAY_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColorInner;
  uniform vec3 uColorOuter;
  varying float vAlpha;

  void main() {
    if (vAlpha <= 0.005) discard;
    vec2 c = gl_PointCoord - vec2(0.5);
    float r = length(c) * 2.0;
    if (r > 1.0) discard;
    float soft = pow(1.0 - r, 1.8);
    vec3 col = mix(uColorOuter, uColorInner, soft);
    gl_FragColor = vec4(col, soft * vAlpha);
  }
`;

function formatMinSec(totalMinutes: number): string {
  const secsTotal = Math.max(0, Math.round(totalMinutes * 60));
  const mins = Math.floor(secsTotal / 60);
  const secs = secsTotal % 60;
  return `+${String(mins).padStart(2, '0')}m ${String(secs).padStart(2, '0')}s`;
}

function buildEsriSatelliteUrl(bounds: HuaycoTerreno3D['bounds_wgs84']): string {
  const bbox = `${bounds.west},${bounds.south},${bounds.east},${bounds.north}`;
  return `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=${bbox}&bboxSR=4326&imageSR=4326&size=1024,1024&format=jpg&f=image`;
}

export const HuaycoSimulation3DModal: React.FC<HuaycoSimulation3DModalProps> = ({
  data,
  isOpen,
  onClose,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);

  const [satReady, setSatReady] = useState<boolean>(false);
  const [currentMinute, setCurrentMinute] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  // Multiplicador real sobre el tiempo físico: 1 = Tiempo Real (1s=1s), 10 = 10x, 30 = 30x (óptimo visual)
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(30);
  const [verticalExaggeration, setVerticalExaggeration] = useState<number>(1.8);
  const [useSatellite, setUseSatellite] = useState<boolean>(true);
  const [showContours, setShowContours] = useState<boolean>(true);
  const [showSpray, setShowSpray] = useState<boolean>(true);
  const [showVectors, setShowVectors] = useState<boolean>(true);
  const [showViviendas3D, setShowViviendas3D] = useState<boolean>(true);
  const [autoRotate, setAutoRotate] = useState<boolean>(false);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [isTranscoding, setIsTranscoding] = useState<boolean>(false);
  const [recordElapsedSec, setRecordElapsedSec] = useState<number>(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordTimerRef = useRef<number | null>(null);
  const cinematicRecRef = useRef<{ active: boolean; startMs: number; durationSec: number }>({
    active: false,
    startMs: 0,
    durationSec: 14,
  });

  const currentMinuteRef = useRef<number>(currentMinute);
  const isPlayingRef = useRef<boolean>(isPlaying);
  const playbackSpeedRef = useRef<number>(playbackSpeed);
  const exaggerationRef = useRef<number>(verticalExaggeration);
  const useSatelliteRef = useRef<boolean>(useSatellite);
  const showContoursRef = useRef<boolean>(showContours);
  const showSprayRef = useRef<boolean>(showSpray);
  const showVectorsRef = useRef<boolean>(showVectors);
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
    showSprayRef.current = showSpray;
  }, [showSpray]);
  useEffect(() => {
    showVectorsRef.current = showVectors;
  }, [showVectors]);
  useEffect(() => {
    showViviendasRef.current = showViviendas3D;
  }, [showViviendas3D]);
  useEffect(() => {
    autoRotateRef.current = autoRotate;
  }, [autoRotate]);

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

  const handleCloseModal = useCallback(() => {
    stopRecordingVideo();
    onClose();
  }, [onClose, stopRecordingVideo]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') handleCloseModal();
      if (e.key === ' ') {
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, handleCloseModal]);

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
        formData.append('video', rawBlob, `huayco.${chosen.ext}`);
        const res = await fetch(`${API_BASE}/predicciones/simulaciones/convertir_video_mp4/`, {
          method: 'POST',
          body: formData,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const mp4Blob = await res.blob();
        triggerDownload(mp4Blob, 'willai-huayco-3d.mp4');
      } catch {
        triggerDownload(rawBlob, `willai-huayco-3d.${chosen.ext}`);
      } finally {
        setIsTranscoding(false);
      }
    };

    const durationSec = 14;
    currentMinuteRef.current = 0;
    setCurrentMinute(0);
    setIsPlaying(true);
    cinematicRecRef.current = { active: true, startMs: performance.now(), durationSec };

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
  }, [data, isRecording, stopRecordingVideo]);

  // Duración real de descenso del huayco (evita minutos vacíos al final del slider)
  const effectiveDurationMin = useMemo(() => {
    if (!data) return 15;
    let maxArr = 0;
    const times = data.tiempo_arribo_min;
    const depths = data.profundidades_m;
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      if (t >= 0 && t <= data.horizonte_min && depths[i] >= 0.12 && t > maxArr) {
        maxArr = t;
      }
    }
    if (maxArr <= 0.5) return Math.min(15, data.horizonte_min);
    return Math.min(data.horizonte_min, Number((maxArr + 1.0).toFixed(1)));
  }, [data]);

  const effectiveDurationRef = useRef<number>(effectiveDurationMin);
  useEffect(() => {
    effectiveDurationRef.current = effectiveDurationMin;
  }, [effectiveDurationMin]);

  const quickMilestones = useMemo(() => {
    const d = effectiveDurationMin;
    return [0.25, 0.5, 0.75, 1.0].map((frac) => Number((d * frac).toFixed(1)));
  }, [effectiveDurationMin]);

  const liveTelemetry = useMemo(() => {
    if (!data) {
      return {
        affectedAreaM2: 0,
        affectedAreaHa: 0,
        maxDepthNow: 0,
        maxDetachmentNowM: 0,
        displacedVolNowM3: 0,
        impactedHouses: 0,
      };
    }
    const cellAreaM2 = data.cell_size_m * data.cell_size_m;
    let count = 0;
    let maxD = 0;
    let maxDetach = 0;
    let displacedVolM3 = 0;
    const tNow = currentMinute;
    const times = data.tiempo_arribo_min;
    const depths = data.profundidades_m;
    const deltas = data.delta_terreno_m;

    for (let i = 0; i < times.length; i++) {
      const tArr = times[i];
      if (tArr >= 0 && tArr <= tNow && depths[i] >= 0.12) {
        count++;
        if (depths[i] > maxD) maxD = depths[i];
        if (deltas) {
          const dtM = deltas[i];
          if (dtM < -0.05) {
            const ramp = Math.min(1, Math.max(0, (tNow - tArr) / 1.8));
            const curDrop = Math.abs(dtM) * ramp;
            if (curDrop > maxDetach) maxDetach = curDrop;
            displacedVolM3 += curDrop * cellAreaM2;
          }
        }
      }
    }

    const affectedAreaM2 = Math.round(count * cellAreaM2);
    const affectedAreaHa = Number((affectedAreaM2 / 10000).toFixed(2));
    let impactedHouses = 0;
    for (const v of data.viviendas) {
      if (v.tiempo_impacto_min !== null && tNow >= v.tiempo_impacto_min) {
        impactedHouses++;
      }
    }
    return {
      affectedAreaM2,
      affectedAreaHa,
      maxDepthNow: Number(maxD.toFixed(2)),
      maxDetachmentNowM: Number(maxDetach.toFixed(2)),
      displacedVolNowM3: Math.round(displacedVolM3),
      impactedHouses,
    };
  }, [data, currentMinute]);

  const setCameraPreset = useCallback((preset: 'orbital' | 'ravine' | 'top') => {
    const ref = cameraControlsRef.current;
    if (!ref) return;
    const { camera, controls } = ref;
    if (preset === 'orbital') {
      camera.position.set(74, 58, 76);
      controls.target.set(0, 6, 0);
    } else if (preset === 'ravine') {
      camera.position.set(-64, 28, 62);
      controls.target.set(0, 8, 0);
    } else {
      camera.position.set(0, 128, 0.1);
      controls.target.set(0, 0, 0);
    }
    controls.update();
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

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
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

    const ambientLight = new THREE.AmbientLight('#b8d0eb', 0.85);
    scene.add(ambientLight);
    const sunDir = new THREE.Vector3(0.5, 0.8, 0.35).normalize();
    const sunLight = new THREE.DirectionalLight('#f8fafc', 1.25);
    sunLight.position.copy(sunDir).multiplyScalar(140);
    scene.add(sunLight);

    const n = data.grid_size;
    const totalVerts = n * n;
    const elevRange = Math.max(1, data.max_elev_m - data.min_elev_m);
    const unitsPerMeter = WORLD_SIZE / Math.max(100, data.extent_m);
    const maxMin = Math.max(1, data.horizonte_min);

    // Pack DataTexture: R = arrival time, G = elevation, B = mud depth (0..4.5m), A = terrain delta (-5..+5m, 128 = 0.0m)
    const texBuffer = new Uint8Array(totalVerts * 4);
    const deltaArr = data.delta_terreno_m;
    for (let i = 0; i < totalVerts; i++) {
      const tArr = data.tiempo_arribo_min[i];
      const tNorm = tArr >= 0 && tArr <= maxMin ? tArr / maxMin : 1.15;
      const rVal = Math.max(0, Math.min(255, Math.round((tNorm / 1.2) * 255)));
      const gVal = Math.max(
        0,
        Math.min(255, Math.round(((data.elevaciones[i] - data.min_elev_m) / elevRange) * 255))
      );
      const bVal = Math.max(0, Math.min(255, Math.round((data.profundidades_m[i] / 4.5) * 255)));
      const rawDelta = deltaArr ? deltaArr[i] : 0;
      const aVal = Math.max(0, Math.min(255, Math.round(128 + rawDelta * 25.4)));
      texBuffer[i * 4] = rVal;
      texBuffer[i * 4 + 1] = gVal;
      texBuffer[i * 4 + 2] = bVal;
      texBuffer[i * 4 + 3] = aVal;
    }

    const dataTex = new THREE.DataTexture(texBuffer, n, n, THREE.RGBAFormat, THREE.UnsignedByteType);
    dataTex.magFilter = THREE.LinearFilter;
    dataTex.minFilter = THREE.LinearFilter;
    dataTex.wrapS = THREE.ClampToEdgeWrapping;
    dataTex.wrapT = THREE.ClampToEdgeWrapping;
    dataTex.needsUpdate = true;

    const placeholderSat = new THREE.DataTexture(new Uint8Array([38, 46, 44, 255]), 1, 1, THREE.RGBAFormat);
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
      uUnitsPerMeter: { value: unitsPerMeter },
      uExaggeration: { value: exaggerationRef.current },
      uSunDir: { value: sunDir },
    };

    let loadedSatTex: THREE.Texture | null = null;
    const texLoader = new THREE.TextureLoader();
    texLoader.setCrossOrigin('anonymous');
    texLoader.load(
      buildEsriSatelliteUrl(data.bounds_wgs84),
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
      () => setSatReady(false)
    );

    const terrainGeo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, n - 1, n - 1);
    terrainGeo.rotateX(-Math.PI / 2);
    const posAttr = terrainGeo.attributes.position as THREE.BufferAttribute;

    const terrainMat = new THREE.ShaderMaterial({
      vertexShader: HUAYCO_VERTEX_SHADER,
      fragmentShader: HUAYCO_FRAGMENT_SHADER,
      uniforms: terrainUniforms,
    });
    scene.add(new THREE.Mesh(terrainGeo, terrainMat));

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

    const getElevationY = (elevM: number, exag: number) =>
      (elevM - data.min_elev_m) * unitsPerMeter * exag;

    const normToWorldXZ = (nx: number, nz: number): [number, number] => [
      (nx - 0.5) * WORLD_SIZE,
      (nz - 0.5) * WORLD_SIZE,
    ];

    // Vector 3D Roads & Rivers
    const vectorsGroup = new THREE.Group();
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

    const rebuildVectors = (exag: number) => {
      while (vectorsGroup.children.length > 0) {
        const ch = vectorsGroup.children.pop();
        if (ch && ch instanceof THREE.Mesh) ch.geometry.dispose();
      }
      const addList = (
        list: Array<{ puntos: Array<[number, number, number]> }> | undefined,
        mat: THREE.Material,
        radius: number,
        liftY: number
      ) => {
        if (!list) return;
        for (const item of list) {
          if (!item.puntos || item.puntos.length < 2) continue;
          const pts = item.puntos.map(([nx, nz, ev]) => {
            const [wx, wz] = normToWorldXZ(nx, nz);
            return new THREE.Vector3(wx, getElevationY(ev, exag) + liftY, wz);
          });
          const curve = new THREE.CatmullRomCurve3(pts);
          const segs = Math.min(96, Math.max(8, pts.length * 2));
          vectorsGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, segs, radius, 5, false), mat));
        }
      };
      addList(data.vias_3d, roadMat, 0.22, 0.28);
      addList(data.rios_3d, riverMat, 0.22, 0.18);
    };
    vectorsGroup.visible = showVectorsRef.current;
    scene.add(vectorsGroup);

    // Ravine Activation Origin Marker (Cyan-Amber beacon)
    const origGroup = new THREE.Group();
    const [origX, origZ] = normToWorldXZ(data.origen.norm_x, data.origen.norm_z);
    const pinGeo = new THREE.CylinderGeometry(0.11, 0.11, 6.0, 10);
    const pinMat = new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.78 });
    const pinMesh = new THREE.Mesh(pinGeo, pinMat);
    pinMesh.position.y = 3.0;
    origGroup.add(pinMesh);

    const ringGeo = new THREE.RingGeometry(0.95, 1.45, 28);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#38bdf8',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.position.y = 0.3;
    origGroup.add(ringMesh);
    origGroup.position.set(origX, 0, origZ);
    scene.add(origGroup);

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
    const houseBeaconGeo = new THREE.CylinderGeometry(0.09, 0.09, 5.5, 8);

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

      const beaconMat = new THREE.MeshBasicMaterial({ color: '#ef4444', transparent: true, opacity: 0.8 });
      const beacon = new THREE.Mesh(houseBeaconGeo, beaconMat);
      beacon.position.y = 3.6;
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

    // Turbulent Surge Mist / Mud-Spray Particle System along moving wave front
    const sprayPos = new Float32Array(MAX_SPRAY_PARTICLES * 3);
    const spraySizes = new Float32Array(MAX_SPRAY_PARTICLES);
    const sprayAlphas = new Float32Array(MAX_SPRAY_PARTICLES);
    const sprayGeo = new THREE.BufferGeometry();
    sprayGeo.setAttribute('position', new THREE.BufferAttribute(sprayPos, 3));
    sprayGeo.setAttribute('aSize', new THREE.BufferAttribute(spraySizes, 1));
    sprayGeo.setAttribute('aAlpha', new THREE.BufferAttribute(sprayAlphas, 1));
    const sprayMat = new THREE.ShaderMaterial({
      vertexShader: SPRAY_VERTEX_SHADER,
      fragmentShader: SPRAY_FRAGMENT_SHADER,
      uniforms: {
        uColorInner: { value: new THREE.Color('#e2d5c3') },
        uColorOuter: { value: new THREE.Color('#8c6239') },
      },
      transparent: true,
      depthWrite: false,
    });
    const sprayPoints = new THREE.Points(sprayGeo, sprayMat);
    sprayPoints.frustumCulled = false;
    scene.add(sprayPoints);

    const sprays: SprayParticle[] = Array.from({ length: MAX_SPRAY_PARTICLES }, () => ({
      active: false,
      x: 0,
      y: -999,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      age: 0,
      maxAge: 1.4,
      baseSize: 3.0,
    }));

    const flowVertices: Array<{ idx: number; tArr: number }> = [];
    for (let r = 0; r < n; r += 2) {
      for (let c = 0; c < n; c += 2) {
        const idx = r * n + c;
        const tArr = data.tiempo_arribo_min[idx];
        if (tArr >= 0 && tArr <= maxMin && data.profundidades_m[idx] >= 0.15) {
          flowVertices.push({ idx, tArr });
        }
      }
    }

    let lastExag = -1;
    const applyExaggeration = (exag: number) => {
      for (let i = 0; i < totalVerts; i++) {
        posAttr.setY(i, getElevationY(data.elevaciones[i], exag));
      }
      posAttr.needsUpdate = true;
      terrainGeo.computeVertexNormals();
      terrainUniforms.uExaggeration.value = exag;

      skirtMesh.geometry.dispose();
      skirtMesh.geometry = buildSkirtGeometry();
      rebuildVectors(exag);

      origGroup.position.y = getElevationY(data.origen.elev_m, exag);
      for (const h of houseEntries) {
        h.group.position.y = getElevationY(h.elevM, exag);
      }
      lastExag = exag;
    };

    applyExaggeration(exaggerationRef.current);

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
    let frontPool: number[] = [];

    const animate = (nowMs: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, (nowMs - lastTimeMs) / 1000);
      lastTimeMs = nowMs;
      const clockSec = nowMs / 1000;

      if (Math.abs(lastExag - exaggerationRef.current) > 0.001) {
        applyExaggeration(exaggerationRef.current);
      }

      terrainUniforms.uUseSatellite.value = useSatelliteRef.current ? 1.0 : 0.0;
      terrainUniforms.uShowContours.value = showContoursRef.current ? 1.0 : 0.0;
      terrainUniforms.uTime.value = clockSec;
      vectorsGroup.visible = showVectorsRef.current;
      housesGroup.visible = showViviendasRef.current;
      sprayPoints.visible = showSprayRef.current;

      if (cinematicRecRef.current.active) {
        const elapsed = (nowMs - cinematicRecRef.current.startMs) / 1000;
        const dur = cinematicRecRef.current.durationSec;
        const prog = Math.max(0, Math.min(1, elapsed / dur));
        const eased = prog < 0.5 ? 2 * prog * prog : 1 - Math.pow(-2 * prog + 2, 2) / 2;
        const angle = 0.72 + eased * 2.25;
        const radius = 104 - eased * 22;
        const camY = 66 - eased * 22;
        camera.position.set(Math.cos(angle) * radius, camY, Math.sin(angle) * radius);
        controls.target.set(0, 6, 0);
        controls.autoRotate = false;

        const flowProg = Math.min(1, prog / 0.85);
        currentMinuteRef.current = flowProg * effectiveDurationRef.current;
        uiSyncAccum += dt;
        if (uiSyncAccum >= 0.08) {
          uiSyncAccum = 0;
          setCurrentMinute(currentMinuteRef.current);
        }
      } else {
        controls.autoRotate = autoRotateRef.current;
        controls.autoRotateSpeed = 0.7;

        if (isPlayingRef.current) {
          // Escala exacta: playbackSpeed=1 -> Tiempo Real (1s simulado = 1s real -> 1/60 min por seg)
          const simMinPerRealSec = playbackSpeedRef.current / 60.0;
          let nextMin = currentMinuteRef.current + dt * simMinPerRealSec;
          if (nextMin > effectiveDurationRef.current) nextMin = 0;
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

      const rScale = 1.0 + 0.2 * Math.sin(clockSec * 4.0);
      ringMesh.scale.set(rScale, rScale, 1);

      for (const h of houseEntries) {
        if (h.impactMin !== null && tNow >= h.impactMin) {
          h.bodyMat.color.set('#ef4444');
          h.roofMat.color.set('#fef08a');
          h.beacon.visible = true;
          h.beacon.scale.y = 0.85 + 0.25 * Math.sin(clockSec * 6);
        } else if (h.impactMin !== null && tNow >= h.impactMin - 8) {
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

      if (showSprayRef.current) {
        frontPool = [];
        for (let i = 0; i < flowVertices.length; i++) {
          const item = flowVertices[i];
          const age = tNow - item.tArr;
          if (age >= 0 && age <= 3.2) {
            frontPool.push(item.idx);
          }
        }
        const fLen = frontPool.length;
        for (let i = 0; i < MAX_SPRAY_PARTICLES; i++) {
          const p = sprays[i];
          p.age += dt;
          if (!p.active || p.age >= p.maxAge) {
            if (fLen > 0 && Math.random() < 0.5) {
              const vIdx = frontPool[Math.floor(Math.random() * fLen)];
              p.active = true;
              p.x = posAttr.getX(vIdx) + (Math.random() - 0.5) * 0.9;
              p.y = posAttr.getY(vIdx) + 0.4;
              p.z = posAttr.getZ(vIdx) + (Math.random() - 0.5) * 0.9;
              p.vx = (Math.random() - 0.5) * 1.4;
              p.vy = 1.6 + Math.random() * 1.8;
              p.vz = (Math.random() - 0.5) * 1.4;
              p.age = 0;
              p.maxAge = 0.7 + Math.random() * 0.8;
              p.baseSize = 2.6 + Math.random() * 2.2;
            } else {
              p.active = false;
              sprayAlphas[i] = 0;
              continue;
            }
          } else {
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.vy -= 2.8 * dt;
            p.z += p.vz * dt;
          }
          const life = p.age / p.maxAge;
          sprayPos[i * 3] = p.x;
          sprayPos[i * 3 + 1] = p.y;
          sprayPos[i * 3 + 2] = p.z;
          spraySizes[i] = p.baseSize * (0.8 + life * 1.1);
          sprayAlphas[i] = Math.sin(life * Math.PI) * 0.34;
        }
        (sprayGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (sprayGeo.attributes.aSize as THREE.BufferAttribute).needsUpdate = true;
        (sprayGeo.attributes.aAlpha as THREE.BufferAttribute).needsUpdate = true;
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
      while (vectorsGroup.children.length > 0) {
        const ch = vectorsGroup.children.pop();
        if (ch && ch instanceof THREE.Mesh) ch.geometry.dispose();
      }
      roadMat.dispose();
      riverMat.dispose();
      pinGeo.dispose();
      pinMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      houseBodyGeo.dispose();
      houseRoofGeo.dispose();
      houseBeaconGeo.dispose();
      houseEntries.forEach((h) => {
        h.bodyMat.dispose();
        h.roofMat.dispose();
        (h.beacon.material as THREE.Material).dispose();
      });
      sprayGeo.dispose();
      sprayMat.dispose();
      renderer.dispose();
      canvasRef.current = null;
      cameraControlsRef.current = null;
    };
  }, [isOpen, data]);

  if (!isOpen || !data) return null;

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 9992,
        background: 'radial-gradient(circle at 50% 35%, #16243a 0%, #0b1322 65%, #060b14 100%)',
        display: 'flex',
        flexDirection: 'column',
        color: '#f8fafc',
        fontFamily: 'var(--font-sans, Inter, system-ui, sans-serif)',
      }}
    >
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
          <div
            style={{
              pointerEvents: 'auto',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
              background: 'rgba(10, 18, 32, 0.80)',
              backdropFilter: 'blur(14px)',
              border: '1px solid rgba(56, 189, 248, 0.35)',
              borderRadius: '10px',
              padding: '7px 12px',
              boxShadow: '0 8px 28px rgba(0, 0, 0, 0.45)',
            }}
          >
            <Waves size={16} color="#38bdf8" />
            <span style={{ fontSize: '13px', fontWeight: 800, color: '#ffffff' }}>
              Simulación de Huayco 3D
            </span>
            <span
              style={{
                fontSize: '10px',
                fontWeight: 800,
                color: '#38bdf8',
                background: 'rgba(56, 189, 248, 0.18)',
                border: '1px solid rgba(56, 189, 248, 0.4)',
                padding: '1px 7px',
                borderRadius: '5px',
              }}
            >
              Quebrada {(data.extent_m / 1000).toFixed(2)} km
            </span>
            {data.factor_post_incendio > 1.05 && (
              <span
                style={{
                  fontSize: '10px',
                  fontWeight: 800,
                  color: '#fb923c',
                  background: 'rgba(234, 88, 12, 0.2)',
                  border: '1px solid rgba(249, 115, 22, 0.4)',
                  padding: '1px 7px',
                  borderRadius: '5px',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '4px',
                }}
              >
                <Flame size={11} /> Post-Incendio {data.factor_post_incendio}x
              </span>
            )}
          </div>

          <div
            style={{
              pointerEvents: 'auto',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              background: 'rgba(10, 18, 32, 0.80)',
              backdropFilter: 'blur(14px)',
              border: '1px solid rgba(255, 255, 255, 0.12)',
              borderRadius: '10px',
              padding: '5px 8px',
              boxShadow: '0 8px 28px rgba(0, 0, 0, 0.45)',
            }}
          >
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
            >
              <Satellite size={13} />
              Satélite {useSatellite && !satReady ? '...' : ''}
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
                background: !useSatellite ? 'rgba(217, 119, 6, 0.25)' : 'transparent',
                color: !useSatellite ? '#fbbf24' : '#94a3b8',
                border: !useSatellite ? '1px solid rgba(217, 119, 6, 0.5)' : '1px solid transparent',
              }}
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
            >
              <Compass size={13} /> Orbital
            </button>
            <button
              type="button"
              className="btn-admin btn-admin-outline"
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setCameraPreset('ravine')}
            >
              <Mountain size={13} /> Quebrada
            </button>
            <button
              type="button"
              className="btn-admin btn-admin-outline"
              style={{ fontSize: '11px', padding: '5px 8px' }}
              onClick={() => setCameraPreset('top')}
            >
              <Eye size={13} /> Planta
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
                <RefreshCw size={12} /> Optimizando MP4...
              </button>
            ) : !isRecording ? (
              <button
                type="button"
                onClick={startRecordingVideo}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '5px',
                  padding: '5px 10px',
                  borderRadius: '6px',
                  fontSize: '11px',
                  fontWeight: 700,
                  cursor: 'pointer',
                  background: 'linear-gradient(135deg, #0284c7, #0e7490)',
                  color: '#ffffff',
                  border: '1px solid rgba(56, 189, 248, 0.7)',
                }}
                title="Graba un video de 14s en MP4 compatible con WhatsApp"
              >
                <Video size={13} /> Grabar Video 3D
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
            >
              <X size={15} />
            </button>
          </div>
        </div>

        {/* Collapsible Minimal HUD */}
        {hudVisible && (
          <>
            <div
              style={{
                position: 'absolute',
                top: 72,
                left: 16,
                width: 254,
                background: 'rgba(10, 18, 32, 0.78)',
                backdropFilter: 'blur(14px)',
                border: '1px solid rgba(56, 189, 248, 0.22)',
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
                  AVANCE DEL HUAYCO
                </span>
                <span style={{ fontSize: '12px', fontWeight: 800, fontFamily: 'var(--font-mono)', color: '#38bdf8' }}>
                  {formatMinSec(currentMinute)}
                </span>
              </div>

              <div>
                <div style={{ fontSize: '20px', fontWeight: 800, color: '#ffffff', fontFamily: 'var(--font-mono)' }}>
                  {liveTelemetry.affectedAreaM2.toLocaleString('es-PE')} m²
                </div>
                <div style={{ fontSize: '11px', color: '#fbbf24', fontWeight: 700 }}>
                  {liveTelemetry.affectedAreaHa} ha cubiertas • Altura lodo: {liveTelemetry.maxDepthNow} m
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px', fontSize: '10.5px', paddingTop: '6px', borderTop: '1px solid rgba(255,255,255,0.08)' }}>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <CloudRain size={11} color="#38bdf8" /> Lluvia
                  </span>
                  <strong style={{ color: '#f8fafc' }}>{data.lluvia_mm_h} mm/h</strong>
                  <div style={{ fontSize: '9.5px', color: '#38bdf8' }}>72h: {data.lluvia_previa_72h_mm} mm</div>
                </div>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Gauge size={11} color="#fbbf24" /> Velocidad Máx.
                  </span>
                  <strong style={{ color: '#f8fafc' }}>
                    {data.velocidad_max_m_s} m/s ({Math.round(data.velocidad_max_m_s * 3.6)} km/h)
                  </strong>
                  <div style={{ fontSize: '9.5px', color: '#fbbf24' }}>Lodo máx {data.profundidad_max_m} m</div>
                </div>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Mountain size={11} color="#f97316" /> Desprendimiento
                  </span>
                  <strong style={{ color: '#fb923c', fontFamily: 'var(--font-mono)' }}>
                    -{liveTelemetry.maxDetachmentNowM.toFixed(1)} m
                  </strong>
                  <div style={{ fontSize: '9.5px', color: '#fdba74' }}>
                    Vol: {liveTelemetry.displacedVolNowM3.toLocaleString('es-PE')} m³
                  </div>
                </div>
                <div>
                  <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Home size={11} color={liveTelemetry.impactedHouses > 0 ? '#ef4444' : '#f59e0b'} /> Viviendas
                  </span>
                  <strong style={{ color: liveTelemetry.impactedHouses > 0 ? '#ef4444' : '#f8fafc' }}>
                    {liveTelemetry.impactedHouses} impacto / {data.viviendas.length}
                  </strong>
                  <div style={{ fontSize: '9.5px', color: '#94a3b8' }}>
                    DEM {Math.round(data.min_elev_m)}–{Math.round(data.max_elev_m)} m
                  </div>
                </div>
              </div>

              <div
                style={{
                  fontSize: '10px',
                  color: '#bae6fd',
                  background: 'rgba(2, 132, 199, 0.16)',
                  border: '1px solid rgba(56, 189, 248, 0.3)',
                  borderRadius: '6px',
                  padding: '6px 8px',
                  display: 'flex',
                  gap: '5px',
                  alignItems: 'flex-start',
                  lineHeight: 1.35,
                }}
              >
                <ShieldAlert size={13} color="#38bdf8" style={{ flexShrink: 0, marginTop: '1px' }} />
                <span>Evacuar en sentido lateral hacia <strong>zonas altas</strong> fuera del cauce.</span>
              </div>
            </div>

            <div
              style={{
                position: 'absolute',
                top: 72,
                right: 16,
                width: 220,
                background: 'rgba(10, 18, 32, 0.78)',
                backdropFilter: 'blur(14px)',
                border: '1px solid rgba(255, 255, 255, 0.11)',
                borderRadius: '10px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '9px',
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
                  <input type="checkbox" checked={showSpray} onChange={(e) => setShowSpray(e.target.checked)} />
                  <Waves size={12} color="#d6c2a8" />
                  <span>Turbulencia de Frente 3D</span>
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: '7px', cursor: 'pointer', color: '#e2e8f0' }}>
                  <input type="checkbox" checked={showVectors} onChange={(e) => setShowVectors(e.target.checked)} />
                  <Layers size={12} color="#f59e0b" />
                  <span>Carreteras y Ríos 3D</span>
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

              <div style={{ borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '8px', display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '10px', color: '#cbd5e1' }}>
                <div style={{ fontWeight: 700, color: '#94a3b8', letterSpacing: '0.05em' }}>DEFORMACIÓN DEL TERRENO</div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: 10, height: 10, borderRadius: '2px', background: '#7d4726', border: '1px solid #f97316', flexShrink: 0 }} />
                  <span>Desprendimiento / Socavación (-{data.profundidad_desprendimiento_max_m ?? 0} m)</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: 10, height: 10, borderRadius: '2px', background: '#381f12', border: '1px solid #d97706', flexShrink: 0 }} />
                  <span>Flujo y Deposición de Lodo (+{data.profundidad_max_m} m)</span>
                </div>
              </div>
            </div>
          </>
        )}

        {/* Floating Bottom Playback Bar */}
        <div
          style={{
            position: 'absolute',
            bottom: 16,
            left: '50%',
            transform: 'translateX(-50%)',
            width: 'min(900px, calc(100% - 32px))',
            background: 'rgba(10, 18, 32, 0.85)',
            backdropFilter: 'blur(16px)',
            border: '1px solid rgba(56, 189, 248, 0.25)',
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
                background: isPlaying ? '#0284c7' : '#d97706',
                borderColor: isPlaying ? '#38bdf8' : '#fbbf24',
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
              {[
                { spd: 1, label: 'Real 1x' },
                { spd: 10, label: '10x' },
                { spd: 30, label: '30x' },
              ].map(({ spd, label }) => (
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
                  title={spd === 1 ? 'Velocidad física real (1 segundo simulado = 1 segundo real)' : `Aceleración ${spd}x sobre tiempo real`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ flex: 1, minWidth: '180px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#38bdf8', fontWeight: 700, minWidth: '62px' }}>
              {formatMinSec(currentMinute)}
            </span>
            <input
              type="range"
              min={0}
              max={effectiveDurationMin}
              step={0.1}
              value={Math.min(effectiveDurationMin, currentMinute)}
              onChange={(e) => {
                const val = Number(e.target.value);
                setIsPlaying(false);
                setCurrentMinute(val);
                currentMinuteRef.current = val;
              }}
              style={{ flex: 1, accentColor: '#38bdf8', cursor: 'pointer' }}
            />
            <span style={{ fontSize: '10.5px', fontFamily: 'var(--font-mono)', color: '#94a3b8', minWidth: '58px' }}>
              {formatMinSec(effectiveDurationMin)}
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            {quickMilestones.map((minVal) => (
              <button
                key={minVal}
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setCurrentMinute(minVal);
                  currentMinuteRef.current = minVal;
                }}
                style={{
                  padding: '4px 7px',
                  fontSize: '10.5px',
                  fontWeight: 700,
                  borderRadius: '5px',
                  cursor: 'pointer',
                  background:
                    Math.abs(currentMinute - minVal) < 0.4
                      ? 'rgba(56, 189, 248, 0.25)'
                      : 'rgba(255, 255, 255, 0.05)',
                  color: Math.abs(currentMinute - minVal) < 0.4 ? '#38bdf8' : '#cbd5e1',
                  border:
                    Math.abs(currentMinute - minVal) < 0.4
                      ? '1px solid #38bdf8'
                      : '1px solid rgba(255, 255, 255, 0.1)',
                }}
              >
                {formatMinSec(minVal).replace(' 00s', '')}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
