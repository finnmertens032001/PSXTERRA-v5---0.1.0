/**
 * Pure world-anchored 3D cloud layout, altitude bands, LOD selection, and
 * flight-ceiling / camera-range math. ZERO Three.js imports (unit-testable).
 */

import { clamp, smoothstep } from '../../core/math';
import { hash1D, hash2D } from '../../core/noise';

export type CloudKind = 'stratus' | 'cumulus' | 'altocumulus' | 'cirrus' | 'cumulonimbus';
export type CloudLodBand = 'near' | 'impostor' | 'far';

export interface CloudBandRange {
  readonly minBaseM: number;
  readonly maxBaseM: number;
  readonly minTopM: number;
  readonly maxTopM: number;
}

/** Heights above local ground (m). */
export const CLOUD_ALTITUDE_BANDS: Readonly<Record<CloudKind, CloudBandRange>> = {
  stratus: { minBaseM: 200, maxBaseM: 1000, minTopM: 320, maxTopM: 1000 },
  cumulus: { minBaseM: 800, maxBaseM: 2000, minTopM: 1150, maxTopM: 3100 },
  altocumulus: { minBaseM: 2000, maxBaseM: 6000, minTopM: 2250, maxTopM: 6400 },
  cirrus: { minBaseM: 6000, maxBaseM: 10000, minTopM: 6150, maxTopM: 10000 },
  cumulonimbus: { minBaseM: 900, maxBaseM: 1650, minTopM: 6500, maxTopM: 10000 },
};

/** Square wrapping world domain (m) centered on world origin (0, 0) — never on cameraPos. */
export const CLOUD_DOMAIN_M = 28000;
export const CLOUD_HALF_DOMAIN_M = CLOUD_DOMAIN_M * 0.5;

/** Flight ceiling above local ground (m) so the player can fly well above 10 km cloud tops. */
export const CLOUD_FLIGHT_CEILING_ABOVE_GROUND_M = 12500;

/** Camera far clip distance (m) accommodating 10–12 km flight altitudes and distant 3D clouds. */
export const CLOUD_CAMERA_FAR_M = 68000;

/** Sky dome and starfield radii inside CLOUD_CAMERA_FAR_M. */
export const SKY_DOME_RADIUS_M = 58000;
export const STAR_FIELD_RADIUS_M = 48000;

/** LOD transition distances (m) with overlap bands for stable world-space dithering. */
export const CLOUD_LOD_NEAR_END_M = 7500;
export const CLOUD_LOD_IMPOSTOR_START_M = 6000;
export const CLOUD_LOD_IMPOSTOR_END_M = 18000;
export const CLOUD_LOD_FAR_START_M = 14500;

export interface CloudPuffSeed {
  ox: number;
  oy: number;
  oz: number;
  sx: number;
  sy: number;
  sz: number;
  rotY: number;
  shadeBias: number; // -0.15 bottom .. +0.18 crown
}

export interface WorldCloudAnchor {
  id: number;
  kind: CloudKind;
  /** World-space X anchor (m) before wind drift wrapping. */
  x: number;
  /** Base height above local ground (m). */
  baseY: number;
  /** Top height above local ground (m). */
  topY: number;
  /** World-space Z anchor (m) before wind drift wrapping. */
  z: number;
  /** Horizontal footprint radius (m). */
  radiusM: number;
  /** Wind drift multiplier (higher clouds move slightly differently). */
  windFactor: number;
  /** Rotation in radians around Y axis. */
  yaw: number;
  /** Threshold in [0..1] controlling when this cloud appears as coverage rises. */
  appearThreshold: number;
  puffs: CloudPuffSeed[];
}

export interface WorldCloudLayout {
  anchors: WorldCloudAnchor[];
  totalPuffs: number;
  countsByKind: Record<CloudKind, number>;
}

/** Wraps a world coordinate seamlessly into [-domainM/2, +domainM/2]. */
export function wrapCloudCoord(value: number, domainM = CLOUD_DOMAIN_M): number {
  const half = domainM * 0.5;
  const wrapped = (((value + half) % domainM) + domainM) % domainM;
  return wrapped - half;
}

/** Computes world-space position of an anchor after wind drift (never depends on cameraPos). */
export function evaluateCloudWorldPos(
  anchor: Pick<WorldCloudAnchor, 'x' | 'z' | 'baseY' | 'windFactor'>,
  windOffsetX: number,
  windOffsetZ: number,
  baseGroundY: number,
  domainM = CLOUD_DOMAIN_M,
): { x: number; y: number; z: number } {
  return {
    x: wrapCloudCoord(anchor.x + windOffsetX * anchor.windFactor, domainM),
    y: baseGroundY + anchor.baseY,
    z: wrapCloudCoord(anchor.z + windOffsetZ * anchor.windFactor, domainM),
  };
}

/** Flight ceiling (m) above local ground so players can fly above 10 km cloud tops. */
export function computeCloudFlightCeiling(localGroundY: number): number {
  return Math.max(CLOUD_FLIGHT_CEILING_ABOVE_GROUND_M, localGroundY + CLOUD_FLIGHT_CEILING_ABOVE_GROUND_M);
}

/** Dynamically raises camera.near at high altitude to preserve depth precision across 68 km far plane. */
export function resolveCloudCameraNearFar(altAboveGroundM: number): { near: number; far: number } {
  const t = smoothstep(250, 6000, Math.max(0, altAboveGroundM));
  return {
    near: 0.55 + t * 5.45, // 0.55 m near ground -> 6.0 m high above clouds
    far: CLOUD_CAMERA_FAR_M,
  };
}

/** Scales flight speed smoothly above 300 m so climbing to 10 km clouds feels responsive without altering low flight. */
export function resolveCloudFlySpeed(baseSpeedMps: number, altAboveGroundM: number): number {
  const boostT = smoothstep(300, 3500, Math.max(0, altAboveGroundM));
  return baseSpeedMps * (1 + boostT * 3.4);
}

/** Returns primary LOD band for a cloud at horizontal distance distM. */
export function selectCloudLod(distM: number): CloudLodBand {
  if (distM < CLOUD_LOD_IMPOSTOR_START_M) return 'near';
  if (distM < CLOUD_LOD_FAR_START_M) return 'impostor';
  return 'far';
}

/** Computes organic, jittered non-grid (x, z) coordinates inside [-half, +half]. */
function sampleJitteredPos(idx: number, total: number, seed: number, half: number): { x: number; z: number } {
  // Golden-angle spiral base + multi-hash perturbation avoids any square grid or rows
  const frac = (idx + 0.37 + (hash1D(idx, seed + 11) - 0.5) * 0.45) / Math.max(1, total);
  const r = Math.sqrt(clamp(frac, 0.01, 1)) * half * 0.96;
  const angle = idx * 2.399963229728653 + (hash1D(idx, seed + 29) - 0.5) * 1.15;
  const jx = (hash2D(idx, 1, seed + 47) - 0.5) * 1900;
  const jz = (hash2D(idx, 2, seed + 61) - 0.5) * 1900;
  return {
    x: wrapCloudCoord(Math.cos(angle) * r + jx),
    z: wrapCloudCoord(Math.sin(angle) * r + jz),
  };
}

function buildClusterPuffs(
  kind: CloudKind,
  radiusM: number,
  heightM: number,
  seed: number,
): CloudPuffSeed[] {
  const puffs: CloudPuffSeed[] = [];

  if (kind === 'stratus') {
    const count = 4 + Math.floor(hash1D(seed, 101) * 3);
    for (let i = 0; i < count; i++) {
      const a = hash1D(i, seed + 13) * Math.PI * 2;
      const d = hash1D(i, seed + 31) * radiusM * 0.65;
      const sx = radiusM * (0.42 + hash1D(i, seed + 43) * 0.38);
      const sz = radiusM * (0.34 + hash1D(i, seed + 59) * 0.36);
      const sy = Math.max(45, heightM * (0.45 + hash1D(i, seed + 71) * 0.35));
      puffs.push({
        ox: Math.cos(a) * d,
        oy: (hash1D(i, seed + 83) - 0.5) * heightM * 0.25 + sy * 0.5,
        oz: Math.sin(a) * d,
        sx,
        sy,
        sz,
        rotY: hash1D(i, seed + 97) * Math.PI * 2,
        shadeBias: -0.06 + (hash1D(i, seed + 109) - 0.5) * 0.08,
      });
    }
    return puffs;
  }

  if (kind === 'cumulus') {
    const count = 6 + Math.floor(hash1D(seed, 211) * 4);
    for (let i = 0; i < count; i++) {
      const isCrown = i >= count - 2;
      const a = hash1D(i, seed + 19) * Math.PI * 2;
      const d = (isCrown ? 0.12 + hash1D(i, seed + 23) * 0.28 : 0.22 + hash1D(i, seed + 37) * 0.55) * radiusM;
      const sx = radiusM * (isCrown ? 0.30 + hash1D(i, seed + 41) * 0.20 : 0.36 + hash1D(i, seed + 53) * 0.24);
      const sz = radiusM * (isCrown ? 0.28 + hash1D(i, seed + 67) * 0.18 : 0.32 + hash1D(i, seed + 79) * 0.22);
      const sy = heightM * (isCrown ? 0.34 + hash1D(i, seed + 89) * 0.22 : 0.24 + hash1D(i, seed + 103) * 0.18);
      const oy = isCrown
        ? heightM * (0.48 + hash1D(i, seed + 113) * 0.26)
        : heightM * (0.14 + hash1D(i, seed + 127) * 0.16);
      puffs.push({
        ox: Math.cos(a) * d,
        oy,
        oz: Math.sin(a) * d,
        sx,
        sy,
        sz,
        rotY: hash1D(i, seed + 137) * Math.PI * 2,
        shadeBias: isCrown ? 0.16 : -0.10 + (oy / Math.max(1, heightM)) * 0.18,
      });
    }
    return puffs;
  }

  if (kind === 'altocumulus') {
    const count = 4 + Math.floor(hash1D(seed, 313) * 3);
    for (let i = 0; i < count; i++) {
      const a = hash1D(i, seed + 17) * Math.PI * 2;
      const d = hash1D(i, seed + 29) * radiusM * 0.62;
      const sx = radiusM * (0.34 + hash1D(i, seed + 47) * 0.26);
      const sz = radiusM * (0.28 + hash1D(i, seed + 61) * 0.24);
      const sy = Math.max(70, heightM * (0.42 + hash1D(i, seed + 73) * 0.28));
      puffs.push({
        ox: Math.cos(a) * d,
        oy: hash1D(i, seed + 87) * heightM * 0.35 + sy * 0.4,
        oz: Math.sin(a) * d,
        sx,
        sy,
        sz,
        rotY: hash1D(i, seed + 99) * Math.PI * 2,
        shadeBias: 0.04 + (hash1D(i, seed + 111) - 0.5) * 0.1,
      });
    }
    return puffs;
  }

  if (kind === 'cumulonimbus') {
    // Broad flat base + vertical towering column + spreading anvil crown reaching up to 10 km
    const tiers = 5;
    for (let t = 0; t < tiers; t++) {
      const hFrac = t / (tiers - 1);
      const count = t === 0 ? 4 : t === tiers - 1 ? 5 : 3;
      const ringSpread =
        t === 0 ? radiusM * 0.55 : t === tiers - 1 ? radiusM * 0.85 : radiusM * (0.28 + (1 - hFrac) * 0.18);
      for (let i = 0; i < count; i++) {
        const a = (i / count) * Math.PI * 2 + hash1D(t * 17 + i, seed + 21) * 0.9;
        const d = (0.25 + hash1D(t * 23 + i, seed + 33) * 0.75) * ringSpread;
        const sx =
          radiusM *
          (t === tiers - 1 ? 0.44 + hash1D(i, seed + 45) * 0.24 : 0.36 + hash1D(t * 13 + i, seed + 55) * 0.20);
        const sz =
          radiusM *
          (t === tiers - 1 ? 0.38 + hash1D(i, seed + 65) * 0.22 : 0.34 + hash1D(t * 19 + i, seed + 75) * 0.18);
        const sy = heightM * (t === tiers - 1 ? 0.10 : 0.18 + hash1D(t * 11 + i, seed + 85) * 0.06);
        puffs.push({
          ox: Math.cos(a) * d,
          oy: hFrac * heightM * 0.88 + sy * 0.3,
          oz: Math.sin(a) * d,
          sx,
          sy,
          sz,
          rotY: hash1D(t * 31 + i, seed + 95) * Math.PI * 2,
          shadeBias: t === 0 ? -0.18 : t === tiers - 1 ? 0.18 : -0.04 + hFrac * 0.16,
        });
      }
    }
    return puffs;
  }

  return puffs;
}

/** Builds deterministic, irregular world-anchored cloud anchors across all altitude layers. */
export function buildWorldCloudLayout(seed = 4111): WorldCloudLayout {
  const anchors: WorldCloudAnchor[] = [];
  const countsByKind: Record<CloudKind, number> = {
    stratus: 0,
    cumulus: 0,
    altocumulus: 0,
    cirrus: 0,
    cumulonimbus: 0,
  };
  let id = 1;
  let totalPuffs = 0;

  const addBatch = (
    kind: CloudKind,
    count: number,
    baseSeed: number,
    minR: number,
    maxR: number,
    windFactor: number,
  ) => {
    const band = CLOUD_ALTITUDE_BANDS[kind];
    for (let i = 0; i < count; i++) {
      const s = baseSeed + i * 97;
      const pos = sampleJitteredPos(i, count, s, CLOUD_HALF_DOMAIN_M);
      const baseY = band.minBaseM + hash1D(i, s + 3) * (band.maxBaseM - band.minBaseM);
      const rawHeight =
        kind === 'cumulonimbus'
          ? 5600 + hash1D(i, s + 7) * 2900
          : kind === 'cumulus'
            ? 320 + hash1D(i, s + 7) * 760
            : kind === 'altocumulus'
              ? 180 + hash1D(i, s + 7) * 280
              : 100 + hash1D(i, s + 7) * 220;
      const topY = Math.min(band.maxTopM, baseY + rawHeight);
      const radiusM = minR + hash1D(i, s + 15) * (maxR - minR);
      const puffs = buildClusterPuffs(kind, radiusM, Math.max(80, topY - baseY), s + 31);
      // Stagger appear thresholds so coverage slider adds/removes clouds naturally
      const appearThreshold =
        kind === 'cumulonimbus'
          ? 0.42 + hash1D(i, s + 41) * 0.42
          : kind === 'stratus'
            ? 0.25 + hash1D(i, s + 41) * 0.65
            : hash1D(i, s + 41) * 0.88;
      anchors.push({
        id: id++,
        kind,
        x: pos.x,
        baseY,
        topY,
        z: pos.z,
        radiusM,
        windFactor,
        yaw: hash1D(i, s + 53) * Math.PI * 2,
        appearThreshold,
        puffs,
      });
      countsByKind[kind]++;
      totalPuffs += puffs.length;
    }
  };

  // Fog / low stratus (0.2 - 1.0 km)
  addBatch('stratus', 18, seed + 1009, 520, 1250, 0.72);
  // Main fair-weather cumulus field (base 0.8 - 2.0 km)
  addBatch('cumulus', 64, seed + 2027, 360, 1050, 1.0);
  // Mid-altitude altocumulus banks (2 - 6 km)
  addBatch('altocumulus', 42, seed + 3049, 480, 1180, 1.18);
  // Rare towering cumulonimbus anvil stacks (base ~1.1 km, tops up to 10 km)
  addBatch('cumulonimbus', 5, seed + 4073, 780, 1380, 0.92);

  return { anchors, totalPuffs, countsByKind };
}
