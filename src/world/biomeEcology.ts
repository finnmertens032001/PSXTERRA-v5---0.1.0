/**
 * Pure biome, temperature/moisture, forest-type, edge-to-core distance transform,
 * and safe player spawn helpers. ZERO Three.js or DOM imports.
 */

import { clamp, lerp, smoothstep } from '../core/math';
import { fbm2D, hash1D } from '../core/noise';
import {
  computeAlpineZoneWeights,
  computeLocalTreeLineM,
  sampleKrummholzPatchNoise,
} from './alpineZones';
import {
  BANK_GRAVEL,
  BANK_MUD,
  BANK_REEDS,
  BANK_SAND,
  BIOME_FOREST,
  BIOME_GRASS,
  BIOME_ROCK,
  BIOME_SAND,
  BIOME_SOIL,
  BIOME_WATER,
  type BakedSunnyGladeSite,
  type BankCode,
  type BiomeCode,
  type MapEcologySnapshot,
} from '../terrain/mapTypes';

export const FOREST_TYPE_NONE = 0;
export const FOREST_TYPE_BOREAL = 1;
export const FOREST_TYPE_PINE_HEATH = 2;
export const FOREST_TYPE_MIXED = 3;
export const FOREST_TYPE_BROADLEAF = 4;
export const FOREST_TYPE_ALPINE = 5;
export const FOREST_TYPE_RIPARIAN = 6;
export const FOREST_TYPE_SUNNY_GLADE = 7;

export type ForestTypeCode =
  | typeof FOREST_TYPE_NONE
  | typeof FOREST_TYPE_BOREAL
  | typeof FOREST_TYPE_PINE_HEATH
  | typeof FOREST_TYPE_MIXED
  | typeof FOREST_TYPE_BROADLEAF
  | typeof FOREST_TYPE_ALPINE
  | typeof FOREST_TYPE_RIPARIAN
  | typeof FOREST_TYPE_SUNNY_GLADE;

export interface ForestTypeMeta {
  code: ForestTypeCode;
  label: string;
  /** RGB for mid-density Biome View */
  rgb: readonly [number, number, number];
  /** RGB for sparse outer edge */
  edgeRgb: readonly [number, number, number];
  /** RGB for dense interior core */
  coreRgb: readonly [number, number, number];
}

export const FOREST_TYPE_META: Record<ForestTypeCode, ForestTypeMeta> = {
  [FOREST_TYPE_NONE]: {
    code: FOREST_TYPE_NONE,
    label: 'Open Ground',
    rgb: [130, 146, 92],
    edgeRgb: [130, 146, 92],
    coreRgb: [130, 146, 92],
  },
  [FOREST_TYPE_BOREAL]: {
    code: FOREST_TYPE_BOREAL,
    label: 'Boreal Taiga',
    rgb: [46, 84, 58],
    edgeRgb: [94, 128, 86],
    coreRgb: [22, 52, 34],
  },
  [FOREST_TYPE_PINE_HEATH]: {
    code: FOREST_TYPE_PINE_HEATH,
    label: 'Dry Pine Heath',
    rgb: [76, 102, 56],
    edgeRgb: [122, 138, 82],
    coreRgb: [46, 70, 34],
  },
  [FOREST_TYPE_MIXED]: {
    code: FOREST_TYPE_MIXED,
    label: 'Mixed Woods',
    rgb: [64, 106, 52],
    edgeRgb: [112, 144, 82],
    coreRgb: [34, 68, 28],
  },
  [FOREST_TYPE_BROADLEAF]: {
    code: FOREST_TYPE_BROADLEAF,
    label: 'Broadleaf Forest',
    rgb: [96, 118, 46],
    edgeRgb: [142, 152, 82],
    coreRgb: [58, 76, 24],
  },
  [FOREST_TYPE_ALPINE]: {
    code: FOREST_TYPE_ALPINE,
    label: 'Alpine Krummholz',
    rgb: [72, 104, 88],
    edgeRgb: [112, 134, 114],
    coreRgb: [44, 72, 60],
  },
  [FOREST_TYPE_RIPARIAN]: {
    code: FOREST_TYPE_RIPARIAN,
    label: 'Riparian Fringe',
    rgb: [88, 126, 76],
    edgeRgb: [124, 150, 100],
    coreRgb: [58, 92, 50],
  },
  [FOREST_TYPE_SUNNY_GLADE]: {
    code: FOREST_TYPE_SUNNY_GLADE,
    label: 'Sunny Glade',
    rgb: [198, 212, 86],
    edgeRgb: [148, 174, 72],
    coreRgb: [224, 228, 108],
  },
};

export interface BiomeLegendItem {
  label: string;
  rgb: readonly [number, number, number];
}

export const BIOME_VIEW_LEGEND: readonly BiomeLegendItem[] = [
  { label: 'Water', rgb: [44, 98, 156] },
  { label: 'Beach / Shore', rgb: [198, 178, 126] },
  { label: 'Reeds / Mud', rgb: [118, 128, 74] },
  { label: 'Meadow / Clearing', rgb: [132, 154, 82] },
  { label: 'Sunny Glade (Rare)', rgb: FOREST_TYPE_META[FOREST_TYPE_SUNNY_GLADE].rgb },
  { label: 'Riparian Fringe', rgb: FOREST_TYPE_META[FOREST_TYPE_RIPARIAN].rgb },
  { label: 'Broadleaf', rgb: FOREST_TYPE_META[FOREST_TYPE_BROADLEAF].rgb },
  { label: 'Mixed Woods', rgb: FOREST_TYPE_META[FOREST_TYPE_MIXED].rgb },
  { label: 'Pine Heath', rgb: FOREST_TYPE_META[FOREST_TYPE_PINE_HEATH].rgb },
  { label: 'Boreal Taiga', rgb: FOREST_TYPE_META[FOREST_TYPE_BOREAL].rgb },
  { label: 'Alpine Pine', rgb: FOREST_TYPE_META[FOREST_TYPE_ALPINE].rgb },
  { label: 'Rock / Scree', rgb: [134, 130, 124] },
  { label: 'Sand / Dry Ground', rgb: [204, 188, 138] },
];

/** Ordered list of forest types encoded inside the 6-channel typeWeights array. */
export const FOREST_WEIGHT_TYPES: readonly ForestTypeCode[] = [
  FOREST_TYPE_BOREAL,
  FOREST_TYPE_PINE_HEATH,
  FOREST_TYPE_MIXED,
  FOREST_TYPE_BROADLEAF,
  FOREST_TYPE_ALPINE,
  FOREST_TYPE_RIPARIAN,
];
export const FOREST_WEIGHT_COUNT = 6;

/**
 * Normalized ground-floor tint RGB (centered near 1.0) per forest type so ground colours
 * and undergrowth blend over the exact same 100-200 m zones as the trees.
 */
export const FOREST_TYPE_GROUND_TINTS: Readonly<Record<ForestTypeCode, readonly [number, number, number]>> = {
  [FOREST_TYPE_NONE]: [1.0, 1.0, 1.0],
  [FOREST_TYPE_BOREAL]: [0.76, 0.90, 0.78],     // cool mossy spruce floor
  [FOREST_TYPE_PINE_HEATH]: [1.14, 0.98, 0.72], // dry sandy pine-needle heath
  [FOREST_TYPE_MIXED]: [0.95, 1.00, 0.86],      // rich mixed humus
  [FOREST_TYPE_BROADLEAF]: [1.12, 1.02, 0.74],  // warm golden leaf litter
  [FOREST_TYPE_ALPINE]: [0.84, 0.92, 0.88],     // pale lichen & alpine moss
  [FOREST_TYPE_RIPARIAN]: [0.84, 1.06, 0.76],   // lush damp riverbank greens
  [FOREST_TYPE_SUNNY_GLADE]: [1.18, 1.22, 0.78],
};

/** Deterministic integer seed derived from map coordinates. */
export function computeBiomeSeed(lat: number, lon: number): number {
  const a = Math.round(lat * 10000) | 0;
  const b = Math.round(lon * 10000) | 0;
  let h = (Math.imul(a, 374761393) + Math.imul(b, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

/**
 * Smooth spatial scale factor for biome sizing:
 * - 1.0 on 4-7 km maps (regions 400-1500 m, meadows 150-600 m, edges 60-180 m, glades 80-220 m)
 * - Scales down gracefully on 1-2 km maps (~0.38 at 1 km, ~0.56 at 2 km).
 */
export function computeBiomeScaleFactor(sizeM: number): number {
  return clamp(sizeM / 3600, 0.36, 1.0);
}

/** Two-stage domain-warped FBM in [0, 1] for organic bays, fingers, and non-linear borders. */
export function domainWarpedFbm(
  x: number,
  z: number,
  freq: number,
  warpAmpM: number,
  seed: number,
  octaves = 3,
): number {
  const wf = freq * 1.15;
  const wx = x + (fbm2D(x * wf, z * wf, 2, seed + 17) - 0.5) * 2.0 * warpAmpM;
  const wz = z + (fbm2D(x * wf + 19.3, z * wf - 11.7, 2, seed + 53) - 0.5) * 2.0 * warpAmpM;
  return fbm2D(wx * freq, wz * freq, octaves, seed);
}

/**
 * Irregular domain-warped normalized distance for a Sunny Glade site.
 * < 1.0 inside clearing, ~1.0..1.45 framing rim.
 */
export function computeIrregularGladeNormDist(
  wx: number,
  wz: number,
  site: BakedSunnyGladeSite,
): number {
  const dx = wx - site.cx;
  const dz = wz - site.cz;
  const ca = Math.cos(site.angle);
  const sa = Math.sin(site.angle);
  const lx = dx * ca + dz * sa;
  const lz = (-dx * sa + dz * ca) / Math.max(0.65, site.aspect);
  const r = Math.hypot(lx, lz);
  if (r < 1e-4) return 0;

  // Domain-warped polar/cartesian modulation gives coves, bays, and tongues with zero circular stamp feel
  const seed = 9500 + (site.id * 97) | 0;
  const theta = Math.atan2(lz, lx);
  const warpX = lx * 0.0085 + site.id * 3.1;
  const warpZ = lz * 0.0085 - site.id * 2.3;
  const nWarp = fbm2D(warpX, warpZ, 2, seed);
  const lobe =
    0.10 * Math.sin(theta * 3.0 + site.id * 1.7) +
    0.07 * Math.cos(theta * 5.0 - site.id * 2.9) +
    0.04 * Math.sin(theta * 7.0 + site.id * 0.9);
  const wobble = clamp(1.0 + lobe + (nWarp - 0.5) * 0.34, 0.72, 1.32);
  return r / Math.max(12, site.radiusM * wobble);
}

/**
 * Variable forest-edge transition width (60-180 m at full scale, scaled for 1-2 km maps),
 * varying smoothly along the forest perimeter from domain-warped seed noise.
 */
export function computeVariableEdgeWidthM(
  wx: number,
  wz: number,
  scale = 1.0,
  seed = 4109,
): number {
  const n = domainWarpedFbm(wx, wz, 0.0018 / Math.max(0.35, scale), 95 * scale, seed + 311, 2);
  // Gently expand variance across [0..1] so real borders sweep between 60 m and 180 m
  const t = clamp(smoothstep(0.22, 0.78, n), 0, 1);
  return lerp(60, 180, t) * scale;
}

/**
 * Smooth edge-to-core multiplier for forest canopy density.
 * Outer forest edge sits sparse (~0.16) so players can weave through openings,
 * deepening smoothly toward full density (1.0) well inside the stand.
 */
export function computeEdgeDensityFactor(distToEdgeM: number, fullCoreDistM = 68): number {
  if (distToEdgeM <= 0) return 0;
  const t = clamp(distToEdgeM / Math.max(8, fullCoreDistM), 0, 1);
  // Smoothstep blend + gentle sparse floor so immediate edge cells still spawn scattered trees
  const s = t * t * (3 - 2 * t);
  return lerp(0.16, 1.0, s);
}

export interface ForestEdgeProfile {
  /** 0..1 canopy density multiplier (fades inside forest and trails into lone/grouped meadow trees). */
  densityFactor: number;
  /** 0..1 tree height/age multiplier (1.0 mature core -> short saplings at edge & apron). */
  heightFactor: number;
  /** 0..1 shrub & undergrowth intensity (peaks along edge skirt & sapling belt). */
  shrubFactor: number;
  /** True when outside the core forest boundary (outer sapling/shrub/lone-tree apron). */
  isApron: boolean;
}

/**
 * Computes paired density, tree height/age, and shrub factors from a SIGNED distance
 * to the forest edge (>0 inside forest core, <0 outside in the meadow apron).
 */
export function computeForestEdgeProfile(
  signedDistM: number,
  edgeWidthM: number,
  groupNoise01 = 0.5,
  scale = 1.0,
): ForestEdgeProfile {
  const w = Math.max(14, edgeWidthM);

  if (signedDistM >= w) {
    // Mature deep core
    return { densityFactor: 1.0, heightFactor: 1.0, shrubFactor: 0.72, isApron: false };
  }

  if (signedDistM >= 0) {
    // Inner transition zone (60-180 m wide at full scale):
    // density drops smoothly, spacing grows, trees become shorter & younger, shrubs thicken outward.
    const t = clamp(signedDistM / w, 0, 1);
    const s = t * t * (3 - 2 * t);
    const densityFactor = lerp(0.14, 1.0, Math.pow(s, 1.15));
    const heightFactor = lerp(0.28, 1.0, smoothstep(0.0, 0.90, t));
    const shrubFactor = lerp(0.88, 0.60, t);
    return { densityFactor, heightFactor, shrubFactor, isApron: false };
  }

  // Outer apron beyond the core forest edge: saplings & shrubs fading into lone trees & small groups
  const distOut = -signedDistM;
  const apronMaxM = Math.max(22 * scale, w * 0.62);
  if (distOut >= apronMaxM) {
    // Far open meadow: rare lone tree or small seed-driven copse
    if (groupNoise01 > 0.74) {
      const gT = smoothstep(0.74, 0.92, groupNoise01);
      return {
        densityFactor: lerp(0.03, 0.14, gT),
        heightFactor: lerp(0.42, 0.74, gT),
        shrubFactor: lerp(0.32, 0.58, gT),
        isApron: true,
      };
    }
    return { densityFactor: 0, heightFactor: 0.25, shrubFactor: 0.24, isApron: true };
  }

  const a = 1.0 - distOut / apronMaxM; // 1 at edge, 0 at end of apron
  if (a > 0.48) {
    // Saplings & dense shrubs hugging the warped forest edge
    const st = (a - 0.48) / 0.52;
    return {
      densityFactor: lerp(0.032, 0.13, st * st),
      heightFactor: lerp(0.16, 0.30, st),
      shrubFactor: lerp(0.46, 0.84, st),
      isApron: true,
    };
  }

  // Outer scattered lone trees and small groups in the grass
  const ot = a / 0.48;
  const copseBoost = smoothstep(0.58, 0.84, groupNoise01);
  const loneBase = 0.008 + 0.024 * ot * ot;
  return {
    densityFactor: clamp(loneBase + copseBoost * 0.13 * (0.45 + 0.55 * ot), 0, 0.18),
    heightFactor: lerp(0.24, 0.54, copseBoost * 0.65 + (1 - ot) * 0.25),
    shrubFactor: lerp(0.24, 0.52, ot * 0.6 + copseBoost * 0.4),
    isApron: true,
  };
}

/**
 * Two-pass chamfer distance transform on a square grid.
 * Returns distance in meters from each forest cell (mask[i] > 0) to the nearest non-forest cell.
 * O(N^2), ~1 ms for 128x128 in V8.
 */
export function computeForestEdgeDistanceM(
  isForest: Uint8Array,
  size: number,
  cellM: number,
): Float32Array {
  const total = size * size;
  const dist = new Float32Array(total);
  const INF = 1e6;
  const ortho = cellM;
  const diag = cellM * 1.41421356;

  // Treat map borders as slightly open forest edge only when non-forest is adjacent;
  // interior non-forest cells start at 0 distance.
  for (let i = 0; i < total; i++) {
    dist[i] = isForest[i] > 0 ? INF : 0;
  }

  // Forward pass (top-left -> bottom-right)
  for (let z = 0; z < size; z++) {
    const row = z * size;
    for (let x = 0; x < size; x++) {
      const i = row + x;
      let d = dist[i];
      if (d === 0) continue;
      if (x > 0) {
        const c = dist[i - 1] + ortho;
        if (c < d) d = c;
      }
      if (z > 0) {
        const c = dist[i - size] + ortho;
        if (c < d) d = c;
        if (x > 0) {
          const cd = dist[i - size - 1] + diag;
          if (cd < d) d = cd;
        }
        if (x + 1 < size) {
          const cd = dist[i - size + 1] + diag;
          if (cd < d) d = cd;
        }
      }
      dist[i] = d;
    }
  }

  // Backward pass (bottom-right -> top-left)
  for (let z = size - 1; z >= 0; z--) {
    const row = z * size;
    for (let x = size - 1; x >= 0; x--) {
      const i = row + x;
      let d = dist[i];
      if (d === 0) continue;
      if (x + 1 < size) {
        const c = dist[i + 1] + ortho;
        if (c < d) d = c;
      }
      if (z + 1 < size) {
        const c = dist[i + size] + ortho;
        if (c < d) d = c;
        if (x + 1 < size) {
          const cd = dist[i + size + 1] + diag;
          if (cd < d) d = cd;
        }
        if (x > 0) {
          const cd = dist[i + size - 1] + diag;
          if (cd < d) d = cd;
        }
      }
      dist[i] = d;
    }
  }

  // Clamp maps that are 100% forest with no clearing cells so they don't stay at INF
  const maxReasonable = size * cellM * 0.5;
  for (let i = 0; i < total; i++) {
    if (dist[i] > maxReasonable) dist[i] = maxReasonable;
  }
  return dist;
}

/**
 * Signed chamfer distance in metres to the forest edge:
 * > 0 inside forest cells, < 0 outside in open ground/meadow apron.
 */
export function computeSignedForestEdgeDistanceM(
  isForest: Uint8Array,
  size: number,
  cellM: number,
): Float32Array {
  const inside = computeForestEdgeDistanceM(isForest, size, cellM);
  const invMask = new Uint8Array(isForest.length);
  for (let i = 0; i < isForest.length; i++) {
    invMask[i] = isForest[i] > 0 ? 0 : 1;
  }
  const outside = computeForestEdgeDistanceM(invMask, size, cellM);
  const signed = new Float32Array(isForest.length);
  for (let i = 0; i < isForest.length; i++) {
    signed[i] = isForest[i] > 0 ? inside[i] : -outside[i];
  }
  return signed;
}

/**
 * Removes tiny non-water biome patches smaller than minPatchAreaM2 (default ~150 m diameter)
 * by merging each into its most frequent touching non-water biome neighbour.
 * Protected cells (e.g. narrow riverbank/shore strips) are never merged away.
 */
export function removeSmallBiomePatches(
  biomeMask: Uint8Array,
  size: number,
  cellM: number,
  minPatchAreaM2: number,
  protectedMask?: Uint8Array,
): Uint8Array<ArrayBuffer> {
  const total = size * size;
  const out = new Uint8Array(biomeMask);
  const minCells = Math.max(2, Math.round(minPatchAreaM2 / Math.max(1, cellM * cellM)));
  if (minCells <= 2) return out;

  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  const neighborCounts = new Int32Array(8);
  const component: number[] = [];

  for (let start = 0; start < total; start++) {
    if (visited[start]) continue;
    const code = out[start];
    if (code === BIOME_WATER) {
      visited[start] = 1;
      continue;
    }

    let head = 0;
    let tail = 0;
    let touchesProtected = false;
    component.length = 0;
    neighborCounts.fill(0);

    visited[start] = 1;
    queue[tail++] = start;

    while (head < tail) {
      const idx = queue[head++];
      component.push(idx);
      if (protectedMask && protectedMask[idx]) touchesProtected = true;

      const x = idx % size;
      const z = (idx / size) | 0;

      const tryNb = (ni: number) => {
        const nc = out[ni];
        if (nc === code) {
          if (!visited[ni]) {
            visited[ni] = 1;
            queue[tail++] = ni;
          }
        } else if (nc !== BIOME_WATER && nc > 0) {
          neighborCounts[nc]++;
        }
      };

      if (x > 0) tryNb(idx - 1);
      if (x + 1 < size) tryNb(idx + 1);
      if (z > 0) tryNb(idx - size);
      if (z + 1 < size) tryNb(idx + size);
    }

    if (component.length < minCells && !touchesProtected) {
      let bestCode = 0;
      let bestCnt = 0;
      for (let c = 1; c <= 5; c++) {
        if (neighborCounts[c] > bestCnt) {
          bestCnt = neighborCounts[c];
          bestCode = c;
        }
      }
      if (bestCode > 0) {
        for (let k = 0; k < component.length; k++) {
          out[component[k]] = bestCode;
        }
      }
    }
  }

  return out;
}

/**
 * Gently bends biome borders using 2-octave domain-warped noise so satellite-derived outlines
 * form organic bays and fingers with no straight grid steps, while keeping macro shapes recognisable
 * and NEVER moving water or protected riverbank pixels.
 */
export function warpBiomeMaskBorders(
  biomeMask: Uint8Array,
  size: number,
  sizeM: number,
  scale: number,
  seed: number,
  protectedMask?: Uint8Array,
): Uint8Array<ArrayBuffer> {
  const total = size * size;
  const out = new Uint8Array(total);
  const cellM = sizeM / Math.max(1, size - 1);
  // Subtle warp amplitude: strong enough to eliminate grid stairsteps & add bays/fingers
  // even on coarser grids while keeping real satellite forest silhouettes clearly recognisable.
  const warpAmpM = Math.min(72, Math.max(36 * scale, cellM * 1.35));
  const warpFreq = 0.0028 / Math.max(0.35, scale);
  const half = sizeM * 0.5;

  for (let z = 0; z < size; z++) {
    const wz = -half + (z / Math.max(1, size - 1)) * sizeM;
    const row = z * size;
    for (let x = 0; x < size; x++) {
      const idx = row + x;
      const cur = biomeMask[idx];
      if (cur === BIOME_WATER || (protectedMask && protectedMask[idx])) {
        out[idx] = cur;
        continue;
      }

      const wx = -half + (x / Math.max(1, size - 1)) * sizeM;
      const dxM = (domainWarpedFbm(wx, wz, warpFreq, 42 * scale, seed + 701, 2) - 0.5) * 2.0 * warpAmpM;
      const dzM = (domainWarpedFbm(wx + 211.7, wz - 149.3, warpFreq, 42 * scale, seed + 739, 2) - 0.5) * 2.0 * warpAmpM;

      const sx = clamp(Math.round(x + dxM / cellM), 0, size - 1);
      const sz = clamp(Math.round(z + dzM / cellM), 0, size - 1);
      const sIdx = sz * size + sx;
      const sampled = biomeMask[sIdx];
      if (sampled === BIOME_WATER || (protectedMask && protectedMask[sIdx])) {
        out[idx] = cur;
      } else {
        out[idx] = sampled;
      }
    }
  }

  return out;
}

export interface ClimateEstimateInput {
  absLat: number; // 0..90 degrees
  altRatio: number; // elev / treeLineM
  northFacing?: number; // -1..1 (1 = shaded pole-facing)
  waterDistM?: number; // meters to nearest water
  valley?: number; // -0.5..1.0 concavity
  slopeDeg?: number;
  noise?: number; // 0..1 regional variation
}

export interface ClimateEstimate {
  /** 0 = freezing cold, 1 = warm temperate/subtropical */
  tempNorm: number;
  /** 0 = arid/dry ridge, 1 = wet/riparian valley */
  moistureNorm: number;
}

export function estimateTemperatureAndMoisture(input: ClimateEstimateInput): ClimateEstimate {
  const latCool = clamp((input.absLat - 18) / 52, 0, 1);
  const altCool = clamp(input.altRatio * 0.85, 0, 1);
  const shadeCool = clamp((input.northFacing ?? 0) * 0.14, -0.1, 0.14);
  const n = input.noise ?? 0.5;
  const tempNorm = clamp(1.0 - latCool * 0.58 - altCool * 0.62 - shadeCool + (n - 0.5) * 0.14, 0, 1);

  const wDist = input.waterDistM ?? 999;
  const waterWet = wDist < 90 ? clamp(1 - wDist / 90, 0, 1) * 0.55 : 0;
  const valleyWet = clamp((input.valley ?? 0) * 0.25, -0.12, 0.25);
  const slopeDry = clamp(Math.max(0, (input.slopeDeg ?? 0) - 14) / 30, 0, 0.35);
  const moistureNorm = clamp(0.42 + waterWet + valleyWet - slopeDry + (n - 0.5) * 0.26, 0, 1);

  return { tempNorm, moistureNorm };
}

const TREELINE_CURVE: ReadonlyArray<readonly [number, number]> = [
  [0, 3900],
  [24, 3750],
  [35, 3400],
  [38, 3150],
  [42, 2550],
  [46.6, 1920],
  [55, 1300],
  [65, 800],
  [75, 350],
  [90, 150],
];

/**
 * Estimates real alpine timberline elevation (m) from latitude.
 * Keeps Sierra Nevada (~37.7°N) around ~3170 m while preserving ~1920 m in the Carpathians (~46.6°N).
 */
export function estimateTreeLineM(latDeg: number): number {
  const absLat = clamp(Math.abs(latDeg), 0, 90);
  for (let i = 1; i < TREELINE_CURVE.length; i++) {
    const [lat0, el0] = TREELINE_CURVE[i - 1];
    const [lat1, el1] = TREELINE_CURVE[i];
    if (absLat <= lat1) {
      const t = (absLat - lat0) / Math.max(1e-4, lat1 - lat0);
      return Math.round(lerp(el0, el1, t));
    }
  }
  return 150;
}

export interface ClassifyForestInput {
  tempNorm: number;
  moistureNorm: number;
  altRatio: number;
  waterDistM?: number;
  noise: number;
  bankType?: BankCode;
}

export function classifyForestType(input: ClassifyForestInput): ForestTypeCode {
  const { tempNorm, moistureNorm, altRatio, noise, bankType } = input;
  const wDist = input.waterDistM ?? 999;

  if (altRatio >= 0.82) return FOREST_TYPE_ALPINE;
  // Close to rivers/lakes (outside water margin) favors riparian willow/alder fringe
  if (wDist <= 22 && altRatio < 0.72 && (bankType === BANK_MUD || bankType === BANK_REEDS || moistureNorm > 0.56)) {
    return FOREST_TYPE_RIPARIAN;
  }
  if (altRatio >= 0.60 || tempNorm < 0.32) {
    return FOREST_TYPE_BOREAL;
  }
  if (moistureNorm < 0.34 && tempNorm >= 0.32) {
    return FOREST_TYPE_PINE_HEATH;
  }
  if (tempNorm >= 0.52 && moistureNorm >= 0.44 && noise > 0.38) {
    return FOREST_TYPE_BROADLEAF;
  }
  return FOREST_TYPE_MIXED;
}

/**
 * Computes continuous normalized weights across the 6 forest types:
 * [BOREAL, PINE_HEATH, MIXED, BROADLEAF, ALPINE, RIPARIAN]
 * Overlaps smoothly across ~100-200 m transition zones instead of flipping abruptly.
 */
export function computeForestTypeWeights(
  input: ClassifyForestInput,
  outWeights?: Float32Array,
): Float32Array {
  const w = outWeights ?? new Float32Array(FOREST_WEIGHT_COUNT);
  const { tempNorm, moistureNorm, altRatio, noise, bankType } = input;
  const wDist = input.waterDistM ?? 999;

  // Smooth overlapping climate/altitude envelopes (~100-200 m wide in world space)
  const wAlpine = smoothstep(0.73, 0.89, altRatio);
  const wBorealAlt = smoothstep(0.50, 0.68, altRatio);
  const wBorealTemp = 1.0 - smoothstep(0.24, 0.44, tempNorm);
  const wBoreal = Math.max(wBorealAlt, wBorealTemp) * (1.0 - wAlpine * 0.82);

  const dryMask = 1.0 - smoothstep(0.24, 0.46, moistureNorm);
  const warmEnoughForHeath = smoothstep(0.26, 0.44, tempNorm);
  const wPineHeath = dryMask * warmEnoughForHeath * (1.0 - wAlpine * 0.9);

  const broadTemp = smoothstep(0.42, 0.62, tempNorm);
  const broadMoist = smoothstep(0.36, 0.56, moistureNorm);
  const broadMacro = smoothstep(0.30, 0.60, noise);
  const wBroadleaf = broadTemp * broadMoist * (0.45 + 0.55 * broadMacro) * (1.0 - wAlpine) * (1.0 - wBorealAlt * 0.85);

  const bankWetBonus = bankType === BANK_MUD || bankType === BANK_REEDS ? 1.0 : moistureNorm > 0.52 ? 0.72 : 0.35;
  const wRiparian =
    altRatio < 0.74
      ? (1.0 - smoothstep(6, 38, wDist)) * bankWetBonus * (1.0 - wAlpine)
      : 0;

  // Mixed forest fills the broad natural bridge between conifers & broadleaf
  const midTemp = smoothstep(0.26, 0.46, tempNorm) * (1.0 - smoothstep(0.68, 0.90, tempNorm));
  const midMoist = smoothstep(0.26, 0.46, moistureNorm);
  const wMixed = Math.max(0.08, midTemp * midMoist * (1.0 - Math.max(wAlpine, wBorealAlt * 0.75)) * 0.95);

  w[0] = Math.max(0, wBoreal);
  w[1] = Math.max(0, wPineHeath);
  w[2] = Math.max(0, wMixed);
  w[3] = Math.max(0, wBroadleaf);
  w[4] = Math.max(0, wAlpine);
  w[5] = Math.max(0, wRiparian);

  const sum = w[0] + w[1] + w[2] + w[3] + w[4] + w[5];
  if (sum > 1e-5) {
    const inv = 1 / sum;
    for (let i = 0; i < FOREST_WEIGHT_COUNT; i++) w[i] *= inv;
  } else {
    w[2] = 1.0; // default mixed
  }
  return w;
}

/** Returns the dominant ForestTypeCode from a 6-channel weight vector. */
export function getDominantForestType(weights: ArrayLike<number>): ForestTypeCode {
  let bestIdx = 2;
  let bestW = -1;
  for (let i = 0; i < FOREST_WEIGHT_COUNT; i++) {
    if (weights[i] > bestW) {
      bestW = weights[i];
      bestIdx = i;
    }
  }
  return FOREST_WEIGHT_TYPES[bestIdx] ?? FOREST_TYPE_MIXED;
}

/** Deterministically samples a ForestTypeCode from normalized 6-channel weights using roll01 in [0, 1). */
export function pickWeightedForestType(weights: ArrayLike<number>, roll01: number): ForestTypeCode {
  let total = 0;
  for (let i = 0; i < FOREST_WEIGHT_COUNT; i++) total += weights[i];
  if (total <= 1e-5) return FOREST_TYPE_MIXED;
  let target = clamp(roll01, 0, 0.999999) * total;
  for (let i = 0; i < FOREST_WEIGHT_COUNT; i++) {
    target -= weights[i];
    if (target <= 0) return FOREST_WEIGHT_TYPES[i];
  }
  return FOREST_TYPE_MIXED;
}

/** Computes blended RGB ground-floor tint [0..1] from normalized 6-channel forest-type weights. */
export function computeBlendedForestGroundTint(
  weights: ArrayLike<number>,
  out?: [number, number, number],
): [number, number, number] {
  let r = 0;
  let g = 0;
  let b = 0;
  let sum = 0;
  for (let i = 0; i < FOREST_WEIGHT_COUNT; i++) {
    const wi = weights[i];
    if (wi <= 0) continue;
    const t = FOREST_TYPE_GROUND_TINTS[FOREST_WEIGHT_TYPES[i]];
    r += t[0] * wi;
    g += t[1] * wi;
    b += t[2] * wi;
    sum += wi;
  }
  const res = out ?? [1, 1, 1];
  if (sum > 1e-5) {
    const inv = 1 / sum;
    res[0] = r * inv;
    res[1] = g * inv;
    res[2] = b * inv;
  } else {
    res[0] = 1;
    res[1] = 1;
    res[2] = 1;
  }
  return res;
}

/** Computes blended preview RGB color from normalized 6-channel forest-type weights & edge factor. */
export function computeBlendedForestViewRgb(
  weights: ArrayLike<number>,
  edgeFactor01: number,
): [number, number, number] {
  const t = clamp(edgeFactor01, 0, 1);
  let r = 0;
  let g = 0;
  let b = 0;
  let sum = 0;
  for (let i = 0; i < FOREST_WEIGHT_COUNT; i++) {
    const wi = weights[i];
    if (wi <= 0.001) continue;
    const meta = FOREST_TYPE_META[FOREST_WEIGHT_TYPES[i]];
    let mr: number;
    let mg: number;
    let mb: number;
    if (t < 0.5) {
      const k = t * 2;
      mr = lerp(meta.edgeRgb[0], meta.rgb[0], k);
      mg = lerp(meta.edgeRgb[1], meta.rgb[1], k);
      mb = lerp(meta.edgeRgb[2], meta.rgb[2], k);
    } else {
      const k = (t - 0.5) * 2;
      mr = lerp(meta.rgb[0], meta.coreRgb[0], k);
      mg = lerp(meta.rgb[1], meta.coreRgb[1], k);
      mb = lerp(meta.rgb[2], meta.coreRgb[2], k);
    }
    r += mr * wi;
    g += mg * wi;
    b += mb * wi;
    sum += wi;
  }
  if (sum > 1e-5) {
    const inv = 1 / sum;
    return [Math.round(r * inv), Math.round(g * inv), Math.round(b * inv)];
  }
  const m = FOREST_TYPE_META[FOREST_TYPE_MIXED];
  return [m.rgb[0], m.rgb[1], m.rgb[2]];
}

/**
 * Computes the Biome View RGB color for a single cell (shared between 2D editor and 3D preview).
 */
export function getBiomeViewColor(
  biome: BiomeCode,
  bank: BankCode,
  bankWeight01: number,
  forestType: ForestTypeCode,
  edgeFactor01: number,
  isWater: boolean,
): readonly [number, number, number] {
  if (isWater) {
    return [44, 98, 156];
  }
  if (biome === BIOME_WATER) {
    return [132, 154, 82];
  }
  if (bankWeight01 > 0.42) {
    if (bank === BANK_SAND) return [202, 182, 128];
    if (bank === BANK_GRAVEL) return [152, 148, 138];
    if (bank === BANK_MUD) return [104, 92, 70];
    if (bank === BANK_REEDS) return [114, 132, 68];
  }
  if (biome === BIOME_SAND) return [204, 188, 138];
  if (biome === BIOME_ROCK) {
    if (forestType !== FOREST_TYPE_NONE) {
      const meta = FOREST_TYPE_META[forestType] ?? FOREST_TYPE_META[FOREST_TYPE_PINE_HEATH];
      const t = clamp(edgeFactor01, 0, 0.75);
      return [
        Math.round(lerp(134, meta.edgeRgb[0], t * 0.85)),
        Math.round(lerp(130, meta.edgeRgb[1], t * 0.85)),
        Math.round(lerp(124, meta.edgeRgb[2], t * 0.85)),
      ];
    }
    return [134, 130, 124];
  }
  if (biome === BIOME_SOIL) return [142, 118, 86];
  if (biome === BIOME_FOREST) {
    const meta = FOREST_TYPE_META[forestType] ?? FOREST_TYPE_META[FOREST_TYPE_MIXED];
    // Blend from sparse outer edge RGB -> deep dense core RGB so players read forest density at a glance
    const t = clamp(edgeFactor01, 0, 1);
    if (t < 0.5) {
      const k = t * 2;
      return [
        Math.round(lerp(meta.edgeRgb[0], meta.rgb[0], k)),
        Math.round(lerp(meta.edgeRgb[1], meta.rgb[1], k)),
        Math.round(lerp(meta.edgeRgb[2], meta.rgb[2], k)),
      ];
    }
    const k = (t - 0.5) * 2;
    return [
      Math.round(lerp(meta.rgb[0], meta.coreRgb[0], k)),
      Math.round(lerp(meta.rgb[1], meta.coreRgb[1], k)),
      Math.round(lerp(meta.rgb[2], meta.coreRgb[2], k)),
    ];
  }
  if (biome === BIOME_GRASS) {
    if (forestType === FOREST_TYPE_SUNNY_GLADE) {
      return FOREST_TYPE_META[FOREST_TYPE_SUNNY_GLADE].rgb;
    }
    return [132, 154, 82];
  }
  return [130, 146, 92];
}

export interface PreviewEcologyResult extends MapEcologySnapshot {}

/**
 * Single unified biome & ecology builder shared by 2D Biome View, 3D Preview,
 * ground terrain shader, undergrowth, and deterministic tree baking.
 * - Cleans tiny patches < ~150 m (narrow riverbank strips excepted)
 * - Bends borders gently with domain-warped noise (water & banks never move)
 * - Macro forest-type regions ~400-1500 m, meadows ~150-600 m, seed-varied
 * - Continuous 6-type forest weights overlapping over ~100-200 m
 * - Signed edge distance + variable 60-180 m edge width -> paired density, height/sapling & shrub factors
 */
/** Fast separable [1, 2, 1]/4 isotropic smoothing pass for square Float32 grids. */
function smoothFloatGrid(src: Float32Array, size: number, passes = 2): Float32Array {
  let cur = new Float32Array(src);
  const tmp = new Float32Array(src.length);
  let dst = new Float32Array(src.length);
  for (let p = 0; p < passes; p++) {
    for (let z = 0; z < size; z++) {
      const row = z * size;
      for (let x = 0; x < size; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x + 1 < size ? x + 1 : size - 1;
        tmp[row + x] = (cur[row + xm] + cur[row + x] * 2 + cur[row + xp]) * 0.25;
      }
    }
    for (let z = 0; z < size; z++) {
      const zm = (z > 0 ? z - 1 : 0) * size;
      const z0 = z * size;
      const zp = (z + 1 < size ? z + 1 : size - 1) * size;
      for (let x = 0; x < size; x++) {
        dst[z0 + x] = (tmp[zm + x] + tmp[z0 + x] * 2 + tmp[zp + x]) * 0.25;
      }
    }
    const swap = cur;
    cur = dst;
    dst = swap;
  }
  return cur;
}

export function computeMapEcology(opts: {
  heights: Float32Array;
  gridSize: number;
  sizeM: number;
  biomeMask: Uint8Array;
  bankMask: Uint8Array;
  bankWeight: Uint8Array;
  activeWaterSurface?: Float32Array;
  waterSdf?: Float32Array;
  waterSdfSize?: number;
  lat: number;
  lon?: number;
  treeLineM: number;
  outSize?: number;
  sunnyGlades?: ReadonlyArray<BakedSunnyGladeSite>;
}): PreviewEcologyResult {
  const { heights, gridSize, sizeM, biomeMask, bankMask, bankWeight, activeWaterSurface, lat, treeLineM } = opts;
  const n = opts.outSize ?? Math.min(128, gridSize);
  const total = n * n;
  const cellM = sizeM / Math.max(1, n - 1);
  const half = sizeM * 0.5;
  const absLat = Math.abs(lat);
  const seed = computeBiomeSeed(lat, opts.lon ?? 0);
  const scale = computeBiomeScaleFactor(sizeM);

  // Seed-varied macro region wavelengths (400-1500 m at full scale, scaled down for 1-2 km maps)
  const regionWaveM = lerp(520, 1380, hash1D(seed, 5101)) * scale;
  const subRegionWaveM = lerp(380, 760, hash1D(seed, 5113)) * scale;
  const regionFreq = 1.0 / Math.max(120, regionWaveM);
  const subRegionFreq = 1.0 / Math.max(100, subRegionWaveM);
  const regionWarpAmpM = lerp(110, 260, hash1D(seed, 5129)) * scale;

  // Seed-varied meadow/clearing wavelength (150-600 m at full scale)
  const meadowWaveM = lerp(210, 540, hash1D(seed, 5201)) * scale;
  const meadowFreq = 1.0 / Math.max(60, meadowWaveM);

  // Small-patch merge threshold (~150 m diameter at full scale, scaled down on 1-2 km maps)
  const minPatchDiameterM = 150 * scale;
  const minPatchAreaM2 = Math.PI * (minPatchDiameterM * 0.5) * (minPatchDiameterM * 0.5);

  const elevArr = new Float32Array(total);
  const bankArr = new Uint8Array(total);
  const bankWArr = new Uint8Array(total);
  const isWaterArr = new Uint8Array(total);
  const rawBiome = new Uint8Array(total);
  const protectedMask = new Uint8Array(total);

  for (let z = 0; z < n; z++) {
    const sz = Math.min(gridSize - 1, Math.round((z / Math.max(1, n - 1)) * (gridSize - 1)));
    const rowS = sz * gridSize;
    for (let x = 0; x < n; x++) {
      const sx = Math.min(gridSize - 1, Math.round((x / Math.max(1, n - 1)) * (gridSize - 1)));
      const si = rowS + sx;
      const i = z * n + x;
      const b = biomeMask[si];
      const wSurf = activeWaterSurface ? activeWaterSurface[si] : NaN;
      const isWater = Number.isFinite(wSurf);
      elevArr[i] = heights[si];
      bankArr[i] = bankMask[si];
      bankWArr[i] = bankWeight[si];
      isWaterArr[i] = isWater ? 1 : 0;
      rawBiome[i] = isWater ? BIOME_WATER : (b === BIOME_WATER ? BIOME_GRASS : b);
      if (isWater || bankWeight[si] > 60) {
        protectedMask[i] = 1;
      }
    }
  }

  // Approximate distance to nearest water cell in metres (never modifies water)
  const wDist = new Float32Array(total);
  const INF = 1e6;
  const diag = cellM * 1.41421356;
  for (let i = 0; i < total; i++) {
    wDist[i] = isWaterArr[i] ? 0 : INF;
  }
  for (let z = 0; z < n; z++) {
    const row = z * n;
    for (let x = 0; x < n; x++) {
      const i = row + x;
      let d = wDist[i];
      if (d === 0) continue;
      if (x > 0 && wDist[i - 1] + cellM < d) d = wDist[i - 1] + cellM;
      if (z > 0) {
        if (wDist[i - n] + cellM < d) d = wDist[i - n] + cellM;
        if (x > 0 && wDist[i - n - 1] + diag < d) d = wDist[i - n - 1] + diag;
        if (x + 1 < n && wDist[i - n + 1] + diag < d) d = wDist[i - n + 1] + diag;
      }
      wDist[i] = d;
    }
  }
  for (let z = n - 1; z >= 0; z--) {
    const row = z * n;
    for (let x = n - 1; x >= 0; x--) {
      const i = row + x;
      let d = wDist[i];
      if (d === 0) continue;
      if (x + 1 < n && wDist[i + 1] + cellM < d) d = wDist[i + 1] + cellM;
      if (z + 1 < n) {
        if (wDist[i + n] + cellM < d) d = wDist[i + n] + cellM;
        if (x + 1 < n && wDist[i + n + 1] + diag < d) d = wDist[i + n + 1] + diag;
        if (x > 0 && wDist[i + n - 1] + diag < d) d = wDist[i + n - 1] + diag;
      }
      wDist[i] = d;
    }
  }

  // Protect narrow riverbank/shoreline strips from small-patch merging & warping
  const riverProtectDist = 20 * scale;
  for (let i = 0; i < total; i++) {
    if (wDist[i] <= riverProtectDist) protectedMask[i] = 1;
  }

  // 1. Merge tiny biome speckles (<~150 m across) while preserving riverbanks & macro satellite shapes
  const cleanedBiome = removeSmallBiomePatches(rawBiome, n, cellM, minPatchAreaM2, protectedMask);
  // 2. Domain-warp borders for organic bays & fingers without straight grid steps
  const warpedBiomeMask = warpBiomeMaskBorders(cleanedBiome, n, sizeM, scale, seed, protectedMask);

  const slopeArr = new Float32Array(total);
  const northArr = new Float32Array(total);
  const isForest = new Uint8Array(total);
  const glades = opts.sunnyGlades ?? [];

  for (let z = 0; z < n; z++) {
    const pzN = Math.max(0, z - 1);
    const pzS = Math.min(n - 1, z + 1);
    const dyM = Math.max(1, (pzS - pzN) * cellM);
    const wz = -half + (z / Math.max(1, n - 1)) * sizeM;
    for (let x = 0; x < n; x++) {
      const i = z * n + x;
      const wx = -half + (x / Math.max(1, n - 1)) * sizeM;
      const pxW = Math.max(0, x - 1);
      const pxE = Math.min(n - 1, x + 1);
      const dxM = Math.max(1, (pxE - pxW) * cellM);
      const dhdx = (elevArr[z * n + pxE] - elevArr[z * n + pxW]) / dxM;
      const dhdz = (elevArr[pzS * n + x] - elevArr[pzN * n + x]) / dyM;
      const gradMag = Math.hypot(dhdx, dhdz);
      const slopeDeg = (Math.atan(gradMag) * 180) / Math.PI;
      slopeArr[i] = slopeDeg;
      northArr[i] = gradMag > 0.08 ? clamp(dhdz / Math.max(0.08, gradMag), -1, 1) : 0;

      let b = warpedBiomeMask[i];
      if (isWaterArr[i]) {
        warpedBiomeMask[i] = BIOME_WATER;
        continue;
      }

      // Check Sunny Glade clearing overrides (matches irregular glades everywhere)
      let inGlade = false;
      for (let gi = 0; gi < glades.length; gi++) {
        const g = glades[gi];
        const dx = wx - g.cx;
        const dz = wz - g.cz;
        const maxR = g.radiusM * Math.max(1, g.aspect) * 1.88;
        if (dx * dx + dz * dz > maxR * maxR) continue;
        if (computeIrregularGladeNormDist(wx, wz, g) < 0.90) {
          inGlade = true;
          break;
        }
      }
      if (inGlade) {
        warpedBiomeMask[i] = BIOME_GRASS;
        continue;
      }

      const localTl = computeLocalTreeLineM(wx, wz, treeLineM, seed, northArr[i], 0);
      if (
        b === BIOME_FOREST &&
        wDist[i] > 6 * scale &&
        bankWArr[i] <= 95 &&
        elevArr[i] < localTl * 0.99 &&
        slopeDeg < 32
      ) {
        isForest[i] = 1;
      }
    }
  }

  // 3. Smooth forest-vs-open silhouette & round off any 90-degree grid corners in both
  //    warpedBiomeMask (BIOME_FOREST <-> BIOME_GRASS) and isForest without touching
  //    water, banks, cliffs, or Sunny Glades.
  const gladeMask = new Uint8Array(total);
  if (glades.length > 0) {
    for (let z = 0; z < n; z++) {
      const wz = -half + (z / Math.max(1, n - 1)) * sizeM;
      for (let x = 0; x < n; x++) {
        const i = z * n + x;
        if (isWaterArr[i]) continue;
        const wx = -half + (x / Math.max(1, n - 1)) * sizeM;
        for (let gi = 0; gi < glades.length; gi++) {
          const g = glades[gi];
          const dx = wx - g.cx;
          const dz = wz - g.cz;
          const maxR = g.radiusM * Math.max(1, g.aspect) * 1.88;
          if (dx * dx + dz * dz > maxR * maxR) continue;
          if (computeIrregularGladeNormDist(wx, wz, g) < 0.90) {
            gladeMask[i] = 1;
            break;
          }
        }
      }
    }
  }

  const forestPresence = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    forestPresence[i] = isForest[i] ? 1.0 : 0.0;
  }
  // 3 passes (~sigma ~1.7 cells) aggressively rounds off 1-2 cell stairsteps & L-corners
  const smoothPresence = smoothFloatGrid(forestPresence, n, 3);
  for (let i = 0; i < total; i++) {
    if (isWaterArr[i] || protectedMask[i] || gladeMask[i] || slopeArr[i] >= 32) continue;
    const b = warpedBiomeMask[i];
    if (b !== BIOME_FOREST && b !== BIOME_GRASS) continue;
    const localTlCheck = elevArr[i] < treeLineM * 1.15;
    if (!localTlCheck) continue;
    if (isForest[i] === 0 && smoothPresence[i] > 0.56) {
      isForest[i] = 1;
      warpedBiomeMask[i] = BIOME_FOREST;
    } else if (isForest[i] === 1 && smoothPresence[i] < 0.44) {
      isForest[i] = 0;
      warpedBiomeMask[i] = BIOME_GRASS;
    }
  }

  // Signed distance transform (>0 inside forest, <0 outside in apron/meadow), then isotropic smoothing
  // to eliminate chamfer octagon/axis bias and turn borders into smooth organic contours.
  const rawSignedEdgeDistM = computeSignedForestEdgeDistanceM(isForest, n, cellM);
  const signedEdgeDistM = smoothFloatGrid(rawSignedEdgeDistM, n, 2);

  const forestTypes = new Uint8Array(total);
  const edgeFactor = new Uint8Array(total);
  const heightFactor = new Uint8Array(total);
  const shrubFactor = new Uint8Array(total);
  const ecoRgba = new Uint8Array(total * 4);
  const typeWeights = new Uint8Array(total * FOREST_WEIGHT_COUNT);
  const tmpW = new Float32Array(FOREST_WEIGHT_COUNT);
  const tmpTint: [number, number, number] = [1, 1, 1];

  for (let z = 0; z < n; z++) {
    const wz = -half + (z / Math.max(1, n - 1)) * sizeM;
    for (let x = 0; x < n; x++) {
      const i = z * n + x;
      const wx = -half + (x / Math.max(1, n - 1)) * sizeM;
      const b = warpedBiomeMask[i];
      const slopeDeg = slopeArr[i];
      const northFacing = northArr[i];
      const localTl = computeLocalTreeLineM(wx, wz, treeLineM, seed, northFacing, 0);
      const krummholzN = sampleKrummholzPatchNoise(wx, wz, seed);
      const zones = computeAlpineZoneWeights(elevArr[i], localTl, krummholzN);
      const altRatio = zones.altRatio;
      const sd = signedEdgeDistM[i];

      // Mark Sunny Glades explicitly
      let inGlade = false;
      for (let gi = 0; gi < glades.length; gi++) {
        const g = glades[gi];
        const dx = wx - g.cx;
        const dz = wz - g.cz;
        const maxR = g.radiusM * Math.max(1, g.aspect) * 1.88;
        if (dx * dx + dz * dz > maxR * maxR) continue;
        if (computeIrregularGladeNormDist(wx, wz, g) < 0.92) {
          inGlade = true;
          break;
        }
      }
      if (inGlade && !isWaterArr[i]) {
        forestTypes[i] = FOREST_TYPE_SUNNY_GLADE;
        edgeFactor[i] = 0;
        heightFactor[i] = 0;
        shrubFactor[i] = 160;
        ecoRgba[i * 4] = 255;
        ecoRgba[i * 4 + 1] = 255;
        ecoRgba[i * 4 + 2] = 198;
        ecoRgba[i * 4 + 3] = 0;
        continue;
      }

      if (isWaterArr[i] || slopeDeg >= 32) {
        ecoRgba[i * 4] = 255;
        ecoRgba[i * 4 + 1] = 255;
        ecoRgba[i * 4 + 2] = 255;
        ecoRgba[i * 4 + 3] = 0;
        continue;
      }

      // Large seed-varied domain-warped region noise (400-1500 m) + gentle sub-region detail
      const macroNoise = domainWarpedFbm(wx, wz, regionFreq, regionWarpAmpM, seed + 5119, 3);
      const subNoise = fbm2D(wx * subRegionFreq, wz * subRegionFreq, 2, seed + 5237);
      const blendNoise = clamp(macroNoise * 0.72 + subNoise * 0.28, 0, 1);
      const meadowGroupNoise = domainWarpedFbm(wx, wz, meadowFreq, 80 * scale, seed + 5407, 2);

      const climate = estimateTemperatureAndMoisture({
        absLat,
        altRatio,
        northFacing,
        waterDistM: wDist[i],
        slopeDeg,
        noise: blendNoise,
      });

      computeForestTypeWeights(
        {
          tempNorm: climate.tempNorm,
          moistureNorm: climate.moistureNorm,
          altRatio,
          waterDistM: wDist[i],
          noise: blendNoise,
          bankType: bankArr[i] as BankCode,
        },
        tmpW,
      );

      // Store normalized 6-channel weights (0..255) for exact tree-species mixing & preview parity
      const wOff = i * FOREST_WEIGHT_COUNT;
      for (let k = 0; k < FOREST_WEIGHT_COUNT; k++) {
        typeWeights[wOff + k] = Math.round(clamp(tmpW[k], 0, 1) * 255);
      }

      // Ground-floor tint derived from the exact same weights as the trees
      computeBlendedForestGroundTint(tmpW, tmpTint);
      ecoRgba[i * 4] = clamp(Math.round(tmpTint[0] * 212), 0, 255);
      ecoRgba[i * 4 + 1] = clamp(Math.round(tmpTint[1] * 212), 0, 255);
      ecoRgba[i * 4 + 2] = clamp(Math.round(tmpTint[2] * 212), 0, 255);

      const edgeWidthM = computeVariableEdgeWidthM(wx, wz, scale, seed);
      const slopeEase = slopeDeg > 24 ? clamp((32 - slopeDeg) / 8, 0, 1) : 1;
      const profile = computeForestEdgeProfile(sd, edgeWidthM, meadowGroupNoise, scale);

      if (isForest[i]) {
        const isKrummholz = zones.subalpine > 0.35 && zones.dwarfPinePatch > 0.24 && zones.altRatio >= 0.88;
        forestTypes[i] = isKrummholz ? FOREST_TYPE_ALPINE : getDominantForestType(tmpW);
        const df = clamp(
          profile.densityFactor * slopeEase * (isKrummholz ? lerp(0.32, 0.72, zones.dwarfPinePatch) : zones.tallTreeDensityScale),
          0,
          1,
        );
        const hf = clamp(
          profile.heightFactor * lerp(0.75, 1.0, slopeEase) * (isKrummholz ? 0.55 : zones.spruceHeightScale),
          0.16,
          1.0,
        );
        const sf = clamp(Math.max(profile.shrubFactor, zones.subalpine * 0.85) * slopeEase, 0.12, 1.0);
        edgeFactor[i] = Math.round(df * 255);
        heightFactor[i] = Math.round(hf * 255);
        shrubFactor[i] = Math.round(sf * 255);
        // Alpha encodes forest/apron ground blending weight (1 inside core, soft fade near edge)
        ecoRgba[i * 4 + 3] = Math.round(clamp(smoothstep(-0.2, 0.85, sd / Math.max(12, edgeWidthM * 0.45)) * 0.88 + 0.12, 0, 1) * 255);
      } else if (
        zones.dwarfPinePatch > 0.20 &&
        wDist[i] >= 6 * scale &&
        bankWArr[i] <= 95 &&
        slopeDeg < 33 &&
        (b === BIOME_GRASS || b === BIOME_SOIL || b === BIOME_ROCK || b === BIOME_FOREST)
      ) {
        // Subalpine krummholz dwarf mountain pine patches creeping across & just above the wavy treeline
        forestTypes[i] = FOREST_TYPE_ALPINE;
        const f = clamp(zones.dwarfPinePatch * 0.62 * clamp((33 - slopeDeg) / 14, 0, 1), 0.08, 0.62);
        edgeFactor[i] = Math.round(f * 255);
        heightFactor[i] = Math.round(clamp(0.24 + zones.dwarfPinePatch * 0.34, 0.22, 0.58) * 255);
        shrubFactor[i] = Math.round(clamp(0.55 + zones.subalpine * 0.35, 0.45, 0.92) * 255);
        ecoRgba[i * 4 + 3] = Math.round(clamp(f * 0.65, 0, 1) * 255);
      } else if (zones.alpine > 0.25 && zones.dwarfPinePatch <= 0.20) {
        // Alpine & summit meadow: zero tall trees, lively shrub/moss/grass ground cover
        forestTypes[i] = FOREST_TYPE_NONE;
        edgeFactor[i] = 0;
        heightFactor[i] = 0;
        shrubFactor[i] = Math.round(clamp(0.58 + zones.subalpine * 0.22, 0.42, 0.86) * 255);
        ecoRgba[i * 4 + 3] = 0;
      } else if (b === BIOME_ROCK && wDist[i] >= 6 * scale && bankWArr[i] <= 90 && elevArr[i] < localTl && slopeDeg < 31) {
        // Gentle sub-treeline rocky benches: sparse wind-swept pines/krummholz blending into meadow/forest
        const pocket = fbm2D(wx * (0.0038 / Math.max(0.35, scale)), wz * (0.0038 / Math.max(0.35, scale)), 3, seed + 7309);
        if (pocket > 0.36) {
          forestTypes[i] = altRatio > 0.78 ? FOREST_TYPE_ALPINE : (pocket > 0.58 ? FOREST_TYPE_BOREAL : FOREST_TYPE_PINE_HEATH);
          const f = clamp((pocket - 0.36) * 1.15 * clamp((31 - slopeDeg) / 18, 0, 1), 0.06, 0.58);
          edgeFactor[i] = Math.round(f * 255);
          heightFactor[i] = Math.round(clamp(0.28 + (pocket - 0.36) * 0.9, 0.22, 0.72) * 255);
          shrubFactor[i] = Math.round(clamp(0.32 + f * 0.5, 0.20, 0.75) * 255);
          ecoRgba[i * 4 + 3] = Math.round(clamp(f * 0.7, 0, 1) * 255);
        } else {
          ecoRgba[i * 4 + 3] = 0;
        }
      } else if ((b === BIOME_GRASS || b === BIOME_SOIL) && wDist[i] >= 6 * scale && bankWArr[i] <= 95 && elevArr[i] < localTl) {
        // Outer sapling/shrub apron + lone trees & small groups in the open meadow
        const df = clamp(profile.densityFactor * slopeEase * zones.tallTreeDensityScale, 0, 0.22);
        const hf = clamp(profile.heightFactor * zones.spruceHeightScale, 0.16, 0.80);
        const sf = clamp(Math.max(profile.shrubFactor, zones.subalpine * 0.78) * slopeEase, 0.18, 0.88);
        edgeFactor[i] = Math.round(df * 255);
        heightFactor[i] = Math.round(hf * 255);
        shrubFactor[i] = Math.round(sf * 255);
        // Riparian fringe hint right near calm moist banks
        if (wDist[i] <= 22 * scale && elevArr[i] < localTl * 0.72) {
          forestTypes[i] = FOREST_TYPE_RIPARIAN;
        } else if (df > 0.01) {
          forestTypes[i] = getDominantForestType(tmpW);
        } else {
          forestTypes[i] = FOREST_TYPE_NONE;
        }
        // Gentle grass-to-edge-litter bleed over the immediate apron
        const apronGround = sd >= -edgeWidthM * 0.45 ? clamp(1.0 + sd / Math.max(12, edgeWidthM * 0.45), 0, 1) * 0.42 : 0;
        ecoRgba[i * 4 + 3] = Math.round(apronGround * 255);
      } else {
        ecoRgba[i * 4 + 3] = 0;
      }
    }
  }

  return {
    size: n,
    forestTypes,
    edgeFactor,
    heightFactor,
    shrubFactor,
    signedEdgeDistM,
    ecoRgba,
    typeWeights,
    warpedBiomeMask,
  };
}

export interface SafeSpawnOptions {
  halfM: number;
  originX?: number;
  originZ?: number;
  stepM?: number;
  maxRadiusM?: number;
  minWaterDistM?: number;
  maxForestDensity?: number;
  maxSlopeDeg?: number;
  getHeight: (x: number, z: number) => number;
  isInWater: (x: number, z: number) => boolean;
  getWaterDistM: (x: number, z: number) => number;
  getForestDensity: (x: number, z: number) => number;
}

export interface SafeSpawnPoint {
  x: number;
  z: number;
  y: number;
  inClearing: boolean;
}

/**
 * Finds a deterministic safe player spawn point that is:
 * - dry (never in water and with buffer distance from shoreline)
 * - outside dense forest (prefers open meadow / sparse edge <= 0.15)
 * - on gentle walkable ground (slope <= maxSlopeDeg)
 */
export function findSafeSpawn(opts: SafeSpawnOptions): SafeSpawnPoint {
  const originX = opts.originX ?? 0;
  const originZ = opts.originZ ?? 0;
  const stepM = Math.max(8, opts.stepM ?? 16);
  const limit = Math.max(24, opts.halfM - 48);
  const maxRadiusM = Math.min(limit, opts.maxRadiusM ?? Math.max(400, opts.halfM * 0.85));
  const minWaterDistM = opts.minWaterDistM ?? 8;
  const maxForestDensity = opts.maxForestDensity ?? 0.28;
  const maxSlopeDeg = opts.maxSlopeDeg ?? 24;

  const slopeAt = (x: number, z: number): number => {
    const e = 3.0;
    const dhdx = (opts.getHeight(x + e, z) - opts.getHeight(x - e, z)) / (e * 2);
    const dhdz = (opts.getHeight(x, z + e) - opts.getHeight(x, z - e)) / (e * 2);
    return (Math.atan(Math.hypot(dhdx, dhdz)) * 180) / Math.PI;
  };

  let bestSafe: { x: number; z: number; y: number; score: number } | null = null;
  let bestFallbackDry: { x: number; z: number; y: number; score: number } | null = null;

  const evalCandidate = (x: number, z: number) => {
    if (Math.abs(x) > limit || Math.abs(z) > limit) return;
    if (opts.isInWater(x, z)) return;
    const y = opts.getHeight(x, z);
    if (!Number.isFinite(y)) return;
    const wDist = opts.getWaterDistM(x, z);
    const fDens = opts.getForestDensity(x, z);
    const slope = slopeAt(x, z);
    const distFromOrigin = Math.hypot(x - originX, z - originZ);

    // Track best dry fallback in case map is entirely dense forest or steep
    const fallbackScore =
      fDens * 120 +
      Math.max(0, minWaterDistM - wDist) * 18 +
      slope * 2.2 +
      distFromOrigin * 0.015;
    if (!bestFallbackDry || fallbackScore < bestFallbackDry.score) {
      bestFallbackDry = { x, z, y, score: fallbackScore };
    }

    // Strict spawn filter: never in water, never near edge under water buffer, never in dense forest, not steep
    if (wDist < minWaterDistM) return;
    if (fDens > maxForestDensity) return;
    if (slope > maxSlopeDeg) return;

    // Prefer open meadows/clearings (fDens near 0), gentle slopes, close to center, scenic proximity to water
    const scenicWaterPenalty = wDist > 180 ? 6 : 0;
    const score =
      fDens * 140 +
      slope * 1.4 +
      distFromOrigin * 0.035 +
      scenicWaterPenalty;
    if (!bestSafe || score < bestSafe.score) {
      bestSafe = { x, z, y, score };
    }
  };

  // Check origin first, then expand square rings outward deterministically
  evalCandidate(originX, originZ);
  const maxRing = Math.ceil(maxRadiusM / stepM);
  for (let ring = 1; ring <= maxRing; ring++) {
    const r = ring * stepM;
    for (let k = -ring; k <= ring; k++) {
      evalCandidate(originX + k * stepM, originZ - r);
      evalCandidate(originX + k * stepM, originZ + r);
    }
    for (let k = -ring + 1; k <= ring - 1; k++) {
      evalCandidate(originX - r, originZ + k * stepM);
      evalCandidate(originX + r, originZ + k * stepM);
    }
    // Early exit once we find an open clearing (density <= 0.12 & gentle slope) near center
    if (bestSafe && (bestSafe as { score: number }).score < 22 && ring >= 6) {
      break;
    }
  }

  if (bestSafe) {
    const s = bestSafe as { x: number; z: number; y: number };
    return { x: s.x, z: s.z, y: s.y, inClearing: true };
  }
  if (bestFallbackDry) {
    const s = bestFallbackDry as { x: number; z: number; y: number };
    return { x: s.x, z: s.z, y: s.y, inClearing: false };
  }
  return { x: originX, z: originZ, y: opts.getHeight(originX, originZ), inClearing: false };
}
