/**
 * Pure shared snow-line, 3-zone snow cover (dusting, light, deep), topographic accumulation
 * (gullies/hollows/flats/north-facing vs steep cliffs/windy crests), and safe off-white palette.
 * Used identically by biomeTerrainShader, outerLandscapeBuilder, bakedTreeRenderer,
 * forestField, vegetation, mapEditor2d, and preview3d.
 * ZERO Three.js or DOM imports.
 */

import { clamp, lerp, smoothstep } from '../core/math';
import { fbm2D } from '../core/noise';
import { computeLocalTreeLineM } from './alpineZones';
import { estimateTreeLineM } from './biomeEcology';

export type SnowMode = 'auto' | 'off' | 'custom';

/** Snow transition band height (metres) spanning dusting -> light snow -> deep snow. */
export const SNOW_BAND_HEIGHT_M = 300;

/** Strictly capped cool off-white snow albedo (well below pure 255 white under any exposure). */
export const SNOW_ALBEDO_MAX_BYTE = 210;

export interface SnowSettings {
  snowMode?: SnowMode;
  snowLineM?: number;
}

export interface SnowEvalResult {
  /** Resolved local snow line elevation in metres at (wx, wz). */
  localSnowLineM: number;
  /** 0..1 overall effective snow coverage after slope, ridge/gully, and ragged edge noise. */
  coverage: number;
  /** 0..1 dusting zone weight (ragged patches, grass/pebbles poking through). */
  dusting: number;
  /** 0..1 light snow zone weight (connected blanket on flats/hollows/north slopes). */
  light: number;
  /** 0..1 deep snow zone weight (thick continuous snow, zero summer flora/green litter). */
  deep: number;
  /** 0..1 tree/shrub frost progression (starts inside the dusting zone). */
  vegetationFrost: number;
}

/**
 * Computes the realistic Alpine base snow line altitude (metres) from latitude & treeline.
 * Reaches slightly down into the upper forest (~0.88–1.08× treeline depending on latitude)
 * so low/warm maps remain completely snow-free while high peaks & northern maps get snow.
 */
export function computeAutoSnowLineM(latDeg: number, treeLineM?: number): number {
  const absLat = clamp(Math.abs(latDeg), 0, 85);
  const tl = Math.max(120, treeLineM ?? estimateTreeLineM(absLat));
  // Temperate mountains (e.g. Carpathians ~45-48°N, tl ~1750-1900 m) start dusting near upper forest
  // (~0.94 * tl), warmer low latitudes push snow much higher (~1.08 * tl), polar regions dip lower (~0.82 * tl).
  const latNorm = smoothstep(20, 68, absLat);
  const ratio = lerp(1.08, 0.82, latNorm);
  return Math.round(clamp(tl * ratio, 120, 4800));
}

/**
 * Resolves effective snow enablement and base snow-line elevation from map settings.
 */
export function resolveMapSnowConfig(
  settings: SnowSettings | null | undefined,
  latDeg: number,
  treeLineM?: number,
): { enabled: boolean; baseSnowLineM: number; mode: SnowMode } {
  const mode: SnowMode = settings?.snowMode ?? 'auto';
  if (mode === 'off') {
    return { enabled: false, baseSnowLineM: 99999, mode };
  }
  const autoLine = computeAutoSnowLineM(latDeg, treeLineM);
  if (mode === 'custom') {
    const raw = Number.isFinite(settings?.snowLineM) ? (settings!.snowLineM as number) : autoLine;
    return { enabled: true, baseSnowLineM: clamp(Math.round(raw), 0, 5500), mode };
  }
  return { enabled: true, baseSnowLineM: autoLine, mode: 'auto' };
}

/**
 * Deterministic domain-warped ragged snow-line noise in metres (never a straight contour line).
 */
export function computeSnowLineWaveM(wx: number, wz: number, seed: number): number {
  const warpX = wx + (fbm2D(wx * 0.0016, wz * 0.0016, 2, seed + 9103) - 0.5) * 260;
  const warpZ = wz + (fbm2D(wx * 0.0016 + 13.7, wz * 0.0016 - 8.3, 2, seed + 9127) - 0.5) * 260;
  const macro = fbm2D(warpX * 0.0028, warpZ * 0.0028, 3, seed + 9151);
  const detail = fbm2D(wx * 0.011, wz * 0.011, 2, seed + 9173);
  return ((macro - 0.5) * 1.7 + (detail - 0.5) * 0.7) * 95;
}

/**
 * Evaluates the exact unified 3-zone snow coverage at world position (wx, elevM, wz).
 * - `northFacing`: in [-1..+1], where +1 = steep north-facing slope (-Z in world coords).
 * - `ridgeCurv`: in [-1..+1], > 0 convex windy ridge crest, < 0 concave gully/hollow.
 */
export function evaluateSnowAt(params: {
  wx: number;
  wz: number;
  elevM: number;
  slopeDeg: number;
  ridgeCurv?: number;
  northFacing?: number;
  baseSnowLineM: number;
  enabled: boolean;
  seed: number;
}): SnowEvalResult {
  const {
    wx,
    wz,
    elevM,
    slopeDeg,
    ridgeCurv = 0,
    northFacing = 0,
    baseSnowLineM,
    enabled,
    seed,
  } = params;

  if (!enabled || !Number.isFinite(elevM)) {
    return {
      localSnowLineM: baseSnowLineM,
      coverage: 0,
      dusting: 0,
      light: 0,
      deep: 0,
      vegetationFrost: 0,
    };
  }

  // Ragged organic wave + north-aspect retention + gully/hollow cold-trap accumulation
  const waveM = computeSnowLineWaveM(wx, wz, seed);
  const aspectShiftM = -clamp(northFacing, -1, 1) * 78; // north slopes keep snow ~78 m lower
  const gullyShiftM = clamp(ridgeCurv, -1, 1) * 68; // gullies (-1) lower by 68 m, windy crests (+1) higher by 68 m
  const localSnowLineM = baseSnowLineM + waveM + aspectShiftM + gullyShiftM;

  // Quick early-out well below the snow band
  const heightAbove = elevM - localSnowLineM;
  if (heightAbove <= -45) {
    return {
      localSnowLineM,
      coverage: 0,
      dusting: 0,
      light: 0,
      deep: 0,
      vegetationFrost: 0,
    };
  }

  // Raw altitude progression across ~300 m (dusting -> light -> deep)
  const rawT = clamp(heightAbove / SNOW_BAND_HEIGHT_M, 0, 1.35);

  // Fine ragged edge noise breaks up flat bands into natural snow tongues & patches
  const patchN = fbm2D(wx * 0.017, wz * 0.017, 2, seed + 9203);
  const fineN = fbm2D(wx * 0.052, wz * 0.052, 2, seed + 9221);
  const edgeBreak = (patchN - 0.5) * 0.36 + (fineN - 0.5) * 0.16;

  // Flats, hollows, and gullies hold deeper snow; steep cliffs & windy crests shed snow
  const flatBonus = smoothstep(26, 4, slopeDeg) * 0.14;
  const gullyBonus = smoothstep(0.05, 0.72, -ridgeCurv) * 0.18;
  const crestShed = smoothstep(0.18, 0.85, ridgeCurv) * smoothstep(8, 26, slopeDeg) * 0.34;
  const cliffShed = smoothstep(29, 48, slopeDeg);

  // Allow faint dusting on narrow rock ledges even on steeper slopes
  const ledgeHold = smoothstep(0.55, 0.88, fineN) * 0.18;
  const slopeKeep = clamp(1.0 - cliffShed * (1.0 - ledgeHold), 0, 1);

  const covRaw = clamp(rawT + edgeBreak + flatBonus + gullyBonus - crestShed, 0, 1);
  const coverage = clamp(smoothstep(0.06, 0.94, covRaw) * slopeKeep, 0, 1);

  // Separate crisp 3-zone weights for shading, litter suppression, and flora transitions
  const dusting = smoothstep(0.02, 0.24, coverage) * (1.0 - smoothstep(0.32, 0.52, coverage));
  const light = smoothstep(0.26, 0.50, coverage) * (1.0 - smoothstep(0.64, 0.84, coverage));
  const deep = smoothstep(0.62, 0.88, coverage);

  // Vegetation frost/snow caps start transitioning gradually inside the dusting zone
  const vegetationFrost = smoothstep(0.05, 0.78, clamp(rawT + edgeBreak * 0.55 + flatBonus * 0.5, 0, 1));

  return {
    localSnowLineM,
    coverage,
    dusting,
    light,
    deep,
    vegetationFrost,
  };
}

/**
 * Pure helper computing effective crisp cool off-white snow RGB [0..SNOW_ALBEDO_MAX_BYTE]
 * for 2D/3D previews and outer landscape baking (never pure white!).
 */
export function computeSnowRgb(params: {
  coverage: number;
  dusting: number;
  deep: number;
  ridgeCurv: number;
  detailNoise01: number;
  rippleNoise01: number;
  glintRoll01: number;
  baseR: number;
  baseG: number;
  baseB: number;
}): [number, number, number] {
  const {
    coverage,
    deep,
    ridgeCurv,
    detailNoise01,
    rippleNoise01,
    glintRoll01,
    baseR,
    baseG,
    baseB,
  } = params;

  if (coverage <= 0.005) return [baseR, baseG, baseB];

  // Crisp cool off-white with faint blue shadow recesses & pale grey wind-ripple variation
  const shadowMask = clamp(smoothstep(0.0, 0.75, -ridgeCurv) * 0.55 + (1 - rippleNoise01) * 0.35, 0, 1);
  const speckle = (detailNoise01 - 0.5) * 20;
  const glint = glintRoll01 > 0.965 && deep > 0.25 ? 16 : 0;

  let sr = lerp(194, 146, shadowMask) + speckle + glint;
  let sg = lerp(200, 162, shadowMask) + speckle + glint;
  let sb = lerp(206, 184, shadowMask) + speckle + glint;

  // Hard cap well below pure white (255)
  sr = clamp(sr, 95, SNOW_ALBEDO_MAX_BYTE);
  sg = clamp(sg, 108, SNOW_ALBEDO_MAX_BYTE + 4);
  sb = clamp(sb, 122, SNOW_ALBEDO_MAX_BYTE + 10);

  // Subtle ridge highlight / gully cool-shadow relief
  const relief = clamp(1.0 + ridgeCurv * 0.09, 0.88, 1.07);
  sr = clamp(sr * relief, 85, SNOW_ALBEDO_MAX_BYTE);
  sg = clamp(sg * relief, 96, SNOW_ALBEDO_MAX_BYTE + 4);
  sb = clamp(sb * relief, 112, SNOW_ALBEDO_MAX_BYTE + 10);

  // In dusting zone, keep underlying grass/rock strongly visible through ragged patches
  const blend = smoothstep(0.04, 0.92, coverage);
  return [
    lerp(baseR, sr, blend),
    lerp(baseG, sg, blend),
    lerp(baseB, sb, blend),
  ];
}

/**
 * Convenience helper for tree & flora code to compute local snow line using the exact same
 * treeline base convention as the terrain shader.
 */
export function computeAutoTreeSnowLineM(
  wx: number,
  wz: number,
  latDeg: number,
  treeLineM: number,
  seed: number,
): number {
  const localTl = computeLocalTreeLineM(wx, wz, treeLineM, seed);
  return computeAutoSnowLineM(latDeg, localTl);
}
