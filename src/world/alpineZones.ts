/**
 * Pure Carpathian alpine altitude-zone, wavy treeline, and ridge/gully exposure helpers.
 * Shared identically by biomeMask, biomeEcology, bakedTrees, forestField, and outerLandscapeBuilder.
 * ZERO Three.js or DOM imports.
 */

import { clamp, lerp, smoothstep } from '../core/math';
import { fbm2D } from '../core/noise';

export interface AlpineZoneWeights {
  /** Elevation divided by the wavy local treeline elevation. */
  altRatio: number;
  /** Wavy local treeline elevation in metres. */
  localTreeLineM: number;
  /** 0..1 weight for upper forest (sparse, shorter, wind-stunted spruce). */
  upperForest: number;
  /** 0..1 weight for subalpine krummholz (dwarf mountain pine, juniper, heather, blueberry). */
  subalpine: number;
  /** 0..1 weight for alpine & summit meadow (short grass, dry tufts, moss, flowers, lichen stones). */
  alpine: number;
  /** 0..1 height multiplier for upper-forest spruces (1.0 below upper forest -> ~0.42 near treeline). */
  spruceHeightScale: number;
  /** 0..1 canopy density multiplier for upper-forest tall trees (drops to 0 at summit alpine zone). */
  tallTreeDensityScale: number;
  /** True when tall trees are ecologically allowed here (strictly false on alpine tops & summits). */
  allowTallTrees: boolean;
  /** 0..1 patchiness multiplier for subalpine dwarf mountain pine / krummholz pockets. */
  dwarfPinePatch: number;
}

/**
 * Deterministic domain-warped treeline wave offset (metres).
 * Stays bounded proportionally at extreme latitudes where treeLineM is low.
 */
export function computeLocalTreeLineOffsetM(
  wx: number,
  wz: number,
  treeLineM: number,
  seed: number,
): number {
  const amp = Math.min(115, Math.max(24, treeLineM * 0.085));
  const warpX = wx + (fbm2D(wx * 0.0011, wz * 0.0011, 2, seed + 8111) - 0.5) * 320;
  const warpZ = wz + (fbm2D(wx * 0.0011 + 17.3, wz * 0.0011 - 9.7, 2, seed + 8123) - 0.5) * 320;
  const wave = fbm2D(warpX * 0.0019, warpZ * 0.0019, 3, seed + 8147);
  return (wave - 0.5) * 2.0 * amp;
}

/**
 * Computes the local wavy treeline elevation at (wx, wz).
 * Sheltered valleys lift the treeline slightly; shaded north-facing slopes push it slightly lower.
 */
export function computeLocalTreeLineM(
  wx: number,
  wz: number,
  treeLineM: number,
  seed: number,
  northFacing = 0,
  valley = 0,
): number {
  const base = Math.max(120, treeLineM);
  const wave = computeLocalTreeLineOffsetM(wx, wz, base, seed);
  const microClimateAmp = Math.min(55, base * 0.04);
  const shift = clamp(valley, -0.5, 1.0) * microClimateAmp - clamp(northFacing, -1, 1) * microClimateAmp * 0.65;
  return Math.max(80, base + wave + shift);
}

/**
 * Evaluates smooth overlapping altitude zones relative to the wavy local treeline.
 * Low mountains well below the treeline (altRatio < ~0.76) stay strictly non-alpine (all weights 0).
 */
export function computeAlpineZoneWeights(
  elevM: number,
  localTreeLineM: number,
  krummholzNoise01 = 0.5,
): AlpineZoneWeights {
  const tl = Math.max(80, localTreeLineM);
  const altRatio = elevM / tl;

  // Low hills & mountains below 76% of the wavy treeline never enter upper-forest/subalpine/alpine zones.
  if (altRatio < 0.74) {
    return {
      altRatio,
      localTreeLineM: tl,
      upperForest: 0,
      subalpine: 0,
      alpine: 0,
      spruceHeightScale: 1.0,
      tallTreeDensityScale: 1.0,
      allowTallTrees: true,
      dwarfPinePatch: 0,
    };
  }

  // Upper forest belt: sparse wind-stunted spruce fading down cleanly before the treeline
  const upperIn = smoothstep(0.74, 0.84, altRatio);
  const upperOut = 1.0 - smoothstep(0.91, 1.00, altRatio);
  const upperForest = upperIn * upperOut;

  const spruceHeightScale = lerp(1.0, 0.42, smoothstep(0.74, 0.98, altRatio));
  const tallTreeDensityScale = 1.0 - smoothstep(0.78, 0.99, altRatio);
  const allowTallTrees = altRatio < 0.99;

  // Subalpine krummholz belt: irregular dwarf mountain pine & juniper patches with heather/blueberry
  const subIn = smoothstep(0.84, 0.93, altRatio);
  const subOut = 1.0 - smoothstep(1.01, 1.11, altRatio);
  const subalpine = subIn * subOut;

  // Dwarf mountain pine forms distinct clumped patches (not a uniform blanket)
  const patchMask = smoothstep(0.36, 0.68, krummholzNoise01);
  const dwarfPinePatch = subalpine * patchMask;

  // Alpine meadows & summits: grass, dry golden-brown tufts, moss, small flowers, lichen stones
  const alpine = smoothstep(0.95, 1.08, altRatio);

  return {
    altRatio,
    localTreeLineM: tl,
    upperForest,
    subalpine,
    alpine,
    spruceHeightScale,
    tallTreeDensityScale,
    allowTallTrees,
    dwarfPinePatch,
  };
}

/**
 * Deterministic krummholz patch noise in [0, 1] used identically by tree baking & ground cover.
 */
export function sampleKrummholzPatchNoise(wx: number, wz: number, seed: number): number {
  const warpX = wx + (fbm2D(wx * 0.008, wz * 0.008, 2, seed + 8311) - 0.5) * 42;
  const warpZ = wz + (fbm2D(wx * 0.008 + 7.1, wz * 0.008 - 5.3, 2, seed + 8317) - 0.5) * 42;
  return fbm2D(warpX * 0.014, warpZ * 0.014, 3, seed + 8329);
}

/**
 * Determines whether a high-altitude slope should expose bare rock (strictly steep faces, cliffs,
 * convex ridge crests, or concave scree gullies — never flat/gentle summits).
 */
export function computeAlpineRockExposure(
  slopeDeg: number,
  ridgeCurv: number, // > 0 convex ridge crest, < 0 concave gully
  detailNoise01: number,
): number {
  // Bare rock on genuinely steep slopes / cliffs
  const steepRock = smoothstep(30, 44, slopeDeg);
  // Narrow weathered ridge-crest ribs where slope isn't totally flat
  const crestRock =
    smoothstep(0.26, 0.72, ridgeCurv) *
    smoothstep(11, 24, slopeDeg) *
    smoothstep(0.32, 0.74, detailNoise01);
  // Scree/erosion gullies carving steeper concave channels
  const gullyRock =
    smoothstep(0.22, 0.68, -ridgeCurv) *
    smoothstep(14, 28, slopeDeg) *
    smoothstep(0.28, 0.70, detailNoise01);

  return clamp(Math.max(steepRock, Math.max(crestRock * 0.88, gullyRock * 0.82)), 0, 1);
}

/**
 * Computes muted PS1 Carpathian alpine RGB colour [0..255] for distant terrain baking
 * (outer landscape) so distant mountains show olive/green grass, golden-brown dry grass,
 * darker shrub patches, scree/rock streaks, and ridge/gully relief shading. ZERO snow.
 */
export function computeCarpathianAlpineRgb(params: {
  slope: number; // gradient magnitude (tan theta)
  ridgeCurv: number; // > 0 convex ridge, < 0 concave gully
  subalpineWeight: number;
  alpineWeight: number;
  patchNoise01: number; // macro shrub/grass patch noise
  detailNoise01: number; // finer rock/grass break-up noise
  streakNoise01: number; // scree/gully streak noise
}): [number, number, number, number] {
  const {
    slope,
    ridgeCurv,
    subalpineWeight,
    alpineWeight,
    patchNoise01,
    detailNoise01,
    streakNoise01,
  } = params;

  const slopeDeg = (Math.atan(Math.max(0, slope)) * 180) / Math.PI;
  const rockExp = computeAlpineRockExposure(slopeDeg, ridgeCurv, streakNoise01);

  // Alpine & subalpine meadow palette: muted green, olive, and dry golden-brown grass
  const dryMix = smoothstep(0.42, 0.78, patchNoise01 * 0.65 + detailNoise01 * 0.35);
  const meadowR = lerp(84, 114, dryMix) * (0.90 + detailNoise01 * 0.20);
  const meadowG = lerp(96, 102, dryMix) * (0.90 + detailNoise01 * 0.20);
  const meadowB = lerp(52, 58, dryMix) * (0.90 + detailNoise01 * 0.20);

  // Dark subalpine dwarf pine, juniper, heather & blueberry shrub patches
  const shrubPatch = smoothstep(0.38, 0.70, patchNoise01) * clamp(subalpineWeight + alpineWeight * 0.22, 0, 1);
  const heatherTone = smoothstep(0.55, 0.85, detailNoise01);
  const shR = lerp(42, 66, heatherTone);
  const shG = lerp(58, 52, heatherTone);
  const shB = lerp(38, 52, heatherTone);

  let r = lerp(meadowR, shR, shrubPatch * 0.78);
  let g = lerp(meadowG, shG, shrubPatch * 0.78);
  let b = lerp(meadowB, shB, shrubPatch * 0.78);

  // Weathered multi-tone Carpathian rock (cool slate + warm grey-brown) with grass-ledge break-up
  const rockTone = 0.82 + detailNoise01 * 0.34;
  const warmRock = smoothstep(0.35, 0.75, streakNoise01);
  const rkR = lerp(88, 110, warmRock) * rockTone;
  const rkG = lerp(86, 100, warmRock) * rockTone;
  const rkB = lerp(82, 86, warmRock) * rockTone;

  // Ledges soften rock slightly on moderate slopes
  const ledgeBreak = smoothstep(38, 22, slopeDeg) * smoothstep(0.45, 0.78, detailNoise01) * 0.36;
  const finalRock = clamp(rockExp * (1.0 - ledgeBreak), 0, 1);
  r = lerp(r, rkR, finalRock);
  g = lerp(g, rkG, finalRock);
  b = lerp(b, rkB, finalRock);

  // Subtle ridge-highlight / gully-shadow relief shading so mountain shape reads crisply from far away
  const reliefShade = clamp(1.0 + ridgeCurv * 0.14, 0.82, 1.16);
  r *= reliefShade;
  g *= reliefShade;
  b *= reliefShade;

  // Moderate alpha marks dark shrub/krummholz areas for bumpy outer shading
  const forestA = Math.round(clamp(shrubPatch * 0.65 * (1.0 - finalRock), 0, 1) * 255);
  return [r, g, b, forestA];
}
