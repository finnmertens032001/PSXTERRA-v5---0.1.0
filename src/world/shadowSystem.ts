/**
 * Pure shadow quality presets, level coverage math, texel snapping, and
 * seamless Sun <-> Moon shadow light computation.
 * ZERO Three.js or DOM imports so everything is directly unit-testable in Node.
 */

import { clamp, lerp, smoothstep } from '../core/math';
import type { CelestialState } from './celestial';

export type ShadowQualityOption = 'off' | 'low' | 'medium' | 'high' | 'auto';
export type ConcreteShadowQuality = 'low' | 'medium' | 'high';

export interface ShadowLevelConfig {
  id: 'off' | 'low' | 'medium' | 'high';
  enabled: boolean;
  /** Maximum shadow visibility distance in metres (0 if off, >= 1000 when on). */
  maxRadiusM: number;
  /** Near crisp shadow map extent (half-width in metres). */
  nearRadiusM: number;
  /** Near shadow map resolution (px). */
  nearMapSize: 512 | 1024 | 2048;
  /** Mid simplified shadow map extent (half-width in metres). */
  midRadiusM: number;
  /** Mid shadow map resolution (px). */
  midMapSize: 512 | 1024;
  /** Far precomputed terrain + forest shadow mask resolution (px). */
  farMaskSize: 256 | 384;
  /** Minimum ground focus movement (m) before re-rendering near shadow map. */
  nearMoveThresholdM: number;
  /** Minimum ground focus movement (m) before re-rendering mid shadow map. */
  midMoveThresholdM: number;
  /** Minimum light angle change (deg) before re-rendering near/mid shadow maps. */
  lightAngleDeg: number;
  /** Far mask incremental rows computed per frame (keeps frame times flat). */
  farRowsPerFrame: number;
  /** Minimum light angle change (deg) before starting a gradual far mask refresh. */
  farLightAngleDeg: number;
  /** Whether far trees/undergrowth cast into the mid shadow map. */
  simplifiedMidCasters: boolean;
}

/** Near/Mid/Far canonical distance transitions (metres). */
export const SHADOW_NEAR_END_M = 80;
export const SHADOW_NEAR_OVERLAP_M = 16; // cross-fade [64..96 m]
export const SHADOW_MID_END_M = 300;
export const SHADOW_MID_OVERLAP_M = 40; // cross-fade [260..340 m]
export const SHADOW_MIN_ENABLED_RADIUS_M = 1000;

export const SHADOW_PRESETS: Record<'off' | ConcreteShadowQuality, ShadowLevelConfig> = {
  off: {
    id: 'off',
    enabled: false,
    maxRadiusM: 0,
    nearRadiusM: 80,
    nearMapSize: 512,
    midRadiusM: 300,
    midMapSize: 512,
    farMaskSize: 256,
    nearMoveThresholdM: 12,
    midMoveThresholdM: 48,
    lightAngleDeg: 3.0,
    farRowsPerFrame: 0,
    farLightAngleDeg: 8.0,
    simplifiedMidCasters: true,
  },
  low: {
    id: 'low',
    enabled: true,
    maxRadiusM: 1000,
    nearRadiusM: 88,
    nearMapSize: 512,
    midRadiusM: 320,
    midMapSize: 512,
    farMaskSize: 256,
    nearMoveThresholdM: 6,
    midMoveThresholdM: 44,
    lightAngleDeg: 2.5,
    farRowsPerFrame: 12,
    farLightAngleDeg: 5.0,
    simplifiedMidCasters: true,
  },
  medium: {
    id: 'medium',
    enabled: true,
    maxRadiusM: 1500,
    nearRadiusM: 92,
    nearMapSize: 1024,
    midRadiusM: 340,
    midMapSize: 512,
    farMaskSize: 256,
    nearMoveThresholdM: 4,
    midMoveThresholdM: 34,
    lightAngleDeg: 1.8,
    farRowsPerFrame: 16,
    farLightAngleDeg: 4.0,
    simplifiedMidCasters: true,
  },
  high: {
    id: 'high',
    enabled: true,
    maxRadiusM: 2000,
    nearRadiusM: 96,
    nearMapSize: 2048,
    midRadiusM: 350,
    midMapSize: 1024,
    farMaskSize: 384,
    nearMoveThresholdM: 2.5,
    midMoveThresholdM: 24,
    lightAngleDeg: 1.2,
    farRowsPerFrame: 20,
    farLightAngleDeg: 3.2,
    simplifiedMidCasters: false,
  },
};

/**
 * Resolves effective shadow level config for an option + optional Auto tier (0=high, 1=medium, 2=low).
 * Auto may lower resolution/update rate/radius, NEVER below 1000 m while shadows are on.
 */
export function resolveShadowConfig(
  option: ShadowQualityOption,
  autoTier: 0 | 1 | 2 = 1,
): ShadowLevelConfig {
  if (option === 'off') return SHADOW_PRESETS.off;
  if (option === 'auto') {
    const picked: ConcreteShadowQuality =
      autoTier === 0 ? 'high' : autoTier === 1 ? 'medium' : 'low';
    const base = SHADOW_PRESETS[picked];
    return {
      ...base,
      maxRadiusM: Math.max(SHADOW_MIN_ENABLED_RADIUS_M, base.maxRadiusM),
    };
  }
  return SHADOW_PRESETS[option];
}

export interface ShadowLevelCoverage {
  nearWeight: number;
  midWeight: number;
  farWeight: number;
  /** Tail fade envelope in [0..1] fading softly over the final 14% of maxRadiusM. */
  distanceFade: number;
  /** Combined total weight across levels (>0 everywhere inside [0, maxRadiusM)). */
  totalCoverage: number;
}

/**
 * Computes mathematically complementary Near / Mid / Far shadow weights at distance `distM`.
 * Guarantees zero gaps and seamless overlap across [64..96 m] and [260..340 m].
 */
export function resolveShadowLevelCoverage(
  distM: number,
  maxRadiusM: number,
): ShadowLevelCoverage {
  if (maxRadiusM <= 0 || distM >= maxRadiusM) {
    return { nearWeight: 0, midWeight: 0, farWeight: 0, distanceFade: 0, totalCoverage: 0 };
  }
  const d = Math.max(0, distM);
  const tailStart = Math.max(SHADOW_MID_END_M + 60, maxRadiusM * 0.86);
  const distanceFade = 1 - smoothstep(tailStart, maxRadiusM, d);

  const nearToMid = smoothstep(
    SHADOW_NEAR_END_M - SHADOW_NEAR_OVERLAP_M,
    SHADOW_NEAR_END_M + SHADOW_NEAR_OVERLAP_M,
    d,
  );
  const midToFar = smoothstep(
    SHADOW_MID_END_M - SHADOW_MID_OVERLAP_M,
    SHADOW_MID_END_M + SHADOW_MID_OVERLAP_M,
    d,
  );

  const nearWeight = (1 - nearToMid) * distanceFade;
  const midWeight = nearToMid * (1 - midToFar) * distanceFade;
  const farWeight = midToFar * distanceFade;

  return {
    nearWeight,
    midWeight,
    farWeight,
    distanceFade,
    totalCoverage: nearWeight + midWeight + farWeight,
  };
}

export interface ActiveShadowLight {
  /** Which celestial body currently owns the shadow direction. */
  source: 'sun' | 'moon' | 'none';
  /** Unit vector pointing FROM ground TOWARD the active light. */
  dirX: number;
  dirY: number;
  dirZ: number;
  /** Effective shadow darkness multiplier in [0..1] (0 = invisible/no jump at dusk/dawn). */
  strength: number;
  /** Linear-space shadow tint color (never pure black). */
  tintR: number;
  tintG: number;
  tintB: number;
  /** Normalized moon illumination [0..1] from phase (0 = new, 1 = full). */
  moonIllum: number;
  /** 1 during full sun, 0 during full moon (smoothly crosses at twilight). */
  sunShare: number;
}

/**
 * Computes seamless Sun <-> Moon shadow direction, strength, and color.
 * - Sun dominates when elevated above horizon.
 * - Moon takes over at night only when moonDir.y > 0.03, scaled by phase illumination & cloud cover.
 * - Fades strength smoothly to 0 across twilight so shadows NEVER snap/jump direction.
 */
export function computeActiveShadowLight(
  cel: CelestialState,
  cloudCoverage: number,
  sunIntensityScale = 1.0,
): ActiveShadowLight {
  const cloud = clamp(cloudCoverage, 0, 1);
  // Clouds diffuse direct shadows naturally without erasing them completely on overcast days
  const cloudAtten = lerp(1.0, 0.36, cloud * cloud * 0.85 + cloud * 0.15);

  // Full moon at phase=0.5 => illum=1.0; new moon at phase=0 or 1 => illum=0.0
  const moonIllum = 0.5 - 0.5 * Math.cos(cel.moonPhase * Math.PI * 2);

  // Sun fades out smoothly between +8° and +1° elevation so direction never pops while visible
  const sunElevDeg = cel.sunElevationDeg;
  const sunWeight = smoothstep(1.0, 9.0, sunElevDeg) * clamp(sunIntensityScale, 0.4, 1.4);

  // Moon fades in only when sun is well below +1° and moon is genuinely above the horizon
  const moonElevDeg = (Math.asin(clamp(cel.moonDir.y, -1, 1)) * 180) / Math.PI;
  const moonUpFactor = smoothstep(2.0, 12.0, moonElevDeg);
  const nightClearance = smoothstep(1.0, -5.0, sunElevDeg);
  const moonWeight = nightClearance * moonUpFactor * moonIllum;

  const useMoon = moonWeight > sunWeight;
  const activeWeight = useMoon ? moonWeight : sunWeight;

  // Never pure black: cool slate-blue by day, fainter deep bluish by night
  const sunTint: [number, number, number] = [0.22, 0.27, 0.36];
  const moonTint: [number, number, number] = [0.30, 0.39, 0.56];

  if (activeWeight <= 0.004) {
    return {
      source: 'none',
      dirX: 0,
      dirY: 1,
      dirZ: 0,
      strength: 0,
      tintR: useMoon ? moonTint[0] : sunTint[0],
      tintG: useMoon ? moonTint[1] : sunTint[1],
      tintB: useMoon ? moonTint[2] : sunTint[2],
      moonIllum,
      sunShare: useMoon ? 0 : 1,
    };
  }

  const rawDir = useMoon ? cel.moonDir : cel.sunDir;
  // Clamp minimum light elevation (~11 deg) to prevent extreme grazing acne & infinite streaks
  const horizLen = Math.hypot(rawDir.x, rawDir.z);
  const safeY = Math.max(0.19, rawDir.y);
  const normLen = Math.hypot(horizLen, safeY) || 1;
  const dirX = rawDir.x / normLen;
  const dirY = safeY / normLen;
  const dirZ = rawDir.z / normLen;

  // Day shadow strength max ~0.58; full-moon clear-sky shadow max ~0.34 (fainter & bluish)
  const rawStrength = useMoon
    ? Math.min(0.34, moonWeight * 0.36) * cloudAtten
    : Math.min(0.58, sunWeight * 0.56) * cloudAtten;

  return {
    source: useMoon ? 'moon' : 'sun',
    dirX,
    dirY,
    dirZ,
    strength: clamp(rawStrength, 0, 0.62),
    tintR: useMoon ? moonTint[0] : sunTint[0],
    tintG: useMoon ? moonTint[1] : sunTint[1],
    tintB: useMoon ? moonTint[2] : sunTint[2],
    moonIllum,
    sunShare: useMoon ? 0 : 1,
  };
}

/**
 * Snaps an arbitrary world point onto the shadow camera's texel lattice so
 * low-resolution hard shadow edges stay locked in world space with zero crawling.
 */
export function computeTexelSnappedOrigin(
  worldX: number,
  worldY: number,
  worldZ: number,
  radiusM: number,
  mapSize: number,
): { x: number; y: number; z: number; texelM: number } {
  const texelM = (radiusM * 2) / Math.max(1, mapSize);
  return {
    x: Math.round(worldX / texelM) * texelM,
    y: Math.round(worldY / texelM) * texelM,
    z: Math.round(worldZ / texelM) * texelM,
    texelM,
  };
}

/**
 * Estimates ground-plane focus anchor in front of the camera so flying high
 * keeps near & mid shadow frustums centered on the visible terrain below.
 */
export function computeShadowFocusPoint(
  camX: number,
  camY: number,
  camZ: number,
  lookX: number,
  lookZ: number,
  groundY: number,
  nearRadiusM: number,
): { x: number; y: number; z: number } {
  const heightAbove = Math.max(0, camY - groundY);
  const lookLen = Math.hypot(lookX, lookZ);
  const lead = clamp(nearRadiusM * 0.35 + heightAbove * 0.28, 12, nearRadiusM * 0.72);
  const fx = lookLen > 0.01 ? (lookX / lookLen) * lead : 0;
  const fz = lookLen > 0.01 ? (lookZ / lookLen) * lead : 0;
  return {
    x: camX + fx,
    y: groundY,
    z: camZ + fz,
  };
}
