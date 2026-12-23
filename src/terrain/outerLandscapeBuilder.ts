/**
 * Pure builder for scenery-only outside landscape extending ~8 km past each edge
 * of the playable map, derived from the existing 35x35 km FlowAnalysis DEM + hydrology.
 * ZERO Three.js or DOM imports (runs inside Web Worker & unit-testable in Node).
 *
 * Guarantees:
 * - Inner border heights match the playable map's 4 m edge exactly, blending smoothly over 200-400 m.
 * - PS1 palette ground colours (forest, meadow, rock, water) blended with the inner edge tone;
 *   NEVER displays raw satellite imagery.
 * - Major rivers, lakes, and coastal sea continue past the border at matching positions/widths/levels.
 * - Emits a narrow thinning fringe of cheap outer forest impostor sites just beyond forest edges.
 */

import { clamp, lerp } from '../core/math';
import { fbm2D, hash2D } from '../core/noise';
import {
  computeAlpineZoneWeights,
  computeCarpathianAlpineRgb,
  computeLocalTreeLineM,
  sampleKrummholzPatchNoise,
} from '../world/alpineZones';
import { computeBiomeSeed } from '../world/biomeEcology';
import { computeSnowRgb, evaluateSnowAt, resolveMapSnowConfig } from '../world/snowZones';
import {
  computeTreeVisualSeed,
  hashId01,
  MAX_BAKED_TREE_HEIGHT_M,
  speciesWidthRatio,
  TREE_CELL_M,
  TREE_SPACING_M,
} from './bakedTrees';
import {
  decodeTreeHeightM,
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DEAD_TREE,
  SPECIES_PINE,
  type ForestSpeciesCode,
} from '../world/forestField';
import type { FlowAnalysis } from './flowHydrology';
import { sampleHeightfieldWorld, transformElevWithSliders } from './heightfield';
import {
  BIOME_FOREST,
  BIOME_ROCK,
  BIOME_SAND,
  BIOME_SOIL,
  BIOME_WATER,
  type MapEcologySnapshot,
  type MapRiverPath,
  type MapSliderParams,
  type OuterLandscapeData,
} from './mapTypes';

export const OUTER_EXTENT_M = 8000;
export const OUTER_GRID_SIZE = 128;
export const OUTER_BORDER_SAMPLES = 128;
export const OUTER_BLEND_BAND_M = 320;
export const OUTER_MAX_IMPOSTORS = 1100;
export const OUTER_BORDER_MARGIN_M = 2.0;
export const OUTER_BILLBOARD_FRINGE_M = 440;
export const OUTER_CLUMP_FRINGE_MAX_M = 440;
export const OUTER_MIN_CLUMP_DIST_M = 500;

export interface BuildOuterLandscapeParams {
  flowAnalysis: FlowAnalysis;
  sizeM: number;
  halfM: number;
  gridSize: number;
  heights: Float32Array;
  activeWaterSurface: Float32Array;
  biomeMask: Uint8Array;
  colorTintSize: number;
  colorTintRgb: Uint8Array;
  ecology?: MapEcologySnapshot;
  rivers: ReadonlyArray<MapRiverPath>;
  seaLevelY: number | null;
  minElev: number;
  maxElev: number;
  sliders: MapSliderParams;
  lat: number;
  lon: number;
  treeLineM: number;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / Math.max(1e-6, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function biomeBaseRgb(biome: number): [number, number, number] {
  switch (biome) {
    case BIOME_FOREST:
      return [54, 72, 38];
    case BIOME_ROCK:
      return [96, 92, 82];
    case BIOME_SOIL:
      return [88, 74, 54];
    case BIOME_SAND:
      return [142, 128, 96];
    case BIOME_WATER:
      return [86, 104, 56]; // Never tint dry outer land blue from imagery water flags
    default: // grass / meadow
      return [86, 104, 56];
  }
}

function sampleFloatBilinear(grid: Float32Array, size: number, spanM: number, wx: number, wz: number): number {
  const half = spanM * 0.5;
  const fx = clamp((wx + half) / spanM, 0, 1) * (size - 1);
  const fz = clamp((wz + half) / spanM, 0, 1) * (size - 1);
  const x0 = Math.floor(fx);
  const z0 = Math.floor(fz);
  const x1 = Math.min(size - 1, x0 + 1);
  const z1 = Math.min(size - 1, z0 + 1);
  const tx = fx - x0;
  const tz = fz - z0;
  const a = grid[z0 * size + x0];
  const b = grid[z0 * size + x1];
  const c = grid[z1 * size + x0];
  const d = grid[z1 * size + x1];
  return lerp(lerp(a, b, tx), lerp(c, d, tx), tz);
}

function sampleEdgeFloat(arr: Float32Array, t01: number): number {
  const f = clamp(t01, 0, 1) * (arr.length - 1);
  const i0 = Math.floor(f);
  const i1 = Math.min(arr.length - 1, i0 + 1);
  return lerp(arr[i0], arr[i1], f - i0);
}

function sampleEdgeRgb(rgb: Uint8Array, t01: number, out: [number, number, number]): void {
  const count = (rgb.length / 3) | 0;
  const f = clamp(t01, 0, 1) * (count - 1);
  const i0 = Math.floor(f) * 3;
  const i1 = Math.min(count - 1, Math.floor(f) + 1) * 3;
  const t = f - Math.floor(f);
  out[0] = lerp(rgb[i0], rgb[i1], t);
  out[1] = lerp(rgb[i0 + 1], rgb[i1 + 1], t);
  out[2] = lerp(rgb[i0 + 2], rgb[i1 + 2], t);
}

function sampleEdgeByte(arr: Uint8Array, t01: number): number {
  const f = clamp(t01, 0, 1) * (arr.length - 1);
  const i0 = Math.floor(f);
  const i1 = Math.min(arr.length - 1, i0 + 1);
  return lerp(arr[i0], arr[i1], f - i0);
}

/**
 * Returns true iff the tree anchor AND its entire horizontal width circle (radius = widthM * 0.5 + marginM)
 * lie strictly outside the playable map square [-halfM, halfM] x [-halfM, halfM].
 * Uses Chebyshev distance so rotated camera-facing billboards can never poke inside the border.
 */
export function isTreeStrictlyOutsideMap(
  wx: number,
  wz: number,
  halfM: number,
  widthM: number,
  marginM = OUTER_BORDER_MARGIN_M,
): boolean {
  const overX = Math.max(0, Math.abs(wx) - halfM);
  const overZ = Math.max(0, Math.abs(wz) - halfM);
  const chebOut = Math.max(overX, overZ);
  return chebOut >= widthM * 0.5 + marginM;
}

/**
 * Samples outer terrain height blending smoothly from the snapped exact border ring at distOut=0
 * into the coarse outer grid over ~40 m (matching buildOuterRingGeometry ring 0 -> ring 1).
 */
export function sampleOuterGroundHeight(data: OuterLandscapeData, wx: number, wz: number): number {
  const half = data.halfM;
  const outerHalf = half + data.extentM;
  const span = outerHalf * 2;
  const n = data.gridSize;
  const fx = clamp((wx + outerHalf) / span, 0, 1) * (n - 1);
  const fz = clamp((wz + outerHalf) / span, 0, 1) * (n - 1);
  const x0 = Math.floor(fx);
  const z0 = Math.floor(fz);
  const x1 = Math.min(n - 1, x0 + 1);
  const z1 = Math.min(n - 1, z0 + 1);
  const tx = fx - x0;
  const tz = fz - z0;
  const h = data.heights;
  const coarseH = lerp(
    lerp(h[z0 * n + x0], h[z0 * n + x1], tx),
    lerp(h[z1 * n + x0], h[z1 * n + x1], tx),
    tz,
  );

  const overX = Math.max(0, Math.abs(wx) - half);
  const overZ = Math.max(0, Math.abs(wz) - half);
  const distOut = Math.max(overX, overZ);
  const blendDist = Math.max(24, data.extentM * 0.005); // matches RADIAL_FRACS[1] * ext (~40 m)
  if (distOut >= blendDist) return coarseH;

  let edgeH = coarseH;
  if (overX >= overZ) {
    const t = clamp((wz + half) / Math.max(1, half * 2), 0, 1);
    edgeH = sampleEdgeFloat(wx < 0 ? data.borderHeightsWest : data.borderHeightsEast, t) - 0.15;
  } else {
    const t = clamp((wx + half) / Math.max(1, half * 2), 0, 1);
    edgeH = sampleEdgeFloat(wz < 0 ? data.borderHeightsNorth : data.borderHeightsSouth, t) - 0.15;
  }
  return lerp(edgeH, coarseH, smoothstep(0, blendDist, distOut));
}

function sampleOuterBiomeForestBilinear(
  biomeRgba: Uint8Array,
  gridSize: number,
  outerSpanM: number,
  wx: number,
  wz: number,
): number {
  const half = outerSpanM * 0.5;
  const fx = clamp((wx + half) / outerSpanM, 0, 1) * (gridSize - 1);
  const fz = clamp((wz + half) / outerSpanM, 0, 1) * (gridSize - 1);
  const x0 = Math.floor(fx);
  const z0 = Math.floor(fz);
  const x1 = Math.min(gridSize - 1, x0 + 1);
  const z1 = Math.min(gridSize - 1, z0 + 1);
  const tx = fx - x0;
  const tz = fz - z0;
  const a = biomeRgba[(z0 * gridSize + x0) * 4 + 3] / 255;
  const b = biomeRgba[(z0 * gridSize + x1) * 4 + 3] / 255;
  const c = biomeRgba[(z1 * gridSize + x0) * 4 + 3] / 255;
  const d = biomeRgba[(z1 * gridSize + x1) * 4 + 3] / 255;
  return lerp(lerp(a, b, tx), lerp(c, d, tx), tz);
}

function isOuterWaterNear(
  waterSurface: Float32Array,
  gridSize: number,
  outerSpanM: number,
  wx: number,
  wz: number,
): boolean {
  const half = outerSpanM * 0.5;
  const fx = clamp((wx + half) / outerSpanM, 0, 1) * (gridSize - 1);
  const fz = clamp((wz + half) / outerSpanM, 0, 1) * (gridSize - 1);
  const ix = Math.round(fx);
  const iz = Math.round(fz);
  return Number.isFinite(waterSurface[iz * gridSize + ix]);
}

function pickOuterSpecies(rv: number, varC: number, density: number): ForestSpeciesCode {
  let sp: ForestSpeciesCode =
    rv > 0.58
      ? SPECIES_CONIFER
      : rv > 0.30
        ? SPECIES_BROADLEAF
        : rv > 0.14
          ? SPECIES_PINE
          : SPECIES_BIRCH;

  const deadChance = density > 0.62 ? 0.045 : density > 0.28 ? 0.02 : 0.006;
  if (varC < deadChance && density > 0.18) {
    sp = SPECIES_DEAD_TREE;
  } else if (sp === SPECIES_BROADLEAF && varC > 0.72) {
    sp = SPECIES_AUTUMN_BROADLEAF;
  } else if (sp === SPECIES_CONIFER && varC > 0.88) {
    sp = SPECIES_PINE;
  }
  return sp;
}

export interface OuterBillboardTree {
  wx: number;
  wy: number;
  wz: number;
  widthM: number;
  heightM: number;
  species: ForestSpeciesCode;
  variantIndex: 0 | 1 | 2;
  hueShift: number;
  brightnessMult: number;
}

/**
 * Generates deterministic individual outer billboard trees inside a 64 m world cell
 * matching in-map bakedTrees.ts spacing (TREE_SPACING_M = 4.5 m), heights (decodeTreeHeightM),
 * width ratios (speciesWidthRatio), species mix, and ID-seeded visual variation.
 * Strictly excludes every tree whose full horizontal width would touch the playable map border.
 */
export function generateOuterTreeCell(
  data: OuterLandscapeData,
  cellX: number,
  cellZ: number,
  seed: number,
): OuterBillboardTree[] {
  const halfM = data.halfM;
  const fringeMaxM = Math.min(OUTER_BILLBOARD_FRINGE_M, data.extentM * 0.25);
  const cellM = TREE_CELL_M;
  const minX = cellX * cellM;
  const minZ = cellZ * cellM;
  const maxX = minX + cellM;
  const maxZ = minZ + cellM;

  // Quick reject: cell wholly inside map square
  if (minX >= -halfM && maxX <= halfM && minZ >= -halfM && maxZ <= halfM) {
    return [];
  }
  // Quick reject: cell wholly beyond fringe band
  const cellOuterHalf = halfM + fringeMaxM;
  if (maxX < -cellOuterHalf || minX > cellOuterHalf || maxZ < -cellOuterHalf || minZ > cellOuterHalf) {
    return [];
  }

  const outerSpanM = (halfM + data.extentM) * 2;
  const gSize = data.gridSize;
  const step = TREE_SPACING_M;
  const gx0 = Math.floor(minX / step);
  const gx1 = Math.floor(maxX / step);
  const gz0 = Math.floor(minZ / step);
  const gz1 = Math.floor(maxZ / step);

  const out: OuterBillboardTree[] = [];

  for (let gz = gz0; gz <= gz1; gz++) {
    for (let gx = gx0; gx <= gx1; gx++) {
      // Deterministic hash identical style to bakedTrees.ts
      const id = (Math.imul(gx | 0, 73856093) ^ Math.imul(gz | 0, 19349663) ^ (seed | 0)) >>> 0;
      const jx = hashId01(id, seed ^ 0x13579bdf);
      const jz = hashId01(id, seed ^ 0x2468ace1);
      const wx = gx * step + (0.12 + jx * 0.76) * step;
      const wz = gz * step + (0.12 + jz * 0.76) * step;
      if (wx < minX || wx >= maxX || wz < minZ || wz >= maxZ) continue;

      const overX = Math.max(0, Math.abs(wx) - halfM);
      const overZ = Math.max(0, Math.abs(wz) - halfM);
      const chebOut = Math.max(overX, overZ);
      const distOut = Math.hypot(overX, overZ);
      // Fast pre-reject before sampling height/biome (must be at least past margin)
      if (chebOut < OUTER_BORDER_MARGIN_M + 2.0 || distOut > fringeMaxM) continue;

      if (isOuterWaterNear(data.waterSurface, gSize, outerSpanM, wx, wz)) continue;

      const forestA = sampleOuterBiomeForestBilinear(data.biomeRgba, gSize, outerSpanM, wx, wz);
      if (forestA < 0.08) continue;

      // Full in-map density right across the border (0..130 m), then natural thinning toward fringeMaxM
      const taper =
        distOut <= 130
          ? 1.0
          : Math.pow(clamp(1 - (distOut - 130) / Math.max(1, fringeMaxM - 130), 0, 1), 1.35);
      const density = clamp(forestA * taper, 0, 0.96);
      const keepRoll = hashId01(id, seed ^ 0x9e3779b1);
      const prob = clamp(Math.pow(density, 1.18) * 0.96, 0, 0.96);
      if (keepRoll > prob) continue;

      // Reject overly steep cliff slopes
      const wy = sampleOuterGroundHeight(data, wx, wz);
      const hE = sampleOuterGroundHeight(data, wx + 12, wz);
      const hN = sampleOuterGroundHeight(data, wx, wz - 12);
      const slope = Math.hypot(hE - wy, hN - wy) / 12;
      if (slope > 0.61) continue; // ~31.4 deg matching bakedTrees.ts

      const varA = hashId01(id, seed ^ 0x9e3779b9);
      const varB = hashId01(id, seed ^ 0x517cc1b7);
      const varC = hashId01(id, seed ^ 0x7f4a7c15);
      const rv = fbm2D(wx * 0.0045, wz * 0.0045, 2, seed + 5237);
      const standNoise = fbm2D(wx * 0.0024, wz * 0.0024, 3, seed + 5119);

      const species = pickOuterSpecies(clamp(rv * 0.65 + varC * 0.35, 0, 1), varC, density);
      const hCode = Math.round(clamp(0.56 + standNoise * 0.42, 0.30, 1.0) * 255);
      const baseH = decodeTreeHeightM(hCode, species);
      const heightM = clamp(baseH * (0.72 + varB * 0.56), 4.0, MAX_BAKED_TREE_HEIGHT_M);
      const widthM = heightM * speciesWidthRatio(species) * (0.86 + varA * 0.28);

      // Final strict border check using exact rotated billboard radius
      if (!isTreeStrictlyOutsideMap(wx, wz, halfM, widthM, OUTER_BORDER_MARGIN_M)) continue;

      const visual = computeTreeVisualSeed(id, seed);
      out.push({
        wx,
        wy,
        wz,
        widthM,
        heightM,
        species,
        variantIndex: visual.variantIndex,
        hueShift: visual.hueShift,
        brightnessMult: visual.brightnessMult,
      });
    }
  }

  return out;
}

function collectOuterImpostorSites(
  heights: Float32Array,
  biomeRgba: Uint8Array,
  waterSurface: Float32Array,
  gridSize: number,
  outerSpanM: number,
  halfM: number,
  extentM: number,
  seed: number,
): Float32Array {
  const out: number[] = [];
  const fringeMaxM = Math.min(OUTER_CLUMP_FRINGE_MAX_M, extentM * 0.25);
  const cellM = 58;
  const outerHalf = halfM + fringeMaxM;
  const minG = Math.floor(-outerHalf / cellM);
  const maxG = Math.floor(outerHalf / cellM);

  const sampleRgba = (wx: number, wz: number): [number, number] => {
    const forestA = sampleOuterBiomeForestBilinear(biomeRgba, gridSize, outerSpanM, wx, wz);
    const isWater = isOuterWaterNear(waterSurface, gridSize, outerSpanM, wx, wz) ? 1 : 0;
    return [forestA, isWater];
  };

  for (let gz = minG; gz <= maxG; gz++) {
    for (let gx = minG; gx <= maxG; gx++) {
      const jx = hash2D(gx, gz, seed + 17);
      const jz = hash2D(gx, gz, seed + 31);
      const wx = (gx + 0.15 + jx * 0.7) * cellM;
      const wz = (gz + 0.15 + jz * 0.7) * cellM;

      const overX = Math.max(0, Math.abs(wx) - halfM);
      const overZ = Math.max(0, Math.abs(wz) - halfM);
      const distOut = Math.hypot(overX, overZ);
      if (distOut < 16 || distOut > fringeMaxM) continue;

      const [forestA, isWater] = sampleRgba(wx, wz);
      if (isWater > 0.5 || forestA < 0.24) continue;

      const falloff = Math.pow(1 - distOut / fringeMaxM, 1.45);
      const prob = clamp(forestA * falloff * 0.94, 0, 0.88);
      if (hash2D(gx, gz, seed + 53) > prob) continue;

      // Reject overly steep slopes
      const h = sampleHeightfieldWorld(heights, gridSize, outerSpanM, wx, wz);
      const hE = sampleHeightfieldWorld(heights, gridSize, outerSpanM, wx + 40, wz);
      const hN = sampleHeightfieldWorld(heights, gridSize, outerSpanM, wx, wz - 40);
      const slope = Math.hypot(hE - h, hN - h) / 40;
      if (slope > 0.65) continue;

      const rv = hash2D(gx, gz, seed + 79);
      const sizeR = hash2D(gx, gz, seed + 97);
      const sizeA = hash2D(gx, gz, seed + 113);
      const species =
        rv > 0.62
          ? SPECIES_CONIFER
          : rv > 0.38
            ? SPECIES_BROADLEAF
            : rv > 0.18
              ? SPECIES_PINE
              : SPECIES_BIRCH;

      // Match in-map tree heights (decodeTreeHeightM) and 16 m Tier-3 block impostor widths
      const hCode = Math.round(clamp(0.45 + sizeR * 0.48, 0.25, 0.98) * 255);
      const heightM = clamp(decodeTreeHeightM(hCode, species) * (0.85 + sizeA * 0.25), 10, 30);
      const widthM = clamp(heightM * speciesWidthRatio(species) * (1.05 + sizeA * 0.35), 9, 22);

      // Strictly outside playable map including full rotated billboard width
      if (!isTreeStrictlyOutsideMap(wx, wz, halfM, widthM, OUTER_BORDER_MARGIN_M)) continue;

      out.push(wx, h, wz, widthM, heightM, species);
      if (out.length >= OUTER_MAX_IMPOSTORS * 6) {
        return new Float32Array(out);
      }
    }
  }
  return new Float32Array(out);
}

/**
 * Extracts a compact, deterministic outer landscape snapshot around the playable square.
 */
export function buildOuterLandscape(p: BuildOuterLandscapeParams): OuterLandscapeData {
  const {
    flowAnalysis,
    sizeM,
    halfM,
    gridSize: innerGrid,
    heights: innerHeights,
    activeWaterSurface,
    biomeMask,
    colorTintSize,
    colorTintRgb,
    ecology,
    rivers,
    seaLevelY,
    minElev,
    maxElev,
    sliders,
    lat,
    lon,
    treeLineM,
  } = p;

  const maxAvailExtent = Math.max(1000, Math.floor((flowAnalysis.spanM - sizeM) * 0.5));
  const extentM = Math.min(OUTER_EXTENT_M, maxAvailExtent);
  const outerSpanM = sizeM + extentM * 2;
  const outerHalfM = halfM + extentM;
  const gSize = OUTER_GRID_SIZE;
  const bN = OUTER_BORDER_SAMPLES;
  const seed = computeBiomeSeed(lat, lon);
  const snowCfg = resolveMapSnowConfig(sliders, lat, treeLineM);

  const borderHeightsNorth = new Float32Array(bN);
  const borderHeightsSouth = new Float32Array(bN);
  const borderHeightsWest = new Float32Array(bN);
  const borderHeightsEast = new Float32Array(bN);

  const bColN = new Uint8Array(bN * 3);
  const bColS = new Uint8Array(bN * 3);
  const bColW = new Uint8Array(bN * 3);
  const bColE = new Uint8Array(bN * 3);

  const bForN = new Uint8Array(bN);
  const bForS = new Uint8Array(bN);
  const bForW = new Uint8Array(bN);
  const bForE = new Uint8Array(bN);

  const bWatN = new Float32Array(bN).fill(NaN);
  const bWatS = new Float32Array(bN).fill(NaN);
  const bWatW = new Float32Array(bN).fill(NaN);
  const bWatE = new Float32Array(bN).fill(NaN);

  const ecoMask = ecology && ecology.warpedBiomeMask.length === ecology.size * ecology.size ? ecology.warpedBiomeMask : null;
  const ecoRgba = ecology && ecology.ecoRgba.length === ecology.size * ecology.size * 4 ? ecology.ecoRgba : null;
  const ecoSize = ecology?.size ?? 0;

  const sampleEdgeProps = (
    wx: number,
    wz: number,
    inX: number,
    inZ: number,
    outH: Float32Array,
    outC: Uint8Array,
    outF: Uint8Array,
    outW: Float32Array,
    idx: number,
  ) => {
    outH[idx] = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, wx, wz);

    const u = clamp((wx + halfM) / sizeM, 0, 1);
    const v = clamp((wz + halfM) / sizeM, 0, 1);
    const gx = clamp(Math.round(u * (innerGrid - 1)), 0, innerGrid - 1);
    const gz = clamp(Math.round(v * (innerGrid - 1)), 0, innerGrid - 1);
    const bCode = ecoMask
      ? ecoMask[clamp(Math.round(v * (ecoSize - 1)), 0, ecoSize - 1) * ecoSize + clamp(Math.round(u * (ecoSize - 1)), 0, ecoSize - 1)]
      : biomeMask[gz * innerGrid + gx];

    const [br, bg, bb] = biomeBaseRgb(bCode);
    const tx = clamp(Math.round(u * (colorTintSize - 1)), 0, colorTintSize - 1);
    const tz = clamp(Math.round(v * (colorTintSize - 1)), 0, colorTintSize - 1);
    const to = (tz * colorTintSize + tx) * 3;
    const tr = colorTintRgb[to] || 128;
    const tg = colorTintRgb[to + 1] || 128;
    const tb = colorTintRgb[to + 2] || 128;
    const tLum = Math.max(20, tr * 0.299 + tg * 0.587 + tb * 0.114);
    const cr = clamp(tr / tLum, 0.78, 1.22);
    const cg = clamp(tg / tLum, 0.78, 1.22);
    const cb = clamp(tb / tLum, 0.78, 1.22);

    let eR = clamp(br * lerp(1, cr, 0.35), 14, 230);
    let eG = clamp(bg * lerp(1, cg, 0.35), 14, 230);
    let eB = clamp(bb * lerp(1, cb, 0.35), 14, 230);
    if (snowCfg.enabled) {
      const hHere = outH[idx];
      const d = 16;
      const hL = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, wx - d, wz);
      const hR = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, wx + d, wz);
      const hU = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, wx, wz - d);
      const hD = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, wx, wz + d);
      const dx = (hR - hL) / (2 * d);
      const dz = (hD - hU) / (2 * d);
      const nLen = Math.hypot(-dx, 1, -dz) || 1;
      const slopeDeg = Math.acos(clamp(1 / nLen, 0, 1)) * (180 / Math.PI);
      const northFacing = clamp(dz / nLen, -1, 1);
      const lap = (hL + hR + hU + hD) * 0.25 - hHere;
      const ridgeCurv = clamp((-lap / d) * 6.5, -1, 1);
      const s = evaluateSnowAt({
        wx,
        wz,
        elevM: hHere,
        slopeDeg,
        ridgeCurv,
        northFacing,
        baseSnowLineM: snowCfg.baseSnowLineM,
        enabled: true,
        seed,
      });
      if (s.coverage > 0.005) {
        const dN = fbm2D(wx * 0.0075, wz * 0.0075, 2, seed + 601);
        const rN = Math.sin((wz * 0.03 + wx * 0.01)) * 0.5 + 0.5;
        [eR, eG, eB] = computeSnowRgb({
          coverage: s.coverage,
          dusting: s.dusting,
          deep: s.deep,
          ridgeCurv,
          detailNoise01: dN,
          rippleNoise01: rN,
          glintRoll01: hash2D(Math.round(wx), Math.round(wz), seed + 9311),
          baseR: eR,
          baseG: eG,
          baseB: eB,
        });
      }
    }
    outC[idx * 3] = Math.round(eR);
    outC[idx * 3 + 1] = Math.round(eG);
    outC[idx * 3 + 2] = Math.round(eB);

    let fVal = bCode === BIOME_FOREST ? 210 : 0;
    if (ecoRgba) {
      const ex = clamp(Math.round(u * (ecoSize - 1)), 0, ecoSize - 1);
      const ez = clamp(Math.round(v * (ecoSize - 1)), 0, ecoSize - 1);
      fVal = Math.max(fVal, ecoRgba[(ez * ecoSize + ex) * 4 + 3]);
    }
    outF[idx] = fVal;

    // Look slightly inward (~0..28 m) for exiting river/lake surface height
    let wy = NaN;
    for (let s = 0; s <= 4; s++) {
      const sx = clamp(wx + inX * (s * 7), -halfM, halfM);
      const sz = clamp(wz + inZ * (s * 7), -halfM, halfM);
      const ix = clamp(Math.round(((sx + halfM) / sizeM) * (innerGrid - 1)), 0, innerGrid - 1);
      const iz = clamp(Math.round(((sz + halfM) / sizeM) * (innerGrid - 1)), 0, innerGrid - 1);
      const cand = activeWaterSurface[iz * innerGrid + ix];
      if (Number.isFinite(cand)) {
        wy = cand;
        break;
      }
    }
    outW[idx] = wy;
  };

  for (let i = 0; i < bN; i++) {
    const t = i / (bN - 1);
    const coord = -halfM + t * sizeM;
    sampleEdgeProps(coord, -halfM, 0, 1, borderHeightsNorth, bColN, bForN, bWatN, i);
    sampleEdgeProps(coord, halfM, 0, -1, borderHeightsSouth, bColS, bForS, bWatS, i);
    sampleEdgeProps(-halfM, coord, 1, 0, borderHeightsWest, bColW, bForW, bWatW, i);
    sampleEdgeProps(halfM, coord, -1, 0, borderHeightsEast, bColE, bForE, bWatE, i);
  }

  // 1. Sample coarse 35x35 km heights and blend seamlessly with the exact inner border over OUTER_BLEND_BAND_M
  const outerHeights = new Float32Array(gSize * gSize);
  const outerWater = new Float32Array(gSize * gSize).fill(NaN);
  const rawMin = minElev;
  const rawMax = maxElev;
  let outMin = Infinity;
  let outMax = -Infinity;

  const totalCells = flowAnalysis.size * flowAnalysis.size;
  const majorRiverAccum = Math.max(90, totalCells * 0.0085);

  for (let gz = 0; gz < gSize; gz++) {
    const wz = -outerHalfM + (gz / (gSize - 1)) * outerSpanM;
    for (let gx = 0; gx < gSize; gx++) {
      const wx = -outerHalfM + (gx / (gSize - 1)) * outerSpanM;
      const idx = gz * gSize + gx;

      const rawCoarse = sampleFloatBilinear(flowAnalysis.rawDem, flowAnalysis.size, flowAnalysis.spanM, wx, wz);
      let h = transformElevWithSliders(rawCoarse, rawMin, rawMax, sliders);

      const overX = Math.max(0, Math.abs(wx) - halfM);
      const overZ = Math.max(0, Math.abs(wz) - halfM);
      const distOut = Math.hypot(overX, overZ);

      if (distOut <= 0.001) {
        h = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, wx, wz);
      } else if (distOut < OUTER_BLEND_BAND_M * 1.45) {
        // Nearest point on inner border square
        const cx = clamp(wx, -halfM, halfM);
        const cz = clamp(wz, -halfM, halfM);
        const innerEdgeH = sampleHeightfieldWorld(innerHeights, innerGrid, sizeM, cx, cz);
        const blendT = smoothstep(0, OUTER_BLEND_BAND_M, distOut);
        h = lerp(innerEdgeH, h, blendT);
      }

      // Coarse basin rivers & lakes continuation ONLY when auto rivers are explicitly enabled
      if (distOut > 0) {
        if (sliders.autoRivers) {
          const accum = sampleFloatBilinear(flowAnalysis.accumCells, flowAnalysis.size, flowAnalysis.spanM, wx, wz);
          const filled = transformElevWithSliders(
            sampleFloatBilinear(flowAnalysis.filledDem, flowAnalysis.size, flowAnalysis.spanM, wx, wz),
            rawMin,
            rawMax,
            sliders,
          );
          const isBasinLake = filled - h > 3.5 && accum > 18;
          if (isBasinLake) {
            outerWater[idx] = filled - 0.35;
          } else if (accum >= majorRiverAccum) {
            outerWater[idx] = h + 0.6;
            h -= 1.2;
          }
        }
        if (seaLevelY !== null && h <= seaLevelY + 0.4) {
          const prevW = outerWater[idx];
          outerWater[idx] = Number.isFinite(prevW) ? Math.max(prevW, seaLevelY) : seaLevelY;
        }
      }

      outerHeights[idx] = h;
      if (h < outMin) outMin = h;
      if (h > outMax) outMax = h;
    }
  }

  // 2. Extend inner rivers that reach/approach the border straight outward following flow direction
  const cellM = outerSpanM / (gSize - 1);
  const stampOuterWater = (wx: number, wz: number, widthM: number, surfY: number) => {
    const rad = Math.max(cellM * 0.85, widthM * 0.72);
    const radC = Math.ceil(rad / cellM);
    const cgx = ((wx + outerHalfM) / outerSpanM) * (gSize - 1);
    const cgz = ((wz + outerHalfM) / outerSpanM) * (gSize - 1);
    const x0 = Math.max(0, Math.floor(cgx) - radC);
    const x1 = Math.min(gSize - 1, Math.ceil(cgx) + radC);
    const z0 = Math.max(0, Math.floor(cgz) - radC);
    const z1 = Math.min(gSize - 1, Math.ceil(cgz) + radC);

    for (let pz = z0; pz <= z1; pz++) {
      const gzM = -outerHalfM + (pz / (gSize - 1)) * outerSpanM;
      for (let px = x0; px <= x1; px++) {
        const gxM = -outerHalfM + (px / (gSize - 1)) * outerSpanM;
        if (Math.abs(gxM) < halfM - cellM * 0.25 && Math.abs(gzM) < halfM - cellM * 0.25) continue;
        const d = Math.hypot(gxM - wx, gzM - wz);
        if (d > rad) continue;
        const idx = pz * gSize + px;
        const prevW = outerWater[idx];
        outerWater[idx] = Number.isFinite(prevW) ? Math.max(prevW, surfY) : surfY;
        const sink = (1 - d / Math.max(1, rad)) * 2.8 + 0.6;
        if (outerHeights[idx] > surfY - sink) {
          outerHeights[idx] = Math.min(outerHeights[idx], surfY - sink);
        }
      }
    }
  };

  for (let ri = 0; ri < rivers.length; ri++) {
    const r = rivers[ri];
    if (r.points.length < 2 || r.riverClass === 'stream') continue;
    const ends: Array<[number, number]> = [
      [r.points.length - 1, r.points.length - 2],
      [0, 1],
    ];
    for (const [endIdx, prevIdx] of ends) {
      const ep = r.points[endIdx];
      const pp = r.points[prevIdx];
      const distToEdge = Math.min(halfM - Math.abs(ep.x), halfM - Math.abs(ep.z));
      if (distToEdge > 220) continue;

      let dirX = ep.x - pp.x;
      let dirZ = ep.z - pp.z;
      const dLen = Math.hypot(dirX, dirZ);
      if (dLen < 0.01) continue;
      dirX /= dLen;
      dirZ /= dLen;

      // Only continue rivers heading outward toward the border
      const outDot =
        (Math.abs(ep.x) >= Math.abs(ep.z) ? Math.sign(ep.x) * dirX : Math.sign(ep.z) * dirZ);
      if (outDot <= 0.15) continue;

      let wx = ep.x;
      let wz = ep.z;
      let surfY = ep.y;
      const stepM = Math.max(140, cellM * 0.9);
      const maxSteps = Math.ceil(extentM / stepM) + 2;
      const widthM = Math.max(24, ep.widthM);

      for (let st = 0; st < maxSteps; st++) {
        wx += dirX * stepM;
        wz += dirZ * stepM;
        if (Math.abs(wx) > outerHalfM + cellM || Math.abs(wz) > outerHalfM + cellM) break;

        // Gently steer downhill using coarse terrain gradient while keeping momentum
        const hW = transformElevWithSliders(
          sampleFloatBilinear(flowAnalysis.rawDem, flowAnalysis.size, flowAnalysis.spanM, wx - stepM, wz),
          rawMin,
          rawMax,
          sliders,
        );
        const hE = transformElevWithSliders(
          sampleFloatBilinear(flowAnalysis.rawDem, flowAnalysis.size, flowAnalysis.spanM, wx + stepM, wz),
          rawMin,
          rawMax,
          sliders,
        );
        const hN = transformElevWithSliders(
          sampleFloatBilinear(flowAnalysis.rawDem, flowAnalysis.size, flowAnalysis.spanM, wx, wz - stepM),
          rawMin,
          rawMax,
          sliders,
        );
        const hS = transformElevWithSliders(
          sampleFloatBilinear(flowAnalysis.rawDem, flowAnalysis.size, flowAnalysis.spanM, wx, wz + stepM),
          rawMin,
          rawMax,
          sliders,
        );
        let gx = -(hE - hW);
        let gz = -(hS - hN);
        const gLen = Math.hypot(gx, gz);
        if (gLen > 0.5) {
          gx /= gLen;
          gz /= gLen;
          dirX = dirX * 0.72 + gx * 0.28;
          dirZ = dirZ * 0.72 + gz * 0.28;
          const nLen = Math.max(1e-4, Math.hypot(dirX, dirZ));
          dirX /= nLen;
          dirZ /= nLen;
        }

        const localH = sampleHeightfieldWorld(outerHeights, gSize, outerSpanM, wx, wz);
        // Never climb uphill; match sea level when reaching the coast
        surfY = Math.min(surfY, Math.max(seaLevelY ?? -1e6, localH + 0.55));
        stampOuterWater(wx, wz, widthM * (1 + st * 0.025), surfY);
      }
    }
  }

  // 3. Build PS1 palette biomeRgba texture (RGB = colour, A = forest patch density for bumpy dark patches & impostors)
  const biomeRgba = new Uint8Array(gSize * gSize * 4);
  const edgeColScratch: [number, number, number] = [0, 0, 0];

  for (let gz = 0; gz < gSize; gz++) {
    const wz = -outerHalfM + (gz / (gSize - 1)) * outerSpanM;
    for (let gx = 0; gx < gSize; gx++) {
      const wx = -outerHalfM + (gx / (gSize - 1)) * outerSpanM;
      const idx = gz * gSize + gx;
      const o = idx * 4;
      const h = outerHeights[idx];

      // Local slope & 3x3 Laplacian curvature (convex ridge > 0, concave gully < 0)
      const hL = outerHeights[gz * gSize + Math.max(0, gx - 1)];
      const hR = outerHeights[gz * gSize + Math.min(gSize - 1, gx + 1)];
      const hU = outerHeights[Math.max(0, gz - 1) * gSize + gx];
      const hD = outerHeights[Math.min(gSize - 1, gz + 1) * gSize + gx];
      const slope = Math.hypot((hR - hL) / (2 * cellM), (hD - hU) / (2 * cellM));
      const lap = (hL + hR + hU + hD) * 0.25 - h;
      const ridgeCurv = clamp((-lap / Math.max(12, cellM)) * 7.5, -1, 1);

      const fPatch = fbm2D(wx * 0.0014, wz * 0.0014, 3, seed + 313);
      const detailN = fbm2D(wx * 0.0075, wz * 0.0075, 2, seed + 601);
      const streakN = fbm2D(wx * 0.0042 + h * 0.003, wz * 0.0042 - h * 0.002, 2, seed + 709);
      const isWater = Number.isFinite(outerWater[idx]);

      let r: number;
      let g: number;
      let b: number;
      let forestA = 0;

      if (isWater) {
        r = 46;
        g = 74;
        b = 88;
        forestA = 0;
      } else {
        const localTl = computeLocalTreeLineM(wx, wz, treeLineM, seed);
        const krummholzN = sampleKrummholzPatchNoise(wx, wz, seed);
        const zones = computeAlpineZoneWeights(h, localTl, krummholzN);
        const alpineW = clamp(Math.max(zones.subalpine, zones.alpine), 0, 1);

        if (alpineW > 0.02) {
          // Lower-altitude base blended cleanly into Carpathian alpine ridges (NO snow)
          const altFade = 1 - smoothstep(localTl * 0.68, localTl * 0.99, h);
          const fScore = fPatch * altFade;
          const meadowT = 0.88 + detailN * 0.24;
          const mr = 86 * meadowT;
          const mg = 104 * meadowT;
          const mb = 56 * meadowT;
          const fr = 48 + detailN * 18;
          const fg = 66 + detailN * 20;
          const fb = 34 + detailN * 12;
          const fMix = smoothstep(0.36, 0.60, fScore);
          const baseR = lerp(mr, fr, fMix);
          const baseG = lerp(mg, fg, fMix);
          const baseB = lerp(mb, fb, fMix);
          const baseForA = Math.round(clamp(fMix, 0, 1) * 255);

          const [ar, ag, ab, aForA] = computeCarpathianAlpineRgb({
            slope,
            ridgeCurv,
            subalpineWeight: zones.subalpine,
            alpineWeight: zones.alpine,
            patchNoise01: krummholzN * 0.58 + fPatch * 0.42,
            detailNoise01: detailN,
            streakNoise01: streakN,
          });
          r = lerp(baseR, ar, alpineW);
          g = lerp(baseG, ag, alpineW);
          b = lerp(baseB, ab, alpineW);
          forestA = Math.round(lerp(baseForA, aForA, alpineW));
        } else if (slope > 0.62) {
          // Genuinely steep lowland cliffs only
          const rockTone = 0.82 + detailN * 0.34;
          const warmRock = clamp((streakN - 0.3) * 2.0, 0, 1);
          r = lerp(88, 108, warmRock) * rockTone;
          g = lerp(86, 98, warmRock) * rockTone;
          b = lerp(82, 86, warmRock) * rockTone;
          forestA = 0;
        } else {
          const altFade = 1 - smoothstep(localTl * 0.68, localTl * 0.99, h);
          const fScore = fPatch * altFade;
          const meadowT = 0.88 + detailN * 0.24;
          const mr = 86 * meadowT;
          const mg = 104 * meadowT;
          const mb = 56 * meadowT;

          const fr = 48 + detailN * 18;
          const fg = 66 + detailN * 20;
          const fb = 34 + detailN * 12;

          const fMix = smoothstep(0.36, 0.60, fScore);
          r = lerp(mr, fr, fMix);
          g = lerp(mg, fg, fMix);
          b = lerp(mb, fb, fMix);
          forestA = Math.round(clamp(fMix, 0, 1) * 255);
        }

        // Apply identical unified 3-zone snow rules to the outside landscape
        if (snowCfg.enabled) {
          const dxS = (hR - hL) / (2 * cellM);
          const dzS = (hD - hU) / (2 * cellM);
          const nLen = Math.hypot(-dxS, 1, -dzS) || 1;
          const slopeDeg = Math.acos(clamp(1 / nLen, 0, 1)) * (180 / Math.PI);
          const northFacing = clamp(dzS / nLen, -1, 1);
          const s = evaluateSnowAt({
            wx,
            wz,
            elevM: h,
            slopeDeg,
            ridgeCurv,
            northFacing,
            baseSnowLineM: snowCfg.baseSnowLineM,
            enabled: true,
            seed,
          });
          if (s.coverage > 0.005) {
            const rippleN = Math.sin((wz * 0.03 + wx * 0.01) + fPatch * 3.1) * 0.5 + 0.5;
            [r, g, b] = computeSnowRgb({
              coverage: s.coverage,
              dusting: s.dusting,
              deep: s.deep,
              ridgeCurv,
              detailNoise01: detailN,
              rippleNoise01: rippleN,
              glintRoll01: hash2D(gx, gz, seed + 9311),
              baseR: r,
              baseG: g,
              baseB: b,
            });
            // Keep forestA slightly muted in deep snow without removing outer forest placement
            forestA = Math.round(forestA * (1 - s.deep * 0.15));
          }
        }
      }

      // Blend seamlessly into the nearest inner edge colour & forest density across 0..480 m
      const overX = Math.max(0, Math.abs(wx) - halfM);
      const overZ = Math.max(0, Math.abs(wz) - halfM);
      const distOut = Math.hypot(overX, overZ);
      if (distOut < 480 && !isWater) {
        let t01 = 0.5;
        let edgeRgb = bColN;
        let edgeFor = bForN;
        if (Math.abs(wx) >= Math.abs(wz)) {
          t01 = (wz + halfM) / sizeM;
          edgeRgb = wx < 0 ? bColW : bColE;
          edgeFor = wx < 0 ? bForW : bForE;
        } else {
          t01 = (wx + halfM) / sizeM;
          edgeRgb = wz < 0 ? bColN : bColS;
          edgeFor = wz < 0 ? bForN : bForS;
        }
        sampleEdgeRgb(edgeRgb, t01, edgeColScratch);
        const ef = sampleEdgeByte(edgeFor, t01);
        const w = 1 - smoothstep(0, 480, distOut);
        r = lerp(r, edgeColScratch[0], w);
        g = lerp(g, edgeColScratch[1], w);
        b = lerp(b, edgeColScratch[2], w);
        forestA = Math.round(lerp(forestA, ef, w));
      }

      biomeRgba[o] = Math.round(clamp(r, 12, 232));
      biomeRgba[o + 1] = Math.round(clamp(g, 12, 232));
      biomeRgba[o + 2] = Math.round(clamp(b, 12, 232));
      biomeRgba[o + 3] = Math.round(clamp(forestA, 0, 255));
    }
  }

  // 4. Scatter narrow thinning fringe of cheap outer forest impostors just beyond the border
  const impostorSites = collectOuterImpostorSites(
    outerHeights,
    biomeRgba,
    outerWater,
    gSize,
    outerSpanM,
    halfM,
    extentM,
    seed,
  );

  return {
    extentM,
    halfM,
    gridSize: gSize,
    heights: outerHeights,
    biomeRgba,
    waterSurface: outerWater,
    borderSamples: bN,
    borderHeightsNorth,
    borderHeightsSouth,
    borderHeightsWest,
    borderHeightsEast,
    impostorSites,
    minElev: Number.isFinite(outMin) ? outMin : minElev,
    maxElev: Number.isFinite(outMax) ? outMax : maxElev,
  };
}
