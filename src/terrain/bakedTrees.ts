/**
 * Pure deterministic tree baker, compact 64 m cell decoder, and 16 m block impostor builder.
 * Every rendering tier (0-150 m full tree, 150-500 m single billboard, >500 m 16 m block impostor),
 * Preview3D, collision, and future chopping all read from this single source of truth.
 * ZERO Three.js or DOM imports (unit-testable in Node & runnable in Web Worker).
 */

import { clamp } from '../core/math';
import { hash2D } from '../core/noise';
import {
  computeAlpineZoneWeights,
  computeLocalTreeLineM,
  sampleKrummholzPatchNoise,
} from '../world/alpineZones';
import {
  FOREST_TYPE_ALPINE,
  FOREST_TYPE_BOREAL,
  FOREST_TYPE_BROADLEAF,
  FOREST_TYPE_PINE_HEATH,
  FOREST_TYPE_RIPARIAN,
  FOREST_WEIGHT_COUNT,
  pickWeightedForestType,
} from '../world/biomeEcology';
import {
  decodeTreeHeightM,
  sampleForestFieldUV,
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DEAD_TREE,
  SPECIES_DWARF_PINE,
  SPECIES_NONE,
  SPECIES_PINE,
  SPECIES_WILLOW,
  type ForestField,
  type ForestSpeciesCode,
} from '../world/forestField';
import { computeGladeNormDist, type SunnyGladeSite } from '../world/sunnyGlade';
import { sampleHeightfieldWorld } from './heightfield';
import type { BakedTreeCell, BakedTreeData, WaterTile, WaterTileMeta } from './mapTypes';
import { sampleWaterSdfWorld } from './waterSdf';
import { sampleWaterTilesWithMargin } from './waterTiles';

export const TREE_CELL_M = 64;
export const IMPOSTOR_BLOCK_M = 16;
export const IMPOSTOR_BLOCKS_PER_CELL = TREE_CELL_M / IMPOSTOR_BLOCK_M; // 4
export const TREE_SPACING_M = 4.5;
export const MAX_BAKED_TREE_HEIGHT_M = 45;

/** Canonical tier transition distances (metres). */
export const TREE_TIER_NEAR_END_M = 150;
export const TREE_TIER_BILLBOARD_END_M = 500;
export const MIN_TREE_IMPOSTOR_DIST_M = 500; // hard floor: Tier 3 clump impostors never render within 500 m
export const MAX_DWARF_PINE_HEIGHT_M = 6.2; // low krummholz pine never balloons into tall trees
export const TREE_FADE_HALF_M = 3.5; // tight cross-fade spans [146.5,153.5] and [496.5,503.5] without see-through ghosting
export const TREE_HYSTERESIS_M = 8; // prevents flicker when stepping across thresholds
export const TREE_PREFETCH_MARGIN_M = 128; // load cells 2x64m before visible range
export const TREE_ROOT_SINK_M = 0.65; // keeps bases grounded under coarse distant terrain LODs

/** Far forest transition distances: detailed -> impostor -> full clumps -> sparse horizon clumps -> terrain canopy. */
export const TREE_CLUMP_SPARSE_START_M = 1600;
export const TREE_CANOPY_END_M = 2800;
export const TREE_SPARSE_CLUMP_KEEP_FRAC = 0.52;

export type BakedTreeTier = 'full' | 'billboard' | 'impostor';
export type ForestDistanceLevel = 'detailed' | 'impostor' | 'clump' | 'canopy';

export interface ForestDistanceLevelParams {
  nearEndM?: number;
  billboardEndM?: number;
  clumpStartM?: number;
  canopyEndM?: number;
  hysteresisM?: number;
}

export interface TreeVisualSeed {
  /** Deterministic sprite variant 0..2 seeded strictly from tree ID + map seed. */
  variantIndex: 0 | 1 | 2;
  /** Subtle warm/cool hue shift in [-0.045, +0.045], zero-mean. */
  hueShift: number;
  /** Subtle brightness multiplier in [0.88, 1.12], centered at 1.0. */
  brightnessMult: number;
}

export interface DecodedBakedTree {
  id: number;
  wx: number;
  wy: number;
  wz: number;
  species: ForestSpeciesCode;
  heightM: number;
  widthM: number;
  trunkRadiusM: number;
  yaw: number;
  colorRgb: readonly [number, number, number];
  visual: TreeVisualSeed;
}

export interface TreeImpostorBlock {
  cellX: number;
  cellZ: number;
  bx: number;
  bz: number;
  /** World anchor (weighted/mean position of member baked trees). */
  wx: number;
  wy: number;
  wz: number;
  /** Total span covering member crowns. */
  widthM: number;
  /** Vertical extent from lowest member base to tallest member crown. */
  heightM: number;
  /** Dominant species for matching silhouette card texture. */
  species: ForestSpeciesCode;
  /** Area-weighted canonical crown color [0..1] RGB. */
  r: number;
  g: number;
  b: number;
  treeCount: number;
  /** Exact stable IDs of member baked trees (active only). */
  treeIds: number[];
  /** Area-weighted hue shift derived from member trees [-0.045, +0.045]. */
  hueShift: number;
  /** Area-weighted brightness multiplier derived from member trees [0.88, 1.12]. */
  brightMult: number;
  /** Fraction [0..1] of conifer-like crown area inside this block. */
  coniferFrac: number;
  /** Deterministic [0..1) seed folded from member tree IDs for uneven outline variant & peak pattern. */
  outlineSeed: number;
  /** Normalized [0..1] height spread among member tree tops for jagged ridgeline modulation. */
  heightSpread: number;
}

export interface TreeCellKeyedMap {
  data: BakedTreeData;
  cellMap: Map<string, BakedTreeCell>;
}

export function treeCellKey(cx: number, cz: number): string {
  return `${cx},${cz}`;
}

export function computeMapTreeSeed(lat: number, lon: number): number {
  const a = Math.round(lat * 100000) | 0;
  const b = Math.round(lon * 100000) | 0;
  let h = (Math.imul(a, 374761393) + Math.imul(b, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Fast deterministic [0, 1) hash from a uint32 ID and uint32 salt. */
export function hashId01(id: number, salt: number): number {
  let h = (Math.imul(id | 0, 0x27d4eb2d) ^ (salt | 0)) | 0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/**
 * Computes deterministic sprite variant, hue shift, and brightness multiplier
 * strictly from a tree's stable ID and map seed so every render tier matches identically.
 */
export function computeTreeVisualSeed(id: number, mapSeed: number): TreeVisualSeed {
  const vRoll = hashId01(id, mapSeed ^ 0x3c6ef372);
  const hRoll = hashId01(id, mapSeed ^ 0x6a09e667);
  const bRoll = hashId01(id, mapSeed ^ 0xbb67ae85);
  const variantIndex = (Math.min(2, Math.floor(vRoll * 3)) as 0 | 1 | 2);
  const hueShift = (hRoll * 2 - 1) * 0.045;
  const brightnessMult = 0.88 + bRoll * 0.24;
  return { variantIndex, hueShift, brightnessMult };
}

/** Fast deterministic [0, 1) hash from integer grid coordinates and seed. */
function hashGrid01(gx: number, gz: number, seed: number): number {
  let h = (Math.imul(gx | 0, 374761393) + Math.imul(gz | 0, 668265263) + Math.imul(seed | 0, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function speciesWidthRatio(sp: ForestSpeciesCode): number {
  switch (sp) {
    case SPECIES_CONIFER:
      return 0.48;
    case SPECIES_PINE:
      return 0.52;
    case SPECIES_DWARF_PINE:
      return 1.08;
    case SPECIES_BIRCH:
      return 0.62;
    case SPECIES_WILLOW:
      return 0.92;
    case SPECIES_DEAD_TREE:
      return 0.56;
    case SPECIES_BROADLEAF:
    case SPECIES_AUTUMN_BROADLEAF:
    default:
      return 0.78;
  }
}

export function speciesCrownBaseFrac(sp: ForestSpeciesCode): number {
  if (
    sp === SPECIES_DWARF_PINE ||
    sp === SPECIES_PINE ||
    sp === SPECIES_WILLOW ||
    sp === SPECIES_DEAD_TREE
  ) {
    return 0.0;
  }
  if (sp === SPECIES_CONIFER) return 0.14;
  return 0.30;
}

export function speciesTrunkRadius(sp: ForestSpeciesCode, heightM: number): number {
  if (sp === SPECIES_DWARF_PINE) return 0.16;
  if (sp === SPECIES_DEAD_TREE) return clamp(heightM * 0.018, 0.18, 0.45);
  return clamp(heightM * 0.022, 0.22, 0.62);
}

/**
 * Canonical normalized [0..1] RGB canopy palette shared by:
 * - Tier 2 single-tree billboards
 * - Tier 3 16 m block impostors
 * - Preview3D tree impostors
 * Matches the painted procedural foliage textures in src/textures/foliage.ts.
 */
export function speciesCanopyColorRgb(sp: ForestSpeciesCode): readonly [number, number, number] {
  switch (sp) {
    case SPECIES_CONIFER:
      return [0.20, 0.36, 0.22];
    case SPECIES_PINE:
      return [0.27, 0.40, 0.23];
    case SPECIES_DWARF_PINE:
      return [0.28, 0.42, 0.26];
    case SPECIES_BROADLEAF:
      return [0.33, 0.49, 0.21];
    case SPECIES_BIRCH:
      return [0.50, 0.60, 0.28];
    case SPECIES_WILLOW:
      return [0.39, 0.54, 0.27];
    case SPECIES_AUTUMN_BROADLEAF:
      return [0.68, 0.42, 0.16];
    case SPECIES_DEAD_TREE:
      return [0.38, 0.34, 0.29];
    default:
      return [0.28, 0.43, 0.23];
  }
}

export function isConiferLikeSpecies(sp: ForestSpeciesCode): boolean {
  return sp === SPECIES_CONIFER || sp === SPECIES_PINE || sp === SPECIES_DWARF_PINE;
}

export function isBroadleafLikeSpecies(sp: ForestSpeciesCode): boolean {
  return sp === SPECIES_BROADLEAF || sp === SPECIES_AUTUMN_BROADLEAF || sp === SPECIES_WILLOW;
}

/** Exact deterministic heightfield normal Y & cliff-lip check matching vegetation rules. */
function isSlopeWalkableForTree(
  heights: Float32Array,
  gridSize: number,
  sizeM: number,
  wx: number,
  wz: number,
  centerH: number,
): boolean {
  const step = 2.0;
  const hW = sampleHeightfieldWorld(heights, gridSize, sizeM, wx - step, wz);
  const hE = sampleHeightfieldWorld(heights, gridSize, sizeM, wx + step, wz);
  const hN = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz - step);
  const hS = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz + step);

  // Root-zone cliff-lip guard (~32.6 deg max drop over 2.0 m)
  const maxDropM = 1.28;
  if (
    Math.abs(centerH - hW) > maxDropM ||
    Math.abs(centerH - hE) > maxDropM ||
    Math.abs(centerH - hN) > maxDropM ||
    Math.abs(centerH - hS) > maxDropM
  ) {
    return false;
  }

  // Approximate unit normal Y (must be >= 0.855 => slope <= ~31.2 deg)
  const gx = (hE - hW) / (2 * step);
  const gz = (hS - hN) / (2 * step);
  const ny = 1 / Math.sqrt(gx * gx + 1 + gz * gz);
  return ny >= 0.855;
}

export interface BakeTreesInput {
  seed: number;
  sizeM: number;
  halfM: number;
  gridSize: number;
  heights: Float32Array;
  activeWaterSurface: Float32Array;
  waterSdfSize: number;
  waterSdf?: Float32Array;
  waterTileMeta?: WaterTileMeta;
  waterTiles?: WaterTile[];
  waterTileMap?: Map<number, WaterTile>;
  bankWeight: Uint8Array;
  forestField: ForestField;
  treeLineM: number;
  sunnyGlades?: ReadonlyArray<SunnyGladeSite>;
  spacingM?: number;
  cellSizeM?: number;
  onProgress?: (frac: number) => void;
}

/**
 * Places every tree ONCE deterministically onto the final terrain using a map-seeded jittered grid (~4.5 m spacing).
 * Respects water, beaches, slope, treeline, and baked Sunny Glade openings.
 * Packs results sparsely into compact per-64 m cell typed arrays.
 */
export function bakeTreesForMap(input: BakeTreesInput): BakedTreeData {
  const cellSizeM = input.cellSizeM ?? TREE_CELL_M;
  const spacingM = input.spacingM ?? TREE_SPACING_M;
  const seed = input.seed >>> 0;
  const { sizeM, halfM, gridSize, heights, activeWaterSurface, bankWeight, forestField, treeLineM } = input;
  const glades = input.sunnyGlades ?? [];
  const waterTileMap = input.waterTileMap;
  const waterTileMeta = input.waterTileMeta;
  const hasWaterSdf = Boolean(input.waterSdf && input.waterSdfSize >= 8);
  const waterSdf = input.waterSdf;
  const waterSdfSize = input.waterSdfSize;

  const cols = Math.max(1, Math.round(sizeM / spacingM));
  const step = sizeM / cols;

  // Dynamic growable cell accumulators (only allocated when first tree lands inside a 64 m cell)
  interface CellAccum {
    cx: number;
    cz: number;
    localX: number[];
    localZ: number[];
    species: number[];
    size: number[];
    id: number[];
  }
  const accumMap = new Map<string, CellAccum>();
  let totalTrees = 0;

  // Pre-compute max glade bounding radius squared for fast rejection outside irregular glades
  const gladeBounds = glades.map((g) => ({
    site: g,
    maxR: g.radiusM * Math.max(1, g.aspect) * 1.88,
  }));

  const reportEvery = Math.max(1, Math.floor(cols / 16));
  const weightsScratch = new Float32Array(FOREST_WEIGHT_COUNT);

  for (let gz = 0; gz < cols; gz++) {
    if (input.onProgress && gz % reportEvery === 0) {
      input.onProgress(gz / cols);
    }
    const baseZ = -halfM + gz * step;
    const rowIdBase = gz * cols;

    for (let gx = 0; gx < cols; gx++) {
      const jx = hashGrid01(gx, gz, seed ^ 0x13579bdf);
      const jz = hashGrid01(gx, gz, seed ^ 0x2468ace1);
      const wx = -halfM + gx * step + (0.03 + jx * 0.94) * step;
      const wz = baseZ + (0.03 + jz * 0.94) * step;
      if (wx <= -halfM + 2 || wx >= halfM - 2 || wz <= -halfM + 2 || wz >= halfM - 2) continue;

      // Sample forest field
      const u = (wx + halfM) / sizeM;
      const v = (wz + halfM) / sizeM;
      let sampleDensity = 0;
      let sampleSpecies: ForestSpeciesCode = SPECIES_NONE;
      let sampleHeightM = 18;
      let sampleWeights: ArrayLike<number> | undefined;
      let insideGladeRing = false;

      // Fast check against rare Sunny Glade clearings / framing rings
      let gladeHandled = false;
      for (let gi = 0; gi < gladeBounds.length; gi++) {
        const gb = gladeBounds[gi];
        const dx = wx - gb.site.cx;
        const dz = wz - gb.site.cz;
        if (dx * dx + dz * dz > gb.maxR * gb.maxR) continue;
        const nd = computeGladeNormDist(wx, wz, gb.site);
        if (nd < 0.88) {
          gladeHandled = true;
          sampleDensity = 0;
          break;
        }
        if (nd < 1.38) {
          const base = sampleForestFieldUV(forestField, u, v);
          const ringT = 1.0 - Math.abs((nd - 1.12) / 0.26);
          const ringD = clamp(0.62 + ringT * 0.34, 0.58, 0.96);
          const roll = hash2D(Math.floor(wx * 0.08), Math.floor(wz * 0.08), 9613 + gb.site.id);
          sampleSpecies =
            roll > 0.62
              ? SPECIES_BROADLEAF
              : roll > 0.42
                ? SPECIES_BIRCH
                : roll > 0.22
                  ? SPECIES_CONIFER
                  : SPECIES_PINE;
          sampleDensity = Math.max(base.density, ringD);
          sampleHeightM = Math.max(base.heightM, 22 + roll * 9);
          insideGladeRing = true;
          gladeHandled = true;
          break;
        }
      }

      if (!gladeHandled) {
        // Check all 4 bilinear cell corners before skipping so forest edges NEVER cut along grid lines
        const fn = forestField.size;
        const fxi = clamp(Math.floor(u * (fn - 1)), 0, fn - 1);
        const fzi = clamp(Math.floor(v * (fn - 1)), 0, fn - 1);
        const fxi1 = Math.min(fn - 1, fxi + 1);
        const fzi1 = Math.min(fn - 1, fzi + 1);
        const row0 = fzi * fn;
        const row1 = fzi1 * fn;
        const roughMax = Math.max(
          forestField.density[row0 + fxi],
          forestField.density[row0 + fxi1],
          forestField.density[row1 + fxi],
          forestField.density[row1 + fxi1],
        );
        if (roughMax < 3) continue;

        const base = sampleForestFieldUV(forestField, u, v, weightsScratch);
        sampleDensity = base.density;
        sampleSpecies = base.species;
        sampleHeightM = base.heightM;
        sampleWeights = base.typeWeights;
      }

      if (sampleSpecies === SPECIES_NONE || sampleDensity < 0.012) continue;

      // Deterministic placement roll matching natural sparse-edge -> thick-core curve
      // (slightly softer exponent keeps total tree count balanced with wider 60-180 m soft edges & lone meadow trees)
      const keepRoll = hashGrid01(gx, gz, seed ^ 0x9e3779b1);
      const prob = clamp(Math.pow(sampleDensity, 1.18) * 0.96, 0, 0.96);
      if (keepRoll > prob) continue;

      // Deterministic species variation & height variance
      const id = (rowIdBase + gx + 1) >>> 0;
      const varB = hashId01(id, seed ^ 0x517cc1b7);
      const varC = hashId01(id, seed ^ 0x7f4a7c15);
      const varA = hashId01(id, seed ^ 0x9e3779b9);

      let instSpecies: ForestSpeciesCode = sampleSpecies;
      // Gradual 100-200 m biome-to-biome species mixing from shared 6-channel weights
      if (!insideGladeRing && sampleWeights) {
        const varT = hashId01(id, seed ^ 0x3b8f2d11);
        const pickedType = pickWeightedForestType(sampleWeights, varT);
        if (pickedType === FOREST_TYPE_ALPINE) {
          instSpecies = SPECIES_DWARF_PINE;
        } else if (pickedType === FOREST_TYPE_RIPARIAN) {
          instSpecies = varC > 0.45 ? SPECIES_WILLOW : SPECIES_BIRCH;
        } else if (pickedType === FOREST_TYPE_BOREAL) {
          instSpecies = varC > 0.80 ? SPECIES_BIRCH : SPECIES_CONIFER;
        } else if (pickedType === FOREST_TYPE_PINE_HEATH) {
          instSpecies = varC > 0.76 ? SPECIES_BIRCH : SPECIES_PINE;
        } else if (pickedType === FOREST_TYPE_BROADLEAF) {
          instSpecies = varC > 0.76 ? SPECIES_BIRCH : SPECIES_BROADLEAF;
        } else {
          // Mixed woods bridge
          instSpecies =
            varC < 0.34
              ? SPECIES_CONIFER
              : varC > 0.74
                ? SPECIES_BIRCH
                : varC > 0.60
                  ? SPECIES_PINE
                  : SPECIES_BROADLEAF;
        }
      }

      const deadChance = sampleDensity > 0.62 ? 0.055 : sampleDensity > 0.28 ? 0.025 : 0.008;
      if (!insideGladeRing && varC < deadChance && instSpecies !== SPECIES_DWARF_PINE && sampleDensity > 0.16) {
        instSpecies = SPECIES_DEAD_TREE;
      } else if (instSpecies === SPECIES_BROADLEAF && varC > 0.72) {
        instSpecies = SPECIES_AUTUMN_BROADLEAF;
      } else if (instSpecies === SPECIES_CONIFER && varC > 0.88) {
        instSpecies = SPECIES_PINE;
      }

      const treeH = clamp(sampleHeightM * (0.72 + varB * 0.56), 1.6, MAX_BAKED_TREE_HEIGHT_M);

      // Final heightfield elevation & wavy alpine treeline check
      const h = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz);
      if (!Number.isFinite(h)) continue;
      const tlBase = Math.max(120, treeLineM);
      const tlAmp = Math.min(115, Math.max(24, tlBase * 0.085));
      let finalH =
        instSpecies === SPECIES_DWARF_PINE
          ? clamp(treeH, 1.8, MAX_DWARF_PINE_HEIGHT_M)
          : treeH;
      if (h >= (tlBase - tlAmp) * 0.74) {
        const localTl = computeLocalTreeLineM(wx, wz, treeLineM, seed);
        const kz = computeAlpineZoneWeights(h, localTl, sampleKrummholzPatchNoise(wx, wz, seed));
        if (!kz.allowTallTrees) {
          // Strictly NO tall trees on alpine tops & summits — only low dwarf mountain pine patches
          if (instSpecies !== SPECIES_DWARF_PINE || kz.dwarfPinePatch < 0.14) continue;
          finalH = clamp(treeH, 1.8, MAX_DWARF_PINE_HEIGHT_M);
        } else if (kz.upperForest > 0.05 && instSpecies !== SPECIES_DWARF_PINE) {
          finalH = clamp(treeH * kz.spruceHeightScale, 2.2, MAX_BAKED_TREE_HEIGHT_M);
        }
      }
      const finalEstW = finalH * speciesWidthRatio(instSpecies) * (0.86 + varA * 0.28);

      // Water surface & beach/bank exclusion on the final terrain
      const igx = clamp(Math.round(u * (gridSize - 1)), 0, gridSize - 1);
      const igz = clamp(Math.round(v * (gridSize - 1)), 0, gridSize - 1);
      const hIdx = igz * gridSize + igx;
      if (!Number.isNaN(activeWaterSurface[hIdx])) continue;

      const bw = bankWeight[hIdx];
      if (instSpecies === SPECIES_WILLOW) {
        if (bw > 175) continue;
      } else {
        if (bw > 95) continue;
      }

      const sdfDist =
        waterTileMeta && waterTileMap
          ? sampleWaterTilesWithMargin(waterTileMeta, waterTileMap, wx, wz, 22)
          : hasWaterSdf && waterSdf
            ? sampleWaterSdfWorld(waterSdf, waterSdfSize, sizeM, wx, wz)
            : Infinity;

      const waterClearance =
        instSpecies === SPECIES_WILLOW ? 4.5 : Math.max(6.5, finalEstW * 0.52 + 3.2);
      if (sdfDist < waterClearance) continue;

      // Slope & cliff-lip check on final 4 m heightfield
      if (!isSlopeWalkableForTree(heights, gridSize, sizeM, wx, wz, h)) continue;

      // Pack into sparse 64 m cell
      const cellX = Math.floor(wx / cellSizeM);
      const cellZ = Math.floor(wz / cellSizeM);
      const ck = treeCellKey(cellX, cellZ);
      let cell = accumMap.get(ck);
      if (!cell) {
        cell = { cx: cellX, cz: cellZ, localX: [], localZ: [], species: [], size: [], id: [] };
        accumMap.set(ck, cell);
      }

      const lx = clamp(Math.round(((wx - cellX * cellSizeM) / cellSizeM) * 65535), 0, 65535);
      const lz = clamp(Math.round(((wz - cellZ * cellSizeM) / cellSizeM) * 65535), 0, 65535);
      const szU16 = clamp(Math.round((finalH / MAX_BAKED_TREE_HEIGHT_M) * 65535), 1, 65535);

      cell.localX.push(lx);
      cell.localZ.push(lz);
      cell.species.push(instSpecies);
      cell.size.push(szU16);
      cell.id.push(id);
      totalTrees++;
    }
  }

  const cells: BakedTreeCell[] = [];
  for (const a of accumMap.values()) {
    const count = a.id.length;
    if (count === 0) continue;
    cells.push({
      cx: a.cx,
      cz: a.cz,
      count,
      localX: Uint16Array.from(a.localX),
      localZ: Uint16Array.from(a.localZ),
      species: Uint8Array.from(a.species),
      size: Uint16Array.from(a.size),
      id: Uint32Array.from(a.id),
    });
  }

  input.onProgress?.(1);

  return {
    cellSizeM,
    spacingM,
    seed,
    totalTrees,
    cells,
  };
}

/** Builds an O(1) lookup map from cell key `"cx,cz"` -> BakedTreeCell. */
export function indexBakedTreeCells(data: BakedTreeData): Map<string, BakedTreeCell> {
  const map = new Map<string, BakedTreeCell>();
  for (let i = 0; i < data.cells.length; i++) {
    const c = data.cells[i];
    map.set(treeCellKey(c.cx, c.cz), c);
  }
  return map;
}

/**
 * Decodes a single tree from a compact 64 m BakedTreeCell into canonical world coordinates & dimensions.
 * Guarantees bit-for-bit identical position, height, width, yaw, species, and ID across all tiers.
 */
export function decodeBakedTree(
  cell: BakedTreeCell,
  index: number,
  cellSizeM: number,
  mapSeed: number,
  heightAt: (wx: number, wz: number) => number,
): DecodedBakedTree {
  const id = cell.id[index];
  const wx = cell.cx * cellSizeM + (cell.localX[index] / 65535) * cellSizeM;
  const wz = cell.cz * cellSizeM + (cell.localZ[index] / 65535) * cellSizeM;
  const species = cell.species[index] as ForestSpeciesCode;
  const rawHeightM = Math.max(0.5, (cell.size[index] / 65535) * MAX_BAKED_TREE_HEIGHT_M);
  const heightM =
    species === SPECIES_DWARF_PINE ? clamp(rawHeightM, 1.0, MAX_DWARF_PINE_HEIGHT_M) : rawHeightM;
  const varA = hashId01(id, mapSeed ^ 0x9e3779b9);
  const widthM = heightM * speciesWidthRatio(species) * (0.86 + varA * 0.28);
  const trunkRadiusM = speciesTrunkRadius(species, heightM);
  const yaw = varA * Math.PI * 2;
  const wy = heightAt(wx, wz);
  const colorRgb = speciesCanopyColorRgb(species);
  const visual = computeTreeVisualSeed(id, mapSeed);

  return {
    id,
    wx,
    wy,
    wz,
    species,
    heightM,
    widthM,
    trunkRadiusM,
    yaw,
    colorRgb,
    visual,
  };
}

/**
 * Groups active (non-removed) baked trees inside a 64 m cell into occupied 16 m x 16 m block impostors.
 * Emits zero impostors for empty blocks. Matches height, width, and crown color of member trees.
 */
export function buildImpostorBlocksForCell(
  cell: BakedTreeCell,
  cellSizeM: number,
  mapSeed: number,
  heightAt: (wx: number, wz: number) => number,
  removedIds?: ReadonlySet<number>,
): TreeImpostorBlock[] {
  const blocksPerSide = Math.max(1, Math.round(cellSizeM / IMPOSTOR_BLOCK_M));
  const numBlocks = blocksPerSide * blocksPerSide;

  interface BlockAccum {
    bx: number;
    bz: number;
    sumX: number;
    sumZ: number;
    minX: number;
    maxX: number;
    minZ: number;
    maxZ: number;
    minBaseY: number;
    maxTopY: number;
    minTopY: number;
    sumR: number;
    sumG: number;
    sumB: number;
    sumHue: number;
    sumBright: number;
    weightSum: number;
    coniferW: number;
    broadW: number;
    mixedW: number;
    dominantSpecies: ForestSpeciesCode;
    dominantW: number;
    idMix: number;
    treeCount: number;
    treeIds: number[];
  }

  const accums: Array<BlockAccum | null> = new Array(numBlocks).fill(null);

  for (let i = 0; i < cell.count; i++) {
    const id = cell.id[i];
    if (removedIds && removedIds.has(id)) continue;

    const lxM = (cell.localX[i] / 65535) * cellSizeM;
    const lzM = (cell.localZ[i] / 65535) * cellSizeM;
    const bx = clamp(Math.floor(lxM / IMPOSTOR_BLOCK_M), 0, blocksPerSide - 1);
    const bz = clamp(Math.floor(lzM / IMPOSTOR_BLOCK_M), 0, blocksPerSide - 1);
    const bi = bz * blocksPerSide + bx;

    const t = decodeBakedTree(cell, i, cellSizeM, mapSeed, heightAt);
    const hw = t.widthM * 0.5;
    const areaW = Math.max(1, t.widthM * t.heightM);
    const topY = t.wy + t.heightM;

    let acc = accums[bi];
    if (!acc) {
      acc = {
        bx,
        bz,
        sumX: 0,
        sumZ: 0,
        minX: Infinity,
        maxX: -Infinity,
        minZ: Infinity,
        maxZ: -Infinity,
        minBaseY: Infinity,
        maxTopY: -Infinity,
        minTopY: Infinity,
        sumR: 0,
        sumG: 0,
        sumB: 0,
        sumHue: 0,
        sumBright: 0,
        weightSum: 0,
        coniferW: 0,
        broadW: 0,
        mixedW: 0,
        dominantSpecies: t.species,
        dominantW: 0,
        idMix: (mapSeed ^ 0x9e3779b9) | 0,
        treeCount: 0,
        treeIds: [],
      };
      accums[bi] = acc;
    }

    acc.sumX += t.wx;
    acc.sumZ += t.wz;
    if (t.wx - hw < acc.minX) acc.minX = t.wx - hw;
    if (t.wx + hw > acc.maxX) acc.maxX = t.wx + hw;
    if (t.wz - hw < acc.minZ) acc.minZ = t.wz - hw;
    if (t.wz + hw > acc.maxZ) acc.maxZ = t.wz + hw;
    if (t.wy < acc.minBaseY) acc.minBaseY = t.wy;
    if (topY > acc.maxTopY) acc.maxTopY = topY;
    if (topY < acc.minTopY) acc.minTopY = topY;

    acc.sumR += t.colorRgb[0] * areaW;
    acc.sumG += t.colorRgb[1] * areaW;
    acc.sumB += t.colorRgb[2] * areaW;
    acc.sumHue += t.visual.hueShift * areaW;
    acc.sumBright += t.visual.brightnessMult * areaW;
    acc.weightSum += areaW;

    if (isConiferLikeSpecies(t.species)) acc.coniferW += areaW;
    else if (isBroadleafLikeSpecies(t.species)) acc.broadW += areaW;
    else acc.mixedW += areaW;

    if (areaW > acc.dominantW) {
      acc.dominantW = areaW;
      acc.dominantSpecies = t.species;
    }

    acc.idMix = (Math.imul(acc.idMix ^ (id | 0), 0x85ebca6b) + 0x27d4eb2d) | 0;
    acc.treeCount++;
    acc.treeIds.push(id);
  }

  const blocks: TreeImpostorBlock[] = [];
  for (let i = 0; i < numBlocks; i++) {
    const a = accums[i];
    if (!a || a.treeCount === 0) continue;

    let repSpecies: ForestSpeciesCode = a.dominantSpecies;
    if (a.coniferW >= a.broadW * 1.35 && a.coniferW >= a.mixedW) {
      repSpecies = SPECIES_CONIFER;
    } else if (a.broadW >= a.coniferW * 1.35 && a.broadW >= a.mixedW) {
      repSpecies = SPECIES_BROADLEAF;
    } else {
      repSpecies = a.dominantSpecies;
    }

    const invN = 1 / a.treeCount;
    const invW = 1 / Math.max(1e-5, a.weightSum);
    const blockH = Math.max(1.0, a.maxTopY - a.minBaseY);
    const coniferFrac = clamp(a.coniferW * invW, 0, 1);
    const outlineSeed = hashId01(a.idMix >>> 0, a.treeCount ^ mapSeed);
    const heightSpread = clamp((a.maxTopY - a.minTopY) / blockH, 0.12, 0.85);
    blocks.push({
      cellX: cell.cx,
      cellZ: cell.cz,
      bx: a.bx,
      bz: a.bz,
      wx: a.sumX * invN,
      wy: a.minBaseY,
      wz: a.sumZ * invN,
      widthM: Math.max(3.5, Math.max(a.maxX - a.minX, a.maxZ - a.minZ)),
      heightM: blockH,
      species: repSpecies,
      r: clamp(a.sumR * invW, 0, 1),
      g: clamp(a.sumG * invW, 0, 1),
      b: clamp(a.sumB * invW, 0, 1),
      treeCount: a.treeCount,
      treeIds: a.treeIds,
      hueShift: clamp(a.sumHue * invW, -0.05, 0.05),
      brightMult: clamp(a.sumBright * invW, 0.85, 1.15),
      coniferFrac,
      outlineSeed,
      heightSpread,
    });
  }

  return blocks;
}

/**
 * Pure helper computing all occupied 16 m impostor blocks across the entire baked map (used by Preview3D & tests).
 */
export function buildAllImpostorBlocks(
  data: BakedTreeData,
  heightAt: (wx: number, wz: number) => number,
  removedIds?: ReadonlySet<number>,
): TreeImpostorBlock[] {
  const out: TreeImpostorBlock[] = [];
  for (let i = 0; i < data.cells.length; i++) {
    const blocks = buildImpostorBlocksForCell(data.cells[i], data.cellSizeM, data.seed, heightAt, removedIds);
    for (let j = 0; j < blocks.length; j++) out.push(blocks[j]);
  }
  return out;
}

/**
 * Determines which render tier should display a tree at horizontal distance `distM`
 * with optional hysteresis based on its previous tier so standing on a threshold never flickers.
 */
export function resolveTreeTierWithHysteresis(
  distM: number,
  prevTier?: BakedTreeTier,
  nearEndM = TREE_TIER_NEAR_END_M,
  billboardEndM = TREE_TIER_BILLBOARD_END_M,
  hysteresisM = TREE_HYSTERESIS_M,
): BakedTreeTier {
  if (prevTier === 'full') {
    if (distM <= nearEndM + hysteresisM) return 'full';
    return distM <= billboardEndM + hysteresisM ? 'billboard' : 'impostor';
  }
  if (prevTier === 'billboard') {
    if (distM < nearEndM - hysteresisM) return 'full';
    if (distM <= billboardEndM + hysteresisM) return 'billboard';
    return 'impostor';
  }
  if (prevTier === 'impostor') {
    if (distM < billboardEndM - hysteresisM) {
      return distM < nearEndM - hysteresisM ? 'full' : 'billboard';
    }
    return 'impostor';
  }
  if (distM <= nearEndM) return 'full';
  if (distM <= billboardEndM) return 'billboard';
  return 'impostor';
}

/**
 * Selects the 4-stage distant forest level with hysteresis so moving across boundaries never pops or flickers:
 * - detailed: full 3D trees (0..150 m)
 * - impostor: simplified single-card tree impostors (150..500 m)
 * - clump: dense -> sparse larger clump impostors (500..1150 m)
 * - canopy: soft terrain canopy colour + fog (>1150 m)
 */
export function selectForestDistanceLevel(
  distM: number,
  prevLevel?: ForestDistanceLevel,
  params?: ForestDistanceLevelParams,
): ForestDistanceLevel {
  const nearEnd = params?.nearEndM ?? TREE_TIER_NEAR_END_M;
  const bbEnd = Math.max(nearEnd + 1, params?.billboardEndM ?? TREE_TIER_BILLBOARD_END_M);
  const clumpStart = Math.max(bbEnd, params?.clumpStartM ?? TREE_CLUMP_SPARSE_START_M);
  const canopyEnd = Math.max(clumpStart + 1, params?.canopyEndM ?? TREE_CANOPY_END_M);
  const h = Math.max(0, params?.hysteresisM ?? TREE_HYSTERESIS_M);

  const d = Math.max(0, distM);
  if (prevLevel === 'detailed') {
    if (d <= nearEnd + h) return 'detailed';
    if (d <= bbEnd + h) return 'impostor';
    return d <= canopyEnd + h ? 'clump' : 'canopy';
  }
  if (prevLevel === 'impostor') {
    if (d < nearEnd - h) return 'detailed';
    if (d <= bbEnd + h) return 'impostor';
    return d <= canopyEnd + h ? 'clump' : 'canopy';
  }
  if (prevLevel === 'clump') {
    if (d < nearEnd - h) return 'detailed';
    if (d < bbEnd - h) return 'impostor';
    if (d <= canopyEnd + h) return 'clump';
    return 'canopy';
  }
  if (prevLevel === 'canopy') {
    if (d < nearEnd - h) return 'detailed';
    if (d < bbEnd - h) return 'impostor';
    if (d < canopyEnd - h) return 'clump';
    return 'canopy';
  }

  if (d <= nearEnd) return 'detailed';
  if (d <= bbEnd) return 'impostor';
  if (d <= canopyEnd) return 'clump';
  return 'canopy';
}

/**
 * Deterministic filter selecting only prominent larger/taller tree clumps (~22% kept)
 * to sit above the soft distant terrain canopy color without causing pixel noise.
 */
export function isProminentFarClump(
  outlineSeed: number,
  heightM: number,
  treeCount: number,
): boolean {
  if (heightM < 13.5 || treeCount < 3) return false;
  const sizeBoost = clamp((heightM - 13.5) / 14, 0, 0.25) + clamp((treeCount - 3) / 10, 0, 0.2);
  const seedScore = clamp(outlineSeed, 0, 0.9999);
  return seedScore >= 1.0 - (TREE_SPARSE_CLUMP_KEEP_FRAC + sizeBoost * 0.12);
}

/**
 * Looks up a specific baked tree by stable ID across all cells (for tests and chopping).
 */
export function findBakedTreeById(
  data: BakedTreeData,
  targetId: number,
  heightAt: (wx: number, wz: number) => number,
): DecodedBakedTree | null {
  for (let ci = 0; ci < data.cells.length; ci++) {
    const cell = data.cells[ci];
    const ids = cell.id;
    for (let i = 0; i < cell.count; i++) {
      if (ids[i] === targetId) {
        return decodeBakedTree(cell, i, data.cellSizeM, data.seed, heightAt);
      }
    }
  }
  return null;
}

/**
 * Computes transferable ArrayBuffers inside a BakedTreeData payload for zero-copy Web Worker transfer.
 */
export function collectBakedTreeTransfers(data: BakedTreeData): Transferable[] {
  const transfers: Transferable[] = [];
  for (let i = 0; i < data.cells.length; i++) {
    const c = data.cells[i];
    transfers.push(c.localX.buffer, c.localZ.buffer, c.species.buffer, c.size.buffer, c.id.buffer);
  }
  return transfers;
}

/** Re-export helper so callers don't need extra imports for deterministic fallback tree height. */
export { decodeTreeHeightM };
