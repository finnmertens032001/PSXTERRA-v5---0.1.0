/**
 * Pure biome-mask-to-ForestField builder shared by mapWorker (baking) and HeightfieldWorld (legacy/fallback).
 * ZERO Three.js or DOM imports.
 */

import { clamp } from '../core/math';
import { fbm2D } from '../core/noise';
import {
  computeBiomeScaleFactor,
  computeBiomeSeed,
  computeMapEcology,
  FOREST_TYPE_ALPINE,
  FOREST_TYPE_BOREAL,
  FOREST_TYPE_BROADLEAF,
  FOREST_TYPE_NONE,
  FOREST_TYPE_PINE_HEATH,
  FOREST_TYPE_RIPARIAN,
  FOREST_TYPE_SUNNY_GLADE,
  FOREST_WEIGHT_COUNT,
} from '../world/biomeEcology';
import {
  FOREST_FIELD_SIZE,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DWARF_PINE,
  SPECIES_PINE,
  SPECIES_WILLOW,
  type ForestField,
} from '../world/forestField';
import { sampleHeightfieldWorld } from './heightfield';
import {
  BANK_MUD,
  BANK_REEDS,
  BANK_SAND,
  BIOME_FOREST,
  BIOME_GRASS,
  BIOME_SOIL,
  BIOME_WATER,
  type BankCode,
  type MapEcologySnapshot,
  type WaterTile,
  type WaterTileMeta,
} from './mapTypes';
import { sampleWaterSdfWorld } from './waterSdf';
import { indexWaterTiles, sampleWaterTilesWithMargin } from './waterTiles';

export interface BiomeForestInput {
  lat: number;
  lon?: number;
  sizeM: number;
  halfM: number;
  gridSize: number;
  spacingM: number;
  heights: Float32Array;
  activeWaterSurface: Float32Array;
  waterSdfSize: number;
  waterSdf?: Float32Array;
  waterTileMeta?: WaterTileMeta;
  waterTiles?: WaterTile[];
  waterTileMap?: Map<number, WaterTile>;
  biomeMask: Uint8Array;
  bankMask: Uint8Array;
  bankWeight: Uint8Array;
  treeLineM: number;
  /** Shared ecology snapshot produced once for 2D view, 3D preview, shader, and tree baking. */
  ecology?: MapEcologySnapshot;
}

function speciesForForestType(fType: number, detail: number): number {
  if (fType === FOREST_TYPE_ALPINE) return SPECIES_DWARF_PINE;
  if (fType === FOREST_TYPE_RIPARIAN) return detail > 0.5 ? SPECIES_WILLOW : SPECIES_BIRCH;
  if (fType === FOREST_TYPE_BOREAL) return detail > 0.80 ? SPECIES_BIRCH : SPECIES_CONIFER;
  if (fType === FOREST_TYPE_PINE_HEATH) return detail > 0.74 ? SPECIES_BIRCH : SPECIES_PINE;
  if (fType === FOREST_TYPE_BROADLEAF) return detail > 0.76 ? SPECIES_BIRCH : SPECIES_BROADLEAF;
  // Mixed woods
  return detail < 0.36
    ? SPECIES_CONIFER
    : detail > 0.74
      ? SPECIES_BIRCH
      : detail > 0.62
        ? SPECIES_PINE
        : SPECIES_BROADLEAF;
}

export function buildForestFieldFromBiomeMaskPure(data: BiomeForestInput): ForestField {
  const n = FOREST_FIELD_SIZE;
  const total = n * n;
  const density = new Uint8Array(total);
  const species = new Uint8Array(total);
  const heightScale = new Uint8Array(total);
  const heightFactor = new Uint8Array(total);
  const shrubDensity = new Uint8Array(total);
  const forestType = new Uint8Array(total);
  const typeWeights = new Uint8Array(total * FOREST_WEIGHT_COUNT);

  const tileMap =
    data.waterTileMap ??
    (data.waterTileMeta && data.waterTiles && data.waterTiles.length > 0
      ? indexWaterTiles(data.waterTileMeta, data.waterTiles)
      : null);

  // Reuse the single shared ecology snapshot when available; otherwise compute it identically here.
  const eco =
    data.ecology ??
    computeMapEcology({
      heights: data.heights,
      gridSize: data.gridSize,
      sizeM: data.sizeM,
      biomeMask: data.biomeMask,
      bankMask: data.bankMask,
      bankWeight: data.bankWeight,
      activeWaterSurface: data.activeWaterSurface,
      waterSdf: data.waterSdf,
      waterSdfSize: data.waterSdfSize,
      lat: data.lat,
      lon: data.lon,
      treeLineM: data.treeLineM,
      outSize: n,
    });

  const es = eco.size;
  const gs = data.gridSize;
  const treeLineM = data.treeLineM;
  const slopeStepCells = Math.max(1, Math.round(8 / Math.max(1, data.spacingM)));
  const seed = computeBiomeSeed(data.lat, data.lon ?? 0);
  const scale = computeBiomeScaleFactor(data.sizeM);
  let sum = 0;

  for (let z = 0; z < n; z++) {
    const wz = -data.halfM + ((z + 0.5) / n) * data.sizeM;
    const sz = Math.min(gs - 1, Math.round((z / (n - 1)) * (gs - 1)));
    const szN = Math.max(0, sz - slopeStepCells);
    const szS = Math.min(gs - 1, sz + slopeStepCells);
    const dyFineM = Math.max(1, (szS - szN) * data.spacingM);
    const ez = Math.min(es - 1, Math.round((z / (n - 1)) * (es - 1)));

    for (let x = 0; x < n; x++) {
      const wx = -data.halfM + ((x + 0.5) / n) * data.sizeM;
      const idx = z * n + x;
      const sx = Math.min(gs - 1, Math.round((x / (n - 1)) * (gs - 1)));
      const sIdx = sz * gs + sx;
      const ex = Math.min(es - 1, Math.round((x / (n - 1)) * (es - 1)));
      const eIdx = ez * es + ex;

      const wSurf = data.activeWaterSurface[sIdx];
      const elev = sampleHeightfieldWorld(data.heights, gs, data.sizeM, wx, wz);
      const sdfD =
        data.waterTileMeta && tileMap
          ? sampleWaterTilesWithMargin(data.waterTileMeta, tileMap, wx, wz, 24)
          : data.waterSdf && data.waterSdfSize >= 8
            ? sampleWaterSdfWorld(data.waterSdf, data.waterSdfSize, data.sizeM, wx, wz)
            : Infinity;

      const sxW = Math.max(0, sx - slopeStepCells);
      const sxE = Math.min(gs - 1, sx + slopeStepCells);
      const dxFineM = Math.max(1, (sxE - sxW) * data.spacingM);
      const dhdx = (data.heights[sz * gs + sxE] - data.heights[sz * gs + sxW]) / dxFineM;
      const dhdz = (data.heights[szS * gs + sx] - data.heights[szN * gs + sx]) / dyFineM;
      const slopeDeg = (Math.atan(Math.hypot(dhdx, dhdz)) * 180) / Math.PI;

      const b = eco.warpedBiomeMask[eIdx];
      const fType = eco.forestTypes[eIdx];
      const ecoEdge = eco.edgeFactor[eIdx] / 255;
      const ecoHeight = eco.heightFactor[eIdx] / 255;
      const ecoShrub = eco.shrubFactor[eIdx] / 255;
      const bank = data.bankMask[sIdx] as BankCode;
      const bw = data.bankWeight[sIdx];

      // Always copy shared 6-channel weights so tree baking & undergrowth mix identically
      const dstWOff = idx * FOREST_WEIGHT_COUNT;
      const srcWOff = eIdx * FOREST_WEIGHT_COUNT;
      for (let k = 0; k < FOREST_WEIGHT_COUNT; k++) {
        typeWeights[dstWOff + k] = eco.typeWeights[srcWOff + k];
      }

      // Hard safety guards: never spawn inside real water, steep cliffs, or above timberline
      if (Number.isFinite(wSurf) || elev >= treeLineM || slopeDeg >= 32) {
        continue;
      }

      // Sunny Glade clearing: open wildflower meadow (no canopy trees)
      if (fType === FOREST_TYPE_SUNNY_GLADE) {
        forestType[idx] = FOREST_TYPE_SUNNY_GLADE;
        density[idx] = 0;
        heightFactor[idx] = 0;
        shrubDensity[idx] = Math.round(clamp(ecoShrub, 0.35, 0.85) * 255);
        continue;
      }

      // Sparse riparian willow/alder fringe right behind moist river/lake banks
      if (
        Number.isFinite(sdfD) &&
        sdfD >= 5.2 &&
        sdfD <= 18.0 &&
        bw > 0 &&
        elev < treeLineM * 0.72 &&
        (bank === BANK_MUD || bank === BANK_REEDS || bank === BANK_SAND) &&
        ecoEdge < 0.25
      ) {
        const rn = fbm2D(wx * 0.011, wz * 0.011, 2, seed + 6143);
        if (rn > 0.54) {
          const rd = clamp((rn - 0.54) * 0.85, 0.07, 0.26);
          density[idx] = Math.round(rd * 255);
          species[idx] = SPECIES_WILLOW;
          forestType[idx] = FOREST_TYPE_RIPARIAN;
          heightScale[idx] = Math.round(clamp(0.45 + rn * 0.35, 0.25, 0.85) * 255);
          heightFactor[idx] = Math.round(clamp(0.55 + rn * 0.35, 0.40, 0.90) * 255);
          shrubDensity[idx] = Math.round(clamp(0.44 + rn * 0.32, 0.25, 0.80) * 255);
          sum += rd;
          continue;
        }
      }

      // Keep dry beaches and very close water margins tree-free
      if (sdfD < 8.5 || bw > 95) {
        continue;
      }

      const detail = fbm2D(wx * (0.0065 / Math.max(0.35, scale)), wz * (0.0065 / Math.max(0.35, scale)), 2, seed + 5237);
      const standNoise = fbm2D(wx * (0.0024 / Math.max(0.35, scale)), wz * (0.0024 / Math.max(0.35, scale)), 3, seed + 5119);
      const slopeEase = slopeDeg > 24 ? clamp((32 - slopeDeg) / 8, 0, 1) : 1;

      if (b === BIOME_FOREST || ecoEdge >= 0.01) {
        const coreVar = b === BIOME_FOREST ? clamp(0.72 + standNoise * 0.26 + (detail - 0.5) * 0.14, 0.52, 0.98) : 1.0;
        const d = clamp(ecoEdge * coreVar * slopeEase, 0, 0.98);
        density[idx] = Math.round(d * 255);
        forestType[idx] = fType;
        species[idx] =
          fType === FOREST_TYPE_NONE
            ? (elev / Math.max(100, treeLineM) > 0.72 ? SPECIES_DWARF_PINE : detail > 0.5 ? SPECIES_BIRCH : SPECIES_BROADLEAF)
            : speciesForForestType(fType, detail);

        // Mature height variation in cores; sapling-height scaling flows strictly from ecoHeight!
        const baseVar = b === BIOME_FOREST ? 0.56 + standNoise * 0.42 : 0.48 + standNoise * 0.38;
        heightScale[idx] = Math.round(clamp(baseVar, 0.30, 1.0) * 255);
        heightFactor[idx] = Math.round(clamp(ecoHeight, 0.16, 1.0) * 255);
        shrubDensity[idx] = Math.round(clamp(ecoShrub * slopeEase + (detail - 0.5) * 0.14, 0.12, 0.95) * 255);
        sum += d;
      } else if (b === BIOME_GRASS || b === BIOME_SOIL) {
        // Open meadow ground: keep grass/shrubs lively even where trees are absent
        shrubDensity[idx] = Math.round(clamp(Math.max(0.20, ecoShrub) * slopeEase, 0.16, 0.62) * 255);
        heightFactor[idx] = Math.round(clamp(ecoHeight, 0.18, 0.75) * 255);
      }
    }
  }

  return {
    tile: { z: 13, x: 0, y: 0 },
    size: n,
    density,
    species,
    heightScale,
    heightFactor,
    shrubDensity,
    forestType,
    typeWeights,
    coverage: sum / total,
  };
}
