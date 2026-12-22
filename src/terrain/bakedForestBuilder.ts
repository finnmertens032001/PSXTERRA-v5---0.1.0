/**
 * Pure biome-mask-to-ForestField builder shared by mapWorker (baking) and HeightfieldWorld (legacy/fallback).
 * ZERO Three.js or DOM imports.
 */

import { clamp, lerp } from '../core/math';
import { fbm2D } from '../core/noise';
import {
  classifyForestType,
  computeEdgeDensityFactor,
  computeForestEdgeDistanceM,
  estimateTemperatureAndMoisture,
  FOREST_TYPE_ALPINE,
  FOREST_TYPE_BOREAL,
  FOREST_TYPE_BROADLEAF,
  FOREST_TYPE_NONE,
  FOREST_TYPE_PINE_HEATH,
  FOREST_TYPE_RIPARIAN,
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
  BIOME_ROCK,
  BIOME_SOIL,
  BIOME_WATER,
  type BankCode,
  type WaterTile,
  type WaterTileMeta,
} from './mapTypes';
import { sampleWaterSdfWorld } from './waterSdf';
import { indexWaterTiles, sampleWaterTilesWithMargin } from './waterTiles';

export interface BiomeForestInput {
  lat: number;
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
}

export function buildForestFieldFromBiomeMaskPure(data: BiomeForestInput): ForestField {
  const n = FOREST_FIELD_SIZE;
  const total = n * n;
  const cellM = data.sizeM / Math.max(1, n - 1);
  const density = new Uint8Array(total);
  const species = new Uint8Array(total);
  const heightScale = new Uint8Array(total);
  const shrubDensity = new Uint8Array(total);
  const forestType = new Uint8Array(total);
  const isForest = new Uint8Array(total);
  const elevArr = new Float32Array(total);
  const sdfArr = new Float32Array(total);
  const bankArr = new Uint8Array(total);
  const absLat = Math.abs(data.lat);
  const treeLineM = data.treeLineM;

  const tileMap =
    data.waterTileMap ??
    (data.waterTileMeta && data.waterTiles && data.waterTiles.length > 0
      ? indexWaterTiles(data.waterTileMeta, data.waterTiles)
      : null);

  const gs = data.gridSize;
  const slopeStepCells = Math.max(1, Math.round(8 / Math.max(1, data.spacingM)));
  const smooth01 = (e0: number, e1: number, x: number) => {
    const t = clamp((x - e0) / Math.max(1e-5, e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const slopeArr = new Float32Array(total);
  const northArr = new Float32Array(total);

  // Pass 1: mark eligible forest cells & cache elevation/water distance/slope
  for (let z = 0; z < n; z++) {
    const wz = -data.halfM + ((z + 0.5) / n) * data.sizeM;
    const sz = Math.min(gs - 1, Math.round((z / (n - 1)) * (gs - 1)));
    const szN = Math.max(0, sz - slopeStepCells);
    const szS = Math.min(gs - 1, sz + slopeStepCells);
    const dyFineM = Math.max(1, (szS - szN) * data.spacingM);
    for (let x = 0; x < n; x++) {
      const wx = -data.halfM + ((x + 0.5) / n) * data.sizeM;
      const sx = Math.min(gs - 1, Math.round((x / (n - 1)) * (gs - 1)));
      const idx = z * n + x;
      const sIdx = sz * gs + sx;
      const b = data.biomeMask[sIdx];
      const wSurf = data.activeWaterSurface[sIdx];
      const elev = sampleHeightfieldWorld(data.heights, gs, data.sizeM, wx, wz);
      const sdfD =
        data.waterTileMeta && tileMap
          ? sampleWaterTilesWithMargin(data.waterTileMeta, tileMap, wx, wz, 24)
          : data.waterSdf && data.waterSdfSize >= 8
            ? sampleWaterSdfWorld(data.waterSdf, data.waterSdfSize, data.sizeM, wx, wz)
            : Infinity;
      elevArr[idx] = elev;
      sdfArr[idx] = sdfD;
      bankArr[idx] = data.bankMask[sIdx];

      const sxW = Math.max(0, sx - slopeStepCells);
      const sxE = Math.min(gs - 1, sx + slopeStepCells);
      const dxFineM = Math.max(1, (sxE - sxW) * data.spacingM);
      const dhdx = (data.heights[sz * gs + sxE] - data.heights[sz * gs + sxW]) / dxFineM;
      const dhdz = (data.heights[szS * gs + sx] - data.heights[szN * gs + sx]) / dyFineM;
      const gradMag = Math.hypot(dhdx, dhdz);
      const slopeDeg = (Math.atan(gradMag) * 180) / Math.PI;
      slopeArr[idx] = slopeDeg;
      northArr[idx] = gradMag > 0.08 ? clamp(dhdz / Math.max(0.08, gradMag), -1, 1) : 0;

      // Never spawn forest cells inside water, wet beaches, steep stone cliffs, or above treeline
      if (b === BIOME_WATER || !Number.isNaN(wSurf) || sdfD < 8.5 || elev >= treeLineM || slopeDeg >= 32) {
        continue;
      }
      if (b === BIOME_FOREST && data.bankWeight[sIdx] <= 95) {
        isForest[idx] = 1;
      }
    }
  }

  // Pass 2: true edge-to-core distance transform (sparse edge -> thick core)
  const edgeDistM = computeForestEdgeDistanceM(isForest, n, cellM);
  let sum = 0;

  for (let z = 0; z < n; z++) {
    const wz = -data.halfM + ((z + 0.5) / n) * data.sizeM;
    const sz = Math.min(gs - 1, Math.round((z / (n - 1)) * (gs - 1)));
    for (let x = 0; x < n; x++) {
      const wx = -data.halfM + ((x + 0.5) / n) * data.sizeM;
      const idx = z * n + x;
      const sx = Math.min(gs - 1, Math.round((x / (n - 1)) * (gs - 1)));
      const sIdx = sz * gs + sx;
      const b = data.biomeMask[sIdx];
      const wSurf = data.activeWaterSurface[sIdx];
      const elev = elevArr[idx];
      const sdfD = sdfArr[idx];
      const slopeDeg = slopeArr[idx];
      const northFacing = northArr[idx];

      if (slopeDeg >= 32) {
        continue;
      }

      if (!isForest[idx]) {
        // Sparse riparian willow/alder fringe right behind moist river/lake banks
        const bank = bankArr[idx] as BankCode;
        if (
          sdfD >= 5.2 &&
          sdfD <= 17.5 &&
          elev < treeLineM * 0.72 &&
          (bank === BANK_MUD || bank === BANK_REEDS || bank === BANK_SAND)
        ) {
          const rn = fbm2D(wx * 0.012, wz * 0.012, 2, 6143);
          if (rn > 0.56) {
            const rd = clamp((rn - 0.56) * 0.85, 0.08, 0.28);
            density[idx] = Math.round(rd * 255);
            species[idx] = SPECIES_WILLOW;
            forestType[idx] = FOREST_TYPE_RIPARIAN;
            heightScale[idx] = Math.round(clamp(0.45 + rn * 0.35, 0.25, 0.85) * 255);
            shrubDensity[idx] = Math.round(clamp(0.42 + rn * 0.32, 0.25, 0.78) * 255);
            sum += rd;
          }
          continue;
        }

        // Skip wet cells, water margins, steep cliffs, and anything above timberline
        if (b === BIOME_WATER || !Number.isNaN(wSurf) || sdfD < 8.5 || elev >= treeLineM || data.bankWeight[sIdx] > 95) {
          continue;
        }

        const altRatio = elev / Math.max(100, treeLineM);
        const pocket = fbm2D(wx * 0.0045, wz * 0.0045, 3, 7309);
        const micro = fbm2D(wx * 0.015, wz * 0.015, 2, 7411);

        // Gentle rocky mountain tops & ledges below treeline: patchy conifers, krummholz & mountain grass
        if (b === BIOME_ROCK && slopeDeg < 31) {
          const slopeEase = clamp((31 - slopeDeg) / 18, 0, 1);
          const altEase = 1 - smooth01(0.76, 1.0, altRatio);
          if (pocket > 0.34 && slopeDeg < 29) {
            const fType =
              altRatio > 0.80
                ? FOREST_TYPE_ALPINE
                : pocket > 0.56
                  ? FOREST_TYPE_BOREAL
                  : FOREST_TYPE_PINE_HEATH;
            forestType[idx] = fType;
            species[idx] =
              altRatio > 0.82
                ? SPECIES_DWARF_PINE
                : micro > 0.58 && altRatio > 0.52
                  ? SPECIES_CONIFER
                  : SPECIES_PINE;
            const d = clamp((0.16 + (pocket - 0.34) * 0.95) * slopeEase * lerp(0.45, 1.0, altEase), 0.06, 0.62);
            density[idx] = Math.round(d * 255);
            heightScale[idx] = Math.round(clamp((0.36 + micro * 0.38) * lerp(0.55, 1.0, altEase), 0.22, 0.86) * 255);
            shrubDensity[idx] = Math.round(clamp((0.42 + micro * 0.34) * slopeEase, 0.22, 0.82) * 255);
            sum += d;
          } else if (slopeDeg < 26) {
            // Exposed rocky slab crevices: lone wind-swept pines + alpine grass tufts
            forestType[idx] = FOREST_TYPE_ALPINE;
            species[idx] = altRatio > 0.72 ? SPECIES_DWARF_PINE : SPECIES_PINE;
            const d = clamp((0.03 + micro * 0.07) * slopeEase, 0.02, 0.11);
            density[idx] = Math.round(d * 255);
            heightScale[idx] = Math.round(clamp(0.28 + micro * 0.30, 0.20, 0.62) * 255);
            shrubDensity[idx] = Math.round(clamp((0.26 + micro * 0.28) * slopeEase, 0.14, 0.54) * 255);
            sum += d;
          }
          continue;
        }

        // Open meadows & clearings (BIOME_GRASS / BIOME_SOIL): meadow grass, bushes & light scattered copses
        if ((b === BIOME_GRASS || b === BIOME_SOIL) && slopeDeg < 32) {
          const slopeEase = clamp((32 - slopeDeg) / 18, 0, 1);
          const sp =
            altRatio > 0.76
              ? SPECIES_DWARF_PINE
              : altRatio > 0.42
                ? SPECIES_PINE
                : micro > 0.55
                  ? SPECIES_BIRCH
                  : SPECIES_BROADLEAF;
          species[idx] = sp;
          forestType[idx] = FOREST_TYPE_NONE;
          const d = pocket > 0.52 ? clamp((pocket - 0.52) * 0.34 * slopeEase, 0.03, 0.16) : 0.015;
          density[idx] = Math.round(d * 255);
          heightScale[idx] = Math.round(clamp(0.42 + micro * 0.34, 0.24, 0.80) * 255);
          shrubDensity[idx] = Math.round(clamp((0.28 + micro * 0.34) * slopeEase, 0.20, 0.64) * 255);
          sum += d;
        }
        continue;
      }

      const noise = fbm2D(wx * 0.0028, wz * 0.0028, 3, 5119);
      const detail = fbm2D(wx * 0.009, wz * 0.009, 2, 5237);
      const edgeMult = computeEdgeDensityFactor(edgeDistM[idx], 74);
      const slopeEase = slopeDeg > 24 ? clamp((32 - slopeDeg) / 8, 0, 1) : 1;
      // Core reaches 0.72..0.96, edge stays open at ~0.12..0.24, tapering off before steep cliffs
      const rawD = clamp(0.68 + noise * 0.28 + (detail - 0.5) * 0.14, 0.45, 0.98);
      const d = clamp(rawD * edgeMult * slopeEase, 0, 0.98);
      if (d < 0.02) {
        continue;
      }
      density[idx] = Math.round(d * 255);

      // Undergrowth is richer inside mature forest cores and along shrubby forest edges
      const shrub =
        (edgeMult > 0.45
          ? clamp(0.50 + edgeMult * 0.42 + (detail - 0.5) * 0.22, 0.35, 0.95)
          : clamp(0.36 + (1 - edgeMult) * 0.28 + (detail - 0.5) * 0.2, 0.22, 0.74)) * slopeEase;
      shrubDensity[idx] = Math.round(shrub * 255);

      const altRatio = elev / Math.max(100, treeLineM);
      const climate = estimateTemperatureAndMoisture({
        absLat,
        altRatio,
        northFacing,
        waterDistM: sdfD,
        slopeDeg,
        noise,
      });
      const fType = classifyForestType({
        tempNorm: climate.tempNorm,
        moistureNorm: climate.moistureNorm,
        altRatio,
        waterDistM: sdfD,
        noise,
        bankType: bankArr[idx] as BankCode,
      });
      forestType[idx] = fType;

      if (fType === FOREST_TYPE_ALPINE) {
        species[idx] = SPECIES_DWARF_PINE;
      } else if (fType === FOREST_TYPE_RIPARIAN) {
        species[idx] = detail > 0.5 ? SPECIES_WILLOW : SPECIES_BIRCH;
      } else if (fType === FOREST_TYPE_BOREAL) {
        species[idx] = detail > 0.80 ? SPECIES_BIRCH : SPECIES_CONIFER;
      } else if (fType === FOREST_TYPE_PINE_HEATH) {
        species[idx] = detail > 0.74 ? SPECIES_BIRCH : SPECIES_PINE;
      } else if (fType === FOREST_TYPE_BROADLEAF) {
        species[idx] = detail > 0.76 ? SPECIES_BIRCH : SPECIES_BROADLEAF;
      } else {
        // Mixed forest
        species[idx] =
          detail < 0.36
            ? SPECIES_CONIFER
            : detail > 0.74
              ? SPECIES_BIRCH
              : detail > 0.62
                ? SPECIES_PINE
                : SPECIES_BROADLEAF;
      }

      // Tallest trees grow deeper inside fertile cores; edge trees are younger/shorter
      const edgeH = 0.65 + edgeMult * 0.35;
      heightScale[idx] = Math.round(clamp((0.46 + noise * 0.44) * edgeH, 0.22, 0.96) * 255);
      sum += d;
    }
  }

  return {
    tile: { z: 13, x: 0, y: 0 },
    size: n,
    density,
    species,
    heightScale,
    shrubDensity,
    forestType,
    coverage: sum / total,
  };
}
