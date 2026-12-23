/**
 * Pure baked-tree-to-ground-litter texture builder (ZERO Three.js or DOM imports).
 * Stamps real baked tree positions & species into a compact 256x256 RGBA lookup buffer:
 *   R = broadleaf/birch/autumn/willow leaf litter
 *   G = conifer/pine/dwarf-pine needle litter
 *   B = canopy shade & damp moss accumulation
 *   A = combined litter strength (early-out mask in terrain fragment shader)
 */

import { clamp } from '../core/math';
import {
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DEAD_TREE,
  SPECIES_DWARF_PINE,
  SPECIES_PINE,
  SPECIES_WILLOW,
} from '../world/forestField';
import type { BakedTreeData } from './mapTypes';

export const LITTER_TEX_SIZE = 256;

export interface LitterMapResult {
  size: number;
  rgba: Uint8Array;
  hasAny: boolean;
}

/**
 * Computes a soft RGBA litter & moss map directly from the map's baked tree cells.
 * Runs once per map load in a few milliseconds with zero extra objects or draw calls.
 */
export function buildTreeLitterMap(
  bakedTrees: BakedTreeData | null | undefined,
  sizeM: number,
  halfM: number,
  texSize = LITTER_TEX_SIZE,
): LitterMapResult {
  const total = texSize * texSize;
  const rgba = new Uint8Array(total * 4);
  if (!bakedTrees || !bakedTrees.cells || bakedTrees.cells.length === 0 || sizeM <= 1) {
    return { size: texSize, rgba, hasAny: false };
  }

  const leaf = new Float32Array(total);
  const needle = new Float32Array(total);
  const moss = new Float32Array(total);

  const cellSizeM = bakedTrees.cellSizeM;
  const invSize = (texSize - 1) / sizeM;
  const metersPerTexel = sizeM / Math.max(1, texSize - 1);
  let stamped = 0;

  for (let cIdx = 0; cIdx < bakedTrees.cells.length; cIdx++) {
    const cell = bakedTrees.cells[cIdx];
    const originX = cell.cx * cellSizeM;
    const originZ = cell.cz * cellSizeM;
    const count = cell.count;

    for (let i = 0; i < count; i++) {
      const sp = cell.species[i];
      if (sp === SPECIES_DEAD_TREE) continue;

      const wx = originX + (cell.localX[i] / 65535) * cellSizeM;
      const wz = originZ + (cell.localZ[i] / 65535) * cellSizeM;
      const hFrac = cell.size[i] / 65535;
      const heightM = 2.0 + hFrac * 43.0;
      const tx = (wx + halfM) * invSize;
      const tz = (wz + halfM) * invSize;
      if (tx < -2 || tx > texSize + 1 || tz < -2 || tz > texSize + 1) continue;

      const isConifer = sp === SPECIES_CONIFER || sp === SPECIES_PINE || sp === SPECIES_DWARF_PINE;
      const isBroad =
        sp === SPECIES_BROADLEAF ||
        sp === SPECIES_BIRCH ||
        sp === SPECIES_AUTUMN_BROADLEAF ||
        sp === SPECIES_WILLOW;
      if (!isConifer && !isBroad) continue;

      const crownRadiusM = clamp(heightM * (isConifer ? 0.30 : 0.42), 2.5, 16.0);
      // Convert crown footprint radius into texels (clamped so stamp loop stays blazing fast)
      const radTex = clamp(crownRadiusM / Math.max(1, metersPerTexel), 0.75, 2.2);
      const rCeil = Math.ceil(radTex);
      const ix0 = Math.max(0, Math.floor(tx) - rCeil);
      const ix1 = Math.min(texSize - 1, Math.floor(tx) + rCeil);
      const iz0 = Math.max(0, Math.floor(tz) - rCeil);
      const iz1 = Math.min(texSize - 1, Math.floor(tz) + rCeil);

      const leafBoost = isBroad ? (sp === SPECIES_AUTUMN_BROADLEAF ? 0.62 : 0.46) : 0;
      const needleBoost = isConifer ? (sp === SPECIES_PINE ? 0.56 : 0.46) : 0;
      const mossBoost = sp === SPECIES_CONIFER || sp === SPECIES_WILLOW ? 0.36 : 0.24;

      const invR2 = 1 / Math.max(0.25, radTex * radTex);
      for (let pz = iz0; pz <= iz1; pz++) {
        const dz = pz - tz;
        const row = pz * texSize;
        for (let px = ix0; px <= ix1; px++) {
          const dx = px - tx;
          const d2 = (dx * dx + dz * dz) * invR2;
          if (d2 >= 1.0) continue;
          const w = (1.0 - d2) * (1.0 - d2);
          const idx = row + px;
          if (leafBoost > 0) leaf[idx] += w * leafBoost;
          if (needleBoost > 0) needle[idx] += w * needleBoost;
          moss[idx] += w * mossBoost;
        }
      }
      stamped++;
    }
  }

  if (stamped === 0) {
    return { size: texSize, rgba, hasAny: false };
  }

  // Soft 1-pass isotropic [1,2,1]/4 blur prevents boxy stamps under sparse lone trees
  const blurChannel = (arr: Float32Array): void => {
    const tmp = new Float32Array(total);
    for (let z = 0; z < texSize; z++) {
      const row = z * texSize;
      for (let x = 0; x < texSize; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x + 1 < texSize ? x + 1 : texSize - 1;
        tmp[row + x] = (arr[row + xm] + arr[row + x] * 2 + arr[row + xp]) * 0.25;
      }
    }
    for (let z = 0; z < texSize; z++) {
      const zm = (z > 0 ? z - 1 : 0) * texSize;
      const z0 = z * texSize;
      const zp = (z + 1 < texSize ? z + 1 : texSize - 1) * texSize;
      for (let x = 0; x < texSize; x++) {
        arr[z0 + x] = (tmp[zm + x] + tmp[z0 + x] * 2 + tmp[zp + x]) * 0.25;
      }
    }
  };
  blurChannel(leaf);
  blurChannel(needle);
  blurChannel(moss);

  for (let i = 0; i < total; i++) {
    // Soft saturating curve prevents harsh clipping under dense groves while showing litter under lone trees
    const l = 1.0 - Math.exp(-leaf[i] * 1.45);
    const n = 1.0 - Math.exp(-needle[i] * 1.45);
    const m = 1.0 - Math.exp(-moss[i] * 1.25);
    const a = Math.max(l, n, m);
    const o = i * 4;
    rgba[o] = Math.round(clamp(l, 0, 1) * 255);
    rgba[o + 1] = Math.round(clamp(n, 0, 1) * 255);
    rgba[o + 2] = Math.round(clamp(m, 0, 1) * 255);
    rgba[o + 3] = Math.round(clamp(a, 0, 1) * 255);
  }

  return { size: texSize, rgba, hasAny: true };
}
