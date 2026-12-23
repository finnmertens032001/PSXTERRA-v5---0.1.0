/**
 * Precomputed, gradually updated terrain + forest shadow mask for Far shadows (300 m - 2 km).
 *
 * ZERO Three.js imports inside `computeFarShadowRows` so the raymarch math is directly
 * unit-testable in Node. Runs time-sliced row batches (e.g. 12-20 rows/frame) with
 * double-buffered swap so shadow refreshes when the sun/moon moves NEVER spike FPS.
 */

import { clamp } from '../core/math';
import { sampleHeightfieldWorld } from '../terrain/heightfield';
import type { BakedTreeData } from '../terrain/mapTypes';
import type { ForestField } from './forestField';

export interface FarShadowSourceData {
  sizeM: number;
  halfM: number;
  gridSize: number;
  heights: Float32Array;
  /** Optional canopy height bonus grid (same resolution as mask or coarse 128..256 grid). */
  canopyGrid?: Float32Array;
  canopyGridSize?: number;
}

/**
 * Builds a compact coarse canopy-height field from baked trees (or ForestField fallback)
 * so far forest blocks cast authentic directional shadows across slopes, clearings, and lakes.
 */
export function buildCanopyHeightGrid(
  sizeM: number,
  halfM: number,
  outSize: number,
  bakedTrees?: BakedTreeData | null,
  forestField?: ForestField | null,
): Float32Array {
  const n = Math.max(16, outSize);
  const grid = new Float32Array(n * n);
  const invSize = 1 / Math.max(1, sizeM);

  if (bakedTrees && bakedTrees.cells.length > 0) {
    const cellM = bakedTrees.cellSizeM;
    for (let ci = 0; ci < bakedTrees.cells.length; ci++) {
      const c = bakedTrees.cells[ci];
      for (let i = 0; i < c.count; i++) {
        const wx = c.cx * cellM + (c.localX[i] / 65535) * cellM;
        const wz = c.cz * cellM + (c.localZ[i] / 65535) * cellM;
        const hM = (c.size[i] / 65535) * 45;
        const u = (wx + halfM) * invSize;
        const v = (wz + halfM) * invSize;
        const gx = Math.floor(u * (n - 1));
        const gz = Math.floor(v * (n - 1));
        if (gx < 0 || gx >= n || gz < 0 || gz >= n) continue;
        const idx = gz * n + gx;
        // Take max/weighted tallest canopy height in cell (preserves clearing openings cleanly)
        if (hM > grid[idx]) grid[idx] = hM;
      }
    }
    return grid;
  }

  if (forestField && forestField.size >= 4) {
    const fn = forestField.size;
    for (let gz = 0; gz < n; gz++) {
      const fy = clamp(Math.round((gz / (n - 1)) * (fn - 1)), 0, fn - 1);
      for (let gx = 0; gx < n; gx++) {
        const fx = clamp(Math.round((gx / (n - 1)) * (fn - 1)), 0, fn - 1);
        const fi = fy * fn + fx;
        const den = forestField.density[fi] / 255;
        if (den < 0.25) continue;
        const hScale = forestField.heightScale[fi] / 255;
        grid[gz * n + gx] = (10 + hScale * 22) * clamp((den - 0.18) / 0.65, 0, 1);
      }
    }
  }
  return grid;
}

/**
 * Computes a contiguous slice of rows [rowStart, rowEnd) of the far shadow mask (0 = shadowed, 255 = lit).
 * Raymarches along the active sun/moon direction through both terrain elevation and canopy heights.
 */
export function computeFarShadowRows(
  src: FarShadowSourceData,
  outMask: Uint8Array,
  maskSize: number,
  lightDirX: number,
  lightDirY: number,
  lightDirZ: number,
  rowStart: number,
  rowEnd: number,
): void {
  const n = Math.max(8, maskSize);
  const r0 = clamp(Math.floor(rowStart), 0, n);
  const r1 = clamp(Math.floor(rowEnd), r0, n);
  if (r1 <= r0) return;

  const { sizeM, halfM, gridSize, heights, canopyGrid, canopyGridSize } = src;
  const hLen = Math.hypot(lightDirX, lightDirY, lightDirZ) || 1;
  const dx = lightDirX / hLen;
  const dy = Math.max(0.16, lightDirY / hLen);
  const dz = lightDirZ / hLen;
  const horiz = Math.hypot(dx, dz);

  // If light is nearly straight overhead, everything is lit
  if (horiz < 0.02) {
    outMask.fill(255, r0 * n, r1 * n);
    return;
  }

  const invH = 1 / horiz;
  const stepX = dx * invH;
  const stepZ = dz * invH;
  const slopePerM = dy / horiz;
  const cellM = sizeM / Math.max(1, n - 1);
  const canopyN = canopyGrid && canopyGridSize ? canopyGridSize : 0;
  const invSize = 1 / Math.max(1, sizeM);

  const sampleCanopy = (wx: number, wz: number): number => {
    if (!canopyGrid || canopyN < 2) return 0;
    const ix = clamp(Math.round(((wx + halfM) * invSize) * (canopyN - 1)), 0, canopyN - 1);
    const iz = clamp(Math.round(((wz + halfM) * invSize) * (canopyN - 1)), 0, canopyN - 1);
    return canopyGrid[iz * canopyN + ix];
  };

  // Multi-scale raymarch steps: short near pixel (for tree edges) -> longer far out (for mountain ridges)
  const stepDists = [
    cellM * 0.8,
    cellM * 1.6,
    cellM * 2.8,
    cellM * 4.5,
    cellM * 7.0,
    cellM * 10.5,
    cellM * 15.0,
    cellM * 21.0,
    cellM * 29.0,
    cellM * 40.0,
    cellM * 56.0,
    cellM * 76.0,
    cellM * 104.0,
  ];

  for (let gz = r0; gz < r1; gz++) {
    const wz = -halfM + (gz / (n - 1)) * sizeM;
    const rowOff = gz * n;

    for (let gx = 0; gx < n; gx++) {
      const wx = -halfM + (gx / (n - 1)) * sizeM;
      const baseY = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz);
      const selfBias = 1.6;
      let maxOcc = 0;

      for (let si = 0; si < stepDists.length; si++) {
        const dist = stepDists[si];
        const sx = wx + stepX * dist;
        const sz = wz + stepZ * dist;
        if (sx < -halfM || sx > halfM || sz < -halfM || sz > halfM) break;

        const rayY = baseY + selfBias + slopePerM * dist;
        const terrY = sampleHeightfieldWorld(heights, gridSize, sizeM, sx, sz);
        // Canopy height casts full shade past immediate pixel (prevents trees shading themselves entirely flat)
        const treeY = si >= 1 && dist < 320 ? sampleCanopy(sx, sz) * 0.82 : 0;
        const occY = terrY + treeY;
        const diff = occY - rayY;
        if (diff > 0) {
          const hit = clamp(diff / Math.max(2.5, dist * 0.04), 0, 1);
          if (hit > maxOcc) maxOcc = hit;
          if (maxOcc >= 0.99) break;
        }
      }

      // 255 = fully lit, 0 = fully shadowed (shader applies consistent shadow tint color, never pure black)
      outMask[rowOff + gx] = Math.round(clamp(1 - maxOcc, 0, 1) * 255);
    }
  }
}

/**
 * Convenience synchronous builder (used in unit tests or small initial warm-ups).
 */
export function buildFullFarShadowMask(
  src: FarShadowSourceData,
  maskSize: number,
  lightDirX: number,
  lightDirY: number,
  lightDirZ: number,
): Uint8Array {
  const out = new Uint8Array(maskSize * maskSize);
  computeFarShadowRows(src, out, maskSize, lightDirX, lightDirY, lightDirZ, 0, maskSize);
  return out;
}

/**
 * Stateful time-sliced far shadow mask updater (double-buffered Uint8Arrays).
 * Refreshes row-by-row over several frames so sun/moon motion causes zero frame spikes.
 */
export class FarShadowMaskUpdater {
  private src: FarShadowSourceData | null = null;
  private size: number;
  private front: Uint8Array;
  private back: Uint8Array;
  private pendingRow = 0;
  private updating = false;
  private lastDirX = 0;
  private lastDirY = 1;
  private lastDirZ = 0;
  private jobDirX = 0;
  private jobDirY = 1;
  private jobDirZ = 0;
  private hasBakedOnce = false;

  constructor(initialSize = 256) {
    this.size = Math.max(64, initialSize);
    this.front = new Uint8Array(this.size * this.size).fill(255);
    this.back = new Uint8Array(this.size * this.size).fill(255);
  }

  get maskSize(): number {
    return this.size;
  }

  get pixels(): Uint8Array {
    return this.front;
  }

  get ready(): boolean {
    return this.hasBakedOnce && this.src !== null;
  }

  get worldSizeM(): number {
    return this.src?.sizeM ?? 1;
  }

  get halfSizeM(): number {
    return this.src?.halfM ?? 0.5;
  }

  setResolution(newSize: number): void {
    const s = Math.max(64, newSize);
    if (s === this.size) return;
    this.size = s;
    this.front = new Uint8Array(s * s).fill(255);
    this.back = new Uint8Array(s * s).fill(255);
    this.updating = false;
    this.pendingRow = 0;
    this.hasBakedOnce = false;
  }

  setSource(src: FarShadowSourceData | null): void {
    this.src = src;
    this.updating = false;
    this.pendingRow = 0;
    this.hasBakedOnce = false;
    this.front.fill(255);
    this.back.fill(255);
  }

  /**
   * Advances incremental mask build. Returns `true` ONLY on frames when a completed
   * mask swaps into `pixels` (so the caller uploads to GPU once per refresh cycle).
   */
  step(
    lightDirX: number,
    lightDirY: number,
    lightDirZ: number,
    rowsPerFrame: number,
    angleThresholdDeg: number,
  ): boolean {
    if (!this.src || rowsPerFrame <= 0) return false;

    const dot = clamp(
      lightDirX * this.lastDirX + lightDirY * this.lastDirY + lightDirZ * this.lastDirZ,
      -1,
      1,
    );
    const angleDeg = (Math.acos(dot) * 180) / Math.PI;

    // On very first bake (map load / teleport), finish immediately in one shot if tiny or fast slice
    if (!this.hasBakedOnce) {
      computeFarShadowRows(
        this.src,
        this.front,
        this.size,
        lightDirX,
        lightDirY,
        lightDirZ,
        0,
        this.size,
      );
      this.lastDirX = lightDirX;
      this.lastDirY = lightDirY;
      this.lastDirZ = lightDirZ;
      this.hasBakedOnce = true;
      this.updating = false;
      this.pendingRow = 0;
      return true;
    }

    if (!this.updating && angleDeg >= angleThresholdDeg) {
      this.updating = true;
      this.pendingRow = 0;
      this.jobDirX = lightDirX;
      this.jobDirY = lightDirY;
      this.jobDirZ = lightDirZ;
    }

    if (!this.updating) return false;

    const endRow = Math.min(this.size, this.pendingRow + rowsPerFrame);
    computeFarShadowRows(
      this.src,
      this.back,
      this.size,
      this.jobDirX,
      this.jobDirY,
      this.jobDirZ,
      this.pendingRow,
      endRow,
    );
    this.pendingRow = endRow;

    if (this.pendingRow >= this.size) {
      // Swap buffers atomically so GPU never displays half-updated rows
      const tmp = this.front;
      this.front = this.back;
      this.back = tmp;
      this.lastDirX = this.jobDirX;
      this.lastDirY = this.jobDirY;
      this.lastDirZ = this.jobDirZ;
      this.updating = false;
      this.pendingRow = 0;
      return true;
    }

    return false;
  }
}
