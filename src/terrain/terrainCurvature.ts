/**
 * Pure full-heightfield curvature & smooth normal texture builder (ZERO Three.js or DOM imports).
 * Computes LOD-independent ridge/gully curvature and smooth normals once per map load so
 * terrain shaders never rely on screen-space dFdx/dFdy derivatives across triangles, LODs,
 * or chunk borders.
 *
 * RGBA encoding (unsigned byte):
 *   R = ridgeCurv mapped [-1, +1] -> [0, 255] (> 0 convex ridge crest, < 0 concave gully)
 *   G = smooth normal nx mapped [-1, +1] -> [0, 255]
 *   B = smooth normal nz mapped [-1, +1] -> [0, 255]
 *   A = 255 (ny reconstructed in shader as sqrt(max(0, 1 - nx^2 - nz^2)))
 */

import { clamp } from '../core/math';
import { sampleHeightfieldWorld } from './heightfield';

export interface CurvNormalMapResult {
  size: number;
  rgba: Uint8Array;
}

/**
 * Computes a smooth, LOD-independent curvature + normal RGBA texture from the full heightfield.
 * Uses multi-scale central differences plus separable 3x3 smoothing to eliminate 4 m grid kinks.
 */
export function buildTerrainCurvNormalMap(
  heights: Float32Array,
  gridSize: number,
  sizeM: number,
  maxTexSize = 512,
): CurvNormalMapResult {
  const outSize = Math.max(8, Math.min(maxTexSize, gridSize));
  const total = outSize * outSize;
  const rgba = new Uint8Array(total * 4);
  if (gridSize < 3 || heights.length !== gridSize * gridSize || sizeM <= 1) {
    for (let i = 0; i < total; i++) {
      const o = i * 4;
      rgba[o] = 128;
      rgba[o + 1] = 128;
      rgba[o + 2] = 128;
      rgba[o + 3] = 255;
    }
    return { size: outSize, rgba };
  }

  const halfM = sizeM * 0.5;
  const spacingM = sizeM / Math.max(1, gridSize - 1);
  // Multi-scale Laplacian radii capture crisp ridges & gullies while filtering out 4 m grid stairstepping
  const d1 = Math.max(12, spacingM * 3);
  const d2 = Math.max(24, spacingM * 6);
  const dN = Math.max(6, spacingM * 1.5);

  const rawCurv = new Float32Array(total);
  const nxArr = new Float32Array(total);
  const nzArr = new Float32Array(total);

  for (let iz = 0; iz < outSize; iz++) {
    const wz = -halfM + (iz / (outSize - 1)) * sizeM;
    const row = iz * outSize;
    for (let ix = 0; ix < outSize; ix++) {
      const wx = -halfM + (ix / (outSize - 1)) * sizeM;
      const hC = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz);

      // Ring 1 curvature (matching snowZones/alpineZones sign convention: +convex ridge, -concave gully)
      const hL1 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx - d1, wz);
      const hR1 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx + d1, wz);
      const hU1 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz - d1);
      const hD1 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz + d1);
      const lap1 = (hL1 + hR1 + hU1 + hD1) * 0.25 - hC;
      const c1 = clamp((-lap1 / d1) * 6.5, -1, 1);

      // Ring 2 broader curvature stabilizes ridges from far distances without shifting crests
      const hL2 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx - d2, wz);
      const hR2 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx + d2, wz);
      const hU2 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz - d2);
      const hD2 = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, wz + d2);
      const lap2 = (hL2 + hR2 + hU2 + hD2) * 0.25 - hC;
      const c2 = clamp((-lap2 / d2) * 6.5, -1, 1);

      const idx = row + ix;
      rawCurv[idx] = clamp(c1 * 0.65 + c2 * 0.35, -1, 1);

      // Smooth central-difference normal clamped to valid interior span
      const xL = Math.max(-halfM, wx - dN);
      const xR = Math.min(halfM, wx + dN);
      const zU = Math.max(-halfM, wz - dN);
      const zD = Math.min(halfM, wz + dN);
      const hNL = sampleHeightfieldWorld(heights, gridSize, sizeM, xL, wz);
      const hNR = sampleHeightfieldWorld(heights, gridSize, sizeM, xR, wz);
      const hNU = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, zU);
      const hND = sampleHeightfieldWorld(heights, gridSize, sizeM, wx, zD);
      const spanX = Math.max(1e-4, xR - xL);
      const spanZ = Math.max(1e-4, zD - zU);
      const gx = (hNR - hNL) / spanX;
      const gz = (hND - hNU) / spanZ;
      const invLen = 1 / Math.max(1e-6, Math.hypot(-gx, 1, -gz));
      nxArr[idx] = clamp(-gx * invLen, -1, 1);
      nzArr[idx] = clamp(-gz * invLen, -1, 1);
    }
  }

  // Two-pass separable 1-2-1 Gaussian blur on curvature removes residual DEM/grid line noise
  const tmpCurv = new Float32Array(total);
  const smoothCurv = new Float32Array(total);
  for (let iz = 0; iz < outSize; iz++) {
    const row = iz * outSize;
    for (let ix = 0; ix < outSize; ix++) {
      const i0 = Math.max(0, ix - 1);
      const i2 = Math.min(outSize - 1, ix + 1);
      tmpCurv[row + ix] =
        rawCurv[row + i0] * 0.25 + rawCurv[row + ix] * 0.5 + rawCurv[row + i2] * 0.25;
    }
  }
  for (let iz = 0; iz < outSize; iz++) {
    const r0 = Math.max(0, iz - 1) * outSize;
    const r1 = iz * outSize;
    const r2 = Math.min(outSize - 1, iz + 1) * outSize;
    for (let ix = 0; ix < outSize; ix++) {
      smoothCurv[r1 + ix] = tmpCurv[r0 + ix] * 0.25 + tmpCurv[r1 + ix] * 0.5 + tmpCurv[r2 + ix] * 0.25;
    }
  }

  for (let i = 0; i < total; i++) {
    const o = i * 4;
    rgba[o] = Math.round(clamp(smoothCurv[i] * 0.5 + 0.5, 0, 1) * 255);
    rgba[o + 1] = Math.round(clamp(nxArr[i] * 0.5 + 0.5, 0, 1) * 255);
    rgba[o + 2] = Math.round(clamp(nzArr[i] * 0.5 + 0.5, 0, 1) * 255);
    rgba[o + 3] = 255;
  }

  return { size: outSize, rgba };
}
