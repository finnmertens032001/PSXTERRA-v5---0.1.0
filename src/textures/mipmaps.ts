/**
 * Pure alpha-coverage-preserving mipmap generator & atlas edge-dilation helpers.
 * Zero Three.js or DOM imports so mipmap math is directly unit-testable in Node.
 *
 * Guarantees:
 * - Dilates opaque RGB into transparent pixels per cell so silhouettes never pick up black fringes.
 * - Downsamples strictly inside atlas cell boundaries (zero cross-species / summer-snow bleeding).
 * - Preserves alpha-test coverage across every mip level via binary-searched alpha rescaling.
 * - Gently compresses extreme dark/white contrast on coarser mips to eliminate distant pixel noise.
 */

export interface MipLevel {
  data: Uint8Array;
  width: number;
  height: number;
}

export interface AlphaMipOptions {
  /** Alpha threshold in [0..1] matching material alphaTest (default 0.45). */
  alphaTest?: number;
  /** Optional cell width for sprite atlases (prevents cross-cell bleeding). */
  cellWidth?: number;
  /** Optional cell height for sprite atlases (prevents cross-cell bleeding). */
  cellHeight?: number;
  /** Maximum number of mip levels including level 0 (default 5). */
  maxLevels?: number;
  /** Number of 1 px RGB dilation passes into transparent texels (default 3). */
  dilatePasses?: number;
  /** Per-mip contrast pull toward the cell's average opaque RGB (0..1, default 0.24). */
  mipContrastSoften?: number;
  /** If true, flip source canvas rows vertically so DataTexture(flipY=false) matches CanvasTexture UVs. */
  flipY?: boolean;
  /** If true, treat texture as fully opaque (skip alpha coverage scaling). */
  opaque?: boolean;
}

/**
 * Vertically flips an RGBA image buffer (row 0 <-> row height-1) into a fresh Uint8Array.
 */
export function flipRgbaVertical(
  src: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  const rowBytes = width * 4;
  for (let y = 0; y < height; y++) {
    const srcOff = y * rowBytes;
    const dstOff = (height - 1 - y) * rowBytes;
    out.set(src.subarray(srcOff, srcOff + rowBytes), dstOff);
  }
  return out;
}

/**
 * Dilates RGB from opaque pixels (alpha >= alphaCutoff) into transparent neighbors,
 * strictly clamped inside each atlas cell so neighbor cells never bleed colors.
 */
export function dilateTransparentRgb(
  data: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  passes = 3,
  cellWidth = width,
  cellHeight = height,
  alphaCutoff = 16,
): void {
  if (passes <= 0 || width <= 0 || height <= 0) return;
  const cw = Math.max(1, Math.min(width, cellWidth));
  const ch = Math.max(1, Math.min(height, cellHeight));
  const valid = new Uint8Array(width * height);
  const nextValid = new Uint8Array(width * height);
  const tmpRgb = new Uint8Array(width * height * 3);

  for (let i = 0; i < width * height; i++) {
    valid[i] = data[i * 4 + 3] >= alphaCutoff ? 1 : 0;
  }

  for (let p = 0; p < passes; p++) {
    let filled = 0;
    for (let y = 0; y < height; y++) {
      const cy0 = Math.floor(y / ch) * ch;
      const cy1 = Math.min(height - 1, cy0 + ch - 1);
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        const o4 = i * 4;
        const o3 = i * 3;
        if (valid[i]) {
          nextValid[i] = 1;
          tmpRgb[o3] = data[o4];
          tmpRgb[o3 + 1] = data[o4 + 1];
          tmpRgb[o3 + 2] = data[o4 + 2];
          continue;
        }
        const cx0 = Math.floor(x / cw) * cw;
        const cx1 = Math.min(width - 1, cx0 + cw - 1);
        let sr = 0;
        let sg = 0;
        let sb = 0;
        let cnt = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < cy0 || ny > cy1) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = x + dx;
            if (nx < cx0 || nx > cx1) continue;
            const ni = ny * width + nx;
            if (valid[ni]) {
              const no = ni * 4;
              sr += data[no];
              sg += data[no + 1];
              sb += data[no + 2];
              cnt++;
            }
          }
        }
        if (cnt > 0) {
          tmpRgb[o3] = Math.round(sr / cnt);
          tmpRgb[o3 + 1] = Math.round(sg / cnt);
          tmpRgb[o3 + 2] = Math.round(sb / cnt);
          nextValid[i] = 1;
          filled++;
        } else {
          tmpRgb[o3] = data[o4];
          tmpRgb[o3 + 1] = data[o4 + 1];
          tmpRgb[o3 + 2] = data[o4 + 2];
          nextValid[i] = 0;
        }
      }
    }
    if (filled === 0) break;
    for (let i = 0; i < width * height; i++) {
      if (!valid[i] && nextValid[i]) {
        const o4 = i * 4;
        const o3 = i * 3;
        data[o4] = tmpRgb[o3];
        data[o4 + 1] = tmpRgb[o3 + 1];
        data[o4 + 2] = tmpRgb[o3 + 2];
        valid[i] = 1;
      }
    }
  }
}

/**
 * Measures fraction of pixels inside a rectangle with alpha >= thresholdByte.
 */
export function measureAlphaCoverage(
  data: Uint8Array | Uint8ClampedArray,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  thresholdByte: number,
): number {
  let pass = 0;
  let total = 0;
  for (let y = y0; y < y1; y++) {
    const row = y * width;
    for (let x = x0; x < x1; x++) {
      if (data[(row + x) * 4 + 3] >= thresholdByte) pass++;
      total++;
    }
  }
  return total > 0 ? pass / total : 0;
}

/**
 * Rescales alpha inside a cell rectangle so the fraction of texels passing `alphaTest`
 * matches `targetCoverage` as closely as possible without inflating sparse pixels into blocks.
 */
function matchCellAlphaCoverage(
  data: Uint8Array,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  targetCoverage: number,
  thresholdByte: number,
): void {
  if (targetCoverage <= 0.002) return;
  const count = (x1 - x0) * (y1 - y0);
  if (count <= 0) return;

  const baseAlpha = new Uint8Array(count);
  let k = 0;
  let anyNonZero = false;
  for (let y = y0; y < y1; y++) {
    const row = y * width;
    for (let x = x0; x < x1; x++) {
      const a = data[(row + x) * 4 + 3];
      baseAlpha[k++] = a;
      if (a > 0) anyNonZero = true;
    }
  }
  if (!anyNonZero) return;

  const evalCoverage = (scale: number): number => {
    let pass = 0;
    for (let i = 0; i < count; i++) {
      if (Math.min(255, baseAlpha[i] * scale) >= thresholdByte) pass++;
    }
    return pass / count;
  };

  let lo = 0.65;
  let hi = 2.6;
  // Binary search for multiplier whose thresholded coverage matches mip 0
  for (let iter = 0; iter < 10; iter++) {
    const mid = (lo + hi) * 0.5;
    if (evalCoverage(mid) < targetCoverage) lo = mid;
    else hi = mid;
  }
  const bestScale =
    Math.abs(evalCoverage(lo) - targetCoverage) <= Math.abs(evalCoverage(hi) - targetCoverage)
      ? lo
      : hi;
  k = 0;
  for (let y = y0; y < y1; y++) {
    const row = y * width;
    for (let x = x0; x < x1; x++) {
      const scaled = Math.min(255, Math.round(baseAlpha[k++] * bestScale));
      data[(row + x) * 4 + 3] = scaled;
    }
  }
}

/**
 * Gently pulls extreme dark/white RGB contrast toward the cell's average opaque RGB on coarser mips.
 */
function softenCellContrast(
  data: Uint8Array,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  blend: number,
): void {
  if (blend <= 0.001) return;
  let sr = 0;
  let sg = 0;
  let sb = 0;
  let sw = 0;
  for (let y = y0; y < y1; y++) {
    const row = y * width;
    for (let x = x0; x < x1; x++) {
      const o = (row + x) * 4;
      const a = data[o + 3];
      if (a < 16) continue;
      sr += data[o] * a;
      sg += data[o + 1] * a;
      sb += data[o + 2] * a;
      sw += a;
    }
  }
  if (sw <= 0) return;
  const ar = sr / sw;
  const ag = sg / sw;
  const ab = sb / sw;
  const inv = 1 - blend;
  for (let y = y0; y < y1; y++) {
    const row = y * width;
    for (let x = x0; x < x1; x++) {
      const o = (row + x) * 4;
      if (data[o + 3] < 8) continue;
      data[o] = Math.round(data[o] * inv + ar * blend);
      data[o + 1] = Math.round(data[o + 1] * inv + ag * blend);
      data[o + 2] = Math.round(data[o + 2] * inv + ab * blend);
    }
  }
}

/**
 * Computes a bleed-free, alpha-coverage-preserving mip chain for a single texture or sprite atlas.
 * Level 0 is returned as the base buffer (optionally flipped vertically for WebGL DataTexture flipY=false).
 */
export function generateAlphaPreservingMipChain(
  sourceRgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  options: AlphaMipOptions = {},
): MipLevel[] {
  const alphaTest = options.alphaTest ?? 0.45;
  const thresholdByte = Math.round(Math.max(1, Math.min(254, alphaTest * 255)));
  const maxLevels = Math.max(1, options.maxLevels ?? 5);
  const dilatePasses = options.opaque ? 0 : (options.dilatePasses ?? 3);
  const mipSoften = options.mipContrastSoften ?? 0.24;
  const baseCw = Math.max(1, Math.min(width, options.cellWidth ?? width));
  const baseCh = Math.max(1, Math.min(height, options.cellHeight ?? height));
  const cols = Math.max(1, Math.round(width / baseCw));
  const rows = Math.max(1, Math.round(height / baseCh));

  const level0 = options.flipY
    ? flipRgbaVertical(sourceRgba, width, height)
    : new Uint8Array(sourceRgba);

  if (!options.opaque && dilatePasses > 0) {
    dilateTransparentRgb(level0, width, height, dilatePasses, baseCw, baseCh);
  }

  // Record per-cell target alpha coverage at mip 0
  const targetCov = new Float32Array(cols * rows);
  if (!options.opaque) {
    for (let ry = 0; ry < rows; ry++) {
      const y0 = ry * baseCh;
      const y1 = Math.min(height, y0 + baseCh);
      for (let cx = 0; cx < cols; cx++) {
        const x0 = cx * baseCw;
        const x1 = Math.min(width, x0 + baseCw);
        targetCov[ry * cols + cx] = measureAlphaCoverage(level0, width, x0, y0, x1, y1, thresholdByte);
      }
    }
  }

  const levels: MipLevel[] = [{ data: level0, width, height }];
  let prev = level0;
  let prevW = width;
  let prevH = height;
  let curCw = baseCw;
  let curCh = baseCh;

  for (let lvl = 1; lvl < maxLevels; lvl++) {
    // Stop before atlas cells collapse below 2 px or fail to divide cleanly
    if (cols > 1 && (curCw < 4 || (curCw & 1) !== 0)) break;
    if (rows > 1 && (curCh < 4 || (curCh & 1) !== 0)) break;
    if (prevW <= 1 && prevH <= 1) break;

    const nextW = Math.max(1, Math.floor(prevW / 2));
    const nextH = Math.max(1, Math.floor(prevH / 2));
    const nextCw = Math.max(1, Math.floor(curCw / 2));
    const nextCh = Math.max(1, Math.floor(curCh / 2));
    const dst = new Uint8Array(nextW * nextH * 4);

    for (let y = 0; y < nextH; y++) {
      const cy = Math.min(rows - 1, Math.floor(y / nextCh));
      const pMinY = cy * curCh;
      const pMaxY = Math.min(prevH - 1, pMinY + curCh - 1);
      const sy0 = Math.min(pMaxY, Math.max(pMinY, y * 2));
      const sy1 = Math.min(pMaxY, sy0 + 1);

      for (let x = 0; x < nextW; x++) {
        const cx = Math.min(cols - 1, Math.floor(x / nextCw));
        const pMinX = cx * curCw;
        const pMaxX = Math.min(prevW - 1, pMinX + curCw - 1);
        const sx0 = Math.min(pMaxX, Math.max(pMinX, x * 2));
        const sx1 = Math.min(pMaxX, sx0 + 1);

        const coords = [
          (sy0 * prevW + sx0) * 4,
          (sy0 * prevW + sx1) * 4,
          (sy1 * prevW + sx0) * 4,
          (sy1 * prevW + sx1) * 4,
        ];

        if (options.opaque) {
          let sr = 0;
          let sg = 0;
          let sb = 0;
          for (let k = 0; k < 4; k++) {
            const o = coords[k];
            sr += prev[o];
            sg += prev[o + 1];
            sb += prev[o + 2];
          }
          const di = (y * nextW + x) * 4;
          dst[di] = Math.round(sr * 0.25);
          dst[di + 1] = Math.round(sg * 0.25);
          dst[di + 2] = Math.round(sb * 0.25);
          dst[di + 3] = 255;
        } else {
          let sr = 0;
          let sg = 0;
          let sb = 0;
          let sa = 0;
          let weight = 0;
          for (let k = 0; k < 4; k++) {
            const o = coords[k];
            const a = prev[o + 3];
            sa += a;
            if (a > 0) {
              sr += prev[o] * a;
              sg += prev[o + 1] * a;
              sb += prev[o + 2] * a;
              weight += a;
            }
          }
          const di = (y * nextW + x) * 4;
          if (weight > 0) {
            dst[di] = Math.round(sr / weight);
            dst[di + 1] = Math.round(sg / weight);
            dst[di + 2] = Math.round(sb / weight);
          } else {
            // Unweighted fallback from dilated transparent neighbors
            dst[di] = Math.round((prev[coords[0]] + prev[coords[1]] + prev[coords[2]] + prev[coords[3]]) * 0.25);
            dst[di + 1] = Math.round((prev[coords[0] + 1] + prev[coords[1] + 1] + prev[coords[2] + 1] + prev[coords[3] + 1]) * 0.25);
            dst[di + 2] = Math.round((prev[coords[0] + 2] + prev[coords[1] + 2] + prev[coords[2] + 2] + prev[coords[3] + 2]) * 0.25);
          }
          dst[di + 3] = Math.round(sa * 0.25);
        }
      }
    }

    const softenAmt = Math.min(0.55, mipSoften * lvl);
    for (let ry = 0; ry < rows; ry++) {
      const y0 = ry * nextCh;
      const y1 = Math.min(nextH, y0 + nextCh);
      for (let cx = 0; cx < cols; cx++) {
        const x0 = cx * nextCw;
        const x1 = Math.min(nextW, x0 + nextCw);
        if (!options.opaque) {
          matchCellAlphaCoverage(dst, nextW, x0, y0, x1, y1, targetCov[ry * cols + cx], thresholdByte);
        }
        if (softenAmt > 0.005) {
          softenCellContrast(dst, nextW, x0, y0, x1, y1, softenAmt);
        }
      }
    }

    levels.push({ data: dst, width: nextW, height: nextH });
    prev = dst;
    prevW = nextW;
    prevH = nextH;
    curCw = nextCw;
    curCh = nextCh;
  }

  return levels;
}
