/**
 * Procedural foliage textures painted at 4x resolution, nearest-downscaled, and
 * alpha-cut at 50% (alpha is strictly 0 or 255). Dark desaturated early-2000s palette.
 * Target mean ~RGB(43, 57, 28), sat ~0.5, only ~5% sparse highlight pixels.
 */

import * as THREE from 'three';
import { hash1D } from '../core/noise';
import { TREE_FOLIAGE_PALETTE } from '../style/palettes';
import { ditherBufferToPalette } from '../style/dither';
import { makeCanvas, makeMipmappedTextureFromCanvas, makeMipmappedTextureFromRgba, makeNearestTexture } from './texUtils';
import { speciesCrownBaseFrac } from '../terrain/bakedTrees';
import {
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DEAD_TREE,
  SPECIES_DWARF_PINE,
  SPECIES_PINE,
  SPECIES_WILLOW,
  type ForestSpeciesCode,
} from '../world/forestField';

export const BILLBOARD_ATLAS_COLS = 3;
export const BILLBOARD_SNOW_ROW_OFFSET = 8;
export const BILLBOARD_ATLAS_ROWS = 16;
export const BILLBOARD_CELL_W = 64;
export const BILLBOARD_CELL_H = 96;

export const IMPOSTOR_ATLAS_COLS = 4;
export const IMPOSTOR_SNOW_ROW_OFFSET = 3;
export const IMPOSTOR_ATLAS_ROWS = 6;
export const IMPOSTOR_CELL_W = 128;
export const IMPOSTOR_CELL_H = 80;

export interface FoliageTextureSet {
  conifer: THREE.Texture;
  broadleaf: THREE.Texture;
  birch: THREE.Texture;
  dwarfPine: THREE.Texture;
  pine: THREE.Texture;
  willow: THREE.Texture;
  autumnBroadleaf: THREE.Texture;
  deadTree: THREE.Texture;
  // Snowy / frosted near variants (1:1 matched to billboardAtlas rows 8..15)
  coniferSnow: THREE.Texture;
  broadleafBare: THREE.Texture;
  birchBare: THREE.Texture;
  dwarfPineSnow: THREE.Texture;
  pineSnow: THREE.Texture;
  willowBare: THREE.Texture;
  autumnBare: THREE.Texture;
  deadTreeSnow: THREE.Texture;
  bush: THREE.CanvasTexture;
  fern: THREE.CanvasTexture;
  grassTuft: THREE.CanvasTexture;
  tallGrass: THREE.CanvasTexture;
  wildflower: THREE.CanvasTexture;
  wildflowerCool: THREE.CanvasTexture;
  dryTuft: THREE.CanvasTexture;
  stone: THREE.CanvasTexture;
  mushroom: THREE.CanvasTexture;
  shoreReed: THREE.CanvasTexture;
  sedge: THREE.CanvasTexture;
  juniper: THREE.CanvasTexture;
  heather: THREE.CanvasTexture;
  blueberry: THREE.CanvasTexture;
  alpineMoss: THREE.CanvasTexture;
  lichenBoulder: THREE.CanvasTexture;
  // Snowy ground flora & stones
  snowBush: THREE.CanvasTexture;
  frostedGrass: THREE.CanvasTexture;
  frozenSeedHead: THREE.CanvasTexture;
  hardyWhiteFlower: THREE.CanvasTexture;
  snowStone: THREE.CanvasTexture;
  snowJuniper: THREE.CanvasTexture;
  coniferClump: THREE.Texture;
  broadleafClump: THREE.Texture;
  mixedClump: THREE.Texture;
  billboardAtlas: THREE.Texture;
  impostorAtlas: THREE.Texture;
  dispose: () => void;
}

function pickFoliageColor(roll: number): string {
  if (roll > 0.95) return 'rgb(82,96,42)';
  if (roll > 0.84) return 'rgb(60,84,36)';
  if (roll > 0.50) return 'rgb(48,56,26)';
  if (roll > 0.24) return 'rgb(36,60,36)';
  return 'rgb(36,36,12)';
}

/**
 * Removes disconnected opaque pixel islands (alpha >= 128) via 8-neighbor BFS.
 * Always keeps the largest connected silhouette; when keepBottomAnchored is true
 * (grass tufts, flowers, reeds, mushrooms), also preserves separate stems touching
 * the bottom 22% of the texture so multi-blade ground flora stays intact.
 */
export function removeDetachedAlphaIslands(
  data: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  keepBottomAnchored = false,
): number {
  const total = width * height;
  if (total === 0) return 0;
  const labels = new Int32Array(total);
  const queue = new Int32Array(total);
  const compSizes: number[] = [0];
  const compAnchored: boolean[] = [false];
  const bottomY = Math.floor(height * 0.78);
  let nextLabel = 1;
  let largestLabel = 0;
  let largestSize = 0;

  for (let start = 0; start < total; start++) {
    if (labels[start] !== 0 || data[start * 4 + 3] < 128) continue;
    const label = nextLabel++;
    let head = 0;
    let tail = 0;
    let anchored = false;
    labels[start] = label;
    queue[tail++] = start;

    while (head < tail) {
      const idx = queue[head++];
      const x = idx % width;
      const y = (idx / width) | 0;
      if (keepBottomAnchored && y >= bottomY) anchored = true;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        const row = ny * width;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = row + nx;
          if (labels[ni] === 0 && data[ni * 4 + 3] >= 128) {
            labels[ni] = label;
            queue[tail++] = ni;
          }
        }
      }
    }

    compSizes.push(tail);
    compAnchored.push(anchored);
    if (tail > largestSize) {
      largestSize = tail;
      largestLabel = label;
    }
  }

  if (nextLabel <= 2) return 0;
  let removed = 0;
  for (let i = 0; i < total; i++) {
    const lbl = labels[i];
    if (lbl === 0 || lbl === largestLabel) continue;
    if (keepBottomAnchored && compAnchored[lbl]) continue;
    const o = i * 4;
    data[o] = 0;
    data[o + 1] = 0;
    data[o + 2] = 0;
    data[o + 3] = 0;
    removed++;
  }
  return removed;
}

function downscaleAlphaCut(
  hi: HTMLCanvasElement,
  outW: number,
  outH: number,
  keepBottomAnchored = true,
): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(outW, outH);
  const src = hi.getContext('2d')!.getImageData(0, 0, hi.width, hi.height).data;
  const out = ctx.createImageData(outW, outH);
  const dst = out.data;
  const sx = hi.width / outW;
  const sy = hi.height / outH;

  for (let y = 0; y < outH; y++) {
    const srcY = Math.min(hi.height - 1, Math.floor(y * sy));
    for (let x = 0; x < outW; x++) {
      const srcX = Math.min(hi.width - 1, Math.floor(x * sx));
      const si = (srcY * hi.width + srcX) * 4;
      const di = (y * outW + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  ditherBufferToPalette(dst, outW, outH, TREE_FOLIAGE_PALETTE, 0.35, 28);
  removeDetachedAlphaIslands(dst, outW, outH, keepBottomAnchored);
  ctx.putImageData(out, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

function buildConiferTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const tiers = 14;

  // Dark inner bark stem tying every needle tier into a single cohesive silhouette
  ctx.fillStyle = 'rgb(54,40,26)';
  ctx.beginPath();
  ctx.moveTo(cx - 18, h * 0.99);
  ctx.lineTo(cx - 5, h * 0.12);
  ctx.lineTo(cx + 5, h * 0.12);
  ctx.lineTo(cx + 18, h * 0.99);
  ctx.closePath();
  ctx.fill();

  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const yBase = h * (0.08 + frac * 0.8);
    const halfSpan = w * (0.07 + Math.pow(frac, 0.82) * 0.41);

    ctx.fillStyle = t < 3 ? 'rgb(36,60,36)' : 'rgb(36,36,12)';
    ctx.beginPath();
    ctx.moveTo(cx, yBase - 46 - frac * 18);
    ctx.lineTo(cx - halfSpan * 0.76, yBase + 26);
    ctx.lineTo(cx + halfSpan * 0.76, yBase + 26);
    ctx.closePath();
    ctx.fill();

    const branches = 18 + Math.floor(frac * 24);
    for (let b = 0; b < branches; b++) {
      const bf = b / Math.max(1, branches - 1);
      const side = bf * 2 - 1;
      const r1 = hash1D(t * 97 + b * 13, 1401);
      const r2 = hash1D(t * 53 + b * 31, 1409);
      const bx = cx + side * halfSpan * (0.14 + r1 * 0.88);
      const by = yBase + Math.abs(side) * (10 + r2 * 24);
      const col = pickFoliageColor(hash1D(t * 17 + b * 41, 1423));
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(cx + side * halfSpan * 0.04, yBase - 28 - r2 * 14);
      ctx.lineTo(bx + (r1 - 0.5) * 26, by + 26);
      ctx.lineTo(bx - side * 24, by + 4 + r1 * 12);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = col;
      ctx.lineWidth = 4;
      for (let k = 0; k < 4; k++) {
        const kr = hash1D(t * 311 + b * 19 + k, 1433);
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(bx + (kr - 0.5) * 34, by + 10 + kr * 18);
        ctx.stroke();
      }
    }
  }
  return downscaleAlphaCut(hi, outW, outH, false);
}

function buildLeafCrown(size: number, seed: number, slender: boolean): THREE.CanvasTexture {
  const { canvas: hi, ctx } = makeCanvas(size * 4, size * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const cy = h * 0.45;
  const clusters = slender ? 28 : 34;

  // Inner woody stem & branching limbs anchor all leaf clusters into one connected tree crown
  const barkCol = slender ? 'rgb(142,136,120)' : 'rgb(64,46,30)';
  const limbCol = slender ? 'rgb(112,106,92)' : 'rgb(54,38,24)';
  ctx.fillStyle = barkCol;
  ctx.beginPath();
  ctx.moveTo(cx - 20, h * 0.99);
  ctx.lineTo(cx - 8, h * 0.36);
  ctx.lineTo(cx + 8, h * 0.36);
  ctx.lineTo(cx + 20, h * 0.99);
  ctx.closePath();
  ctx.fill();

  const limbAngles = [-1.05, -0.58, -0.18, 0.22, 0.62, 1.08];
  ctx.strokeStyle = limbCol;
  ctx.lineCap = 'round';
  for (let i = 0; i < limbAngles.length; i++) {
    const la = limbAngles[i];
    const startY = h * (0.76 - (i % 3) * 0.14);
    const len = w * (slender ? 0.22 : 0.29) * (0.82 + hash1D(i * 19, seed + 91) * 0.28);
    const endX = cx + Math.sin(la) * len;
    const endY = startY - Math.cos(la * 0.65) * len * 0.85;
    ctx.lineWidth = slender ? 9 : 13;
    ctx.beginPath();
    ctx.moveTo(cx, startY);
    ctx.lineTo(endX, endY);
    ctx.stroke();
  }

  for (let i = 0; i < clusters; i++) {
    const a = hash1D(i * 23, seed) * Math.PI * 2;
    const rad = Math.pow(hash1D(i * 41, seed + 7), 0.62) * w * (slender ? 0.26 : 0.32);
    const lx = cx + Math.cos(a) * rad;
    const ly = cy + Math.sin(a) * rad * (slender ? 1.15 : 0.90);
    const baseR = w * (0.085 + hash1D(i * 59, seed + 19) * 0.06);

    // Connect each outer cluster back toward the central crown stem
    ctx.strokeStyle = limbCol;
    ctx.lineWidth = slender ? 5 : 7;
    ctx.beginPath();
    ctx.moveTo(cx, Math.min(h * 0.80, ly + baseR * 0.75));
    ctx.lineTo(lx, ly);
    ctx.stroke();

    for (let k = 0; k < 14; k++) {
      const ka = hash1D(i * 101 + k * 7, seed + 31) * Math.PI * 2;
      const kd = hash1D(i * 73 + k * 13, seed + 43) * baseR;
      const x = lx + Math.cos(ka) * kd;
      const y = ly + Math.sin(ka) * kd;
      const shade = hash1D(i * 137 + k * 29, seed + 61);
      // Darken underside slightly for baked crown volume
      const bias = y > cy ? -0.18 : 0.04;
      ctx.fillStyle = pickFoliageColor(Math.max(0, Math.min(1, shade + bias)));
      ctx.beginPath();
      ctx.ellipse(x, y, 16 + shade * 12, 10 + shade * 8, ka, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downscaleAlphaCut(hi, size, size, false);
}

function buildBushTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 65; i++) {
    const r1 = hash1D(i * 17, 1601);
    const r2 = hash1D(i * 31, 1609);
    const x = w * (0.14 + r1 * 0.72);
    const y = h * (0.36 + r2 * 0.58);
    ctx.fillStyle = pickFoliageColor(hash1D(i * 47, 1621) - (y > h * 0.7 ? 0.18 : 0));
    ctx.beginPath();
    ctx.ellipse(x, y, 18 + r1 * 12, 12 + r2 * 10, r1 * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }
  return downscaleAlphaCut(hi, out, out);
}

function buildGrassTuftTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 26; i++) {
    const r1 = hash1D(i * 19, 1511);
    const r2 = hash1D(i * 37, 1523);
    const x0 = w * (0.14 + r1 * 0.72);
    const lean = (r2 - 0.5) * w * 0.44;
    const tipY = h * (0.14 + (1 - r2) * 0.34);
    ctx.fillStyle = r1 > 0.88 ? 'rgb(82,96,42)' : r1 > 0.45 ? 'rgb(60,60,36)' : 'rgb(36,60,12)';
    ctx.beginPath();
    ctx.moveTo(x0 - 8, h);
    ctx.quadraticCurveTo(x0 + lean * 0.35, h * 0.55, x0 + lean, tipY);
    ctx.quadraticCurveTo(x0 + lean * 0.35 + 6, h * 0.6, x0 + 8, h);
    ctx.closePath();
    ctx.fill();
  }
  return downscaleAlphaCut(hi, out, out);
}

function buildDwarfPineTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const minX = w * 0.08;
  const maxX = w * 0.92;

  // Low gnarled twisting krummholz woody stems near ground base
  ctx.lineCap = 'round';
  for (let i = 0; i < 8; i++) {
    const t = i / 7;
    const x0 = w * (0.40 + (t - 0.5) * 0.24);
    const x1 = w * (0.18 + t * 0.64);
    const y1 = h * (0.58 + hash1D(i * 37, 1903) * 0.22);
    ctx.strokeStyle = i % 2 === 0 ? 'rgb(62,48,32)' : 'rgb(48,38,26)';
    ctx.lineWidth = 7 + (i % 3) * 2;
    ctx.beginPath();
    ctx.moveTo(x0, h * 0.98);
    ctx.quadraticCurveTo((x0 + x1) * 0.5, h * 0.80, x1, y1);
    ctx.stroke();
  }

  // Organic layered feathery pine-needle cushions (no giant flat triangles, padded away from edges)
  const pads = 18;
  for (let p = 0; p < pads; p++) {
    const r1 = hash1D(p * 23, 1901);
    const r2 = hash1D(p * 41, 1907);
    const arch = Math.sin(r1 * Math.PI);
    const cx = Math.max(minX + w * 0.09, Math.min(maxX - w * 0.09, w * (0.16 + r1 * 0.68)));
    const cy = h * (0.90 - r2 * (0.14 + arch * 0.38));
    const rx = w * (0.08 + hash1D(p * 59, 1913) * 0.065);
    const ry = h * (0.045 + hash1D(p * 71, 1919) * 0.04);

    // Dark shaded underside cushion
    ctx.fillStyle = 'rgb(28,38,16)';
    ctx.beginPath();
    ctx.ellipse(cx, cy + ry * 0.28, rx * 0.95, ry * 0.85, (r1 - 0.5) * 0.25, 0, Math.PI * 2);
    ctx.fill();

    // Feathery needle sprigs radiating from each bough cushion
    const needles = 22;
    for (let k = 0; k < needles; k++) {
      const nr1 = hash1D(p * 113 + k * 19, 1923);
      const nr2 = hash1D(p * 131 + k * 31, 1929);
      const ang = -Math.PI * (0.08 + nr1 * 0.84);
      const dist = 0.2 + nr2 * 0.8;
      const sx = cx + Math.cos(ang) * rx * dist * 0.72;
      const sy = cy + Math.sin(ang) * ry * dist * 0.55;
      const eRx = 8 + nr2 * 7;
      const eRy = 5 + nr1 * 4;
      const ex = Math.max(minX + eRx, Math.min(maxX - eRx, sx + Math.cos(ang) * (18 + nr2 * 22)));
      const ey = Math.max(h * 0.14, Math.min(h * 0.98, sy + Math.sin(ang) * (14 + nr1 * 18)));
      const shade = hash1D(p * 151 + k * 43, 1933) + (cy < h * 0.62 ? 0.10 : -0.14);
      const col = pickFoliageColor(Math.max(0, Math.min(1, shade)));
      ctx.strokeStyle = col;
      ctx.lineWidth = 4.5 + nr1 * 3.0;
      ctx.beginPath();
      ctx.moveTo(sx, sy + 6);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.ellipse(
        (sx + ex) * 0.5,
        (sy + ey) * 0.5,
        eRx,
        eRy,
        ang * 0.4,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }
  }
  return downscaleAlphaCut(hi, out, out);
}

function buildFernTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 16; i++) {
    const r1 = hash1D(i * 29, 1931);
    const r2 = hash1D(i * 43, 1949);
    const baseX = w * (0.42 + (r1 - 0.5) * 0.22);
    const tipX = w * (0.08 + (i / 15) * 0.84);
    const tipY = h * (0.16 + r2 * 0.34);
    ctx.fillStyle = r2 > 0.78 ? 'rgb(60,84,36)' : r2 > 0.35 ? 'rgb(48,56,26)' : 'rgb(36,60,36)';
    ctx.beginPath();
    ctx.moveTo(baseX - 10, h);
    ctx.quadraticCurveTo((baseX + tipX) * 0.5, h * 0.45, tipX, tipY);
    ctx.quadraticCurveTo((baseX + tipX) * 0.5 + 14, h * 0.52, baseX + 10, h);
    ctx.closePath();
    ctx.fill();
  }
  return downscaleAlphaCut(hi, out, out);
}

function drawSpruceSilhouette(
  ctx: CanvasRenderingContext2D,
  cx: number,
  topY: number,
  botY: number,
  halfW: number,
  seed: number,
  darkBias: number,
  minX: number,
  maxX: number,
  snowy = false,
): void {
  const hSpan = botY - topY;
  // Omit thin trunk pixels in distant impostors so silhouettes never break into vertical noise lines.

  const tiers = 11;
  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const y = topY + hSpan * frac;
    const span = halfW * (0.18 + Math.pow(frac, 0.80) * 0.82);
    const vertBoost = (1 - frac) * 0.14 - frac * 0.18;
    const darkCol = snowy
      ? 'rgb(48,64,58)'
      : pickFoliageColor(Math.max(0, Math.min(1, 0.18 + darkBias + vertBoost)));
    const leftX = Math.max(minX, cx - span * 0.82);
    const rightX = Math.min(maxX, cx + span * 0.82);

    // Full cohesive bough core (softens high-contrast holes at distance)
    ctx.fillStyle = darkCol;
    ctx.beginPath();
    ctx.moveTo(cx, y - hSpan * 0.11);
    ctx.lineTo(leftX, y + hSpan * 0.06);
    ctx.lineTo(rightX, y + hSpan * 0.06);
    ctx.closePath();
    ctx.fill();

    // Irregular feathery drooping boughs on left and right (no stark flat triangles)
    const boughs = 5 + Math.floor(frac * 5);
    for (let b = 0; b < boughs; b++) {
      const bf = boughs === 1 ? 0 : (b / (boughs - 1)) * 2 - 1;
      const r1 = hash1D(seed + t * 47 + b * 17, 2111);
      const r2 = hash1D(seed + t * 61 + b * 29, 2129);
      const bRx = Math.max(3.0, span * (0.20 + r2 * 0.12));
      const bRy = Math.max(2.4, hSpan * (0.040 + r1 * 0.022));
      const bx = Math.max(minX + bRx, Math.min(maxX - bRx, cx + bf * span * (0.34 + r1 * 0.66)));
      const by = y + Math.abs(bf) * hSpan * 0.04 + (r2 - 0.5) * hSpan * 0.02;
      const shade = r1 * 0.60 + 0.22 + darkBias + vertBoost;
      ctx.fillStyle = snowy
        ? (r2 > 0.35 ? 'rgb(60,78,70)' : 'rgb(46,62,56)')
        : pickFoliageColor(Math.max(0, Math.min(1, shade)));
      ctx.beginPath();
      ctx.ellipse(bx, by, bRx, bRy, bf * 0.34, 0, Math.PI * 2);
      ctx.fill();

      // Muted blue-grey snow cap resting on upper spruce boughs (no extreme black/white noise)
      if (snowy && (r1 > 0.18 || frac < 0.38)) {
        const capCol = shade > 0.52
          ? 'rgb(166,178,190)'
          : shade > 0.28
            ? 'rgb(148,162,176)'
            : 'rgb(130,146,162)';
        ctx.fillStyle = capCol;
        ctx.beginPath();
        ctx.ellipse(bx, by - bRy * 0.36, bRx * 0.88, Math.max(2.0, bRy * 0.72), bf * 0.30, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

function drawLeafSilhouette(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  seed: number,
  darkBias: number,
  snowy = false,
): void {
  if (snowy) {
    // Cohesive frosted winter crown mounds (zero thin stick twigs or trunk pixels at far distance)
    for (let i = 0; i < 16; i++) {
      const r1 = hash1D(seed + i * 23, 2231);
      const r2 = hash1D(seed + i * 41, 2243);
      const ang = r1 * Math.PI * 2;
      const dist = Math.sqrt(r2);
      const x = cx + Math.cos(ang) * rx * dist * 0.68;
      const y = cy + Math.sin(ang) * ry * dist * 0.70;
      const mRx = Math.max(3.2, rx * 0.42);
      const mRy = Math.max(2.8, ry * 0.38);
      const upper = y < cy;
      ctx.fillStyle = upper
        ? (r2 > 0.45 ? 'rgb(154,166,180)' : 'rgb(134,148,164)')
        : (darkBias < 0 ? 'rgb(78,86,94)' : 'rgb(96,104,112)');
      ctx.beginPath();
      ctx.ellipse(x, y, mRx, mRy, ang * 0.4, 0, Math.PI * 2);
      ctx.fill();
    }
    return;
  }
  for (let i = 0; i < 20; i++) {
    const r1 = hash1D(seed + i * 23, 2203);
    const r2 = hash1D(seed + i * 41, 2213);
    const ang = r1 * Math.PI * 2;
    const dist = Math.sqrt(r2);
    const x = cx + Math.cos(ang) * rx * dist * 0.72;
    const y = cy + Math.sin(ang) * ry * dist * 0.72;
    const shade = hash1D(seed + i * 53, 2221) * 0.68 + 0.16 + darkBias + (y < cy ? 0.14 : -0.22);
    ctx.fillStyle = pickFoliageColor(Math.max(0, Math.min(1, shade)));
    ctx.beginPath();
    ctx.ellipse(x, y, rx * 0.38, ry * 0.36, ang, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawUnevenClumpCell(
  ctx: CanvasRenderingContext2D,
  offsetX: number,
  offsetY: number,
  cellW: number,
  cellH: number,
  kind: 'conifer' | 'broadleaf' | 'mixed',
  variant: number,
  snowy = false,
): void {
  ctx.save();
  ctx.beginPath();
  ctx.rect(offsetX, offsetY, cellW, cellH);
  ctx.clip();

  // Enforce transparent side margins so silhouettes never clip to straight vertical walls
  const padX = cellW * 0.055;
  const minX = offsetX + padX;
  const maxX = offsetX + cellW - padX;
  const innerW = maxX - minX;

  const kindSalt = kind === 'conifer' ? 101 : kind === 'broadleaf' ? 307 : 613;
  const vSalt = variant * 997 + kindSalt;

  // Back row crowns (darker, creating deep recessed gaps) + front row peaks (brighter crowns)
  for (let pass = 0; pass < 2; pass++) {
    const darkBias = pass === 0 ? -0.24 : 0.08;
    const nTrees = pass === 0 ? 5 : 4;
    for (let i = 0; i < nTrees; i++) {
      const idx = pass * 5 + i;
      const r1 = hash1D(idx * 37 + vSalt, 2309);
      const r2 = hash1D(idx * 61 + vSalt, 2333);
      const r3 = hash1D(idx * 89 + vSalt, 2357);

      const isConifer =
        kind === 'conifer' || (kind === 'mixed' && ((idx + variant) % 3 !== 1));
      const halfW = cellW * (isConifer ? 0.08 + r1 * 0.045 : 0.095 + r1 * 0.045);
      const rawCx = minX + ((i + 0.22 + r1 * 0.56) / nTrees) * innerW;
      const cx = Math.max(minX + halfW * 0.65, Math.min(maxX - halfW * 0.65, rawCx));

      // Strong height modulation across crowns so treetops form a natural jagged skyline (never flat blocks)
      const peakDip = i % 2 === variant % 2 ? 0.03 : 0.18;
      const treeTop =
        offsetY +
        cellH * (pass === 0 ? 0.05 + r2 * 0.28 + peakDip * 0.6 : 0.13 + r2 * 0.30 + peakDip);
      const botY = offsetY + cellH * (0.90 + r3 * 0.08);

      if (isConifer) {
        drawSpruceSilhouette(
          ctx,
          cx,
          treeTop,
          botY,
          halfW,
          idx * 97 + vSalt,
          darkBias,
          minX,
          maxX,
          snowy,
        );
      } else {
        const spanH = botY - treeTop;
        const crownY = treeTop + spanH * 0.44;
        const maxRx = Math.min(halfW, (cx - minX) / 1.12, (maxX - cx) / 1.12);
        drawLeafSilhouette(
          ctx,
          cx,
          crownY,
          Math.max(4, maxRx),
          spanH * 0.44,
          idx * 113 + vSalt,
          darkBias,
          snowy,
        );
      }
    }
  }
  ctx.restore();
}

function buildClumpTexture(kind: 'conifer' | 'broadleaf' | 'mixed'): THREE.CanvasTexture {
  const outW = 192;
  const outH = 128;
  const { canvas: hi, ctx } = makeCanvas(outW * 2, outH * 2);
  drawUnevenClumpCell(ctx, 0, 0, hi.width, hi.height, kind, 0, false);
  return downscaleAlphaCut(hi, outW, outH);
}

/**
 * Builds the Tier 3 far-impostor atlas (4 uneven variants x 6 rows:
 * rows 0..2 normal conifer/broadleaf/mixed; rows 3..5 matching snowy/bare-frosted rows).
 */
function buildImpostorAtlasTexture(): THREE.Texture {
  const atlasW = IMPOSTOR_ATLAS_COLS * IMPOSTOR_CELL_W;
  const atlasH = IMPOSTOR_ATLAS_ROWS * IMPOSTOR_CELL_H;
  const { canvas: hi, ctx } = makeCanvas(atlasW * 2, atlasH * 2);
  const kinds: Array<'conifer' | 'broadleaf' | 'mixed'> = ['conifer', 'broadleaf', 'mixed'];

  for (let row = 0; row < IMPOSTOR_ATLAS_ROWS; row++) {
    const snowy = row >= IMPOSTOR_SNOW_ROW_OFFSET;
    const kind = kinds[row % 3];
    for (let col = 0; col < IMPOSTOR_ATLAS_COLS; col++) {
      drawUnevenClumpCell(
        ctx,
        col * IMPOSTOR_CELL_W * 2,
        row * IMPOSTOR_CELL_H * 2,
        IMPOSTOR_CELL_W * 2,
        IMPOSTOR_CELL_H * 2,
        kind,
        col,
        snowy,
      );
    }
  }
  const src = hi.getContext('2d')!.getImageData(0, 0, hi.width, hi.height).data;
  const dst = new Uint8ClampedArray(atlasW * atlasH * 4);
  for (let row = 0; row < IMPOSTOR_ATLAS_ROWS; row++) {
    const cellY0 = row * IMPOSTOR_CELL_H;
    for (let col = 0; col < IMPOSTOR_ATLAS_COLS; col++) {
      const cellX0 = col * IMPOSTOR_CELL_W;
      // Enforce 2 px transparent margin inside each cell so atlas filtering never bleeds
      for (let py = 2; py < IMPOSTOR_CELL_H - 2; py++) {
        const y = cellY0 + py;
        const sy = Math.min(hi.height - 1, y * 2);
        for (let px = 2; px < IMPOSTOR_CELL_W - 2; px++) {
          const x = cellX0 + px;
          const sx = Math.min(hi.width - 1, x * 2);
          const si = (sy * hi.width + sx) * 4;
          const di = (y * atlasW + x) * 4;
          // 2x2 box average to reduce 1px edge sparkle before mip generation
          let r = 0;
          let g = 0;
          let b = 0;
          let hits = 0;
          for (let oy = 0; oy < 2; oy++) {
            const yy = Math.min(hi.height - 1, sy + oy);
            for (let ox = 0; ox < 2; ox++) {
              const xx = Math.min(hi.width - 1, sx + ox);
              const oi = (yy * hi.width + xx) * 4;
              if (src[oi + 3] >= 128) {
                r += src[oi];
                g += src[oi + 1];
                b += src[oi + 2];
                hits++;
              }
            }
          }
          if (hits >= 2) {
            dst[di] = Math.round(r / hits);
            dst[di + 1] = Math.round(g / hits);
            dst[di + 2] = Math.round(b / hits);
            dst[di + 3] = 255;
          }
        }
      }
    }
  }
  return makeMipmappedTextureFromRgba(dst, atlasW, atlasH, {
    alphaTest: 0.45,
    cellWidth: IMPOSTOR_CELL_W,
    cellHeight: IMPOSTOR_CELL_H,
    maxLevels: 5,
    dilatePasses: 3,
    mipContrastSoften: 0.28,
    repeat: false,
    isColor: true,
  });
}

function buildPineTexture(): THREE.CanvasTexture {
  const outW = 112;
  const outH = 224;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  // Tall bare reddish-brown pine trunk with high open canopy pads
  ctx.fillStyle = 'rgb(76,52,32)';
  ctx.beginPath();
  ctx.moveTo(cx - 18, h);
  ctx.lineTo(cx - 8, h * 0.24);
  ctx.lineTo(cx + 8, h * 0.24);
  ctx.lineTo(cx + 18, h);
  ctx.closePath();
  ctx.fill();

  // Horizontal spreading bough pads in upper 48%
  const pads = [
    { x: 0.5, y: 0.14, rx: 0.24, ry: 0.065 },
    { x: 0.34, y: 0.26, rx: 0.22, ry: 0.06 },
    { x: 0.66, y: 0.28, rx: 0.23, ry: 0.06 },
    { x: 0.48, y: 0.36, rx: 0.34, ry: 0.075 },
    { x: 0.28, y: 0.46, rx: 0.2, ry: 0.055 },
    { x: 0.72, y: 0.44, rx: 0.2, ry: 0.055 },
  ];
  for (let p = 0; p < pads.length; p++) {
    const pad = pads[p];
    const px = pad.x * w;
    const py = pad.y * h;
    // Branch limb connecting to trunk
    ctx.strokeStyle = 'rgb(64,44,26)';
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(cx, py + 24);
    ctx.lineTo(px, py + 4);
    ctx.stroke();

    for (let i = 0; i < 36; i++) {
      const a = hash1D(p * 89 + i * 17, 2503) * Math.PI * 2;
      const r = Math.sqrt(hash1D(p * 53 + i * 29, 2521));
      const lx = px + Math.cos(a) * r * w * pad.rx;
      const ly = py + Math.sin(a) * r * h * pad.ry;
      const shade = hash1D(p * 37 + i * 43, 2539) - (ly > py ? 0.18 : -0.06);
      ctx.fillStyle = shade > 0.7 ? 'rgb(64,86,38)' : shade > 0.3 ? 'rgb(44,64,30)' : 'rgb(28,44,22)';
      ctx.beginPath();
      ctx.ellipse(lx, ly, 24, 12, a * 0.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downscaleAlphaCut(hi, outW, outH);
}

function buildWillowTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  // Slightly leaning trunk
  ctx.fillStyle = 'rgb(68,58,42)';
  ctx.beginPath();
  ctx.moveTo(cx - 22, h);
  ctx.quadraticCurveTo(cx - 12, h * 0.6, cx - 6, h * 0.34);
  ctx.lineTo(cx + 12, h * 0.34);
  ctx.quadraticCurveTo(cx + 14, h * 0.6, cx + 22, h);
  ctx.closePath();
  ctx.fill();

  // Drooping curtain fronds radiating from upper arch
  for (let i = 0; i < 64; i++) {
    const r1 = hash1D(i * 19, 2609);
    const r2 = hash1D(i * 37, 2621);
    const topX = w * (0.14 + r1 * 0.72);
    const archDist = Math.abs(r1 - 0.5) * 2;
    const topY = h * (0.12 + archDist * 0.24 + r2 * 0.08);
    const len = h * (0.34 + (1 - archDist * 0.4) * 0.28 + r2 * 0.14);
    const sway = (r1 - 0.5) * 28;
    ctx.strokeStyle = r2 > 0.78 ? 'rgb(98,118,52)' : r2 > 0.36 ? 'rgb(68,90,42)' : 'rgb(44,64,30)';
    ctx.lineWidth = 7 + r2 * 6;
    ctx.beginPath();
    ctx.moveTo(topX, topY);
    ctx.quadraticCurveTo(topX + sway, topY + len * 0.5, topX + sway * 1.1, Math.min(h * 0.94, topY + len));
    ctx.stroke();
  }
  return downscaleAlphaCut(hi, out, out);
}

function buildAutumnBroadleafTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const cy = h * 0.45;
  const palette = [
    'rgb(122,74,28)',
    'rgb(138,94,32)',
    'rgb(96,62,24)',
    'rgb(104,84,32)',
    'rgb(72,62,24)',
  ];
  // Inner woody stem & branching limbs anchor autumn clusters so no leaves float loose
  ctx.fillStyle = 'rgb(64,46,30)';
  ctx.beginPath();
  ctx.moveTo(cx - 20, h * 0.99);
  ctx.lineTo(cx - 8, h * 0.36);
  ctx.lineTo(cx + 8, h * 0.36);
  ctx.lineTo(cx + 20, h * 0.99);
  ctx.closePath();
  ctx.fill();

  const limbAngles = [-1.05, -0.58, -0.18, 0.22, 0.62, 1.08];
  ctx.strokeStyle = 'rgb(54,38,24)';
  ctx.lineCap = 'round';
  for (let i = 0; i < limbAngles.length; i++) {
    const la = limbAngles[i];
    const startY = h * (0.76 - (i % 3) * 0.14);
    const len = w * 0.29 * (0.82 + hash1D(i * 19, 2791) * 0.28);
    ctx.lineWidth = 13;
    ctx.beginPath();
    ctx.moveTo(cx, startY);
    ctx.lineTo(cx + Math.sin(la) * len, startY - Math.cos(la * 0.65) * len * 0.85);
    ctx.stroke();
  }

  for (let i = 0; i < 34; i++) {
    const a = hash1D(i * 23, 2711) * Math.PI * 2;
    const rad = Math.pow(hash1D(i * 41, 2719), 0.62) * w * 0.32;
    const lx = cx + Math.cos(a) * rad;
    const ly = cy + Math.sin(a) * rad * 0.90;
    const baseR = w * (0.085 + hash1D(i * 59, 2729) * 0.06);

    ctx.strokeStyle = 'rgb(54,38,24)';
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(cx, Math.min(h * 0.80, ly + baseR * 0.75));
    ctx.lineTo(lx, ly);
    ctx.stroke();

    for (let k = 0; k < 14; k++) {
      const ka = hash1D(i * 101 + k * 7, 2741) * Math.PI * 2;
      const kd = hash1D(i * 73 + k * 13, 2753) * baseR;
      const x = lx + Math.cos(ka) * kd;
      const y = ly + Math.sin(ka) * kd;
      const roll = hash1D(i * 137 + k * 29, 2767);
      ctx.fillStyle = palette[Math.floor(roll * palette.length) % palette.length];
      ctx.beginPath();
      ctx.ellipse(x, y, 16 + roll * 12, 10 + roll * 8, ka, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const { canvas, ctx: outCtx } = makeCanvas(out, out);
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(out, out);
  const dst = img.data;
  for (let y = 0; y < out; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < out; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * out + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  removeDetachedAlphaIslands(dst, out, out, false);
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

function buildDeadTreeTexture(): THREE.CanvasTexture {
  const outW = 96;
  const outH = 192;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  ctx.strokeStyle = 'rgb(88,80,68)';
  ctx.lineCap = 'round';
  // Weathered crooked main snag trunk
  ctx.lineWidth = 24;
  ctx.beginPath();
  ctx.moveTo(cx - 4, h);
  ctx.lineTo(cx + 8, h * 0.62);
  ctx.lineTo(cx - 10, h * 0.34);
  ctx.lineTo(cx + 4, h * 0.08);
  ctx.stroke();

  // Bare snapped branches
  const limbs = [
    [cx + 4, h * 0.72, cx + 92, h * 0.58, 12],
    [cx + 2, h * 0.56, cx - 88, h * 0.42, 11],
    [cx - 6, h * 0.44, cx + 82, h * 0.28, 10],
    [cx - 8, h * 0.30, cx - 72, h * 0.16, 8],
    [cx + 2, h * 0.22, cx + 54, h * 0.10, 7],
    [cx + 46, h * 0.64, cx + 104, h * 0.48, 6],
    [cx - 46, h * 0.49, cx - 96, h * 0.32, 6],
  ];
  for (let i = 0; i < limbs.length; i++) {
    const [x0, y0, x1, y1, lw] = limbs[i];
    ctx.strokeStyle = i % 2 === 0 ? 'rgb(96,86,72)' : 'rgb(68,62,54)';
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo((x0 + x1) * 0.5 + (i % 2 === 0 ? -12 : 12), (y0 + y1) * 0.5 + 8);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  const { canvas, ctx: outCtx } = makeCanvas(outW, outH);
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(outW, outH);
  const dst = img.data;
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * outW + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

function buildTallGrassTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 32; i++) {
    const r1 = hash1D(i * 23, 2819);
    const r2 = hash1D(i * 41, 2833);
    const x0 = w * (0.1 + r1 * 0.8);
    const lean = (r2 - 0.5) * w * 0.5;
    const tipY = h * (0.04 + (1 - r2) * 0.24);
    ctx.fillStyle = r1 > 0.78 ? 'rgb(108,112,52)' : r1 > 0.36 ? 'rgb(74,88,38)' : 'rgb(44,64,26)';
    ctx.beginPath();
    ctx.moveTo(x0 - 7, h);
    ctx.quadraticCurveTo(x0 + lean * 0.35, h * 0.45, x0 + lean, tipY);
    ctx.quadraticCurveTo(x0 + lean * 0.35 + 6, h * 0.5, x0 + 7, h);
    ctx.closePath();
    ctx.fill();
  }
  return downscaleAlphaCut(hi, out, out);
}

function buildWildflowerTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  // Soft green grass stems backing the blossoms
  for (let i = 0; i < 24; i++) {
    const r1 = hash1D(i * 19, 3109);
    const r2 = hash1D(i * 37, 3121);
    const x0 = w * (0.10 + r1 * 0.80);
    const lean = (r2 - 0.5) * w * 0.36;
    const tipY = h * (0.28 + (1 - r2) * 0.34);
    ctx.fillStyle = r1 > 0.72 ? 'rgb(98,128,46)' : r1 > 0.32 ? 'rgb(64,92,34)' : 'rgb(42,68,26)';
    ctx.beginPath();
    ctx.moveTo(x0 - 7, h);
    ctx.quadraticCurveTo(x0 + lean * 0.4, h * 0.62, x0 + lean, tipY);
    ctx.quadraticCurveTo(x0 + lean * 0.4 + 6, h * 0.64, x0 + 7, h);
    ctx.closePath();
    ctx.fill();
  }
  // Delicate white daisies, golden buttercups, and soft cream meadow flowers
  const flowers = 12;
  for (let i = 0; i < flowers; i++) {
    const r1 = hash1D(i * 29, 3163);
    const r2 = hash1D(i * 43, 3181);
    const r3 = hash1D(i * 61, 3191);
    const x0 = w * (0.14 + r1 * 0.72);
    const fx = x0 + (r2 - 0.5) * 32;
    const fy = h * (0.16 + r3 * 0.46);
    // Thin flower stalk
    ctx.strokeStyle = 'rgb(74,104,38)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(x0, h);
    ctx.quadraticCurveTo((x0 + fx) * 0.5, (h + fy) * 0.5, fx, fy);
    ctx.stroke();
    // Petals (mostly crisp white daisies & warm yellow buttercups matching ref image 4)
    const isYellow = r1 > 0.68;
    const petalCol = isYellow ? 'rgb(240,206,74)' : r2 > 0.8 ? 'rgb(242,226,188)' : 'rgb(238,240,224)';
    const petalR = 6 + r3 * 4;
    const petals = isYellow ? 5 : 6;
    ctx.fillStyle = petalCol;
    for (let p = 0; p < petals; p++) {
      const a = (p / petals) * Math.PI * 2 + r2;
      ctx.beginPath();
      ctx.ellipse(fx + Math.cos(a) * petalR, fy + Math.sin(a) * petalR * 0.82, petalR * 0.72, petalR * 0.46, a, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = isYellow ? 'rgb(198,136,28)' : 'rgb(228,184,52)';
    ctx.beginPath();
    ctx.arc(fx, fy, petalR * 0.48, 0, Math.PI * 2);
    ctx.fill();
  }
  const { canvas, ctx: outCtx } = makeCanvas(out, out);
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(out, out);
  const dst = img.data;
  for (let y = 0; y < out; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < out; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * out + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

/** Cool-toned wildflower cluster (muted lavender & soft dusty cornflower on olive-green stems). */
function buildWildflowerCoolTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 22; i++) {
    const r1 = hash1D(i * 23, 3301);
    const r2 = hash1D(i * 41, 3313);
    const x0 = w * (0.12 + r1 * 0.76);
    const lean = (r2 - 0.5) * w * 0.34;
    const tipY = h * (0.30 + (1 - r2) * 0.34);
    ctx.fillStyle = r1 > 0.72 ? 'rgb(88,112,50)' : r1 > 0.32 ? 'rgb(60,84,38)' : 'rgb(40,62,28)';
    ctx.beginPath();
    ctx.moveTo(x0 - 6, h);
    ctx.quadraticCurveTo(x0 + lean * 0.4, h * 0.64, x0 + lean, tipY);
    ctx.quadraticCurveTo(x0 + lean * 0.4 + 6, h * 0.66, x0 + 6, h);
    ctx.closePath();
    ctx.fill();
  }
  for (let i = 0; i < 11; i++) {
    const r1 = hash1D(i * 31, 3347);
    const r2 = hash1D(i * 47, 3361);
    const r3 = hash1D(i * 67, 3371);
    const x0 = w * (0.14 + r1 * 0.72);
    const fx = x0 + (r2 - 0.5) * 30;
    const fy = h * (0.18 + r3 * 0.44);
    ctx.strokeStyle = 'rgb(68,94,42)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(x0, h);
    ctx.quadraticCurveTo((x0 + fx) * 0.5, (h + fy) * 0.5, fx, fy);
    ctx.stroke();
    // Muted dusty lavender & soft cornflower-blue blossoms (no bright red/orange)
    const isBlue = r1 > 0.52;
    const petalCol = isBlue ? 'rgb(142,158,196)' : 'rgb(176,160,192)';
    const petalR = 5.5 + r3 * 4;
    const petals = 5;
    ctx.fillStyle = petalCol;
    for (let p = 0; p < petals; p++) {
      const a = (p / petals) * Math.PI * 2 + r2;
      ctx.beginPath();
      ctx.ellipse(fx + Math.cos(a) * petalR, fy + Math.sin(a) * petalR * 0.85, petalR * 0.72, petalR * 0.48, a, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = isBlue ? 'rgb(186,178,132)' : 'rgb(194,174,118)';
    ctx.beginPath();
    ctx.arc(fx, fy, petalR * 0.42, 0, Math.PI * 2);
    ctx.fill();
  }
  const { canvas, ctx: outCtx } = makeCanvas(out, out);
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(out, out);
  const dst = img.data;
  for (let y = 0; y < out; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < out; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * out + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

/** Muted dry straw/ochre grass tuft for open meadows, dry heath, rock edges, and alpine benches. */
function buildDryTuftTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 30; i++) {
    const r1 = hash1D(i * 17, 3511);
    const r2 = hash1D(i * 37, 3529);
    const x0 = w * (0.14 + r1 * 0.72);
    const lean = (r2 - 0.5) * w * 0.48;
    const tipY = h * (0.20 + Math.abs(r2 - 0.5) * 0.65);
    ctx.fillStyle =
      r1 > 0.70
        ? 'rgb(138,126,76)'
        : r1 > 0.35
          ? 'rgb(112,102,58)'
          : 'rgb(84,78,44)';
    ctx.beginPath();
    ctx.moveTo(x0 - 8, h);
    ctx.quadraticCurveTo(x0 + lean * 0.35, h * 0.58, x0 + lean, tipY);
    ctx.quadraticCurveTo(x0 + lean * 0.35 + 7, h * 0.62, x0 + 8, h);
    ctx.closePath();
    ctx.fill();
  }
  return downscaleAlphaCut(hi, out, out);
}

/** Small muted mossy fieldstone card for meadows, forest edges, and rocky slopes. */
function buildStoneTexture(): THREE.CanvasTexture {
  const out = 48;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  // Base darker grey-brown rounded rock cluster
  const stones = [
    { cx: w * 0.50, cy: h * 0.72, rx: w * 0.34, ry: h * 0.25 },
    { cx: w * 0.28, cy: h * 0.82, rx: w * 0.16, ry: h * 0.13 },
  ];
  for (const s of stones) {
    ctx.fillStyle = 'rgb(76,74,68)';
    ctx.beginPath();
    ctx.ellipse(s.cx, s.cy, s.rx, s.ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'rgb(108,104,96)';
    ctx.beginPath();
    ctx.ellipse(s.cx - s.rx * 0.12, s.cy - s.ry * 0.22, s.rx * 0.78, s.ry * 0.66, -0.1, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'rgb(134,130,120)';
    ctx.beginPath();
    ctx.ellipse(s.cx - s.rx * 0.24, s.cy - s.ry * 0.42, s.rx * 0.46, s.ry * 0.34, -0.15, 0, Math.PI * 2);
    ctx.fill();
    // Subtle desaturated moss speckling on top
    ctx.fillStyle = 'rgb(78,94,54)';
    for (let m = 0; m < 8; m++) {
      const r1 = hash1D(m * 19, 3701);
      const r2 = hash1D(m * 29, 3719);
      ctx.beginPath();
      ctx.ellipse(s.cx + (r1 - 0.5) * s.rx * 0.9, s.cy - s.ry * (0.28 + r2 * 0.42), 10, 6, r1, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const { canvas, ctx: outCtx } = makeCanvas(out, out);
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(out, out);
  const dst = img.data;
  for (let y = 0; y < out; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < out; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * out + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

function buildMushroomTexture(): THREE.CanvasTexture {
  const out = 48;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const caps = [
    { x: 0.30, y: 0.54, rx: 0.16, ry: 0.10, red: true },
    { x: 0.62, y: 0.42, rx: 0.22, ry: 0.13, red: false },
    { x: 0.74, y: 0.68, rx: 0.13, ry: 0.08, red: true },
    { x: 0.44, y: 0.72, rx: 0.12, ry: 0.08, red: false },
  ];
  for (const c of caps) {
    const cx = c.x * w;
    const cy = c.y * h;
    // Pale stem
    ctx.fillStyle = 'rgb(206,194,168)';
    ctx.fillRect(cx - w * 0.04, cy, w * 0.08, h - cy);
    // Mushroom cap
    ctx.fillStyle = c.red ? 'rgb(156,48,34)' : 'rgb(122,88,52)';
    ctx.beginPath();
    ctx.ellipse(cx, cy, c.rx * w, c.ry * h, 0, Math.PI, Math.PI * 2);
    ctx.closePath();
    ctx.fill();
    if (c.red) {
      ctx.fillStyle = 'rgb(226,216,196)';
      ctx.beginPath();
      ctx.arc(cx - c.rx * w * 0.35, cy - c.ry * h * 0.35, 6, 0, Math.PI * 2);
      ctx.arc(cx + c.rx * w * 0.25, cy - c.ry * h * 0.52, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const { canvas, ctx: outCtx } = makeCanvas(out, out);
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(out, out);
  const dst = img.data;
  for (let y = 0; y < out; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < out; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * out + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

function buildShoreReedTexture(): THREE.CanvasTexture {
  const outW = 64;
  const outH = 112;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 16; i++) {
    const r1 = hash1D(i * 17, 2909);
    const r2 = hash1D(i * 31, 2917);
    const x0 = w * (0.14 + r1 * 0.72);
    const tipX = x0 + (r2 - 0.5) * w * 0.28;
    const tipY = h * (0.04 + r2 * 0.28);
    ctx.strokeStyle = r2 > 0.55 ? 'rgb(96,108,48)' : 'rgb(66,82,36)';
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(x0, h);
    ctx.quadraticCurveTo((x0 + tipX) * 0.5, h * 0.45, tipX, tipY);
    ctx.stroke();

    // Brown cattail heads on half of the taller stalks
    if (i % 2 === 0 && tipY < h * 0.22) {
      ctx.strokeStyle = 'rgb(88,52,28)';
      ctx.lineWidth = 18;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(tipX, tipY + 18);
      ctx.lineTo(tipX - (tipX - x0) * 0.08, tipY + 64);
      ctx.stroke();
      ctx.lineCap = 'butt';
    }
  }
  return downscaleAlphaCut(hi, outW, outH);
}

function buildSedgeTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 28; i++) {
    const r1 = hash1D(i * 29, 3001);
    const r2 = hash1D(i * 47, 3011);
    const x0 = w * (0.28 + r1 * 0.44);
    const side = (i % 2 === 0 ? -1 : 1) * (0.2 + r2 * 0.34) * w;
    const tipY = h * (0.2 + r2 * 0.34);
    ctx.fillStyle = r2 > 0.7 ? 'rgb(112,118,54)' : r2 > 0.3 ? 'rgb(78,94,44)' : 'rgb(52,70,34)';
    ctx.beginPath();
    ctx.moveTo(x0 - 6, h);
    ctx.quadraticCurveTo(x0 + side * 0.45, h * 0.38, x0 + side, tipY + 24);
    ctx.quadraticCurveTo(x0 + side * 0.4 + 6, h * 0.48, x0 + 6, h);
    ctx.closePath();
    ctx.fill();
  }
  return downscaleAlphaCut(hi, out, out);
}

const BILLBOARD_SPECIES_ORDER: readonly ForestSpeciesCode[] = [
  SPECIES_CONIFER,
  SPECIES_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_DWARF_PINE,
  SPECIES_PINE,
  SPECIES_WILLOW,
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_DEAD_TREE,
];

/**
 * Renders small PS1-style billboard sprites directly from the 8 near tree textures
 * (+ snowy/bare-frosted near textures in rows 8..15), producing 3 distinct asymmetrical
 * variants per species so silhouettes & colors match near trees 1:1 in both summer and snow.
 */
function buildBillboardAtlasFromNearTextures(
  nearTextures: Record<number, THREE.CanvasTexture>,
  snowTextures: Record<number, THREE.CanvasTexture>,
): THREE.Texture {
  const atlasW = BILLBOARD_ATLAS_COLS * BILLBOARD_CELL_W;
  const atlasH = BILLBOARD_ATLAS_ROWS * BILLBOARD_CELL_H;
  const dst = new Uint8ClampedArray(atlasW * atlasH * 4);

  for (let pass = 0; pass < 2; pass++) {
    const texMap = pass === 0 ? nearTextures : snowTextures;
    const rowBase = pass === 0 ? 0 : BILLBOARD_SNOW_ROW_OFFSET;
    const isSnowPass = pass === 1;
    for (let sIdx = 0; sIdx < BILLBOARD_SPECIES_ORDER.length; sIdx++) {
      const row = rowBase + sIdx;
      const sp = BILLBOARD_SPECIES_ORDER[sIdx];
      const tex = texMap[sp];
      const srcCanvas = tex.image as HTMLCanvasElement;
      const sw = srcCanvas.width;
      const sh = srcCanvas.height;
      const srcData = srcCanvas.getContext('2d')!.getImageData(0, 0, sw, sh).data;
      const crownBaseFrac = speciesCrownBaseFrac(sp);
      // Extend crown gently downward in mid-range billboards so we never need thin 1-2 px trunk lines
      const crownBottomNorm = crownBaseFrac > 0.01 ? (sp === SPECIES_CONIFER ? 0.94 : 0.88) : 1.0;

      for (let col = 0; col < BILLBOARD_ATLAS_COLS; col++) {
        const cellX0 = col * BILLBOARD_CELL_W;
        const cellY0 = row * BILLBOARD_CELL_H;
        const mirror = col === 1;
        const xScale = col === 2 ? 0.92 : 1.0;
        const yShift = col === 1 ? 0.02 : col === 2 ? -0.018 : 0.0;

        // Enforce 2 px transparent margin inside each cell to guarantee zero atlas edge bleed
        for (let py = 2; py < BILLBOARD_CELL_H - 2; py++) {
          const ny = py / (BILLBOARD_CELL_H - 1);
          const dstRow = cellY0 + py;
          const crownV = (ny - yShift) / Math.max(0.1, crownBottomNorm);
          if (crownV < 0 || crownV > 1) continue;

          for (let px = 2; px < BILLBOARD_CELL_W - 2; px++) {
            const nx = (px / (BILLBOARD_CELL_W - 1) - 0.5) / xScale + 0.5;
            if (nx < 0 || nx > 1) continue;

            const useMirror = col === 2 ? ny > 0.48 : mirror;
            const uSample = useMirror ? 1 - nx : nx;
            const edgeJit = col === 0 ? 0 : Math.sin(ny * 19.0 + col * 2.1) * 0.022;
            const uClamped = Math.max(0, Math.min(1, uSample + edgeJit));

            const sxCenter = uClamped * (sw - 1);
            const syCenter = Math.max(0, Math.min(1, crownV)) * (sh - 1);
            const sx0 = Math.max(0, Math.floor(sxCenter));
            const sx1 = Math.min(sw - 1, sx0 + 1);
            const sy0 = Math.max(0, Math.floor(syCenter));
            const sy1 = Math.min(sh - 1, sy0 + 1);

            // Sample 3x3 neighborhood around center to keep silhouettes cohesive without 1 px twigs/dots
            let rSum = 0;
            let gSum = 0;
            let bSum = 0;
            let hits = 0;
            for (let oy = 0; oy < 2; oy++) {
              const yy = oy === 0 ? sy0 : sy1;
              for (let ox = 0; ox < 2; ox++) {
                const xx = ox === 0 ? sx0 : sx1;
                const idx = (yy * sw + xx) * 4;
                if (srcData[idx + 3] >= 128) {
                  rSum += srcData[idx];
                  gSum += srcData[idx + 1];
                  bSum += srcData[idx + 2];
                  hits++;
                }
              }
            }

            // Always require >= 2 hits (avoid single-pixel stray tips/twigs aliasing into noise)
            if (hits >= 2) {
              const di = (dstRow * atlasW + (cellX0 + px)) * 4;
              const skirtDark = crownV > 0.80 ? 0.88 : 1.0;
              let r = (rSum / hits) * skirtDark;
              let g = (gSum / hits) * skirtDark;
              let b = (bSum / hits) * skirtDark;
              if (isSnowPass) {
                // Soften extreme dark-vs-white contrast on snowy mid-range impostors
                r = 0.78 * r + 0.22 * 108;
                g = 0.78 * g + 0.22 * 120;
                b = 0.78 * b + 0.22 * 132;
              }
              dst[di] = Math.round(Math.max(0, Math.min(255, r)));
              dst[di + 1] = Math.round(Math.max(0, Math.min(255, g)));
              dst[di + 2] = Math.round(Math.max(0, Math.min(255, b)));
              dst[di + 3] = 255;
            }
          }
        }

        // Remove isolated 1-pixel specks inside each cell so distant impostors never flicker as dots
        for (let py = 2; py < BILLBOARD_CELL_H - 2; py++) {
          for (let px = 2; px < BILLBOARD_CELL_W - 2; px++) {
            const x = cellX0 + px;
            const y = cellY0 + py;
            const di = (y * atlasW + x) * 4;
            if (dst[di + 3] === 0) continue;
            let nb = 0;
            if (dst[((y - 1) * atlasW + x) * 4 + 3] > 0) nb++;
            if (dst[((y + 1) * atlasW + x) * 4 + 3] > 0) nb++;
            if (dst[(y * atlasW + (x - 1)) * 4 + 3] > 0) nb++;
            if (dst[(y * atlasW + (x + 1)) * 4 + 3] > 0) nb++;
            if (nb === 0) {
              dst[di] = 0;
              dst[di + 1] = 0;
              dst[di + 2] = 0;
              dst[di + 3] = 0;
            }
          }
        }
      }
    }
  }

  return makeMipmappedTextureFromRgba(dst, atlasW, atlasH, {
    alphaTest: 0.45,
    cellWidth: BILLBOARD_CELL_W,
    cellHeight: BILLBOARD_CELL_H,
    maxLevels: 5,
    dilatePasses: 3,
    mipContrastSoften: 0.24,
    repeat: false,
    isColor: true,
  });
}

function downsampleAlphaCutout(hi: HTMLCanvasElement, outW: number, outH: number): THREE.CanvasTexture {
  const { canvas, ctx: outCtx } = makeCanvas(outW, outH);
  const w = hi.width;
  const h = hi.height;
  const src = hi.getContext('2d')!.getImageData(0, 0, w, h).data;
  const img = outCtx.createImageData(outW, outH);
  const dst = img.data;
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(h - 1, y * 4);
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(w - 1, x * 4);
      const si = (sy * w + sx) * 4;
      const di = (y * outW + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3] >= 128 ? 255 : 0;
    }
  }
  removeDetachedAlphaIslands(dst, outW, outH, true);
  outCtx.putImageData(img, 0, 0);
  return makeNearestTexture(canvas, false, true);
}

/** Low spreading Carpathian juniper cushion shrub with dark olive/blue-green sprays. */
function buildJuniperTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  // Gnarled woody base stems hugging ground
  ctx.strokeStyle = 'rgb(62,52,40)';
  ctx.lineWidth = 10;
  ctx.lineCap = 'round';
  for (let i = 0; i < 6; i++) {
    const r = hash1D(i * 19, 3511);
    ctx.beginPath();
    ctx.moveTo(w * 0.5, h * 0.96);
    ctx.lineTo(w * (0.14 + r * 0.72), h * (0.58 + hash1D(i * 31, 3517) * 0.24));
    ctx.stroke();
  }
  const palette = ['rgb(32,48,34)', 'rgb(40,60,42)', 'rgb(52,68,48)', 'rgb(46,66,54)', 'rgb(62,76,56)'];
  for (let i = 0; i < 72; i++) {
    const rx = hash1D(i * 23, 3527);
    const ry = hash1D(i * 37, 3529);
    const spread = 1 - Math.abs(rx - 0.5) * 1.45;
    const x = w * (0.08 + rx * 0.84);
    const y = h * (0.94 - ry * (0.34 + Math.max(0, spread) * 0.26));
    const col = palette[Math.floor(hash1D(i * 53, 3533) * palette.length) % palette.length];
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.ellipse(x, y, 16 + rx * 10, 7 + ry * 5, (rx - 0.5) * 0.65, 0, Math.PI * 2);
    ctx.fill();
  }
  // Sparse tiny muted slate-blue juniper berries
  ctx.fillStyle = 'rgb(56,66,82)';
  for (let i = 0; i < 10; i++) {
    const x = w * (0.20 + hash1D(i * 61, 3541) * 0.60);
    const y = h * (0.60 + hash1D(i * 71, 3547) * 0.26);
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Low woody alpine heather shrub with muted dusty-mauve blossom spikes. */
function buildHeatherTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 42; i++) {
    const rx = hash1D(i * 17, 3607);
    const rh = hash1D(i * 29, 3613);
    const x0 = w * (0.14 + rx * 0.72);
    const x1 = x0 + (rx - 0.5) * 54 + (rh - 0.5) * 28;
    const y1 = h * (0.34 + rh * 0.34);
    ctx.strokeStyle = i % 3 === 0 ? 'rgb(54,58,34)' : 'rgb(64,52,38)';
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(x0, h * 0.98);
    ctx.quadraticCurveTo((x0 + x1) * 0.5, h * 0.72, x1, y1);
    ctx.stroke();

    // Small muted foliage clusters along stem
    ctx.fillStyle = i % 2 === 0 ? 'rgb(44,58,32)' : 'rgb(58,64,34)';
    for (let k = 0; k < 3; k++) {
      const t = 0.35 + k * 0.22;
      const lx = x0 + (x1 - x0) * t;
      const ly = h * 0.96 + (y1 - h * 0.96) * t;
      ctx.beginPath();
      ctx.ellipse(lx, ly, 10, 6, (rx - 0.5) * 0.5, 0, Math.PI * 2);
      ctx.fill();
    }
    // Muted dusty heather-mauve blossoms near tips (no neon magenta)
    if (hash1D(i * 43, 3623) > 0.28) {
      const br = hash1D(i * 59, 3631);
      ctx.fillStyle = br > 0.65 ? 'rgb(118,86,102)' : br > 0.3 ? 'rgb(98,74,88)' : 'rgb(84,66,76)';
      for (let k = 0; k < 3; k++) {
        ctx.beginPath();
        ctx.arc(x1 + (k - 1) * 5, y1 + (k % 2) * 7, 6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Compact Carpathian bilberry/blueberry shrub with muted green & russet leaves. */
function buildBlueberryTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 36; i++) {
    const rx = hash1D(i * 19, 3701);
    const ry = hash1D(i * 31, 3709);
    const x0 = w * (0.18 + rx * 0.64);
    const x1 = x0 + (rx - 0.5) * 62;
    const y1 = h * (0.42 + ry * 0.32);
    ctx.strokeStyle = 'rgb(52,58,34)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(x0, h * 0.98);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  const leaves = ['rgb(44,68,34)', 'rgb(56,78,36)', 'rgb(70,84,38)', 'rgb(96,68,38)', 'rgb(82,58,36)'];
  for (let i = 0; i < 64; i++) {
    const rx = hash1D(i * 23, 3719);
    const ry = hash1D(i * 41, 3727);
    const x = w * (0.12 + rx * 0.76);
    const y = h * (0.42 + ry * 0.50);
    const roll = hash1D(i * 53, 3733);
    // ~20% russet-bronze alpine bilberry accent leaves
    const idx = roll > 0.80 ? 3 + (i % 2) : i % 3;
    ctx.fillStyle = leaves[idx];
    ctx.beginPath();
    ctx.ellipse(x, y, 12 + rx * 6, 8 + ry * 4, (rx - 0.5) * 1.2, 0, Math.PI * 2);
    ctx.fill();
  }
  // Tiny dark indigo berries tucked inside foliage
  ctx.fillStyle = 'rgb(44,48,74)';
  for (let i = 0; i < 9; i++) {
    const x = w * (0.24 + hash1D(i * 67, 3739) * 0.52);
    const y = h * (0.56 + hash1D(i * 73, 3761) * 0.28);
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Low olive-green alpine cushion moss tuft hugging ground and ridges. */
function buildAlpineMossTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const palette = ['rgb(52,66,34)', 'rgb(66,78,36)', 'rgb(78,86,40)', 'rgb(42,56,28)', 'rgb(92,90,46)'];
  for (let i = 0; i < 56; i++) {
    const rx = hash1D(i * 17, 3803);
    const ry = hash1D(i * 29, 3821);
    const arch = 1 - Math.abs(rx - 0.5) * 1.65;
    const x = w * (0.08 + rx * 0.84);
    const y = h * (0.98 - ry * (0.16 + Math.max(0, arch) * 0.26));
    ctx.fillStyle = palette[Math.floor(hash1D(i * 47, 3823) * palette.length) % palette.length];
    ctx.beginPath();
    ctx.ellipse(x, y, 18 + rx * 10, 10 + ry * 8, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Angular weathered alpine boulder flecked with pale yellow-green & grey crustose lichen. */
function buildLichenBoulderTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  // Base angular boulder silhouette
  ctx.fillStyle = 'rgb(88,88,82)';
  ctx.beginPath();
  ctx.moveTo(w * 0.08, h * 0.98);
  ctx.lineTo(w * 0.14, h * 0.58);
  ctx.lineTo(w * 0.36, h * 0.34);
  ctx.lineTo(w * 0.68, h * 0.38);
  ctx.lineTo(w * 0.88, h * 0.62);
  ctx.lineTo(w * 0.92, h * 0.98);
  ctx.closePath();
  ctx.fill();
  // Shaded lower/side facets for chunky PS1 form
  ctx.fillStyle = 'rgb(64,66,64)';
  ctx.beginPath();
  ctx.moveTo(w * 0.58, h * 0.37);
  ctx.lineTo(w * 0.88, h * 0.62);
  ctx.lineTo(w * 0.92, h * 0.98);
  ctx.lineTo(w * 0.48, h * 0.98);
  ctx.lineTo(w * 0.44, h * 0.64);
  ctx.closePath();
  ctx.fill();
  // Lit upper-left facet
  ctx.fillStyle = 'rgb(112,110,98)';
  ctx.beginPath();
  ctx.moveTo(w * 0.18, h * 0.60);
  ctx.lineTo(w * 0.36, h * 0.34);
  ctx.lineTo(w * 0.62, h * 0.38);
  ctx.lineTo(w * 0.46, h * 0.58);
  ctx.closePath();
  ctx.fill();
  // Muted yellow-green & grey-green lichen patches
  const lichen = ['rgb(108,116,74)', 'rgb(122,126,84)', 'rgb(92,102,72)'];
  for (let i = 0; i < 22; i++) {
    const x = w * (0.20 + hash1D(i * 31, 3907) * 0.58);
    const y = h * (0.40 + hash1D(i * 43, 3911) * 0.46);
    ctx.fillStyle = lichen[i % lichen.length];
    ctx.beginPath();
    ctx.ellipse(x, y, 10 + (i % 4) * 4, 6 + (i % 3) * 3, hash1D(i * 59, 3917) * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Pick crisp cool off-white snow cap color strictly below pure white (<= 212). */
function pickSnowColor(roll: number): string {
  if (roll > 0.72) return 'rgb(200,206,212)';
  if (roll > 0.36) return 'rgb(174,186,200)';
  return 'rgb(148,164,184)';
}

/** Snow-laden Carpathian spruce (dark evergreen undersides with crisp off-white snow caps). */
function buildConiferSnowTexture(): THREE.CanvasTexture {
  const outW = 128;
  const outH = 256;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  const tiers = 14;

  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const yBase = h * (0.08 + frac * 0.8);
    const halfSpan = w * (0.07 + Math.pow(frac, 0.82) * 0.41);

    // Dark evergreen underside shadow
    ctx.fillStyle = t < 3 ? 'rgb(30,48,38)' : 'rgb(22,34,26)';
    ctx.beginPath();
    ctx.moveTo(cx, yBase - 46 - frac * 18);
    ctx.lineTo(cx - halfSpan * 0.76, yBase + 26);
    ctx.lineTo(cx + halfSpan * 0.76, yBase + 26);
    ctx.closePath();
    ctx.fill();

    const branches = 18 + Math.floor(frac * 24);
    for (let b = 0; b < branches; b++) {
      const bf = b / Math.max(1, branches - 1);
      const side = bf * 2 - 1;
      const r1 = hash1D(t * 97 + b * 13, 4401);
      const r2 = hash1D(t * 53 + b * 31, 4409);
      const bx = cx + side * halfSpan * (0.14 + r1 * 0.88);
      const by = yBase + Math.abs(side) * (10 + r2 * 24);
      const darkGreen = r2 > 0.45 ? 'rgb(36,56,42)' : 'rgb(24,38,30)';
      ctx.fillStyle = darkGreen;
      ctx.beginPath();
      ctx.moveTo(cx + side * halfSpan * 0.04, yBase - 28 - r2 * 14);
      ctx.lineTo(bx + (r1 - 0.5) * 26, by + 26);
      ctx.lineTo(bx - side * 24, by + 4 + r1 * 12);
      ctx.closePath();
      ctx.fill();

      // Thick cool off-white snow cushion resting atop each drooping bough
      if (r1 > 0.14 || frac < 0.45) {
        ctx.fillStyle = pickSnowColor(hash1D(t * 29 + b * 17, 4423) + (1 - frac) * 0.15);
        ctx.beginPath();
        ctx.ellipse(
          (cx + side * halfSpan * 0.08 + bx) * 0.5,
          yBase - 12 + Math.abs(side) * (8 + r2 * 12),
          Math.max(18, Math.abs(bx - cx) * 0.34 + 14),
          14 + r2 * 12,
          side * 0.28,
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
    }
  }
  return downsampleAlphaCutout(hi, outW, outH);
}

/** Bare frosted deciduous branching crown (zero summer leaves!). */
function buildBareFrostedCrown(seed: number, birchStyle: boolean, autumnRemnants = false): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  ctx.lineCap = 'round';

  const barkMain = birchStyle ? 'rgb(168,166,162)' : 'rgb(74,66,58)';
  const barkTwig = birchStyle ? 'rgb(122,120,118)' : 'rgb(62,56,50)';

  // Central branching stem inside crown zone
  ctx.strokeStyle = barkMain;
  ctx.lineWidth = birchStyle ? 16 : 22;
  ctx.beginPath();
  ctx.moveTo(cx, h * 0.98);
  ctx.lineTo(cx + (birchStyle ? 8 : -6), h * 0.48);
  ctx.lineTo(cx + (birchStyle ? -10 : 8), h * 0.22);
  ctx.stroke();

  const limbs = birchStyle ? 14 : 18;
  for (let i = 0; i < limbs; i++) {
    const r1 = hash1D(i * 23, seed);
    const r2 = hash1D(i * 41, seed + 7);
    const r3 = hash1D(i * 61, seed + 13);
    const side = i % 2 === 0 ? -1 : 1;
    const y0 = h * (0.30 + r1 * 0.56);
    const x0 = cx + side * 4;
    const spread = birchStyle ? 0.24 : 0.34;
    const x1 = cx + side * w * (0.10 + r2 * spread);
    const y1 = y0 - h * (0.12 + r3 * 0.24);
    const mx = (x0 + x1) * 0.5 + (r3 - 0.5) * 32;
    const my = (y0 + y1) * 0.5 - 12;

    ctx.strokeStyle = i % 3 === 0 ? barkMain : barkTwig;
    ctx.lineWidth = 7 + (1 - r1) * 8;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo(mx, my, x1, y1);
    ctx.stroke();

    // Frost/snow line resting on upper surface of limb
    ctx.strokeStyle = pickSnowColor(r2);
    ctx.lineWidth = 5 + r3 * 4;
    ctx.beginPath();
    ctx.moveTo(x0, y0 - 6);
    ctx.quadraticCurveTo(mx, my - 6, x1, y1 - 5);
    ctx.stroke();

    // Fine frosted sub-twigs
    for (let k = 0; k < 3; k++) {
      const tk = 0.4 + k * 0.24;
      const sx = x0 + (x1 - x0) * tk;
      const sy = y0 + (y1 - y0) * tk;
      const tx = sx + side * (22 + hash1D(i * 97 + k * 19, seed + 29) * 44);
      const ty = sy - (16 + hash1D(i * 71 + k * 31, seed + 37) * 42);
      ctx.strokeStyle = barkTwig;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(tx, ty);
      ctx.stroke();

      ctx.strokeStyle = pickSnowColor(0.3 + tk * 0.5);
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(sx, sy - 3);
      ctx.lineTo(tx, ty - 3);
      ctx.stroke();

      if (autumnRemnants && k === 2 && r1 > 0.65) {
        ctx.fillStyle = 'rgb(112,72,34)';
        ctx.beginPath();
        ctx.ellipse(tx, ty + 4, 8, 5, r2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Bare frosted weeping willow curtains. */
function buildWillowBareTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  ctx.fillStyle = 'rgb(74,66,56)';
  ctx.beginPath();
  ctx.moveTo(cx - 22, h);
  ctx.quadraticCurveTo(cx - 12, h * 0.6, cx - 6, h * 0.34);
  ctx.lineTo(cx + 12, h * 0.34);
  ctx.quadraticCurveTo(cx + 14, h * 0.6, cx + 22, h);
  ctx.closePath();
  ctx.fill();

  for (let i = 0; i < 48; i++) {
    const r1 = hash1D(i * 19, 4609);
    const r2 = hash1D(i * 37, 4621);
    const topX = w * (0.16 + r1 * 0.68);
    const archDist = Math.abs(r1 - 0.5) * 2;
    const topY = h * (0.14 + archDist * 0.22 + r2 * 0.08);
    const len = h * (0.30 + (1 - archDist * 0.4) * 0.26 + r2 * 0.14);
    const sway = (r1 - 0.5) * 26;
    ctx.strokeStyle = i % 3 === 0 ? pickSnowColor(r2) : (r2 > 0.5 ? 'rgb(96,92,86)' : 'rgb(70,66,62)');
    ctx.lineWidth = i % 3 === 0 ? 4.5 : 5.5;
    ctx.beginPath();
    ctx.moveTo(topX, topY);
    ctx.quadraticCurveTo(topX + sway, topY + len * 0.5, topX + sway * 1.1, Math.min(h * 0.92, topY + len));
    ctx.stroke();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Half-buried snow-banked dwarf mountain pine (krummholz). */
function buildDwarfPineSnowTexture(): THREE.CanvasTexture {
  const out = 128;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  const minX = w * 0.08;
  const maxX = w * 0.92;

  ctx.lineCap = 'round';
  for (let i = 0; i < 7; i++) {
    const t = i / 6;
    const x0 = w * (0.40 + (t - 0.5) * 0.24);
    const x1 = w * (0.18 + t * 0.64);
    const y1 = h * (0.62 + hash1D(i * 37, 4903) * 0.20);
    ctx.strokeStyle = 'rgb(64,54,44)';
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(x0, h * 0.98);
    ctx.quadraticCurveTo((x0 + x1) * 0.5, h * 0.84, x1, y1);
    ctx.stroke();
  }

  // Dark evergreen needle tufts peeking out from beneath thick cool off-white snowdrifts
  for (let p = 0; p < 18; p++) {
    const r1 = hash1D(p * 23, 4901);
    const r2 = hash1D(p * 41, 4907);
    const arch = Math.sin(r1 * Math.PI);
    const cx = Math.max(minX + w * 0.09, Math.min(maxX - w * 0.09, w * (0.16 + r1 * 0.68)));
    const cy = h * (0.90 - r2 * (0.14 + arch * 0.34));
    const rx = w * (0.09 + hash1D(p * 59, 4913) * 0.06);
    const ry = h * (0.05 + hash1D(p * 71, 4919) * 0.04);

    ctx.fillStyle = 'rgb(28,44,32)';
    ctx.beginPath();
    ctx.ellipse(cx, cy + ry * 0.30, rx * 0.94, ry * 0.85, 0, 0, Math.PI * 2);
    ctx.fill();

    // Heavy cool off-white snow pillow capping upper cushion
    ctx.fillStyle = pickSnowColor(r2);
    ctx.beginPath();
    ctx.ellipse(cx, cy - ry * 0.22, rx * 0.96, ry * 0.82, (r1 - 0.5) * 0.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Snow bank piling up around bottom base (half-buried appearance)
  ctx.fillStyle = 'rgb(184,194,204)';
  ctx.beginPath();
  ctx.ellipse(w * 0.5, h * 0.96, w * 0.42, h * 0.14, 0, Math.PI, Math.PI * 2);
  ctx.closePath();
  ctx.fill();
  return downsampleAlphaCutout(hi, out, out);
}

/** Snow-laden tall pine with reddish bark and snow-capped upper spreading pads. */
function buildPineSnowTexture(): THREE.CanvasTexture {
  const outW = 112;
  const outH = 224;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  ctx.fillStyle = 'rgb(80,58,40)';
  ctx.beginPath();
  ctx.moveTo(cx - 18, h);
  ctx.lineTo(cx - 8, h * 0.24);
  ctx.lineTo(cx + 8, h * 0.24);
  ctx.lineTo(cx + 18, h);
  ctx.closePath();
  ctx.fill();

  const pads = [
    { x: 0.5, y: 0.14, rx: 0.24, ry: 0.065 },
    { x: 0.34, y: 0.26, rx: 0.22, ry: 0.06 },
    { x: 0.66, y: 0.28, rx: 0.23, ry: 0.06 },
    { x: 0.48, y: 0.36, rx: 0.34, ry: 0.075 },
    { x: 0.28, y: 0.46, rx: 0.2, ry: 0.055 },
    { x: 0.72, y: 0.44, rx: 0.2, ry: 0.055 },
  ];
  for (let p = 0; p < pads.length; p++) {
    const pad = pads[p];
    const px = pad.x * w;
    const py = pad.y * h;
    ctx.strokeStyle = 'rgb(64,46,32)';
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(cx, py + 24);
    ctx.lineTo(px, py + 4);
    ctx.stroke();

    for (let i = 0; i < 30; i++) {
      const a = hash1D(p * 89 + i * 17, 4503) * Math.PI * 2;
      const r = Math.sqrt(hash1D(p * 53 + i * 29, 4521));
      const lx = px + Math.cos(a) * r * w * pad.rx;
      const ly = py + Math.sin(a) * r * h * pad.ry;
      ctx.fillStyle = ly > py ? 'rgb(30,46,34)' : pickSnowColor(hash1D(p * 37 + i * 43, 4539));
      ctx.beginPath();
      ctx.ellipse(lx, ly, 24, 12, a * 0.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downsampleAlphaCutout(hi, outW, outH);
}

/** Frosted dead snag with snow ridges along upper limbs. */
function buildDeadTreeSnowTexture(): THREE.CanvasTexture {
  const outW = 96;
  const outH = 192;
  const { canvas: hi, ctx } = makeCanvas(outW * 4, outH * 4);
  const w = hi.width;
  const h = hi.height;
  const cx = w * 0.5;
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgb(86,82,78)';
  ctx.lineWidth = 24;
  ctx.beginPath();
  ctx.moveTo(cx - 4, h);
  ctx.lineTo(cx + 8, h * 0.62);
  ctx.lineTo(cx - 10, h * 0.34);
  ctx.lineTo(cx + 4, h * 0.08);
  ctx.stroke();

  const limbs = [
    [cx + 4, h * 0.72, cx + 92, h * 0.58, 12],
    [cx + 2, h * 0.56, cx - 88, h * 0.42, 11],
    [cx - 6, h * 0.44, cx + 82, h * 0.28, 10],
    [cx - 8, h * 0.30, cx - 72, h * 0.16, 8],
    [cx + 2, h * 0.22, cx + 54, h * 0.10, 7],
    [cx + 46, h * 0.64, cx + 104, h * 0.48, 6],
    [cx - 46, h * 0.49, cx - 96, h * 0.32, 6],
  ];
  for (let i = 0; i < limbs.length; i++) {
    const [x0, y0, x1, y1, lw] = limbs[i];
    ctx.strokeStyle = i % 2 === 0 ? 'rgb(96,92,86)' : 'rgb(70,68,64)';
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo((x0 + x1) * 0.5 + (i % 2 === 0 ? -12 : 12), (y0 + y1) * 0.5 + 8);
    ctx.lineTo(x1, y1);
    ctx.stroke();

    ctx.strokeStyle = pickSnowColor(i / limbs.length);
    ctx.lineWidth = Math.max(4, lw * 0.65);
    ctx.beginPath();
    ctx.moveTo(x0, y0 - 6);
    ctx.lineTo((x0 + x1) * 0.5 + (i % 2 === 0 ? -12 : 12), (y0 + y1) * 0.5 + 1);
    ctx.lineTo(x1, y1 - 6);
    ctx.stroke();
  }
  return downsampleAlphaCutout(hi, outW, outH);
}

/** Snowy woody bush with cool off-white snow pillows. */
function buildSnowBushTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 42; i++) {
    const r1 = hash1D(i * 17, 5101);
    const r2 = hash1D(i * 31, 5109);
    const x = w * (0.14 + r1 * 0.72);
    const y = h * (0.42 + r2 * 0.50);
    ctx.fillStyle = r2 > 0.55 ? 'rgb(52,58,42)' : 'rgb(66,58,48)';
    ctx.beginPath();
    ctx.ellipse(x, y, 16 + r1 * 10, 10 + r2 * 8, r1 * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }
  for (let i = 0; i < 36; i++) {
    const r1 = hash1D(i * 29, 5121);
    const r2 = hash1D(i * 47, 5147);
    const x = w * (0.16 + r1 * 0.68);
    const y = h * (0.36 + r2 * 0.42);
    ctx.fillStyle = pickSnowColor(hash1D(i * 61, 5153));
    ctx.beginPath();
    ctx.ellipse(x, y, 18 + r1 * 12, 10 + r2 * 7, (r1 - 0.5) * 0.35, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Frosted dry golden-brown winter grass tuft. */
function buildFrostedGrassTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 28; i++) {
    const r1 = hash1D(i * 19, 5209);
    const r2 = hash1D(i * 37, 5227);
    const x0 = w * (0.14 + r1 * 0.72);
    const lean = (r2 - 0.5) * w * 0.48;
    const tipY = h * (0.20 + Math.abs(r2 - 0.5) * 0.62);
    ctx.fillStyle = r1 > 0.65 ? 'rgb(138,130,96)' : r1 > 0.3 ? 'rgb(108,100,72)' : 'rgb(84,82,66)';
    ctx.beginPath();
    ctx.moveTo(x0 - 8, h);
    ctx.quadraticCurveTo(x0 + lean * 0.35, h * 0.58, x0 + lean, tipY);
    ctx.quadraticCurveTo(x0 + lean * 0.35 + 7, h * 0.62, x0 + 8, h);
    ctx.closePath();
    ctx.fill();
    // Thin rime-frost tip
    if (r2 > 0.42) {
      ctx.fillStyle = pickSnowColor(r1);
      ctx.beginPath();
      ctx.ellipse(x0 + lean, tipY + 4, 6, 9, lean * 0.008, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Tall frozen winter grass stalks with frost-rimmed seed heads. */
function buildFrozenSeedHeadTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 14; i++) {
    const r1 = hash1D(i * 23, 5303);
    const r2 = hash1D(i * 41, 5323);
    const x0 = w * (0.16 + r1 * 0.68);
    const tx = x0 + (r2 - 0.5) * 34;
    const ty = h * (0.12 + r2 * 0.34);
    ctx.strokeStyle = i % 2 === 0 ? 'rgb(112,102,78)' : 'rgb(92,86,70)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(x0, h);
    ctx.quadraticCurveTo((x0 + tx) * 0.5, h * 0.54, tx, ty);
    ctx.stroke();

    // Plump frosted seed plume at stalk tip
    ctx.fillStyle = i % 3 === 0 ? 'rgb(168,158,136)' : pickSnowColor(r1);
    ctx.beginPath();
    ctx.ellipse(tx, ty + 8, 9, 16, (r2 - 0.5) * 0.4, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Hardy pale off-white alpine snow-flowers (edelweiss-like muted white-silver tufts). */
function buildHardyWhiteFlowerTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 14; i++) {
    const r1 = hash1D(i * 19, 5407);
    const r2 = hash1D(i * 37, 5413);
    const x0 = w * (0.18 + r1 * 0.64);
    const lean = (r2 - 0.5) * 32;
    ctx.strokeStyle = 'rgb(88,100,82)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(x0, h);
    ctx.lineTo(x0 + lean, h * (0.48 + r2 * 0.24));
    ctx.stroke();
  }
  // Sparse woolly off-white star blossoms
  for (let i = 0; i < 6; i++) {
    const fx = w * (0.22 + hash1D(i * 29, 5431) * 0.56);
    const fy = h * (0.36 + hash1D(i * 43, 5441) * 0.28);
    ctx.strokeStyle = 'rgb(82,92,78)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(fx, h);
    ctx.lineTo(fx, fy);
    ctx.stroke();
    ctx.fillStyle = 'rgb(198,202,206)';
    for (let p = 0; p < 7; p++) {
      const a = (p / 7) * Math.PI * 2;
      ctx.beginPath();
      ctx.ellipse(fx + Math.cos(a) * 10, fy + Math.sin(a) * 8, 9, 4.5, a, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = 'rgb(168,158,104)';
    ctx.beginPath();
    ctx.arc(fx, fy, 6, 0, Math.PI * 2);
    ctx.fill();
  }
  return downsampleAlphaCutout(hi, out, out);
}

/** Snow-capped weathered alpine boulder/stone. */
function buildSnowStoneTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  ctx.fillStyle = 'rgb(78,80,82)';
  ctx.beginPath();
  ctx.moveTo(w * 0.08, h * 0.98);
  ctx.lineTo(w * 0.14, h * 0.58);
  ctx.lineTo(w * 0.36, h * 0.34);
  ctx.lineTo(w * 0.68, h * 0.38);
  ctx.lineTo(w * 0.88, h * 0.62);
  ctx.lineTo(w * 0.92, h * 0.98);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = 'rgb(56,60,64)';
  ctx.beginPath();
  ctx.moveTo(w * 0.58, h * 0.37);
  ctx.lineTo(w * 0.88, h * 0.62);
  ctx.lineTo(w * 0.92, h * 0.98);
  ctx.lineTo(w * 0.48, h * 0.98);
  ctx.lineTo(w * 0.44, h * 0.64);
  ctx.closePath();
  ctx.fill();

  // Thick cool off-white snow cap crowning the stone
  ctx.fillStyle = 'rgb(194,200,208)';
  ctx.beginPath();
  ctx.moveTo(w * 0.16, h * 0.60);
  ctx.lineTo(w * 0.34, h * 0.32);
  ctx.lineTo(w * 0.68, h * 0.35);
  ctx.lineTo(w * 0.84, h * 0.56);
  ctx.quadraticCurveTo(w * 0.66, h * 0.50, w * 0.52, h * 0.58);
  ctx.quadraticCurveTo(w * 0.34, h * 0.48, w * 0.16, h * 0.60);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = 'rgb(154,170,190)';
  ctx.beginPath();
  ctx.ellipse(w * 0.66, h * 0.48, w * 0.14, h * 0.06, 0.25, 0, Math.PI * 2);
  ctx.fill();
  return downsampleAlphaCutout(hi, out, out);
}

/** Half-buried snow-dusted Carpathian juniper cushion shrub. */
function buildSnowJuniperTexture(): THREE.CanvasTexture {
  const out = 64;
  const { canvas: hi, ctx } = makeCanvas(out * 4, out * 4);
  const w = hi.width;
  const h = hi.height;
  for (let i = 0; i < 52; i++) {
    const rx = hash1D(i * 23, 5527);
    const ry = hash1D(i * 37, 5529);
    const spread = 1 - Math.abs(rx - 0.5) * 1.45;
    const x = w * (0.08 + rx * 0.84);
    const y = h * (0.94 - ry * (0.34 + Math.max(0, spread) * 0.24));
    ctx.fillStyle = ry > 0.46 ? pickSnowColor(rx) : 'rgb(34,50,38)';
    ctx.beginPath();
    ctx.ellipse(x, y, 16 + rx * 10, 7 + ry * 5, (rx - 0.5) * 0.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = 'rgb(184,194,204)';
  ctx.beginPath();
  ctx.ellipse(w * 0.5, h * 0.96, w * 0.42, h * 0.14, 0, Math.PI, Math.PI * 2);
  ctx.closePath();
  ctx.fill();
  return downsampleAlphaCutout(hi, out, out);
}

export function createFoliageTextures(): FoliageTextureSet {
  const coniferRaw = buildConiferTexture();
  const broadleafRaw = buildLeafCrown(128, 1701, false);
  const birchRaw = buildLeafCrown(128, 1801, true);
  const dwarfPineRaw = buildDwarfPineTexture();
  const pineRaw = buildPineTexture();
  const willowRaw = buildWillowTexture();
  const autumnBroadleafRaw = buildAutumnBroadleafTexture();
  const deadTreeRaw = buildDeadTreeTexture();

  const coniferSnowRaw = buildConiferSnowTexture();
  const broadleafBareRaw = buildBareFrostedCrown(4701, false, false);
  const birchBareRaw = buildBareFrostedCrown(4801, true, false);
  const dwarfPineSnowRaw = buildDwarfPineSnowTexture();
  const pineSnowRaw = buildPineSnowTexture();
  const willowBareRaw = buildWillowBareTexture();
  const autumnBareRaw = buildBareFrostedCrown(4751, false, true);
  const deadTreeSnowRaw = buildDeadTreeSnowTexture();

  const bush = buildBushTexture();
  const fern = buildFernTexture();
  const grassTuft = buildGrassTuftTexture();
  const tallGrass = buildTallGrassTexture();
  const wildflower = buildWildflowerTexture();
  const wildflowerCool = buildWildflowerCoolTexture();
  const dryTuft = buildDryTuftTexture();
  const stone = buildStoneTexture();
  const mushroom = buildMushroomTexture();
  const shoreReed = buildShoreReedTexture();
  const sedge = buildSedgeTexture();
  const juniper = buildJuniperTexture();
  const heather = buildHeatherTexture();
  const blueberry = buildBlueberryTexture();
  const alpineMoss = buildAlpineMossTexture();
  const lichenBoulder = buildLichenBoulderTexture();

  const snowBush = buildSnowBushTexture();
  const frostedGrass = buildFrostedGrassTexture();
  const frozenSeedHead = buildFrozenSeedHeadTexture();
  const hardyWhiteFlower = buildHardyWhiteFlowerTexture();
  const snowStone = buildSnowStoneTexture();
  const snowJuniper = buildSnowJuniperTexture();

  const coniferClumpRaw = buildClumpTexture('conifer');
  const broadleafClumpRaw = buildClumpTexture('broadleaf');
  const mixedClumpRaw = buildClumpTexture('mixed');
  const billboardAtlas = buildBillboardAtlasFromNearTextures(
    {
      [SPECIES_CONIFER]: coniferRaw,
      [SPECIES_BROADLEAF]: broadleafRaw,
      [SPECIES_BIRCH]: birchRaw,
      [SPECIES_DWARF_PINE]: dwarfPineRaw,
      [SPECIES_PINE]: pineRaw,
      [SPECIES_WILLOW]: willowRaw,
      [SPECIES_AUTUMN_BROADLEAF]: autumnBroadleafRaw,
      [SPECIES_DEAD_TREE]: deadTreeRaw,
    },
    {
      [SPECIES_CONIFER]: coniferSnowRaw,
      [SPECIES_BROADLEAF]: broadleafBareRaw,
      [SPECIES_BIRCH]: birchBareRaw,
      [SPECIES_DWARF_PINE]: dwarfPineSnowRaw,
      [SPECIES_PINE]: pineSnowRaw,
      [SPECIES_WILLOW]: willowBareRaw,
      [SPECIES_AUTUMN_BROADLEAF]: autumnBareRaw,
      [SPECIES_DEAD_TREE]: deadTreeSnowRaw,
    },
  );
  const impostorAtlas = buildImpostorAtlasTexture();

  const toMipTree = (src: THREE.CanvasTexture, mipContrastSoften: number): THREE.Texture => {
    const tex = makeMipmappedTextureFromCanvas(src.image as HTMLCanvasElement, {
      alphaTest: 0.45,
      maxLevels: 5,
      dilatePasses: 3,
      mipContrastSoften,
      repeat: false,
      isColor: true,
    });
    src.dispose();
    return tex;
  };

  const conifer = toMipTree(coniferRaw, 0.16);
  const broadleaf = toMipTree(broadleafRaw, 0.14);
  const birch = toMipTree(birchRaw, 0.14);
  const dwarfPine = toMipTree(dwarfPineRaw, 0.16);
  const pine = toMipTree(pineRaw, 0.16);
  const willow = toMipTree(willowRaw, 0.14);
  const autumnBroadleaf = toMipTree(autumnBroadleafRaw, 0.14);
  const deadTree = toMipTree(deadTreeRaw, 0.18);

  const coniferSnow = toMipTree(coniferSnowRaw, 0.22);
  const broadleafBare = toMipTree(broadleafBareRaw, 0.22);
  const birchBare = toMipTree(birchBareRaw, 0.22);
  const dwarfPineSnow = toMipTree(dwarfPineSnowRaw, 0.22);
  const pineSnow = toMipTree(pineSnowRaw, 0.22);
  const willowBare = toMipTree(willowBareRaw, 0.22);
  const autumnBare = toMipTree(autumnBareRaw, 0.22);
  const deadTreeSnow = toMipTree(deadTreeSnowRaw, 0.22);

  const coniferClump = toMipTree(coniferClumpRaw, 0.26);
  const broadleafClump = toMipTree(broadleafClumpRaw, 0.26);
  const mixedClump = toMipTree(mixedClumpRaw, 0.26);

  return {
    conifer,
    broadleaf,
    birch,
    dwarfPine,
    pine,
    willow,
    autumnBroadleaf,
    deadTree,
    coniferSnow,
    broadleafBare,
    birchBare,
    dwarfPineSnow,
    pineSnow,
    willowBare,
    autumnBare,
    deadTreeSnow,
    bush,
    fern,
    grassTuft,
    tallGrass,
    wildflower,
    wildflowerCool,
    dryTuft,
    stone,
    mushroom,
    shoreReed,
    sedge,
    juniper,
    heather,
    blueberry,
    alpineMoss,
    lichenBoulder,
    snowBush,
    frostedGrass,
    frozenSeedHead,
    hardyWhiteFlower,
    snowStone,
    snowJuniper,
    coniferClump,
    broadleafClump,
    mixedClump,
    billboardAtlas,
    impostorAtlas,
    dispose: () => {
      conifer.dispose();
      broadleaf.dispose();
      birch.dispose();
      dwarfPine.dispose();
      pine.dispose();
      willow.dispose();
      autumnBroadleaf.dispose();
      deadTree.dispose();
      coniferSnow.dispose();
      broadleafBare.dispose();
      birchBare.dispose();
      dwarfPineSnow.dispose();
      pineSnow.dispose();
      willowBare.dispose();
      autumnBare.dispose();
      deadTreeSnow.dispose();
      bush.dispose();
      fern.dispose();
      grassTuft.dispose();
      tallGrass.dispose();
      wildflower.dispose();
      wildflowerCool.dispose();
      dryTuft.dispose();
      stone.dispose();
      mushroom.dispose();
      shoreReed.dispose();
      sedge.dispose();
      juniper.dispose();
      heather.dispose();
      blueberry.dispose();
      alpineMoss.dispose();
      lichenBoulder.dispose();
      snowBush.dispose();
      frostedGrass.dispose();
      frozenSeedHead.dispose();
      hardyWhiteFlower.dispose();
      snowStone.dispose();
      snowJuniper.dispose();
      coniferClump.dispose();
      broadleafClump.dispose();
      mixedClump.dispose();
      billboardAtlas.dispose();
      impostorAtlas.dispose();
    },
  };
}
