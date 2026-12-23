/**
 * Pure procedural ground RGBA generators shared between src/textures/ground.ts
 * and src/data/naturalize.ts. Zero Three.js or DOM dependencies.
 */

import { hash2D, tileableNoise2D } from '../core/noise';

export type GroundBiomeId = 'grass' | 'dirt' | 'mud' | 'gravel' | 'snow' | 'rock' | 'sand';

export interface GroundBiomePreset {
  baseRgb: [number, number, number];
  accentRgb: [number, number, number];
  seed: number;
  speckleChance: number;
  useStonePalette?: boolean;
}

export const GROUND_BIOME_PRESETS: Record<GroundBiomeId, GroundBiomePreset> = {
  grass: { baseRgb: [36, 48, 24], accentRgb: [68, 78, 38], seed: 11, speckleChance: 0.94 },
  dirt: { baseRgb: [58, 44, 30], accentRgb: [104, 82, 54], seed: 31, speckleChance: 0.9 },
  mud: { baseRgb: [44, 36, 26], accentRgb: [82, 68, 44], seed: 77, speckleChance: 0.92 },
  gravel: { baseRgb: [58, 56, 52], accentRgb: [116, 112, 102], seed: 103, speckleChance: 0.76, useStonePalette: true },
  snow: { baseRgb: [158, 172, 190], accentRgb: [200, 206, 212], seed: 137, speckleChance: 0.94, useStonePalette: true },
  rock: { baseRgb: [48, 48, 44], accentRgb: [104, 100, 92], seed: 163, speckleChance: 0.88, useStonePalette: true },
  sand: { baseRgb: [96, 82, 56], accentRgb: [136, 118, 82], seed: 191, speckleChance: 0.9 },
};

function sampleSnowPixel(
  x: number,
  y: number,
  size: number,
  offsetX: number,
  offsetY: number,
): [number, number, number] {
  const wx = x + offsetX;
  const wy = y + offsetY;
  const u = (wx / size);
  const v = (wy / size);

  // Soft snow-bank undulations + faint directional wind ripples (tileable)
  const macro = tileableNoise2D(u * 4, v * 4, 4, 4, 137);
  const rippleWarp = tileableNoise2D(u * 3 + 0.7, v * 3 - 0.4, 3, 3, 149) * 0.9;
  const ripple = Math.sin((v * 10 + u * 2 + rippleWarp) * Math.PI * 2) * 0.5 + 0.5;
  const med = tileableNoise2D(u * 12, v * 12, 12, 12, 163);
  const fine = hash2D((wx | 0), (wy | 0), 179);

  // Soft blue shadow recesses between ripples and hollows, crisp cool off-white crests
  const shadeT = Math.max(0, Math.min(1, macro * 0.48 + ripple * 0.34 + med * 0.18));
  let r = 148 + (202 - 148) * shadeT;
  let g = 164 + (207 - 164) * shadeT;
  let b = 186 + (212 - 186) * shadeT;

  // Pale grey grain speckles
  if (fine > 0.90) {
    const sp = (fine - 0.90) / 0.10;
    r -= sp * 14;
    g -= sp * 12;
    b -= sp * 10;
  } else if (fine < 0.08) {
    // Faint blue shadow pixel flecks
    r -= 12;
    g -= 6;
    b += 4;
  }

  // Sparse subtle glint pixels (never pure white 255)
  const glint = hash2D((wx | 0), (wy | 0), 211);
  if (glint > 0.992 && shadeT > 0.45) {
    r = 212;
    g = 214;
    b = 218;
  }

  // Tiny scattered dark pebbles & dry grass tips peeking slightly through snowpack
  const cellP = hash2D((wx | 0) >> 1, (wy | 0) >> 1, 227);
  if (cellP > 0.994 && med < 0.52) {
    if ((wx & 1) === 0 && (wy & 1) === 0) {
      // Exposed muted dark pebble
      r = 92;
      g = 94;
      b = 96;
    } else if ((wx & 1) === 1 && (wy & 1) === 0) {
      // Dry golden-brown grass tip
      r = 122;
      g = 114;
      b = 76;
    }
  }

  // Strictly cap well below pure white (255)
  return [
    Math.max(70, Math.min(212, Math.round(r))),
    Math.max(82, Math.min(214, Math.round(g))),
    Math.max(96, Math.min(218, Math.round(b))),
  ];
}

/** Samples a single pixel from a procedural ground preset (tileable over `size`). */
export function sampleGroundBiomePixel(
  biome: GroundBiomeId,
  x: number,
  y: number,
  size = 128,
  offsetX = 0,
  offsetY = 0,
): [number, number, number] {
  if (biome === 'snow') return sampleSnowPixel(x, y, size, offsetX, offsetY);
  const p = GROUND_BIOME_PRESETS[biome];
  const wx = x + offsetX;
  const wy = y + offsetY;
  const n1 = tileableNoise2D((wx / size) * 6, (wy / size) * 6, 6, 6, p.seed);
  const n2 = tileableNoise2D((wx / size) * 16, (wy / size) * 16, 16, 16, p.seed + 17);
  const mix = n1 * 0.6 + n2 * 0.4;
  const sp = hash2D((wx | 0) >> 1, (wy | 0) >> 1, p.seed + 37) > p.speckleChance ? 22 : 0;
  const r = Math.max(0, Math.min(255, p.baseRgb[0] + (p.accentRgb[0] - p.baseRgb[0]) * mix + sp));
  const g = Math.max(0, Math.min(255, p.baseRgb[1] + (p.accentRgb[1] - p.baseRgb[1]) * mix + sp));
  const b = Math.max(0, Math.min(255, p.baseRgb[2] + (p.accentRgb[2] - p.baseRgb[2]) * mix + sp));
  return [r, g, b];
}

/** Fills an RGBA buffer using the exact procedural ground formula for the given biome. */
export function fillGroundBiomeBuffer(
  d: Uint8ClampedArray,
  size: number,
  biome: GroundBiomeId,
  offsetX = 0,
  offsetY = 0,
): void {
  if (biome === 'snow') {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const idx = (y * size + x) * 4;
        const [r, g, b] = sampleSnowPixel(x, y, size, offsetX, offsetY);
        d[idx] = r;
        d[idx + 1] = g;
        d[idx + 2] = b;
        d[idx + 3] = 255;
      }
    }
    return;
  }
  const p = GROUND_BIOME_PRESETS[biome];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const wx = x + offsetX;
      const wy = y + offsetY;
      const n1 = tileableNoise2D((wx / size) * 6, (wy / size) * 6, 6, 6, p.seed);
      const n2 = tileableNoise2D((wx / size) * 16, (wy / size) * 16, 16, 16, p.seed + 17);
      const mix = n1 * 0.6 + n2 * 0.4;
      const sp = hash2D((wx | 0) >> 1, (wy | 0) >> 1, p.seed + 37) > p.speckleChance ? 22 : 0;
      d[idx] = Math.max(0, Math.min(255, p.baseRgb[0] + (p.accentRgb[0] - p.baseRgb[0]) * mix + sp));
      d[idx + 1] = Math.max(0, Math.min(255, p.baseRgb[1] + (p.accentRgb[1] - p.baseRgb[1]) * mix + sp));
      d[idx + 2] = Math.max(0, Math.min(255, p.baseRgb[2] + (p.accentRgb[2] - p.baseRgb[2]) * mix + sp));
      d[idx + 3] = 255;
    }
  }
}
