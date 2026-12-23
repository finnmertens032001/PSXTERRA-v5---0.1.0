/**
 * Procedural low-resolution PS1 cloud textures (nearest-filtered, quantized
 * shade bands, dithered edges) plus tileable shadow density texture for
 * ground cloud shadows.
 */

import * as THREE from 'three';
import { hash2D } from '../../core/noise';

const BAYER4 = [
  0, 8, 2, 10,
  12, 4, 14, 6,
  3, 11, 1, 9,
  15, 7, 13, 5,
];

function tileableValueNoise(x: number, y: number, period: number, seed: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const x0 = ((xi % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y0 = ((yi % period) + period) % period;
  const y1 = (y0 + 1) % period;
  const a = hash2D(x0, y0, seed);
  const b = hash2D(x1, y0, seed);
  const c = hash2D(x0, y1, seed);
  const d = hash2D(x1, y1, seed);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

export function buildTileableCloudNoiseTex(size: number, seed: number, basePeriod: number): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let sum = 0;
      let amp = 0.5;
      let norm = 0;
      let period = basePeriod;
      for (let o = 0; o < 4; o++) {
        sum += tileableValueNoise((x / size) * period, (y / size) * period, period, seed + o * 37) * amp;
        norm += amp;
        amp *= 0.5;
        period *= 2;
      }
      const n = Math.max(0, Math.min(255, Math.round((sum / norm) * 255)));
      const i = (y * size + x) * 4;
      data[i] = n;
      data[i + 1] = n;
      data[i + 2] = n;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/** Low-res 64×64 PS1 nearest-filtered cloud puff sprite for distant impostors. */
export function buildCloudPuffImpostorTex(size = 64): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const cx = size * 0.5;
  const cy = size * 0.54;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = (x - cx) / (size * 0.46);
      const ny = (y - cy) / (size * 0.36);
      // Flat bottom bias + lumpy cauliflower silhouette
      const botBias = ny > 0.15 ? (ny - 0.15) * 1.45 : 0;
      const wobble =
        Math.sin(Math.atan2(ny, nx) * 5.0 + 0.8) * 0.12 +
        Math.cos(Math.atan2(ny, nx) * 3.0 - 0.4) * 0.10;
      const d = Math.hypot(nx, ny + botBias) + wobble;
      const edge = 1.0 - Math.max(0, Math.min(1, (d - 0.52) / 0.46));
      const b = BAYER4[(y & 3) * 4 + (x & 3)] / 16 - 0.5;
      const alpha = edge + b * 0.22 > 0.34 ? 255 : 0;

      // Vertical shading band baked into R (base dark -> crown bright)
      const h = Math.max(0, Math.min(1, 0.55 - ny * 0.65));
      const band = Math.round(Math.max(0, Math.min(1, h + b * 0.14)) * 3) / 3;
      const shade = Math.round((0.45 + band * 0.55) * 255);
      const idx = (y * size + x) * 4;
      data[idx] = shade;
      data[idx + 1] = shade;
      data[idx + 2] = shade;
      data[idx + 3] = alpha;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/** Low-res 128×128 tileable PS1 nearest-filtered wispy cirrus streak sheet. */
export function buildCirrusStreakTex(size = 128): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Stretch along diagonal wind axis for long wispy streaks
      const u = (x / size) * 4;
      const v = (y / size) * 14;
      const warp = tileableValueNoise(u, (y / size) * 4, 4, 7121) * 1.9;
      const s1 = tileableValueNoise(u + warp * 0.35, v + warp, 14, 7213);
      const s2 = tileableValueNoise(u * 2, v * 2 + warp * 0.6, 28, 7309);
      const val = Math.max(0, Math.min(1, s1 * 0.68 + s2 * 0.32));
      const b = BAYER4[(y & 3) * 4 + (x & 3)] / 16 - 0.5;
      const band = Math.round(Math.max(0, Math.min(1, val + b * 0.10)) * 4) / 4;
      const c = Math.round(band * 255);
      const i = (y * size + x) * 4;
      data[i] = c;
      data[i + 1] = c;
      data[i + 2] = c;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

/** Low-res 64×64 tileable PS1 quantized shade detail texture for 3D puff clusters. */
export function buildPuffSurfaceTex(size = 64): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n1 = tileableValueNoise((x / size) * 4, (y / size) * 4, 4, 5501);
      const n2 = tileableValueNoise((x / size) * 8, (y / size) * 8, 8, 5623);
      const b = BAYER4[(y & 3) * 4 + (x & 3)] / 16 - 0.5;
      const q = Math.round(Math.max(0, Math.min(1, n1 * 0.65 + n2 * 0.35 + b * 0.12)) * 3) / 3;
      const v = Math.round((0.82 + q * 0.18) * 255);
      const i = (y * size + x) * 4;
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}
