import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { buildAdaptiveChunkGeometry } from '../terrain/chunkLodBuilder';
import { buildTerrainCurvNormalMap } from '../terrain/terrainCurvature';

function decodeByteSigned(v: number): number {
  return (v / 255) * 2 - 1;
}

describe('Terrain artifact fixes', () => {
  it('computes LOD-independent curvature with +convex ridge, -concave gully, ~0 flat plane, and valid normals', () => {
    const g = 65;
    const sizeM = 256;
    const flat = new Float32Array(g * g).fill(1000);
    const flatMap = buildTerrainCurvNormalMap(flat, g, sizeM, 64);
    expect(flatMap.size).toBe(64);
    for (let i = 0; i < flatMap.size * flatMap.size; i++) {
      const o = i * 4;
      const c = decodeByteSigned(flatMap.rgba[o]);
      const nx = decodeByteSigned(flatMap.rgba[o + 1]);
      const nz = decodeByteSigned(flatMap.rgba[o + 2]);
      expect(Math.abs(c)).toBeLessThan(0.02);
      expect(Math.abs(nx)).toBeLessThan(0.02);
      expect(Math.abs(nz)).toBeLessThan(0.02);
      expect(nx * nx + nz * nz).toBeLessThanOrEqual(1.0);
    }

    // Convex Gaussian ridge peak in center (+ curvature) and concave bowl (- curvature)
    const peak = new Float32Array(g * g);
    const bowl = new Float32Array(g * g);
    for (let z = 0; z < g; z++) {
      for (let x = 0; x < g; x++) {
        const dx = (x / (g - 1) - 0.5) * 2;
        const dz = (z / (g - 1) - 0.5) * 2;
        const h = Math.exp(-(dx * dx + dz * dz) * 14) * 80;
        peak[z * g + x] = 1000 + h;
        bowl[z * g + x] = 1000 - h;
      }
    }

    const peakMap = buildTerrainCurvNormalMap(peak, g, sizeM, 64);
    const bowlMap = buildTerrainCurvNormalMap(bowl, g, sizeM, 64);
    const center = (32 * 64 + 32) * 4;
    expect(decodeByteSigned(peakMap.rgba[center])).toBeGreaterThan(0.3);
    expect(decodeByteSigned(bowlMap.rgba[center])).toBeLessThan(-0.3);

    // Every normal stays within unit hemisphere
    for (let i = 0; i < peakMap.size * peakMap.size; i++) {
      const o = i * 4;
      const nx = decodeByteSigned(peakMap.rgba[o + 1]);
      const nz = decodeByteSigned(peakMap.rgba[o + 2]);
      expect(nx * nx + nz * nz).toBeLessThanOrEqual(1.001);
      expect(peakMap.rgba[o + 3]).toBe(255);
    }
  });

  it('produces identical vertex normals at shared chunk edges across LOD 0, LOD 1, and LOD 2', () => {
    const g = 129;
    const worldSizeM = 1024;
    const heights = new Float32Array(g * g);
    for (let z = 0; z < g; z++) {
      for (let x = 0; x < g; x++) {
        const wx = -512 + (x / (g - 1)) * worldSizeM;
        const wz = -512 + (z / (g - 1)) * worldSizeM;
        heights[z * g + x] = 1200 + Math.sin(wx * 0.015) * 40 + Math.cos(wz * 0.012) * 35;
      }
    }

    const buildEdgeNormals = (minX: number, coarseSeg: number, edgeX: number) => {
      const chunk = buildAdaptiveChunkGeometry({
        heights,
        gridSize: g,
        worldSizeM,
        minX,
        minZ: -512,
        chunkSizeM: 512,
        coarseSeg,
        fineStepM: 8,
        skirtDepthM: 12,
      });
      const map = new Map<number, [number, number, number]>();
      for (let i = 0; i < chunk.positions.length; i += 3) {
        const px = chunk.positions[i];
        const pz = chunk.positions[i + 2];
        if (Math.abs(px - edgeX) < 1e-3 && !map.has(Math.round(pz))) {
          map.set(Math.round(pz), [chunk.normals[i], chunk.normals[i + 1], chunk.normals[i + 2]]);
        }
      }
      return map;
    };

    const leftLod0 = buildEdgeNormals(-512, 64, 0);
    const rightLod1 = buildEdgeNormals(0, 32, 0);
    const rightLod2 = buildEdgeNormals(0, 16, 0);

    let compared1 = 0;
    for (const [zKey, nR] of rightLod1) {
      const nL = leftLod0.get(zKey);
      if (!nL) continue;
      compared1++;
      expect(Math.abs(nL[0] - nR[0])).toBeLessThan(1e-4);
      expect(Math.abs(nL[1] - nR[1])).toBeLessThan(1e-4);
      expect(Math.abs(nL[2] - nR[2])).toBeLessThan(1e-4);
    }
    expect(compared1).toBeGreaterThanOrEqual(30);

    let compared2 = 0;
    for (const [zKey, nR] of rightLod2) {
      const nL = leftLod0.get(zKey);
      if (!nL) continue;
      compared2++;
      expect(Math.abs(nL[0] - nR[0])).toBeLessThan(1e-4);
      expect(Math.abs(nL[1] - nR[1])).toBeLessThan(1e-4);
      expect(Math.abs(nL[2] - nR[2])).toBeLessThan(1e-4);
    }
    expect(compared2).toBeGreaterThanOrEqual(15);
  });

  it('removes screen-space curvature derivatives, hard cliff UV switches, pale flower discs, and golden haze sheet', () => {
    const biomeSrc = readFileSync(resolve('src/terrain/biomeTerrainShader.ts'), 'utf8');
    const terrainSrc = readFileSync(resolve('src/terrain/terrainShader.ts'), 'utf8');
    const gladeFxSrc = readFileSync(resolve('src/world/sunnyGladeFx.ts'), 'utf8');

    expect(biomeSrc).not.toMatch(/\bdFd[xy]\s*\(/);
    expect(biomeSrc).not.toContain('nAbs.x > nAbs.z');
    expect(biomeSrc).not.toContain('flCluster');
    expect(biomeSrc).toContain('uCurvMap');
    expect(biomeSrc).toContain('snowBottomFade');
    expect(biomeSrc).toContain('0.00390625');

    expect(terrainSrc).not.toContain('nAbs.x > nAbs.z');

    expect(gladeFxSrc).not.toContain('hazeMesh');
    expect(gladeFxSrc).not.toContain('HAZE_FRAG');
    expect(gladeFxSrc).not.toContain('HAZE_VERT');
  });
});
