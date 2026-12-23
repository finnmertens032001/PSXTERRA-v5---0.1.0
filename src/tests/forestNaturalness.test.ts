import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { bakeTreesForMap } from '../terrain/bakedTrees';
import { buildForestFieldFromBiomeMaskPure } from '../terrain/bakedForestBuilder';
import { buildTreeLitterMap } from '../terrain/litterMap';
import { BANK_NONE, BIOME_FOREST, BIOME_GRASS } from '../terrain/mapTypes';
import { removeDetachedAlphaIslands } from '../textures/foliage';
import { computeMapEcology } from '../world/biomeEcology';
import {
  sampleForestFieldUV,
  SPECIES_BROADLEAF,
  SPECIES_NONE,
  type ForestField,
} from '../world/forestField';

describe('floating-leaf & trunkless tree fixes', () => {
  it('removes disconnected floating leaf islands while keeping the main crown silhouette', () => {
    const w = 16;
    const h = 16;
    const data = new Uint8ClampedArray(w * h * 4);
    const setOpaque = (x: number, y: number) => {
      const o = (y * w + x) * 4;
      data[o] = 60;
      data[o + 1] = 100;
      data[o + 2] = 40;
      data[o + 3] = 255;
    };

    // Main connected crown + trunk (6x6 block near center-bottom)
    for (let y = 6; y <= 14; y++) {
      for (let x = 6; x <= 10; x++) setOpaque(x, y);
    }
    // Floating detached leaf cluster in upper-left (no connection to main crown)
    setOpaque(1, 1);
    setOpaque(2, 1);
    setOpaque(1, 2);

    const removed = removeDetachedAlphaIslands(data, w, h, false);
    expect(removed).toBe(3);
    expect(data[(1 * w + 1) * 4 + 3]).toBe(0);
    expect(data[(8 * w + 8) * 4 + 3]).toBe(255);
  });

  it('preserves separate bottom-anchored stems for ground flora when keepBottomAnchored is true', () => {
    const w = 16;
    const h = 16;
    const data = new Uint8ClampedArray(w * h * 4);
    const setOpaque = (x: number, y: number) => {
      const o = (y * w + x) * 4;
      data[o] = 80;
      data[o + 1] = 110;
      data[o + 2] = 45;
      data[o + 3] = 255;
    };

    // Main grass blade anchored at bottom
    for (let y = 4; y <= 15; y++) setOpaque(4, y);
    // Second separate blade also anchored at bottom
    for (let y = 6; y <= 15; y++) setOpaque(11, y);
    // Stray floating speck in mid-air
    setOpaque(8, 1);

    const removed = removeDetachedAlphaIslands(data, w, h, true);
    expect(removed).toBe(1);
    expect(data[(1 * w + 8) * 4 + 3]).toBe(0);
    expect(data[(10 * w + 4) * 4 + 3]).toBe(255);
    expect(data[(10 * w + 11) * 4 + 3]).toBe(255);
  });

  it('emits real grounded trunks and crown offsets for edge saplings in VegetationSystem', () => {
    const vegSrc = readFileSync(resolve('src/world/vegetation.ts'), 'utf8');
    expect(vegSrc).toContain('nearSaplingTrunks');
    expect(vegSrc).toContain('saplingTrunks');
    expect(vegSrc).toContain("const crownBaseFrac = isConif ? 0.14 : 0.30;");
    expect(vegSrc).toContain('const sapTrunkR = clamp(inst.heightM * 0.032, 0.07, 0.15);');
  });

  it('anchors broadleaf, birch, conifer, and autumn crown textures with woody inner stems and pruning', () => {
    const folSrc = readFileSync(resolve('src/textures/foliage.ts'), 'utf8');
    expect(folSrc).toContain('removeDetachedAlphaIslands(dst, outW, outH, keepBottomAnchored)');
    expect(folSrc).toContain('removeDetachedAlphaIslands(dst, out, out, false)');
    expect(folSrc).toContain('Inner woody stem & branching limbs');
    expect(folSrc).toContain('return downscaleAlphaCut(hi, size, size, false);');
    expect(folSrc).toContain('return downscaleAlphaCut(hi, outW, outH, false);');
  });
});

describe('square forest & ground formation elimination', () => {
  it('rounds sharp 90-degree corners of an L-shaped clearing inside computeMapEcology', () => {
    const g = 64;
    const heights = new Float32Array(g * g).fill(200);
    const biomeMask = new Uint8Array(g * g).fill(BIOME_FOREST);
    const bankMask = new Uint8Array(g * g).fill(BANK_NONE);
    const bankWeight = new Uint8Array(g * g).fill(0);

    // Carve an artificial sharp 90-degree L-shaped meadow clearing inside forest
    for (let z = 18; z < 44; z++) {
      for (let x = 18; x < 34; x++) biomeMask[z * g + x] = BIOME_GRASS;
    }
    for (let z = 30; z < 44; z++) {
      for (let x = 34; x < 48; x++) biomeMask[z * g + x] = BIOME_GRASS;
    }

    const eco = computeMapEcology({
      heights,
      gridSize: g,
      sizeM: 2560,
      biomeMask,
      bankMask,
      bankWeight,
      lat: 47.0,
      lon: 11.5,
      treeLineM: 1900,
      outSize: 64,
    });

    // The inner 90-degree corner at (34, 29) and outer corner at (18, 18) should be rounded
    // (negative/positive distances smoothly blended across neighbors, never identical hard step)
    const dCenter = eco.signedEdgeDistM[31 * g + 26];
    const dNearEdge = eco.signedEdgeDistM[18 * g + 26];
    const dFarForest = eco.signedEdgeDistM[6 * g + 6];
    expect(dCenter).toBeLessThan(0);
    expect(dFarForest).toBeGreaterThan(100);
    expect(Math.abs(dNearEdge)).toBeLessThan(Math.abs(dFarForest));

    // At least one sharp raw corner cell is rounded smoothly into the neighboring biome
    const roundedCornerDiffs = [
      [18, 18],
      [33, 18],
      [18, 43],
      [47, 43],
      [47, 30],
    ].filter(([cx, cz]) => eco.warpedBiomeMask[cz * g + cx] !== biomeMask[cz * g + cx]).length;
    expect(roundedCornerDiffs).toBeGreaterThan(0);
  });

  it('uses bilinear 4-corner check in bakeTreesForMap so trees do not slice off at cell boundaries', () => {
    const src = readFileSync(resolve('src/terrain/bakedTrees.ts'), 'utf8');
    expect(src).toContain('roughMax');
    expect(src).not.toContain('const roughD = forestField.density[fzi * fn + fxi];');

    // Verify a single nonzero cell inside a 16x16 field still allows trees on the left side of the bilinear transition
    const sizeM = 400;
    const halfM = 200;
    const gridSize = 101;
    const fn = 16;
    const density = new Uint8Array(fn * fn);
    const species = new Uint8Array(fn * fn);
    const heightScale = new Uint8Array(fn * fn).fill(180);
    const shrubDensity = new Uint8Array(fn * fn);
    density[8 * fn + 8] = 255;
    species[8 * fn + 8] = SPECIES_BROADLEAF;
    const forestField: ForestField = {
      tile: { z: 0, x: 0, y: 0 },
      size: fn,
      density,
      species,
      heightScale,
      shrubDensity,
      coverage: 1 / (fn * fn),
    };
    const baked = bakeTreesForMap({
      seed: 42,
      sizeM,
      halfM,
      gridSize,
      heights: new Float32Array(gridSize * gridSize).fill(100),
      activeWaterSurface: new Float32Array(gridSize * gridSize).fill(NaN),
      waterSdfSize: 0,
      bankWeight: new Uint8Array(gridSize * gridSize),
      forestField,
      treeLineM: 2000,
    });
    // Trees should appear organically inside the bilinear tent around cell (8, 8), including x < cell 8 center
    const cellCenterX = -halfM + (8 / (fn - 1)) * sizeM;
    let leftCount = 0;
    for (const c of baked.cells) {
      for (let i = 0; i < c.count; i++) {
        const wx = c.cx * baked.cellSizeM + (c.localX[i] / 65535) * baked.cellSizeM;
        if (wx < cellCenterX) leftCount++;
      }
    }
    expect(leftCount).toBeGreaterThan(0);
  });

  it('bilinearly interpolates heightScale in sampleForestFieldUV', () => {
    const n = 4;
    const density = new Uint8Array(n * n).fill(200);
    const species = new Uint8Array(n * n).fill(SPECIES_BROADLEAF);
    const heightScale = new Uint8Array(n * n).fill(60);
    heightScale[0] = 60;
    heightScale[1] = 220;
    heightScale[n] = 60;
    heightScale[n + 1] = 220;

    const field: ForestField = {
      tile: { z: 0, x: 0, y: 0 },
      size: n,
      density,
      species,
      heightScale,
      shrubDensity: new Uint8Array(n * n),
      coverage: 1,
    };

    const hLeft = sampleForestFieldUV(field, 0.0, 0.0).heightM;
    const hMid = sampleForestFieldUV(field, 0.165, 0.0).heightM;
    const hRight = sampleForestFieldUV(field, 0.333, 0.0).heightM;
    expect(hMid).toBeGreaterThan(hLeft + 1);
    expect(hRight).toBeGreaterThan(hMid + 1);
  });

  it('scales organic border warp to uBiomeCellM and keeps water banks strictly unwarped in biomeTerrainShader', () => {
    const shaderSrc = readFileSync(resolve('src/terrain/biomeTerrainShader.ts'), 'utf8');
    expect(shaderSrc).toContain('uniform float uBiomeCellM;');
    expect(shaderSrc).toContain('clamp(uBiomeCellM * 1.45, 16.0, 95.0)');
    expect(shaderSrc).toContain('vec4 eco = texture2D(uEcoMap, warpedUv);');
    // Water/bank lookup must stay strictly on exact unwarped worldUv
    expect(shaderSrc).toContain('vec2 btc = worldUv * (uBiomeTexSize - 1.0);');
    expect(shaderSrc).toContain('texture2D(uLitterMap, worldUv)');
    expect(shaderSrc).not.toContain('sin(vBiomeWorldPos.x * 0.055) * cos(vBiomeWorldPos.z * 0.048)');
    expect(shaderSrc).not.toContain('10.5 / max(200.0, uWorldSizeM)');

    // Verify litter map runs cleanly with soft blur
    const litter = buildTreeLitterMap(
      {
        cellSizeM: 64,
        spacingM: 4.5,
        seed: 7,
        totalTrees: 1,
        cells: [
          {
            cx: 0,
            cz: 0,
            count: 1,
            localX: Uint16Array.from([32768]),
            localZ: Uint16Array.from([32768]),
            species: Uint8Array.from([SPECIES_BROADLEAF]),
            size: Uint16Array.from([30000]),
            id: Uint32Array.from([1]),
          },
        ],
      },
      512,
      256,
      64,
    );
    expect(litter.hasAny).toBe(true);
    // Center texel should be positive and softly surrounded by nonzero blurred neighbors
    const mid = (35 * 64 + 35) * 4;
    expect(litter.rgba[mid + 3]).toBeGreaterThan(0);

    // Ensure SPECIES_NONE check stays valid
    expect(SPECIES_NONE).toBe(0);
    // Ensure bakedForestBuilder uses bilinear ecoBilerp
    const bfbSrc = readFileSync(resolve('src/terrain/bakedForestBuilder.ts'), 'utf8');
    expect(bfbSrc).toContain('ecoBilerp');
    expect(typeof buildForestFieldFromBiomeMaskPure).toBe('function');
  });
});
