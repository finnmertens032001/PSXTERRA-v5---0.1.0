import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  isProminentFarClump,
  selectForestDistanceLevel,
  TREE_CANOPY_END_M,
  TREE_CLUMP_SPARSE_START_M,
  TREE_HYSTERESIS_M,
  TREE_TIER_BILLBOARD_END_M,
  TREE_TIER_NEAR_END_M,
} from '../terrain/bakedTrees';
import {
  generateAlphaPreservingMipChain,
  measureAlphaCoverage,
} from '../textures/mipmaps';

const readSrc = (relPath: string) => readFileSync(resolve(process.cwd(), relPath), 'utf8');

describe('distant forest distance level selection', () => {
  it('selects detailed, impostor, clump, and canopy across canonical ranges', () => {
    expect(selectForestDistanceLevel(0)).toBe('detailed');
    expect(selectForestDistanceLevel(100)).toBe('detailed');
    expect(selectForestDistanceLevel(TREE_TIER_NEAR_END_M)).toBe('detailed');

    expect(selectForestDistanceLevel(TREE_TIER_NEAR_END_M + 1)).toBe('impostor');
    expect(selectForestDistanceLevel(320)).toBe('impostor');
    expect(selectForestDistanceLevel(TREE_TIER_BILLBOARD_END_M)).toBe('impostor');

    expect(selectForestDistanceLevel(TREE_TIER_BILLBOARD_END_M + 1)).toBe('clump');
    expect(selectForestDistanceLevel(TREE_CLUMP_SPARSE_START_M)).toBe('clump');
    expect(selectForestDistanceLevel(TREE_CANOPY_END_M)).toBe('clump');

    expect(selectForestDistanceLevel(TREE_CANOPY_END_M + 1)).toBe('canopy');
    expect(selectForestDistanceLevel(TREE_CANOPY_END_M + 400)).toBe('canopy');
  });

  it('applies hysteresis at every distance boundary so walking never flickers', () => {
    const h = TREE_HYSTERESIS_M;

    // 150 m boundary
    expect(selectForestDistanceLevel(TREE_TIER_NEAR_END_M + h - 1, 'detailed')).toBe('detailed');
    expect(selectForestDistanceLevel(TREE_TIER_NEAR_END_M + h + 1, 'detailed')).toBe('impostor');
    expect(selectForestDistanceLevel(TREE_TIER_NEAR_END_M - h + 1, 'impostor')).toBe('impostor');
    expect(selectForestDistanceLevel(TREE_TIER_NEAR_END_M - h - 1, 'impostor')).toBe('detailed');

    // 500 m boundary
    expect(selectForestDistanceLevel(TREE_TIER_BILLBOARD_END_M + h - 1, 'impostor')).toBe('impostor');
    expect(selectForestDistanceLevel(TREE_TIER_BILLBOARD_END_M + h + 1, 'impostor')).toBe('clump');
    expect(selectForestDistanceLevel(TREE_TIER_BILLBOARD_END_M - h + 1, 'clump')).toBe('clump');
    expect(selectForestDistanceLevel(TREE_TIER_BILLBOARD_END_M - h - 1, 'clump')).toBe('impostor');

    // 1150 m boundary
    expect(selectForestDistanceLevel(TREE_CANOPY_END_M + h - 1, 'clump')).toBe('clump');
    expect(selectForestDistanceLevel(TREE_CANOPY_END_M + h + 1, 'clump')).toBe('canopy');
    expect(selectForestDistanceLevel(TREE_CANOPY_END_M - h + 1, 'canopy')).toBe('canopy');
    expect(selectForestDistanceLevel(TREE_CANOPY_END_M - h - 1, 'canopy')).toBe('clump');
  });

  it('supports custom transition distances and clamps negative distances safely', () => {
    const params = { nearEndM: 120, billboardEndM: 400, clumpStartM: 520, canopyEndM: 900, hysteresisM: 10 };
    expect(selectForestDistanceLevel(-25, undefined, params)).toBe('detailed');
    expect(selectForestDistanceLevel(125, 'detailed', params)).toBe('detailed');
    expect(selectForestDistanceLevel(131, 'detailed', params)).toBe('impostor');
    expect(selectForestDistanceLevel(895, 'canopy', params)).toBe('canopy');
    expect(selectForestDistanceLevel(889, 'canopy', params)).toBe('clump');
    expect(selectForestDistanceLevel(905, 'clump', params)).toBe('clump');
    expect(selectForestDistanceLevel(911, 'clump', params)).toBe('canopy');
  });

  it('keeps only deterministic prominent taller clumps for the far sparse ring', () => {
    expect(isProminentFarClump(0.99, 10, 5)).toBe(false);
    expect(isProminentFarClump(0.99, 20, 2)).toBe(false);
    expect(isProminentFarClump(0.10, 14, 3)).toBe(false);
    expect(isProminentFarClump(0.95, 22, 8)).toBe(true);
    expect(isProminentFarClump(0.80, 26, 10)).toBe(true);

    // Overall kept share sits around sparse horizon clump target so mountains stay forested
    let kept = 0;
    const total = 1000;
    for (let i = 0; i < total; i++) {
      const seed = (i + 0.5) / total;
      if (isProminentFarClump(seed, 18, 5)) kept++;
    }
    const frac = kept / total;
    expect(frac).toBeGreaterThan(0.45);
    expect(frac).toBeLessThan(0.68);
  });
});

describe('alpha-preserving mipmap generation and atlas isolation', () => {
  it('generates cell-aligned mip levels and preserves cutout coverage across levels', () => {
    const w = 64;
    const h = 32;
    const cw = 32;
    const ch = 32;
    const rgba = new Uint8ClampedArray(w * h * 4);

    // Draw snowy clustered foliage sprite in cell 0 and solid summer green sprite in cell 1
    for (let y = 2; y < 30; y++) {
      for (let x = 4; x < 28; x++) {
        const idx = (y * w + x) * 4;
        const dx = (x - 16) / 11;
        const dy = (y - 16) / 13;
        const dist = dx * dx + dy * dy;
        const bough = Math.sin(x * 0.9 + y * 0.5) * Math.cos(y * 0.7 - x * 0.3);
        const leaf = dist < 0.95 && (dist < 0.52 || bough > -0.15);
        if (!leaf) continue;
        const snow = y < 14;
        rgba[idx] = snow ? 190 : 34;
        rgba[idx + 1] = snow ? 202 : 58;
        rgba[idx + 2] = snow ? 214 : 44;
        rgba[idx + 3] = 255;
      }
      for (let x = 36; x < 60; x++) {
        const idx = (y * w + x) * 4;
        rgba[idx] = 60;
        rgba[idx + 1] = 140;
        rgba[idx + 2] = 48;
        rgba[idx + 3] = 255;
      }
    }

    const levels = generateAlphaPreservingMipChain(rgba, w, h, {
      alphaTest: 0.45,
      cellWidth: cw,
      cellHeight: ch,
      maxLevels: 4,
      dilatePasses: 2,
      mipContrastSoften: 0.25,
    });

    expect(levels.length).toBe(4);
    expect(levels[1].width).toBe(32);
    expect(levels[1].height).toBe(16);
    expect(levels[2].width).toBe(16);
    expect(levels[2].height).toBe(8);
    expect(levels[3].width).toBe(8);
    expect(levels[3].height).toBe(4);

    const thr = Math.round(0.45 * 255);
    const baseCov = measureAlphaCoverage(levels[0].data, w, 0, 0, cw, ch, thr);
    const mip1Cov = measureAlphaCoverage(levels[1].data, levels[1].width, 0, 0, cw / 2, ch / 2, thr);
    const mip2Cov = measureAlphaCoverage(levels[2].data, levels[2].width, 0, 0, cw / 4, ch / 4, thr);

    expect(baseCov).toBeGreaterThan(0.3);
    expect(Math.abs(mip1Cov - baseCov)).toBeLessThan(0.16);
    expect(Math.abs(mip2Cov - baseCov)).toBeLessThan(0.22);
  });

  it('prevents cross-cell RGB bleed and softens dark/white contrast on coarser mips', () => {
    const w = 32;
    const h = 16;
    const cw = 16;
    const ch = 16;
    const rgba = new Uint8ClampedArray(w * h * 4);

    // Left cell: pure white / dark checkerboard touching the cell seam at x=15
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < 16; x++) {
        const idx = (y * w + x) * 4;
        const bright = ((x + y) & 1) === 0;
        rgba[idx] = bright ? 240 : 20;
        rgba[idx + 1] = bright ? 240 : 20;
        rgba[idx + 2] = bright ? 240 : 20;
        rgba[idx + 3] = 255;
      }
      // Right cell: pure green touching the cell seam at x=16
      for (let x = 16; x < 32; x++) {
        const idx = (y * w + x) * 4;
        rgba[idx] = 20;
        rgba[idx + 1] = 200;
        rgba[idx + 2] = 40;
        rgba[idx + 3] = 255;
      }
    }

    const levels = generateAlphaPreservingMipChain(rgba, w, h, {
      opaque: false,
      cellWidth: cw,
      cellHeight: ch,
      maxLevels: 3,
      dilatePasses: 2,
      mipContrastSoften: 0.25,
    });

    // At mip 2 (8x4), right cell (x=4..7) must stay strictly pure green with zero white/grey bleed from left cell
    const mip2 = levels[2];
    for (let y = 0; y < mip2.height; y++) {
      for (let x = 4; x < 8; x++) {
        const o = (y * mip2.width + x) * 4;
        expect(mip2.data[o]).toBe(20);
        expect(mip2.data[o + 1]).toBe(200);
        expect(mip2.data[o + 2]).toBe(40);
      }
    }

    // Contrast in left cell softens dramatically toward mid-grey on coarser mip
    let minL = 255;
    let maxL = 0;
    for (let y = 0; y < mip2.height; y++) {
      for (let x = 0; x < 4; x++) {
        const o = (y * mip2.width + x) * 4;
        minL = Math.min(minL, mip2.data[o]);
        maxL = Math.max(maxL, mip2.data[o]);
      }
    }
    expect(maxL - minL).toBeLessThan(80);
  });

  it('flips RGBA rows cleanly when flipY is enabled for DataTexture matching', () => {
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255,
      0, 255, 0, 255,
    ]);
    const levels = generateAlphaPreservingMipChain(rgba, 1, 2, {
      opaque: true,
      maxLevels: 1,
      flipY: true,
    });
    expect(levels[0].data[0]).toBe(0);
    expect(levels[0].data[1]).toBe(255);
    expect(levels[0].data[4]).toBe(255);
    expect(levels[0].data[5]).toBe(0);
  });
});

describe('distant forest shader & texture pipeline wiring', () => {
  it('enables NearestMipmapLinear minification with Nearest magnification on foliage and terrain textures', () => {
    const texUtils = readSrc('src/textures/texUtils.ts');
    const bark = readSrc('src/textures/bark.ts');
    const cliff = readSrc('src/textures/cliff.ts');
    const ground = readSrc('src/textures/ground.ts');

    for (const src of [texUtils, bark, cliff, ground]) {
      expect(src).toContain('NearestMipmapLinearFilter');
      expect(src).toContain('NearestFilter');
    }
  });

  it('uses stable world-position dithering, removes ridgeKeep, and keeps far mountain clumps visible without double-fog washout', () => {
    const baked = readSrc('src/world/bakedTreeRenderer.ts');
    const outer = readSrc('src/terrain/outerLandscapeRenderer.ts');

    expect(baked).toContain('worldDitherThreshold(');
    expect(baked).not.toContain('gl_FragCoord.xy');
    expect(baked).not.toContain('ridgeKeep');
    expect(baked).toContain('vImpEnd = isProminent ? uViewEnd : denseEnd;');
    expect(baked).not.toContain('fogColor * 0.82');

    expect(outer).toContain('worldDitherThresholdOuter(');
    expect(outer).not.toContain('gl_FragCoord.xy');
    expect(outer).not.toContain('ridgeKeep');
    expect(outer).toContain('vImpEnd = uViewEnd;');
    expect(outer).not.toContain('fogColor * 0.82');
  });

  it('fades distant snow micro-noise and sparkles in biomeTerrainShader while keeping linear forest tones and artifact fixes', () => {
    const terrain = readSrc('src/terrain/biomeTerrainShader.ts');
    expect(terrain).toContain('snowFineFade');
    expect(terrain).toContain('glintFade');
    expect(terrain).toContain('snowSmoothDist');
    expect(terrain).toContain('snowBottomFade');
    expect(terrain).toContain('uCurvMap');
    expect(terrain).not.toContain('vec3(0.35, 0.41, 0.47)');
    expect(terrain).not.toContain('vec3(0.36, 0.42, 0.48)');
  });
});
