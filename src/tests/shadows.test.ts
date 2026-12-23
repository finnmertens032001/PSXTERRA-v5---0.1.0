import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { CelestialState } from '../world/celestial';
import {
  buildFullFarShadowMask,
  FarShadowMaskUpdater,
  type FarShadowSourceData,
} from '../world/farShadowMask';
import {
  computeActiveShadowLight,
  computeShadowFocusPoint,
  computeTexelSnappedOrigin,
  resolveShadowConfig,
  resolveShadowLevelCoverage,
  SHADOW_MIN_ENABLED_RADIUS_M,
} from '../world/shadowSystem';
import { createDefaultOptions, loadOptions, saveOptions } from '../storage/optionsStore';

function makeCelestial(overrides: Partial<CelestialState>): CelestialState {
  return {
    sunDir: { x: 0.5, y: 0.7, z: 0.5 },
    sunElevationDeg: 45,
    sunAzimuthDeg: 180,
    moonDir: { x: -0.4, y: -0.7, z: -0.5 },
    moonPhase: 0.5,
    nightFactor: 0,
    lampFactor: 0,
    ...overrides,
  };
}

describe('Shadow Quality presets and coverage', () => {
  it('guarantees non-zero coverage for every metre up to chosen radius (1 km / 1.5 km / 2 km)', () => {
    for (const quality of ['low', 'medium', 'high'] as const) {
      const cfg = resolveShadowConfig(quality);
      expect(cfg.enabled).toBe(true);
      expect(cfg.maxRadiusM).toBeGreaterThanOrEqual(SHADOW_MIN_ENABLED_RADIUS_M);

      for (let d = 0; d < cfg.maxRadiusM; d += 10) {
        const cov = resolveShadowLevelCoverage(d, cfg.maxRadiusM);
        expect(cov.totalCoverage).toBeGreaterThan(0);
        expect(cov.nearWeight).toBeGreaterThanOrEqual(0);
        expect(cov.midWeight).toBeGreaterThanOrEqual(0);
        expect(cov.farWeight).toBeGreaterThanOrEqual(0);
        // Normalized weights sum tightly to distanceFade (zero gap, zero double-darkening)
        expect(Math.abs(cov.totalCoverage - cov.distanceFade)).toBeLessThan(1e-6);
      }

      // Overlap regions blend smoothly without sharp step cutoffs
      const nearOverlap = resolveShadowLevelCoverage(80, cfg.maxRadiusM);
      expect(nearOverlap.nearWeight).toBeGreaterThan(0.2);
      expect(nearOverlap.midWeight).toBeGreaterThan(0.2);

      const midOverlap = resolveShadowLevelCoverage(300, cfg.maxRadiusM);
      expect(midOverlap.midWeight).toBeGreaterThan(0.2);
      expect(midOverlap.farWeight).toBeGreaterThan(0.2);

      // Soft tail fade ends cleanly at zero beyond maxRadiusM
      const beyond = resolveShadowLevelCoverage(cfg.maxRadiusM, cfg.maxRadiusM);
      expect(beyond.totalCoverage).toBe(0);
      expect(beyond.distanceFade).toBe(0);
    }
  });

  it('never drops Auto shadow radius below 1 km while shadows are on', () => {
    expect(resolveShadowConfig('off').enabled).toBe(false);
    expect(resolveShadowConfig('off').maxRadiusM).toBe(0);
    expect(resolveShadowConfig('low').maxRadiusM).toBe(1000);
    expect(resolveShadowConfig('medium').maxRadiusM).toBe(1500);
    expect(resolveShadowConfig('high').maxRadiusM).toBe(2000);

    for (const tier of [0, 1, 2] as const) {
      const cfg = resolveShadowConfig('auto', tier);
      expect(cfg.enabled).toBe(true);
      expect(cfg.maxRadiusM).toBeGreaterThanOrEqual(SHADOW_MIN_ENABLED_RADIUS_M);
    }
  });
});

describe('Sun and Moon shadow transitions', () => {
  it('casts crisp daytime sun shadows and fainter bluish moon shadows at night', () => {
    const day = computeActiveShadowLight(
      makeCelestial({ sunElevationDeg: 40, sunDir: { x: 0.4, y: 0.64, z: 0.65 }, moonDir: { x: 0, y: -1, z: 0 } }),
      0.1,
      1.0,
    );
    expect(day.source).toBe('sun');
    expect(day.strength).toBeGreaterThan(0.35);
    expect(day.strength).toBeLessThanOrEqual(0.62);
    // Never pure black
    expect(day.tintR).toBeGreaterThan(0.15);
    expect(day.tintG).toBeGreaterThan(0.15);
    expect(day.tintB).toBeGreaterThan(0.15);

    const fullMoon = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: -22,
        sunDir: { x: 0, y: -0.37, z: -0.92 },
        moonDir: { x: -0.45, y: 0.72, z: 0.53 },
        moonPhase: 0.5, // full moon
        nightFactor: 1,
      }),
      0.0,
      1.0,
    );
    expect(fullMoon.source).toBe('moon');
    expect(fullMoon.strength).toBeGreaterThan(0.15);
    expect(fullMoon.strength).toBeLessThan(day.strength);
    // Moon shadows are distinctly bluish
    expect(fullMoon.tintB).toBeGreaterThan(fullMoon.tintR + 0.15);
    expect(fullMoon.moonIllum).toBeCloseTo(1, 3);
  });

  it('scales moon shadows by moon phase and cloud cover and hides when moon is down', () => {
    const halfMoonClear = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: -25,
        moonDir: { x: 0.3, y: 0.8, z: 0.5 },
        moonPhase: 0.25, // quarter moon
      }),
      0.0,
    );
    const fullMoonClear = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: -25,
        moonDir: { x: 0.3, y: 0.8, z: 0.5 },
        moonPhase: 0.5,
      }),
      0.0,
    );
    const fullMoonCloudy = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: -25,
        moonDir: { x: 0.3, y: 0.8, z: 0.5 },
        moonPhase: 0.5,
      }),
      0.95,
    );
    const newMoon = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: -25,
        moonDir: { x: 0.3, y: 0.8, z: 0.5 },
        moonPhase: 0.0,
      }),
      0.0,
    );
    const moonDown = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: -25,
        moonDir: { x: 0.3, y: -0.2, z: 0.5 },
        moonPhase: 0.5,
      }),
      0.0,
    );

    expect(fullMoonClear.strength).toBeGreaterThan(halfMoonClear.strength);
    expect(fullMoonClear.strength).toBeGreaterThan(fullMoonCloudy.strength);
    expect(newMoon.strength).toBe(0);
    expect(moonDown.strength).toBe(0);
    expect(moonDown.source).toBe('none');
  });

  it('fades smoothly to zero at twilight so shadow direction never jumps', () => {
    const twilight = computeActiveShadowLight(
      makeCelestial({
        sunElevationDeg: 0.5,
        sunDir: { x: 0.99, y: 0.01, z: 0 },
        moonDir: { x: -0.99, y: 0.01, z: 0 },
        moonPhase: 0.5,
      }),
      0.0,
    );
    expect(twilight.strength).toBe(0);
    expect(twilight.source).toBe('none');
  });
});

describe('Texel snapping and flying focus point', () => {
  it('snaps coordinates cleanly to texel multiples', () => {
    const snap = computeTexelSnappedOrigin(123.45, 17.89, -456.78, 96, 1024);
    expect(snap.texelM).toBeCloseTo((96 * 2) / 1024, 6);
    expect(Math.abs((snap.x / snap.texelM) - Math.round(snap.x / snap.texelM))).toBeLessThan(1e-6);
    expect(Math.abs((snap.y / snap.texelM) - Math.round(snap.y / snap.texelM))).toBeLessThan(1e-6);
    expect(Math.abs((snap.z / snap.texelM) - Math.round(snap.z / snap.texelM))).toBeLessThan(1e-6);
  });

  it('keeps shadow focus anchored on the ground below when flying high', () => {
    const focus = computeShadowFocusPoint(100, 320, 200, 1, 0, 50, 92);
    expect(focus.y).toBe(50);
    expect(focus.x).toBeGreaterThan(100);
    expect(focus.x - 100).toBeLessThanOrEqual(92 * 0.72 + 1e-4);
  });
});

describe('Far terrain + forest shadow mask', () => {
  function makeRidgeSource(): FarShadowSourceData {
    const size = 64;
    const heights = new Float32Array(size * size);
    const canopyGrid = new Float32Array(size * size);
    for (let z = 0; z < size; z++) {
      for (let x = 0; x < size; x++) {
        // Steep ridge along x = 28..35 running N-S
        const dx = Math.abs(x - 32);
        heights[z * size + x] = dx < 4 ? 140 : 10;
        // Dense tall forest patch on the east side near x=48..54
        if (x >= 48 && x <= 54 && z >= 20 && z <= 44) {
          canopyGrid[z * size + x] = 28;
        }
      }
    }
    return { sizeM: 1000, halfM: 500, gridSize: size, heights, canopyGrid, canopyGridSize: size };
  }

  it('casts terrain ridge and forest canopy shadows along the active light direction', () => {
    const src = makeRidgeSource();
    // Light shining from the west (-X) should shadow the east side (+X) of the ridge
    const mask = buildFullFarShadowMask(src, 64, -0.85, 0.52, 0);
    expect(mask.length).toBe(64 * 64);
    for (let i = 0; i < mask.length; i++) {
      expect(Number.isFinite(mask[i])).toBe(true);
      expect(mask[i]).toBeGreaterThanOrEqual(0);
      expect(mask[i]).toBeLessThanOrEqual(255);
    }
    // West flat plain (x=10) is sunlit; east lee of ridge (x=39) is shadowed
    const sunlit = mask[32 * 64 + 10];
    const leeShadow = mask[32 * 64 + 39];
    expect(sunlit).toBe(255);
    expect(leeShadow).toBeLessThan(120);
  });

  it('updates incrementally via double-buffer swap when the light direction moves', () => {
    const updater = new FarShadowMaskUpdater(64);
    updater.setSource(makeRidgeSource());
    expect(updater.step(-0.85, 0.52, 0, 16, 4)).toBe(true);
    expect(updater.ready).toBe(true);

    // Move light to east (+X) and confirm gradual row-sliced swap finishes on step 4
    expect(updater.step(0.85, 0.52, 0, 16, 4)).toBe(false);
    expect(updater.step(0.85, 0.52, 0, 16, 4)).toBe(false);
    expect(updater.step(0.85, 0.52, 0, 16, 4)).toBe(false);
    expect(updater.step(0.85, 0.52, 0, 16, 4)).toBe(true);

    // After flipping light to the east, the west side of the ridge (x=25) is now shadowed
    expect(updater.pixels[32 * 64 + 25]).toBeLessThan(120);
    expect(updater.pixels[32 * 64 + 58]).toBe(255);
  });
});

describe('Shadow Quality options storage and shader wiring', () => {
  it('migrates legacy blob/real values and preserves all 5 Shadow Quality choices', () => {
    const store: Record<string, string> = {};
    const prevStorage = globalThis.localStorage;
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (k: string) => store[k] ?? null,
        setItem: (k: string, v: string) => { store[k] = v; },
        removeItem: (k: string) => { delete store[k]; },
      },
    });
    try {
      const legacyBlob = createDefaultOptions() as unknown as { graphics: { shadows: string } };
      legacyBlob.graphics.shadows = 'blob';
      store['rtw_psx_options_v3'] = JSON.stringify(legacyBlob);
      expect(loadOptions().graphics.shadows).toBe('medium');

      legacyBlob.graphics.shadows = 'real';
      store['rtw_psx_options_v3'] = JSON.stringify(legacyBlob);
      expect(loadOptions().graphics.shadows).toBe('high');

      for (const opt of ['off', 'low', 'medium', 'high', 'auto'] as const) {
        const next = createDefaultOptions();
        next.graphics.shadows = opt;
        saveOptions(next);
        expect(loadOptions().graphics.shadows).toBe(opt);
      }
    } finally {
      Object.defineProperty(globalThis, 'localStorage', {
        configurable: true,
        value: prevStorage,
      });
    }
  });

  it('wires animated depth materials for all 8 tree species, terrain/water receivers, and Shadow Quality UI', () => {
    const bakedSrc = readFileSync(resolve('src/world/bakedTreeRenderer.ts'), 'utf8');
    expect(bakedSrc).toContain('makeAnimatedDepthMat');
    expect(bakedSrc).toContain('this.t1DeadTrees.mesh.castShadow = cast;');
    expect(bakedSrc).toContain('uWindTime');
    expect(bakedSrc).toContain('deadDepth');

    const vegSrc = readFileSync(resolve('src/world/vegetation.ts'), 'utf8');
    expect(vegSrc).toContain('makeAnimatedDepthMat');
    expect(vegSrc).toContain('this.nearDeadTrees.mesh.castShadow = cast;');
    expect(vegSrc).toContain('this.deadTreeDepth');

    const hfSrc = readFileSync(resolve('src/terrain/heightfieldWorld.ts'), 'utf8');
    expect(hfSrc).toContain('mesh.castShadow = true;');
    expect(hfSrc).toContain('evalDistantShadowLit');
    expect(hfSrc).toContain('this.seaMesh.receiveShadow = true;');

    const terrainSrc = readFileSync(resolve('src/terrain/biomeTerrainShader.ts'), 'utf8');
    expect(terrainSrc).toContain('evalDistantShadowLit');
    expect(terrainSrc).toContain('SHADOW_RECEIVER_UNIFORMS_GLSL');

    const outerSrc = readFileSync(resolve('src/terrain/outerLandscapeRenderer.ts'), 'utf8');
    expect(outerSrc).toContain('mesh.receiveShadow = true;');
    expect(outerSrc).toContain('evalDistantShadowLit');

    const lightPoolSrc = readFileSync(resolve('src/world/lightPool.ts'), 'utf8');
    expect(lightPoolSrc).toContain('dummyShadowTex');
    expect(lightPoolSrc).toContain('snapInLightSpace');

    const optionsSrc = readFileSync(resolve('src/ui/optionsPanel.ts'), 'utf8');
    expect(optionsSrc).toContain("'Shadow Quality'");
    expect(optionsSrc).toContain("'auto'");
  });

  it('keeps biome terrain fragment shader sampler2D count <= 14 to fit WebGL MAX_TEXTURE_IMAGE_UNITS(16) with shadow maps', () => {
    const terrainSrc = readFileSync(resolve('src/terrain/biomeTerrainShader.ts'), 'utf8');
    const shadowShaderSrc = readFileSync(resolve('src/world/shadowShaders.ts'), 'utf8');
    const terrainSamplers = terrainSrc.match(/uniform\s+sampler2D\s+\w+\s*;/g) ?? [];
    const shadowSamplers = shadowShaderSrc.match(/uniform\s+sampler2D\s+\w+\s*;/g) ?? [];
    const totalCustomSamplers = terrainSamplers.length + shadowSamplers.length;
    expect(terrainSrc).toContain('uMainGroundAtlas');
    expect(totalCustomSamplers).toBeLessThanOrEqual(14);
  });
});
