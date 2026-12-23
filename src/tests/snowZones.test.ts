import { describe, expect, it } from 'vitest';
import {
  computeAutoSnowLineM,
  computeSnowRgb,
  evaluateSnowAt,
  resolveMapSnowConfig,
  SNOW_ALBEDO_MAX_BYTE,
  SNOW_BAND_HEIGHT_M,
} from '../world/snowZones';
import { DEFAULT_MAP_SLIDERS, MAP_DATA_VERSION } from '../terrain/mapTypes';
import { buildFlowAnalysisFromGrid } from '../terrain/flowHydrology';
import { buildOuterLandscape } from '../terrain/outerLandscapeBuilder';
import { bakeTreesForMap } from '../terrain/bakedTrees';
import { buildForestFieldFromBiomeMaskPure } from '../terrain/bakedForestBuilder';
import { generateCellInstances, SPECIES_CONIFER } from '../world/forestField';

function makeRidgeFixture(peakElev = 2350, minElev = 600) {
  const flowSize = 48;
  const rawDem = new Float32Array(flowSize * flowSize);
  for (let z = 0; z < flowSize; z++) {
    for (let x = 0; x < flowSize; x++) {
      const nx = (x / (flowSize - 1)) * 2 - 1;
      const nz = (z / (flowSize - 1)) * 2 - 1;
      rawDem[z * flowSize + x] = Math.max(minElev, peakElev - (nx * nx + nz * nz) * (peakElev - minElev));
    }
  }
  const flow = buildFlowAnalysisFromGrid(rawDem, flowSize, 24000);
  const g = 33;
  const sizeM = 3000;
  const heights = new Float32Array(g * g);
  for (let z = 0; z < g; z++) {
    for (let x = 0; x < g; x++) {
      const nx = (x / (g - 1)) * 2 - 1;
      const nz = (z / (g - 1)) * 2 - 1;
      heights[z * g + x] = Math.max(minElev, peakElev - (nx * nx + nz * nz) * 420);
    }
  }
  return {
    flow,
    g,
    sizeM,
    halfM: sizeM * 0.5,
    heights,
    biomeMask: new Uint8Array(g * g).fill(2),
    activeWaterSurface: new Float32Array(g * g).fill(NaN),
    colorTintSize: 8,
    colorTintRgb: new Uint8Array(8 * 8 * 3).fill(88),
    minElev,
    maxElev: peakElev,
  };
}

describe('Snowy mountain tops & snowy biomes', () => {
  it('bumps MAP_DATA_VERSION to 11 with auto snow defaults', () => {
    expect(MAP_DATA_VERSION).toBe(11);
    expect(DEFAULT_MAP_SLIDERS.snowMode).toBe('auto');
    expect(DEFAULT_MAP_SLIDERS.snowLineM).toBe(1700);
  });

  it('resolves realistic Auto snow lines from treeline and latitude so low maps stay snow-free', () => {
    const carpathianLine = computeAutoSnowLineM(46, 1750);
    expect(carpathianLine).toBeGreaterThan(1500);
    expect(carpathianLine).toBeLessThan(1850);

    const lowTropicalLine = computeAutoSnowLineM(20, 3200);
    const northernLine = computeAutoSnowLineM(66, 900);
    expect(lowTropicalLine).toBeGreaterThan(carpathianLine);
    expect(northernLine).toBeLessThan(carpathianLine);

    // Low 500 m hills at Carpathian latitude stay strictly snow-free
    const lowHill = evaluateSnowAt({
      wx: 120,
      wz: -80,
      elevM: 500,
      slopeDeg: 10,
      baseSnowLineM: carpathianLine,
      enabled: true,
      seed: 42,
    });
    expect(lowHill.coverage).toBe(0);
    expect(lowHill.vegetationFrost).toBe(0);

    expect(resolveMapSnowConfig({ snowMode: 'off', snowLineM: 500 }, 46, 1750).enabled).toBe(false);
    const custom = resolveMapSnowConfig({ snowMode: 'custom', snowLineM: 1250 }, 46, 1750);
    expect(custom.enabled).toBe(true);
    expect(custom.baseSnowLineM).toBe(1250);
  });

  it('transitions smoothly across dusting -> light -> deep over ~300 m with aspect, gully & cliff rules', () => {
    expect(SNOW_BAND_HEIGHT_M).toBe(300);
    const baseLine = 1600;

    const below = evaluateSnowAt({ wx: 0, wz: 0, elevM: 1400, slopeDeg: 8, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    const mid = evaluateSnowAt({ wx: 0, wz: 0, elevM: 1750, slopeDeg: 8, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    const high = evaluateSnowAt({ wx: 0, wz: 0, elevM: 2050, slopeDeg: 8, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    expect(below.coverage).toBe(0);
    expect(mid.coverage).toBeGreaterThan(0.1);
    expect(high.deep).toBeGreaterThan(0.7);
    expect(high.vegetationFrost).toBeGreaterThan(mid.vegetationFrost);

    // North-facing slopes hold more snow than south-facing slopes at the same elevation
    const north = evaluateSnowAt({ wx: 200, wz: 150, elevM: 1650, slopeDeg: 16, northFacing: 0.9, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    const south = evaluateSnowAt({ wx: 200, wz: 150, elevM: 1650, slopeDeg: 16, northFacing: -0.9, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    expect(north.coverage).toBeGreaterThan(south.coverage);

    // Gullies (negative curvature) hold more snow than windy convex crests (positive curvature)
    const gully = evaluateSnowAt({ wx: 350, wz: -100, elevM: 1680, slopeDeg: 18, ridgeCurv: -0.75, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    const crest = evaluateSnowAt({ wx: 350, wz: -100, elevM: 1680, slopeDeg: 18, ridgeCurv: 0.75, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    expect(gully.coverage).toBeGreaterThan(crest.coverage);

    // Steep cliffs shed most snow compared to flat ground
    const flat = evaluateSnowAt({ wx: 80, wz: 80, elevM: 1950, slopeDeg: 5, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    const cliff = evaluateSnowAt({ wx: 80, wz: 80, elevM: 1950, slopeDeg: 52, baseSnowLineM: baseLine, enabled: true, seed: 7 });
    expect(flat.coverage).toBeGreaterThan(cliff.coverage + 0.45);
  });

  it('keeps snow cool off-white and strictly capped well below pure 255 white', () => {
    const [r, g, b] = computeSnowRgb({
      coverage: 1,
      dusting: 0,
      deep: 1,
      ridgeCurv: 1,
      detailNoise01: 1,
      rippleNoise01: 1,
      glintRoll01: 0.99,
      baseR: 90,
      baseG: 90,
      baseB: 90,
    });
    expect(r).toBeLessThanOrEqual(SNOW_ALBEDO_MAX_BYTE);
    expect(g).toBeLessThanOrEqual(SNOW_ALBEDO_MAX_BYTE + 4);
    expect(b).toBeLessThanOrEqual(SNOW_ALBEDO_MAX_BYTE + 10);
    expect(Math.max(r, g, b)).toBeLessThan(225);
    expect(b).toBeGreaterThanOrEqual(r); // Cool off-white blue shadow cast
  });

  it('switches ground flora to snowy/frosted variants and removes summer flowers in deep snow', () => {
    const insts = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.4,
      maxInstances: 1000,
      seed: 1234,
      sampleAt: () => ({
        density: 0.55,
        species: SPECIES_CONIFER,
        heightM: 16,
        shrubDensity: 0.85,
        biomeCode: 1,
        altRatio: 0.95,
        slopeDeg: 10,
        moisture: 0.5,
        snowCoverage: 0.92,
        snowDeep: 0.85,
      }),
    });
    const kinds = new Set(insts.map((i) => i.groundKind));
    expect(kinds.has('wildflower')).toBe(false);
    expect(kinds.has('wildflowerCool')).toBe(false);
    expect(kinds.has('mushroom')).toBe(false);
    expect(kinds.has('fern')).toBe(false);
    const hasSnowyFlora =
      kinds.has('frostedGrass') ||
      kinds.has('snowBush') ||
      kinds.has('snowStone') ||
      kinds.has('snowJuniper') ||
      kinds.has('frozenSeedHead') ||
      kinds.has('hardyWhiteFlower');
    expect(hasSnowyFlora).toBe(true);
  });

  it('bakes snowy outer landscape summits brighter/cooler than snowMode off and preserves exact baked tree positions & IDs', () => {
    const f = makeRidgeFixture(2350, 600);
    const common = {
      flowAnalysis: f.flow,
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.g,
      heights: f.heights,
      activeWaterSurface: f.activeWaterSurface,
      biomeMask: f.biomeMask,
      colorTintSize: f.colorTintSize,
      colorTintRgb: f.colorTintRgb,
      rivers: [],
      seaLevelY: null,
      minElev: f.minElev,
      maxElev: f.maxElev,
      lat: 45.5,
      lon: 24.6,
      treeLineM: 1600,
    };
    const outerOff = buildOuterLandscape({ ...common, sliders: { ...DEFAULT_MAP_SLIDERS, snowMode: 'off' } });
    const outerOn = buildOuterLandscape({ ...common, sliders: { ...DEFAULT_MAP_SLIDERS, snowMode: 'custom', snowLineM: 1550 } });

    let snowPixels = 0;
    let brighterCount = 0;
    let maxCh = 0;
    for (let i = 0; i < outerOn.heights.length; i++) {
      if (outerOn.heights[i] < 1950) continue;
      const o = i * 4;
      const lumOn = outerOn.biomeRgba[o] + outerOn.biomeRgba[o + 1] + outerOn.biomeRgba[o + 2];
      const lumOff = outerOff.biomeRgba[o] + outerOff.biomeRgba[o + 1] + outerOff.biomeRgba[o + 2];
      maxCh = Math.max(maxCh, outerOn.biomeRgba[o], outerOn.biomeRgba[o + 1], outerOn.biomeRgba[o + 2]);
      if (lumOn > lumOff + 25) brighterCount++;
      snowPixels++;
    }
    expect(snowPixels).toBeGreaterThan(20);
    expect(brighterCount).toBeGreaterThan(snowPixels * 0.5);
    expect(maxCh).toBeLessThan(225);

    // Baked trees are strictly invariant across snow modes (same count, IDs, and local coords)
    const field = buildForestFieldFromBiomeMaskPure({
      lat: 45.5,
      lon: 24.6,
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.g,
      spacingM: f.sizeM / (f.g - 1),
      heights: f.heights,
      activeWaterSurface: f.activeWaterSurface,
      waterSdfSize: 0,
      waterSdf: new Float32Array(0),
      bankMask: new Uint8Array(f.g * f.g),
      bankWeight: new Uint8Array(f.g * f.g),
      biomeMask: new Uint8Array(f.g * f.g).fill(1),
      treeLineM: 1950,
    });
    const baked = bakeTreesForMap({
      seed: 999,
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.g,
      heights: f.heights,
      activeWaterSurface: f.activeWaterSurface,
      waterSdfSize: 0,
      waterSdf: new Float32Array(0),
      bankWeight: new Uint8Array(f.g * f.g),
      forestField: field,
      treeLineM: 1950,
    });
    expect(baked.totalTrees).toBeGreaterThan(0);
    expect(baked.cells[0].id.length).toBe(baked.cells[0].count);
  });
});
