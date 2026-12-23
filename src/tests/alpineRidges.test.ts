import { describe, expect, it } from 'vitest';
import {
  computeAlpineRockExposure,
  computeAlpineZoneWeights,
  computeCarpathianAlpineRgb,
  computeLocalTreeLineM,
} from '../world/alpineZones';
import { generateCellInstances, SPECIES_NONE } from '../world/forestField';
import { buildFlowAnalysisFromGrid } from '../terrain/flowHydrology';
import { buildOuterLandscape } from '../terrain/outerLandscapeBuilder';
import { DEFAULT_MAP_SLIDERS, MAP_DATA_VERSION } from '../terrain/mapTypes';

describe('Carpathian alpine ridges (no snow)', () => {
  it('bumps MAP_DATA_VERSION to 11', () => {
    expect(MAP_DATA_VERSION).toBe(11);
  });

  it('keeps low mountains below treeline strictly non-alpine', () => {
    const localTl = 1600;
    for (const elev of [100, 450, 800, 1100, 1170]) {
      const w = computeAlpineZoneWeights(elev, localTl, 0.8);
      expect(w.upperForest).toBe(0);
      expect(w.subalpine).toBe(0);
      expect(w.alpine).toBe(0);
      expect(w.dwarfPinePatch).toBe(0);
      expect(w.spruceHeightScale).toBe(1);
      expect(w.tallTreeDensityScale).toBe(1);
      expect(w.allowTallTrees).toBe(true);
    }
  });

  it('creates a deterministic wavy treeline that stunts upper spruce and bans tall trees on summits', () => {
    const baseTl = 1650;
    const offsets = new Set<number>();
    for (let i = 0; i < 8; i++) {
      const a = computeLocalTreeLineM(i * 420, i * -290, baseTl, 42);
      const b = computeLocalTreeLineM(i * 420, i * -290, baseTl, 42);
      expect(a).toBe(b);
      offsets.add(Math.round(a));
    }
    expect(offsets.size).toBeGreaterThan(3);

    const upper = computeAlpineZoneWeights(baseTl * 0.88, baseTl, 0.6);
    expect(upper.upperForest).toBeGreaterThan(0.1);
    expect(upper.spruceHeightScale).toBeLessThan(0.8);
    expect(upper.tallTreeDensityScale).toBeLessThan(0.8);
    expect(upper.allowTallTrees).toBe(true);

    const sub = computeAlpineZoneWeights(baseTl * 0.96, baseTl, 0.78);
    expect(sub.subalpine).toBeGreaterThan(0.3);
    expect(sub.dwarfPinePatch).toBeGreaterThan(0.2);

    const summit = computeAlpineZoneWeights(baseTl * 1.15, baseTl, 0.9);
    expect(summit.alpine).toBe(1);
    expect(summit.allowTallTrees).toBe(false);
    expect(summit.tallTreeDensityScale).toBe(0);
  });

  it('keeps gentle summits mostly grassy and exposes rock on steep slopes, ridge crests, and gullies', () => {
    const gentleSummit = computeAlpineRockExposure(6, 0.05, 0.6);
    const steepCliff = computeAlpineRockExposure(46, 0.0, 0.5);
    const sharpCrest = computeAlpineRockExposure(22, 0.75, 0.75);
    const gully = computeAlpineRockExposure(24, -0.7, 0.7);

    expect(gentleSummit).toBe(0);
    expect(steepCliff).toBe(1);
    expect(sharpCrest).toBeGreaterThan(0.45);
    expect(gully).toBeGreaterThan(0.45);

    // Muted Carpathian palette with ZERO snow-white pixels
    const [r, g, b] = computeCarpathianAlpineRgb({
      slope: Math.tan((7 * Math.PI) / 180),
      ridgeCurv: 0,
      subalpineWeight: 0,
      alpineWeight: 1,
      patchNoise01: 0.35,
      detailNoise01: 0.5,
      streakNoise01: 0.5,
    });
    expect(Math.max(r, g, b)).toBeLessThan(140);
    expect(g).toBeGreaterThan(b); // olive/green/brown meadow, never blue-white snow
  });

  it('spawns seeded subalpine shrubs and alpine meadow flora while keeping cliffs bare', () => {
    const subParams = {
      cellX: 2,
      cellZ: -1,
      cellSizeM: 64,
      band: 'near' as const,
      densityScale: 1,
      maxInstances: 1000,
      seed: 12345,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE as 0,
        heightM: 4,
        shrubDensity: 0.6,
        biomeCode: 2,
        altRatio: 0.93,
        slopeDeg: 14,
        moisture: 0.45,
      }),
    };
    const subA = generateCellInstances(subParams);
    const subB = generateCellInstances(subParams);
    expect(subA.length).toBeGreaterThan(50);
    expect(subA.map((i) => i.groundKind)).toEqual(subB.map((i) => i.groundKind));

    const subKinds = new Set(subA.map((i) => i.groundKind));
    expect(subKinds.has('juniper') || subKinds.has('heather') || subKinds.has('blueberry')).toBe(true);
    expect(subKinds.has('grass') || subKinds.has('dryTuft')).toBe(true);

    const summit = generateCellInstances({
      ...subParams,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE as 0,
        heightM: 4,
        shrubDensity: 0.4,
        biomeCode: 2,
        altRatio: 1.12,
        slopeDeg: 9,
        moisture: 0.4,
      }),
    });
    const summitKinds = new Set(summit.map((i) => i.groundKind));
    expect(summitKinds.has('dryTuft') || summitKinds.has('grass')).toBe(true);
    expect(summitKinds.has('alpineMoss')).toBe(true);
    expect(summitKinds.has('lichenBoulder')).toBe(true);
    // No tall trees on alpine summits
    expect(summit.every((i) => i.isUndergrowth)).toBe(true);

    const cliff = generateCellInstances({
      ...subParams,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE as 0,
        heightM: 4,
        shrubDensity: 0.4,
        biomeCode: 3,
        altRatio: 1.1,
        slopeDeg: 44,
        moisture: 0.3,
      }),
    });
    expect(cliff.length).toBe(0);
  });

  it('bakes outer landscape high summits without snow and with alpine grass/olive variation', () => {
    const flowSize = 48;
    const rawDem = new Float32Array(flowSize * flowSize);
    for (let z = 0; z < flowSize; z++) {
      for (let x = 0; x < flowSize; x++) {
        const nx = (x / (flowSize - 1)) * 2 - 1;
        const nz = (z / (flowSize - 1)) * 2 - 1;
        // High gentle Carpathian mountain ridge peaking well above treeLineM (1600 m)
        rawDem[z * flowSize + x] = 2250 - (nx * nx + nz * nz) * 900;
      }
    }
    const flow = buildFlowAnalysisFromGrid(rawDem, flowSize, 24000);
    const g = 33;
    const sizeM = 3000;
    const innerHeights = new Float32Array(g * g).fill(1900);
    const innerBiome = new Uint8Array(g * g).fill(2);
    const innerWater = new Float32Array(g * g).fill(NaN);

    const outer = buildOuterLandscape({
      flowAnalysis: flow,
      sizeM,
      halfM: sizeM * 0.5,
      gridSize: g,
      heights: innerHeights,
      activeWaterSurface: innerWater,
      biomeMask: innerBiome,
      colorTintSize: 8,
      colorTintRgb: new Uint8Array(8 * 8 * 3).fill(96),
      rivers: [],
      seaLevelY: null,
      minElev: 450,
      maxElev: 2250,
      sliders: { ...DEFAULT_MAP_SLIDERS, snowMode: 'off' },
      lat: 45.5,
      lon: 24.6,
      treeLineM: 1600,
    });

    // Check outer pixels well away from the inner map border on high summits:
    // zero snow-white pixels (max channel must stay muted < 165)
    let checked = 0;
    let maxChannel = 0;
    const og = outer.gridSize;
    const halfOuter = outer.extentM * 0.5;
    for (let gz = 0; gz < og; gz++) {
      const wz = -halfOuter + (gz / (og - 1)) * outer.extentM;
      for (let gx = 0; gx < og; gx++) {
        const wx = -halfOuter + (gx / (og - 1)) * outer.extentM;
        const idx = gz * og + gx;
        if (Math.max(Math.abs(wx), Math.abs(wz)) < sizeM * 0.5 + 600) continue;
        if (outer.heights[idx] < 1850) continue;
        const o = idx * 4;
        maxChannel = Math.max(maxChannel, outer.biomeRgba[o], outer.biomeRgba[o + 1], outer.biomeRgba[o + 2]);
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(20);
    expect(maxChannel).toBeLessThan(165);
  });
});
