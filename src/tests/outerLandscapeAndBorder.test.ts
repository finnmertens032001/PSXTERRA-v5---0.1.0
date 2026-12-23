import { describe, expect, it, beforeEach, afterEach } from 'vitest';
import { CONFIG } from '../config';
import { stepPlayer, type PlayerState } from '../player/collision';
import type { PlayerControls } from '../player/controls';
import { serializeMapPayload, deserializeMapPayload } from '../storage/mapStore';
import {
  createDefaultOptions,
  loadOptions,
  saveOptions,
} from '../storage/optionsStore';
import type { FlowAnalysis } from '../terrain/flowHydrology';
import { HeightSampler } from '../terrain/heightSampler';
import {
  BIOME_FOREST,
  BIOME_GRASS,
  DEFAULT_MAP_SLIDERS,
  MAP_DATA_VERSION,
  type GeneratedMapData,
  type MapRiverPath,
  type SavedMapMeta,
} from '../terrain/mapTypes';
import {
  buildOuterLandscape,
  OUTER_BORDER_SAMPLES,
  OUTER_EXTENT_M,
  OUTER_GRID_SIZE,
  OUTER_MAX_IMPOSTORS,
} from '../terrain/outerLandscapeBuilder';

function makeFlowAnalysis(size = 48, spanM = 28000): FlowAnalysis {
  const rawDem = new Float32Array(size * size);
  const filledDem = new Float32Array(size * size);
  const flowDir = new Int8Array(size * size).fill(-1);
  const slope = new Float32Array(size * size);
  const accumCells = new Float32Array(size * size).fill(1);
  for (let z = 0; z < size; z++) {
    for (let x = 0; x < size; x++) {
      const wx = -spanM * 0.5 + (x / (size - 1)) * spanM;
      const wz = -spanM * 0.5 + (z / (size - 1)) * spanM;
      const h = 100 + Math.sin(wx * 0.0004) * 20 + Math.cos(wz * 0.00035) * 18;
      rawDem[z * size + x] = h;
      filledDem[z * size + x] = h;
    }
  }
  return {
    size,
    spanM,
    cellSizeM: spanM / (size - 1),
    rawDem,
    filledDem,
    flowDir,
    slope,
    accumCells,
    cellAreaKm2: ((spanM / (size - 1)) / 1000) ** 2,
  };
}

function makeFixtureMap(sizeM = 2000, gridSize = 65) {
  const halfM = sizeM * 0.5;
  const spacingM = sizeM / (gridSize - 1);
  const heights = new Float32Array(gridSize * gridSize);
  const activeWaterSurface = new Float32Array(gridSize * gridSize).fill(Number.NaN);
  const biomeMask = new Uint8Array(gridSize * gridSize);
  const bankMask = new Uint8Array(gridSize * gridSize);
  const bankWeight = new Uint8Array(gridSize * gridSize);
  const colorTintSize = 32;
  const colorTintRgb = new Uint8Array(colorTintSize * colorTintSize * 3);

  for (let z = 0; z < gridSize; z++) {
    for (let x = 0; x < gridSize; x++) {
      const wx = -halfM + x * spacingM;
      const wz = -halfM + z * spacingM;
      const idx = z * gridSize + x;
      heights[idx] = 104 + Math.sin(wx * 0.002) * 8 + Math.cos(wz * 0.002) * 6;
      biomeMask[idx] = wx > -100 ? BIOME_FOREST : BIOME_GRASS;
    }
  }

  for (let i = 0; i < colorTintSize * colorTintSize; i++) {
    colorTintRgb[i * 3] = 74;
    colorTintRgb[i * 3 + 1] = 94;
    colorTintRgb[i * 3 + 2] = 54;
  }

  const river: MapRiverPath = {
    id: 1,
    riverClass: 'main',
    isUser: false,
    points: [
      { x: -halfM * 0.5, z: -halfM + 40, y: 98, widthM: 80, depthM: 4, speed: 0.7, slope: 0.004 },
      { x: 0, z: 0, y: 96, widthM: 90, depthM: 4.5, speed: 0.8, slope: 0.003 },
      { x: halfM - 8, z: 120, y: 94, widthM: 110, depthM: 5, speed: 0.9, slope: 0.002 },
    ],
  };

  return {
    sizeM,
    halfM,
    gridSize,
    spacingM,
    heights,
    activeWaterSurface,
    biomeMask,
    bankMask,
    bankWeight,
    colorTintSize,
    colorTintRgb,
    river,
  };
}

describe('outer landscape builder & persistence', () => {
  it('matches inner border heights exactly, extends water/biome/impostors outside, and caps impostor count', () => {
    const f = makeFixtureMap(2000, 65);
    const flow = makeFlowAnalysis(48, 28000);
    const outer = buildOuterLandscape({
      flowAnalysis: flow,
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.gridSize,
      heights: f.heights,
      activeWaterSurface: f.activeWaterSurface,
      biomeMask: f.biomeMask,
      colorTintSize: f.colorTintSize,
      colorTintRgb: f.colorTintRgb,
      rivers: [f.river],
      seaLevelY: null,
      minElev: 90,
      maxElev: 130,
      sliders: { ...DEFAULT_MAP_SLIDERS },
      lat: 46.5,
      lon: 11.3,
      treeLineM: 2200,
    });

    expect(outer.extentM).toBe(OUTER_EXTENT_M);
    expect(outer.halfM).toBe(f.halfM);
    expect(outer.gridSize).toBe(OUTER_GRID_SIZE);
    expect(outer.borderSamples).toBe(OUTER_BORDER_SAMPLES);
    expect(outer.heights.length).toBe(OUTER_GRID_SIZE * OUTER_GRID_SIZE);
    expect(outer.biomeRgba.length).toBe(OUTER_GRID_SIZE * OUTER_GRID_SIZE * 4);
    expect(outer.waterSurface.length).toBe(OUTER_GRID_SIZE * OUTER_GRID_SIZE);

    // Exact match against inner map edge heights along all four sides
    const n = f.gridSize;
    expect(outer.borderHeightsNorth[0]).toBeCloseTo(f.heights[0], 4);
    expect(outer.borderHeightsNorth[OUTER_BORDER_SAMPLES - 1]).toBeCloseTo(f.heights[n - 1], 4);
    expect(outer.borderHeightsSouth[0]).toBeCloseTo(f.heights[(n - 1) * n], 4);
    expect(outer.borderHeightsSouth[OUTER_BORDER_SAMPLES - 1]).toBeCloseTo(f.heights[n * n - 1], 4);
    expect(outer.borderHeightsWest[0]).toBeCloseTo(f.heights[0], 4);
    expect(outer.borderHeightsEast[OUTER_BORDER_SAMPLES - 1]).toBeCloseTo(f.heights[n * n - 1], 4);

    // At least one continuing water cell outside the east border from the main river
    let outerWaterCells = 0;
    const outerHalf = outer.halfM + outer.extentM;
    const span = outerHalf * 2;
    for (let z = 0; z < outer.gridSize; z++) {
      const wz = -outerHalf + (z / (outer.gridSize - 1)) * span;
      for (let x = 0; x < outer.gridSize; x++) {
        const wx = -outerHalf + (x / (outer.gridSize - 1)) * span;
        if (Math.abs(wx) <= outer.halfM && Math.abs(wz) <= outer.halfM) continue;
        if (Number.isFinite(outer.waterSurface[z * outer.gridSize + x])) {
          outerWaterCells++;
        }
      }
    }
    expect(outerWaterCells).toBeGreaterThan(0);

    // Biome texture has forest alpha values
    let forestPixels = 0;
    for (let i = 3; i < outer.biomeRgba.length; i += 4) {
      if (outer.biomeRgba[i] > 100) forestPixels++;
    }
    expect(forestPixels).toBeGreaterThan(0);

    // Impostor sites are capped and strictly outside the playable map square
    const count = outer.impostorSites.length / 6;
    expect(count).toBeGreaterThan(0);
    expect(count).toBeLessThanOrEqual(OUTER_MAX_IMPOSTORS);
    for (let i = 0; i < count; i++) {
      const ix = outer.impostorSites[i * 6];
      const iz = outer.impostorSites[i * 6 + 2];
      expect(Math.max(Math.abs(ix), Math.abs(iz))).toBeGreaterThan(outer.halfM);
    }
  });

  it('round-trips MAP_DATA_VERSION 9 and outerLandscape through .psxmap serialization', () => {
    const f = makeFixtureMap(1600, 33);
    const outer = buildOuterLandscape({
      flowAnalysis: makeFlowAnalysis(32, 24000),
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.gridSize,
      heights: f.heights,
      activeWaterSurface: f.activeWaterSurface,
      biomeMask: f.biomeMask,
      colorTintSize: f.colorTintSize,
      colorTintRgb: f.colorTintRgb,
      rivers: [f.river],
      seaLevelY: null,
      minElev: 90,
      maxElev: 130,
      sliders: { ...DEFAULT_MAP_SLIDERS },
      lat: 47.0,
      lon: 10.5,
      treeLineM: 2200,
    });

    const previewSize = 4;
    const pTotal = previewSize * previewSize;
    const data: GeneratedMapData = {
      version: MAP_DATA_VERSION,
      params: {
        lat: 47.0,
        lon: 10.5,
        mapSizeKm: 1.6,
        ...DEFAULT_MAP_SLIDERS,
      },
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.gridSize,
      spacingM: f.spacingM,
      minElev: 90,
      maxElev: 130,
      originalHeights: new Float32Array(f.heights),
      heights: f.heights,
      waterDepth: new Float32Array(f.gridSize * f.gridSize),
      activeWaterSurface: f.activeWaterSurface,
      waterSdfSize: 0,
      waterSdf: new Float32Array(0),
      waterSdfLevel: new Float32Array(0),
      biomeMask: f.biomeMask,
      bankMask: f.bankMask,
      bankWeight: f.bankWeight,
      colorTintSize: f.colorTintSize,
      colorTintRgb: f.colorTintRgb,
      rivers: [f.river],
      lakes: [],
      waterEdits: [],
      riverOverrides: {},
      outerLandscape: outer,
      preview: {
        gridSize: previewSize,
        sizeM: f.sizeM,
        minElev: 90,
        maxElev: 130,
        heights: new Float32Array(pTotal).fill(100),
        waterSurface: new Float32Array(pTotal).fill(NaN),
        waterSdf: new Float32Array(pTotal).fill(1e6),
        waterSdfLevel: new Float32Array(pTotal).fill(NaN),
        biomeMask: new Uint8Array(pTotal).fill(BIOME_FOREST),
        bankMask: new Uint8Array(pTotal),
        bankWeight: new Float32Array(pTotal),
        colorTintRgb: new Uint8Array(pTotal * 3).fill(128),
        rivers: [],
        lakes: [],
        editMetas: [],
        seaLevelY: null,
      },
    };

    const meta: SavedMapMeta = {
      id: 'outer-test',
      name: 'Outer Landscape Test',
      createdAt: 1700000000000,
      version: MAP_DATA_VERSION,
      params: data.params,
      sizeM: data.sizeM,
      gridSize: data.gridSize,
      spacingM: data.spacingM,
      minElev: data.minElev,
      maxElev: data.maxElev,
    };

    expect(MAP_DATA_VERSION).toBe(9);
    const json = JSON.stringify(serializeMapPayload(meta, data));
    const parsed = deserializeMapPayload(json);

    expect(parsed.importedVersion).toBe(9);
    expect(parsed.data.outerLandscape).toBeDefined();
    expect(parsed.data.outerLandscape!.extentM).toBe(OUTER_EXTENT_M);
    expect(parsed.data.outerLandscape!.gridSize).toBe(OUTER_GRID_SIZE);
    expect(parsed.data.outerLandscape!.heights.length).toBe(outer.heights.length);
    expect(parsed.data.outerLandscape!.heights[0]).toBeCloseTo(outer.heights[0], 3);
    expect(parsed.data.outerLandscape!.borderHeightsEast[0]).toBeCloseTo(outer.borderHeightsEast[0], 3);
    expect(parsed.data.outerLandscape!.biomeRgba[0]).toBe(outer.biomeRgba[0]);
    expect(parsed.data.outerLandscape!.impostorSites.length).toBe(outer.impostorSites.length);
  });
});

describe('sliding world border constraint', () => {
  const bounds = { halfM: 100, padM: 0.8 };
  const limit = 100 - 0.8;

  function makeMockControls(opts: { forward?: boolean; right?: boolean; flyMode?: boolean }): PlayerControls {
    return {
      yaw: -Math.PI / 2, // facing +X
      pitch: 0,
      flyMode: !!opts.flyMode,
      input: {
        forward: !!opts.forward,
        back: false,
        left: false,
        right: !!opts.right,
        jump: false,
        run: false,
        crouch: false,
      },
    } as unknown as PlayerControls;
  }

  function makePlayer(x: number, y: number, z: number): PlayerState {
    return {
      x,
      y,
      z,
      vy: 0,
      grounded: true,
      waitingForTerrain: false,
      slopeDeg: 0,
      crouchOffset: 0,
    };
  }

  it('clamps walking at halfM - padM while sliding along the wall', () => {
    const sampler = new HeightSampler();
    const player = makePlayer(limit - 0.05, 1.7, 0);
    // Moving diagonally toward +X (outward) and +Z (tangential)
    const controls = makeMockControls({ forward: true, right: true, flyMode: false });
    stepPlayer(player, controls, sampler, CONFIG, 0.05, 0, undefined, undefined, bounds);
    expect(player.x).toBeCloseTo(limit, 5);
    expect(player.z).toBeGreaterThan(0);
  });

  it('clamps flying at halfM - padM while sliding along the wall', () => {
    const sampler = new HeightSampler();
    const player = makePlayer(limit - 0.05, 80, 0);
    const controls = makeMockControls({ forward: true, right: true, flyMode: true });
    stepPlayer(player, controls, sampler, CONFIG, 0.05, 0, undefined, undefined, bounds);
    expect(player.x).toBeCloseTo(limit, 5);
    expect(player.z).toBeGreaterThan(0);
  });

  it('clamps swimming at halfM - padM, slides along Z, and zeros outward swimVx', () => {
    const sampler = new HeightSampler();
    const player = makePlayer(limit - 0.02, 1.6, 0);
    player.swimming = true;
    player.swimVx = 4.0;
    player.swimVz = 2.0;
    const controls = makeMockControls({ forward: true, right: true, flyMode: false });
    stepPlayer(
      player,
      controls,
      sampler,
      CONFIG,
      0.05,
      -5,
      undefined,
      () => ({ surfaceY: 0, depth: 5, flow: { x: 0, z: 0 } }),
      bounds,
    );
    expect(player.x).toBeCloseTo(limit, 5);
    expect(player.swimVx).toBe(0);
    expect(player.z).toBeGreaterThan(0);
  });
});

describe('outsideLandscape option persistence', () => {
  const originalStorage = globalThis.localStorage;
  let store: Map<string, string>;

  beforeEach(() => {
    store = new Map<string, string>();
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => {
          store.set(k, String(v));
        },
        removeItem: (k: string) => {
          store.delete(k);
        },
        clear: () => {
          store.clear();
        },
      },
    });
  });

  afterEach(() => {
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: originalStorage,
    });
  });

  it('defaults outsideLandscape to true and persists toggling it off', () => {
    const defaults = createDefaultOptions();
    expect(defaults.graphics.outsideLandscape).toBe(true);

    defaults.graphics.outsideLandscape = false;
    defaults.graphics.viewDistanceM = 5400;
    saveOptions(defaults);

    const loaded = loadOptions();
    expect(loaded.graphics.outsideLandscape).toBe(false);
    expect(loaded.graphics.viewDistanceM).toBe(5400);
  });

  it('upgrades older saved options lacking outsideLandscape without resetting fog or view distance', () => {
    const legacy = {
      preset: 'custom',
      picture: { exposure: 1.0, saturation: 1.0, ambient: 1.0, sun: 1.0, fog: 0.72, clouds: 0.5, timeHour: 12 },
      forest: { quality: 'custom', fullTreeDistM: 150, billboardDistM: 500, farForestDistM: 6600, undergrowthDensity: 1.0 },
      graphics: { viewDistanceM: 4800, shadows: 'blob', resolution: '640x360', showFps: false },
      ps1: { enabled: true, ditherStrength: 0.45, colorDepthBits: 6, vertexSnap: true, affineWarp: true },
      controls: { mouseSensitivity: 1.0, volume: 0.5 },
    };
    store.set('rtw_psx_options_v3', JSON.stringify(legacy));

    const loaded = loadOptions();
    expect(loaded.graphics.outsideLandscape).toBe(true);
    expect(loaded.graphics.viewDistanceM).toBe(4800);
    expect(loaded.picture.fog).toBeCloseTo(0.72, 4);
  });
});
