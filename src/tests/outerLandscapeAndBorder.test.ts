import * as THREE from 'three';
import { describe, expect, it, beforeEach, afterEach } from 'vitest';
import { CONFIG } from '../config';
import { stepPlayer, type PlayerState } from '../player/collision';
import type { PlayerControls } from '../player/controls';
import { serializeMapPayload, deserializeMapPayload } from '../storage/mapStore';
import {
  createDefaultOptions,
  FOREST_PRESETS,
  loadOptions,
  saveOptions,
} from '../storage/optionsStore';
import {
  decodeBakedTree,
  MAX_BAKED_TREE_HEIGHT_M,
  MAX_DWARF_PINE_HEIGHT_M,
  MIN_TREE_IMPOSTOR_DIST_M,
  speciesWidthRatio,
  TREE_CELL_M,
} from '../terrain/bakedTrees';
import type { FlowAnalysis } from '../terrain/flowHydrology';
import { HeightSampler } from '../terrain/heightSampler';
import {
  BIOME_FOREST,
  BIOME_GRASS,
  DEFAULT_MAP_SLIDERS,
  MAP_DATA_VERSION,
  type BakedTreeCell,
  type BakedTreeData,
  type GeneratedMapData,
  type MapRiverPath,
  type SavedMapMeta,
} from '../terrain/mapTypes';
import {
  buildOuterLandscape,
  generateOuterTreeCell,
  isTreeStrictlyOutsideMap,
  OUTER_BILLBOARD_FRINGE_M,
  OUTER_BORDER_MARGIN_M,
  OUTER_BORDER_SAMPLES,
  OUTER_EXTENT_M,
  OUTER_GRID_SIZE,
  OUTER_MAX_IMPOSTORS,
  OUTER_MIN_CLUMP_DIST_M,
} from '../terrain/outerLandscapeBuilder';
import { OuterLandscapeRenderer } from '../terrain/outerLandscapeRenderer';
import { createPsxSharedUniforms } from '../style/psxShaderChunks';
import type { FoliageTextureSet } from '../textures/foliage';
import { BakedTreeRenderer } from '../world/bakedTreeRenderer';
import { SPECIES_CONIFER, SPECIES_DWARF_PINE } from '../world/forestField';
import type { WeatherState } from '../world/weather';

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

    // Impostor sites are capped, realistically sized, and strictly outside the map including full width
    const count = outer.impostorSites.length / 6;
    expect(count).toBeGreaterThan(0);
    expect(count).toBeLessThanOrEqual(OUTER_MAX_IMPOSTORS);
    for (let i = 0; i < count; i++) {
      const ix = outer.impostorSites[i * 6];
      const iz = outer.impostorSites[i * 6 + 2];
      const iw = outer.impostorSites[i * 6 + 3];
      const ih = outer.impostorSites[i * 6 + 4];
      expect(iw).toBeGreaterThanOrEqual(9);
      expect(iw).toBeLessThanOrEqual(22);
      expect(ih).toBeGreaterThanOrEqual(10);
      expect(ih).toBeLessThanOrEqual(30);
      expect(isTreeStrictlyOutsideMap(ix, iz, outer.halfM, iw, OUTER_BORDER_MARGIN_M)).toBe(true);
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

    expect(MAP_DATA_VERSION).toBe(11);
    const json = JSON.stringify(serializeMapPayload(meta, data));
    const parsed = deserializeMapPayload(json);

    expect(parsed.importedVersion).toBe(11);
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

function makeMockFoliage(): FoliageTextureSet {
  const tex = () => new THREE.Texture();
  return {
    conifer: tex(),
    broadleaf: tex(),
    birch: tex(),
    dwarfPine: tex(),
    pine: tex(),
    willow: tex(),
    autumnBroadleaf: tex(),
    deadTree: tex(),
    coniferSnow: tex(),
    broadleafBare: tex(),
    birchBare: tex(),
    dwarfPineSnow: tex(),
    pineSnow: tex(),
    willowBare: tex(),
    autumnBare: tex(),
    deadTreeSnow: tex(),
    bush: tex(),
    fern: tex(),
    grassTuft: tex(),
    tallGrass: tex(),
    wildflower: tex(),
    wildflowerCool: tex(),
    dryTuft: tex(),
    stone: tex(),
    mushroom: tex(),
    shoreReed: tex(),
    sedge: tex(),
    juniper: tex(),
    heather: tex(),
    blueberry: tex(),
    alpineMoss: tex(),
    lichenBoulder: tex(),
    snowBush: tex(),
    frostedGrass: tex(),
    frozenSeedHead: tex(),
    hardyWhiteFlower: tex(),
    snowStone: tex(),
    snowJuniper: tex(),
    coniferClump: tex(),
    broadleafClump: tex(),
    mixedClump: tex(),
    billboardAtlas: tex(),
    impostorAtlas: tex(),
    dispose: () => {},
  } as unknown as FoliageTextureSet;
}

describe('outer tree border exclusion, scale matching & clump distance floor', () => {
  it('never places outer billboard trees inside the map (including full width) and matches in-map sizing/spacing', () => {
    const f = makeFixtureMap(2000, 65);
    const outer = buildOuterLandscape({
      flowAnalysis: makeFlowAnalysis(48, 28000),
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: f.gridSize,
      heights: f.heights,
      activeWaterSurface: f.activeWaterSurface,
      biomeMask: f.biomeMask,
      colorTintSize: f.colorTintSize,
      colorTintRgb: f.colorTintRgb,
      rivers: [],
      seaLevelY: null,
      minElev: 90,
      maxElev: 130,
      sliders: { ...DEFAULT_MAP_SLIDERS },
      lat: 46.5,
      lon: 11.3,
      treeLineM: 2200,
    });

    expect(OUTER_MIN_CLUMP_DIST_M).toBe(500);
    expect(OUTER_BILLBOARD_FRINGE_M).toBeLessThanOrEqual(500);

    // Strictly interior cells must emit zero outer trees
    expect(generateOuterTreeCell(outer, 0, 0, 12345)).toHaveLength(0);
    expect(generateOuterTreeCell(outer, -2, 3, 12345)).toHaveLength(0);

    // Check every cell straddling or right outside the forested east edge & corners
    const maxEdgeCell = Math.floor((outer.halfM + 192) / TREE_CELL_M);
    const minEdgeCell = Math.floor((outer.halfM - TREE_CELL_M) / TREE_CELL_M);
    let totalOuterTrees = 0;

    for (let cz = -maxEdgeCell; cz <= maxEdgeCell; cz++) {
      for (let cx = minEdgeCell; cx <= maxEdgeCell; cx++) {
        const trees = generateOuterTreeCell(outer, cx, cz, 12345);
        totalOuterTrees += trees.length;
        for (const t of trees) {
          // Full billboard width + safety margin must stay strictly outside [-halfM, halfM]
          expect(
            isTreeStrictlyOutsideMap(t.wx, t.wz, outer.halfM, t.widthM, OUTER_BORDER_MARGIN_M),
          ).toBe(true);
          expect(Math.max(Math.abs(t.wx), Math.abs(t.wz))).toBeGreaterThanOrEqual(
            outer.halfM + t.widthM * 0.5 + OUTER_BORDER_MARGIN_M - 1e-6,
          );
          expect(t.heightM).toBeGreaterThan(2);
          expect(t.heightM).toBeLessThanOrEqual(MAX_BAKED_TREE_HEIGHT_M);
          const ratio = t.widthM / t.heightM;
          const expected = speciesWidthRatio(t.species);
          expect(ratio).toBeGreaterThan(expected * 0.7);
          expect(ratio).toBeLessThan(expected * 1.3);
        }
      }
    }

    // Forest continues across the east border with dense individual trees (far denser than old 58 m grid)
    expect(totalOuterTrees).toBeGreaterThan(500);
  });

  it('keeps outer clump impostor cutoff at >= 500 m even when billboardDistM is lowered', () => {
    const scene = new THREE.Scene();
    const shared = createPsxSharedUniforms(640, 360, 0x8899aa, 1200, 4800, true, true);
    const renderer = new OuterLandscapeRenderer(scene, shared, makeMockFoliage());
    renderer.setTierDistances(320, 4000);
    const treeUniforms = (renderer as unknown as { treeUniforms: { uBillboardEnd: { value: number } } }).treeUniforms;
    expect(treeUniforms.uBillboardEnd.value).toBeGreaterThanOrEqual(500);
    renderer.dispose();
  });

  it('rejects trees whose center is outside the map when their half-width would poke inside', () => {
    expect(isTreeStrictlyOutsideMap(1010, 0, 1000, 30, 2)).toBe(false);
    expect(isTreeStrictlyOutsideMap(1016.9, 0, 1000, 30, 2)).toBe(false);
    expect(isTreeStrictlyOutsideMap(1017.0, 0, 1000, 30, 2)).toBe(true);
    expect(isTreeStrictlyOutsideMap(1000, 1000, 1000, 10, 2)).toBe(false);
    expect(isTreeStrictlyOutsideMap(1007, 1007, 1000, 10, 2)).toBe(true);
  });
});

describe('baked tree near-cell warming & Tier 3 impostor distance safety', () => {
  function makeCell(cx: number, cz: number, idStart: number): BakedTreeCell {
    const localX = new Uint16Array([32768]);
    const localZ = new Uint16Array([32768]);
    const species = new Uint8Array([SPECIES_CONIFER]);
    const size = new Uint16Array([Math.round((16 / MAX_BAKED_TREE_HEIGHT_M) * 65535)]);
    const id = new Uint32Array([idStart]);
    return { cx, cz, count: 1, localX, localZ, species, size, id };
  }

  function makeWeather(): WeatherState {
    return {
      windDirX: 1,
      windDirZ: 0,
      windSpeed: 0.2,
      cloudCoverage: 0.3,
      rainIntensity: 0,
      fogBoost: 0,
    } as unknown as WeatherState;
  }

  it('recomputes stale queued distances on teleport, warms full billboardDistM, and never packs Tier 3 near the player', () => {
    const scene = new THREE.Scene();
    const sampler = new HeightSampler();
    const renderer = new BakedTreeRenderer(scene, makeMockFoliage(), new THREE.Texture(), sampler);

    const cells: BakedTreeCell[] = [
      makeCell(0, 0, 1),   // near (32, 32)
      makeCell(11, 0, 2),  // ~736 m from origin (beyond old hardcoded 650 m warm radius!)
      makeCell(30, 0, 3),  // far teleport target (~1952, 32)
    ];
    const data: BakedTreeData = {
      seed: 42,
      cellSizeM: TREE_CELL_M,
      spacingM: 4.5,
      totalTrees: cells.length,
      cells,
    };

    renderer.setBakedMap(data, [], 4000, 5000);
    renderer.setTierDistances(150, 720, 4500);

    const camera = new THREE.PerspectiveCamera(65, 16 / 9, 0.2, 6000);
    camera.position.set(32, 10, 32);
    camera.lookAt(1000, 10, 32);
    const playerPos = new THREE.Vector3(32, 10, 32);

    // Warm around origin; cell (11, 0) at ~704 m must be built immediately under billboardDistM=720
    renderer.warmAround(playerPos.x, playerPos.z);
    const built = (renderer as unknown as { builtCells: Map<string, unknown> }).builtCells;
    expect(built.has('0,0')).toBe(true);
    expect(built.has('11,0')).toBe(true);

    const t3 = (renderer as unknown as { t3Impostors: { mesh: THREE.InstancedMesh } }).t3Impostors.mesh;
    const mat = new THREE.Matrix4();
    const pos = new THREE.Vector3();

    renderer.update(0.1, makeWeather(), camera, playerPos, true);
    for (let i = 0; i < t3.count; i++) {
      t3.getMatrixAt(i, mat);
      pos.setFromMatrixPosition(mat);
      expect(Math.hypot(pos.x - playerPos.x, pos.z - playerPos.z)).toBeGreaterThanOrEqual(720 - 64);
    }

    // Now teleport to (1952, 32) while cell (30, 0) was previously queued with stale distance ~1920 m
    camera.position.set(1952, 10, 32);
    camera.lookAt(2500, 10, 32);
    playerPos.set(1952, 10, 32);
    renderer.warmAround(playerPos.x, playerPos.z);
    expect(built.has('30,0')).toBe(true);

    // Attempting to lower billboardDistM below 500 m keeps Tier 3 clump impostors strictly >= 500 m
    renderer.setTierDistances(120, 320, 3500);
    const uniforms = (renderer as unknown as {
      uniforms: { uNearEnd: { value: number }; uBillboardEnd: { value: number }; uViewEnd: { value: number } };
    }).uniforms;
    expect(uniforms.uNearEnd.value).toBe(120);
    expect(uniforms.uBillboardEnd.value).toBe(MIN_TREE_IMPOSTOR_DIST_M);
    expect(uniforms.uBillboardEnd.value).toBeGreaterThanOrEqual(500);
    expect(uniforms.uViewEnd.value).toBe(3500);

    // Update at teleport target: cell (30, 0) is right at player, so zero Tier 3 impostor blocks may be packed
    renderer.update(0.2, makeWeather(), camera, playerPos, true);
    expect(renderer.getCounts().fullTrees).toBe(1);
    expect(renderer.getCounts().impostorBlocks).toBe(0);

    // Lowering qualityRadiusScale must also never drop Tier 3 below 500 m
    renderer.setQualityRadiusScale(0.5);
    expect(uniforms.uBillboardEnd.value).toBeGreaterThanOrEqual(500);

    // Looking back toward the far cells: every packed Tier 3 block must remain >= 500 - 64 m away
    camera.lookAt(0, 10, 32);
    renderer.update(0.3, makeWeather(), camera, playerPos, true);
    for (let i = 0; i < t3.count; i++) {
      t3.getMatrixAt(i, mat);
      pos.setFromMatrixPosition(mat);
      expect(Math.hypot(pos.x - playerPos.x, pos.z - playerPos.z)).toBeGreaterThanOrEqual(500 - 64);
    }

    renderer.dispose();
  });

  it('caps SPECIES_DWARF_PINE height even for legacy oversized baked cells and clamps options billboardDistM to >= 500 m', () => {
    const oversizedCell: BakedTreeCell = {
      cx: 0,
      cz: 0,
      count: 1,
      localX: new Uint16Array([32768]),
      localZ: new Uint16Array([32768]),
      species: new Uint8Array([SPECIES_DWARF_PINE]),
      size: new Uint16Array([65535]), // legacy 45 m oversized dwarf pine
      id: new Uint32Array([99]),
    };
    const decoded = decodeBakedTree(oversizedCell, 0, TREE_CELL_M, 123, () => 1800);
    expect(decoded.heightM).toBeLessThanOrEqual(MAX_DWARF_PINE_HEIGHT_M);
    expect(decoded.heightM).toBeGreaterThanOrEqual(1.0);

    expect(FOREST_PRESETS.low.billboardDistM).toBeGreaterThanOrEqual(500);
    const prevStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    const tmp = new Map<string, string>();
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (k: string) => tmp.get(k) ?? null,
        setItem: (k: string, v: string) => tmp.set(k, String(v)),
        removeItem: (k: string) => tmp.delete(k),
        clear: () => tmp.clear(),
      },
    });
    try {
      tmp.set('rtw_psx_options_v3', JSON.stringify({ forest: { billboardDistM: 200 } }));
      const loaded = loadOptions();
      expect(loaded.forest.billboardDistM).toBe(500);
      expect(loaded.forest.farForestDistM).toBeGreaterThanOrEqual(6600);
    } finally {
      if (prevStorage) Object.defineProperty(globalThis, 'localStorage', prevStorage);
      else delete (globalThis as { localStorage?: unknown }).localStorage;
    }
  });
});

