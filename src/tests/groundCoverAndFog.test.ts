import { afterEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_CONFIG } from '../config';
import { buildTreeLitterMap } from '../terrain/litterMap';
import {
  BANK_REEDS,
  BANK_SAND,
  BIOME_FOREST,
  BIOME_GRASS,
  BIOME_ROCK,
  BIOME_WATER,
  type BakedTreeData,
} from '../terrain/mapTypes';
import {
  applyPreset,
  createDefaultOptions,
  FOG_START_RATIO,
  loadOptions,
  MAX_VIEW_DISTANCE_M,
} from '../storage/optionsStore';
import {
  generateCellInstances,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_NONE,
  type ForestSample,
} from '../world/forestField';

function countKinds(instances: ReturnType<typeof generateCellInstances>): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const inst of instances) {
    if (!inst.isUndergrowth) continue;
    const k = inst.groundKind ?? 'unknown';
    counts[k] = (counts[k] ?? 0) + 1;
  }
  return counts;
}

describe('ground cover generation', () => {
  it('populates open meadows even when species is SPECIES_NONE', () => {
    const sample: ForestSample = {
      density: 0,
      species: SPECIES_NONE,
      heightM: 0,
      shrubDensity: 0,
      biomeCode: BIOME_GRASS,
      moisture: 0.52,
      altRatio: 0.25,
      slopeDeg: 4,
      waterDistM: 60,
    };

    const items = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 1100,
      seed: 4242,
      sampleAt: () => ({ ...sample }),
    });

    const counts = countKinds(items);
    expect(items.length).toBeGreaterThan(250);
    expect(counts.grass ?? 0).toBeGreaterThan(80);
    expect((counts.tallGrass ?? 0) + (counts.wildflower ?? 0) + (counts.wildflowerCool ?? 0)).toBeGreaterThan(15);
    expect((counts.bush ?? 0) + (counts.stone ?? 0) + (counts.dryTuft ?? 0)).toBeGreaterThan(5);
    expect(items.every((i) => i.isUndergrowth)).toBe(true);
  });

  it('clusters flowers in patches instead of uniform noise everywhere', () => {
    // Sample multiple 64m cells across a meadow; some cells should have flowers while others have far fewer
    const flowerCounts: number[] = [];
    for (let cx = 0; cx < 6; cx++) {
      const items = generateCellInstances({
        cellX: cx * 3,
        cellZ: cx * 2,
        cellSizeM: 64,
        band: 'near',
        densityScale: 1.0,
        maxInstances: 1100,
        seed: 777,
        sampleAt: () => ({
          density: 0,
          species: SPECIES_NONE,
          heightM: 0,
          shrubDensity: 0,
          biomeCode: BIOME_GRASS,
          moisture: 0.55,
          altRatio: 0.2,
          slopeDeg: 3,
          waterDistM: 80,
        }),
      });
      const c = countKinds(items);
      flowerCounts.push((c.wildflower ?? 0) + (c.wildflowerCool ?? 0));
    }
    const maxF = Math.max(...flowerCounts);
    const minF = Math.min(...flowerCounts);
    expect(maxF).toBeGreaterThan(0);
    expect(maxF).toBeGreaterThan(minF);
  });

  it('places nothing in water, nothing when densityScale is 0, and respects steep cliffs', () => {
    const waterItems = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 500,
      seed: 123,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE,
        heightM: 0,
        shrubDensity: 0,
        biomeCode: BIOME_WATER,
        waterDistM: -2,
      }),
    });
    expect(waterItems.length).toBe(0);

    const zeroEdgeItems = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 500,
      seed: 123,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE,
        heightM: 0,
        shrubDensity: 0,
        biomeCode: BIOME_GRASS,
        waterDistM: 0.4,
      }),
    });
    expect(zeroEdgeItems.length).toBe(0);

    const zeroDensity = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 0.0,
      maxInstances: 500,
      seed: 123,
      sampleAt: () => ({
        density: 0.8,
        species: SPECIES_BROADLEAF,
        heightM: 20,
        shrubDensity: 0.8,
        biomeCode: BIOME_FOREST,
        waterDistM: 40,
      }),
    });
    expect(zeroDensity.length).toBe(0);
  });

  it('chooses reeds/sedges on wet banks, sparse stones/tufts on rock/sand, forest-floor flora, and edge saplings', () => {
    const bankItems = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 800,
      seed: 99,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE,
        heightM: 0,
        shrubDensity: 0.2,
        biomeCode: BIOME_GRASS,
        bankCode: BANK_REEDS,
        bankWeight: 0.85,
        moisture: 0.85,
        slopeDeg: 3,
        waterDistM: 2.5,
      }),
    });
    const bankCounts = countKinds(bankItems);
    expect(bankCounts.reed ?? 0).toBeGreaterThan(20);
    expect(bankCounts.sedge ?? 0).toBeGreaterThan(10);

    const sandItems = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 800,
      seed: 99,
      sampleAt: () => ({
        density: 0,
        species: SPECIES_NONE,
        heightM: 0,
        shrubDensity: 0,
        biomeCode: BIOME_ROCK,
        bankCode: BANK_SAND,
        bankWeight: 0.6,
        moisture: 0.2,
        slopeDeg: 10,
        waterDistM: 12,
      }),
    });
    const sandCounts = countKinds(sandItems);
    expect(sandItems.length).toBeLessThan(bankItems.length * 0.6);
    expect((sandCounts.stone ?? 0) + (sandCounts.dryTuft ?? 0)).toBeGreaterThan(5);

    const forestItems = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 1100,
      seed: 99,
      sampleAt: () => ({
        density: 0.78,
        species: SPECIES_BROADLEAF,
        heightM: 22,
        shrubDensity: 0.75,
        biomeCode: BIOME_FOREST,
        moisture: 0.62,
        slopeDeg: 6,
        waterDistM: 40,
      }),
    });
    const forestCounts = countKinds(forestItems);
    expect(forestCounts.fern ?? 0).toBeGreaterThan(10);
    expect(forestCounts.mushroom ?? 0).toBeGreaterThan(3);

    const edgeItems = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 1100,
      seed: 99,
      sampleAt: () => ({
        density: 0.28,
        species: SPECIES_CONIFER,
        heightM: 10,
        shrubDensity: 0.65,
        biomeCode: BIOME_FOREST,
        moisture: 0.5,
        slopeDeg: 6,
        waterDistM: 40,
      }),
    });
    const edgeCounts = countKinds(edgeItems);
    expect((edgeCounts.bush ?? 0) + (edgeCounts.tallGrass ?? 0) + (edgeCounts.sapling ?? 0)).toBeGreaterThan(20);
  });

  it('is deterministic for a given map seed and varies across seeds', () => {
    const sampleAt = (): ForestSample => ({
      density: 0,
      species: SPECIES_NONE,
      heightM: 0,
      shrubDensity: 0,
      biomeCode: BIOME_GRASS,
      moisture: 0.55,
      altRatio: 0.25,
      slopeDeg: 4,
      waterDistM: 50,
    });

    const a = generateCellInstances({
      cellX: 2,
      cellZ: -1,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 400,
      seed: 10101,
      sampleAt,
    });
    const b = generateCellInstances({
      cellX: 2,
      cellZ: -1,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 400,
      seed: 10101,
      sampleAt,
    });
    const c = generateCellInstances({
      cellX: 2,
      cellZ: -1,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1.0,
      maxInstances: 400,
      seed: 20202,
      sampleAt,
    });

    expect(a).toEqual(b);
    expect(a[0]?.wx).not.toBe(c[0]?.wx);
  });
});

describe('tree litter map', () => {
  it('paints leaf litter under broadleaves, needle litter under conifers, moss, and leaves open ground clear', () => {
    const sizeM = 200;
    const halfM = 100;
    const cellSizeM = 100;
    const fakeBaked: BakedTreeData = {
      cellSizeM,
      spacingM: 6,
      seed: 123,
      totalTrees: 2,
      cells: [
        {
          cx: -1,
          cz: -1,
          count: 1,
          localX: new Uint16Array([32768]), // wx = -50
          localZ: new Uint16Array([32768]), // wz = -50
          species: new Uint8Array([SPECIES_BROADLEAF]),
          size: new Uint16Array([40000]),
          id: new Uint32Array([1]),
        },
        {
          cx: 0,
          cz: 0,
          count: 1,
          localX: new Uint16Array([32768]), // wx = +50
          localZ: new Uint16Array([32768]), // wz = +50
          species: new Uint8Array([SPECIES_CONIFER]),
          size: new Uint16Array([40000]),
          id: new Uint32Array([2]),
        },
      ],
    };

    const res = buildTreeLitterMap(fakeBaked, sizeM, halfM, 64);
    expect(res.hasAny).toBe(true);

    const sampleAt = (wx: number, wz: number) => {
      const tx = Math.round(((wx + halfM) / sizeM) * (res.size - 1));
      const tz = Math.round(((wz + halfM) / sizeM) * (res.size - 1));
      const o = (tz * res.size + tx) * 4;
      return { r: res.rgba[o], g: res.rgba[o + 1], b: res.rgba[o + 2], a: res.rgba[o + 3] };
    };

    const broad = sampleAt(-50, -50);
    const conif = sampleAt(50, 50);
    const open = sampleAt(0, 0);

    expect(broad.r).toBeGreaterThan(80);
    expect(broad.g).toBe(0);
    expect(broad.b).toBeGreaterThan(40);
    expect(broad.a).toBeGreaterThan(80);

    expect(conif.g).toBeGreaterThan(80);
    expect(conif.r).toBe(0);
    expect(conif.b).toBeGreaterThan(40);

    expect(open.r).toBe(0);
    expect(open.g).toBe(0);
    expect(open.b).toBe(0);
    expect(open.a).toBe(0);
  });
});

describe('fog defaults and options migration', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('doubles default fog start and end distances and keeps ratio consistent', () => {
    expect(DEFAULT_CONFIG.FOG_START_M).toBe(800);
    expect(DEFAULT_CONFIG.FOG_END_M).toBe(6600);

    const def = createDefaultOptions();
    expect(def.graphics.viewDistanceM).toBe(6600);
    expect(def.forest.farForestDistM).toBe(6600);
    expect(Math.round(def.graphics.viewDistanceM * FOG_START_RATIO)).toBe(800);
    expect(MAX_VIEW_DISTANCE_M).toBe(8000);

    const low = applyPreset(def, 'low');
    expect(low.graphics.viewDistanceM).toBe(3600);
    expect(low.forest.farForestDistM).toBe(3600);

    const high = applyPreset(def, 'high');
    expect(high.graphics.viewDistanceM).toBe(8000);
    expect(high.forest.farForestDistM).toBe(8000);
  });

  it('migrates untouched v2 fog/view defaults to v3 while preserving custom tweaks', () => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => store.set(k, v),
      removeItem: (k: string) => store.delete(k),
    });

    // Case 1: Untouched medium defaults upgrade 3300/3400 -> 6600
    store.set(
      'rtw_psx_options_v2',
      JSON.stringify({
        preset: 'medium',
        forest: { farForestDistM: 3400 },
        graphics: { viewDistanceM: 3300 },
      }),
    );
    const migratedDefault = loadOptions();
    expect(migratedDefault.graphics.viewDistanceM).toBe(6600);
    expect(migratedDefault.forest.farForestDistM).toBe(6600);
    expect(store.has('rtw_psx_options_v3')).toBe(true);

    // Case 2: Custom non-default values are preserved verbatim
    store.clear();
    store.set(
      'rtw_psx_options_v2',
      JSON.stringify({
        preset: 'custom',
        forest: { farForestDistM: 2700 },
        graphics: { viewDistanceM: 2400 },
      }),
    );
    const migratedCustom = loadOptions();
    expect(migratedCustom.graphics.viewDistanceM).toBe(2400);
    expect(migratedCustom.forest.farForestDistM).toBe(2700);
  });
});
