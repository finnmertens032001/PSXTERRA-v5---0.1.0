import { describe, expect, it } from 'vitest';
import { HeightSampler } from '../terrain/heightSampler';
import {
  BANK_MUD,
  BANK_NONE,
  BANK_REEDS,
  BANK_SAND,
  BIOME_FOREST,
  BIOME_GRASS,
  BIOME_ROCK,
  BIOME_WATER,
} from '../terrain/mapTypes';
import {
  classifyForestType,
  computeBiomeScaleFactor,
  computeEdgeDensityFactor,
  computeForestEdgeDistanceM,
  computeForestEdgeProfile,
  computeForestTypeWeights,
  computeMapEcology,
  computeVariableEdgeWidthM,
  estimateTemperatureAndMoisture,
  estimateTreeLineM,
  findSafeSpawn,
  FOREST_TYPE_ALPINE,
  FOREST_TYPE_BOREAL,
  FOREST_TYPE_BROADLEAF,
  FOREST_TYPE_NONE,
  FOREST_TYPE_PINE_HEATH,
  FOREST_TYPE_RIPARIAN,
  FOREST_WEIGHT_COUNT,
  getBiomeViewColor,
  pickWeightedForestType,
  removeSmallBiomePatches,
  warpBiomeMaskBorders,
} from '../world/biomeEcology';
import { buildForestFieldFromBiomeMaskPure } from '../terrain/bakedForestBuilder';
import {
  generateCellInstances,
  SPECIES_BROADLEAF,
  SPECIES_DEAD_TREE,
} from '../world/forestField';
import { shouldPlaceOnTerrainSlope } from '../world/vegetation';

describe('biomeEcology edge-to-core forest density', () => {
  it('ramps density smoothly from sparse forest edge to full interior core', () => {
    expect(computeEdgeDensityFactor(0, 68)).toBe(0);
    const nearEdge = computeEdgeDensityFactor(2, 68);
    const mid = computeEdgeDensityFactor(34, 68);
    const core = computeEdgeDensityFactor(80, 68);
    expect(nearEdge).toBeGreaterThan(0.12);
    expect(nearEdge).toBeLessThan(0.24);
    expect(mid).toBeGreaterThan(nearEdge + 0.25);
    expect(mid).toBeLessThan(0.75);
    expect(core).toBe(1);
  });

  it('computes chamfer edge distance accurately on a square forest block', () => {
    const n = 32;
    const cellM = 10;
    const isForest = new Uint8Array(n * n);
    for (let z = 8; z < 24; z++) {
      for (let x = 8; x < 24; x++) {
        isForest[z * n + x] = 1;
      }
    }
    const dist = computeForestEdgeDistanceM(isForest, n, cellM);
    expect(dist[0]).toBe(0); // open meadow
    expect(dist[8 * n + 8]).toBeCloseTo(cellM, 0); // outer corner touching non-forest
    expect(dist[16 * n + 16]).toBeGreaterThanOrEqual(80); // deep core
    expect(dist[16 * n + 16]).toBeGreaterThan(dist[8 * n + 16] * 5);
  });
});

describe('biomeEcology climate & forest types', () => {
  it('classifies boreal, pine heath, broadleaf, alpine, and riparian forest types', () => {
    const cold = estimateTemperatureAndMoisture({ absLat: 64, altRatio: 0.55, noise: 0.5 });
    expect(classifyForestType({ ...cold, altRatio: 0.55, noise: 0.5 })).toBe(FOREST_TYPE_BOREAL);

    expect(
      classifyForestType({ tempNorm: 0.55, moistureNorm: 0.22, altRatio: 0.25, noise: 0.5 }),
    ).toBe(FOREST_TYPE_PINE_HEATH);

    expect(
      classifyForestType({ tempNorm: 0.72, moistureNorm: 0.65, altRatio: 0.2, noise: 0.65 }),
    ).toBe(FOREST_TYPE_BROADLEAF);

    expect(
      classifyForestType({ tempNorm: 0.25, moistureNorm: 0.5, altRatio: 0.88, noise: 0.5 }),
    ).toBe(FOREST_TYPE_ALPINE);

    expect(
      classifyForestType({
        tempNorm: 0.6,
        moistureNorm: 0.85,
        altRatio: 0.15,
        waterDistM: 12,
        noise: 0.5,
        bankType: BANK_MUD,
      }),
    ).toBe(FOREST_TYPE_RIPARIAN);
  });

  it('produces lighter edge colors and darker core colors in Biome View', () => {
    const edgeRgb = getBiomeViewColor(BIOME_FOREST, BANK_NONE, 0, FOREST_TYPE_BROADLEAF, 0.15, false);
    const coreRgb = getBiomeViewColor(BIOME_FOREST, BANK_NONE, 0, FOREST_TYPE_BROADLEAF, 0.95, false);
    const edgeLum = edgeRgb[0] + edgeRgb[1] + edgeRgb[2];
    const coreLum = coreRgb[0] + coreRgb[1] + coreRgb[2];
    expect(edgeLum).toBeGreaterThan(coreLum + 80);

    const beachRgb = getBiomeViewColor(BIOME_GRASS, BANK_SAND, 0.8, 0, 0, false);
    expect(beachRgb[0]).toBeGreaterThan(180);
  });

  it('computes map ecology preview with forest edge->core gradient and riparian bands', () => {
    const g = 64;
    const heights = new Float32Array(g * g).fill(240);
    const biomeMask = new Uint8Array(g * g).fill(BIOME_GRASS);
    const bankMask = new Uint8Array(g * g).fill(BANK_NONE);
    const bankWeight = new Uint8Array(g * g).fill(0);
    const waterSurface = new Float32Array(g * g).fill(NaN);

    for (let z = 14; z < 50; z++) {
      for (let x = 14; x < 50; x++) {
        biomeMask[z * g + x] = BIOME_FOREST;
      }
    }
    // River strip near x=5
    for (let z = 0; z < g; z++) {
      biomeMask[z * g + 5] = BIOME_WATER;
      waterSurface[z * g + 5] = 238;
      bankMask[z * g + 6] = BANK_REEDS;
      bankWeight[z * g + 6] = 180;
    }

    const eco = computeMapEcology({
      heights,
      gridSize: g,
      sizeM: 640,
      biomeMask,
      bankMask,
      bankWeight,
      activeWaterSurface: waterSurface,
      lat: 48,
      treeLineM: 1800,
      outSize: 64,
    });
    expect(eco.edgeFactor[32 * 64 + 32]).toBeGreaterThan(eco.edgeFactor[14 * 64 + 32] * 2);
    expect(eco.forestTypes[32 * 64 + 32]).toBeGreaterThan(0);
  });
});

describe('findSafeSpawn', () => {
  it('avoids water and dense forest, choosing a nearby open clearing', () => {
    const isInWater = (x: number, z: number) => x < 40 && Math.abs(z) < 60;
    const getWaterDistM = (x: number, z: number) => (isInWater(x, z) ? -5 : Math.max(0, x - 40));
    const getForestDensity = (x: number, z: number) => (x >= 40 && x < 110 && Math.abs(z) < 80 ? 0.85 : 0.05);
    const spawn = findSafeSpawn({
      halfM: 400,
      stepM: 16,
      minWaterDistM: 10,
      maxForestDensity: 0.28,
      maxSlopeDeg: 24,
      getHeight: () => 100,
      isInWater,
      getWaterDistM,
      getForestDensity,
    });
    expect(spawn.inClearing).toBe(true);
    expect(isInWater(spawn.x, spawn.z)).toBe(false);
    expect(getWaterDistM(spawn.x, spawn.z)).toBeGreaterThanOrEqual(10);
    expect(getForestDensity(spawn.x, spawn.z)).toBeLessThanOrEqual(0.28);
  });

  it('falls back to lowest-density dry land if the whole map is dense forest', () => {
    const spawn = findSafeSpawn({
      halfM: 250,
      stepM: 20,
      minWaterDistM: 10,
      maxForestDensity: 0.25,
      maxSlopeDeg: 24,
      getHeight: () => 120,
      isInWater: (x, z) => Math.hypot(x, z) < 50,
      getWaterDistM: (x, z) => Math.hypot(x, z) - 50,
      getForestDensity: (x, z) => (x > 100 && z > 100 ? 0.45 : 0.9),
    });
    expect(Math.hypot(spawn.x, spawn.z)).toBeGreaterThanOrEqual(50);
    expect(spawn.x).toBeGreaterThan(100);
    expect(spawn.z).toBeGreaterThan(100);
  });
});

describe('extended forest undergrowth & deadwood generation', () => {
  it('spawns far fewer trees at sparse forest edge than deep forest core', () => {
    const edge = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1,
      maxInstances: 1600,
      sampleAt: () => ({ density: 0.16, species: SPECIES_BROADLEAF, heightM: 18, shrubDensity: 0.45 }),
    });
    const core = generateCellInstances({
      cellX: 0,
      cellZ: 0,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1,
      maxInstances: 1600,
      sampleAt: () => ({ density: 0.92, species: SPECIES_BROADLEAF, heightM: 24, shrubDensity: 0.78 }),
    });
    const edgeTrees = edge.filter((i) => !i.isUndergrowth);
    const coreTrees = core.filter((i) => !i.isUndergrowth);
    expect(coreTrees.length).toBeGreaterThan(edgeTrees.length * 4);
  });

  it('spawns dead trees, fallen logs, mushrooms, ferns, grass, and bushes in dense broadleaf cores', () => {
    const items = generateCellInstances({
      cellX: 1,
      cellZ: 2,
      cellSizeM: 64,
      band: 'near',
      densityScale: 1,
      maxInstances: 2200,
      sampleAt: () => ({ density: 0.76, species: SPECIES_BROADLEAF, heightM: 22, shrubDensity: 0.8 }),
    });
    const kinds = new Set(items.filter((i) => i.isUndergrowth).map((i) => i.groundKind));
    expect(items.some((i) => i.species === SPECIES_DEAD_TREE)).toBe(true);
    expect(kinds.has('fallenLog')).toBe(true);
    expect(kinds.has('mushroom')).toBe(true);
    expect(kinds.has('fern')).toBe(true);
    expect(kinds.has('tallGrass')).toBe(true);
    expect(kinds.has('bush')).toBe(true);
  });

  it('estimates latitude-accurate alpine treelines (El Capitan vs Carpathians vs Boreal)', () => {
    const yosemiteTreeLine = estimateTreeLineM(37.734);
    const carpathianTreeLine = estimateTreeLineM(46.654);
    const borealTreeLine = estimateTreeLineM(65.0);

    // El Capitan rim plateau at ~2482 m must remain well below treeline
    expect(yosemiteTreeLine).toBeGreaterThan(3050);
    expect(yosemiteTreeLine).toBeLessThan(3350);
    // Carpathians (~46.6°N) retain realistic ~1850-2000 m treeline
    expect(carpathianTreeLine).toBeGreaterThan(1850);
    expect(carpathianTreeLine).toBeLessThan(2020);
    expect(borealTreeLine).toBeLessThan(900);
  });

  it('populates gentle sub-treeline rocky mountain tops in Biome View while leaving sheer cliffs bare', () => {
    const g = 64;
    const heights = new Float32Array(g * g);
    const biomeMask = new Uint8Array(g * g).fill(BIOME_ROCK);
    const bankMask = new Uint8Array(g * g).fill(BANK_NONE);
    const bankWeight = new Uint8Array(g * g).fill(0);

    for (let z = 0; z < g; z++) {
      for (let x = 0; x < g; x++) {
        // Gentle plateau at 2482 m on left half, vertical cliff drop on right half
        heights[z * g + x] = x < 42 ? 2482 + Math.sin(x * 0.2) * 3 : 2482 - (x - 42) * 65;
      }
    }

    const treeLineM = estimateTreeLineM(37.734);
    const eco = computeMapEcology({
      heights,
      gridSize: g,
      sizeM: 2560,
      biomeMask,
      bankMask,
      bankWeight,
      lat: 37.734,
      treeLineM,
      outSize: 64,
    });

    let plateauWooded = 0;
    for (let z = 4; z < 60; z++) {
      for (let x = 4; x < 38; x++) {
        if (eco.forestTypes[z * g + x] !== FOREST_TYPE_NONE) plateauWooded++;
      }
    }
    expect(plateauWooded).toBeGreaterThan(50);

    // Vertical cliff wall remains bare rock
    for (let z = 4; z < 60; z++) {
      expect(eco.forestTypes[z * g + 50]).toBe(FOREST_TYPE_NONE);
    }
  });

  it('excludes BIOME_FOREST from steep stone walls in Biome View and VegetationSystem slope checks', () => {
    // 1) Biome View map ecology: BIOME_FOREST painted across a 42-deg cliff band stays bare
    const g = 64;
    const heights = new Float32Array(g * g);
    const biomeMask = new Uint8Array(g * g).fill(BIOME_FOREST);
    const bankMask = new Uint8Array(g * g).fill(BANK_NONE);
    const bankWeight = new Uint8Array(g * g).fill(0);
    // sizeM = 1280 => ~20.3 m/cell; rise ~5 m/cell = 13.8 deg on left, ~19 m/cell = 43 deg on right
    for (let z = 0; z < g; z++) {
      for (let x = 0; x < g; x++) {
        heights[z * g + x] = x < 32 ? 800 + x * 5 : 800 + 32 * 5 + (x - 32) * 19;
      }
    }
    const eco = computeMapEcology({
      heights,
      gridSize: g,
      sizeM: 1280,
      biomeMask,
      bankMask,
      bankWeight,
      lat: 37.734,
      treeLineM: 3200,
      outSize: 64,
    });
    expect(eco.forestTypes[32 * g + 16]).not.toBe(FOREST_TYPE_NONE);
    expect(eco.edgeFactor[32 * g + 16]).toBeGreaterThan(40);
    expect(eco.forestTypes[32 * g + 48]).toBe(FOREST_TYPE_NONE);
    expect(eco.edgeFactor[32 * g + 48]).toBe(0);

    // 2) VegetationSystem per-instance slope & cliff-lip filter on HeightSampler
    const sampler = new HeightSampler();
    const seg = 32;
    const stride = seg + 1;
    const gridH = new Float32Array(stride * stride);
    // 320 m grid (10 m/cell): x=0..16 gentle 14 deg slope, x=17..22 flat plateau lip, x>=23 sheer ~63 deg cliff drop
    for (let z = 0; z <= seg; z++) {
      for (let x = 0; x <= seg; x++) {
        if (x <= 16) gridH[z * stride + x] = 500 + x * 2.5;
        else if (x <= 22) gridH[z * stride + x] = 540;
        else gridH[z * stride + x] = 540 - (x - 22) * 20;
      }
    }
    sampler.register({ key: '0/0', minX: 0, minZ: 0, sizeM: 320, segments: seg, heights: gridH });

    const gentleX = 85;
    const gentleH = sampler.heightAt(gentleX, 160)!;
    expect(shouldPlaceOnTerrainSlope(sampler, gentleX, 160, gentleH, false)).toBe(true);
    expect(shouldPlaceOnTerrainSlope(sampler, gentleX, 160, gentleH, true, 'bush')).toBe(true);
    expect(shouldPlaceOnTerrainSlope(sampler, gentleX, 160, gentleH, true, 'fallenLog')).toBe(true);

    // Sheer stone wall (x = 265) rejects trees, bushes, and fallen logs
    const cliffX = 265;
    const cliffH = sampler.heightAt(cliffX, 160)!;
    expect(shouldPlaceOnTerrainSlope(sampler, cliffX, 160, cliffH, false)).toBe(false);
    expect(shouldPlaceOnTerrainSlope(sampler, cliffX, 160, cliffH, true, 'bush')).toBe(false);
    expect(shouldPlaceOnTerrainSlope(sampler, cliffX, 160, cliffH, true, 'fallenLog')).toBe(false);

    // Cliff lip (x = 219.2, within 0.8 m of vertical drop at x = 220) rejects full trees, while x = 200 stays valid
    const lipH = sampler.heightAt(219.2, 160)!;
    expect(shouldPlaceOnTerrainSlope(sampler, 219.2, 160, lipH, false)).toBe(false);
    const backH = sampler.heightAt(200, 160)!;
    expect(shouldPlaceOnTerrainSlope(sampler, 200, 160, backH, false)).toBe(true);
  });
});

describe('biome polish: soft edges, warping, merging, weights & scaling', () => {
  it('scales biome sizes down sensibly on 1-2 km maps and keeps full scale at >=3.6 km', () => {
    const s1k = computeBiomeScaleFactor(1000);
    const s2k = computeBiomeScaleFactor(2000);
    const s4k = computeBiomeScaleFactor(4000);
    const s7k = computeBiomeScaleFactor(7000);
    expect(s1k).toBeGreaterThanOrEqual(0.36);
    expect(s1k).toBeLessThan(s2k);
    expect(s2k).toBeLessThan(s4k);
    expect(s4k).toBe(1.0);
    expect(s7k).toBe(1.0);
  });

  it('varies edge transition width across 60-180 m along the border', () => {
    let minW = Infinity;
    let maxW = -Infinity;
    for (let z = -2000; z <= 2000; z += 400) {
      for (let x = -2000; x <= 2000; x += 400) {
        const w = computeVariableEdgeWidthM(x, z, 1.0, 4109);
        expect(w).toBeGreaterThanOrEqual(60);
        expect(w).toBeLessThanOrEqual(180);
        if (w < minW) minW = w;
        if (w > maxW) maxW = w;
      }
    }
    expect(maxW - minW).toBeGreaterThan(25);
  });

  it('fades both density and height from mature core through saplings/shrubs to lone trees', () => {
    const w = 120;
    const core = computeForestEdgeProfile(140, w, 0.5, 1.0);
    const mid = computeForestEdgeProfile(60, w, 0.5, 1.0);
    const edge = computeForestEdgeProfile(5, w, 0.5, 1.0);
    const apronSapling = computeForestEdgeProfile(-18, w, 0.5, 1.0);
    const farMeadow = computeForestEdgeProfile(-200, w, 0.3, 1.0);
    const farCopse = computeForestEdgeProfile(-200, w, 0.9, 1.0);

    expect(core.densityFactor).toBe(1.0);
    expect(core.heightFactor).toBe(1.0);
    expect(core.isApron).toBe(false);

    expect(mid.densityFactor).toBeLessThan(core.densityFactor);
    expect(mid.heightFactor).toBeLessThan(core.heightFactor);
    expect(edge.densityFactor).toBeLessThan(mid.densityFactor);
    expect(edge.heightFactor).toBeLessThan(mid.heightFactor);
    expect(edge.shrubFactor).toBeGreaterThan(core.shrubFactor);

    expect(apronSapling.isApron).toBe(true);
    expect(apronSapling.heightFactor).toBeLessThan(0.35);
    expect(apronSapling.shrubFactor).toBeGreaterThan(0.45);
    expect(farMeadow.densityFactor).toBe(0);
    expect(farCopse.densityFactor).toBeGreaterThan(0.05);
  });

  it('merges tiny patches into neighbors while preserving protected riverbank strips', () => {
    const n = 32;
    const cellM = 20;
    const mask = new Uint8Array(n * n).fill(BIOME_GRASS);
    const prot = new Uint8Array(n * n);
    // Small isolated forest speck (3x3 = 9 cells = 3600 m2 < 17671 m2)
    for (let z = 4; z < 7; z++) {
      for (let x = 4; x < 7; x++) mask[z * n + x] = BIOME_FOREST;
    }
    // Protected narrow riverbank forest strip (1x12)
    for (let z = 14; z < 26; z++) {
      const idx = z * n + 20;
      mask[idx] = BIOME_FOREST;
      prot[idx] = 1;
    }
    const merged = removeSmallBiomePatches(mask, n, cellM, Math.PI * 75 * 75, prot);
    expect(merged[5 * n + 5]).toBe(BIOME_GRASS);
    expect(merged[18 * n + 20]).toBe(BIOME_FOREST);
  });

  it('warps land biome borders without moving water or protected pixels', () => {
    const n = 48;
    const mask = new Uint8Array(n * n).fill(BIOME_GRASS);
    const prot = new Uint8Array(n * n);
    for (let z = 0; z < n; z++) {
      for (let x = 24; x < n; x++) mask[z * n + x] = BIOME_FOREST;
      mask[z * n + 8] = BIOME_WATER;
      prot[z * n + 9] = 1;
      mask[z * n + 9] = BIOME_FOREST;
    }
    const warped = warpBiomeMaskBorders(mask, n, 2400, 1.0, 12345, prot);
    let borderChanges = 0;
    for (let z = 0; z < n; z++) {
      expect(warped[z * n + 8]).toBe(BIOME_WATER);
      expect(warped[z * n + 9]).toBe(BIOME_FOREST);
      if (warped[z * n + 24] !== mask[z * n + 24]) borderChanges++;
    }
    expect(borderChanges).toBeGreaterThan(0);
  });

  it('blends 6-channel forest type weights smoothly and samples weighted species deterministically', () => {
    const w = computeForestTypeWeights({
      tempNorm: 0.54,
      moistureNorm: 0.50,
      altRatio: 0.35,
      noise: 0.52,
    });
    expect(w.length).toBe(FOREST_WEIGHT_COUNT);
    const sum = Array.from(w).reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 4);
    const nonZero = Array.from(w).filter((v) => v > 0.05).length;
    expect(nonZero).toBeGreaterThanOrEqual(2);

    const picks = new Set<number>();
    for (let i = 0; i < 10; i++) picks.add(pickWeightedForestType(w, i / 10));
    expect(picks.size).toBeGreaterThanOrEqual(2);
  });

  it('feeds shared MapEcologySnapshot directly into ForestField with matching heightFactor and weights', () => {
    const g = 48;
    const heights = new Float32Array(g * g).fill(220);
    const biomeMask = new Uint8Array(g * g).fill(BIOME_GRASS);
    const bankMask = new Uint8Array(g * g).fill(BANK_NONE);
    const bankWeight = new Uint8Array(g * g).fill(0);
    for (let z = 10; z < 38; z++) {
      for (let x = 10; x < 38; x++) biomeMask[z * g + x] = BIOME_FOREST;
    }

    const eco = computeMapEcology({
      heights,
      gridSize: g,
      sizeM: 2400,
      biomeMask,
      bankMask,
      bankWeight,
      lat: 47.0,
      lon: 11.5,
      treeLineM: 1900,
      outSize: 48,
    });
    const field = buildForestFieldFromBiomeMaskPure({
      biomeMask,
      bankMask,
      bankWeight,
      heights,
      activeWaterSurface: new Float32Array(g * g).fill(NaN),
      waterSdfSize: 0,
      gridSize: g,
      halfM: 1200,
      spacingM: 2400 / (g - 1),
      sizeM: 2400,
      lat: 47.0,
      lon: 11.5,
      treeLineM: 1900,
      ecology: eco,
    });
    expect(field.heightFactor).toBeDefined();
    expect(field.typeWeights).toBeDefined();
    expect(field.heightFactor!.length).toBe(field.size * field.size);
    expect(field.typeWeights!.length).toBe(field.size * field.size * FOREST_WEIGHT_COUNT);
    const midF = Math.floor(field.size / 2);
    expect(field.forestType![midF * field.size + midF]).toBe(eco.forestTypes[24 * 48 + 24]);
  });
});
