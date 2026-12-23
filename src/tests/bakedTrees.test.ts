import { describe, expect, it } from 'vitest';
import {
  bakeTreesForMap,
  buildAllImpostorBlocks,
  buildImpostorBlocksForCell,
  computeMapTreeSeed,
  computeTreeVisualSeed,
  decodeBakedTree,
  findBakedTreeById,
  IMPOSTOR_BLOCK_M,
  indexBakedTreeCells,
  resolveTreeTierWithHysteresis,
  TREE_CELL_M,
  TREE_FADE_HALF_M,
  TREE_HYSTERESIS_M,
  TREE_SPACING_M,
  TREE_TIER_BILLBOARD_END_M,
  TREE_TIER_NEAR_END_M,
} from '../terrain/bakedTrees';
import { sampleHeightfieldWorld } from '../terrain/heightfield';
import {
  DEFAULT_MAP_SLIDERS,
  MAP_DATA_VERSION,
  type BakedSunnyGladeSite,
  type GeneratedMapData,
  type SavedMapMeta,
} from '../terrain/mapTypes';
import { deserializeMapPayload, serializeMapPayload } from '../storage/mapStore';
import { SPECIES_BROADLEAF, SPECIES_CONIFER, SPECIES_NONE, type ForestField } from '../world/forestField';
import { computeGladeNormDist } from '../world/sunnyGlade';

interface SyntheticFixture {
  sizeM: number;
  halfM: number;
  gridSize: number;
  heights: Float32Array;
  activeWaterSurface: Float32Array;
  waterSdfSize: number;
  waterSdf: Float32Array;
  bankWeight: Uint8Array;
  forestField: ForestField;
  treeLineM: number;
  sunnyGlades: BakedSunnyGladeSite[];
  seed: number;
}

/**
 * Creates a deterministic 1600x1600 m map fixture containing:
 * - Wide flat forest plains (so we can walk >600 m inside a forest vista)
 * - A river channel running along x = -220 m (width ~60 m) with wet sandy banks
 * - A steep cliff ridge near z = -420 m (slope > 40 deg)
 * - An open meadow patch with zero forest density (x in [250..480], z in [250..480])
 * - A Sunny Glade clearing centered at (260, -140)
 */
function buildSyntheticFixture(): SyntheticFixture {
  const sizeM = 1600;
  const halfM = 800;
  const gridSize = 401; // 4 m spacing
  const total = gridSize * gridSize;

  const heights = new Float32Array(total);
  const activeWaterSurface = new Float32Array(total).fill(NaN);
  const waterSdfSize = gridSize;
  const waterSdf = new Float32Array(total).fill(200);
  const bankWeight = new Uint8Array(total);

  for (let gz = 0; gz < gridSize; gz++) {
    const wz = -halfM + (gz / (gridSize - 1)) * sizeM;
    for (let gx = 0; gx < gridSize; gx++) {
      const wx = -halfM + (gx / (gridSize - 1)) * sizeM;
      const idx = gz * gridSize + gx;

      // Base gentle rolling elevation around 120 m
      let h = 120 + Math.sin(wx * 0.008) * 3.5 + Math.cos(wz * 0.007) * 3.0;

      // Steep cliff band (>45 deg) across wz in [-460..-390], wx in [-120..120]
      if (wx >= -120 && wx <= 120 && wz >= -460 && wz <= -390) {
        h += ((wz + 460) / 70) * 95;
      } else if (wx >= -120 && wx <= 120 && wz > -390 && wz <= -320) {
        h += 95;
      }

      // River channel along wx = -220 m (half-width 30 m)
      const distRiver = Math.abs(wx - -220);
      waterSdf[idx] = Math.max(-30, distRiver - 30);
      if (distRiver <= 30) {
        h = 112;
        activeWaterSurface[idx] = 116;
      } else if (distRiver <= 52) {
        const bankT = 1 - (distRiver - 30) / 22;
        bankWeight[idx] = Math.round(bankT * 255);
      }

      heights[idx] = h;
    }
  }

  const fn = 128;
  const density = new Uint8Array(fn * fn);
  const species = new Uint8Array(fn * fn);
  const heightScale = new Uint8Array(fn * fn);
  const shrubDensity = new Uint8Array(fn * fn);
  const forestType = new Uint8Array(fn * fn);
  let forestCells = 0;

  for (let fz = 0; fz < fn; fz++) {
    const wz = -halfM + (fz / (fn - 1)) * sizeM;
    for (let fx = 0; fx < fn; fx++) {
      const wx = -halfM + (fx / (fn - 1)) * sizeM;
      const fi = fz * fn + fx;

      // Leave an open treeless meadow quadrant to verify empty 16 m impostor blocks produce nothing
      if (wx >= 260 && wx <= 540 && wz >= 260 && wz <= 540) {
        density[fi] = 0;
        species[fi] = SPECIES_NONE;
        heightScale[fi] = 0;
        continue;
      }

      density[fi] = 220;
      species[fi] = wx > 0 ? SPECIES_BROADLEAF : SPECIES_CONIFER;
      heightScale[fi] = 148;
      shrubDensity[fi] = 140;
      forestType[fi] = 1;
      forestCells++;
    }
  }

  const forestField: ForestField = {
    tile: { z: 0, x: 0, y: 0 },
    size: fn,
    density,
    species,
    heightScale,
    shrubDensity,
    forestType,
    coverage: forestCells / (fn * fn),
  };

  const sunnyGlades: BakedSunnyGladeSite[] = [
    {
      id: 0,
      cx: 260,
      cz: -140,
      radiusM: 48,
      aspect: 1.15,
      angle: 0.35,
      organic: true,
    },
  ];

  return {
    sizeM,
    halfM,
    gridSize,
    heights,
    activeWaterSurface,
    waterSdfSize,
    waterSdf,
    bankWeight,
    forestField,
    treeLineM: 1800,
    sunnyGlades,
    seed: computeMapTreeSeed(47.1234, 11.4321),
  };
}

describe('bakedTrees deterministic system', () => {
  it('places identical trees bit-for-bit across repeated bakes with the same seed', () => {
    const f = buildSyntheticFixture();
    const a = bakeTreesForMap({ ...f, spacingM: TREE_SPACING_M, cellSizeM: TREE_CELL_M });
    const b = bakeTreesForMap({ ...f, spacingM: TREE_SPACING_M, cellSizeM: TREE_CELL_M });

    expect(a.totalTrees).toBeGreaterThan(500);
    expect(a.totalTrees).toBe(b.totalTrees);
    expect(a.cells.length).toBe(b.cells.length);
    for (let i = 0; i < a.cells.length; i++) {
      expect(a.cells[i].cx).toBe(b.cells[i].cx);
      expect(a.cells[i].cz).toBe(b.cells[i].cz);
      expect(Array.from(a.cells[i].id)).toEqual(Array.from(b.cells[i].id));
      expect(Array.from(a.cells[i].localX)).toEqual(Array.from(b.cells[i].localX));
      expect(Array.from(a.cells[i].localZ)).toEqual(Array.from(b.cells[i].localZ));
      expect(Array.from(a.cells[i].species)).toEqual(Array.from(b.cells[i].species));
      expect(Array.from(a.cells[i].size)).toEqual(Array.from(b.cells[i].size));
    }
  });

  it('respects water, wet beaches, steep slopes, open meadows, and Sunny Glade clearings', () => {
    const f = buildSyntheticFixture();
    const baked = bakeTreesForMap({ ...f, spacingM: TREE_SPACING_M, cellSizeM: TREE_CELL_M });
    const heightAt = (wx: number, wz: number) => sampleHeightfieldWorld(f.heights, f.gridSize, f.sizeM, wx, wz);

    let sawUniqueIdCount = 0;
    const seenIds = new Set<number>();
    const glade = f.sunnyGlades[0];

    let duplicateIds = 0;
    let waterViolations = 0;
    let bankViolations = 0;
    let cliffViolations = 0;
    let meadowViolations = 0;
    let gladeViolations = 0;

    for (const cell of baked.cells) {
      for (let i = 0; i < cell.count; i++) {
        const t = decodeBakedTree(cell, i, baked.cellSizeM, baked.seed, heightAt);
        if (seenIds.has(t.id)) duplicateIds++;
        seenIds.add(t.id);
        sawUniqueIdCount++;

        // Never inside water channel (wx in [-250..-190])
        if (Math.abs(t.wx - -220) <= 30) waterViolations++;

        // Never on wet sandy/muddy bank inside 4 m clearance of channel edge
        const igx = Math.round(((t.wx + f.halfM) / f.sizeM) * (f.gridSize - 1));
        const igz = Math.round(((t.wz + f.halfM) / f.sizeM) * (f.gridSize - 1));
        const hIdx = igz * f.gridSize + igx;
        if (!Number.isNaN(f.activeWaterSurface[hIdx])) waterViolations++;
        if (f.bankWeight[hIdx] > 95) bankViolations++;

        // Never on steep cliff face
        if (t.wx >= -115 && t.wx <= 115 && t.wz >= -454 && t.wz <= -396) cliffViolations++;

        // Never inside open meadow
        if (t.wx >= 280 && t.wx <= 520 && t.wz >= 280 && t.wz <= 520) meadowViolations++;

        // Never inside Sunny Glade clearing core
        if (computeGladeNormDist(t.wx, t.wz, glade) < 0.88) gladeViolations++;
      }
    }

    expect(duplicateIds).toBe(0);
    expect(waterViolations).toBe(0);
    expect(bankViolations).toBe(0);
    expect(cliffViolations).toBe(0);
    expect(meadowViolations).toBe(0);
    expect(gladeViolations).toBe(0);
    expect(sawUniqueIdCount).toBe(baked.totalTrees);

    // Confirm empty 16 m blocks inside the open meadow produce ZERO impostors
    const allBlocks = buildAllImpostorBlocks(baked, heightAt);
    expect(allBlocks.length).toBeGreaterThan(0);
    for (const blk of allBlocks) {
      expect(blk.treeCount).toBeGreaterThan(0);
      expect(blk.treeIds.length).toBe(blk.treeCount);
      const inEmptyMeadow = blk.wx >= 290 && blk.wx <= 510 && blk.wz >= 290 && blk.wz <= 510;
      expect(inEmptyMeadow).toBe(false);
    }
  });

  it('keeps ID, position, height, width, species, and color identical across 600 m -> 300 m -> 50 m -> 0 m for 20 trees', () => {
    const f = buildSyntheticFixture();
    const baked = bakeTreesForMap({ ...f, spacingM: TREE_SPACING_M, cellSizeM: TREE_CELL_M });
    const heightAt = (wx: number, wz: number) => sampleHeightfieldWorld(f.heights, f.gridSize, f.sizeM, wx, wz);

    // Virtual observer starting at (-300, 0) looking east across flat forest (+X)
    const obsStartX = -520;
    const obsStartZ = 100;

    // Build Tier 3 impostors (same exact helper used by Preview3D and BakedTreeRenderer)
    const impostorBlocks = buildAllImpostorBlocks(baked, heightAt);
    const idToImpostor = new Map<number, typeof impostorBlocks[number]>();
    for (const blk of impostorBlocks) {
      for (const tid of blk.treeIds) {
        idToImpostor.set(tid, blk);
      }
    }

    // Pick 20 distinct baked trees located ~600 m (560–640 m) away from the starting observer
    interface PickedTree {
      id: number;
      wx: number;
      wy: number;
      wz: number;
      species: number;
      heightM: number;
      widthM: number;
      colorRgb: readonly [number, number, number];
      distStart: number;
    }
    const picked: PickedTree[] = [];
    for (const cell of baked.cells) {
      for (let i = 0; i < cell.count; i++) {
        const t = decodeBakedTree(cell, i, baked.cellSizeM, baked.seed, heightAt);
        const d = Math.hypot(t.wx - obsStartX, t.wz - obsStartZ);
        if (d >= 560 && d <= 640) {
          picked.push({
            id: t.id,
            wx: t.wx,
            wy: t.wy,
            wz: t.wz,
            species: t.species,
            heightM: t.heightM,
            widthM: t.widthM,
            colorRgb: t.colorRgb,
            distStart: d,
          });
          if (picked.length === 20) break;
        }
      }
      if (picked.length === 20) break;
    }

    expect(picked).toHaveLength(20);

    // Step observer from 600 m (impostor) -> 300 m (billboard) -> 50 m (full) -> 0 m (full)
    for (const ref of picked) {
      // At ~600 m: must be in Tier 3 impostor block containing its exact ID
      const tier600 = resolveTreeTierWithHysteresis(ref.distStart, undefined, TREE_TIER_NEAR_END_M, TREE_TIER_BILLBOARD_END_M, TREE_HYSTERESIS_M);
      expect(tier600).toBe('impostor');
      const blk = idToImpostor.get(ref.id);
      expect(blk).toBeDefined();
      expect(blk!.treeIds).toContain(ref.id);
      // Block bounds must cover the tree's height
      expect(blk!.wy + blk!.heightM).toBeGreaterThanOrEqual(ref.wy + ref.heightM - 1e-4);

      // Walk to 300 m: Tier 2 billboard must resolve the exact same baked tree
      const tier300 = resolveTreeTierWithHysteresis(300, tier600, TREE_TIER_NEAR_END_M, TREE_TIER_BILLBOARD_END_M, TREE_HYSTERESIS_M);
      expect(tier300).toBe('billboard');
      const at300 = findBakedTreeById(baked, ref.id, heightAt);
      expect(at300).not.toBeNull();
      expect(at300!.id).toBe(ref.id);
      expect(at300!.wx).toBe(ref.wx);
      expect(at300!.wy).toBe(ref.wy);
      expect(at300!.wz).toBe(ref.wz);
      expect(at300!.species).toBe(ref.species);
      expect(at300!.heightM).toBe(ref.heightM);
      expect(at300!.widthM).toBe(ref.widthM);
      expect(at300!.colorRgb).toEqual(ref.colorRgb);

      // Walk to 50 m: Tier 1 full tree with trunk & collision must be identical
      const tier50 = resolveTreeTierWithHysteresis(50, tier300, TREE_TIER_NEAR_END_M, TREE_TIER_BILLBOARD_END_M, TREE_HYSTERESIS_M);
      expect(tier50).toBe('full');
      const at50 = findBakedTreeById(baked, ref.id, heightAt);
      expect(at50).not.toBeNull();
      expect(at50!.id).toBe(ref.id);
      expect(at50!.wx).toBe(ref.wx);
      expect(at50!.wy).toBe(ref.wy);
      expect(at50!.wz).toBe(ref.wz);
      expect(at50!.species).toBe(ref.species);
      expect(at50!.heightM).toBe(ref.heightM);
      expect(at50!.widthM).toBe(ref.widthM);
      expect(at50!.colorRgb).toEqual(ref.colorRgb);

      // Walk right next to tree (0 m): still identical
      const tier0 = resolveTreeTierWithHysteresis(0, tier50, TREE_TIER_NEAR_END_M, TREE_TIER_BILLBOARD_END_M, TREE_HYSTERESIS_M);
      expect(tier0).toBe('full');
      const at0 = findBakedTreeById(baked, ref.id, heightAt);
      expect(at0!.id).toBe(ref.id);
      expect(at0!.wx).toBe(ref.wx);
      expect(at0!.wz).toBe(ref.wz);
    }
  });

  it('applies hysteresis around 150 m and 500 m boundaries to prevent flickering', () => {
    expect(resolveTreeTierWithHysteresis(155, 'full')).toBe('full');
    expect(resolveTreeTierWithHysteresis(159, 'full')).toBe('billboard');
    expect(resolveTreeTierWithHysteresis(145, 'billboard')).toBe('billboard');
    expect(resolveTreeTierWithHysteresis(141, 'billboard')).toBe('full');

    expect(resolveTreeTierWithHysteresis(506, 'billboard')).toBe('billboard');
    expect(resolveTreeTierWithHysteresis(509, 'billboard')).toBe('impostor');
    expect(resolveTreeTierWithHysteresis(494, 'impostor')).toBe('impostor');
    expect(resolveTreeTierWithHysteresis(491, 'impostor')).toBe('billboard');
  });

  it('removes chopped trees via removedTreeIds and drops empty 16 m impostor blocks on cell rebuild', () => {
    const f = buildSyntheticFixture();
    const baked = bakeTreesForMap({ ...f, spacingM: TREE_SPACING_M, cellSizeM: TREE_CELL_M });
    const heightAt = (wx: number, wz: number) => sampleHeightfieldWorld(f.heights, f.gridSize, f.sizeM, wx, wz);

    // Pick a populated cell and take 1 block inside it
    const cell = baked.cells[0];
    const beforeBlocks = buildImpostorBlocksForCell(cell, baked.cellSizeM, baked.seed, heightAt);
    expect(beforeBlocks.length).toBeGreaterThan(0);

    const targetBlock = beforeBlocks[0];
    const removedSet = new Set<number>(targetBlock.treeIds);
    const afterBlocks = buildImpostorBlocksForCell(cell, baked.cellSizeM, baked.seed, heightAt, removedSet);

    expect(afterBlocks.length).toBe(beforeBlocks.length - 1);
    for (const blk of afterBlocks) {
      for (const id of targetBlock.treeIds) {
        expect(blk.treeIds).not.toContain(id);
      }
    }

    // Double-check cell index helper agrees
    const map = indexBakedTreeCells(baked);
    expect(map.get(`${cell.cx},${cell.cz}`)).toBe(cell);
    expect(IMPOSTOR_BLOCK_M).toBe(16);
  });

  it('round-trips bakedTrees, removedTreeIds, and sunnyGlades through .psxmap v5 export/import', () => {
    const f = buildSyntheticFixture();
    const baked = bakeTreesForMap({ ...f, spacingM: 18, cellSizeM: TREE_CELL_M });
    expect(baked.totalTrees).toBeGreaterThan(100);

    const someRemoved = [baked.cells[0].id[0], baked.cells[0].id[1]];
    const previewSize = 4;
    const pTotal = previewSize * previewSize;

    const mapData: GeneratedMapData = {
      version: MAP_DATA_VERSION,
      params: {
        lat: 47.1234,
        lon: 11.4321,
        mapSizeKm: 2,
        ...DEFAULT_MAP_SLIDERS,
      },
      sizeM: f.sizeM,
      halfM: f.halfM,
      gridSize: 4,
      spacingM: 4,
      minElev: 100,
      maxElev: 200,
      originalHeights: new Float32Array(16).fill(120),
      heights: new Float32Array(16).fill(120),
      waterDepth: new Float32Array(16),
      activeWaterSurface: new Float32Array(16).fill(NaN),
      waterSdfSize: 0,
      waterSdf: new Float32Array(0),
      waterSdfLevel: new Float32Array(0),
      biomeMask: new Uint8Array(16).fill(1),
      bankMask: new Uint8Array(16),
      bankWeight: new Uint8Array(16),
      colorTintSize: 2,
      colorTintRgb: new Uint8Array(12).fill(128),
      rivers: [],
      lakes: [],
      waterEdits: [],
      riverOverrides: {},
      bakedTrees: baked,
      removedTreeIds: someRemoved,
      sunnyGlades: f.sunnyGlades,
      preview: {
        gridSize: previewSize,
        sizeM: f.sizeM,
        minElev: 100,
        maxElev: 200,
        heights: new Float32Array(pTotal).fill(120),
        waterSurface: new Float32Array(pTotal).fill(NaN),
        waterSdf: new Float32Array(pTotal).fill(1e6),
        waterSdfLevel: new Float32Array(pTotal).fill(NaN),
        biomeMask: new Uint8Array(pTotal).fill(1),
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
      id: 'test-map',
      name: 'Baked Tree Test Map',
      createdAt: 12345,
      version: MAP_DATA_VERSION,
      params: mapData.params,
      sizeM: mapData.sizeM,
      gridSize: mapData.gridSize,
      spacingM: mapData.spacingM,
      minElev: mapData.minElev,
      maxElev: mapData.maxElev,
    };

    expect(MAP_DATA_VERSION).toBe(10);
    const json = JSON.stringify(serializeMapPayload(meta, mapData));
    const parsed = deserializeMapPayload(json);

    expect(parsed.importedVersion).toBe(MAP_DATA_VERSION);
    expect(parsed.data.removedTreeIds).toEqual(someRemoved);
    expect(parsed.data.sunnyGlades).toEqual(f.sunnyGlades);
    expect(parsed.data.bakedTrees).toBeDefined();
    expect(parsed.data.bakedTrees!.totalTrees).toBe(baked.totalTrees);
    expect(parsed.data.bakedTrees!.cells.length).toBe(baked.cells.length);
    expect(Array.from(parsed.data.bakedTrees!.cells[0].id)).toEqual(Array.from(baked.cells[0].id));
    expect(Array.from(parsed.data.bakedTrees!.cells[0].localX)).toEqual(Array.from(baked.cells[0].localX));
    expect(Array.from(parsed.data.bakedTrees!.cells[0].localZ)).toEqual(Array.from(baked.cells[0].localZ));
    expect(Array.from(parsed.data.bakedTrees!.cells[0].species)).toEqual(Array.from(baked.cells[0].species));
    expect(Array.from(parsed.data.bakedTrees!.cells[0].size)).toEqual(Array.from(baked.cells[0].size));
  });

  it('derives deterministic per-tree brightness/hue/variant from ID and member-tree impostor profiles without changing cutoff distances', () => {
    expect(TREE_TIER_NEAR_END_M).toBe(150);
    expect(TREE_TIER_BILLBOARD_END_M).toBe(500);
    expect(TREE_HYSTERESIS_M).toBe(8);
    expect(TREE_FADE_HALF_M).toBeLessThanOrEqual(4);
    expect(TREE_FADE_HALF_M).toBeGreaterThan(0);

    const f = buildSyntheticFixture();
    const baked = bakeTreesForMap({ ...f, spacingM: TREE_SPACING_M, cellSizeM: TREE_CELL_M });
    const heightAt = (wx: number, wz: number) => sampleHeightfieldWorld(f.heights, f.gridSize, f.sizeM, wx, wz);

    const variantsSeen = new Set<number>();
    const sampleCell = baked.cells[0];
    for (let i = 0; i < Math.min(25, sampleCell.count); i++) {
      const a = decodeBakedTree(sampleCell, i, baked.cellSizeM, baked.seed, heightAt);
      const b = computeTreeVisualSeed(a.id, baked.seed);
      expect(a.visual).toEqual(b);
      expect([0, 1, 2]).toContain(a.visual.variantIndex);
      expect(a.visual.hueShift).toBeGreaterThanOrEqual(-0.045);
      expect(a.visual.hueShift).toBeLessThanOrEqual(0.045);
      expect(a.visual.brightnessMult).toBeGreaterThanOrEqual(0.88);
      expect(a.visual.brightnessMult).toBeLessThanOrEqual(1.12);
      variantsSeen.add(a.visual.variantIndex);
    }
    expect(variantsSeen.size).toBeGreaterThanOrEqual(2);

    const blocks = buildImpostorBlocksForCell(sampleCell, baked.cellSizeM, baked.seed, heightAt);
    expect(blocks.length).toBeGreaterThan(0);
    for (const blk of blocks) {
      expect(blk.hueShift).toBeGreaterThanOrEqual(-0.05);
      expect(blk.hueShift).toBeLessThanOrEqual(0.05);
      expect(blk.brightMult).toBeGreaterThanOrEqual(0.85);
      expect(blk.brightMult).toBeLessThanOrEqual(1.15);
      expect(blk.coniferFrac).toBeGreaterThanOrEqual(0);
      expect(blk.coniferFrac).toBeLessThanOrEqual(1);
      expect(blk.outlineSeed).toBeGreaterThanOrEqual(0);
      expect(blk.outlineSeed).toBeLessThan(1);
      expect(blk.heightSpread).toBeGreaterThanOrEqual(0.12);
      expect(blk.heightSpread).toBeLessThanOrEqual(0.85);
    }
  });
});
