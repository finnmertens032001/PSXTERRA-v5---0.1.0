import { describe, expect, it } from 'vitest';
import { createWorldOrigin, latLonToTileFloat, tileKey } from '../core/geo';
import type { RgbaImage } from '../data/types';
import { buildBiomeAndColorTemplate } from '../terrain/biomeMask';
import { buildFlowAnalysisFromGrid, buildRiversAndCarve } from '../terrain/flowHydrology';
import {
  BANK_NONE,
  BIOME_FOREST,
  BIOME_GRASS,
  BIOME_SAND,
  BIOME_WATER,
  DEFAULT_MAP_SLIDERS,
  MAP_DATA_VERSION,
} from '../terrain/mapTypes';
import { buildOuterLandscape } from '../terrain/outerLandscapeBuilder';
import { createDefaultOptions, loadOptions } from '../storage/optionsStore';
import { computeMapEcology, getBiomeViewColor } from '../world/biomeEcology';

function makeSlopedFlowAnalysis(size = 48, spanM = 20000) {
  const rawDem = new Float32Array(size * size);
  for (let z = 0; z < size; z++) {
    for (let x = 0; x < size; x++) {
      const nx = (x / (size - 1)) * 2 - 1;
      const nz = (z / (size - 1)) * 2 - 1;
      rawDem[z * size + x] = 420 - nz * 120 + Math.abs(nx) * 140;
    }
  }
  return buildFlowAnalysisFromGrid(rawDem, size, spanM);
}

describe('Opt-in water defaults, clearing fixes, and puddle filtering', () => {
  it('bumps MAP_DATA_VERSION to 9 and defaults autoRivers & seaLevelEnabled to OFF', () => {
    expect(MAP_DATA_VERSION).toBe(9);
    expect(DEFAULT_MAP_SLIDERS.autoRivers).toBe(false);
    expect(DEFAULT_MAP_SLIDERS.seaLevelEnabled).toBe(false);
  });

  it('produces zero water cells, zero shore textures, zero BIOME_WATER, and unmodified heights by default', () => {
    const analysis = makeSlopedFlowAnalysis(48, 20000);
    const g = 65;
    const sizeM = 3000;
    const spacingM = sizeM / (g - 1);
    const orig = new Float32Array(g * g);
    const biome = new Uint8Array(g * g);
    for (let z = 0; z < g; z++) {
      for (let x = 0; x < g; x++) {
        const i = z * g + x;
        const wx = -sizeM * 0.5 + x * spacingM;
        const wz = -sizeM * 0.5 + z * spacingM;
        orig[i] = 280 - (wz / 1000) * 35 + Math.abs(wx) * 0.08;
        // Inject stale BIOME_WATER pixels to confirm downstream systems never turn them into water
        biome[i] = x > 28 && x < 36 && z > 28 && z < 36 ? BIOME_WATER : (x < 32 ? BIOME_FOREST : BIOME_GRASS);
      }
    }

    const res = buildRiversAndCarve(
      analysis, orig, biome, g, sizeM, spacingM, 180, 420,
      { ...DEFAULT_MAP_SLIDERS },
    );

    expect(res.rivers.length).toBe(0);
    expect(res.lakes.length).toBe(0);
    expect(res.seaLevelY).toBeNull();
    expect(res.waterTiles?.length ?? 0).toBe(0);

    for (let i = 0; i < g * g; i++) {
      expect(res.heights[i]).toBe(orig[i]);
      expect(res.waterDepth[i]).toBe(0);
      expect(Number.isNaN(res.waterSurface[i])).toBe(true);
      expect(res.bankMask[i]).toBe(BANK_NONE);
      expect(res.bankWeight[i]).toBe(0);
    }

    const eco = computeMapEcology({
      heights: res.heights,
      gridSize: g,
      sizeM,
      biomeMask: biome,
      bankMask: res.bankMask,
      bankWeight: new Uint8Array(g * g),
      activeWaterSurface: res.waterSurface,
      lat: 47.0,
      lon: 10.5,
      treeLineM: 2200,
      outSize: 64,
    });
    for (let i = 0; i < eco.warpedBiomeMask.length; i++) {
      expect(eco.warpedBiomeMask[i]).not.toBe(BIOME_WATER);
    }

    // Stray BIOME_WATER without isWater must never render blue in Biome View
    const col = getBiomeViewColor(BIOME_WATER, BANK_NONE, 0, 0, 0, false);
    expect(col).not.toEqual([44, 98, 156]);

    // Outside landscape stays completely dry when autoRivers/sea/rivers are all off
    const outer = buildOuterLandscape({
      flowAnalysis: analysis,
      sizeM,
      halfM: sizeM * 0.5,
      gridSize: g,
      heights: res.heights,
      activeWaterSurface: res.waterSurface,
      biomeMask: biome,
      colorTintSize: 8,
      colorTintRgb: new Uint8Array(8 * 8 * 3).fill(128),
      rivers: [],
      seaLevelY: null,
      minElev: res.outMin,
      maxElev: res.outMax,
      sliders: { ...DEFAULT_MAP_SLIDERS },
      lat: 47.0,
      lon: 10.5,
      treeLineM: 2200,
    });
    for (let i = 0; i < outer.waterSurface.length; i++) {
      expect(Number.isFinite(outer.waterSurface[i])).toBe(false);
    }
  });

  it('treats satellite blue water pixels as unknown and fills with surrounding land biome (no low-alt sand fallback)', () => {
    const origin = createWorldOrigin(47.0, 10.5, 13);
    const { x: fx, y: fy } = latLonToTileFloat(origin.lat, origin.lon, origin.z);
    const cx = Math.floor(fx);
    const cy = Math.floor(fy);
    const tiles = new Map<string, RgbaImage>();
    const tw = 256;
    const th = 256;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const data = new Uint8ClampedArray(tw * th * 4);
        for (let py = 0; py < th; py++) {
          for (let px = 0; px < tw; px++) {
            const idx = (py * tw + px) * 4;
            const isCenterWater = dx === 0 && dy === 0 && px >= 96 && px <= 160 && py >= 96 && py <= 160;
            if (isCenterWater) {
              data[idx] = 20;
              data[idx + 1] = 65;
              data[idx + 2] = 140;
              data[idx + 3] = 255;
            } else {
              data[idx] = 48;
              data[idx + 1] = 74;
              data[idx + 2] = 42;
              data[idx + 3] = 255;
            }
          }
        }
        tiles.set(tileKey(origin.z, cx + dx, cy + dy), { width: tw, height: th, data });
      }
    }

    const g = 64;
    const heights = new Float32Array(g * g).fill(10); // Low altitude (< 4% norm)
    const res = buildBiomeAndColorTemplate(tiles, heights, g, 3000, 0, 500, origin);
    for (let i = 0; i < g * g; i++) {
      expect(res.biomeMask[i]).not.toBe(BIOME_WATER);
      expect(res.biomeMask[i]).not.toBe(BIOME_SAND);
    }
  });

  it('filters tiny shallow puddles (< 300 m² or < 0.3 m deep) and restores terrain heights', () => {
    const g = 41;
    const sizeM = 400; // spacingM = 10 m -> 1 cell = 100 m²
    const spacingM = sizeM / (g - 1);
    const orig = new Float32Array(g * g).fill(120);
    // Tiny 2-cell depression (200 m² < 300 m²) below sea level 119.5
    const c1 = 20 * g + 20;
    const c2 = 20 * g + 21;
    orig[c1] = 119.0;
    orig[c2] = 119.0;
    const biome = new Uint8Array(g * g).fill(BIOME_GRASS);

    const res = buildRiversAndCarve(
      null,
      orig,
      biome,
      g,
      sizeM,
      spacingM,
      118,
      125,
      { ...DEFAULT_MAP_SLIDERS, seaLevelEnabled: true, seaLevelOffsetM: 1.5 }, // sea = 119.5
    );
    expect(Number.isNaN(res.waterSurface[c1])).toBe(true);
    expect(Number.isNaN(res.waterSurface[c2])).toBe(true);
    expect(res.heights[c1]).toBe(orig[c1]);
    expect(res.heights[c2]).toBe(orig[c2]);
    expect(res.bankWeight[c1]).toBe(0);
  });

  it('toggling autoRivers ON carves rivers and turning it back OFF restores original heights and zero water', () => {
    const analysis = makeSlopedFlowAnalysis(48, 20000);
    const g = 65;
    const sizeM = 3000;
    const spacingM = sizeM / (g - 1);
    const orig = new Float32Array(g * g);
    const biome = new Uint8Array(g * g).fill(BIOME_GRASS);
    for (let z = 0; z < g; z++) {
      for (let x = 0; x < g; x++) {
        const wx = -sizeM * 0.5 + x * spacingM;
        const wz = -sizeM * 0.5 + z * spacingM;
        orig[z * g + x] = 420 - (wz / 1000) * 45 + Math.abs(wx) * 0.14;
      }
    }

    const onRes = buildRiversAndCarve(
      analysis, orig, biome, g, sizeM, spacingM, 200, 700,
      { ...DEFAULT_MAP_SLIDERS, autoRivers: true, riverDensity: 1.3 },
    );
    expect(onRes.rivers.length).toBeGreaterThan(0);

    const offRes = buildRiversAndCarve(
      analysis, orig, biome, g, sizeM, spacingM, 200, 700,
      { ...DEFAULT_MAP_SLIDERS, autoRivers: false, riverDensity: 1.3 },
    );
    expect(offRes.rivers.length).toBe(0);
    expect(offRes.waterTiles?.length ?? 0).toBe(0);
    for (let i = 0; i < g * g; i++) {
      expect(offRes.heights[i]).toBe(orig[i]);
      expect(Number.isNaN(offRes.waterSurface[i])).toBe(true);
      expect(offRes.bankWeight[i]).toBe(0);
    }
  });

  it('persists morningMist option without resetting saved fog or viewDistanceM', () => {
    const def = createDefaultOptions();
    expect(def.picture.morningMist).toBe(true);

    const store = new Map<string, string>();
    const prevStorage = (globalThis as { localStorage?: Storage }).localStorage;
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => void store.set(k, v),
        removeItem: (k: string) => void store.delete(k),
        clear: () => store.clear(),
      },
    });
    try {
      store.set('rtw_psx_options_v3', JSON.stringify({
        version: 2,
        graphics: { viewDistanceM: 7400 },
        picture: { fog: 0.75 },
      }));
      const parsed = loadOptions();
      expect(parsed.picture.morningMist).toBe(true);
      expect(parsed.picture.fog).toBe(0.75);
      expect(parsed.graphics.viewDistanceM).toBe(7400);

      store.set('rtw_psx_options_v3', JSON.stringify({
        ...def,
        picture: { ...def.picture, morningMist: false },
      }));
      expect(loadOptions().picture.morningMist).toBe(false);
    } finally {
      if (prevStorage === undefined) {
        delete (globalThis as { localStorage?: Storage }).localStorage;
      } else {
        Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: prevStorage });
      }
    }
  });
});
