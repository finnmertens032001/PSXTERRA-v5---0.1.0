/**
 * Pure forest density field & deterministic multi-band instance generator.
 * ZERO Three.js or DOM imports (unit-testable in Node).
 */

import { latLonToTileFloat, metersPerPixel, tileToLatLon, type TileCoord } from '../core/geo';
import { clamp, lerp, smoothstep } from '../core/math';
import { fbm2D, hash2D } from '../core/noise';
import { sampleDemBilinear } from '../data/elevation';
import { MASK_AGRICULTURAL, MASK_ARTIFICIAL } from '../data/naturalize';
import type { DemTile, OsmChunkData, RgbaImage } from '../data/types';
import {
  classifyForestType,
  computeEdgeDensityFactor,
  computeForestEdgeDistanceM,
  estimateTemperatureAndMoisture,
  FOREST_TYPE_NONE,
  FOREST_TYPE_SUNNY_GLADE,
  FOREST_WEIGHT_COUNT,
  type ForestTypeCode,
} from './biomeEcology';

export const FOREST_FIELD_SIZE = 128;

export const SPECIES_NONE = 0;
export const SPECIES_CONIFER = 1;
export const SPECIES_BROADLEAF = 2;
export const SPECIES_BIRCH = 3;
export const SPECIES_DWARF_PINE = 4;
export const SPECIES_PINE = 5;
export const SPECIES_WILLOW = 6;
export const SPECIES_AUTUMN_BROADLEAF = 7;
export const SPECIES_DEAD_TREE = 8;

export type ForestSpeciesCode =
  | typeof SPECIES_NONE
  | typeof SPECIES_CONIFER
  | typeof SPECIES_BROADLEAF
  | typeof SPECIES_BIRCH
  | typeof SPECIES_DWARF_PINE
  | typeof SPECIES_PINE
  | typeof SPECIES_WILLOW
  | typeof SPECIES_AUTUMN_BROADLEAF
  | typeof SPECIES_DEAD_TREE;

export type GroundFloraKind =
  | 'bush'
  | 'fern'
  | 'grass'
  | 'tallGrass'
  | 'dryTuft'
  | 'wildflower'
  | 'wildflowerCool'
  | 'stone'
  | 'reed'
  | 'sedge'
  | 'sapling'
  | 'mushroom'
  | 'fallenLog'
  | 'juniper'
  | 'heather'
  | 'blueberry'
  | 'alpineMoss'
  | 'lichenBoulder'
  | 'snowBush'
  | 'frostedGrass'
  | 'frozenSeedHead'
  | 'hardyWhiteFlower'
  | 'snowStone'
  | 'snowJuniper';

export interface ForestField {
  tile: TileCoord;
  size: number;
  /** 0..255 canopy density likelihood */
  density: Uint8Array;
  /** SPECIES_* code */
  species: Uint8Array;
  /** 0..255 encoded target tree height (4..35 m) */
  heightScale: Uint8Array;
  /** 0..255 undergrowth / shrub / edge density */
  shrubDensity: Uint8Array;
  /** Optional FOREST_TYPE_* classification per cell */
  forestType?: Uint8Array;
  /** Optional 0..255 edge-to-core tree height/age multiplier (young saplings at edge -> 1.0 mature core) */
  heightFactor?: Uint8Array;
  /** Optional 6-channel normalized forest-type weights per cell (0..255): [boreal, pineHeath, mixed, broadleaf, alpine, riparian] */
  typeWeights?: Uint8Array;
  /** Average forest coverage 0..1 */
  coverage: number;
}

export interface ForestFieldOptions {
  tile: TileCoord;
  satActive: RgbaImage;
  dem: DemTile;
  treeLineM: number;
  mask?: Uint8Array | null;
  osm?: OsmChunkData;
  excludeRoads?: boolean;
  excludeBuildings?: boolean;
}

export interface ForestSample {
  density: number; // 0..1
  species: ForestSpeciesCode;
  heightM: number;
  shrubDensity: number; // 0..1
  forestType?: ForestTypeCode;
  /** 0..1 edge-to-core height/age multiplier (1.0 when not provided) */
  heightFactor?: number;
  /** Optional 6-channel normalized forest-type weights [boreal, pineHeath, mixed, broadleaf, alpine, riparian] */
  typeWeights?: ArrayLike<number>;
  /** Approximate distance to water in meters (used to allow riparian willows/reeds closer to banks) */
  waterDistM?: number;
  /** Optional biome code (0=water, 1=forest, 2=grass, 3=rock, 4=soil, 5=sand) */
  biomeCode?: number;
  /** Optional bank code (0=none, 1=gravel, 2=sand, 3=mud, 4=rock, 5=reeds) */
  bankCode?: number;
  /** Optional 0..1 bank blend weight */
  bankWeight?: number;
  /** Optional 0..1 estimated moisture level */
  moisture?: number;
  /** Optional elev / treeLineM ratio */
  altRatio?: number;
  /** Optional local terrain slope in degrees */
  slopeDeg?: number;
  /** Optional 0..1 snow coverage (0 = snow-free, >0 = dusting/light/deep snow) */
  snowCoverage?: number;
  /** Optional 0..1 deep snow weight */
  snowDeep?: number;
}

export interface ForestInstance {
  wx: number;
  wz: number;
  species: ForestSpeciesCode;
  heightM: number;
  widthM: number;
  trunkRadiusM: number;
  yaw: number;
  isUndergrowth: boolean;
  groundKind?: GroundFloraKind;
  tilt?: number;
}

export function decodeTreeHeightM(code: number, species: ForestSpeciesCode): number {
  const t = clamp(code / 255, 0, 1);
  if (species === SPECIES_DWARF_PINE) {
    return lerp(2.8, 7.5, t);
  }
  if (species === SPECIES_BIRCH) {
    return lerp(8.0, 23.0, t);
  }
  if (species === SPECIES_WILLOW) {
    return lerp(7.5, 18.0, t);
  }
  if (species === SPECIES_PINE) {
    return lerp(11.0, 31.0, t);
  }
  if (species === SPECIES_DEAD_TREE) {
    return lerp(7.0, 22.0, t);
  }
  if (species === SPECIES_BROADLEAF || species === SPECIES_AUTUMN_BROADLEAF) {
    return lerp(10.0, 30.0, t);
  }
  return lerp(9.0, 35.0, t);
}

interface Pt2 {
  x: number;
  y: number;
}

function rasterizePolygon(
  grid: Uint8Array,
  size: number,
  outer: ReadonlyArray<Pt2>,
  inners: ReadonlyArray<ReadonlyArray<Pt2>> | undefined,
  value: number,
): void {
  if (outer.length < 3) return;
  let minY = size;
  let maxY = -1;
  for (let i = 0; i < outer.length; i++) {
    if (outer[i].y < minY) minY = outer[i].y;
    if (outer[i].y > maxY) maxY = outer[i].y;
  }
  const y0 = Math.max(0, Math.floor(minY));
  const y1 = Math.min(size - 1, Math.ceil(maxY));
  const rings: ReadonlyArray<Pt2>[] = inners && inners.length > 0 ? [outer, ...inners] : [outer];

  for (let py = y0; py <= y1; py++) {
    const sy = py + 0.5;
    const xs: number[] = [];
    for (let r = 0; r < rings.length; r++) {
      const poly = rings[r];
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const a = poly[i];
        const b = poly[j];
        if ((a.y <= sy && b.y > sy) || (b.y <= sy && a.y > sy)) {
          xs.push(a.x + ((sy - a.y) * (b.x - a.x)) / (b.y - a.y));
        }
      }
    }
    if (xs.length < 2) continue;
    xs.sort((a, b) => a - b);
    const row = py * size;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xStart = Math.max(0, Math.ceil(xs[k] - 0.5));
      const xEnd = Math.min(size - 1, Math.floor(xs[k + 1] - 0.5));
      for (let px = xStart; px <= xEnd; px++) {
        grid[row + px] = value;
      }
    }
  }
}

function rasterizeThickLine(
  grid: Uint8Array,
  size: number,
  pts: ReadonlyArray<Pt2>,
  radiusCells: number,
  value: number,
): void {
  if (pts.length < 2) return;
  const r2 = radiusCells * radiusCells;
  for (let i = 0; i < pts.length - 1; i++) {
    const ax = pts[i].x;
    const ay = pts[i].y;
    const bx = pts[i + 1].x;
    const by = pts[i + 1].y;
    const minX = Math.max(0, Math.floor(Math.min(ax, bx) - radiusCells));
    const maxX = Math.min(size - 1, Math.ceil(Math.max(ax, bx) + radiusCells));
    const minY = Math.max(0, Math.floor(Math.min(ay, by) - radiusCells));
    const maxY = Math.min(size - 1, Math.ceil(Math.max(ay, by) + radiusCells));
    const dx = bx - ax;
    const dy = by - ay;
    const lenSq = dx * dx + dy * dy;

    for (let py = minY; py <= maxY; py++) {
      const row = py * size;
      for (let px = minX; px <= maxX; px++) {
        let t = lenSq > 1e-6 ? ((px + 0.5 - ax) * dx + (py + 0.5 - ay) * dy) / lenSq : 0;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        const cx = ax + dx * t;
        const cy = ay + dy * t;
        const ddx = px + 0.5 - cx;
        const ddy = py + 0.5 - cy;
        if (ddx * ddx + ddy * ddy <= r2) {
          grid[row + px] = value;
        }
      }
    }
  }
}

function projectToGrid(
  pts: ReadonlyArray<{ lat: number; lon: number }>,
  tile: TileCoord,
  size: number,
): Pt2[] {
  const out = new Array<Pt2>(pts.length);
  for (let i = 0; i < pts.length; i++) {
    const tf = latLonToTileFloat(pts[i].lat, pts[i].lon, tile.z);
    out[i] = {
      x: (tf.x - tile.x) * size,
      y: (tf.y - tile.y) * size,
    };
  }
  return out;
}

/**
 * Computes a 128x128 per-chunk forest canopy density, species, height, and shrub field.
 */
export function computeForestField(opts: ForestFieldOptions): ForestField {
  const size = FOREST_FIELD_SIZE;
  const total = size * size;
  const { tile, satActive, dem, treeLineM, mask, osm } = opts;
  const excludeRoads = opts.excludeRoads ?? false;
  const excludeBuildings = opts.excludeBuildings ?? false;

  const density = new Uint8Array(total);
  const species = new Uint8Array(total);
  const heightScale = new Uint8Array(total);
  const shrubDensity = new Uint8Array(total);
  const forestType = new Uint8Array(total);

  // 1. Pre-rasterize OSM woodland, water, and active road/building exclusions
  const osmWood = new Uint8Array(total); // 1 = forest/wood, 2 = scrub
  const osmExcl = new Uint8Array(total); // 1 = water / road / building
  const centerLat = tileToLatLon(tile.x + 0.5, tile.y + 0.5, tile.z).lat;
  const tileSizeM = metersPerPixel(centerLat, tile.z) * 256;
  const cellM = tileSizeM / size;

  if (osm) {
    if (osm.woodland) {
      for (const w of osm.woodland) {
        const val = w.kind === 'scrub' ? 2 : 1;
        const outer = projectToGrid(w.polygon, tile, size);
        const inners = w.innerPolygons?.map((r) => projectToGrid(r, tile, size));
        rasterizePolygon(osmWood, size, outer, inners, val);
      }
    }
    for (const water of osm.water) {
      const pts = projectToGrid(water.points, tile, size);
      if (water.isArea && pts.length >= 4) {
        rasterizePolygon(osmExcl, size, pts, undefined, 1);
      } else {
        const radCells = Math.max(0.55, (water.kind === 'river' ? 14 : 6) / cellM);
        rasterizeThickLine(osmExcl, size, pts, radCells, 1);
      }
    }
    if (excludeRoads) {
      for (const road of osm.roads) {
        if (road.kind === 'track' || road.kind === 'path' || road.kind === 'footway') continue;
        const pts = projectToGrid(road.points, tile, size);
        const radCells = Math.max(0.45, 7 / cellM);
        rasterizeThickLine(osmExcl, size, pts, radCells, 1);
      }
    }
    if (excludeBuildings) {
      for (const bld of osm.buildings) {
        const pts = projectToGrid(bld.polygon, tile, size);
        rasterizePolygon(osmExcl, size, pts, undefined, 1);
      }
    }
  }

  // 2. Sample elevation & compute local slope, north-facing aspect, and valley concavity
  const elevGrid = new Float32Array(total);
  for (let cy = 0; cy < size; cy++) {
    const v = (cy + 0.5) / size;
    for (let cx = 0; cx < size; cx++) {
      const u = (cx + 0.5) / size;
      elevGrid[cy * size + cx] = sampleDemBilinear(dem, u, v);
    }
  }

  const rawDensity = new Float32Array(total);
  const rewildedCell = new Uint8Array(total);
  const mw = satActive.width;
  const mh = satActive.height;
  const satData = satActive.data;
  const hasMask = Boolean(mask && mask.length === mw * mh);

  for (let cy = 0; cy < size; cy++) {
    const y0 = Math.floor((cy * mh) / size);
    const y1 = Math.max(y0 + 1, Math.floor(((cy + 1) * mh) / size));
    const pyN = Math.max(0, cy - 1);
    const pyS = Math.min(size - 1, cy + 1);
    const dyM = Math.max(1, (pyS - pyN) * cellM);
    const ny2 = Math.max(0, cy - 2);
    const sy2 = Math.min(size - 1, cy + 2);

    for (let cx = 0; cx < size; cx++) {
      const idx = cy * size + cx;
      const elev = elevGrid[idx];
      if (elev >= treeLineM || osmExcl[idx]) continue;

      const pxW = Math.max(0, cx - 1);
      const pxE = Math.min(size - 1, cx + 1);
      const dxM = Math.max(1, (pxE - pxW) * cellM);
      const dhdx = (elevGrid[cy * size + pxE] - elevGrid[cy * size + pxW]) / dxM;
      // Note: Web Mercator y increases southward, so south - north gives +dhdz toward south
      const dhdz = (elevGrid[pyS * size + cx] - elevGrid[pyN * size + cx]) / dyM;
      const gradMag = Math.hypot(dhdx, dhdz);
      const slopeDeg = (Math.atan(gradMag) * 180) / Math.PI;
      if (slopeDeg >= 34) continue;

      // North-facing shaded slope: elevation rises to the south (dhdz > 0)
      const northFacing = gradMag > 0.08 ? clamp(dhdz / Math.max(0.08, gradMag), -1, 1) : 0;

      // Local concavity / valley boost vs surrounding 2-cell ring
      const wx2 = Math.max(0, cx - 2);
      const ex2 = Math.min(size - 1, cx + 2);
      const ringElev =
        (elevGrid[ny2 * size + cx] + elevGrid[sy2 * size + cx] + elevGrid[cy * size + wx2] + elevGrid[cy * size + ex2]) * 0.25;
      const valley = clamp((ringElev - elev) / 18, -0.5, 1.0);

      // Average satellite block & micro-texture inside cell
      const x0 = Math.floor((cx * mw) / size);
      const x1 = Math.max(x0 + 1, Math.floor(((cx + 1) * mw) / size));
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let lumSum = 0;
      let lumSqSum = 0;
      let cnt = 0;
      let rewildVotes = 0;
      let waterVotes = 0;
      let snowVotes = 0;

      for (let sy = y0; sy < y1; sy++) {
        const sRow = sy * mw;
        for (let sx = x0; sx < x1; sx++) {
          const sIdx = sRow + sx;
          const o = sIdx * 4;
          const r = satData[o];
          const g = satData[o + 1];
          const b = satData[o + 2];
          const lum = r * 0.299 + g * 0.587 + b * 0.114;
          const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
          const minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
          const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

          rSum += r;
          gSum += g;
          bSum += b;
          lumSum += lum;
          lumSqSum += lum * lum;
          cnt++;

          if (b > g + 5 && b > r + 12 && lum < 145) waterVotes++;
          if (lum > 180 && b >= r - 3 && sat < 0.19) snowVotes++;

          if (hasMask && mask) {
            const cls = mask[sIdx];
            if (cls === MASK_AGRICULTURAL || (cls === MASK_ARTIFICIAL && !excludeRoads && !excludeBuildings)) {
              rewildVotes++;
            } else if (cls === MASK_ARTIFICIAL) {
              waterVotes++; // blocked active urban footprint
            }
          }
        }
      }

      if (cnt === 0) continue;
      if (waterVotes / cnt > 0.4 || snowVotes / cnt > 0.45) continue;

      const inv = 1 / cnt;
      const r = rSum * inv;
      const g = gSum * inv;
      const b = bSum * inv;
      const lum = lumSum * inv;
      const texStd = Math.sqrt(Math.max(0, lumSqSum * inv - lum * lum));
      const exg = 2 * g - r - b;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const isRewilded = rewildVotes * inv > 0.45;
      if (isRewilded) rewildedCell[idx] = 1;

      // Global deterministic tile-continuous noise for natural clearings & stand patchiness
      const gnx = tile.x + (cx + 0.5) / size;
      const gny = tile.y + (cy + 0.5) / size;
      const standNoise = fbm2D(gnx * 9.5, gny * 9.5, 3, 4103);
      const clearingNoise = fbm2D(gnx * 16.0, gny * 16.0, 3, 4211);

      // Satellite forest likelihood
      let satCanopy = 0;
      const isGreenish = g >= r * 0.93 && g >= b * 1.03 && sat > 0.07;
      if (isGreenish && exg > 4) {
        const darknessScore = clamp((108 - lum) / 62, 0, 1);
        const greenScore = clamp((exg - 6) / 38, 0, 1);
        const texScore = clamp((texStd - 2.5) / 11, 0, 1);
        satCanopy = clamp(0.18 + darknessScore * 0.48 + greenScore * 0.24 + texScore * 0.16, 0, 1);
        // Lighter smooth green fields look more like meadow than closed forest
        if (lum > 106 && texStd < 6.5) satCanopy *= 0.35;
      }

      let d = satCanopy;
      let shrub = isGreenish ? clamp(0.22 + (1 - satCanopy) * 0.35, 0.1, 0.65) : 0.06;

      // OSM woodland overlay
      if (osmWood[idx] === 1) {
        d = Math.max(d, 0.72 + standNoise * 0.24);
      } else if (osmWood[idx] === 2) {
        d = Math.max(d * 0.6, 0.18 + standNoise * 0.22);
        shrub = Math.max(shrub, 0.68);
      }

      // Rewilded fields/towns start as scrubby meadow rather than solid forest
      if (isRewilded && osmWood[idx] !== 1) {
        d = clamp(0.08 + standNoise * 0.18, 0.04, 0.28);
        shrub = clamp(0.38 + clearingNoise * 0.42, 0.28, 0.85);
      }

      // Natural clearings inside dense stands (organic glades)
      if (d > 0.45 && clearingNoise < 0.22 && osmWood[idx] !== 1) {
        const gladeFade = clearingNoise / 0.22;
        d *= 0.15 + gladeFade * 0.65;
        shrub = Math.max(shrub, 0.58 * (1 - gladeFade));
      }

      // Aspect & valley modifiers
      if (d > 0.06) {
        d += northFacing * 0.10 + valley * 0.12;
      }

      // Slope thinning above 25 deg down to 0 at 34 deg
      if (slopeDeg > 25) {
        const slopeFade = clamp(1 - (slopeDeg - 25) / 9, 0, 1);
        d *= slopeFade;
        shrub *= clamp(1 - (slopeDeg - 26) / 8, 0, 1);
      }

      // Subalpine krummholz & treeline tapering
      const altRatio = elev / Math.max(1, treeLineM);
      if (altRatio > 0.82) {
        const treeFade = clamp(1 - (altRatio - 0.82) / 0.18, 0, 1);
        d *= 0.25 + treeFade * 0.75;
        shrub = Math.max(shrub, (1 - treeFade) * 0.55) * clamp(1 - (altRatio - 0.94) / 0.06, 0, 1);
      }

      rawDensity[idx] = clamp(d, 0, 1);
      shrubDensity[idx] = Math.round(clamp(shrub, 0, 1) * 255);

      // Species selection by climate (latitude + altitude + aspect + moisture) & coherent stand noise
      const altRatioClamped = clamp(altRatio, 0, 1.2);
      const climate = estimateTemperatureAndMoisture({
        absLat: Math.abs(centerLat),
        altRatio: altRatioClamped,
        northFacing,
        valley,
        slopeDeg,
        noise: standNoise,
      });
      const fType = rawDensity[idx] > 0.05
        ? classifyForestType({
            tempNorm: climate.tempNorm,
            moistureNorm: climate.moistureNorm,
            altRatio: altRatioClamped,
            noise: standNoise,
          })
        : FOREST_TYPE_NONE;
      forestType[idx] = fType;

      let sp: ForestSpeciesCode = SPECIES_NONE;
      if (rawDensity[idx] > 0.05 || shrub > 0.25) {
        if (altRatio >= 0.84) {
          sp = standNoise > 0.74 && altRatio < 0.92 ? SPECIES_CONIFER : SPECIES_DWARF_PINE;
        } else if (altRatio >= 0.54) {
          sp = standNoise > 0.84 && lum > 76 ? SPECIES_BIRCH : SPECIES_CONIFER;
        } else if (altRatio >= 0.30) {
          // Mid-altitude mixed forest
          if (northFacing > 0.28 || lum < 64 || standNoise < 0.42) sp = SPECIES_CONIFER;
          else if (standNoise > 0.72 || lum > 88) sp = SPECIES_BIRCH;
          else sp = SPECIES_BROADLEAF;
        } else {
          // Lowland broadleaf + birch groves + dark north-slope spruce pockets
          if ((northFacing > 0.35 && standNoise < 0.32) || lum < 52) sp = SPECIES_CONIFER;
          else if (standNoise > 0.68 || lum > 84) sp = SPECIES_BIRCH;
          else if (climate.moistureNorm < 0.32 && standNoise < 0.58) sp = SPECIES_PINE;
          else sp = SPECIES_BROADLEAF;
        }
      }
      species[idx] = sp;

      // Tree height variation (tallest in sheltered mid/low valleys, shorter near ridges & treeline)
      const siteFertility = clamp(0.55 + valley * 0.30 + standNoise * 0.28 - Math.max(0, slopeDeg - 18) * 0.015, 0.12, 1.0);
      const treelineClamp = altRatio > 0.72 ? clamp(1 - (altRatio - 0.72) / 0.28, 0.15, 1) : 1.0;
      const hNorm = clamp(siteFertility * treelineClamp, 0.05, 1.0);
      heightScale[idx] = Math.round(hNorm * 255);
    }
  }

  // 3. Second pass: bleed surrounding forest into small rewilded openings & boost forest-edge shrubs
  const smoothDensity = new Float32Array(rawDensity);
  let densitySum = 0;

  for (let cy = 0; cy < size; cy++) {
    for (let cx = 0; cx < size; cx++) {
      const idx = cy * size + cx;
      if (osmExcl[idx] || elevGrid[idx] >= treeLineM) continue;

      let nSum = 0;
      let nCnt = 0;
      let coniferVotes = 0;
      let broadVotes = 0;
      for (let dy = -3; dy <= 3; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= size) continue;
        for (let dx = -3; dx <= 3; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= size) continue;
          const ni = ny * size + nx;
          nSum += rawDensity[ni];
          nCnt++;
          if (species[ni] === SPECIES_CONIFER) coniferVotes++;
          else if (species[ni] === SPECIES_BROADLEAF) broadVotes++;
        }
      }
      const avgNeighbor = nCnt > 0 ? nSum / nCnt : 0;

      // If a rewilded clearing sits surrounded by dense natural woods, forest encroaches naturally
      if (rewildedCell[idx] && avgNeighbor > 0.44) {
        const bled = Math.max(rawDensity[idx], avgNeighbor * 0.78);
        smoothDensity[idx] = bled;
        if (species[idx] === SPECIES_NONE) {
          species[idx] = coniferVotes >= broadVotes ? SPECIES_CONIFER : SPECIES_BROADLEAF;
        }
      }

      // Irregular forest edges get extra undergrowth shrubs
      const curD = smoothDensity[idx];
      if (curD >= 0.14 && curD <= 0.48 && avgNeighbor > 0.35) {
        const edgeShrub = Math.min(255, Math.max(shrubDensity[idx], Math.round((0.55 + (0.48 - curD)) * 230)));
        shrubDensity[idx] = edgeShrub;
      }

      const byteD = Math.round(clamp(smoothDensity[idx], 0, 1) * 255);
      density[idx] = byteD;
    }
  }

  // 4. Edge-to-core distance transform: forests thin dynamically toward open edges
  const isForestMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    isForestMask[i] = density[i] >= 52 && !rewildedCell[i] ? 1 : 0;
  }
  const edgeDistM = computeForestEdgeDistanceM(isForestMask, size, cellM);
  for (let i = 0; i < total; i++) {
    if (isForestMask[i]) {
      const edgeMult = computeEdgeDensityFactor(edgeDistM[i], 68);
      const scaled = (density[i] / 255) * edgeMult;
      density[i] = Math.round(clamp(scaled, 0, 1) * 255);
      // Undergrowth stays rich in forest interiors and forms a shrubby skirt along edges
      if (edgeMult > 0.55) {
        shrubDensity[i] = Math.max(shrubDensity[i], Math.round(clamp(0.50 + edgeMult * 0.40, 0, 1) * 255));
      } else {
        shrubDensity[i] = Math.max(shrubDensity[i], Math.round(clamp(0.45 + (1 - edgeMult) * 0.28, 0, 1) * 255));
      }
    }
    densitySum += density[i] / 255;
  }

  return {
    tile,
    size,
    density,
    species,
    heightScale,
    shrubDensity,
    forestType,
    coverage: densitySum / total,
  };
}

/**
 * Samples a ForestField bilinearly for continuous density & nearest valid species at normalized chunk UVs.
 */
export function sampleForestFieldUV(
  field: ForestField,
  u: number,
  v: number,
  outWeights?: Float32Array | number[],
): ForestSample {
  const n = field.size;
  const fx = clamp(u, 0, 1) * (n - 1);
  const fy = clamp(v, 0, 1) * (n - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(n - 1, x0 + 1);
  const y1 = Math.min(n - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const i00 = y0 * n + x0;
  const i10 = y0 * n + x1;
  const i01 = y1 * n + x0;
  const i11 = y1 * n + x1;

  const bilerp = (arr: Uint8Array) =>
    lerp(lerp(arr[i00], arr[i10], tx), lerp(arr[i01], arr[i11], tx), ty) / 255;

  const density = bilerp(field.density);
  const shrubDensity = bilerp(field.shrubDensity);
  const nx = Math.round(fx);
  const ny = Math.round(fy);
  const ni = ny * n + nx;

  let sp = field.species[ni] as ForestSpeciesCode;
  if (sp === SPECIES_NONE && density > 0.04) {
    const candidates = [field.species[i00], field.species[i10], field.species[i01], field.species[i11]];
    for (let k = 0; k < candidates.length; k++) {
      if (candidates[k] !== SPECIES_NONE) {
        sp = candidates[k] as ForestSpeciesCode;
        break;
      }
    }
  }
  const h00 = field.heightScale[i00] || 128;
  const h10 = field.heightScale[i10] || 128;
  const h01 = field.heightScale[i01] || 128;
  const h11 = field.heightScale[i11] || 128;
  const hCode = Math.round(lerp(lerp(h00, h10, tx), lerp(h01, h11, tx), ty)) || 128;
  const heightFactor = field.heightFactor ? bilerp(field.heightFactor) : 1.0;
  let typeWeights: ArrayLike<number> | undefined;
  if (field.typeWeights && field.typeWeights.length === n * n * FOREST_WEIGHT_COUNT) {
    const buf = outWeights ?? new Array<number>(FOREST_WEIGHT_COUNT);
    typeWeights = buf;
    const o00 = i00 * FOREST_WEIGHT_COUNT;
    const o10 = i10 * FOREST_WEIGHT_COUNT;
    const o01 = i01 * FOREST_WEIGHT_COUNT;
    const o11 = i11 * FOREST_WEIGHT_COUNT;
    for (let k = 0; k < FOREST_WEIGHT_COUNT; k++) {
      buf[k] =
        lerp(
          lerp(field.typeWeights[o00 + k], field.typeWeights[o10 + k], tx),
          lerp(field.typeWeights[o01 + k], field.typeWeights[o11 + k], tx),
          ty,
        ) / 255;
    }
  }
  const fType = field.forestType ? (field.forestType[ni] as ForestTypeCode) : FOREST_TYPE_NONE;
  const baseH = decodeTreeHeightM(hCode, sp);
  return {
    density,
    species: sp,
    heightM: field.heightFactor ? Math.max(1.8, baseH * heightFactor) : baseH,
    shrubDensity,
    forestType: fType,
    heightFactor,
    typeWeights,
  };
}

export interface GenerateCellParams {
  cellX: number;
  cellZ: number;
  cellSizeM: number;
  band: 'near' | 'mid';
  densityScale: number;
  maxInstances: number;
  /** Optional deterministic map seed so ground cover & flower clusters are identical every visit */
  seed?: number;
  sampleAt: (wx: number, wz: number) => ForestSample | null;
}

/**
 * Deterministically generates NEAR individual trees/undergrowth or MID tree-clump billboards
 * for a world-aligned streaming cell using hash-jittered grids.
 */
export function generateCellInstances(params: GenerateCellParams): ForestInstance[] {
  const { cellX, cellZ, cellSizeM, band, densityScale, maxInstances, sampleAt } = params;
  if (densityScale <= 0.01 || maxInstances <= 0) return [];
  const mapSeed = (params.seed ?? 0) | 0;

  const out: ForestInstance[] = [];
  const minX = cellX * cellSizeM;
  const minZ = cellZ * cellSizeM;

  // Dense NEAR stand: ~2.1m base spacing (~1 tree per 4.4 m^2 at density=1), scaled smoothly with densityScale
  // MID band: ~14m clump spacing (each clump depicts 5-10 trees)
  const baseStep = band === 'near' ? 2.15 / Math.sqrt(clamp(densityScale, 0.25, 2.0)) : 14.0 / Math.sqrt(clamp(densityScale, 0.3, 1.8));
  const cols = Math.max(1, Math.round(cellSizeM / baseStep));
  const step = cellSizeM / cols;
  const seedBase = (band === 'near' ? 7103 : 8209) + ((mapSeed & 0x3fff) * 13);
  const patchSeed = 9109 + (mapSeed & 0xffff);
  const dScaleClamped = clamp(densityScale, 0.0, 1.5);

  for (let gz = 0; gz < cols; gz++) {
    for (let gx = 0; gx < cols; gx++) {
      if (out.length >= maxInstances) return out;

      const hx = cellX * 397 + gx;
      const hz = cellZ * 397 + gz;
      const jx = hash2D(hx, hz, seedBase + 1);
      const jz = hash2D(hx, hz, seedBase + 3);
      const wx = minX + (gx + 0.04 + jx * 0.92) * step;
      const wz = minZ + (gz + 0.04 + jz * 0.92) * step;

      const sample = sampleAt(wx, wz);
      if (!sample) continue;

      const isGladeClearing = sample.forestType === FOREST_TYPE_SUNNY_GLADE;
      const wDist = sample.waterDistM;
      const biome = sample.biomeCode;
      // Never place anything in water (either BIOME_WATER or negative/near-zero signed water distance)
      const isWater = biome === 0 || (wDist !== undefined && wDist < 0.8);
      if (isWater) continue;

      // MID band only handles legacy streamed tree clumps (requires tree species)
      if (band === 'mid' && sample.species === SPECIES_NONE) continue;

      const keepRoll = hash2D(hx, hz, seedBase + 7);
      const dTarget = band === 'near' ? sample.density : Math.min(1, sample.density * 1.15);
      // Steeper power curve makes sparse forest edges genuinely open (few trees) while
      // deep cores (d >= 0.85) stay thick and immersive.
      const prob = sample.species === SPECIES_NONE || isGladeClearing
        ? 0
        : clamp(Math.pow(dTarget, 1.38) * (band === 'near' ? 0.96 : 0.94), 0, 0.98);

      if (sample.species === SPECIES_NONE || isGladeClearing || keepRoll > prob) {
        // Ground cover is completely INDEPENDENT of tree species so meadows, clearings,
        // forest edges, riverbanks, and alpine slopes all come alive deterministically.
        if (band === 'near' && out.length < maxInstances) {
          const groundRoll = hash2D(hx, hz, seedBase + 17);
          const varS = hash2D(hx, hz, seedBase + 23);
          const varT = hash2D(hx, hz, seedBase + 29);
          const varU = hash2D(hx, hz, seedBase + 37);

          const slopeDeg = sample.slopeDeg ?? 0;
          if (slopeDeg > 37) continue; // Sheer rock faces stay bare

          const altRatio = sample.altRatio ?? 0.25;
          const moisture = sample.moisture ?? clamp(0.45 + sample.density * 0.2, 0, 1);
          const bankCode = sample.bankCode ?? 0;
          const bankWeight = sample.bankWeight ?? 0;
          const isWetBank =
            (bankWeight > 0.28 && (bankCode === 5 || bankCode === 3)) ||
            (wDist !== undefined && wDist >= 0.8 && wDist < 8.5 && (bankCode === 5 || bankCode === 3 || moisture > 0.58));
          const isDryBank = bankWeight > 0.35 && (bankCode === 1 || bankCode === 2 || bankCode === 4);
          const isRock = biome === 3 || slopeDeg > 28;
          const isSand = biome === 5;
          const isSoil = biome === 4;
          const isForestCore = sample.density > 0.45;
          const isForestEdge = sample.density > 0.08 && sample.density <= 0.45;

          const pushGround = (gk: GroundFloraKind, h: number, w: number, sp?: ForestSpeciesCode, tilt = 0) => {
            out.push({
              wx,
              wz,
              species: sp ?? sample.species,
              heightM: h,
              widthM: w,
              trunkRadiusM: 0,
              yaw: varS * Math.PI * 2,
              isUndergrowth: true,
              groundKind: gk,
              tilt,
            });
          };

          // 0. Snowy biome & dusting transition (zero summer flowers, mushrooms, or ferns in light/deep snow)
          const snowCov = sample.snowCoverage ?? 0;
          const snowDeep = sample.snowDeep ?? 0;
          if (snowCov > 0.08 && !isWetBank) {
            const snowKeepProb = clamp(lerp(0.66, 0.34, snowDeep) * dScaleClamped, 0.0, 0.78);
            const swapToSnow = snowDeep > 0.25 || varU < smoothstep(0.08, 0.56, snowCov);
            if (swapToSnow) {
              if (groundRoll < snowKeepProb && slopeDeg < 34) {
                if (isForestCore && varT > 0.89 && slopeDeg < 22) {
                  pushGround('fallenLog', 0.30 + varS * 0.22, 2.8 + varS * 3.8, undefined, (varS - 0.5) * 0.08);
                } else if (varT > 0.82) {
                  pushGround('snowStone', 0.34 + varS * 0.42, 0.68 + varS * 0.72);
                } else if (varT > 0.66 && !isRock) {
                  pushGround('snowJuniper', 0.44 + varS * 0.36, 1.05 + varS * 0.82);
                } else if (varT > 0.50 && !isRock) {
                  pushGround('snowBush', 0.72 + varS * 0.58, 1.15 + varS * 0.90);
                } else if (varT > 0.44 && snowDeep < 0.68 && slopeDeg < 22) {
                  pushGround('hardyWhiteFlower', 0.28 + varS * 0.18, 0.56 + varS * 0.34);
                } else if (varT > 0.22) {
                  pushGround('frozenSeedHead', 0.42 + varS * 0.34, 0.64 + varS * 0.44);
                } else if (snowDeep < 0.85 || varT > 0.08) {
                  pushGround('frostedGrass', 0.30 + varS * 0.24, 0.64 + varS * 0.44);
                }
              }
              continue;
            }
          }

          // 1. Sunny Glade clearing: lush wildflower meadow with clustered warm/cool flowers & grass
          if (isGladeClearing) {
            const gladeProb = clamp((0.68 + sample.shrubDensity * 0.24) * dScaleClamped, 0.0, 0.94);
            if (groundRoll < gladeProb) {
              const flKindNoise = fbm2D(wx * 0.018, wz * 0.018, 2, patchSeed + 613);
              if (varT > 0.44) {
                const useCool = flKindNoise > 0.56 || (flKindNoise > 0.46 && varU > 0.5);
                pushGround(useCool ? 'wildflowerCool' : 'wildflower', 0.44 + varS * 0.36, 0.86 + varS * 0.62);
              } else if (varT > 0.18) {
                pushGround('grass', 0.42 + varS * 0.38, 0.88 + varS * 0.66);
              } else if (varT > 0.05) {
                pushGround('tallGrass', 0.66 + varS * 0.48, 1.02 + varS * 0.72);
              } else {
                pushGround('bush', 0.88 + varS * 0.70, 1.35 + varS * 1.05);
              }
            }
            continue;
          }

          // 2. Wet riverbanks & calm reed shallows (strictly outside water)
          if (isWetBank) {
            const reedProb = clamp((0.46 + moisture * 0.28) * dScaleClamped, 0.0, 0.80);
            if (groundRoll < reedProb) {
              if (varT > 0.42) pushGround('reed', 1.15 + varS * 0.95, 0.85 + varS * 0.65);
              else if (varT > 0.14) pushGround('sedge', 0.62 + varS * 0.44, 0.95 + varS * 0.62);
              else pushGround('stone', 0.32 + varS * 0.28, 0.62 + varS * 0.52);
            }
            continue;
          }

          // 3. Living Carpathian subalpine & alpine flora (strictly gated above wavy altRatio >= 0.84; cliffs stay bare)
          if (!isSand && !isDryBank && altRatio >= 0.84 && !isForestCore && slopeDeg < 34) {
            const patchN = fbm2D(wx * 0.022, wz * 0.022, 2, patchSeed + 833);
            const shrubCluster = fbm2D(wx * 0.036, wz * 0.036, 2, patchSeed + 857);
            const flCluster = fbm2D(wx * 0.048, wz * 0.048, 2, patchSeed + 877);
            const isSummit = altRatio >= 1.00;
            const rockPenalty = slopeDeg > 28 ? 0.55 : isRock ? 0.72 : 1.0;

            if (!isSummit) {
              // Subalpine zone: patches of juniper, heather, blueberry shrubs with grass & moss between
              const subProb = clamp((0.68 + shrubCluster * 0.18) * rockPenalty * dScaleClamped, 0.0, 0.88);
              if (groundRoll < subProb) {
                if (shrubCluster > 0.48 && slopeDeg < 29) {
                  if (varT > 0.64) pushGround('juniper', 0.58 + varS * 0.56, 1.35 + varS * 1.15);
                  else if (varT > 0.36) pushGround('heather', 0.34 + varS * 0.28, 0.78 + varS * 0.56);
                  else if (varT > 0.14) pushGround('blueberry', 0.36 + varS * 0.28, 0.80 + varS * 0.58);
                  else pushGround('bush', 0.76 + varS * 0.56, 1.18 + varS * 0.86);
                } else if (varT > 0.90) {
                  pushGround('lichenBoulder', 0.44 + varS * 0.52, 0.76 + varS * 0.82);
                } else if (varT > 0.78) {
                  pushGround('alpineMoss', 0.18 + varS * 0.16, 0.68 + varS * 0.54);
                } else if (varT > 0.44) {
                  pushGround('dryTuft', 0.34 + varS * 0.30, 0.68 + varS * 0.52);
                } else {
                  pushGround('grass', 0.32 + varS * 0.26, 0.70 + varS * 0.48);
                }
              }
            } else {
              // Alpine & summit zone: short meadow grass, dry golden-brown tufts, moss, small flowers, lichen boulders
              const alpProb = clamp((0.66 + (1 - slopeDeg / 42) * 0.16) * rockPenalty * dScaleClamped, 0.0, 0.86);
              if (groundRoll < alpProb) {
                if (varT > 0.87) {
                  pushGround('lichenBoulder', 0.42 + varS * 0.58, 0.74 + varS * 0.94);
                } else if (varT > 0.81) {
                  pushGround('stone', 0.28 + varS * 0.30, 0.56 + varS * 0.54);
                } else if (varT > 0.68) {
                  pushGround('alpineMoss', 0.16 + varS * 0.16, 0.66 + varS * 0.56);
                } else if (flCluster > 0.64 && varT > 0.52 && slopeDeg < 24) {
                  const useCool = patchN > 0.52;
                  pushGround(useCool ? 'wildflowerCool' : 'wildflower', 0.26 + varS * 0.20, 0.56 + varS * 0.38);
                } else if (varT > 0.26 || patchN > 0.58) {
                  pushGround('dryTuft', 0.30 + varS * 0.28, 0.66 + varS * 0.48);
                } else {
                  pushGround('grass', 0.28 + varS * 0.24, 0.66 + varS * 0.46);
                }
              }
            }
            continue;
          }

          // 3b. Sparse lowland rock, sand, and dry banks
          if (isRock || isSand || isDryBank) {
            const sparseBase = isSand ? 0.10 : isDryBank ? 0.14 : 0.18;
            const sparseProb = clamp(sparseBase * dScaleClamped, 0.0, 0.34);
            if (groundRoll < sparseProb) {
              if (varT > 0.52) pushGround('stone', 0.30 + varS * 0.36, 0.58 + varS * 0.62);
              else if (varT > 0.16) pushGround('dryTuft', 0.36 + varS * 0.34, 0.72 + varS * 0.56);
              else if (!isSand && slopeDeg < 22) pushGround('grass', 0.34 + varS * 0.26, 0.68 + varS * 0.44);
            }
            continue;
          }

          // 4. Deep forest floor: ferns, mushrooms, fallen logs/branches, tall grass, shrubs & mossy stones
          //    (leaf/needle litter & moss are painted in the ground shader from baked tree positions)
          if (isForestCore) {
            const forestProb = clamp(
              (sample.shrubDensity * 0.56 + sample.density * 0.28) * dScaleClamped,
              0.0,
              0.84,
            );
            if (sample.shrubDensity > 0.08 && groundRoll < forestProb) {
              if (varT > 0.88 && slopeDeg < 22) {
                pushGround('fallenLog', 0.30 + varS * 0.22, 2.8 + varS * 3.8, undefined, (varS - 0.5) * 0.08);
              } else if (varT > 0.76) {
                pushGround('mushroom', 0.28 + varS * 0.26, 0.50 + varS * 0.44);
              } else if (varT > 0.42) {
                pushGround('fern', 0.78 + varS * 0.78, 1.18 + varS * 1.05);
              } else if (varT > 0.22) {
                pushGround('tallGrass', 0.68 + varS * 0.52, 0.96 + varS * 0.72);
              } else if (varT > 0.08) {
                pushGround('bush', 1.05 + varS * 1.25, 1.55 + varS * 1.35);
              } else {
                pushGround('stone', 0.32 + varS * 0.30, 0.62 + varS * 0.56);
              }
            }
            continue;
          }

          // 5. Forest edge blend: taller grass, shrubs, saplings, ferns, stones & edge wildflowers
          if (isForestEdge) {
            const edgeProb = clamp(
              (0.56 + sample.shrubDensity * 0.28) * dScaleClamped,
              0.0,
              0.88,
            );
            if (groundRoll < edgeProb) {
              const flCluster = fbm2D(wx * 0.045, wz * 0.045, 2, patchSeed + 419);
              const flKind = fbm2D(wx * 0.018, wz * 0.018, 2, patchSeed + 613);
              if (varT > 0.90 && slopeDeg < 24 && sample.species !== SPECIES_NONE) {
                // Short non-colliding edge sapling
                pushGround('sapling', 1.85 + varS * 1.95, 1.15 + varS * 0.95, sample.species);
              } else if (varT > 0.74) {
                pushGround('bush', 1.0 + varS * 1.15, 1.5 + varS * 1.25);
              } else if (varT > 0.58) {
                pushGround('fern', 0.72 + varS * 0.60, 1.10 + varS * 0.85);
              } else if (flCluster > 0.66 && varT > 0.42) {
                const useCool = flKind > 0.54;
                pushGround(useCool ? 'wildflowerCool' : 'wildflower', 0.44 + varS * 0.32, 0.82 + varS * 0.54);
              } else if (varT > 0.16) {
                pushGround('tallGrass', 0.68 + varS * 0.54, 1.0 + varS * 0.76);
              } else if (varT > 0.07) {
                pushGround('grass', 0.42 + varS * 0.34, 0.84 + varS * 0.58);
              } else {
                pushGround('stone', 0.30 + varS * 0.28, 0.60 + varS * 0.52);
              }
            }
            continue;
          }

          // 6. Open meadows & clearings (BIOME_GRASS / open soil): dense short grass, tall-grass patches,
          //    clustered 1-2 colour muted flowers, dry tufts, occasional shrubs & mossy stones
          const tallPatch = fbm2D(wx * 0.038, wz * 0.038, 2, patchSeed + 211);
          const flCluster = fbm2D(wx * 0.045, wz * 0.045, 2, patchSeed + 419);
          const flKind = fbm2D(wx * 0.018, wz * 0.018, 2, patchSeed + 613);
          const dryBias = clamp((0.52 - moisture) * 0.9 + Math.max(0, altRatio - 0.55) * 0.8 + (isSoil ? 0.32 : 0), 0, 0.75);

          const meadowBase = isSoil ? 0.36 : 0.74;
          const meadowProb = clamp(meadowBase * dScaleClamped, 0.0, 0.92);
          if (groundRoll < meadowProb) {
            if (flCluster > 0.63 && !isSoil && varT > 0.44 && varT < 0.84) {
              // Tight flower cluster locked to 1-2 muted colours per patch (warm ivory/buttercup OR cool lavender/blue)
              const useCool = flKind > 0.55 || (flKind > 0.47 && varU > 0.5);
              pushGround(useCool ? 'wildflowerCool' : 'wildflower', 0.40 + varS * 0.30, 0.80 + varS * 0.54);
            } else if (varT > 0.95) {
              pushGround('stone', 0.28 + varS * 0.28, 0.58 + varS * 0.54);
            } else if (varT > 0.89 && !isSoil) {
              pushGround('bush', 0.82 + varS * 0.82, 1.25 + varS * 1.05);
            } else if (varT < dryBias * 0.55 || (dryBias > 0.42 && varU > 0.58)) {
              pushGround('dryTuft', 0.40 + varS * 0.36, 0.78 + varS * 0.58);
            } else if (tallPatch > 0.56 && varT > 0.28) {
              pushGround('tallGrass', 0.62 + varS * 0.48, 0.96 + varS * 0.68);
            } else {
              pushGround('grass', 0.36 + varS * 0.32, 0.82 + varS * 0.58);
            }
          }
        }
        continue;
      }

      const varA = hash2D(hx, hz, seedBase + 11);
      const varB = hash2D(hx, hz, seedBase + 13);
      const varC = hash2D(hx, hz, seedBase + 31);
      const yaw = varA * Math.PI * 2;

      // Per-instance species variation: autumn variants, deadwood snags, pine/birch mixing
      let instSpecies: ForestSpeciesCode = sample.species;
      if (band === 'near') {
        const deadChance = sample.density > 0.62 ? 0.065 : sample.density > 0.28 ? 0.032 : 0.015;
        if (varC < deadChance && sample.species !== SPECIES_DWARF_PINE) {
          instSpecies = SPECIES_DEAD_TREE;
        } else if (sample.species === SPECIES_BROADLEAF && varC > 0.72) {
          instSpecies = SPECIES_AUTUMN_BROADLEAF;
        } else if (sample.species === SPECIES_CONIFER && varC > 0.88 && (sample.waterDistM ?? 999) > 12) {
          instSpecies = SPECIES_PINE;
        }
      }

      if (band === 'mid') {
        const clumpH = sample.heightM * (0.95 + varB * 0.45);
        const clumpW = clumpH * (1.25 + varA * 0.45);
        out.push({
          wx,
          wz,
          species: instSpecies,
          heightM: clumpH,
          widthM: clumpW,
          trunkRadiusM: 0,
          yaw,
          isUndergrowth: false,
        });
      } else {
        const treeH = sample.heightM * (0.72 + varB * 0.56);
        const widthRatio =
          instSpecies === SPECIES_CONIFER
            ? 0.48
            : instSpecies === SPECIES_PINE
              ? 0.52
              : instSpecies === SPECIES_DWARF_PINE
                ? 1.08
                : instSpecies === SPECIES_BIRCH
                  ? 0.62
                  : instSpecies === SPECIES_WILLOW
                    ? 0.92
                    : instSpecies === SPECIES_DEAD_TREE
                      ? 0.56
                      : 0.78;
        const treeW = treeH * widthRatio * (0.86 + varA * 0.28);
        const trunkRadiusM = instSpecies === SPECIES_DWARF_PINE
          ? 0.16
          : instSpecies === SPECIES_DEAD_TREE
            ? clamp(treeH * 0.018, 0.18, 0.45)
            : clamp(treeH * 0.022, 0.22, 0.62);

        out.push({
          wx,
          wz,
          species: instSpecies,
          heightM: treeH,
          widthM: treeW,
          trunkRadiusM,
          yaw,
          isUndergrowth: false,
        });

        // Forest-floor undergrowth tucked near trunks (denser inside mature forest cores)
        if (sample.shrubDensity > 0.20 && varB > 0.48 && out.length < maxInstances) {
          const sCov = sample.snowCoverage ?? 0;
          const sDeep = sample.snowDeep ?? 0;
          let gk: GroundFloraKind;
          let gh: number;
          let gw: number;
          if (sDeep > 0.25 || (sCov > 0.10 && varA < smoothstep(0.10, 0.58, sCov))) {
            if (varC > 0.72) {
              gk = 'snowStone';
              gh = 0.34 + varA * 0.36;
              gw = 0.65 + varA * 0.62;
            } else if (varC > 0.42) {
              gk = 'snowBush';
              gh = 0.74 + varA * 0.58;
              gw = 1.15 + varA * 0.85;
            } else if (varC > 0.18) {
              gk = 'frozenSeedHead';
              gh = 0.42 + varA * 0.32;
              gw = 0.64 + varA * 0.40;
            } else {
              gk = 'frostedGrass';
              gh = 0.30 + varA * 0.24;
              gw = 0.62 + varA * 0.42;
            }
          } else {
            gk = 'fern';
            gh = 1.0 + varA * 1.1;
            gw = 1.4 + varA * 1.2;
            if (sample.density > 0.52 && varC > 0.78) {
              gk = 'mushroom';
              gh = 0.28 + varA * 0.26;
              gw = 0.5 + varA * 0.42;
            } else if (varC > 0.55) {
              gk = 'tallGrass';
              gh = 0.7 + varA * 0.6;
              gw = 1.05 + varA * 0.85;
            } else if (varC < 0.26) {
              gk = 'bush';
              gh = 1.15 + varA * 1.2;
              gw = 1.65 + varA * 1.3;
            }
          }
          out.push({
            wx: wx + (jx - 0.5) * 1.6,
            wz: wz + (jz - 0.5) * 1.6,
            species: sample.species,
            heightM: gh,
            widthM: gw,
            trunkRadiusM: 0,
            yaw: (yaw + 1.1) % (Math.PI * 2),
            isUndergrowth: true,
            groundKind: gk,
          });
        }
      }
    }
  }

  return out;
}
