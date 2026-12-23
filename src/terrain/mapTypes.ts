/**
 * Shared pure types & constants for heightmap-only bounded maps, automatic hydrology,
 * user water edits (rivers, fill-lakes, drawn ponds/lakes), biome/colour templates,
 * beaches & banks, and live preview data.
 * ZERO Three.js or DOM imports.
 */

import type { SnowMode } from '../world/snowZones';

export const BIOME_UNKNOWN = 0;
export const BIOME_FOREST = 1;
export const BIOME_GRASS = 2;
export const BIOME_ROCK = 3;
export const BIOME_SOIL = 4;
export const BIOME_SAND = 5;
export const BIOME_WATER = 6;

export type BiomeCode =
  | typeof BIOME_UNKNOWN
  | typeof BIOME_FOREST
  | typeof BIOME_GRASS
  | typeof BIOME_ROCK
  | typeof BIOME_SOIL
  | typeof BIOME_SAND
  | typeof BIOME_WATER;

export const BANK_NONE = 0;
export const BANK_GRAVEL = 1;
export const BANK_SAND = 2;
export const BANK_MUD = 3;
export const BANK_ROCK = 4;
export const BANK_REEDS = 5;

export type BankCode =
  | typeof BANK_NONE
  | typeof BANK_GRAVEL
  | typeof BANK_SAND
  | typeof BANK_MUD
  | typeof BANK_ROCK
  | typeof BANK_REEDS;

export const BIOME_FLAT_COLORS: Readonly<Record<BiomeCode, readonly [number, number, number]>> = {
  [BIOME_UNKNOWN]: [110, 108, 96],
  [BIOME_FOREST]: [42, 84, 46],
  [BIOME_GRASS]: [96, 128, 62],
  [BIOME_ROCK]: [122, 118, 112],
  [BIOME_SOIL]: [118, 92, 66],
  [BIOME_SAND]: [192, 174, 124],
  [BIOME_WATER]: [46, 98, 142],
};

export const BANK_FLAT_COLORS: Readonly<Record<BankCode, readonly [number, number, number]>> = {
  [BANK_NONE]: [0, 0, 0],
  [BANK_GRAVEL]: [136, 132, 124],
  [BANK_SAND]: [206, 188, 132],
  [BANK_MUD]: [98, 82, 60],
  [BANK_ROCK]: [96, 94, 92],
  [BANK_REEDS]: [112, 126, 68],
};

export const HEIGHTFIELD_SPACING_M = 4;
export const PREVIEW_GRID_SIZE = 256;
export const COLOR_TEMPLATE_SIZE = 256;
export const COARSE_AREA_SIZE_M = 35000;
export const COARSE_DEM_ZOOM = 10;
export const ANALYSIS_GRID_SIZE = 192;
export const MAX_MAP_SIZE_KM = 7;
export const MIN_MAP_SIZE_KM = 1;
export const MAP_DATA_VERSION = 11;

export type RiverClass = 'stream' | 'river' | 'main';

export interface RiverClassOverride {
  riverClass?: RiverClass;
  widthM?: number;
  depthM?: number;
  deleted?: boolean;
}

export interface MapSliderParams {
  seaLevelEnabled: boolean;
  seaLevelOffsetM: number;
  heightScale: number;
  mountainHeight: number;
  autoRivers: boolean;
  riverDensity: number;
  riverWidth: number;
  mainRiverWidthM: number;
  matchRealWidth: boolean;
  riverDepth: number;
  erosionStrength: number;
  meandering: number;
  beachWidth: number;
  snowMode: SnowMode;
  snowLineM: number;
}

export const DEFAULT_MAP_SLIDERS: MapSliderParams = {
  seaLevelEnabled: false,
  seaLevelOffsetM: 12,
  heightScale: 1.0,
  mountainHeight: 1.0,
  autoRivers: false,
  riverDensity: 1.0,
  riverWidth: 1.0,
  mainRiverWidthM: 400,
  matchRealWidth: true,
  riverDepth: 1.0,
  erosionStrength: 1.0,
  meandering: 1.0,
  beachWidth: 1.0,
  snowMode: 'auto',
  snowLineM: 1700,
};

export interface MapGenerationParams extends MapSliderParams {
  lat: number;
  lon: number;
  mapSizeKm: number;
}

export interface Vec2 {
  x: number;
  z: number;
}

export interface RiverPathPoint {
  x: number;
  z: number;
  y: number;
  widthM: number;
  depthM: number;
  speed: number;
  slope: number;
  /** Signed turning curvature (1/m): positive = left turn, negative = right turn. */
  curvature?: number;
}

export interface MapRiverPath {
  id: number;
  points: RiverPathPoint[];
  riverClass?: RiverClass;
  /** Width measured from satellite imagery water detection (metres), if found. */
  detectedWidthM?: number;
  /** True when created by the user River tool or as a Fill-Lake outflow. */
  isUser?: boolean;
  editId?: string;
}

// ---------------- User Water Edits ----------------

export interface UserRiverEdit {
  id: string;
  type: 'river';
  /** Ordered control points in world coords (start, optional waypoints, end). May lie outside map border. */
  waypoints: Vec2[];
  riverClass?: RiverClass;
  widthM: number;
  depthM: number;
}

export interface UserFillLakeEdit {
  id: string;
  type: 'fillLake';
  /** Clicked seed point inside a valley/lowland. */
  seed: Vec2;
  /** Target flat water level in unscaled/base elevation metres (UI displays current scaled level too). */
  waterLevelM: number;
}

export interface UserPondEdit {
  id: string;
  type: 'pond';
  mode: 'circle' | 'polygon';
  center: Vec2;
  radiusM: number;
  /** Used when mode === 'polygon'. */
  outline: Vec2[];
  depthM: number;
}

export type UserWaterEdit = UserRiverEdit | UserFillLakeEdit | UserPondEdit;

export interface UserEditMeta {
  id: string;
  type: UserWaterEdit['type'];
  swappedEnds?: boolean;
  cutsRidge?: boolean;
  ridgeCutM?: number;
  maxCutM?: number;
  overflowPoint?: Vec2;
  waterLevelM?: number;
  floodedCells?: number;
  mergedWithAuto?: boolean;
}

export interface ComputedLakeMesh {
  editId: string;
  type: 'fillLake' | 'pond';
  levelM: number;
  /** Flat world polygon outline for crisp rendering in 2D and 3D. */
  outline: Vec2[];
  /** Compact binary grid mask for flooded basin lakes (covers inner map or coarse patch). */
  maskBounds?: { minX: number; minZ: number; sizeM: number; gridSize: number };
  mask?: Uint8Array;
  overflowPoint?: Vec2;
}

export interface CoarseReliefData {
  size: number;
  spanM: number;
  minElev: number;
  maxElev: number;
  heights: Float32Array;
}

/**
 * Single shared biome & ecology snapshot driving the 2D biome view, 3D preview,
 * ground terrain shader, undergrowth, and deterministic tree baking identically.
 */
export interface MapEcologySnapshot {
  size: number;
  /** Dominant FOREST_TYPE_* code per cell (0..7). */
  forestTypes: Uint8Array;
  /** Canopy density factor 0..255 (1.0 in core, tapering across 60-180 m edge into apron). */
  edgeFactor: Uint8Array;
  /** Tree height/age multiplier 0..255 (1.0 mature core -> 0.16-0.34 young saplings at edge). */
  heightFactor: Uint8Array;
  /** Undergrowth & shrub skirt intensity 0..255. */
  shrubFactor: Uint8Array;
  /** Signed distance in metres to core forest edge (>0 inside forest, <0 in outer apron/meadow). */
  signedEdgeDistM: Float32Array;
  /** RGBA 4-byte-per-cell texture payload: RGB = blended forest-type ground tint, A = forest/apron weight. */
  ecoRgba: Uint8Array;
  /** 6-channel normalized forest-type weights per cell (0..255): [boreal, pineHeath, mixed, broadleaf, alpine, riparian]. */
  typeWeights: Uint8Array;
  /** Warped & cleaned biome mask aligned to the ecology grid (water & banks never moved). */
  warpedBiomeMask: Uint8Array;
}

/** Compact 256x256 snapshot for instant (<300ms) live 2D & 3D preview updates. */
export interface MapPreviewData {
  gridSize: number;
  sizeM: number;
  minElev: number;
  maxElev: number;
  heights: Float32Array;
  waterSurface: Float32Array;
  /** Unified signed distance field in metres (<0 water, 0 shore, >0 land). */
  waterSdf: Float32Array;
  /** Unified water level field extended smoothly across shore boundaries for clean meshing. */
  waterSdfLevel: Float32Array;
  biomeMask: Uint8Array;
  bankMask: Uint8Array;
  bankWeight: Float32Array;
  colorTintRgb: Uint8Array;
  rivers: MapRiverPath[];
  lakes: ComputedLakeMesh[];
  editMetas: UserEditMeta[];
  seaLevelY: number | null;
  /** Shared ecology snapshot matching 2D view, 3D preview, ground shader, and tree baking. */
  ecology?: MapEcologySnapshot;
  /** Shared irregular Sunny Glade sites for preview parity. */
  sunnyGlades?: BakedSunnyGladeSite[];
}

export interface WaterTileMeta {
  cellSizeM: number;
  tileCells: number;
  tilesPerSide: number;
  sizeM: number;
  halfM: number;
}

/** Sparse 4m-resolution water tile storing exact analytic river SDF + lake/sea SDF. */
export interface WaterTile {
  tx: number;
  tz: number;
  minX: number;
  minZ: number;
  sizeM: number;
  gridSize: number; // tileCells + 1 (shared edges across adjacent tiles)
  sdf: Float32Array;
  level: Float32Array;
}

/** Compact per-64 m cell typed-array storage for deterministically baked trees. */
export interface BakedTreeCell {
  cx: number;
  cz: number;
  count: number;
  /** Quantized local X offset within [0, cellSizeM] (~1 mm precision for 64 m cell). */
  localX: Uint16Array;
  /** Quantized local Z offset within [0, cellSizeM]. */
  localZ: Uint16Array;
  /** SPECIES_* code. */
  species: Uint8Array;
  /** Quantized height in [0, 45 m] (~0.7 mm precision). Width/trunk/yaw derive deterministically from id + species. */
  size: Uint16Array;
  /** Stable globally unique 1-based tree ID across the entire map. */
  id: Uint32Array;
}

/** Sparse baked forest catalog stored with the map in IndexedDB and .psxmap archives. */
export interface BakedTreeData {
  cellSizeM: number;
  spacingM: number;
  seed: number;
  totalTrees: number;
  /** Only non-empty cells are stored. */
  cells: BakedTreeCell[];
}

/** Pure mirror of SunnyGladeSite to avoid circular imports between mapTypes and sunnyGlade. */
export interface BakedSunnyGladeSite {
  id: number;
  cx: number;
  cz: number;
  radiusM: number;
  aspect: number;
  angle: number;
  organic: boolean;
}

/** Persisted player camera pose, fly toggle, and game clock time. */
export interface SavedPlayerState {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  flyMode: boolean;
  timeHour: number;
  timeDateIso: string;
}

/** Pure scenery-only outside landscape snapshot extending past each edge of the playable map. */
export interface OuterLandscapeData {
  /** How far past each edge the outer ring extends (m), typically 8000 m. */
  extentM: number;
  /** Playable inner map half-size (m), e.g. 3500 m for a 7x7 km map. */
  halfM: number;
  /** Side length of the coarse outer elevation/biome/water grid spanning [-halfM-extentM, +halfM+extentM]. */
  gridSize: number;
  /** Coarse outer heights in world metres (blended seamlessly to border heights over 200-400 m). */
  heights: Float32Array;
  /** PS1 palette RGBA texture (gridSize x gridSize): RGB = muted biome colour, A = forest patch density (0..255). */
  biomeRgba: Uint8Array;
  /** Outer river/lake/sea water surface Y (NaN where dry). */
  waterSurface: Float32Array;
  /** Number of seam samples per border edge (north, south, west, east). */
  borderSamples: number;
  /** Exact inner border heights for crack-free ring snapping. */
  borderHeightsNorth: Float32Array;
  borderHeightsSouth: Float32Array;
  borderHeightsWest: Float32Array;
  borderHeightsEast: Float32Array;
  /** Thin fringe of cheap outer forest impostors: stride 6 = [x, y, z, widthM, heightM, speciesCode]. */
  impostorSites: Float32Array;
  minElev: number;
  maxElev: number;
}

/** Full editable 4m heightfield map payload used by both preview and gameplay. */
export interface GeneratedMapData {
  version?: number;
  params: MapGenerationParams;
  sizeM: number;
  halfM: number;
  gridSize: number;
  spacingM: number;
  minElev: number;
  maxElev: number;
  originalHeights: Float32Array;
  heights: Float32Array;
  waterDepth: Float32Array;
  activeWaterSurface: Float32Array;
  /** Unified signed distance field in metres (waterSdfSize x waterSdfSize, preview/fallback grid). */
  waterSdfSize: number;
  waterSdf: Float32Array;
  waterSdfLevel: Float32Array;
  /** Sparse 4m water tiles containing water (low memory, exact creek geometry). */
  waterTileMeta?: WaterTileMeta;
  waterTiles?: WaterTile[];
  biomeMask: Uint8Array;
  bankMask: Uint8Array;
  bankWeight: Uint8Array;
  colorTintSize: number;
  colorTintRgb: Uint8Array;
  rivers: MapRiverPath[];
  lakes: ComputedLakeMesh[];
  waterEdits: UserWaterEdit[];
  riverOverrides?: Record<number, RiverClassOverride>;
  /** Deterministically baked trees stored compactly per 64 m cell. */
  bakedTrees?: BakedTreeData;
  /** Stable IDs of removed (e.g. chopped) trees persisted with the map save. */
  removedTreeIds?: number[];
  /** Deterministically baked Sunny Glade sites so clearings match baked trees everywhere. */
  sunnyGlades?: BakedSunnyGladeSite[];
  /** Shared ecology snapshot powering ground shader, undergrowth, previews, and baking identically. */
  ecology?: MapEcologySnapshot;
  /** Scenery-only low-poly outer landscape & continuing rivers/forest fringe beyond the map border. */
  outerLandscape?: OuterLandscapeData;
  /** Optional saved player state (pose, fly mode, time of day). */
  playerState?: SavedPlayerState;
  preview: MapPreviewData;
}

export interface SavedMapMeta {
  version?: number;
  id: string;
  name: string;
  createdAt: number;
  params: MapGenerationParams;
  sizeM: number;
  gridSize: number;
  spacingM: number;
  minElev: number;
  maxElev: number;
}
