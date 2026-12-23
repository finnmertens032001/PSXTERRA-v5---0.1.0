/**
 * Distance-based PSX VegetationSystem:
 * - Procedural undergrowth (bushes, ferns, grass, wildflowers, mushrooms, fallen logs) near the player
 * - For streamed real-world tiles only, also draws near individual crossed-card trees & trunks
 * - For baked generated maps (`undergrowthOnly === true`), ALL trees come strictly from BakedTreeRenderer
 * - Separate random mid-band clumps have been removed so trees never double or pop across distances
 */

import * as THREE from 'three';
import type { AppConfig } from '../config';
import { clamp } from '../core/math';
import { hash2D } from '../core/noise';
import type { HeightSampler } from '../terrain/heightSampler';
import type { FoliageTextureSet } from '../textures/foliage';
import type { BlobCaster } from './blobShadows';
import {
  generateCellInstances,
  sampleForestFieldUV,
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DEAD_TREE,
  SPECIES_DWARF_PINE,
  SPECIES_PINE,
  SPECIES_WILLOW,
  type ForestField,
  type ForestSample,
} from './forestField';
import { FOREST_TYPE_SUNNY_GLADE } from './biomeEcology';
import {
  computeGladeNormDist,
  MAX_ACTIVE_GLADES,
  type SunnyGladeSite,
} from './sunnyGlade';
import type { WeatherState } from './weather';

export interface TrunkCollider {
  x: number;
  z: number;
  radius: number;
}

export interface VegetationCounts {
  nearTrees: number;
  midClumps: number;
  undergrowth: number;
}

const NEAR_CELL_M = 64;
const _slopeNorm = { x: 0, y: 1, z: 0 };

/**
 * Returns false if terrain at (wx, wz) is too steep for trees/shrubs or sits right on a sheer cliff lip.
 * Matches biomeTerrainShader cliff onset (slope = 1 - ny >= 0.18 => ny <= 0.82) with a clean margin.
 */
export function shouldPlaceOnTerrainSlope(
  sampler: HeightSampler,
  wx: number,
  wz: number,
  centerH: number,
  isUndergrowth: boolean,
  groundKind?: string,
): boolean {
  if (!sampler.normalAt(wx, wz, _slopeNorm)) return true;

  if (isUndergrowth) {
    const minNy = groundKind === 'fallenLog' ? 0.89 : 0.845;
    return _slopeNorm.y >= minNy;
  }

  // Full trees & mid clumps must stay off cracked cliff rock faces (<= ~31.2 deg)
  if (_slopeNorm.y < 0.855) return false;

  // Immediate root-zone cliff-lip guard (~32.6 deg max drop over 2.0 m)
  const lipR = 2.0;
  const maxDropM = 1.28;
  const hW = sampler.heightAt(wx - lipR, wz);
  if (hW !== null && Math.abs(centerH - hW) > maxDropM) return false;
  const hE = sampler.heightAt(wx + lipR, wz);
  if (hE !== null && Math.abs(centerH - hE) > maxDropM) return false;
  const hN = sampler.heightAt(wx, wz - lipR);
  if (hN !== null && Math.abs(centerH - hN) > maxDropM) return false;
  const hS = sampler.heightAt(wx, wz + lipR);
  if (hS !== null && Math.abs(centerH - hS) > maxDropM) return false;

  return true;
}

interface FieldBounds {
  minX: number;
  minZ: number;
  sizeM: number;
  field: ForestField;
}

interface PooledBucket {
  mesh: THREE.InstancedMesh;
  capacity: number;
  used: number;
}

export interface GroundContext {
  biomeCode?: number;
  bankCode?: number;
  bankWeight?: number;
  moisture?: number;
  altRatio?: number;
  slopeDeg?: number;
  waterDistM?: number;
  snowCoverage?: number;
  snowDeep?: number;
}

const GROUND_RADIUS_M = 76;

interface CachedCell {
  key: string;
  cellX: number;
  cellZ: number;
  cx: number;
  cy: number;
  cz: number;
  radius: number;
  // Packed 4x4 matrices per bucket
  conifers: Float32Array;
  broads: Float32Array;
  birches: Float32Array;
  dwarves: Float32Array;
  pines: Float32Array;
  willows: Float32Array;
  autumns: Float32Array;
  deadTrees: Float32Array;
  trunks: Float32Array;
  fallenLogs: Float32Array;
  bushes: Float32Array;
  ferns: Float32Array;
  grass: Float32Array;
  tallGrass: Float32Array;
  dryTufts: Float32Array;
  wildflowers: Float32Array;
  wildflowersCool: Float32Array;
  stones: Float32Array;
  reeds: Float32Array;
  sedges: Float32Array;
  saplingsConifer: Float32Array;
  saplingsBroad: Float32Array;
  saplingTrunks: Float32Array;
  mushrooms: Float32Array;
  junipers: Float32Array;
  heathers: Float32Array;
  blueberries: Float32Array;
  alpineMosses: Float32Array;
  lichenBoulders: Float32Array;
  snowBushes: Float32Array;
  frostedGrass: Float32Array;
  frozenSeedHeads: Float32Array;
  hardyWhiteFlowers: Float32Array;
  snowStones: Float32Array;
  snowJunipers: Float32Array;
  trunksColl: TrunkCollider[];
  casters: BlobCaster[];
  treeCount: number;
  undergrowthCount: number;
  stale?: boolean;
}

function arraysEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function forestDensityOrSpeciesEqual(a: ForestField, b: ForestField): boolean {
  if (a === b) return true;
  if (a.size !== b.size || a.coverage !== b.coverage) return false;
  return arraysEqual(a.density, b.density) && arraysEqual(a.species, b.species);
}

interface BandUniforms {
  uWindTime: THREE.IUniform<number>;
  uWindDir: THREE.IUniform<THREE.Vector2>;
  uWindStrength: THREE.IUniform<number>;
  uCameraPos: THREE.IUniform<THREE.Vector3>;
  uNearRadius: THREE.IUniform<number>;
  uGroundRadius: THREE.IUniform<number>;
  uGladeGolden: THREE.IUniform<number>;
  uGladeCount: THREE.IUniform<number>;
  uGladeCenters: THREE.IUniform<THREE.Vector4[]>;
  uSnowEnabled: THREE.IUniform<number>;
  uSnowLineM: THREE.IUniform<number>;
}

function buildUnitCrossedCardGeometry(): THREE.BufferGeometry {
  // Base sits at y = 0, top at y = 1, width 1 centered on x/z = 0
  const hw = 0.5;
  const positions = new Float32Array([
    -hw, 0, 0, hw, 0, 0, -hw, 1, 0,
    hw, 0, 0, hw, 1, 0, -hw, 1, 0,
    0, 0, -hw, 0, 0, hw, 0, 1, -hw,
    0, 0, hw, 0, 1, hw, 0, 1, -hw,
  ]);
  const uvs = new Float32Array([
    0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1,
    0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeVertexNormals();
  return geo;
}

const BAYER_GLSL = `
float bayer4Threshold(vec2 fragCoord) {
  int x = int(mod(fragCoord.x, 4.0));
  int y = int(mod(fragCoord.y, 4.0));
  int idx = x + y * 4;
  if (idx == 0) return 0.0 / 16.0;
  if (idx == 1) return 8.0 / 16.0;
  if (idx == 2) return 2.0 / 16.0;
  if (idx == 3) return 10.0 / 16.0;
  if (idx == 4) return 12.0 / 16.0;
  if (idx == 5) return 4.0 / 16.0;
  if (idx == 6) return 14.0 / 16.0;
  if (idx == 7) return 6.0 / 16.0;
  if (idx == 8) return 3.0 / 16.0;
  if (idx == 9) return 11.0 / 16.0;
  if (idx == 10) return 1.0 / 16.0;
  if (idx == 11) return 9.0 / 16.0;
  if (idx == 12) return 15.0 / 16.0;
  if (idx == 13) return 7.0 / 16.0;
  if (idx == 14) return 13.0 / 16.0;
  return 5.0 / 16.0;
}
`;

function makeFoliageBandMaterial(
  map: THREE.Texture,
  u: BandUniforms,
  swayAmp: number,
  fadeMode: 'near' | 'shrub' | 'trunk',
): THREE.MeshLambertMaterial {
  const isTrunk = fadeMode === 'trunk';
  const mat = new THREE.MeshLambertMaterial({
    map,
    color: 0xffffff,
    alphaTest: isTrunk ? 0.0 : 0.48,
    side: isTrunk ? THREE.FrontSide : THREE.DoubleSide,
  });
  mat.customProgramCacheKey = () => `psx-veg-v2-${fadeMode}-${swayAmp.toFixed(2)}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWindTime = u.uWindTime;
    shader.uniforms.uWindDir = u.uWindDir;
    shader.uniforms.uWindStrength = u.uWindStrength;
    shader.uniforms.uCameraPos = u.uCameraPos;
    shader.uniforms.uNearRadius = u.uNearRadius;
    shader.uniforms.uGroundRadius = u.uGroundRadius;
    shader.uniforms.uGladeGolden = u.uGladeGolden;
    shader.uniforms.uGladeCount = u.uGladeCount;
    shader.uniforms.uGladeCenters = u.uGladeCenters;
    shader.uniforms.uSwayAmp = { value: swayAmp };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uWindTime;
        uniform vec2 uWindDir;
        uniform float uWindStrength;
        uniform float uSwayAmp;
        varying vec3 vVegWorldPos;
        varying float vInstJitter;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vInstJitter = 0.0;
        #ifdef USE_INSTANCING
          vInstJitter = fract(sin(dot(instanceMatrix[3].xz, vec2(12.9898, 78.233))) * 43758.5453);
        #endif
        ${
          swayAmp > 0
            ? `
          float weight = clamp(uv.y, 0.0, 1.0);
          float phase = 0.0;
          #ifdef USE_INSTANCING
            phase = instanceMatrix[3].x * 0.11 + instanceMatrix[3].z * 0.15;
          #endif
          float gust = sin(uWindTime * 1.9 + phase) * 0.65 + sin(uWindTime * 3.8 + phase * 1.7) * 0.35;
          float sway = gust * weight * weight * uSwayAmp * uWindStrength;
          transformed.x += uWindDir.x * sway;
          transformed.z += uWindDir.y * sway;
        `
            : ''
        }`,
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vec4 wPos4 = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          wPos4 = instanceMatrix * wPos4;
        #endif
        vVegWorldPos = (modelMatrix * wPos4).xyz;`,
      );

    const fadeSnippet =
      fadeMode === 'near' || fadeMode === 'trunk'
        ? `
          float camD = length(vVegWorldPos.xz - uCameraPos.xz);
          float fadeVis = 1.0 - smoothstep(uNearRadius * 0.78, uNearRadius * 1.04, camD);
          if (fadeVis <= bayer4Threshold(gl_FragCoord.xy) + 0.02) discard;
        `
        : `
          float camD = length(vVegWorldPos.xz - uCameraPos.xz);
          float fadeStart = uGroundRadius * (0.40 + vInstJitter * 0.36);
          float fadeEnd = uGroundRadius * (0.64 + vInstJitter * 0.40);
          float fadeVis = 1.0 - smoothstep(fadeStart, fadeEnd, camD);
          if (fadeVis <= bayer4Threshold(gl_FragCoord.xy) + 0.02) discard;
        `;

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uCameraPos;
        uniform float uNearRadius;
        uniform float uGroundRadius;
        uniform float uGladeGolden;
        uniform float uGladeCount;
        uniform vec4 uGladeCenters[${MAX_ACTIVE_GLADES}];
        varying vec3 vVegWorldPos;
        varying float vInstJitter;
        ${BAYER_GLSL}`,
      )
      .replace(
        '#include <alphatest_fragment>',
        `#include <alphatest_fragment>
        ${fadeSnippet}
        if (uGladeGolden > 0.005 && uGladeCount > 0.5) {
          float gWeight = 0.0;
          for (int gi = 0; gi < ${MAX_ACTIVE_GLADES}; gi++) {
            vec4 g = uGladeCenters[gi];
            if (g.w < 0.5) continue;
            float d = length(vVegWorldPos.xz - g.xy) / max(12.0, g.z * 1.25);
            float w = 1.0 - smoothstep(0.65, 1.48, d);
            gWeight = max(gWeight, w);
          }
          if (gWeight > 0.01) {
            float gm = gWeight * uGladeGolden;
            diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.36, 1.26, 0.78) + vec3(0.08, 0.07, 0.015), gm * ${isTrunk ? '0.45' : '0.72'});
          }
        }`,
      );
  };
  return mat;
}

function makeFallenLogMaterial(map: THREE.Texture, u: BandUniforms): THREE.MeshLambertMaterial {
  const mat = makeFoliageBandMaterial(map, u, 0.0, 'trunk');
  mat.customProgramCacheKey = () => 'psx-veg-v3-fallen-log';
  const prevCompile = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prevCompile(shader, renderer);
    shader.uniforms.uSnowEnabled = u.uSnowEnabled;
    shader.uniforms.uSnowLineM = u.uSnowLineM;
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vLogUp;`,
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        vec3 _logWN = objectNormal;
        #ifdef USE_INSTANCING
          _logWN = mat3(instanceMatrix) * _logWN;
        #endif
        _logWN = normalize(mat3(modelMatrix) * _logWN);
        vLogUp = clamp(_logWN.y, 0.0, 1.0);`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uSnowEnabled;
        uniform float uSnowLineM;
        varying float vLogUp;`,
      )
      .replace(
        '#include <alphatest_fragment>',
        `#include <alphatest_fragment>
        if (uSnowEnabled > 0.5 && vVegWorldPos.y > uSnowLineM - 60.0) {
          float sElev = smoothstep(uSnowLineM - 45.0, uSnowLineM + 210.0, vVegWorldPos.y);
          float sCap = smoothstep(0.28, 0.72, vLogUp) * sElev;
          if (sCap > 0.02) {
            vec3 snowTint = vec3(0.64, 0.69, 0.75);
            diffuseColor.rgb = mix(diffuseColor.rgb, snowTint, clamp(sCap * 0.92, 0.0, 0.92));
          }
        }`,
      );
  };
  return mat;
}

function makeAnimatedDepthMat(
  map: THREE.Texture,
  u: BandUniforms,
  swayAmp: number,
  tag: string,
): THREE.MeshDepthMaterial {
  const mat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map,
    alphaTest: 0.48,
    side: THREE.DoubleSide,
  });
  mat.customProgramCacheKey = () => `psx-veg-depth-v2-${tag}-${swayAmp.toFixed(3)}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWindTime = u.uWindTime;
    shader.uniforms.uWindDir = u.uWindDir;
    shader.uniforms.uWindStrength = u.uWindStrength;
    shader.uniforms.uSwayAmp = { value: swayAmp };
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uWindTime;
        uniform vec2 uWindDir;
        uniform float uWindStrength;
        uniform float uSwayAmp;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        ${
          swayAmp > 0
            ? `
          float weight = clamp(uv.y, 0.0, 1.0);
          float phase = 0.0;
          #ifdef USE_INSTANCING
            phase = instanceMatrix[3].x * 0.11 + instanceMatrix[3].z * 0.15;
          #endif
          float gust = sin(uWindTime * 1.9 + phase) * 0.65 + sin(uWindTime * 3.8 + phase * 1.7) * 0.35;
          float sway = gust * weight * weight * uSwayAmp * uWindStrength;
          transformed.x += uWindDir.x * sway;
          transformed.z += uWindDir.y * sway;
        `
            : ''
        }`,
      );
  };
  return mat;
}

const _m4 = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _euler = new THREE.Euler();
const _frustum = new THREE.Frustum();
const _projScreen = new THREE.Matrix4();
const _sphere = new THREE.Sphere();

export class VegetationSystem {
  private readonly group = new THREE.Group();
  private readonly fields = new Map<string, FieldBounds>();
  private lastFieldHit: FieldBounds | null = null;
  private readonly nearCells = new Map<string, CachedCell>();
  private readonly buildQueue: Array<{ key: string; cellX: number; cellZ: number; distSq: number }> = [];
  private readonly buildQueuedKeys = new Set<string>();
  private readonly sampler: HeightSampler;
  private cfg: AppConfig;
  private undergrowthOnly = false;
  private qualityDensityScale = 1.0;
  private qualityRadiusScale = 1.0;

  private readonly uniforms: BandUniforms = {
    uWindTime: { value: 0 },
    uWindDir: { value: new THREE.Vector2(0.86, 0.51) },
    uWindStrength: { value: 1.0 },
    uCameraPos: { value: new THREE.Vector3() },
    uNearRadius: { value: 150 },
    uGroundRadius: { value: GROUND_RADIUS_M },
    uGladeGolden: { value: 0 },
    uGladeCount: { value: 0 },
    uGladeCenters: {
      value: [
        new THREE.Vector4(0, 0, 1, 0),
        new THREE.Vector4(0, 0, 1, 0),
        new THREE.Vector4(0, 0, 1, 0),
        new THREE.Vector4(0, 0, 1, 0),
      ],
    },
    uSnowEnabled: { value: 0 },
    uSnowLineM: { value: 1800 },
  };
  private sunnyGlades: SunnyGladeSite[] = [];
  private mapSeed = 0;
  private groundContextProvider: ((wx: number, wz: number, out: GroundContext) => void) | null = null;
  private readonly _groundCtx: GroundContext = {};

  private readonly cardGeo: THREE.BufferGeometry;
  private readonly trunkGeo: THREE.CylinderGeometry;

  private readonly coniferMat: THREE.MeshLambertMaterial;
  private readonly broadMat: THREE.MeshLambertMaterial;
  private readonly birchMat: THREE.MeshLambertMaterial;
  private readonly dwarfMat: THREE.MeshLambertMaterial;
  private readonly pineMat: THREE.MeshLambertMaterial;
  private readonly willowMat: THREE.MeshLambertMaterial;
  private readonly autumnMat: THREE.MeshLambertMaterial;
  private readonly deadTreeMat: THREE.MeshLambertMaterial;
  private readonly trunkMat: THREE.MeshLambertMaterial;
  private readonly fallenLogMat: THREE.MeshLambertMaterial;
  private readonly bushMat: THREE.MeshLambertMaterial;
  private readonly fernMat: THREE.MeshLambertMaterial;
  private readonly grassMat: THREE.MeshLambertMaterial;
  private readonly tallGrassMat: THREE.MeshLambertMaterial;
  private readonly dryTuftMat: THREE.MeshLambertMaterial;
  private readonly wildflowerMat: THREE.MeshLambertMaterial;
  private readonly wildflowerCoolMat: THREE.MeshLambertMaterial;
  private readonly stoneMat: THREE.MeshLambertMaterial;
  private readonly reedMat: THREE.MeshLambertMaterial;
  private readonly sedgeMat: THREE.MeshLambertMaterial;
  private readonly saplingConiferMat: THREE.MeshLambertMaterial;
  private readonly saplingBroadMat: THREE.MeshLambertMaterial;
  private readonly mushroomMat: THREE.MeshLambertMaterial;
  private readonly juniperMat: THREE.MeshLambertMaterial;
  private readonly heatherMat: THREE.MeshLambertMaterial;
  private readonly blueberryMat: THREE.MeshLambertMaterial;
  private readonly alpineMossMat: THREE.MeshLambertMaterial;
  private readonly lichenBoulderMat: THREE.MeshLambertMaterial;
  private readonly snowBushMat: THREE.MeshLambertMaterial;
  private readonly frostedGrassMat: THREE.MeshLambertMaterial;
  private readonly frozenSeedHeadMat: THREE.MeshLambertMaterial;
  private readonly hardyWhiteFlowerMat: THREE.MeshLambertMaterial;
  private readonly snowStoneMat: THREE.MeshLambertMaterial;
  private readonly snowJuniperMat: THREE.MeshLambertMaterial;

  private readonly coniferDepth: THREE.MeshDepthMaterial;
  private readonly broadDepth: THREE.MeshDepthMaterial;
  private readonly birchDepth: THREE.MeshDepthMaterial;
  private readonly dwarfDepth: THREE.MeshDepthMaterial;
  private readonly pineDepth: THREE.MeshDepthMaterial;
  private readonly willowDepth: THREE.MeshDepthMaterial;
  private readonly autumnDepth: THREE.MeshDepthMaterial;
  private readonly deadTreeDepth: THREE.MeshDepthMaterial;

  private nearConifers!: PooledBucket;
  private nearBroads!: PooledBucket;
  private nearBirches!: PooledBucket;
  private nearDwarves!: PooledBucket;
  private nearPines!: PooledBucket;
  private nearWillows!: PooledBucket;
  private nearAutumns!: PooledBucket;
  private nearDeadTrees!: PooledBucket;
  private nearTrunks!: PooledBucket;
  private nearFallenLogs!: PooledBucket;
  private nearBushes!: PooledBucket;
  private nearFerns!: PooledBucket;
  private nearGrass!: PooledBucket;
  private nearTallGrass!: PooledBucket;
  private nearDryTufts!: PooledBucket;
  private nearWildflowers!: PooledBucket;
  private nearWildflowersCool!: PooledBucket;
  private nearStones!: PooledBucket;
  private nearReeds!: PooledBucket;
  private nearSedges!: PooledBucket;
  private nearSaplingsConifer!: PooledBucket;
  private nearSaplingsBroad!: PooledBucket;
  private nearSaplingTrunks!: PooledBucket;
  private nearMushrooms!: PooledBucket;
  private nearJunipers!: PooledBucket;
  private nearHeathers!: PooledBucket;
  private nearBlueberries!: PooledBucket;
  private nearAlpineMosses!: PooledBucket;
  private nearLichenBoulders!: PooledBucket;
  private nearSnowBushes!: PooledBucket;
  private nearFrostedGrass!: PooledBucket;
  private nearFrozenSeedHeads!: PooledBucket;
  private nearHardyWhiteFlowers!: PooledBucket;
  private nearSnowStones!: PooledBucket;
  private nearSnowJunipers!: PooledBucket;

  private castShadows = false;
  private lastScanX = Infinity;
  private lastScanZ = Infinity;
  private lastScanTime = -10;
  private lastPackX = Infinity;
  private lastPackZ = Infinity;
  private lastPackYaw = Infinity;
  private lastPackPitch = Infinity;
  private packDirty = true;
  private activeCounts: VegetationCounts = { nearTrees: 0, midClumps: 0, undergrowth: 0 };

  constructor(
    scene: THREE.Scene,
    foliage: FoliageTextureSet,
    bark: THREE.Texture,
    sampler: HeightSampler,
    cfg: AppConfig,
  ) {
    this.sampler = sampler;
    this.cfg = cfg;
    this.uniforms.uNearRadius.value = cfg.FOREST_NEAR_RADIUS_M;

    this.cardGeo = buildUnitCrossedCardGeometry();
    // 4-sided open-ended cylinder = 8 triangles per trunk, base at y = 0, top at y = 1
    this.trunkGeo = new THREE.CylinderGeometry(0.4, 1.0, 1.0, 4, 1, true);
    this.trunkGeo.translate(0, 0.5, 0);

    this.coniferMat = makeFoliageBandMaterial(foliage.conifer, this.uniforms, 0.032, 'near');
    this.broadMat = makeFoliageBandMaterial(foliage.broadleaf, this.uniforms, 0.036, 'near');
    this.birchMat = makeFoliageBandMaterial(foliage.birch, this.uniforms, 0.04, 'near');
    this.dwarfMat = makeFoliageBandMaterial(foliage.dwarfPine, this.uniforms, 0.025, 'near');
    this.pineMat = makeFoliageBandMaterial(foliage.pine, this.uniforms, 0.028, 'near');
    this.willowMat = makeFoliageBandMaterial(foliage.willow, this.uniforms, 0.055, 'near');
    this.autumnMat = makeFoliageBandMaterial(foliage.autumnBroadleaf, this.uniforms, 0.036, 'near');
    this.deadTreeMat = makeFoliageBandMaterial(foliage.deadTree, this.uniforms, 0.008, 'near');
    this.trunkMat = makeFoliageBandMaterial(bark, this.uniforms, 0.0, 'trunk');
    this.fallenLogMat = makeFallenLogMaterial(bark, this.uniforms);
    this.bushMat = makeFoliageBandMaterial(foliage.bush, this.uniforms, 0.04, 'shrub');
    this.fernMat = makeFoliageBandMaterial(foliage.fern, this.uniforms, 0.045, 'shrub');
    this.grassMat = makeFoliageBandMaterial(foliage.grassTuft, this.uniforms, 0.06, 'shrub');
    this.tallGrassMat = makeFoliageBandMaterial(foliage.tallGrass, this.uniforms, 0.07, 'shrub');
    this.dryTuftMat = makeFoliageBandMaterial(foliage.dryTuft, this.uniforms, 0.05, 'shrub');
    this.wildflowerMat = makeFoliageBandMaterial(foliage.wildflower, this.uniforms, 0.065, 'shrub');
    this.wildflowerCoolMat = makeFoliageBandMaterial(foliage.wildflowerCool, this.uniforms, 0.06, 'shrub');
    this.stoneMat = makeFoliageBandMaterial(foliage.stone, this.uniforms, 0.0, 'shrub');
    this.reedMat = makeFoliageBandMaterial(foliage.shoreReed, this.uniforms, 0.055, 'shrub');
    this.sedgeMat = makeFoliageBandMaterial(foliage.sedge, this.uniforms, 0.05, 'shrub');
    this.saplingConiferMat = makeFoliageBandMaterial(foliage.conifer, this.uniforms, 0.025, 'shrub');
    this.saplingBroadMat = makeFoliageBandMaterial(foliage.broadleaf, this.uniforms, 0.03, 'shrub');
    this.mushroomMat = makeFoliageBandMaterial(foliage.mushroom, this.uniforms, 0.0, 'shrub');
    this.juniperMat = makeFoliageBandMaterial(foliage.juniper, this.uniforms, 0.02, 'shrub');
    this.heatherMat = makeFoliageBandMaterial(foliage.heather, this.uniforms, 0.035, 'shrub');
    this.blueberryMat = makeFoliageBandMaterial(foliage.blueberry, this.uniforms, 0.03, 'shrub');
    this.alpineMossMat = makeFoliageBandMaterial(foliage.alpineMoss, this.uniforms, 0.0, 'shrub');
    this.lichenBoulderMat = makeFoliageBandMaterial(foliage.lichenBoulder, this.uniforms, 0.0, 'shrub');
    this.snowBushMat = makeFoliageBandMaterial(foliage.snowBush, this.uniforms, 0.025, 'shrub');
    this.frostedGrassMat = makeFoliageBandMaterial(foliage.frostedGrass, this.uniforms, 0.04, 'shrub');
    this.frozenSeedHeadMat = makeFoliageBandMaterial(foliage.frozenSeedHead, this.uniforms, 0.035, 'shrub');
    this.hardyWhiteFlowerMat = makeFoliageBandMaterial(foliage.hardyWhiteFlower, this.uniforms, 0.04, 'shrub');
    this.snowStoneMat = makeFoliageBandMaterial(foliage.snowStone, this.uniforms, 0.0, 'shrub');
    this.snowJuniperMat = makeFoliageBandMaterial(foliage.snowJuniper, this.uniforms, 0.015, 'shrub');

    this.coniferDepth = makeAnimatedDepthMat(foliage.conifer, this.uniforms, 0.032, 'conifer');
    this.broadDepth = makeAnimatedDepthMat(foliage.broadleaf, this.uniforms, 0.036, 'broadleaf');
    this.birchDepth = makeAnimatedDepthMat(foliage.birch, this.uniforms, 0.04, 'birch');
    this.dwarfDepth = makeAnimatedDepthMat(foliage.dwarfPine, this.uniforms, 0.025, 'dwarf');
    this.pineDepth = makeAnimatedDepthMat(foliage.pine, this.uniforms, 0.028, 'pine');
    this.willowDepth = makeAnimatedDepthMat(foliage.willow, this.uniforms, 0.055, 'willow');
    this.autumnDepth = makeAnimatedDepthMat(foliage.autumnBroadleaf, this.uniforms, 0.036, 'autumn');
    this.deadTreeDepth = makeAnimatedDepthMat(foliage.deadTree, this.uniforms, 0.008, 'dead');

    this.allocatePools();

    this.group.name = 'vegetation';
    scene.add(this.group);
  }

  private makeBucket(
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    capacity: number,
    depthMat?: THREE.MeshDepthMaterial,
    allowShadow = false,
  ): PooledBucket {
    const cap = Math.max(64, Math.round(capacity));
    const mesh = new THREE.InstancedMesh(geo, mat, cap);
    mesh.count = 0;
    mesh.frustumCulled = false; // Per-cell CPU frustum culling fills only visible instances
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    if (depthMat) mesh.customDepthMaterial = depthMat;
    mesh.castShadow = allowShadow && this.castShadows;
    this.group.add(mesh);
    return { mesh, capacity: cap, used: 0 };
  }

  private disposeBucket(b: PooledBucket | undefined): void {
    if (!b) return;
    this.group.remove(b.mesh);
    b.mesh.dispose();
  }

  private allocatePools(): void {
    this.disposeBucket(this.nearConifers);
    this.disposeBucket(this.nearBroads);
    this.disposeBucket(this.nearBirches);
    this.disposeBucket(this.nearDwarves);
    this.disposeBucket(this.nearPines);
    this.disposeBucket(this.nearWillows);
    this.disposeBucket(this.nearAutumns);
    this.disposeBucket(this.nearDeadTrees);
    this.disposeBucket(this.nearTrunks);
    this.disposeBucket(this.nearFallenLogs);
    this.disposeBucket(this.nearBushes);
    this.disposeBucket(this.nearFerns);
    this.disposeBucket(this.nearGrass);
    this.disposeBucket(this.nearTallGrass);
    this.disposeBucket(this.nearDryTufts);
    this.disposeBucket(this.nearWildflowers);
    this.disposeBucket(this.nearWildflowersCool);
    this.disposeBucket(this.nearStones);
    this.disposeBucket(this.nearReeds);
    this.disposeBucket(this.nearSedges);
    this.disposeBucket(this.nearSaplingsConifer);
    this.disposeBucket(this.nearSaplingsBroad);
    this.disposeBucket(this.nearSaplingTrunks);
    this.disposeBucket(this.nearMushrooms);
    this.disposeBucket(this.nearJunipers);
    this.disposeBucket(this.nearHeathers);
    this.disposeBucket(this.nearBlueberries);
    this.disposeBucket(this.nearAlpineMosses);
    this.disposeBucket(this.nearLichenBoulders);
    this.disposeBucket(this.nearSnowBushes);
    this.disposeBucket(this.nearFrostedGrass);
    this.disposeBucket(this.nearFrozenSeedHeads);
    this.disposeBucket(this.nearHardyWhiteFlowers);
    this.disposeBucket(this.nearSnowStones);
    this.disposeBucket(this.nearSnowJunipers);

    const nearCap = Math.max(256, this.cfg.MAX_NEAR_TREES);

    this.nearConifers = this.makeBucket(this.cardGeo, this.coniferMat, nearCap, this.coniferDepth, true);
    this.nearBroads = this.makeBucket(this.cardGeo, this.broadMat, nearCap, this.broadDepth, true);
    this.nearBirches = this.makeBucket(this.cardGeo, this.birchMat, Math.ceil(nearCap * 0.65), this.birchDepth, true);
    this.nearDwarves = this.makeBucket(this.cardGeo, this.dwarfMat, Math.ceil(nearCap * 0.55), this.dwarfDepth, true);
    this.nearPines = this.makeBucket(this.cardGeo, this.pineMat, Math.ceil(nearCap * 0.45), this.pineDepth, true);
    this.nearWillows = this.makeBucket(this.cardGeo, this.willowMat, Math.ceil(nearCap * 0.25), this.willowDepth, true);
    this.nearAutumns = this.makeBucket(this.cardGeo, this.autumnMat, Math.ceil(nearCap * 0.45), this.autumnDepth, true);
    this.nearDeadTrees = this.makeBucket(this.cardGeo, this.deadTreeMat, Math.ceil(nearCap * 0.22), this.deadTreeDepth, true);
    this.nearTrunks = this.makeBucket(this.trunkGeo, this.trunkMat, nearCap, undefined, true);
    this.nearFallenLogs = this.makeBucket(this.trunkGeo, this.fallenLogMat, Math.ceil(nearCap * 0.16));
    this.nearBushes = this.makeBucket(this.cardGeo, this.bushMat, Math.ceil(nearCap * 0.55));
    this.nearFerns = this.makeBucket(this.cardGeo, this.fernMat, Math.ceil(nearCap * 0.65));
    this.nearGrass = this.makeBucket(this.cardGeo, this.grassMat, nearCap);
    this.nearTallGrass = this.makeBucket(this.cardGeo, this.tallGrassMat, Math.ceil(nearCap * 0.85));
    this.nearDryTufts = this.makeBucket(this.cardGeo, this.dryTuftMat, Math.ceil(nearCap * 0.45));
    this.nearWildflowers = this.makeBucket(this.cardGeo, this.wildflowerMat, Math.ceil(nearCap * 0.55));
    this.nearWildflowersCool = this.makeBucket(this.cardGeo, this.wildflowerCoolMat, Math.ceil(nearCap * 0.45));
    this.nearStones = this.makeBucket(this.cardGeo, this.stoneMat, Math.ceil(nearCap * 0.35));
    this.nearReeds = this.makeBucket(this.cardGeo, this.reedMat, Math.ceil(nearCap * 0.30));
    this.nearSedges = this.makeBucket(this.cardGeo, this.sedgeMat, Math.ceil(nearCap * 0.30));
    this.nearSaplingsConifer = this.makeBucket(this.cardGeo, this.saplingConiferMat, Math.ceil(nearCap * 0.22));
    this.nearSaplingsBroad = this.makeBucket(this.cardGeo, this.saplingBroadMat, Math.ceil(nearCap * 0.22));
    this.nearSaplingTrunks = this.makeBucket(this.trunkGeo, this.trunkMat, Math.ceil(nearCap * 0.44));
    this.nearMushrooms = this.makeBucket(this.cardGeo, this.mushroomMat, Math.ceil(nearCap * 0.30));
    this.nearJunipers = this.makeBucket(this.cardGeo, this.juniperMat, Math.ceil(nearCap * 0.40));
    this.nearHeathers = this.makeBucket(this.cardGeo, this.heatherMat, Math.ceil(nearCap * 0.45));
    this.nearBlueberries = this.makeBucket(this.cardGeo, this.blueberryMat, Math.ceil(nearCap * 0.45));
    this.nearAlpineMosses = this.makeBucket(this.cardGeo, this.alpineMossMat, Math.ceil(nearCap * 0.45));
    this.nearLichenBoulders = this.makeBucket(this.cardGeo, this.lichenBoulderMat, Math.ceil(nearCap * 0.35));
    this.nearSnowBushes = this.makeBucket(this.cardGeo, this.snowBushMat, Math.ceil(nearCap * 0.45));
    this.nearFrostedGrass = this.makeBucket(this.cardGeo, this.frostedGrassMat, Math.ceil(nearCap * 0.65));
    this.nearFrozenSeedHeads = this.makeBucket(this.cardGeo, this.frozenSeedHeadMat, Math.ceil(nearCap * 0.35));
    this.nearHardyWhiteFlowers = this.makeBucket(this.cardGeo, this.hardyWhiteFlowerMat, Math.ceil(nearCap * 0.30));
    this.nearSnowStones = this.makeBucket(this.cardGeo, this.snowStoneMat, Math.ceil(nearCap * 0.35));
    this.nearSnowJunipers = this.makeBucket(this.cardGeo, this.snowJuniperMat, Math.ceil(nearCap * 0.40));
  }

  applyConfig(cfg: AppConfig): void {
    const needRealloc = cfg.MAX_NEAR_TREES > this.nearConifers.capacity;
    this.cfg = cfg;
    if (needRealloc) this.allocatePools();
    this.invalidateCells();
  }

  /** When true, emits only procedural bushes/grass/ferns/flowers/logs near the player (baked trees handle all trees). */
  setUndergrowthOnly(on: boolean): void {
    if (this.undergrowthOnly === on) return;
    this.undergrowthOnly = on;
    this.invalidateCells();
  }

  setQualityScale(densityScale: number, radiusScale: number): void {
    const nextD = clamp(densityScale, 0.0, 1.5);
    const nextR = clamp(radiusScale, 0.4, 1.0);
    if (
      Math.abs(nextD - this.qualityDensityScale) < 0.02 &&
      Math.abs(nextR - this.qualityRadiusScale) < 0.02
    ) {
      return;
    }
    this.qualityDensityScale = nextD;
    this.qualityRadiusScale = nextR;
    this.invalidateCells();
  }

  setUndergrowthDensityScale(densityScale: number): void {
    this.setQualityScale(densityScale, this.qualityRadiusScale);
  }

  setVisible(v: boolean): void {
    this.group.visible = v;
  }

  setCastShadows(cast: boolean): void {
    if (this.castShadows === cast) return;
    this.castShadows = cast;
    this.nearConifers.mesh.castShadow = cast;
    this.nearBroads.mesh.castShadow = cast;
    this.nearBirches.mesh.castShadow = cast;
    this.nearDwarves.mesh.castShadow = cast;
    this.nearPines.mesh.castShadow = cast;
    this.nearWillows.mesh.castShadow = cast;
    this.nearAutumns.mesh.castShadow = cast;
    this.nearDeadTrees.mesh.castShadow = cast;
    this.nearTrunks.mesh.castShadow = cast;
  }

  setChunkField(key: string, minX: number, minZ: number, sizeM: number, field: ForestField): void {
    const prev = this.fields.get(key);
    const entry = { minX, minZ, sizeM, field };
    this.fields.set(key, entry);
    this.lastFieldHit = entry;
    if (prev && prev.minX === minX && prev.minZ === minZ && prev.sizeM === sizeM && forestDensityOrSpeciesEqual(prev.field, field)) {
      return;
    }
    // Keep old cells visible until replacement cells finish building
    this.invalidateRegion(minX, minZ, sizeM, true);
  }

  private waterSdfFn: ((wx: number, wz: number) => number) | null = null;
  private waterMarginM = 6;

  setWaterExclusion(fn: ((wx: number, wz: number) => number) | null, marginM = 6): void {
    this.waterSdfFn = fn;
    this.waterMarginM = marginM;
    this.invalidateCells();
  }

  /** Provides deterministic map seed & per-sample biome/bank/moisture/slope context for ground cover. */
  setGroundContext(
    seed: number,
    provider: ((wx: number, wz: number, out: GroundContext) => void) | null,
  ): void {
    this.mapSeed = seed | 0;
    this.groundContextProvider = provider;
    this.invalidateCells();
  }

  setSnowConfig(enabled: boolean, baseSnowLineM: number): void {
    this.uniforms.uSnowEnabled.value = enabled ? 1 : 0;
    this.uniforms.uSnowLineM.value = baseSnowLineM;
  }

  setSunnyGlades(sites: ReadonlyArray<SunnyGladeSite>): void {
    this.sunnyGlades = sites.slice(0, MAX_ACTIVE_GLADES);
    this.uniforms.uGladeCount.value = this.sunnyGlades.length;
    const arr = this.uniforms.uGladeCenters.value;
    for (let i = 0; i < MAX_ACTIVE_GLADES; i++) {
      const s = this.sunnyGlades[i];
      if (s) arr[i].set(s.cx, s.cz, s.radiusM * s.aspect * 0.92, 1);
      else arr[i].set(0, 0, 1, 0);
    }
    this.invalidateCells();
  }

  getSunnyGlades(): ReadonlyArray<SunnyGladeSite> {
    return this.sunnyGlades;
  }

  setGladeGoldenFactor(factor01: number): void {
    this.uniforms.uGladeGolden.value = clamp(factor01, 0, 1);
  }

  removeChunk(key: string): void {
    const prev = this.fields.get(key);
    if (!prev) return;
    if (this.lastFieldHit === prev) this.lastFieldHit = null;
    this.fields.delete(key);
    this.invalidateRegion(prev.minX, prev.minZ, prev.sizeM, false);
  }

  invalidateCells(): void {
    this.nearCells.clear();
    this.buildQueue.length = 0;
    this.buildQueuedKeys.clear();
    this.lastScanX = Infinity;
    this.packDirty = true;
  }

  private invalidateRegion(minX: number, minZ: number, sizeM: number, markStale: boolean): void {
    const maxX = minX + sizeM;
    const maxZ = minZ + sizeM;
    for (const [k, c] of this.nearCells.entries()) {
      const half = NEAR_CELL_M * 0.5;
      if (c.cx + half >= minX && c.cx - half <= maxX && c.cz + half >= minZ && c.cz - half <= maxZ) {
        if (markStale) c.stale = true;
        else this.nearCells.delete(k);
      }
    }
    this.lastScanX = Infinity;
    if (!markStale) this.packDirty = true;
  }

  sampleForestAt(wx: number, wz: number): ForestSample | null {
    let base: ForestSample | null = null;
    const cached = this.lastFieldHit;
    if (
      cached &&
      wx >= cached.minX &&
      wx <= cached.minX + cached.sizeM &&
      wz >= cached.minZ &&
      wz <= cached.minZ + cached.sizeM
    ) {
      const u = (wx - cached.minX) / cached.sizeM;
      const v = (wz - cached.minZ) / cached.sizeM;
      base = sampleForestFieldUV(cached.field, u, v);
    } else {
      for (const entry of this.fields.values()) {
        if (
          wx >= entry.minX &&
          wx <= entry.minX + entry.sizeM &&
          wz >= entry.minZ &&
          wz <= entry.minZ + entry.sizeM
        ) {
          this.lastFieldHit = entry;
          const u = (wx - entry.minX) / entry.sizeM;
          const v = (wz - entry.minZ) / entry.sizeM;
          base = sampleForestFieldUV(entry.field, u, v);
          break;
        }
      }
    }

    if (this.sunnyGlades.length > 0) {
      for (let i = 0; i < this.sunnyGlades.length; i++) {
        const g = this.sunnyGlades[i];
        const nd = computeGladeNormDist(wx, wz, g);
        if (nd < 0.88) {
          // Wide open sunny meadow clearing with wildflowers & grass
          const shrubEdge = clamp((nd - 0.35) / 0.55, 0.25, 0.85);
          return {
            density: 0,
            species: SPECIES_BROADLEAF,
            heightM: 18,
            shrubDensity: shrubEdge,
            forestType: FOREST_TYPE_SUNNY_GLADE,
          };
        }
        if (nd < 1.38) {
          // Lush natural framing ring of tall conifers, broadleaf oaks & birches (matches ref images)
          const ringT = 1.0 - Math.abs((nd - 1.12) / 0.26);
          const ringD = clamp(0.62 + ringT * 0.34, 0.58, 0.96);
          const roll = hash2D(Math.floor(wx * 0.08), Math.floor(wz * 0.08), 9613 + g.id);
          const sp =
            roll > 0.62
              ? SPECIES_BROADLEAF
              : roll > 0.42
                ? SPECIES_BIRCH
                : roll > 0.22
                  ? SPECIES_CONIFER
                  : SPECIES_PINE;
          return {
            density: Math.max(base?.density ?? 0, ringD),
            species: sp,
            heightM: Math.max(base?.heightM ?? 20, 22 + roll * 9),
            shrubDensity: Math.max(base?.shrubDensity ?? 0.5, 0.72),
            forestType: base?.forestType ?? FOREST_TYPE_SUNNY_GLADE,
          };
        }
      }
    }

    return base;
  }

  private buildCachedCell(cellX: number, cellZ: number): CachedCell | null {
    const cellSize = NEAR_CELL_M;
    const cx = (cellX + 0.5) * cellSize;
    const cz = (cellZ + 0.5) * cellSize;
    const centerH = this.sampler.heightAt(cx, cz);
    if (centerH === null) return null;

    const effDensity = clamp(this.cfg.FOREST_DENSITY_SCALE * this.qualityDensityScale, 0.0, 2.0);
    if (effDensity <= 0.01) {
      const empty = new Float32Array(0);
      return {
        key: `near:${cellX},${cellZ}`,
        cellX,
        cellZ,
        cx,
        cy: centerH,
        cz,
        radius: cellSize * 0.72,
        conifers: empty,
        broads: empty,
        birches: empty,
        dwarves: empty,
        pines: empty,
        willows: empty,
        autumns: empty,
        deadTrees: empty,
        trunks: empty,
        fallenLogs: empty,
        bushes: empty,
        ferns: empty,
        grass: empty,
        tallGrass: empty,
        dryTufts: empty,
        wildflowers: empty,
        wildflowersCool: empty,
        stones: empty,
        reeds: empty,
        sedges: empty,
        saplingsConifer: empty,
        saplingsBroad: empty,
        saplingTrunks: empty,
        mushrooms: empty,
        junipers: empty,
        heathers: empty,
        blueberries: empty,
        alpineMosses: empty,
        lichenBoulders: empty,
        snowBushes: empty,
        frostedGrass: empty,
        frozenSeedHeads: empty,
        hardyWhiteFlowers: empty,
        snowStones: empty,
        snowJunipers: empty,
        trunksColl: [],
        casters: [],
        treeCount: 0,
        undergrowthCount: 0,
      };
    }
    const maxPerCell = this.undergrowthOnly ? 1100 : 1400;
    const ctx = this._groundCtx;

    const instances = generateCellInstances({
      cellX,
      cellZ,
      cellSizeM: cellSize,
      band: 'near',
      densityScale: effDensity,
      maxInstances: maxPerCell,
      seed: this.mapSeed,
      sampleAt: (wx, wz) => {
        const base = this.sampleForestAt(wx, wz);
        if (!base || !this.groundContextProvider) return base;
        ctx.biomeCode = undefined;
        ctx.bankCode = undefined;
        ctx.bankWeight = undefined;
        ctx.moisture = undefined;
        ctx.altRatio = undefined;
        ctx.slopeDeg = undefined;
        ctx.waterDistM = undefined;
        ctx.snowCoverage = undefined;
        ctx.snowDeep = undefined;
        this.groundContextProvider(wx, wz, ctx);
        if (ctx.biomeCode !== undefined) base.biomeCode = ctx.biomeCode;
        if (ctx.bankCode !== undefined) base.bankCode = ctx.bankCode;
        if (ctx.bankWeight !== undefined) base.bankWeight = ctx.bankWeight;
        if (ctx.moisture !== undefined) base.moisture = ctx.moisture;
        if (ctx.altRatio !== undefined) base.altRatio = ctx.altRatio;
        if (ctx.slopeDeg !== undefined) base.slopeDeg = ctx.slopeDeg;
        if (ctx.waterDistM !== undefined) base.waterDistM = ctx.waterDistM;
        if (ctx.snowCoverage !== undefined) base.snowCoverage = ctx.snowCoverage;
        if (ctx.snowDeep !== undefined) base.snowDeep = ctx.snowDeep;
        return base;
      },
    });

    const conifers: number[] = [];
    const broads: number[] = [];
    const birches: number[] = [];
    const dwarves: number[] = [];
    const pines: number[] = [];
    const willows: number[] = [];
    const autumns: number[] = [];
    const deadTrees: number[] = [];
    const trunks: number[] = [];
    const fallenLogs: number[] = [];
    const bushes: number[] = [];
    const ferns: number[] = [];
    const grass: number[] = [];
    const tallGrass: number[] = [];
    const dryTufts: number[] = [];
    const wildflowers: number[] = [];
    const wildflowersCool: number[] = [];
    const stones: number[] = [];
    const reeds: number[] = [];
    const sedges: number[] = [];
    const saplingsConifer: number[] = [];
    const saplingsBroad: number[] = [];
    const saplingTrunks: number[] = [];
    const mushrooms: number[] = [];
    const junipers: number[] = [];
    const heathers: number[] = [];
    const blueberries: number[] = [];
    const alpineMosses: number[] = [];
    const lichenBoulders: number[] = [];
    const snowBushes: number[] = [];
    const frostedGrass: number[] = [];
    const frozenSeedHeads: number[] = [];
    const hardyWhiteFlowers: number[] = [];
    const snowStones: number[] = [];
    const snowJunipers: number[] = [];
    const trunksColl: TrunkCollider[] = [];
    const casters: BlobCaster[] = [];

    let minY = centerH;
    let maxY = centerH;
    let treeCount = 0;
    let undergrowthCount = 0;

    for (let i = 0; i < instances.length; i++) {
      const inst = instances[i];
      if (this.undergrowthOnly && !inst.isUndergrowth) continue;

      // Block normal trees/flora on water & beaches; allow riparian reeds/sedges right outside water
      if (this.waterSdfFn) {
        const sdfDist = this.waterSdfFn(inst.wx, inst.wz);
        const gk = inst.groundKind;
        const clearance = inst.isUndergrowth
          ? gk === 'reed' || gk === 'sedge'
            ? 1.0
            : gk === 'stone'
              ? 1.8
              : Math.max(this.waterMarginM, 3.8)
          : inst.species === SPECIES_WILLOW
            ? Math.max(4.5, this.waterMarginM * 0.65)
            : Math.max(this.waterMarginM, inst.widthM * 0.58 + 3.5);
        if (sdfDist < clearance) continue;
      }
      const h = this.sampler.heightAt(inst.wx, inst.wz);
      if (h === null) continue;
      if (!shouldPlaceOnTerrainSlope(this.sampler, inst.wx, inst.wz, h, inst.isUndergrowth, inst.groundKind)) {
        continue;
      }
      if (h < minY) minY = h;
      if (h + inst.heightM > maxY) maxY = h + inst.heightM;

      if (inst.isUndergrowth) {
        const gk = inst.groundKind ?? (inst.species === SPECIES_BROADLEAF || hash2D(Math.round(inst.wx), Math.round(inst.wz), 8819) > 0.52 ? 'fern' : 'bush');
        if (gk === 'fallenLog') {
          const logLen = inst.widthM;
          const logRad = inst.heightM * 0.5;
          _pos.set(inst.wx, h + logRad * 0.48, inst.wz);
          _euler.set(0, inst.yaw, Math.PI * 0.5 + (inst.tilt ?? 0));
          _quat.setFromEuler(_euler);
          _scale.set(logRad, logLen, logRad);
          _m4.compose(_pos, _quat, _scale);
          for (let k = 0; k < 16; k++) fallenLogs.push(_m4.elements[k]);
          undergrowthCount++;
          continue;
        }
        const sinkY =
          gk === 'mushroom' || gk === 'alpineMoss'
            ? 0.04
            : gk === 'stone' || gk === 'lichenBoulder' || gk === 'snowStone'
              ? 0.09
              : gk === 'reed' || gk === 'sedge'
                ? 0.12
                : gk === 'sapling'
                  ? 0.18
                  : 0.14;
        _pos.set(inst.wx, h - sinkY, inst.wz);
        _euler.set(0, inst.yaw, 0);
        _quat.setFromEuler(_euler);
        _scale.set(inst.widthM, inst.heightM, inst.widthM);
        _m4.compose(_pos, _quat, _scale);
        let target: number[];
        if (gk === 'fern') target = ferns;
        else if (gk === 'grass') target = grass;
        else if (gk === 'tallGrass') target = tallGrass;
        else if (gk === 'dryTuft') target = dryTufts;
        else if (gk === 'wildflower') target = wildflowers;
        else if (gk === 'wildflowerCool') target = wildflowersCool;
        else if (gk === 'stone') target = stones;
        else if (gk === 'reed') target = reeds;
        else if (gk === 'sedge') target = sedges;
        else if (gk === 'mushroom') target = mushrooms;
        else if (gk === 'juniper') target = junipers;
        else if (gk === 'heather') target = heathers;
        else if (gk === 'blueberry') target = blueberries;
        else if (gk === 'alpineMoss') target = alpineMosses;
        else if (gk === 'lichenBoulder') target = lichenBoulders;
        else if (gk === 'snowBush') target = snowBushes;
        else if (gk === 'frostedGrass') target = frostedGrass;
        else if (gk === 'frozenSeedHead') target = frozenSeedHeads;
        else if (gk === 'hardyWhiteFlower') target = hardyWhiteFlowers;
        else if (gk === 'snowStone') target = snowStones;
        else if (gk === 'snowJuniper') target = snowJunipers;
        else if (gk === 'sapling') {
          const isConif =
            inst.species === SPECIES_CONIFER ||
            inst.species === SPECIES_PINE ||
            inst.species === SPECIES_DWARF_PINE;
          const crownBaseFrac = isConif ? 0.14 : 0.30;
          const crownH = inst.heightM * (1 - crownBaseFrac);
          _pos.set(inst.wx, h - 0.18 + inst.heightM * crownBaseFrac, inst.wz);
          _euler.set(0, inst.yaw, 0);
          _quat.setFromEuler(_euler);
          _scale.set(inst.widthM, crownH, inst.widthM);
          _m4.compose(_pos, _quat, _scale);
          target = isConif ? saplingsConifer : saplingsBroad;
          for (let k = 0; k < 16; k++) target.push(_m4.elements[k]);

          // Emit a real grounded 4-sided wooden trunk connecting every sapling crown to the ground
          const sapTrunkR = clamp(inst.heightM * 0.032, 0.07, 0.15);
          const sapTrunkH = inst.heightM * (isConif ? 0.68 : 0.62);
          _pos.set(inst.wx, h - 0.24, inst.wz);
          _scale.set(sapTrunkR, sapTrunkH, sapTrunkR);
          _m4.compose(_pos, _quat, _scale);
          for (let k = 0; k < 16; k++) saplingTrunks.push(_m4.elements[k]);
          undergrowthCount++;
          continue;
        } else {
          target = bushes;
        }
        for (let k = 0; k < 16; k++) target.push(_m4.elements[k]);
        undergrowthCount++;
        continue;
      }

      // Near individual tree (streamed real-world tile mode only)
      _euler.set(0, inst.yaw, 0);
      _quat.setFromEuler(_euler);

      const crownBaseFrac =
        inst.species === SPECIES_DWARF_PINE ||
        inst.species === SPECIES_PINE ||
        inst.species === SPECIES_WILLOW ||
        inst.species === SPECIES_DEAD_TREE
          ? 0.0
          : inst.species === SPECIES_CONIFER
            ? 0.14
            : 0.30;
      const crownH = inst.heightM * (1 - crownBaseFrac);
      _pos.set(inst.wx, h - 0.3 + inst.heightM * crownBaseFrac, inst.wz);
      _scale.set(inst.widthM, crownH, inst.widthM);
      _m4.compose(_pos, _quat, _scale);

      const crownTarget =
        inst.species === SPECIES_CONIFER
          ? conifers
          : inst.species === SPECIES_BROADLEAF
            ? broads
            : inst.species === SPECIES_BIRCH
              ? birches
              : inst.species === SPECIES_PINE
                ? pines
                : inst.species === SPECIES_WILLOW
                  ? willows
                  : inst.species === SPECIES_AUTUMN_BROADLEAF
                    ? autumns
                    : inst.species === SPECIES_DEAD_TREE
                      ? deadTrees
                      : dwarves;
      for (let k = 0; k < 16; k++) crownTarget.push(_m4.elements[k]);

      if (inst.species !== SPECIES_DWARF_PINE && inst.trunkRadiusM > 0) {
        if (
          inst.species !== SPECIES_PINE &&
          inst.species !== SPECIES_WILLOW &&
          inst.species !== SPECIES_DEAD_TREE
        ) {
          const trunkH = inst.heightM * (inst.species === SPECIES_CONIFER ? 0.68 : 0.60);
          _pos.set(inst.wx, h - 0.35, inst.wz);
          _scale.set(inst.trunkRadiusM, trunkH, inst.trunkRadiusM);
          _m4.compose(_pos, _quat, _scale);
          for (let k = 0; k < 16; k++) trunks.push(_m4.elements[k]);
        }
        trunksColl.push({ x: inst.wx, z: inst.wz, radius: inst.trunkRadiusM });
      }

      if (inst.species !== SPECIES_DEAD_TREE && casters.length < 18) {
        casters.push({ x: inst.wx, y: h, z: inst.wz, radius: clamp(inst.widthM * 0.42, 1.8, 5.4) });
      }
      treeCount++;
    }

    const cy = (minY + maxY) * 0.5;
    const radius = Math.hypot(cellSize * 0.72, (maxY - minY) * 0.5) + 12;

    return {
      key: `near:${cellX},${cellZ}`,
      cellX,
      cellZ,
      cx,
      cy,
      cz,
      radius,
      conifers: new Float32Array(conifers),
      broads: new Float32Array(broads),
      birches: new Float32Array(birches),
      dwarves: new Float32Array(dwarves),
      pines: new Float32Array(pines),
      willows: new Float32Array(willows),
      autumns: new Float32Array(autumns),
      deadTrees: new Float32Array(deadTrees),
      trunks: new Float32Array(trunks),
      fallenLogs: new Float32Array(fallenLogs),
      bushes: new Float32Array(bushes),
      ferns: new Float32Array(ferns),
      grass: new Float32Array(grass),
      tallGrass: new Float32Array(tallGrass),
      dryTufts: new Float32Array(dryTufts),
      wildflowers: new Float32Array(wildflowers),
      wildflowersCool: new Float32Array(wildflowersCool),
      stones: new Float32Array(stones),
      reeds: new Float32Array(reeds),
      sedges: new Float32Array(sedges),
      saplingsConifer: new Float32Array(saplingsConifer),
      saplingsBroad: new Float32Array(saplingsBroad),
      saplingTrunks: new Float32Array(saplingTrunks),
      mushrooms: new Float32Array(mushrooms),
      junipers: new Float32Array(junipers),
      heathers: new Float32Array(heathers),
      blueberries: new Float32Array(blueberries),
      alpineMosses: new Float32Array(alpineMosses),
      lichenBoulders: new Float32Array(lichenBoulders),
      snowBushes: new Float32Array(snowBushes),
      frostedGrass: new Float32Array(frostedGrass),
      frozenSeedHeads: new Float32Array(frozenSeedHeads),
      hardyWhiteFlowers: new Float32Array(hardyWhiteFlowers),
      snowStones: new Float32Array(snowStones),
      snowJunipers: new Float32Array(snowJunipers),
      trunksColl,
      casters,
      treeCount,
      undergrowthCount,
    };
  }

  private getEffectiveNearRadius(): number {
    return clamp(this.cfg.FOREST_NEAR_RADIUS_M * this.qualityRadiusScale, 45, 280);
  }

  private getEffectiveGroundRadius(): number {
    return clamp(GROUND_RADIUS_M * this.qualityRadiusScale, 42, 82);
  }

  private scanNeededCells(px: number, pz: number): void {
    const streamR = this.undergrowthOnly ? this.getEffectiveGroundRadius() + 8 : this.getEffectiveNearRadius();
    const keepR = streamR + NEAR_CELL_M * 1.1;

    for (const [k, c] of this.nearCells.entries()) {
      if (Math.hypot(c.cx - px, c.cz - pz) > keepR) {
        this.nearCells.delete(k);
        this.packDirty = true;
      }
    }

    const gx0 = Math.floor((px - streamR) / NEAR_CELL_M);
    const gx1 = Math.floor((px + streamR) / NEAR_CELL_M);
    const gz0 = Math.floor((pz - streamR) / NEAR_CELL_M);
    const gz1 = Math.floor((pz + streamR) / NEAR_CELL_M);
    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const cx = (gx + 0.5) * NEAR_CELL_M;
        const cz = (gz + 0.5) * NEAR_CELL_M;
        const d = Math.hypot(cx - px, cz - pz);
        if (d > streamR + NEAR_CELL_M * 0.6) continue;
        const k = `near:${gx},${gz}`;
        const existingCell = this.nearCells.get(k);
        if ((existingCell && !existingCell.stale) || this.buildQueuedKeys.has(k)) continue;
        if (this.sampler.heightAt(cx, cz) === null) continue;
        this.buildQueuedKeys.add(k);
        this.buildQueue.push({ key: k, cellX: gx, cellZ: gz, distSq: d * d });
      }
    }

    this.buildQueue.sort((a, b) => a.distSq - b.distSq);
  }

  private pumpCellBuilds(budgetMs = 2.2): void {
    if (this.buildQueue.length === 0) return;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let builtAny = false;

    while (this.buildQueue.length > 0) {
      const next = this.buildQueue.shift()!;
      this.buildQueuedKeys.delete(next.key);
      const cell = this.buildCachedCell(next.cellX, next.cellZ);
      if (cell) {
        this.nearCells.set(next.key, cell);
        this.packDirty = true;
      }
      builtAny = true;
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (builtAny && now - t0 >= budgetMs) break;
    }
  }

  private appendBucket(bucket: PooledBucket, src: Float32Array, maxToKeep?: number): number {
    const srcCount = (src.length / 16) | 0;
    if (srcCount === 0) return 0;
    const capRemain = bucket.capacity - bucket.used;
    const allowed = maxToKeep !== undefined ? Math.min(capRemain, maxToKeep, srcCount) : Math.min(capRemain, srcCount);
    if (allowed <= 0) return 0;
    const dst = bucket.mesh.instanceMatrix.array as Float32Array;
    const floats = allowed * 16;
    dst.set(floats === src.length ? src : src.subarray(0, floats), bucket.used * 16);
    bucket.used += allowed;
    return allowed;
  }

  private resetBucket(b: PooledBucket): void {
    b.used = 0;
  }

  private finalizeBucket(b: PooledBucket): void {
    b.mesh.count = b.used;
    if (b.used > 0) {
      b.mesh.instanceMatrix.clearUpdateRanges();
      b.mesh.instanceMatrix.addUpdateRange(0, b.used * 16);
      b.mesh.instanceMatrix.needsUpdate = true;
    }
  }

  private packVisibleInstances(camera: THREE.Camera, px: number, pz: number): void {
    this.resetBucket(this.nearConifers);
    this.resetBucket(this.nearBroads);
    this.resetBucket(this.nearBirches);
    this.resetBucket(this.nearDwarves);
    this.resetBucket(this.nearPines);
    this.resetBucket(this.nearWillows);
    this.resetBucket(this.nearAutumns);
    this.resetBucket(this.nearDeadTrees);
    this.resetBucket(this.nearTrunks);
    this.resetBucket(this.nearFallenLogs);
    this.resetBucket(this.nearBushes);
    this.resetBucket(this.nearFerns);
    this.resetBucket(this.nearGrass);
    this.resetBucket(this.nearTallGrass);
    this.resetBucket(this.nearDryTufts);
    this.resetBucket(this.nearWildflowers);
    this.resetBucket(this.nearWildflowersCool);
    this.resetBucket(this.nearStones);
    this.resetBucket(this.nearReeds);
    this.resetBucket(this.nearSedges);
    this.resetBucket(this.nearSaplingsConifer);
    this.resetBucket(this.nearSaplingsBroad);
    this.resetBucket(this.nearSaplingTrunks);
    this.resetBucket(this.nearMushrooms);
    this.resetBucket(this.nearJunipers);
    this.resetBucket(this.nearHeathers);
    this.resetBucket(this.nearBlueberries);
    this.resetBucket(this.nearAlpineMosses);
    this.resetBucket(this.nearLichenBoulders);
    this.resetBucket(this.nearSnowBushes);
    this.resetBucket(this.nearFrostedGrass);
    this.resetBucket(this.nearFrozenSeedHeads);
    this.resetBucket(this.nearHardyWhiteFlowers);
    this.resetBucket(this.nearSnowStones);
    this.resetBucket(this.nearSnowJunipers);

    camera.updateMatrixWorld();
    _projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    _frustum.setFromProjectionMatrix(_projScreen);

    const streamR = this.undergrowthOnly ? this.getEffectiveGroundRadius() + 8 : this.getEffectiveNearRadius();
    const maxNearTrees = this.cfg.MAX_NEAR_TREES;

    // Order near cells nearest-first so instance cap keeps the closest canopy & ground cover crisp
    const visibleNear: Array<{ cell: CachedCell; distSq: number }> = [];
    for (const c of this.nearCells.values()) {
      const dx = c.cx - px;
      const dz = c.cz - pz;
      const dSq = dx * dx + dz * dz;
      if (dSq > (streamR + NEAR_CELL_M * 0.85) ** 2) continue;
      if (dSq > 64 * 64) {
        _sphere.set(_pos.set(c.cx, c.cy, c.cz), c.radius);
        if (!_frustum.intersectsSphere(_sphere)) continue;
      }
      visibleNear.push({ cell: c, distSq: dSq });
    }
    visibleNear.sort((a, b) => a.distSq - b.distSq);

    let nearUsed = 0;
    let undergrowthUsed = 0;
    for (let i = 0; i < visibleNear.length; i++) {
      const c = visibleNear[i].cell;
      if (!this.undergrowthOnly && nearUsed < maxNearTrees) {
        let budget = maxNearTrees - nearUsed;
        const a1 = this.appendBucket(this.nearConifers, c.conifers, budget);
        budget -= a1;
        const a2 = this.appendBucket(this.nearBroads, c.broads, budget);
        budget -= a2;
        const a3 = this.appendBucket(this.nearBirches, c.birches, budget);
        budget -= a3;
        const a4 = this.appendBucket(this.nearDwarves, c.dwarves, budget);
        budget -= a4;
        const a5 = this.appendBucket(this.nearPines, c.pines, budget);
        budget -= a5;
        const a6 = this.appendBucket(this.nearWillows, c.willows, budget);
        budget -= a6;
        const a7 = this.appendBucket(this.nearAutumns, c.autumns, budget);
        budget -= a7;
        const a8 = this.appendBucket(this.nearDeadTrees, c.deadTrees, budget);
        nearUsed += a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8;
        this.appendBucket(this.nearTrunks, c.trunks, maxNearTrees - this.nearTrunks.used);
      }
      undergrowthUsed += this.appendBucket(this.nearFallenLogs, c.fallenLogs);
      undergrowthUsed += this.appendBucket(this.nearBushes, c.bushes);
      undergrowthUsed += this.appendBucket(this.nearFerns, c.ferns);
      undergrowthUsed += this.appendBucket(this.nearGrass, c.grass);
      undergrowthUsed += this.appendBucket(this.nearTallGrass, c.tallGrass);
      undergrowthUsed += this.appendBucket(this.nearDryTufts, c.dryTufts);
      undergrowthUsed += this.appendBucket(this.nearWildflowers, c.wildflowers);
      undergrowthUsed += this.appendBucket(this.nearWildflowersCool, c.wildflowersCool);
      undergrowthUsed += this.appendBucket(this.nearStones, c.stones);
      undergrowthUsed += this.appendBucket(this.nearReeds, c.reeds);
      undergrowthUsed += this.appendBucket(this.nearSedges, c.sedges);
      undergrowthUsed += this.appendBucket(this.nearSaplingsConifer, c.saplingsConifer);
      undergrowthUsed += this.appendBucket(this.nearSaplingsBroad, c.saplingsBroad);
      this.appendBucket(this.nearSaplingTrunks, c.saplingTrunks);
      undergrowthUsed += this.appendBucket(this.nearMushrooms, c.mushrooms);
      undergrowthUsed += this.appendBucket(this.nearJunipers, c.junipers);
      undergrowthUsed += this.appendBucket(this.nearHeathers, c.heathers);
      undergrowthUsed += this.appendBucket(this.nearBlueberries, c.blueberries);
      undergrowthUsed += this.appendBucket(this.nearAlpineMosses, c.alpineMosses);
      undergrowthUsed += this.appendBucket(this.nearLichenBoulders, c.lichenBoulders);
      undergrowthUsed += this.appendBucket(this.nearSnowBushes, c.snowBushes);
      undergrowthUsed += this.appendBucket(this.nearFrostedGrass, c.frostedGrass);
      undergrowthUsed += this.appendBucket(this.nearFrozenSeedHeads, c.frozenSeedHeads);
      undergrowthUsed += this.appendBucket(this.nearHardyWhiteFlowers, c.hardyWhiteFlowers);
      undergrowthUsed += this.appendBucket(this.nearSnowStones, c.snowStones);
      undergrowthUsed += this.appendBucket(this.nearSnowJunipers, c.snowJunipers);
    }

    this.finalizeBucket(this.nearConifers);
    this.finalizeBucket(this.nearBroads);
    this.finalizeBucket(this.nearBirches);
    this.finalizeBucket(this.nearDwarves);
    this.finalizeBucket(this.nearPines);
    this.finalizeBucket(this.nearWillows);
    this.finalizeBucket(this.nearAutumns);
    this.finalizeBucket(this.nearDeadTrees);
    this.finalizeBucket(this.nearTrunks);
    this.finalizeBucket(this.nearFallenLogs);
    this.finalizeBucket(this.nearBushes);
    this.finalizeBucket(this.nearFerns);
    this.finalizeBucket(this.nearGrass);
    this.finalizeBucket(this.nearTallGrass);
    this.finalizeBucket(this.nearDryTufts);
    this.finalizeBucket(this.nearWildflowers);
    this.finalizeBucket(this.nearWildflowersCool);
    this.finalizeBucket(this.nearStones);
    this.finalizeBucket(this.nearReeds);
    this.finalizeBucket(this.nearSedges);
    this.finalizeBucket(this.nearSaplingsConifer);
    this.finalizeBucket(this.nearSaplingsBroad);
    this.finalizeBucket(this.nearSaplingTrunks);
    this.finalizeBucket(this.nearMushrooms);
    this.finalizeBucket(this.nearJunipers);
    this.finalizeBucket(this.nearHeathers);
    this.finalizeBucket(this.nearBlueberries);
    this.finalizeBucket(this.nearAlpineMosses);
    this.finalizeBucket(this.nearLichenBoulders);
    this.finalizeBucket(this.nearSnowBushes);
    this.finalizeBucket(this.nearFrostedGrass);
    this.finalizeBucket(this.nearFrozenSeedHeads);
    this.finalizeBucket(this.nearHardyWhiteFlowers);
    this.finalizeBucket(this.nearSnowStones);
    this.finalizeBucket(this.nearSnowJunipers);

    this.activeCounts = {
      nearTrees: nearUsed,
      midClumps: 0,
      undergrowth: undergrowthUsed,
    };
  }

  update(
    elapsed: number,
    weather: WeatherState,
    camera: THREE.Camera,
    playerPos: THREE.Vector3,
    isTerrain: boolean,
  ): void {
    this.uniforms.uWindTime.value = elapsed;
    this.uniforms.uWindDir.value.set(weather.windDirX, weather.windDirZ);
    this.uniforms.uWindStrength.value = weather.windSpeed;
    this.uniforms.uCameraPos.value.copy(camera.position);
    this.uniforms.uNearRadius.value = this.getEffectiveNearRadius();
    this.uniforms.uGroundRadius.value = this.getEffectiveGroundRadius();

    if (!isTerrain || !this.cfg.ENABLE_DENSE_FOREST) {
      this.group.visible = false;
      this.activeCounts = { nearTrees: 0, midClumps: 0, undergrowth: 0 };
      return;
    }
    this.group.visible = true;

    const px = playerPos.x;
    const pz = playerPos.z;
    const needScan =
      !Number.isFinite(this.lastScanX) ||
      Math.hypot(px - this.lastScanX, pz - this.lastScanZ) > 20 ||
      (this.buildQueue.length === 0 && elapsed - this.lastScanTime > 1.2);
    if (needScan) {
      this.scanNeededCells(px, pz);
      this.lastScanX = px;
      this.lastScanZ = pz;
      this.lastScanTime = elapsed;
    }

    this.pumpCellBuilds(4.5);

    const yaw = camera.rotation.y;
    const pitch = camera.rotation.x;
    const camMoved = !Number.isFinite(this.lastPackX) ? Infinity : Math.hypot(px - this.lastPackX, pz - this.lastPackZ);
    const camTurned = Math.abs(yaw - this.lastPackYaw) + Math.abs(pitch - this.lastPackPitch);
    if (this.packDirty || camMoved > 1.5 || camTurned > 0.03) {
      this.packVisibleInstances(camera, px, pz);
      this.packDirty = false;
      this.lastPackX = px;
      this.lastPackZ = pz;
      this.lastPackYaw = yaw;
      this.lastPackPitch = pitch;
    }
  }

  getCounts(): VegetationCounts {
    return this.activeCounts;
  }

  collectNearbyTrunks(px: number, pz: number, radiusM: number, out: TrunkCollider[]): void {
    out.length = 0;
    if (!this.cfg.ENABLE_DENSE_FOREST) return;
    const gx0 = Math.floor((px - radiusM) / NEAR_CELL_M);
    const gx1 = Math.floor((px + radiusM) / NEAR_CELL_M);
    const gz0 = Math.floor((pz - radiusM) / NEAR_CELL_M);
    const gz1 = Math.floor((pz + radiusM) / NEAR_CELL_M);
    const maxSq = radiusM * radiusM;

    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const cell = this.nearCells.get(`near:${gx},${gz}`);
        if (!cell) continue;
        const list = cell.trunksColl;
        for (let i = 0; i < list.length; i++) {
          const t = list[i];
          const dx = t.x - px;
          const dz = t.z - pz;
          if (dx * dx + dz * dz <= maxSq) {
            out.push(t);
          }
        }
      }
    }
  }

  collectNearbyCasters(px: number, pz: number, maxDist: number, limit: number, out: BlobCaster[]): void {
    if (!this.cfg.ENABLE_DENSE_FOREST) return;
    const gx0 = Math.floor((px - maxDist) / NEAR_CELL_M);
    const gx1 = Math.floor((px + maxDist) / NEAR_CELL_M);
    const gz0 = Math.floor((pz - maxDist) / NEAR_CELL_M);
    const gz1 = Math.floor((pz + maxDist) / NEAR_CELL_M);
    const maxSq = maxDist * maxDist;

    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const cell = this.nearCells.get(`near:${gx},${gz}`);
        if (!cell) continue;
        const list = cell.casters;
        for (let i = 0; i < list.length; i++) {
          const c = list[i];
          const dx = c.x - px;
          const dz = c.z - pz;
          if (dx * dx + dz * dz <= maxSq) {
            out.push(c);
            if (out.length >= limit) return;
          }
        }
      }
    }
  }

  clear(): void {
    this.fields.clear();
    this.lastFieldHit = null;
    this.groundContextProvider = null;
    this.mapSeed = 0;
    this.invalidateCells();
    this.activeCounts = { nearTrees: 0, midClumps: 0, undergrowth: 0 };
  }

  dispose(): void {
    this.clear();
    this.disposeBucket(this.nearConifers);
    this.disposeBucket(this.nearBroads);
    this.disposeBucket(this.nearBirches);
    this.disposeBucket(this.nearDwarves);
    this.disposeBucket(this.nearPines);
    this.disposeBucket(this.nearWillows);
    this.disposeBucket(this.nearAutumns);
    this.disposeBucket(this.nearDeadTrees);
    this.disposeBucket(this.nearTrunks);
    this.disposeBucket(this.nearFallenLogs);
    this.disposeBucket(this.nearBushes);
    this.disposeBucket(this.nearFerns);
    this.disposeBucket(this.nearGrass);
    this.disposeBucket(this.nearTallGrass);
    this.disposeBucket(this.nearDryTufts);
    this.disposeBucket(this.nearWildflowers);
    this.disposeBucket(this.nearWildflowersCool);
    this.disposeBucket(this.nearStones);
    this.disposeBucket(this.nearReeds);
    this.disposeBucket(this.nearSedges);
    this.disposeBucket(this.nearSaplingsConifer);
    this.disposeBucket(this.nearSaplingsBroad);
    this.disposeBucket(this.nearSaplingTrunks);
    this.disposeBucket(this.nearMushrooms);
    this.disposeBucket(this.nearJunipers);
    this.disposeBucket(this.nearHeathers);
    this.disposeBucket(this.nearBlueberries);
    this.disposeBucket(this.nearAlpineMosses);
    this.disposeBucket(this.nearLichenBoulders);
    this.disposeBucket(this.nearSnowBushes);
    this.disposeBucket(this.nearFrostedGrass);
    this.disposeBucket(this.nearFrozenSeedHeads);
    this.disposeBucket(this.nearHardyWhiteFlowers);
    this.disposeBucket(this.nearSnowStones);
    this.disposeBucket(this.nearSnowJunipers);
    this.cardGeo.dispose();
    this.trunkGeo.dispose();
    this.coniferMat.dispose();
    this.broadMat.dispose();
    this.birchMat.dispose();
    this.dwarfMat.dispose();
    this.pineMat.dispose();
    this.willowMat.dispose();
    this.autumnMat.dispose();
    this.deadTreeMat.dispose();
    this.trunkMat.dispose();
    this.fallenLogMat.dispose();
    this.bushMat.dispose();
    this.fernMat.dispose();
    this.grassMat.dispose();
    this.tallGrassMat.dispose();
    this.dryTuftMat.dispose();
    this.wildflowerMat.dispose();
    this.wildflowerCoolMat.dispose();
    this.stoneMat.dispose();
    this.reedMat.dispose();
    this.sedgeMat.dispose();
    this.saplingConiferMat.dispose();
    this.saplingBroadMat.dispose();
    this.mushroomMat.dispose();
    this.juniperMat.dispose();
    this.heatherMat.dispose();
    this.blueberryMat.dispose();
    this.alpineMossMat.dispose();
    this.lichenBoulderMat.dispose();
    this.snowBushMat.dispose();
    this.frostedGrassMat.dispose();
    this.frozenSeedHeadMat.dispose();
    this.hardyWhiteFlowerMat.dispose();
    this.snowStoneMat.dispose();
    this.snowJuniperMat.dispose();
    this.coniferDepth.dispose();
    this.broadDepth.dispose();
    this.birchDepth.dispose();
    this.dwarfDepth.dispose();
    this.group.parent?.remove(this.group);
  }
}
