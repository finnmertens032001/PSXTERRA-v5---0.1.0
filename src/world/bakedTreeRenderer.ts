/**
 * Deterministic 3-tier baked forest renderer reading exclusively from BakedTreeData:
 * - Tier 1 (0..150 m): full crossed-card tree + 4-sided trunk + collision capsules + blob casters
 * - Tier 2 (150..500 m): exact same tree as ONE cheap camera-facing billboard (2 tris/tree),
 *   sampled from a species-faithful PS1 atlas rendered from the near tree models with 3 variants
 * - Tier 3 (>500 m..view distance): 16 m x 16 m block impostor built only from occupied member trees,
 *   with uneven multi-crown ridgeline outlines, member-derived variation, and crown volume shading
 *
 * Transitions use mathematically complementary 4x4 Bayer screen-door dithering + distance hysteresis
 * with a short fade band so trees never pop, flicker, ghost, move, scale, or rise.
 */

import * as THREE from 'three';
import { clamp } from '../core/math';
import {
  buildImpostorBlocksForCell,
  decodeBakedTree,
  indexBakedTreeCells,
  isBroadleafLikeSpecies,
  isConiferLikeSpecies,
  MIN_TREE_IMPOSTOR_DIST_M,
  resolveTreeTierWithHysteresis,
  speciesCrownBaseFrac,
  TREE_CELL_M,
  TREE_FADE_HALF_M,
  TREE_HYSTERESIS_M,
  TREE_PREFETCH_MARGIN_M,
  TREE_ROOT_SINK_M,
  TREE_TIER_BILLBOARD_END_M,
  TREE_TIER_NEAR_END_M,
  treeCellKey,
  type BakedTreeTier,
  type TreeImpostorBlock,
} from '../terrain/bakedTrees';
import type { HeightSampler } from '../terrain/heightSampler';
import type { BakedTreeCell, BakedTreeData } from '../terrain/mapTypes';
import {
  BILLBOARD_ATLAS_COLS,
  BILLBOARD_ATLAS_ROWS,
  BILLBOARD_CELL_H,
  BILLBOARD_CELL_W,
  IMPOSTOR_ATLAS_COLS,
  IMPOSTOR_ATLAS_ROWS,
  IMPOSTOR_CELL_H,
  IMPOSTOR_CELL_W,
  type FoliageTextureSet,
} from '../textures/foliage';
import type { BlobCaster } from './blobShadows';
import {
  SPECIES_AUTUMN_BROADLEAF,
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DEAD_TREE,
  SPECIES_DWARF_PINE,
  SPECIES_PINE,
  SPECIES_WILLOW,
  type ForestSpeciesCode,
} from './forestField';
import { MAX_ACTIVE_GLADES, type SunnyGladeSite } from './sunnyGlade';
import type { TrunkCollider } from './vegetation';
import type { WeatherState } from './weather';
import { evaluateSnowAt } from './snowZones';

const BAYER_GLSL = `
float worldDitherThreshold(vec3 worldPos, float cellScale) {
  vec3 cell = floor(worldPos * cellScale + 0.5);
  return fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
}
`;

const TREE_VARIATION_GLSL = `
vec3 applyTreeVariation(vec3 col, float hueShift, float brightMult) {
  float luma = dot(col, vec3(0.299, 0.587, 0.114));
  vec3 shifted = col + vec3(hueShift * 0.85, hueShift * 0.18, -hueShift * 0.72) * max(0.25, luma * 2.0);
  return max(vec3(0.0), shifted * brightMult);
}
`;

function speciesToBillboardRow(sp: ForestSpeciesCode): number {
  switch (sp) {
    case SPECIES_CONIFER:
      return 0;
    case SPECIES_BROADLEAF:
      return 1;
    case SPECIES_BIRCH:
      return 2;
    case SPECIES_DWARF_PINE:
      return 3;
    case SPECIES_PINE:
      return 4;
    case SPECIES_WILLOW:
      return 5;
    case SPECIES_AUTUMN_BROADLEAF:
      return 6;
    case SPECIES_DEAD_TREE:
      return 7;
    default:
      return 0;
  }
}

export interface BakedTreeCounts {
  fullTrees: number;
  billboards: number;
  impostorBlocks: number;
}

interface BakedUniforms {
  uWindTime: THREE.IUniform<number>;
  uWindDir: THREE.IUniform<THREE.Vector2>;
  uWindStrength: THREE.IUniform<number>;
  uCameraPos: THREE.IUniform<THREE.Vector3>;
  uSunDir: THREE.IUniform<THREE.Vector3>;
  uNightFactor: THREE.IUniform<number>;
  uNearEnd: THREE.IUniform<number>;
  uBillboardEnd: THREE.IUniform<number>;
  uFadeHalf: THREE.IUniform<number>;
  uViewEnd: THREE.IUniform<number>;
  uGladeGolden: THREE.IUniform<number>;
  uGladeCount: THREE.IUniform<number>;
  uGladeCenters: THREE.IUniform<THREE.Vector4[]>;
  uSnowEnabled: THREE.IUniform<number>;
}

interface MatrixBucket {
  mesh: THREE.InstancedMesh;
  capacity: number;
  used: number;
  hasInfo: boolean;
  hasBlockAttrs: boolean;
  hasSnowAttr: boolean;
}

interface BuiltBakedCell {
  key: string;
  cx: number;
  cz: number;
  centerX: number;
  centerY: number;
  centerZ: number;
  radius: number;
  /** Last assigned CPU tier for hysteresis stability. */
  lastTier: BakedTreeTier;
  // Tier 1: full crossed-card trees + trunks (+ matching ID-seeded tint info & snow frost)
  conifers: Float32Array;
  coniferInfo: Float32Array;
  coniferSnow: Float32Array;
  broads: Float32Array;
  broadInfo: Float32Array;
  broadSnow: Float32Array;
  birches: Float32Array;
  birchInfo: Float32Array;
  birchSnow: Float32Array;
  dwarves: Float32Array;
  dwarfInfo: Float32Array;
  dwarfSnow: Float32Array;
  pines: Float32Array;
  pineInfo: Float32Array;
  pineSnow: Float32Array;
  willows: Float32Array;
  willowInfo: Float32Array;
  willowSnow: Float32Array;
  autumns: Float32Array;
  autumnInfo: Float32Array;
  autumnSnow: Float32Array;
  deadTrees: Float32Array;
  deadInfo: Float32Array;
  deadSnow: Float32Array;
  trunks: Float32Array;
  trunkInfo: Float32Array;
  // Tier 2: single-atlas billboards (all 8 species x 3 variants in 1 draw call)
  billboardMats: Float32Array;
  billboardInfo: Float32Array;
  billboardSnow: Float32Array;
  // Tier 3: 16 m uneven-ridgeline block impostors (1 draw call)
  impostorMats: Float32Array;
  impostorInfo: Float32Array;
  impostorCols: Float32Array;
  impostorShapes: Float32Array;
  impostorSnow: Float32Array;
  // Gameplay queries (active trees only)
  trunksColl: TrunkCollider[];
  casters: BlobCaster[];
  treeCount: number;
  impostorCount: number;
  blocks: TreeImpostorBlock[];
}

function buildCrossedCardGeo(): THREE.BufferGeometry {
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

/**
 * Single vertical quad (2 tris total) centered at x=0, base at y=0, top at y=1.
 * Vertex shader billboards horizontally around Y to face camera, preserving exact baked anchor, width, and height.
 */
function buildSingleBillboardGeo(): THREE.BufferGeometry {
  const hw = 0.5;
  const positions = new Float32Array([
    -hw, 0, 0, hw, 0, 0, -hw, 1, 0,
    hw, 0, 0, hw, 1, 0, -hw, 1, 0,
  ]);
  const uvs = new Float32Array([
    0, 0, 1, 0, 0, 1,
    1, 0, 1, 1, 0, 1,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeVertexNormals();
  return geo;
}

function makeBakedTierMaterial(
  map: THREE.Texture,
  u: BakedUniforms,
  tier: 'full' | 'trunk' | 'billboard' | 'impostor',
  swayAmp: number,
  snowMap?: THREE.Texture,
  isDeciduous = false,
): THREE.MeshLambertMaterial {
  const isTrunk = tier === 'trunk';
  const isBillboard = tier === 'billboard' || tier === 'impostor';
  const isImpostor = tier === 'impostor';
  const mat = new THREE.MeshLambertMaterial({
    map,
    color: 0xffffff,
    alphaTest: isTrunk ? 0.0 : 0.45,
    side: isTrunk ? THREE.FrontSide : THREE.DoubleSide,
  });
  mat.customProgramCacheKey = () =>
    `psx-baked-tree-v6-${tier}-${swayAmp.toFixed(2)}-${snowMap ? 'sn' : 'ns'}-${isDeciduous ? 'dec' : 'evg'}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWindTime = u.uWindTime;
    shader.uniforms.uWindDir = u.uWindDir;
    shader.uniforms.uWindStrength = u.uWindStrength;
    shader.uniforms.uCameraPos = u.uCameraPos;
    shader.uniforms.uSunDir = u.uSunDir;
    shader.uniforms.uNightFactor = u.uNightFactor;
    shader.uniforms.uNearEnd = u.uNearEnd;
    shader.uniforms.uBillboardEnd = u.uBillboardEnd;
    shader.uniforms.uFadeHalf = u.uFadeHalf;
    shader.uniforms.uViewEnd = u.uViewEnd;
    shader.uniforms.uGladeGolden = u.uGladeGolden;
    shader.uniforms.uGladeCount = u.uGladeCount;
    shader.uniforms.uGladeCenters = u.uGladeCenters;
    shader.uniforms.uSnowEnabled = u.uSnowEnabled;
    if (snowMap) shader.uniforms.uSnowMap = { value: snowMap };
    shader.uniforms.uSwayAmp = { value: swayAmp };

    const bbAtlasW = BILLBOARD_ATLAS_COLS * BILLBOARD_CELL_W;
    const bbAtlasH = BILLBOARD_ATLAS_ROWS * BILLBOARD_CELL_H;
    const impAtlasW = IMPOSTOR_ATLAS_COLS * IMPOSTOR_CELL_W;
    const impAtlasH = IMPOSTOR_ATLAS_ROWS * IMPOSTOR_CELL_H;

    const uvRemapVert =
      tier === 'billboard'
        ? `
          float colIdx = aTreeInfo.x;
          float rowIdx = aTreeInfo.y;
          float u0 = colIdx / ${BILLBOARD_ATLAS_COLS.toFixed(1)} + ${(1.5 / bbAtlasW).toFixed(6)};
          float u1 = (colIdx + 1.0) / ${BILLBOARD_ATLAS_COLS.toFixed(1)} - ${(1.5 / bbAtlasW).toFixed(6)};
          float v1 = 1.0 - rowIdx / ${BILLBOARD_ATLAS_ROWS.toFixed(1)} - ${(1.5 / bbAtlasH).toFixed(6)};
          float v0 = 1.0 - (rowIdx + 1.0) / ${BILLBOARD_ATLAS_ROWS.toFixed(1)} + ${(1.5 / bbAtlasH).toFixed(6)};
          #ifdef USE_MAP
            vMapUv = vec2(mix(u0, u1, clamp(uv.x, 0.0, 1.0)), mix(v0, v1, clamp(uv.y, 0.0, 1.0)));
          #endif
        `
        : isImpostor
          ? `
          float colIdx = aTreeInfo.x;
          float rowIdx = aTreeInfo.y;
          float u0 = colIdx / ${IMPOSTOR_ATLAS_COLS.toFixed(1)} + ${(1.5 / impAtlasW).toFixed(6)};
          float u1 = (colIdx + 1.0) / ${IMPOSTOR_ATLAS_COLS.toFixed(1)} - ${(1.5 / impAtlasW).toFixed(6)};
          float v1 = 1.0 - rowIdx / ${IMPOSTOR_ATLAS_ROWS.toFixed(1)} - ${(1.5 / impAtlasH).toFixed(6)};
          float v0 = 1.0 - (rowIdx + 1.0) / ${IMPOSTOR_ATLAS_ROWS.toFixed(1)} + ${(1.5 / impAtlasH).toFixed(6)};
          #ifdef USE_MAP
            vMapUv = vec2(mix(u0, u1, clamp(uv.x, 0.0, 1.0)), mix(v0, v1, clamp(uv.y, 0.0, 1.0)));
          #endif
        `
          : '';

    if (isBillboard) {
      // Y-axis cylindrical billboard in vertex shader: exact baked anchor (col 3), exact width (len col 0), exact height (len col 1)
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uCameraPos;
          ${isImpostor ? 'uniform float uBillboardEnd; uniform float uFadeHalf; uniform float uViewEnd;' : ''}
          attribute vec4 aTreeInfo;
          attribute float aSnowFrost;
          varying vec4 vTreeInfo;
          varying float vSnowFrost;
          varying float vAnchorDist;
          varying vec2 vQuadUv;
          varying vec3 vBakedWorldPos;
          varying vec3 vWorldRight;
          varying vec3 vRightView;
          varying vec3 vUpView;
          ${isImpostor ? 'attribute vec4 aBlockColor; attribute vec2 aBlockShape; varying vec4 vBlockColor; varying vec2 vBlockShape; varying float vImpEnd;' : ''}`,
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
          vQuadUv = uv;
          vTreeInfo = aTreeInfo;
          vSnowFrost = aSnowFrost;
          ${isImpostor ? 'vBlockColor = aBlockColor; vBlockShape = aBlockShape;' : ''}
          ${uvRemapVert}`,
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          #ifdef USE_INSTANCING
            vec3 instAnchor = instanceMatrix[3].xyz;
            float instW = length(instanceMatrix[0].xyz);
            float instH = length(instanceMatrix[1].xyz);
            vec2 toCam = uCameraPos.xz - instAnchor.xz;
            float toCamLen = max(0.001, length(toCam));
            vAnchorDist = toCamLen;
            vec2 fwd = toCam / toCamLen;
            vec2 right = vec2(fwd.y, -fwd.x);
            vec3 localBill = vec3(
              right.x * transformed.x * instW,
              transformed.y * instH,
              right.y * transformed.x * instW
            );
            vBakedWorldPos = instAnchor + localBill;
            vWorldRight = vec3(right.x, 0.0, right.y);
            vRightView = normalize((viewMatrix * vec4(vWorldRight, 0.0)).xyz);
            vUpView = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
            ${
              isImpostor
                ? `float denseEnd = min(uViewEnd, max(uBillboardEnd + 1600.0, uViewEnd * 0.58));
                   float sizeBoost = clamp((instH - 12.0) / 14.0, 0.0, 0.30);
                   bool isProminent = (instH >= 11.0 && aBlockColor.a >= (0.44 - sizeBoost * 0.24));
                   vImpEnd = isProminent ? uViewEnd : denseEnd;`
                : ''
            }
          #else
            vBakedWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
            vAnchorDist = length(vBakedWorldPos.xz - uCameraPos.xz);
            vWorldRight = vec3(1.0, 0.0, 0.0);
            vRightView = vec3(1.0, 0.0, 0.0);
            vUpView = vec3(0.0, 1.0, 0.0);
            ${isImpostor ? 'vImpEnd = uViewEnd;' : ''}
          #endif`,
        )
        .replace(
          '#include <project_vertex>',
          `#ifdef USE_INSTANCING
            vec4 mvPosition = viewMatrix * vec4(vBakedWorldPos, 1.0);
            ${
              isImpostor
                ? `float impFadeStart = max(uBillboardEnd - 45.0, 0.0);
                   if (toCamLen < impFadeStart || toCamLen > vImpEnd + instW) {
                     gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                   } else {
                     gl_Position = projectionMatrix * mvPosition;
                   }`
                : 'gl_Position = projectionMatrix * mvPosition;'
            }
          #else
            #include <project_vertex>
          #endif`,
        );
    } else {
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uCameraPos;
          uniform float uWindTime;
          uniform vec2 uWindDir;
          uniform float uWindStrength;
          uniform float uSwayAmp;
          attribute vec4 aTreeInfo;
          ${!isTrunk ? 'attribute float aSnowFrost; varying float vSnowFrost;' : ''}
          varying vec4 vTreeInfo;
          varying float vAnchorDist;
          varying vec2 vQuadUv;
          varying vec3 vBakedWorldPos;`,
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
          vQuadUv = uv;
          vTreeInfo = aTreeInfo;
          ${!isTrunk ? 'vSnowFrost = aSnowFrost;' : ''}`,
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
        )
        .replace(
          '#include <project_vertex>',
          `#include <project_vertex>
          vec4 bwPos4 = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            bwPos4 = instanceMatrix * bwPos4;
            vAnchorDist = length(instanceMatrix[3].xz - uCameraPos.xz);
          #else
            vAnchorDist = length((modelMatrix * bwPos4).xz - uCameraPos.xz);
          #endif
          vBakedWorldPos = (modelMatrix * bwPos4).xyz;`,
        );
    }

    // Complementary world-position dither cross-fades (stable when moving/rotating, zero popping or ring)
    const fadeCode =
      tier === 'full' || tier === 'trunk'
        ? `
          float fadeNear = max(uFadeHalf, 24.0);
          float camD = vAnchorDist;
          if (camD >= uNearEnd + fadeNear) discard;
          float b = worldDitherThreshold(vBakedWorldPos, 0.75);
          float tNear = smoothstep(uNearEnd - fadeNear, uNearEnd + fadeNear, camD);
          if (b < tNear) discard;
        `
        : tier === 'billboard'
          ? `
          float fadeNear = max(uFadeHalf, 24.0);
          float fadeFar = max(uFadeHalf, 45.0);
          float camD = vAnchorDist;
          if (camD < uNearEnd - fadeNear || camD >= uBillboardEnd + fadeFar) discard;
          float b = worldDitherThreshold(vBakedWorldPos, 0.75);
          float tNear = smoothstep(uNearEnd - fadeNear, uNearEnd + fadeNear, camD);
          float tFar = smoothstep(uBillboardEnd - fadeFar, uBillboardEnd + fadeFar, camD);
          if (b >= tNear || b < tFar) discard;
        `
          : `
          float fadeFar = max(uFadeHalf, 45.0);
          float camD = vAnchorDist;
          if (camD < uBillboardEnd - fadeFar || camD >= vImpEnd) discard;
          float b = worldDitherThreshold(vBakedWorldPos, 0.75);
          float tFar = smoothstep(uBillboardEnd - fadeFar, uBillboardEnd + fadeFar, camD);
          float tView = smoothstep(max(uBillboardEnd + 120.0, vImpEnd - max(260.0, vImpEnd * 0.14)), vImpEnd, camD);
          if (b >= tFar || b < tView) discard;
        `;

    // Uneven multi-crown ridgeline silhouette shaping for Tier 3 far impostors (never flat top blocks)
    const impostorOutlineCode = isImpostor
      ? `
        float seedPhase = vBlockColor.a * 6.28318;
        float p1 = sin(vQuadUv.x * 9.4248 + seedPhase);
        float p2 = sin(vQuadUv.x * 21.991 + seedPhase * 2.37);
        float p3 = cos(vQuadUv.x * 34.557 - seedPhase * 1.41);
        float spireWave = abs(sin(vQuadUv.x * 15.708 + seedPhase * 1.7));
        float impWave = mix(0.55 * p1 + 0.30 * p2 + 0.15 * p3, spireWave * 2.0 - 1.0, vBlockShape.x * 0.55);
        float topCut = 1.0 - (0.04 + vBlockShape.y * 0.24) * clamp(0.5 - 0.5 * impWave, 0.0, 1.0);
        if (vQuadUv.y > topCut) discard;
        float impValley = clamp(0.5 - 0.5 * impWave, 0.0, 1.0);
      `
      : '';

    // Color matching & ID-seeded variation + symmetric sun-side/top/base/gap crown shading
    const shadingCode = isTrunk
      ? `
        diffuseColor.rgb *= mix(1.0, vTreeInfo.w, 0.65);
      `
      : tier === 'full'
        ? `
        diffuseColor.rgb = applyTreeVariation(diffuseColor.rgb, vTreeInfo.z, vTreeInfo.w);
        float nearCrownY = clamp(vQuadUv.y, 0.0, 1.0);
        diffuseColor.rgb *= mix(0.86, 1.06, smoothstep(0.08, 0.90, nearCrownY));
      `
        : tier === 'billboard'
          ? `
        diffuseColor.rgb = applyTreeVariation(diffuseColor.rgb, vTreeInfo.z, vTreeInfo.w);
        float crownH = clamp(vQuadUv.y, 0.0, 1.0);
        float sunSide = clamp(dot(vWorldRight, uSunDir), -1.0, 1.0) * (vQuadUv.x - 0.5) * 2.0;
        float topLit = smoothstep(0.32, 0.95, crownH);
        float baseDark = smoothstep(0.42, 0.02, crownH);
        float sunBoost = max(0.0, sunSide) * 0.10 * (1.0 - baseDark * 0.55) * (1.0 - uNightFactor * 0.65);
        float shadeDim = max(0.0, -sunSide) * 0.10 * (1.0 - uNightFactor * 0.55);
        float texLum = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
        float gapShade = 1.0 - (1.0 - smoothstep(0.05, 0.17, texLum)) * 0.12;
        float crownShade = (0.95 - baseDark * 0.13 + topLit * 0.08 + sunBoost - shadeDim) * gapShade;
        diffuseColor.rgb *= crownShade;
      `
          : `
        vec3 relTint = clamp(vBlockColor.rgb / vec3(0.27, 0.43, 0.22), vec3(0.60), vec3(1.85));
        diffuseColor.rgb *= mix(vec3(1.0), relTint, 0.62);
        diffuseColor.rgb = applyTreeVariation(diffuseColor.rgb, vTreeInfo.z, vTreeInfo.w);
        float crownH = clamp(vQuadUv.y / max(0.45, topCut), 0.0, 1.0);
        float sunSide = clamp(dot(vWorldRight, uSunDir), -1.0, 1.0) * (vQuadUv.x - 0.5) * 2.0;
        float topLit = smoothstep(0.34, 0.96, crownH);
        float baseDark = smoothstep(0.44, 0.02, crownH);
        float sunBoost = max(0.0, sunSide) * 0.08 * (1.0 - baseDark * 0.55) * (1.0 - uNightFactor * 0.65);
        float shadeDim = max(0.0, -sunSide) * 0.08 * (1.0 - uNightFactor * 0.55);
        float gapShade = 1.0 - impValley * 0.14;
        float peakLift = (1.0 - impValley) * topLit * 0.07;
        float crownShade = (0.95 - baseDark * 0.12 + topLit * 0.06 + peakLift + sunBoost - shadeDim) * gapShade;
        diffuseColor.rgb *= crownShade;
      `;

    const contrastAndFogBlock = `#ifdef USE_FOG
            float distBlend = smoothstep(320.0, 1600.0, vAnchorDist);
            vec3 forestTarget = vec3(0.052, 0.092, 0.060);
            ${
              !isTrunk
                ? `float snowTintW = (uSnowEnabled > 0.5) ? clamp(vSnowFrost, 0.0, 1.0) * 0.52 : 0.0;
                   forestTarget = mix(forestTarget, vec3(0.105, 0.140, 0.165), snowTintW);`
                : ''
            }
            float cLuma = dot(gl_FragColor.rgb, vec3(0.299, 0.587, 0.114));
            vec3 compressed = mix(gl_FragColor.rgb, vec3(cLuma), distBlend * 0.36);
            gl_FragColor.rgb = mix(compressed, forestTarget, distBlend * 0.44);
            #ifdef FOG_EXP2
              float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );
            #else
              float fogFactor = smoothstep( fogNear, fogFar, vFogDepth );
            #endif
            gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor, fogFactor );
          #endif`;

    let frag = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uCameraPos;
        uniform vec3 uSunDir;
        uniform float uNightFactor;
        uniform float uNearEnd;
        uniform float uBillboardEnd;
        uniform float uFadeHalf;
        uniform float uViewEnd;
        uniform float uGladeGolden;
        uniform float uGladeCount;
        uniform vec4 uGladeCenters[${MAX_ACTIVE_GLADES}];
        uniform float uSnowEnabled;
        ${snowMap ? 'uniform sampler2D uSnowMap;' : ''}
        varying vec4 vTreeInfo;
        ${!isTrunk ? 'varying float vSnowFrost;' : ''}
        varying float vAnchorDist;
        varying vec2 vQuadUv;
        varying vec3 vBakedWorldPos;
        ${isBillboard ? 'varying vec3 vWorldRight; varying vec3 vRightView; varying vec3 vUpView;' : ''}
        ${isImpostor ? 'varying vec4 vBlockColor; varying vec2 vBlockShape; varying float vImpEnd;' : ''}
        ${BAYER_GLSL}
        ${TREE_VARIATION_GLSL}`,
      )
      .replace(
        '#include <map_fragment>',
        tier === 'full' && snowMap
          ? `#ifdef USE_MAP
              vec4 baseTex = texture2D( map, vMapUv );
              if (uSnowEnabled > 0.5 && vSnowFrost > 0.02) {
                vec4 snowTex = texture2D( uSnowMap, vMapUv );
                ${
                  isDeciduous
                    ? `float swapB = worldDitherThreshold(vBakedWorldPos, 6.0);
                       float leafKeep = 1.0 - smoothstep(0.18, 0.72, vSnowFrost);
                       vec4 pickTex = (swapB < leafKeep) ? baseTex : snowTex;
                       diffuseColor *= pickTex;`
                    : `float snMix = smoothstep(0.02, 0.78, vSnowFrost);
                       vec3 snRgb = mix(baseTex.rgb, snowTex.rgb, snMix);
                       float snAlpha = mix(baseTex.a, max(baseTex.a, snowTex.a), snMix);
                       diffuseColor *= vec4(snRgb, snAlpha);`
                }
              } else {
                diffuseColor *= baseTex;
              }
            #endif`
          : tier === 'billboard'
            ? `#ifdef USE_MAP
                vec4 baseTex = texture2D( map, vMapUv );
                if (uSnowEnabled > 0.5 && vSnowFrost > 0.02) {
                  vec4 snowTex = texture2D( map, vec2(vMapUv.x, vMapUv.y - 0.5) );
                  float bbRow = vTreeInfo.y;
                  bool isDecRow = (bbRow > 0.5 && bbRow < 2.5) || (bbRow > 4.5 && bbRow < 6.5);
                  if (isDecRow) {
                    float swapB = worldDitherThreshold(vBakedWorldPos, 1.5);
                    float leafKeep = 1.0 - smoothstep(0.18, 0.72, vSnowFrost);
                    diffuseColor *= (swapB < leafKeep) ? baseTex : snowTex;
                  } else {
                    float snMix = smoothstep(0.02, 0.78, vSnowFrost);
                    diffuseColor *= vec4(mix(baseTex.rgb, snowTex.rgb, snMix), mix(baseTex.a, max(baseTex.a, snowTex.a), snMix));
                  }
                } else {
                  diffuseColor *= baseTex;
                }
              #endif`
            : isImpostor
              ? `#ifdef USE_MAP
                  vec4 baseTex = texture2D( map, vMapUv );
                  if (uSnowEnabled > 0.5 && vSnowFrost > 0.02) {
                    vec4 snowTex = texture2D( map, vec2(vMapUv.x, vMapUv.y - 0.5) );
                    float snMix = smoothstep(0.02, 0.78, vSnowFrost);
                    diffuseColor *= vec4(mix(baseTex.rgb, snowTex.rgb, snMix), mix(baseTex.a, max(baseTex.a, snowTex.a), snMix));
                  } else {
                    diffuseColor *= baseTex;
                  }
                #endif`
              : '#include <map_fragment>',
      )
      .replace(
        '#include <alphatest_fragment>',
        `#include <alphatest_fragment>
        ${impostorOutlineCode}
        ${fadeCode}
        ${shadingCode}
        if (uGladeGolden > 0.005 && uGladeCount > 0.5) {
          float gWeight = 0.0;
          for (int gi = 0; gi < ${MAX_ACTIVE_GLADES}; gi++) {
            vec4 g = uGladeCenters[gi];
            if (g.w < 0.5) continue;
            float d = length(vBakedWorldPos.xz - g.xy) / max(12.0, g.z * 1.25);
            float w = 1.0 - smoothstep(0.65, 1.48, d);
            gWeight = max(gWeight, w);
          }
          if (gWeight > 0.01) {
            float gm = gWeight * uGladeGolden;
            diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.36, 1.26, 0.78) + vec3(0.08, 0.07, 0.015), gm * ${isTrunk ? '0.45' : '0.72'});
          }
        }`,
      )
      .replace('#include <fog_fragment>', contrastAndFogBlock);

    if (isBillboard) {
      // Gently curve view-space billboard normal toward 3D crown top & flanks without over-brightening ambient sky hemisphere
      frag = frag
        .replace(
          '#include <normal_fragment_begin>',
          `#include <normal_fragment_begin>
          normal = normalize(normal + vUpView * mix(-0.08, 0.22, clamp(vQuadUv.y, 0.0, 1.0)) + vRightView * ((vQuadUv.x - 0.5) * 0.34));
          nonPerturbedNormal = normal;`,
        )
        .replace(
          '#include <envmap_fragment>',
          `if (uNightFactor > 0.05) {
            float nightW = uNightFactor;
            float nRidgeRim = smoothstep(0.36, 0.96, vQuadUv.y);
            float nTexLum = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
            float nGap = clamp(smoothstep(0.44, 0.04, vQuadUv.y) * 0.65 + (1.0 - smoothstep(0.04, 0.16, nTexLum)) * 0.35, 0.0, 1.0);
            outgoingLight *= mix(1.0, mix(0.82, 1.12, nRidgeRim) * (1.0 - nGap * 0.24), nightW);
          }
          #include <envmap_fragment>`,
        );
    } else if (!isTrunk) {
      // Subtle matching base-to-crown night shading on Tier 1 foliage so 150 m night seam is invisible
      frag = frag.replace(
        '#include <envmap_fragment>',
        `if (uNightFactor > 0.05) {
          float nRim1 = smoothstep(0.20, 0.94, vQuadUv.y);
          outgoingLight *= mix(1.0, mix(0.84, 1.06, nRim1), uNightFactor);
        }
        #include <envmap_fragment>`,
      );
    }

    shader.fragmentShader = frag;
  };
  return mat;
}

function makeAnimatedDepthMat(
  map: THREE.Texture,
  u: BakedUniforms,
  swayAmp: number,
  tag: string,
): THREE.MeshDepthMaterial {
  const mat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map,
    alphaTest: 0.45,
    side: THREE.DoubleSide,
  });
  mat.customProgramCacheKey = () => `psx-baked-depth-v2-${tag}-${swayAmp.toFixed(3)}`;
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

export class BakedTreeRenderer {
  private readonly group = new THREE.Group();
  private readonly sampler: HeightSampler;
  private bakedData: BakedTreeData | null = null;
  private cellMap = new Map<string, BakedTreeCell>();
  private builtCells = new Map<string, BuiltBakedCell>();
  private removedIds = new Set<number>();
  private buildQueue: Array<{ key: string; cell: BakedTreeCell; distSq: number }> = [];
  private buildQueuedKeys = new Set<string>();
  private mapHalfM = 3500;
  private viewDistanceM = 6600;
  private qualityRadiusScale = 1.0;

  private readonly uniforms: BakedUniforms = {
    uWindTime: { value: 0 },
    uWindDir: { value: new THREE.Vector2(0.86, 0.51) },
    uWindStrength: { value: 1.0 },
    uCameraPos: { value: new THREE.Vector3() },
    uSunDir: { value: new THREE.Vector3(0.4, 0.7, 0.3).normalize() },
    uNightFactor: { value: 0 },
    uNearEnd: { value: TREE_TIER_NEAR_END_M },
    uBillboardEnd: { value: TREE_TIER_BILLBOARD_END_M },
    uFadeHalf: { value: TREE_FADE_HALF_M },
    uViewEnd: { value: 3400 },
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
  };
  private snowEnabled = false;
  private snowLineM = 1800;
  private snowSeed = 0;

  private readonly cardGeo: THREE.BufferGeometry;
  private readonly billboardGeo: THREE.BufferGeometry;
  private readonly trunkGeo: THREE.CylinderGeometry;

  private readonly mats: THREE.Material[] = [];
  private readonly depthMats: THREE.MeshDepthMaterial[] = [];

  // Tier 1 buckets (full crossed-card trees + trunks)
  private t1Conifers: MatrixBucket;
  private t1Broads: MatrixBucket;
  private t1Birches: MatrixBucket;
  private t1Dwarves: MatrixBucket;
  private t1Pines: MatrixBucket;
  private t1Willows: MatrixBucket;
  private t1Autumns: MatrixBucket;
  private t1DeadTrees: MatrixBucket;
  private t1Trunks: MatrixBucket;

  // Tier 2 single atlas bucket (all 8 species x 3 variants in 1 draw call)
  private t2Billboards: MatrixBucket;

  // Tier 3 single atlas bucket (all 16 m uneven-ridgeline block impostors in 1 draw call)
  private t3Impostors: MatrixBucket;

  private castShadows = false;
  private lastPlayerX = Infinity;
  private lastPlayerZ = Infinity;
  private lastScanX = Infinity;
  private lastScanZ = Infinity;
  private lastPackX = Infinity;
  private lastPackZ = Infinity;
  private lastPackYaw = Infinity;
  private lastPackPitch = Infinity;
  private packDirty = true;
  private activeCounts: BakedTreeCounts = { fullTrees: 0, billboards: 0, impostorBlocks: 0 };

  constructor(
    scene: THREE.Scene,
    foliage: FoliageTextureSet,
    bark: THREE.Texture,
    sampler: HeightSampler,
  ) {
    this.sampler = sampler;
    this.cardGeo = buildCrossedCardGeo();
    this.billboardGeo = buildSingleBillboardGeo();
    this.trunkGeo = new THREE.CylinderGeometry(0.4, 1.0, 1.0, 4, 1, true);
    this.trunkGeo.translate(0, 0.5, 0);

    const coniferMat = makeBakedTierMaterial(foliage.conifer, this.uniforms, 'full', 0.032, foliage.coniferSnow, false);
    const broadMat = makeBakedTierMaterial(foliage.broadleaf, this.uniforms, 'full', 0.036, foliage.broadleafBare, true);
    const birchMat = makeBakedTierMaterial(foliage.birch, this.uniforms, 'full', 0.04, foliage.birchBare, true);
    const dwarfMat = makeBakedTierMaterial(foliage.dwarfPine, this.uniforms, 'full', 0.025, foliage.dwarfPineSnow, false);
    const pineMat = makeBakedTierMaterial(foliage.pine, this.uniforms, 'full', 0.028, foliage.pineSnow, false);
    const willowMat = makeBakedTierMaterial(foliage.willow, this.uniforms, 'full', 0.055, foliage.willowBare, true);
    const autumnMat = makeBakedTierMaterial(foliage.autumnBroadleaf, this.uniforms, 'full', 0.036, foliage.autumnBare, true);
    const deadMat = makeBakedTierMaterial(foliage.deadTree, this.uniforms, 'full', 0.008, foliage.deadTreeSnow, false);
    const trunkMat = makeBakedTierMaterial(bark, this.uniforms, 'trunk', 0.0);

    const bbAtlasMat = makeBakedTierMaterial(foliage.billboardAtlas, this.uniforms, 'billboard', 0.0);
    const impAtlasMat = makeBakedTierMaterial(foliage.impostorAtlas, this.uniforms, 'impostor', 0.0);

    this.mats.push(
      coniferMat, broadMat, birchMat, dwarfMat, pineMat, willowMat, autumnMat, deadMat, trunkMat,
      bbAtlasMat, impAtlasMat,
    );

    const cDepth = makeAnimatedDepthMat(foliage.conifer, this.uniforms, 0.032, 'conifer');
    const bDepth = makeAnimatedDepthMat(foliage.broadleaf, this.uniforms, 0.036, 'broadleaf');
    const brDepth = makeAnimatedDepthMat(foliage.birch, this.uniforms, 0.04, 'birch');
    const dDepth = makeAnimatedDepthMat(foliage.dwarfPine, this.uniforms, 0.025, 'dwarf');
    const pDepth = makeAnimatedDepthMat(foliage.pine, this.uniforms, 0.028, 'pine');
    const wDepth = makeAnimatedDepthMat(foliage.willow, this.uniforms, 0.055, 'willow');
    const aDepth = makeAnimatedDepthMat(foliage.autumnBroadleaf, this.uniforms, 0.036, 'autumn');
    const deadDepth = makeAnimatedDepthMat(foliage.deadTree, this.uniforms, 0.008, 'dead');
    this.depthMats.push(cDepth, bDepth, brDepth, dDepth, pDepth, wDepth, aDepth, deadDepth);

    this.t1Conifers = this.createBucket(this.cardGeo, coniferMat, 4096, true, false, cDepth, true, true);
    this.t1Broads = this.createBucket(this.cardGeo, broadMat, 4096, true, false, bDepth, true, true);
    this.t1Birches = this.createBucket(this.cardGeo, birchMat, 2048, true, false, brDepth, true, true);
    this.t1Dwarves = this.createBucket(this.cardGeo, dwarfMat, 1024, true, false, dDepth, true, true);
    this.t1Pines = this.createBucket(this.cardGeo, pineMat, 2048, true, false, pDepth, true, true);
    this.t1Willows = this.createBucket(this.cardGeo, willowMat, 512, true, false, wDepth, true, true);
    this.t1Autumns = this.createBucket(this.cardGeo, autumnMat, 2048, true, false, aDepth, true, true);
    this.t1DeadTrees = this.createBucket(this.cardGeo, deadMat, 1024, true, false, deadDepth, true, true);
    this.t1Trunks = this.createBucket(this.trunkGeo, trunkMat, 8192, true, false, undefined, true, false);

    this.t2Billboards = this.createBucket(this.billboardGeo, bbAtlasMat, 24576, true, false, undefined, false, true);
    this.t3Impostors = this.createBucket(this.billboardGeo, impAtlasMat, 24576, true, true, undefined, false, true);

    this.group.name = 'baked-trees';
    this.group.visible = false;
    scene.add(this.group);
  }

  private createBucket(
    baseGeo: THREE.BufferGeometry,
    mat: THREE.Material,
    initialCap: number,
    hasInfo: boolean,
    hasBlockAttrs: boolean,
    depthMat?: THREE.MeshDepthMaterial,
    allowShadow = false,
    hasSnowAttr = false,
  ): MatrixBucket {
    const cap = Math.max(256, initialCap);
    const geo = baseGeo.clone();
    if (hasInfo) {
      const infoAttr = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4);
      infoAttr.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute('aTreeInfo', infoAttr);
    }
    if (hasBlockAttrs) {
      const colAttr = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4);
      colAttr.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute('aBlockColor', colAttr);
      const shapeAttr = new THREE.InstancedBufferAttribute(new Float32Array(cap * 2), 2);
      shapeAttr.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute('aBlockShape', shapeAttr);
    }
    if (hasSnowAttr) {
      const snowAttr = new THREE.InstancedBufferAttribute(new Float32Array(cap), 1);
      snowAttr.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute('aSnowFrost', snowAttr);
    }
    const mesh = new THREE.InstancedMesh(geo, mat, cap);
    mesh.count = 0;
    mesh.frustumCulled = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    if (depthMat) mesh.customDepthMaterial = depthMat;
    mesh.castShadow = allowShadow && this.castShadows;
    this.group.add(mesh);
    return { mesh, capacity: cap, used: 0, hasInfo, hasBlockAttrs, hasSnowAttr };
  }

  /** Grows an InstancedMesh capacity cleanly so NO individual tree is ever randomly dropped. */
  private ensureBucketCapacity(b: MatrixBucket, needed: number): void {
    if (needed <= b.capacity) return;
    const newCap = Math.max(needed, Math.ceil(b.capacity * 1.5));
    const oldMesh = b.mesh;
    const oldGeo = oldMesh.geometry;
    const newGeo = oldGeo.clone();

    if (b.hasInfo) {
      const oldInfo = oldGeo.getAttribute('aTreeInfo') as THREE.InstancedBufferAttribute;
      const newInfoArr = new Float32Array(newCap * 4);
      newInfoArr.set((oldInfo.array as Float32Array).subarray(0, b.used * 4));
      const newInfoAttr = new THREE.InstancedBufferAttribute(newInfoArr, 4);
      newInfoAttr.setUsage(THREE.DynamicDrawUsage);
      newGeo.setAttribute('aTreeInfo', newInfoAttr);
    }
    if (b.hasBlockAttrs) {
      const oldCol = oldGeo.getAttribute('aBlockColor') as THREE.InstancedBufferAttribute;
      const newColArr = new Float32Array(newCap * 4);
      newColArr.set((oldCol.array as Float32Array).subarray(0, b.used * 4));
      const newColAttr = new THREE.InstancedBufferAttribute(newColArr, 4);
      newColAttr.setUsage(THREE.DynamicDrawUsage);
      newGeo.setAttribute('aBlockColor', newColAttr);

      const oldShape = oldGeo.getAttribute('aBlockShape') as THREE.InstancedBufferAttribute;
      const newShapeArr = new Float32Array(newCap * 2);
      newShapeArr.set((oldShape.array as Float32Array).subarray(0, b.used * 2));
      const newShapeAttr = new THREE.InstancedBufferAttribute(newShapeArr, 2);
      newShapeAttr.setUsage(THREE.DynamicDrawUsage);
      newGeo.setAttribute('aBlockShape', newShapeAttr);
    }
    if (b.hasSnowAttr) {
      const oldSnow = oldGeo.getAttribute('aSnowFrost') as THREE.InstancedBufferAttribute;
      const newSnowArr = new Float32Array(newCap);
      newSnowArr.set((oldSnow.array as Float32Array).subarray(0, b.used));
      const newSnowAttr = new THREE.InstancedBufferAttribute(newSnowArr, 1);
      newSnowAttr.setUsage(THREE.DynamicDrawUsage);
      newGeo.setAttribute('aSnowFrost', newSnowAttr);
    }

    const newMesh = new THREE.InstancedMesh(newGeo, oldMesh.material, newCap);
    newMesh.frustumCulled = false;
    newMesh.castShadow = oldMesh.castShadow;
    newMesh.customDepthMaterial = oldMesh.customDepthMaterial;
    newMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const oldMatArr = oldMesh.instanceMatrix.array as Float32Array;
    const newMatArr = newMesh.instanceMatrix.array as Float32Array;
    newMatArr.set(oldMatArr.subarray(0, b.used * 16));
    newMesh.count = b.used;
    this.group.remove(oldMesh);
    oldGeo.dispose();
    oldMesh.dispose();
    this.group.add(newMesh);
    b.mesh = newMesh;
    b.capacity = newCap;
  }

  private resetBucket(b: MatrixBucket): void {
    b.used = 0;
  }

  private appendBucketData(
    b: MatrixBucket,
    mats: Float32Array,
    info?: Float32Array,
    blockCols?: Float32Array,
    blockShapes?: Float32Array,
    snow?: Float32Array,
  ): number {
    const count = (mats.length / 16) | 0;
    if (count === 0) return 0;
    this.ensureBucketCapacity(b, b.used + count);
    const dstM = b.mesh.instanceMatrix.array as Float32Array;
    dstM.set(mats, b.used * 16);
    if (b.hasInfo && info) {
      const attr = b.mesh.geometry.getAttribute('aTreeInfo') as THREE.InstancedBufferAttribute;
      (attr.array as Float32Array).set(info, b.used * 4);
    }
    if (b.hasBlockAttrs && blockCols && blockShapes) {
      const colAttr = b.mesh.geometry.getAttribute('aBlockColor') as THREE.InstancedBufferAttribute;
      (colAttr.array as Float32Array).set(blockCols, b.used * 4);
      const shapeAttr = b.mesh.geometry.getAttribute('aBlockShape') as THREE.InstancedBufferAttribute;
      (shapeAttr.array as Float32Array).set(blockShapes, b.used * 2);
    }
    if (b.hasSnowAttr && snow) {
      const sAttr = b.mesh.geometry.getAttribute('aSnowFrost') as THREE.InstancedBufferAttribute;
      (sAttr.array as Float32Array).set(snow, b.used);
    }
    b.used += count;
    return count;
  }

  private finalizeBucket(b: MatrixBucket): void {
    b.mesh.count = b.used;
    if (b.used > 0) {
      b.mesh.instanceMatrix.clearUpdateRanges();
      b.mesh.instanceMatrix.addUpdateRange(0, b.used * 16);
      b.mesh.instanceMatrix.needsUpdate = true;
      if (b.hasInfo) {
        const attr = b.mesh.geometry.getAttribute('aTreeInfo') as THREE.InstancedBufferAttribute;
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, b.used * 4);
        attr.needsUpdate = true;
      }
      if (b.hasBlockAttrs) {
        const colAttr = b.mesh.geometry.getAttribute('aBlockColor') as THREE.InstancedBufferAttribute;
        colAttr.clearUpdateRanges();
        colAttr.addUpdateRange(0, b.used * 4);
        colAttr.needsUpdate = true;
        const shapeAttr = b.mesh.geometry.getAttribute('aBlockShape') as THREE.InstancedBufferAttribute;
        shapeAttr.clearUpdateRanges();
        shapeAttr.addUpdateRange(0, b.used * 2);
        shapeAttr.needsUpdate = true;
      }
      if (b.hasSnowAttr) {
        const sAttr = b.mesh.geometry.getAttribute('aSnowFrost') as THREE.InstancedBufferAttribute;
        sAttr.clearUpdateRanges();
        sAttr.addUpdateRange(0, b.used);
        sAttr.needsUpdate = true;
      }
    }
  }

  setBakedMap(
    data: BakedTreeData | null,
    removedTreeIds: ReadonlyArray<number> = [],
    mapHalfM = 3500,
    viewDistanceM = 6600,
  ): void {
    this.clear();
    this.bakedData = data;
    this.removedIds = new Set(removedTreeIds);
    this.mapHalfM = mapHalfM;
    this.viewDistanceM = Math.max(600, viewDistanceM);
    if (data) {
      this.cellMap = indexBakedTreeCells(data);
    }
    this.lastScanX = Infinity;
    this.lastPackX = Infinity;
    this.packDirty = true;
  }

  hasBakedMap(): boolean {
    return this.bakedData !== null;
  }

  private customNearEndM: number | null = null;
  private customBillboardEndM: number | null = null;
  private customFarEndM: number | null = null;

  private syncTierUniforms(): void {
    this.uniforms.uNearEnd.value = this.getEffectiveNearEnd();
    this.uniforms.uBillboardEnd.value = this.getEffectiveBillboardEnd();
    this.uniforms.uViewEnd.value = this.getEffectiveViewEnd();
  }

  setViewDistance(viewDistM: number): void {
    this.viewDistanceM = Math.max(600, viewDistM);
    this.syncTierUniforms();
    this.lastScanX = Infinity;
    this.lastPackX = Infinity;
    this.packDirty = true;
    if (this.bakedData && Number.isFinite(this.lastPlayerX)) {
      this.warmAround(this.lastPlayerX, this.lastPlayerZ);
    }
  }

  /** Sets explicit tier cutoff distances without moving, scaling, or dropping individual baked trees. */
  setTierDistances(fullTreeDistM: number, billboardDistM: number, farForestDistM: number): void {
    const near = clamp(fullTreeDistM, 60, 260);
    const bb = Math.max(MIN_TREE_IMPOSTOR_DIST_M, near + 60, clamp(billboardDistM, MIN_TREE_IMPOSTOR_DIST_M, 1000));
    const far = Math.max(bb + 150, clamp(farForestDistM, 600, 8500));
    if (
      this.customNearEndM === near &&
      this.customBillboardEndM === bb &&
      this.customFarEndM === far
    ) {
      return;
    }
    this.customNearEndM = near;
    this.customBillboardEndM = bb;
    this.customFarEndM = far;
    this.syncTierUniforms();
    this.lastScanX = Infinity;
    this.lastPackX = Infinity;
    this.packDirty = true;
    if (this.bakedData && Number.isFinite(this.lastPlayerX)) {
      this.warmAround(this.lastPlayerX, this.lastPlayerZ);
    }
  }

  setQualityRadiusScale(radiusScale: number): void {
    const s = clamp(radiusScale, 0.5, 1.0);
    if (Math.abs(s - this.qualityRadiusScale) < 0.02) return;
    this.qualityRadiusScale = s;
    this.syncTierUniforms();
    this.lastScanX = Infinity;
    this.lastPackX = Infinity;
    this.packDirty = true;
    if (this.bakedData && Number.isFinite(this.lastPlayerX)) {
      this.warmAround(this.lastPlayerX, this.lastPlayerZ);
    }
  }

  setCastShadows(cast: boolean): void {
    if (this.castShadows === cast) return;
    this.castShadows = cast;
    this.t1Conifers.mesh.castShadow = cast;
    this.t1Broads.mesh.castShadow = cast;
    this.t1Birches.mesh.castShadow = cast;
    this.t1Dwarves.mesh.castShadow = cast;
    this.t1Pines.mesh.castShadow = cast;
    this.t1Willows.mesh.castShadow = cast;
    this.t1Autumns.mesh.castShadow = cast;
    this.t1DeadTrees.mesh.castShadow = cast;
    this.t1Trunks.mesh.castShadow = cast;
  }

  /** Syncs directional sun vector and night factor for crown shading & night ridgelines. */
  setLightingState(sunDir: THREE.Vector3, nightFactor: number): void {
    this.uniforms.uSunDir.value.copy(sunDir).normalize();
    this.uniforms.uNightFactor.value = clamp(nightFactor, 0, 1);
  }

  setSunnyGlades(sites: ReadonlyArray<SunnyGladeSite>): void {
    const count = Math.min(MAX_ACTIVE_GLADES, sites.length);
    this.uniforms.uGladeCount.value = count;
    const arr = this.uniforms.uGladeCenters.value;
    for (let i = 0; i < MAX_ACTIVE_GLADES; i++) {
      const s = sites[i];
      if (s) arr[i].set(s.cx, s.cz, s.radiusM * s.aspect * 0.92, 1);
      else arr[i].set(0, 0, 1, 0);
    }
  }

  setGladeGoldenFactor(factor01: number): void {
    this.uniforms.uGladeGolden.value = clamp(factor01, 0, 1);
  }

  setSnowConfig(enabled: boolean, baseSnowLineM: number, seed: number): void {
    const changed =
      this.snowEnabled !== enabled ||
      Math.abs(this.snowLineM - baseSnowLineM) > 1 ||
      this.snowSeed !== seed;
    this.snowEnabled = enabled;
    this.snowLineM = baseSnowLineM;
    this.snowSeed = seed;
    this.uniforms.uSnowEnabled.value = enabled ? 1 : 0;
    if (changed && this.bakedData && this.builtCells.size > 0) {
      this.builtCells.clear();
      this.buildQueue.length = 0;
      this.buildQueuedKeys.clear();
      this.lastScanX = Infinity;
      this.lastPackX = Infinity;
      this.packDirty = true;
      if (Number.isFinite(this.lastPlayerX)) {
        this.warmAround(this.lastPlayerX, this.lastPlayerZ);
      }
    }
  }

  setVisible(v: boolean): void {
    this.group.visible = v && this.bakedData !== null;
  }

  /** Removes a tree by stable ID (e.g. chopping), refreshes only its 64 m cell & 16 m impostor block. */
  removeTreeById(treeId: number): number[] {
    if (!this.bakedData || this.removedIds.has(treeId)) {
      return Array.from(this.removedIds);
    }
    this.removedIds.add(treeId);
    for (const [k, cell] of this.cellMap.entries()) {
      for (let i = 0; i < cell.count; i++) {
        if (cell.id[i] === treeId) {
          const rebuilt = this.buildCell(cell, this.builtCells.get(k)?.lastTier);
          if (rebuilt) this.builtCells.set(k, rebuilt);
          else this.builtCells.delete(k);
          this.packDirty = true;
          return Array.from(this.removedIds);
        }
      }
    }
    return Array.from(this.removedIds);
  }

  getRemovedTreeIds(): number[] {
    return Array.from(this.removedIds);
  }

  private getEffectiveNearEnd(): number {
    if (this.customNearEndM !== null) return this.customNearEndM;
    return TREE_TIER_NEAR_END_M * this.qualityRadiusScale;
  }

  private getEffectiveBillboardEnd(): number {
    if (this.customBillboardEndM !== null) {
      return Math.max(MIN_TREE_IMPOSTOR_DIST_M, this.getEffectiveNearEnd() + 60, this.customBillboardEndM);
    }
    return Math.max(
      MIN_TREE_IMPOSTOR_DIST_M,
      this.getEffectiveNearEnd() + 120,
      TREE_TIER_BILLBOARD_END_M * this.qualityRadiusScale,
    );
  }

  private getEffectiveViewEnd(): number {
    const maxMapSpan = this.mapHalfM * 2.9;
    const desired = this.customFarEndM !== null ? this.customFarEndM : this.viewDistanceM * this.qualityRadiusScale;
    return Math.min(maxMapSpan, Math.max(this.getEffectiveBillboardEnd() + 150, desired));
  }

  private buildCell(cell: BakedTreeCell, prevTier?: BakedTreeTier): BuiltBakedCell | null {
    const data = this.bakedData;
    if (!data) return null;
    const cellSizeM = data.cellSizeM;
    const seed = data.seed;
    const heightAt = (wx: number, wz: number) => this.sampler.heightAt(wx, wz) ?? 0;

    const conifers: number[] = [];
    const coniferInfo: number[] = [];
    const coniferSnow: number[] = [];
    const broads: number[] = [];
    const broadInfo: number[] = [];
    const broadSnow: number[] = [];
    const birches: number[] = [];
    const birchInfo: number[] = [];
    const birchSnow: number[] = [];
    const dwarves: number[] = [];
    const dwarfInfo: number[] = [];
    const dwarfSnow: number[] = [];
    const pines: number[] = [];
    const pineInfo: number[] = [];
    const pineSnow: number[] = [];
    const willows: number[] = [];
    const willowInfo: number[] = [];
    const willowSnow: number[] = [];
    const autumns: number[] = [];
    const autumnInfo: number[] = [];
    const autumnSnow: number[] = [];
    const deadTrees: number[] = [];
    const deadInfo: number[] = [];
    const deadSnow: number[] = [];
    const trunks: number[] = [];
    const trunkInfo: number[] = [];

    const bbMats: number[] = [];
    const bbInfo: number[] = [];
    const bbSnow: number[] = [];

    const trunksColl: TrunkCollider[] = [];
    const casters: BlobCaster[] = [];

    let minY = Infinity;
    let maxY = -Infinity;
    let activeTrees = 0;

    for (let i = 0; i < cell.count; i++) {
      const id = cell.id[i];
      if (this.removedIds.has(id)) continue;

      const t = decodeBakedTree(cell, i, cellSizeM, seed, heightAt);
      const baseY = t.wy - TREE_ROOT_SINK_M;
      if (baseY < minY) minY = baseY;
      if (baseY + t.heightM > maxY) maxY = baseY + t.heightM;

      // Exact shared snow frost progression (0..1), starting gradually inside dusting zone
      let snowFrost = 0;
      if (this.snowEnabled) {
        const s = evaluateSnowAt({
          wx: t.wx,
          wz: t.wz,
          elevM: t.wy,
          slopeDeg: 10,
          ridgeCurv: 0,
          northFacing: 0,
          baseSnowLineM: this.snowLineM,
          enabled: true,
          seed: this.snowSeed,
        });
        snowFrost = s.vegetationFrost;
      }

      // Tier 1: full crossed-card tree + optional 4-sided trunk + identical ID-seeded tint info
      _euler.set(0, t.yaw, 0);
      _quat.setFromEuler(_euler);
      const crownBaseFrac = speciesCrownBaseFrac(t.species);
      const crownH = t.heightM * (1 - crownBaseFrac);
      _pos.set(t.wx, baseY + t.heightM * crownBaseFrac, t.wz);
      _scale.set(t.widthM, crownH, t.widthM);
      _m4.compose(_pos, _quat, _scale);

      let targetMats: number[];
      let targetInfo: number[];
      let targetSnow: number[];
      switch (t.species) {
        case SPECIES_CONIFER:
          targetMats = conifers;
          targetInfo = coniferInfo;
          targetSnow = coniferSnow;
          break;
        case SPECIES_BROADLEAF:
          targetMats = broads;
          targetInfo = broadInfo;
          targetSnow = broadSnow;
          break;
        case SPECIES_BIRCH:
          targetMats = birches;
          targetInfo = birchInfo;
          targetSnow = birchSnow;
          break;
        case SPECIES_PINE:
          targetMats = pines;
          targetInfo = pineInfo;
          targetSnow = pineSnow;
          break;
        case SPECIES_WILLOW:
          targetMats = willows;
          targetInfo = willowInfo;
          targetSnow = willowSnow;
          break;
        case SPECIES_AUTUMN_BROADLEAF:
          targetMats = autumns;
          targetInfo = autumnInfo;
          targetSnow = autumnSnow;
          break;
        case SPECIES_DEAD_TREE:
          targetMats = deadTrees;
          targetInfo = deadInfo;
          targetSnow = deadSnow;
          break;
        default:
          targetMats = dwarves;
          targetInfo = dwarfInfo;
          targetSnow = dwarfSnow;
          break;
      }
      for (let k = 0; k < 16; k++) targetMats.push(_m4.elements[k]);
      targetInfo.push(0, 0, t.visual.hueShift, t.visual.brightnessMult);
      targetSnow.push(snowFrost);

      if (t.species !== SPECIES_DWARF_PINE && t.trunkRadiusM > 0) {
        if (
          t.species !== SPECIES_PINE &&
          t.species !== SPECIES_WILLOW &&
          t.species !== SPECIES_DEAD_TREE
        ) {
          const trunkH = t.heightM * (t.species === SPECIES_CONIFER ? 0.68 : 0.60);
          _pos.set(t.wx, baseY, t.wz);
          _scale.set(t.trunkRadiusM, trunkH, t.trunkRadiusM);
          _m4.compose(_pos, _quat, _scale);
          for (let k = 0; k < 16; k++) trunks.push(_m4.elements[k]);
          trunkInfo.push(0, 0, 0, t.visual.brightnessMult);
        }
        trunksColl.push({ x: t.wx, z: t.wz, radius: t.trunkRadiusM });
      }

      if (t.species !== SPECIES_DEAD_TREE && casters.length < 20) {
        casters.push({ x: t.wx, y: t.wy, z: t.wz, radius: clamp(t.widthM * 0.42, 1.8, 5.4) });
      }

      // Tier 2: exact same tree as ONE camera-facing billboard (identical anchor, height, width, species sprite + ID tint + snow frost)
      _pos.set(t.wx, baseY, t.wz);
      _quat.identity();
      _scale.set(t.widthM, t.heightM, t.widthM);
      _m4.compose(_pos, _quat, _scale);
      for (let k = 0; k < 16; k++) bbMats.push(_m4.elements[k]);
      bbInfo.push(
        t.visual.variantIndex,
        speciesToBillboardRow(t.species),
        t.visual.hueShift,
        t.visual.brightnessMult,
      );
      bbSnow.push(snowFrost);

      activeTrees++;
    }

    if (activeTrees === 0) return null;

    // Tier 3: 16 m uneven-ridgeline block impostors built strictly from active member baked trees
    const blocks = buildImpostorBlocksForCell(cell, cellSizeM, seed, heightAt, this.removedIds);
    const impMats: number[] = [];
    const impInfo: number[] = [];
    const impCols: number[] = [];
    const impShapes: number[] = [];
    const impSnow: number[] = [];

    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      const baseY = b.wy - TREE_ROOT_SINK_M;
      if (baseY < minY) minY = baseY;
      if (baseY + b.heightM > maxY) maxY = baseY + b.heightM;
      _pos.set(b.wx, baseY, b.wz);
      _quat.identity();
      _scale.set(b.widthM, b.heightM, b.widthM);
      _m4.compose(_pos, _quat, _scale);
      for (let k = 0; k < 16; k++) impMats.push(_m4.elements[k]);

      const canopyRow = isConiferLikeSpecies(b.species)
        ? 0
        : isBroadleafLikeSpecies(b.species)
          ? 1
          : 2;
      const variantCol = Math.min(IMPOSTOR_ATLAS_COLS - 1, Math.floor(b.outlineSeed * IMPOSTOR_ATLAS_COLS));
      impInfo.push(variantCol, canopyRow, b.hueShift, b.brightMult);
      impCols.push(b.r, b.g, b.b, b.outlineSeed);
      impShapes.push(b.coniferFrac, b.heightSpread);
      let bFrost = 0;
      if (this.snowEnabled) {
        bFrost = evaluateSnowAt({
          wx: b.wx,
          wz: b.wz,
          elevM: b.wy,
          slopeDeg: 10,
          ridgeCurv: 0,
          northFacing: 0,
          baseSnowLineM: this.snowLineM,
          enabled: true,
          seed: this.snowSeed,
        }).vegetationFrost;
      }
      impSnow.push(bFrost);
    }

    const centerX = (cell.cx + 0.5) * cellSizeM;
    const centerZ = (cell.cz + 0.5) * cellSizeM;
    const centerY = (minY + maxY) * 0.5;
    const radius = Math.hypot(cellSizeM * 0.72, (maxY - minY) * 0.5) + 12;

    return {
      key: treeCellKey(cell.cx, cell.cz),
      cx: cell.cx,
      cz: cell.cz,
      centerX,
      centerY,
      centerZ,
      radius,
      lastTier: prevTier ?? 'impostor',
      conifers: new Float32Array(conifers),
      coniferInfo: new Float32Array(coniferInfo),
      coniferSnow: new Float32Array(coniferSnow),
      broads: new Float32Array(broads),
      broadInfo: new Float32Array(broadInfo),
      broadSnow: new Float32Array(broadSnow),
      birches: new Float32Array(birches),
      birchInfo: new Float32Array(birchInfo),
      birchSnow: new Float32Array(birchSnow),
      dwarves: new Float32Array(dwarves),
      dwarfInfo: new Float32Array(dwarfInfo),
      dwarfSnow: new Float32Array(dwarfSnow),
      pines: new Float32Array(pines),
      pineInfo: new Float32Array(pineInfo),
      pineSnow: new Float32Array(pineSnow),
      willows: new Float32Array(willows),
      willowInfo: new Float32Array(willowInfo),
      willowSnow: new Float32Array(willowSnow),
      autumns: new Float32Array(autumns),
      autumnInfo: new Float32Array(autumnInfo),
      autumnSnow: new Float32Array(autumnSnow),
      deadTrees: new Float32Array(deadTrees),
      deadInfo: new Float32Array(deadInfo),
      deadSnow: new Float32Array(deadSnow),
      trunks: new Float32Array(trunks),
      trunkInfo: new Float32Array(trunkInfo),
      billboardMats: new Float32Array(bbMats),
      billboardInfo: new Float32Array(bbInfo),
      billboardSnow: new Float32Array(bbSnow),
      impostorMats: new Float32Array(impMats),
      impostorInfo: new Float32Array(impInfo),
      impostorCols: new Float32Array(impCols),
      impostorShapes: new Float32Array(impShapes),
      impostorSnow: new Float32Array(impSnow),
      trunksColl,
      casters,
      treeCount: activeTrees,
      impostorCount: blocks.length,
      blocks,
    };
  }

  private scanPrefetchCells(px: number, pz: number): void {
    const data = this.bakedData;
    if (!data) return;
    const cellSizeM = data.cellSizeM;
    const viewEnd = this.getEffectiveViewEnd();
    const prefetchR = viewEnd + TREE_PREFETCH_MARGIN_M;
    const evictR = prefetchR + TREE_CELL_M * 3;

    // Evict far cells far beyond prefetch ring
    for (const [k, c] of this.builtCells.entries()) {
      if (Math.hypot(c.centerX - px, c.centerZ - pz) > evictR) {
        this.builtCells.delete(k);
        this.packDirty = true;
      }
    }

    // Recompute distSq for already-queued cells relative to the current player position
    // so cells near a teleport destination are never stuck behind stale queue priorities.
    const evictSq = evictR * evictR;
    let writeIdx = 0;
    for (let i = 0; i < this.buildQueue.length; i++) {
      const item = this.buildQueue[i];
      const cx = (item.cell.cx + 0.5) * cellSizeM;
      const cz = (item.cell.cz + 0.5) * cellSizeM;
      const dSq = (cx - px) * (cx - px) + (cz - pz) * (cz - pz);
      if (dSq > evictSq) {
        this.buildQueuedKeys.delete(item.key);
        continue;
      }
      item.distSq = dSq;
      this.buildQueue[writeIdx++] = item;
    }
    this.buildQueue.length = writeIdx;

    const gx0 = Math.floor((px - prefetchR) / cellSizeM);
    const gx1 = Math.floor((px + prefetchR) / cellSizeM);
    const gz0 = Math.floor((pz - prefetchR) / cellSizeM);
    const gz1 = Math.floor((pz + prefetchR) / cellSizeM);

    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const k = treeCellKey(gx, gz);
        if (this.builtCells.has(k) || this.buildQueuedKeys.has(k)) continue;
        const raw = this.cellMap.get(k);
        if (!raw) continue;
        const cx = (gx + 0.5) * cellSizeM;
        const cz = (gz + 0.5) * cellSizeM;
        const dSq = (cx - px) * (cx - px) + (cz - pz) * (cz - pz);
        this.buildQueuedKeys.add(k);
        this.buildQueue.push({ key: k, cell: raw, distSq: dSq });
      }
    }

    this.buildQueue.sort((a, b) => a.distSq - b.distSq);
  }

  private pumpBuilds(budgetMs = 6.0): void {
    if (this.buildQueue.length === 0) return;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let built = 0;
    while (this.buildQueue.length > 0) {
      const next = this.buildQueue.shift()!;
      this.buildQueuedKeys.delete(next.key);
      const cell = this.buildCell(next.cell);
      if (cell) {
        this.builtCells.set(next.key, cell);
        this.packDirty = true;
      }
      built++;
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (built >= 4 && now - t0 >= budgetMs) break;
    }
  }

  /** Pre-builds nearby cells synchronously right after spawn/teleport/options change so zero near cells lag behind. */
  warmAround(px: number, pz: number, radiusM?: number): void {
    if (!this.bakedData) return;
    this.syncTierUniforms();
    this.lastPlayerX = px;
    this.lastPlayerZ = pz;
    const effectiveRadius = Math.max(radiusM ?? 0, this.getEffectiveBillboardEnd() + TREE_CELL_M * 1.5);
    this.scanPrefetchCells(px, pz);
    const maxSq = effectiveRadius * effectiveRadius;
    const deferred: typeof this.buildQueue = [];
    while (this.buildQueue.length > 0) {
      const next = this.buildQueue.shift()!;
      this.buildQueuedKeys.delete(next.key);
      if (next.distSq <= maxSq) {
        const cell = this.buildCell(next.cell);
        if (cell) this.builtCells.set(next.key, cell);
      } else {
        this.buildQueuedKeys.add(next.key);
        deferred.push(next);
      }
    }
    this.buildQueue = deferred;
    this.lastScanX = px;
    this.lastScanZ = pz;
    this.lastPackX = Infinity;
    this.packDirty = true;
  }

  private packVisible(camera: THREE.Camera, px: number, pz: number): void {
    this.resetBucket(this.t1Conifers);
    this.resetBucket(this.t1Broads);
    this.resetBucket(this.t1Birches);
    this.resetBucket(this.t1Dwarves);
    this.resetBucket(this.t1Pines);
    this.resetBucket(this.t1Willows);
    this.resetBucket(this.t1Autumns);
    this.resetBucket(this.t1DeadTrees);
    this.resetBucket(this.t1Trunks);
    this.resetBucket(this.t2Billboards);
    this.resetBucket(this.t3Impostors);

    camera.updateMatrixWorld();
    _projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    _frustum.setFromProjectionMatrix(_projScreen);

    const nearEnd = this.getEffectiveNearEnd();
    const billboardEnd = this.getEffectiveBillboardEnd();
    const viewEnd = this.getEffectiveViewEnd();
    const halfDiag = TREE_CELL_M * 0.72;
    const crossPad = Math.max(TREE_FADE_HALF_M, 48) + TREE_HYSTERESIS_M + 4;

    let fullTrees = 0;
    let billboards = 0;
    let impostorBlocks = 0;

    for (const c of this.builtCells.values()) {
      const dx = c.centerX - px;
      const dz = c.centerZ - pz;
      const centerDist = Math.hypot(dx, dz);
      const minD = Math.max(0, centerDist - halfDiag);
      const maxD = centerDist + halfDiag;

      if (minD > viewEnd + crossPad) continue;

      if (minD > 90) {
        _sphere.set(_pos.set(c.centerX, c.centerY, c.centerZ), c.radius);
        if (!_frustum.intersectsSphere(_sphere)) continue;
      }

      // Update hysteresis state for this cell
      c.lastTier = resolveTreeTierWithHysteresis(
        centerDist,
        c.lastTier,
        nearEnd,
        billboardEnd,
        TREE_HYSTERESIS_M,
      );

      // Overlap across Bayer cross-fade zones guarantees complementary seamless pixels
      const wantT1 = minD <= nearEnd + crossPad;
      const wantT2 = maxD >= nearEnd - crossPad && minD <= billboardEnd + crossPad;
      const wantT3 = maxD >= billboardEnd - crossPad && minD <= viewEnd + crossPad;

      if (wantT1) {
        this.appendBucketData(this.t1Conifers, c.conifers, c.coniferInfo, undefined, undefined, c.coniferSnow);
        this.appendBucketData(this.t1Broads, c.broads, c.broadInfo, undefined, undefined, c.broadSnow);
        this.appendBucketData(this.t1Birches, c.birches, c.birchInfo, undefined, undefined, c.birchSnow);
        this.appendBucketData(this.t1Dwarves, c.dwarves, c.dwarfInfo, undefined, undefined, c.dwarfSnow);
        this.appendBucketData(this.t1Pines, c.pines, c.pineInfo, undefined, undefined, c.pineSnow);
        this.appendBucketData(this.t1Willows, c.willows, c.willowInfo, undefined, undefined, c.willowSnow);
        this.appendBucketData(this.t1Autumns, c.autumns, c.autumnInfo, undefined, undefined, c.autumnSnow);
        this.appendBucketData(this.t1DeadTrees, c.deadTrees, c.deadInfo, undefined, undefined, c.deadSnow);
        this.appendBucketData(this.t1Trunks, c.trunks, c.trunkInfo);
        fullTrees += c.treeCount;
      }
      if (wantT2) {
        this.appendBucketData(this.t2Billboards, c.billboardMats, c.billboardInfo, undefined, undefined, c.billboardSnow);
        billboards += c.treeCount;
      }
      if (wantT3) {
        this.appendBucketData(
          this.t3Impostors,
          c.impostorMats,
          c.impostorInfo,
          c.impostorCols,
          c.impostorShapes,
          c.impostorSnow,
        );
        impostorBlocks += c.impostorCount;
      }
    }

    this.finalizeBucket(this.t1Conifers);
    this.finalizeBucket(this.t1Broads);
    this.finalizeBucket(this.t1Birches);
    this.finalizeBucket(this.t1Dwarves);
    this.finalizeBucket(this.t1Pines);
    this.finalizeBucket(this.t1Willows);
    this.finalizeBucket(this.t1Autumns);
    this.finalizeBucket(this.t1DeadTrees);
    this.finalizeBucket(this.t1Trunks);
    this.finalizeBucket(this.t2Billboards);
    this.finalizeBucket(this.t3Impostors);

    this.activeCounts = { fullTrees, billboards, impostorBlocks };
  }

  update(
    elapsed: number,
    weather: WeatherState,
    camera: THREE.Camera,
    playerPos: THREE.Vector3,
    enabled: boolean,
  ): void {
    this.uniforms.uWindTime.value = elapsed;
    this.uniforms.uWindDir.value.set(weather.windDirX, weather.windDirZ);
    this.uniforms.uWindStrength.value = weather.windSpeed;
    this.uniforms.uCameraPos.value.copy(camera.position);
    this.syncTierUniforms();

    if (!enabled || !this.bakedData) {
      this.group.visible = false;
      this.activeCounts = { fullTrees: 0, billboards: 0, impostorBlocks: 0 };
      return;
    }
    this.group.visible = true;

    const px = playerPos.x;
    const pz = playerPos.z;
    this.lastPlayerX = px;
    this.lastPlayerZ = pz;
    if (!Number.isFinite(this.lastScanX) || Math.hypot(px - this.lastScanX, pz - this.lastScanZ) > 32) {
      this.scanPrefetchCells(px, pz);
      this.lastScanX = px;
      this.lastScanZ = pz;
    }

    this.pumpBuilds(5.5);

    const yaw = camera.rotation.y;
    const pitch = camera.rotation.x;
    const camMoved = !Number.isFinite(this.lastPackX) ? Infinity : Math.hypot(px - this.lastPackX, pz - this.lastPackZ);
    const camTurned = Math.abs(yaw - this.lastPackYaw) + Math.abs(pitch - this.lastPackPitch);
    if (this.packDirty || camMoved > 2.0 || camTurned > 0.03) {
      this.packVisible(camera, px, pz);
      this.packDirty = false;
      this.lastPackX = px;
      this.lastPackZ = pz;
      this.lastPackYaw = yaw;
      this.lastPackPitch = pitch;
    }
  }

  getCounts(): BakedTreeCounts {
    return this.activeCounts;
  }

  collectNearbyTrunks(px: number, pz: number, radiusM: number, out: TrunkCollider[]): void {
    if (!this.bakedData) return;
    const cellSizeM = this.bakedData.cellSizeM;
    const gx0 = Math.floor((px - radiusM) / cellSizeM);
    const gx1 = Math.floor((px + radiusM) / cellSizeM);
    const gz0 = Math.floor((pz - radiusM) / cellSizeM);
    const gz1 = Math.floor((pz + radiusM) / cellSizeM);
    const maxSq = radiusM * radiusM;

    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const cell = this.builtCells.get(treeCellKey(gx, gz));
        if (!cell) continue;
        const list = cell.trunksColl;
        for (let i = 0; i < list.length; i++) {
          const t = list[i];
          const dx = t.x - px;
          const dz = t.z - pz;
          if (dx * dx + dz * dz <= maxSq) out.push(t);
        }
      }
    }
  }

  collectNearbyCasters(px: number, pz: number, maxDist: number, limit: number, out: BlobCaster[]): void {
    if (!this.bakedData) return;
    const cellSizeM = this.bakedData.cellSizeM;
    const gx0 = Math.floor((px - maxDist) / cellSizeM);
    const gx1 = Math.floor((px + maxDist) / cellSizeM);
    const gz0 = Math.floor((pz - maxDist) / cellSizeM);
    const gz1 = Math.floor((pz + maxDist) / cellSizeM);
    const maxSq = maxDist * maxDist;

    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const cell = this.builtCells.get(treeCellKey(gx, gz));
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
    this.bakedData = null;
    this.cellMap.clear();
    this.builtCells.clear();
    this.removedIds.clear();
    this.buildQueue.length = 0;
    this.buildQueuedKeys.clear();
    this.lastPlayerX = Infinity;
    this.lastPlayerZ = Infinity;
    this.lastScanX = Infinity;
    this.lastPackX = Infinity;
    this.packDirty = true;
    this.activeCounts = { fullTrees: 0, billboards: 0, impostorBlocks: 0 };
    const buckets = [
      this.t1Conifers, this.t1Broads, this.t1Birches, this.t1Dwarves,
      this.t1Pines, this.t1Willows, this.t1Autumns, this.t1DeadTrees, this.t1Trunks,
      this.t2Billboards, this.t3Impostors,
    ];
    for (const b of buckets) {
      b.used = 0;
      b.mesh.count = 0;
    }
    this.group.visible = false;
  }

  dispose(): void {
    this.clear();
    const buckets = [
      this.t1Conifers, this.t1Broads, this.t1Birches, this.t1Dwarves,
      this.t1Pines, this.t1Willows, this.t1Autumns, this.t1DeadTrees, this.t1Trunks,
      this.t2Billboards, this.t3Impostors,
    ];
    for (const b of buckets) {
      this.group.remove(b.mesh);
      b.mesh.geometry.dispose();
      b.mesh.dispose();
    }
    this.cardGeo.dispose();
    this.billboardGeo.dispose();
    this.trunkGeo.dispose();
    for (const m of this.mats) m.dispose();
    for (const d of this.depthMats) d.dispose();
    this.group.parent?.remove(this.group);
  }
}
