/**
 * Scenery-only low-poly outer landscape renderer (~8 km past every edge of the playable map):
 * - 1 draw call: concentric non-uniform ring terrain mesh (~16k tris) snapped exactly to border heights
 *   with a small downward tuck skirt, textured strictly from the PS1 biome RGBA map (zero raw imagery).
 * - 1 draw call: sparse outer river/lake/sea water surface sheet at matching heights & levels.
 * - 1 draw call: streamed outer single-tree billboards (<= 500 m) reusing foliage.billboardAtlas,
 *   matching in-map Tier 2 size, spacing, species, and shading seamlessly across the border.
 * - 1 draw call: far outer clump impostors (> 500 m) rendered as single camera-facing quads
 *   (no crossed-quad vertical seam) reusing foliage.impostorAtlas with complementary Bayer cross-fade.
 * Zero collision, zero shadows, strictly outside the playable map square.
 */

import * as THREE from 'three';
import { clamp, lerp } from '../core/math';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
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
} from '../world/forestField';
import {
  SHADOW_RECEIVER_HELPERS_GLSL,
  SHADOW_RECEIVER_UNIFORMS_GLSL,
} from '../world/shadowShaders';
import {
  TREE_CELL_M,
  TREE_FADE_HALF_M,
  TREE_ROOT_SINK_M,
  TREE_TIER_BILLBOARD_END_M,
} from './bakedTrees';
import type { OuterLandscapeData } from './mapTypes';
import {
  generateOuterTreeCell,
  isTreeStrictlyOutsideMap,
  OUTER_BILLBOARD_FRINGE_M,
  OUTER_BORDER_MARGIN_M,
  OUTER_MIN_CLUMP_DIST_M,
  sampleOuterGroundHeight,
} from './outerLandscapeBuilder';

const RADIAL_FRACS: readonly number[] = [
  0.0, 0.005, 0.012, 0.022, 0.036, 0.056, 0.085, 0.125,
  0.175, 0.24, 0.32, 0.42, 0.54, 0.68, 0.84, 1.0,
];
const SIDE_SEGS = 128;

const BAYER_OUTER_GLSL = `
float worldDitherThresholdOuter(vec3 worldPos, float cellScale) {
  vec3 cell = floor(worldPos * cellScale + 0.5);
  return fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
}
`;

const OUTER_VARIATION_GLSL = `
vec3 applyOuterTreeVariation(vec3 col, float hueShift, float brightMult) {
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

function sampleEdgeFloat(arr: Float32Array, t01: number): number {
  const f = clamp(t01, 0, 1) * (arr.length - 1);
  const i0 = Math.floor(f);
  const i1 = Math.min(arr.length - 1, i0 + 1);
  return lerp(arr[i0], arr[i1], f - i0);
}

function sampleOuterHeight(data: OuterLandscapeData, wx: number, wz: number): number {
  const outerHalf = data.halfM + data.extentM;
  const span = outerHalf * 2;
  const n = data.gridSize;
  const fx = clamp((wx + outerHalf) / span, 0, 1) * (n - 1);
  const fz = clamp((wz + outerHalf) / span, 0, 1) * (n - 1);
  const x0 = Math.floor(fx);
  const z0 = Math.floor(fz);
  const x1 = Math.min(n - 1, x0 + 1);
  const z1 = Math.min(n - 1, z0 + 1);
  const tx = fx - x0;
  const tz = fz - z0;
  const h = data.heights;
  return lerp(
    lerp(h[z0 * n + x0], h[z0 * n + x1], tx),
    lerp(h[z1 * n + x0], h[z1 * n + x1], tx),
    tz,
  );
}

function sampleExactBorderHeight(data: OuterLandscapeData, side: 0 | 1 | 2 | 3, t01: number): number {
  // 0: north (-z, -x -> +x), 1: east (+x, -z -> +z), 2: south (+z, +x -> -x), 3: west (-x, +z -> -z)
  if (side === 0) return sampleEdgeFloat(data.borderHeightsNorth, t01);
  if (side === 1) return sampleEdgeFloat(data.borderHeightsEast, t01);
  if (side === 2) return sampleEdgeFloat(data.borderHeightsSouth, 1 - t01);
  return sampleEdgeFloat(data.borderHeightsWest, 1 - t01);
}

function buildOuterRingGeometry(data: OuterLandscapeData): { geo: THREE.BufferGeometry; triangles: number } {
  const rings = RADIAL_FRACS.length;
  const perimVerts = SIDE_SEGS * 4;
  const totalRingVerts = (rings + 1) * perimVerts; // +1 extra bottom row for seam tuck skirt
  const positions = new Float32Array(totalRingVerts * 3);
  const uvs = new Float32Array(totalRingVerts * 2);

  const half = data.halfM;
  const ext = data.extentM;
  const outerHalf = half + ext;
  const outerSpan = outerHalf * 2;

  const setVert = (vIdx: number, x: number, y: number, z: number) => {
    positions[vIdx * 3] = x;
    positions[vIdx * 3 + 1] = y;
    positions[vIdx * 3 + 2] = z;
    uvs[vIdx * 2] = clamp((x + outerHalf) / outerSpan, 0, 1);
    uvs[vIdx * 2 + 1] = clamp((z + outerHalf) / outerSpan, 0, 1);
  };

  for (let p = 0; p < perimVerts; p++) {
    const side = Math.floor(p / SIDE_SEGS) as 0 | 1 | 2 | 3;
    const local = p % SIDE_SEGS;
    const t = local / SIDE_SEGS;

    for (let r = 0; r < rings; r++) {
      const f = RADIAL_FRACS[r];
      const rh = half + f * ext;
      const coord = -rh + t * (rh * 2);
      let x = 0;
      let z = 0;
      if (side === 0) {
        x = coord;
        z = -rh;
      } else if (side === 1) {
        x = rh;
        z = coord;
      } else if (side === 2) {
        x = -coord;
        z = rh;
      } else {
        x = -rh;
        z = -coord;
      }

      const y =
        r === 0
          ? sampleExactBorderHeight(data, side, t) - 0.15
          : sampleOuterHeight(data, x, z);

      setVert(r * perimVerts + p, x, y, z);
    }

    // Bottom skirt row tucked strictly below inner border ring to prevent any hairline cracks
    const bx = positions[p * 3];
    const by = positions[p * 3 + 1] - 28;
    const bz = positions[p * 3 + 2];
    setVert(rings * perimVerts + p, bx, by, bz);
  }

  const indices: number[] = [];
  // Concentric outward rings (CCW => +Y upward normals)
  for (let r = 0; r < rings - 1; r++) {
    const rowA = r * perimVerts;
    const rowB = (r + 1) * perimVerts;
    for (let p = 0; p < perimVerts; p++) {
      const pNext = (p + 1) % perimVerts;
      const a0 = rowA + p;
      const a1 = rowA + pNext;
      const b0 = rowB + p;
      const b1 = rowB + pNext;
      indices.push(a0, a1, b0);
      indices.push(a1, b1, b0);
    }
  }
  // Downward seam skirt row along ring 0
  const skirtRow = rings * perimVerts;
  for (let p = 0; p < perimVerts; p++) {
    const pNext = (p + 1) % perimVerts;
    const top0 = p;
    const top1 = pNext;
    const bot0 = skirtRow + p;
    const bot1 = skirtRow + pNext;
    indices.push(top0, bot0, top1);
    indices.push(top1, bot0, bot1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return { geo, triangles: indices.length / 3 };
}

function buildOuterWaterGeometry(data: OuterLandscapeData): { geo: THREE.BufferGeometry; triangles: number } | null {
  const n = data.gridSize;
  const outerHalf = data.halfM + data.extentM;
  const outerSpan = outerHalf * 2;
  const cellM = outerSpan / (n - 1);
  const innerHalf = data.halfM;
  const ws = data.waterSurface;

  const positions: number[] = [];
  const indices: number[] = [];
  let vPtr = 0;

  for (let gz = 0; gz < n - 1; gz++) {
    const z0 = -outerHalf + gz * cellM;
    const z1 = z0 + cellM;
    for (let gx = 0; gx < n - 1; gx++) {
      const x0 = -outerHalf + gx * cellM;
      const x1 = x0 + cellM;
      // Skip cells wholly inside the playable map
      if (x0 > -innerHalf && x1 < innerHalf && z0 > -innerHalf && z1 < innerHalf) continue;

      const i00 = gz * n + gx;
      const i10 = i00 + 1;
      const i01 = i00 + n;
      const i11 = i01 + 1;
      const w00 = ws[i00];
      const w10 = ws[i10];
      const w01 = ws[i01];
      const w11 = ws[i11];
      const f00 = Number.isFinite(w00);
      const f10 = Number.isFinite(w10);
      const f01 = Number.isFinite(w01);
      const f11 = Number.isFinite(w11);
      if (!f00 && !f10 && !f01 && !f11) continue;

      let sum = 0;
      let cnt = 0;
      if (f00) { sum += w00; cnt++; }
      if (f10) { sum += w10; cnt++; }
      if (f01) { sum += w01; cnt++; }
      if (f11) { sum += w11; cnt++; }
      const avgY = sum / cnt;

      const y00 = f00 ? w00 : avgY;
      const y10 = f10 ? w10 : avgY;
      const y01 = f01 ? w01 : avgY;
      const y11 = f11 ? w11 : avgY;

      positions.push(
        x0, y00, z0,
        x1, y10, z0,
        x0, y01, z1,
        x1, y11, z1,
      );
      indices.push(vPtr, vPtr + 2, vPtr + 1);
      indices.push(vPtr + 1, vPtr + 2, vPtr + 3);
      vPtr += 4;
    }
  }

  if (indices.length === 0) return null;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return { geo, triangles: indices.length / 3 };
}

/**
 * Single vertical quad (2 tris total) centered at x=0, base at y=0, top at y=1.
 * Vertex shader billboards horizontally around Y to face camera (no crossed-quad vertical seam).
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

interface OuterBillboardCell {
  key: string;
  centerX: number;
  centerY: number;
  centerZ: number;
  radius: number;
  mats: Float32Array;
  info: Float32Array;
  count: number;
}

interface OuterTreeUniforms {
  uCameraPos: THREE.IUniform<THREE.Vector3>;
  uSunDir: THREE.IUniform<THREE.Vector3>;
  uNightFactor: THREE.IUniform<number>;
  uBillboardEnd: THREE.IUniform<number>;
  uFadeHalf: THREE.IUniform<number>;
  uViewEnd: THREE.IUniform<number>;
  uSnowEnabled: THREE.IUniform<number>;
  uSnowLineM: THREE.IUniform<number>;
  uSnowSeed: THREE.IUniform<number>;
}

function makeOuterBillboardMaterial(
  map: THREE.Texture,
  u: OuterTreeUniforms,
  kind: 'billboard' | 'clump',
): THREE.MeshLambertMaterial {
  const isClump = kind === 'clump';
  const mat = new THREE.MeshLambertMaterial({
    map,
    color: 0xffffff,
    alphaTest: 0.45,
    side: THREE.DoubleSide,
    fog: true,
  });
  mat.customProgramCacheKey = () => `psx-outer-tree-v5-${kind}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uCameraPos = u.uCameraPos;
    shader.uniforms.uSunDir = u.uSunDir;
    shader.uniforms.uNightFactor = u.uNightFactor;
    shader.uniforms.uBillboardEnd = u.uBillboardEnd;
    shader.uniforms.uFadeHalf = u.uFadeHalf;
    shader.uniforms.uViewEnd = u.uViewEnd;
    shader.uniforms.uSnowEnabled = u.uSnowEnabled;
    shader.uniforms.uSnowLineM = u.uSnowLineM;
    shader.uniforms.uSnowSeed = u.uSnowSeed;

    const bbAtlasW = BILLBOARD_ATLAS_COLS * BILLBOARD_CELL_W;
    const bbAtlasH = BILLBOARD_ATLAS_ROWS * BILLBOARD_CELL_H;
    const impAtlasW = IMPOSTOR_ATLAS_COLS * IMPOSTOR_CELL_W;
    const impAtlasH = IMPOSTOR_ATLAS_ROWS * IMPOSTOR_CELL_H;

    const uvRemapVert = isClump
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
      : `
        float colIdx = aTreeInfo.x;
        float rowIdx = aTreeInfo.y;
        float u0 = colIdx / ${BILLBOARD_ATLAS_COLS.toFixed(1)} + ${(1.5 / bbAtlasW).toFixed(6)};
        float u1 = (colIdx + 1.0) / ${BILLBOARD_ATLAS_COLS.toFixed(1)} - ${(1.5 / bbAtlasW).toFixed(6)};
        float v1 = 1.0 - rowIdx / ${BILLBOARD_ATLAS_ROWS.toFixed(1)} - ${(1.5 / bbAtlasH).toFixed(6)};
        float v0 = 1.0 - (rowIdx + 1.0) / ${BILLBOARD_ATLAS_ROWS.toFixed(1)} + ${(1.5 / bbAtlasH).toFixed(6)};
        #ifdef USE_MAP
          vMapUv = vec2(mix(u0, u1, clamp(uv.x, 0.0, 1.0)), mix(v0, v1, clamp(uv.y, 0.0, 1.0)));
        #endif
      `;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uCameraPos;
        uniform float uBillboardEnd;
        uniform float uFadeHalf;
        uniform float uViewEnd;
        uniform float uSnowEnabled;
        uniform float uSnowLineM;
        uniform float uSnowSeed;
        attribute vec4 aTreeInfo;
        varying vec4 vTreeInfo;
        varying float vSnowFrost;
        varying float vAnchorDist;
        varying float vImpEnd;
        varying vec2 vQuadUv;
        varying vec3 vOuterTreeWorldPos;
        varying vec3 vWorldRight;
        varying vec3 vRightView;
        varying vec3 vUpView;`,
      )
      .replace(
        '#include <uv_vertex>',
        `#include <uv_vertex>
        vQuadUv = uv;
        vTreeInfo = aTreeInfo;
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
          vOuterTreeWorldPos = instAnchor + localBill;
          vWorldRight = vec3(right.x, 0.0, right.y);
          vRightView = normalize((viewMatrix * vec4(vWorldRight, 0.0)).xyz);
          vUpView = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
          vImpEnd = uViewEnd;
          if (uSnowEnabled > 0.5) {
            float ss = uSnowSeed * 0.0173;
            float swX = instAnchor.x + sin(instAnchor.z * 0.0016 + ss) * 130.0;
            float swZ = instAnchor.z + cos(instAnchor.x * 0.0016 - ss * 0.7) * 130.0;
            float sM = sin(swX * 0.0028 + cos(swZ * 0.0025 + ss)) * cos(swZ * 0.0030 - sin(swX * 0.0021)) * 0.5 + 0.5;
            float sD = sin(instAnchor.x * 0.011 - ss * 1.3) * cos(instAnchor.z * 0.011 + ss * 0.9) * 0.5 + 0.5;
            float sWave = ((sM - 0.5) * 1.7 + (sD - 0.5) * 0.7) * 95.0;
            float rawT = clamp((instAnchor.y - (uSnowLineM + sWave)) / 300.0, 0.0, 1.35);
            vSnowFrost = smoothstep(0.05, 0.78, clamp(rawT + 0.07, 0.0, 1.0));
          } else {
            vSnowFrost = 0.0;
          }
        #else
          vOuterTreeWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          vAnchorDist = length(vOuterTreeWorldPos.xz - uCameraPos.xz);
          vImpEnd = uViewEnd;
          vWorldRight = vec3(1.0, 0.0, 0.0);
          vRightView = vec3(1.0, 0.0, 0.0);
          vUpView = vec3(0.0, 1.0, 0.0);
          vSnowFrost = 0.0;
        #endif`,
      )
      .replace(
        '#include <project_vertex>',
        `#ifdef USE_INSTANCING
          vec4 mvPosition = viewMatrix * vec4(vOuterTreeWorldPos, 1.0);
          ${
            isClump
              ? `if (toCamLen < max(uBillboardEnd - 45.0, 0.0) || toCamLen > vImpEnd + instW) {
                   gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                 } else {
                   gl_Position = projectionMatrix * mvPosition;
                 }`
              : `if (toCamLen > uBillboardEnd + 45.0 + instW) {
                   gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                 } else {
                   gl_Position = projectionMatrix * mvPosition;
                 }`
          }
        #else
          #include <project_vertex>
        #endif`,
      );

    const fadeCode = isClump
      ? `
        float fadeFar = max(uFadeHalf, 45.0);
        float camD = vAnchorDist;
        if (camD < uBillboardEnd - fadeFar || camD >= vImpEnd) discard;
        float b = worldDitherThresholdOuter(vOuterTreeWorldPos, 0.75);
        float tFar = smoothstep(uBillboardEnd - fadeFar, uBillboardEnd + fadeFar, camD);
        float tView = smoothstep(max(uBillboardEnd + 120.0, vImpEnd - max(260.0, vImpEnd * 0.14)), vImpEnd, camD);
        if (b >= tFar || b < tView) discard;
      `
      : `
        float fadeFar = max(uFadeHalf, 45.0);
        float camD = vAnchorDist;
        if (camD >= uBillboardEnd + fadeFar) discard;
        float b = worldDitherThresholdOuter(vOuterTreeWorldPos, 0.75);
        float tFar = smoothstep(uBillboardEnd - fadeFar, uBillboardEnd + fadeFar, camD);
        if (b < tFar) discard;
      `;

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uCameraPos;
        uniform vec3 uSunDir;
        uniform float uNightFactor;
        uniform float uBillboardEnd;
        uniform float uFadeHalf;
        uniform float uViewEnd;
        uniform float uSnowEnabled;
        varying vec4 vTreeInfo;
        varying float vSnowFrost;
        varying float vAnchorDist;
        varying float vImpEnd;
        varying vec2 vQuadUv;
        varying vec3 vOuterTreeWorldPos;
        varying vec3 vWorldRight;
        varying vec3 vRightView;
        varying vec3 vUpView;
        ${BAYER_OUTER_GLSL}
        ${OUTER_VARIATION_GLSL}`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec4 baseTex = texture2D( map, vMapUv );
          if (uSnowEnabled > 0.5 && vSnowFrost > 0.02) {
            vec4 snowTex = texture2D( map, vec2(vMapUv.x, vMapUv.y - 0.5) );
            ${
              isClump
                ? `float snMix = smoothstep(0.02, 0.78, vSnowFrost);
                   diffuseColor *= vec4(mix(baseTex.rgb, snowTex.rgb, snMix), mix(baseTex.a, max(baseTex.a, snowTex.a), snMix));`
                : `float bbRow = vTreeInfo.y;
                   bool isDecRow = (bbRow > 0.5 && bbRow < 2.5) || (bbRow > 4.5 && bbRow < 6.5);
                   if (isDecRow) {
                     float swapB = worldDitherThresholdOuter(vOuterTreeWorldPos, 1.5);
                     float leafKeep = 1.0 - smoothstep(0.18, 0.72, vSnowFrost);
                     diffuseColor *= (swapB < leafKeep) ? baseTex : snowTex;
                   } else {
                     float snMix = smoothstep(0.02, 0.78, vSnowFrost);
                     diffuseColor *= vec4(mix(baseTex.rgb, snowTex.rgb, snMix), mix(baseTex.a, max(baseTex.a, snowTex.a), snMix));
                   }`
            }
          } else {
            diffuseColor *= baseTex;
          }
        #endif`,
      )
      .replace(
        '#include <alphatest_fragment>',
        `#include <alphatest_fragment>
        ${fadeCode}
        diffuseColor.rgb = applyOuterTreeVariation(diffuseColor.rgb, vTreeInfo.z, vTreeInfo.w);
        float crownH = clamp(vQuadUv.y, 0.0, 1.0);
        float sunSide = clamp(dot(vWorldRight, uSunDir), -1.0, 1.0) * (vQuadUv.x - 0.5) * 2.0;
        float topLit = smoothstep(0.32, 0.95, crownH);
        float baseDark = smoothstep(0.42, 0.02, crownH);
        float sunBoost = max(0.0, sunSide) * 0.09 * (1.0 - baseDark * 0.55) * (1.0 - uNightFactor * 0.65);
        float shadeDim = max(0.0, -sunSide) * 0.09 * (1.0 - uNightFactor * 0.55);
        float texLum = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
        float gapShade = 1.0 - (1.0 - smoothstep(0.05, 0.17, texLum)) * 0.12;
        float crownShade = (0.95 - baseDark * 0.13 + topLit * 0.07 + sunBoost - shadeDim) * gapShade;
        diffuseColor.rgb *= crownShade;`,
      )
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
      )
      .replace(
        '#include <fog_fragment>',
        `#ifdef USE_FOG
          float distBlend = smoothstep(320.0, 1600.0, vAnchorDist);
          vec3 forestTarget = vec3(0.052, 0.092, 0.060);
          float snowTintW = (uSnowEnabled > 0.5) ? clamp(vSnowFrost, 0.0, 1.0) * 0.52 : 0.0;
          forestTarget = mix(forestTarget, vec3(0.105, 0.140, 0.165), snowTintW);
          float cLuma = dot(gl_FragColor.rgb, vec3(0.299, 0.587, 0.114));
          vec3 compressed = mix(gl_FragColor.rgb, vec3(cLuma), distBlend * 0.36);
          gl_FragColor.rgb = mix(compressed, forestTarget, distBlend * 0.44);
          #ifdef FOG_EXP2
            float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );
          #else
            float fogFactor = smoothstep( fogNear, fogFar, vFogDepth );
          #endif
          gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor, fogFactor );
        #endif`,
      );
  };
  return mat;
}

const _m4 = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _frustum = new THREE.Frustum();
const _projScreen = new THREE.Matrix4();
const _sphere = new THREE.Sphere();

function outerCellKey(cx: number, cz: number): string {
  return `${cx},${cz}`;
}

export class OuterLandscapeRenderer {
  private readonly group = new THREE.Group();
  private readonly shared: PsxSharedUniforms;
  private readonly foliage: FoliageTextureSet;

  private outerData: OuterLandscapeData | null = null;
  private treeSeed = 0;

  private terrainMesh: THREE.Mesh | null = null;
  private terrainMat: THREE.MeshLambertMaterial | null = null;
  private biomeTex: THREE.DataTexture | null = null;

  private waterMesh: THREE.Mesh | null = null;
  private waterMat: THREE.MeshLambertMaterial | null = null;

  private readonly treeUniforms: OuterTreeUniforms = {
    uCameraPos: { value: new THREE.Vector3() },
    uSunDir: { value: new THREE.Vector3(0.4, 0.7, 0.3).normalize() },
    uNightFactor: { value: 0 },
    uBillboardEnd: { value: Math.max(OUTER_MIN_CLUMP_DIST_M, TREE_TIER_BILLBOARD_END_M) },
    uFadeHalf: { value: TREE_FADE_HALF_M },
    uViewEnd: { value: 6600 },
    uSnowEnabled: { value: 0 },
    uSnowLineM: { value: 1800 },
    uSnowSeed: { value: 0 },
  };

  // Far (> 500 m) clump impostors — single camera-facing quads (no crossed-quad vertical seam)
  private impostorMesh: THREE.InstancedMesh | null = null;
  private impostorMat: THREE.MeshLambertMaterial | null = null;
  private impostorGeo: THREE.BufferGeometry | null = null;
  private impostorCount = 0;

  // Near/mid (<= 500 m) single-tree billboards — exact same billboardAtlas as in-map Tier 2 trees
  private bbMesh: THREE.InstancedMesh | null = null;
  private bbMat: THREE.MeshLambertMaterial | null = null;
  private bbGeo: THREE.BufferGeometry | null = null;
  private bbCapacity = 4096;
  private bbUsed = 0;
  private bbCells = new Map<string, OuterBillboardCell>();
  private bbEmptyCells = new Set<string>();
  private bbScanX = Infinity;
  private bbScanZ = Infinity;
  private bbPackX = Infinity;
  private bbPackZ = Infinity;
  private bbPackYaw = Infinity;
  private bbPackPitch = Infinity;
  private bbPackDirty = true;

  private lastCamX = Infinity;
  private lastCamZ = Infinity;
  private waterTime = 0;
  private baseTriangles = 0;
  private bbTriangles = 0;

  constructor(scene: THREE.Scene, shared: PsxSharedUniforms, foliage: FoliageTextureSet) {
    this.shared = shared;
    this.foliage = foliage;
    this.treeUniforms.uSnowEnabled = shared.uSnowEnabled;
    this.treeUniforms.uSnowLineM = shared.uSnowLineM;
    this.treeUniforms.uSnowSeed = shared.uSnowSeed;
    this.group.name = 'outer-landscape';
    scene.add(this.group);
  }

  get triangleCount(): number {
    return this.baseTriangles + this.bbTriangles;
  }

  setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  getRootObject(): THREE.Object3D {
    return this.group;
  }

  setLightingState(sunDir: THREE.Vector3, nightFactor: number): void {
    this.treeUniforms.uSunDir.value.copy(sunDir).normalize();
    this.treeUniforms.uNightFactor.value = clamp(nightFactor, 0, 1);
  }

  /** Synchronizes cutoff distances so outer billboards cover at least 500 m from the camera. */
  setTierDistances(billboardDistM: number, farForestDistM: number): void {
    const bb = Math.max(OUTER_MIN_CLUMP_DIST_M, clamp(billboardDistM, 160, 1000));
    const far = Math.max(bb + 150, clamp(farForestDistM, 600, 8500));
    if (
      this.treeUniforms.uBillboardEnd.value === bb &&
      this.treeUniforms.uViewEnd.value === far
    ) {
      return;
    }
    this.treeUniforms.uBillboardEnd.value = bb;
    this.treeUniforms.uViewEnd.value = far;
    this.bbScanX = Infinity;
    this.bbPackDirty = true;
    if (this.outerData && Number.isFinite(this.lastCamX)) {
      this.warmAround(this.lastCamX, this.lastCamZ);
    }
  }

  private ensureBillboardMesh(needed: number): void {
    if (this.bbMesh && needed <= this.bbCapacity) return;
    const newCap = Math.max(needed, this.bbMesh ? Math.ceil(this.bbCapacity * 1.5) : 4096);
    if (!this.bbGeo) {
      this.bbGeo = buildSingleBillboardGeo();
    }
    if (!this.bbMat) {
      this.bbMat = makeOuterBillboardMaterial(this.foliage.billboardAtlas, this.treeUniforms, 'billboard');
    }
    const geo = this.bbGeo.clone();
    const infoArr = new Float32Array(newCap * 4);
    const oldMesh = this.bbMesh;
    if (oldMesh && this.bbUsed > 0) {
      const oldInfo = oldMesh.geometry.getAttribute('aTreeInfo') as THREE.InstancedBufferAttribute;
      infoArr.set((oldInfo.array as Float32Array).subarray(0, this.bbUsed * 4));
    }
    const infoAttr = new THREE.InstancedBufferAttribute(infoArr, 4);
    infoAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aTreeInfo', infoAttr);

    const mesh = new THREE.InstancedMesh(geo, this.bbMat, newCap);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.frustumCulled = false;
    if (oldMesh) {
      if (this.bbUsed > 0) {
        (mesh.instanceMatrix.array as Float32Array).set(
          (oldMesh.instanceMatrix.array as Float32Array).subarray(0, this.bbUsed * 16),
        );
      }
      mesh.count = this.bbUsed;
      this.group.remove(oldMesh);
      oldMesh.geometry.dispose();
      oldMesh.dispose();
    } else {
      mesh.count = 0;
    }
    this.bbMesh = mesh;
    this.bbCapacity = newCap;
    this.group.add(mesh);
  }

  private buildBillboardCell(cx: number, cz: number): OuterBillboardCell | null {
    const data = this.outerData;
    if (!data) return null;
    const trees = generateOuterTreeCell(data, cx, cz, this.treeSeed);
    if (trees.length === 0) return null;

    const mats = new Float32Array(trees.length * 16);
    const info = new Float32Array(trees.length * 4);
    let minY = Infinity;
    let maxY = -Infinity;

    _quat.identity();
    for (let i = 0; i < trees.length; i++) {
      const t = trees[i];
      const baseY = t.wy - TREE_ROOT_SINK_M;
      if (baseY < minY) minY = baseY;
      if (baseY + t.heightM > maxY) maxY = baseY + t.heightM;
      _pos.set(t.wx, baseY, t.wz);
      _scale.set(t.widthM, t.heightM, t.widthM);
      _m4.compose(_pos, _quat, _scale);
      mats.set(_m4.elements, i * 16);

      const o = i * 4;
      info[o] = t.variantIndex;
      info[o + 1] = speciesToBillboardRow(t.species);
      info[o + 2] = t.hueShift;
      info[o + 3] = t.brightnessMult;
    }

    const centerX = (cx + 0.5) * TREE_CELL_M;
    const centerZ = (cz + 0.5) * TREE_CELL_M;
    const centerY = (minY + maxY) * 0.5;
    const radius = Math.hypot(TREE_CELL_M * 0.72, (maxY - minY) * 0.5) + 12;

    return {
      key: outerCellKey(cx, cz),
      centerX,
      centerY,
      centerZ,
      radius,
      mats,
      info,
      count: trees.length,
    };
  }

  private streamBillboardCells(px: number, pz: number, syncAll: boolean): void {
    const data = this.outerData;
    if (!data) return;

    const bbEnd = this.treeUniforms.uBillboardEnd.value;
    const halfM = data.halfM;
    const fringeMaxM = Math.min(OUTER_BILLBOARD_FRINGE_M, data.extentM * 0.25);

    // Quick reject: player is deep inside map with no outer border within billboard range
    const distToEdgeX = Math.max(0, halfM - Math.abs(px));
    const distToEdgeZ = Math.max(0, halfM - Math.abs(pz));
    const minEdgeDist = Math.min(distToEdgeX, distToEdgeZ);
    const streamR = bbEnd + TREE_CELL_M * 1.25;
    if (minEdgeDist > streamR + 32) {
      if (this.bbCells.size > 0) {
        this.bbCells.clear();
        this.bbEmptyCells.clear();
        this.bbPackDirty = true;
      }
      return;
    }

    const evictR = streamR + TREE_CELL_M * 2.5;
    for (const [k, c] of this.bbCells.entries()) {
      if (Math.hypot(c.centerX - px, c.centerZ - pz) > evictR) {
        this.bbCells.delete(k);
        this.bbPackDirty = true;
      }
    }

    const gx0 = Math.floor((px - streamR) / TREE_CELL_M);
    const gx1 = Math.floor((px + streamR) / TREE_CELL_M);
    const gz0 = Math.floor((pz - streamR) / TREE_CELL_M);
    const gz1 = Math.floor((pz + streamR) / TREE_CELL_M);

    const outerHalf = halfM + fringeMaxM;
    let built = 0;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

    for (let gz = gz0; gz <= gz1; gz++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const minX = gx * TREE_CELL_M;
        const maxX = minX + TREE_CELL_M;
        const minZ = gz * TREE_CELL_M;
        const maxZ = minZ + TREE_CELL_M;
        // Skip cells wholly inside map or wholly beyond outer fringe
        if (minX >= -halfM && maxX <= halfM && minZ >= -halfM && maxZ <= halfM) continue;
        if (maxX < -outerHalf || minX > outerHalf || maxZ < -outerHalf || minZ > outerHalf) continue;

        const cx = minX + TREE_CELL_M * 0.5;
        const cz = minZ + TREE_CELL_M * 0.5;
        if (Math.hypot(cx - px, cz - pz) > streamR + TREE_CELL_M * 0.65) continue;

        const k = outerCellKey(gx, gz);
        if (this.bbCells.has(k) || this.bbEmptyCells.has(k)) continue;

        const cell = this.buildBillboardCell(gx, gz);
        if (cell) {
          this.bbCells.set(k, cell);
          this.bbPackDirty = true;
        } else {
          this.bbEmptyCells.add(k);
        }
        built++;
        if (!syncAll && built >= 4) {
          const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
          if (now - t0 >= 3.5) {
            this.bbScanX = Infinity; // keep pumping next frame
            return;
          }
        }
      }
    }
    this.bbScanX = px;
    this.bbScanZ = pz;
  }

  private packBillboardCells(camera: THREE.Camera, px: number, pz: number): void {
    const bbEnd = this.treeUniforms.uBillboardEnd.value;
    const crossPad = Math.max(TREE_FADE_HALF_M, 48) + 12;
    const halfDiag = TREE_CELL_M * 0.72;

    if (this.bbCells.size === 0) {
      this.bbUsed = 0;
      if (this.bbMesh) this.bbMesh.count = 0;
      this.bbTriangles = 0;
      return;
    }

    camera.updateMatrixWorld();
    _projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    _frustum.setFromProjectionMatrix(_projScreen);

    let totalNeeded = 0;
    const visible: OuterBillboardCell[] = [];
    for (const c of this.bbCells.values()) {
      const centerDist = Math.hypot(c.centerX - px, c.centerZ - pz);
      const minD = Math.max(0, centerDist - halfDiag);
      if (minD > bbEnd + crossPad) continue;
      if (minD > 90) {
        _sphere.set(_pos.set(c.centerX, c.centerY, c.centerZ), c.radius);
        if (!_frustum.intersectsSphere(_sphere)) continue;
      }
      visible.push(c);
      totalNeeded += c.count;
    }

    if (totalNeeded === 0) {
      this.bbUsed = 0;
      if (this.bbMesh) this.bbMesh.count = 0;
      this.bbTriangles = 0;
      return;
    }

    this.ensureBillboardMesh(totalNeeded);
    const mesh = this.bbMesh!;
    const dstM = mesh.instanceMatrix.array as Float32Array;
    const infoAttr = mesh.geometry.getAttribute('aTreeInfo') as THREE.InstancedBufferAttribute;
    const dstI = infoAttr.array as Float32Array;

    let used = 0;
    for (let i = 0; i < visible.length; i++) {
      const c = visible[i];
      dstM.set(c.mats, used * 16);
      dstI.set(c.info, used * 4);
      used += c.count;
    }
    this.bbUsed = used;
    mesh.count = used;
    mesh.instanceMatrix.clearUpdateRanges();
    mesh.instanceMatrix.addUpdateRange(0, used * 16);
    mesh.instanceMatrix.needsUpdate = true;
    infoAttr.clearUpdateRanges();
    infoAttr.addUpdateRange(0, used * 4);
    infoAttr.needsUpdate = true;
    this.bbTriangles = used * 2;
  }

  /** Synchronously builds nearby outer billboard cells right after spawn/teleport/map load/distance change. */
  warmAround(px: number, pz: number): void {
    this.lastCamX = px;
    this.lastCamZ = pz;
    if (!this.outerData) return;
    this.streamBillboardCells(px, pz, true);
    this.bbPackDirty = true;
  }

  load(data: OuterLandscapeData | null | undefined, treeSeed = 0): void {
    this.clear();
    if (!data || data.gridSize < 4 || data.heights.length !== data.gridSize * data.gridSize) {
      return;
    }
    this.outerData = data;
    this.treeSeed = treeSeed >>> 0;

    // 1. Small PS1 palette biome texture (RGB = forest/meadow/rock/water, A = forest patch density)
    const tex = new THREE.DataTexture(
      new Uint8Array(data.biomeRgba),
      data.gridSize,
      data.gridSize,
      THREE.RGBAFormat,
    );
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.flipY = false;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    this.biomeTex = tex;

    const ring = buildOuterRingGeometry(data);
    const outerHalf = data.halfM + data.extentM;
    const innerHalf = data.halfM;
    const ext = data.extentM;

    const mat = new THREE.MeshLambertMaterial({
      map: tex,
      color: 0xffffff,
      side: THREE.FrontSide,
      fog: true,
    });
    mat.customProgramCacheKey = () => 'psx-outer-landscape-v5';
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uCameraPos = this.treeUniforms.uCameraPos;
      shader.uniforms.uSnowEnabled = this.treeUniforms.uSnowEnabled;
      shader.uniforms.uShadowEnabled = this.shared.uShadowEnabled;
      shader.uniforms.uShadowStrength = this.shared.uShadowStrength;
      shader.uniforms.uShadowMaxRadius = this.shared.uShadowMaxRadius;
      shader.uniforms.uShadowTint = this.shared.uShadowTint;
      shader.uniforms.uShadowLightDir = this.shared.uShadowLightDir;
      shader.uniforms.uShadowCamPos = this.shared.uShadowCamPos;
      shader.uniforms.uMidShadowMap = this.shared.uMidShadowMap;
      shader.uniforms.uMidShadowMatrix = this.shared.uMidShadowMatrix;
      shader.uniforms.uHasMidShadow = this.shared.uHasMidShadow;
      shader.uniforms.uMidShadowTexel = this.shared.uMidShadowTexel;
      shader.uniforms.uFarShadowMap = this.shared.uFarShadowMap;
      shader.uniforms.uHasFarShadow = this.shared.uHasFarShadow;
      shader.uniforms.uFarShadowWorldSize = this.shared.uFarShadowWorldSize;
      shader.uniforms.uFarShadowHalfSize = this.shared.uFarShadowHalfSize;
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vOuterWorldPos;
          varying vec3 vOuterWorldNormal;`,
        )
        .replace(
          '#include <project_vertex>',
          `#include <project_vertex>
          vOuterWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          vOuterWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uCameraPos;
          uniform float uSnowEnabled;
          varying vec3 vOuterWorldPos;
          varying vec3 vOuterWorldNormal;
          ${SHADOW_RECEIVER_UNIFORMS_GLSL}
          ${SHADOW_RECEIVER_HELPERS_GLSL}`,
        )
        .replace(
          '#include <map_fragment>',
          `vec4 texSample = texture2D(map, vMapUv);
          float forestMask = texSample.a;
          float outerDist = length(vOuterWorldPos.xz - uCameraPos.xz);
          float hiFreqKeep = 1.0 - smoothstep(250.0, 650.0, outerDist);
          float farCanopyMix = smoothstep(320.0, 950.0, outerDist);
          // Smooth woodland macro break-up without distant high-frequency speckle noise
          float bumpA = sin(vOuterWorldPos.x * 0.020 + cos(vOuterWorldPos.z * 0.017)) * cos(vOuterWorldPos.z * 0.021);
          float bumpB = sin(vOuterWorldPos.x * 0.068 - vOuterWorldPos.z * 0.059) * hiFreqKeep;
          float macroShade = 0.90 + 0.09 * bumpA + 0.04 * bumpB;
          vec3 baseCol = texSample.rgb * macroShade;
          float canopyBump = smoothstep(-0.25, 0.72, bumpA * 0.72 + bumpB * 0.28);
          baseCol *= mix(1.0, 0.78 + canopyBump * 0.24, forestMask * 0.65);
          float outerSnowMask = smoothstep(0.01, 0.08, texSample.b - texSample.g) * uSnowEnabled;
          vec3 canopyTone = mix(vec3(0.032, 0.062, 0.028), vec3(0.085, 0.115, 0.135), outerSnowMask * 0.55);
          baseCol = mix(baseCol, canopyTone * (0.86 + 0.24 * canopyBump), forestMask * farCanopyMix * 0.40);
          diffuseColor.rgb *= baseCol;`,
        )
        .replace(
          '#include <opaque_fragment>',
          `float _oLit = evalDistantShadowLit(vOuterWorldPos, vOuterWorldNormal, 1.0);
          if (_oLit < 0.999) {
            float _os = clamp(uShadowStrength, 0.0, 0.62);
            outgoingLight = mix(outgoingLight * mix(vec3(1.0), uShadowTint, _os), outgoingLight, _oLit);
          }
          #include <opaque_fragment>`,
        );
    };
    this.terrainMat = mat;

    const mesh = new THREE.Mesh(ring.geo, mat);
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.renderOrder = -2;
    this.terrainMesh = mesh;
    this.group.add(mesh);
    this.baseTriangles = ring.triangles;

    // 2. Sparse outer river/lake/sea water surface sheet
    const waterBuilt = buildOuterWaterGeometry(data);
    if (waterBuilt) {
      const wMat = new THREE.MeshLambertMaterial({
        color: 0x355362,
        transparent: true,
        opacity: 0.9,
        fog: true,
      });
      wMat.customProgramCacheKey = () => 'psx-outer-water-v2';
      wMat.onBeforeCompile = (shader) => {
        shader.uniforms.uWaterT = { value: 0 };
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vOwPos;')
          .replace('#include <project_vertex>', '#include <project_vertex>\nvOwPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            '#include <common>\nuniform float uWaterT;\nvarying vec3 vOwPos;',
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float shim = sin(vOwPos.x * 0.015 + uWaterT * 0.65) * cos(vOwPos.z * 0.017 - uWaterT * 0.5) * 0.5 + 0.5;
            diffuseColor.rgb *= 0.88 + shim * 0.22;`,
          );
        wMat.userData.waterTimeUniform = shader.uniforms.uWaterT;
      };
      this.waterMat = wMat;
      const wMesh = new THREE.Mesh(waterBuilt.geo, wMat);
      wMesh.castShadow = false;
      wMesh.receiveShadow = false;
      wMesh.frustumCulled = false;
      wMesh.renderOrder = -1;
      this.waterMesh = wMesh;
      this.group.add(wMesh);
      this.baseTriangles += waterBuilt.triangles;
    }

    // 3. Far (> 500 m) clump impostors: single camera-facing quads (no crossed-quad vertical seam),
    // filtered strictly outside the playable map even for legacy saved .psxmap v9 files.
    const rawCount = Math.floor(data.impostorSites.length / 6);
    if (rawCount > 0) {
      const validMats: number[] = [];
      const validInfo: number[] = [];
      const dummy = new THREE.Object3D();

      for (let i = 0; i < rawCount; i++) {
        const o = i * 6;
        const x = data.impostorSites[o];
        const z = data.impostorSites[o + 2];
        const w = clamp(data.impostorSites[o + 3], 9, 22);
        const h = clamp(data.impostorSites[o + 4], 10, 30);
        if (!isTreeStrictlyOutsideMap(x, z, data.halfM, w, OUTER_BORDER_MARGIN_M)) continue;

        const y = sampleOuterGroundHeight(data, x, z);
        const sp = data.impostorSites[o + 5];
        // Match BakedTreeRenderer row indices (flipY=true): 0=conifer (top), 1=broadleaf (mid), 2=mixed (bot)
        const rowIdx =
          sp === SPECIES_BROADLEAF || sp === SPECIES_BIRCH
            ? 1
            : sp === SPECIES_PINE
              ? i % 2 === 0
                ? 0
                : 2
              : 0;
        const colIdx = i % IMPOSTOR_ATLAS_COLS;
        const hueShift = (((i * 73) % 101) / 100 - 0.5) * 0.08;
        const brightMult = 0.9 + (((i * 41) % 101) / 100) * 0.2;

        dummy.position.set(x, y - TREE_ROOT_SINK_M, z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(w, h, w);
        dummy.updateMatrix();
        for (let k = 0; k < 16; k++) validMats.push(dummy.matrix.elements[k]);
        validInfo.push(colIdx, rowIdx, hueShift, brightMult);
      }

      const count = validInfo.length / 4;
      if (count > 0) {
        const geo = buildSingleBillboardGeo();
        geo.setAttribute('aTreeInfo', new THREE.InstancedBufferAttribute(new Float32Array(validInfo), 4));
        this.impostorGeo = geo;

        const iMat = makeOuterBillboardMaterial(this.foliage.impostorAtlas, this.treeUniforms, 'clump');
        this.impostorMat = iMat;

        const iMesh = new THREE.InstancedMesh(geo, iMat, count);
        (iMesh.instanceMatrix.array as Float32Array).set(validMats);
        iMesh.instanceMatrix.needsUpdate = true;
        iMesh.castShadow = false;
        iMesh.receiveShadow = false;
        iMesh.frustumCulled = false;
        this.impostorMesh = iMesh;
        this.impostorCount = count;
        this.group.add(iMesh);
        this.baseTriangles += count * 2;
      }
    }
  }

  update(dt: number, camera?: THREE.Camera, playerPos?: THREE.Vector3): void {
    if (!this.group.visible) return;
    this.waterTime += dt;
    const u = this.waterMat?.userData.waterTimeUniform as THREE.IUniform<number> | undefined;
    if (u) u.value = this.waterTime;

    if (!camera || !playerPos) return;
    this.treeUniforms.uCameraPos.value.copy(camera.position);
    this.lastCamX = playerPos.x;
    this.lastCamZ = playerPos.z;

    if (!this.outerData) return;

    if (
      !Number.isFinite(this.bbScanX) ||
      Math.hypot(playerPos.x - this.bbScanX, playerPos.z - this.bbScanZ) > 32
    ) {
      this.streamBillboardCells(playerPos.x, playerPos.z, false);
    }

    const yaw = camera.rotation.y;
    const pitch = camera.rotation.x;
    const camMoved = !Number.isFinite(this.bbPackX)
      ? Infinity
      : Math.hypot(playerPos.x - this.bbPackX, playerPos.z - this.bbPackZ);
    const camTurned = Math.abs(yaw - this.bbPackYaw) + Math.abs(pitch - this.bbPackPitch);
    if (this.bbPackDirty || camMoved > 2.0 || camTurned > 0.03) {
      this.packBillboardCells(camera, playerPos.x, playerPos.z);
      this.bbPackDirty = false;
      this.bbPackX = playerPos.x;
      this.bbPackZ = playerPos.z;
      this.bbPackYaw = yaw;
      this.bbPackPitch = pitch;
    }
  }

  getOuterTreeCounts(): { billboards: number; clumps: number } {
    return { billboards: this.bbUsed, clumps: this.impostorCount };
  }

  clear(): void {
    this.outerData = null;
    if (this.terrainMesh) {
      this.group.remove(this.terrainMesh);
      this.terrainMesh.geometry.dispose();
      this.terrainMesh = null;
    }
    this.terrainMat?.dispose();
    this.terrainMat = null;
    this.biomeTex?.dispose();
    this.biomeTex = null;

    if (this.waterMesh) {
      this.group.remove(this.waterMesh);
      this.waterMesh.geometry.dispose();
      this.waterMesh = null;
    }
    this.waterMat?.dispose();
    this.waterMat = null;

    if (this.impostorMesh) {
      this.group.remove(this.impostorMesh);
      this.impostorMesh.dispose();
      this.impostorMesh = null;
    }
    this.impostorGeo?.dispose();
    this.impostorGeo = null;
    this.impostorMat?.dispose();
    this.impostorMat = null;
    this.impostorCount = 0;

    if (this.bbMesh) {
      this.group.remove(this.bbMesh);
      this.bbMesh.geometry.dispose();
      this.bbMesh.dispose();
      this.bbMesh = null;
    }
    this.bbGeo?.dispose();
    this.bbGeo = null;
    this.bbMat?.dispose();
    this.bbMat = null;
    this.bbUsed = 0;
    this.bbCells.clear();
    this.bbEmptyCells.clear();
    this.bbScanX = Infinity;
    this.bbPackX = Infinity;
    this.bbPackDirty = true;

    this.baseTriangles = 0;
    this.bbTriangles = 0;
  }

  dispose(): void {
    this.clear();
    this.group.parent?.remove(this.group);
  }
}
