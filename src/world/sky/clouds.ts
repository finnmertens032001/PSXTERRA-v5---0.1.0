/**
 * World-anchored 3D PS1 cloud system (replaces flat camera-following planes):
 * - Stratus / low fog (0.2–1 km), Cumulus clusters (base 0.8–2 km),
 *   Altocumulus fields (2–6 km), towering Cumulonimbus (up to 10 km),
 *   and high Cirrus sheets (6–10 km) — all anchored to world coordinates
 *   above local ground and drifting strictly with wind.
 * - Nearby instanced low-poly 3D puff clusters with flat bases,
 *   far crossed-card impostors, and high nearest-filtered cirrus layers.
 * - Quantized PS1 shading bands + Bayer 4x4 ordered dithering for edges
 *   and distance LOD transitions (zero modern smooth volumetrics).
 * - Exposes shadowNoiseTex & shadowOffset for cheap terrain cloud shadows.
 */

import * as THREE from 'three';
import type { DayKeyframeConfig } from '../../config';
import { hash1D } from '../../core/noise';
import type { CelestialState } from '../celestial';
import type { WeatherState } from '../weather';
import {
  buildWorldCloudLayout,
  CLOUD_DOMAIN_M,
  CLOUD_HALF_DOMAIN_M,
  CLOUD_LOD_IMPOSTOR_START_M,
  CLOUD_LOD_NEAR_END_M,
  evaluateCloudWorldPos,
  type WorldCloudAnchor,
} from './cloudSystem';
import {
  buildCirrusStreakTex,
  buildCloudPuffImpostorTex,
  buildPuffSurfaceTex,
  buildTileableCloudNoiseTex,
} from './cloudTextures';

export const CLOUD_SHADOW_WORLD_SCALE = 0.00024;

const BAYER4_GLSL = /* glsl */ `
float bayer4(vec2 p) {
  vec2 m = mod(floor(p), 4.0);
  int idx = int(m.y) * 4 + int(m.x);
  if (idx == 0) return 0.0 / 16.0 - 0.5;
  if (idx == 1) return 8.0 / 16.0 - 0.5;
  if (idx == 2) return 2.0 / 16.0 - 0.5;
  if (idx == 3) return 10.0 / 16.0 - 0.5;
  if (idx == 4) return 12.0 / 16.0 - 0.5;
  if (idx == 5) return 4.0 / 16.0 - 0.5;
  if (idx == 6) return 14.0 / 16.0 - 0.5;
  if (idx == 7) return 6.0 / 16.0 - 0.5;
  if (idx == 8) return 3.0 / 16.0 - 0.5;
  if (idx == 9) return 11.0 / 16.0 - 0.5;
  if (idx == 10) return 1.0 / 16.0 - 0.5;
  if (idx == 11) return 9.0 / 16.0 - 0.5;
  if (idx == 12) return 15.0 / 16.0 - 0.5;
  if (idx == 13) return 7.0 / 16.0 - 0.5;
  if (idx == 14) return 13.0 / 16.0 - 0.5;
  return 5.0 / 16.0 - 0.5;
}
`;

const PUFF_VERT = /* glsl */ `
attribute float aShadeBias;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec2 vUv;
varying float vLocalY;
varying float vShadeBias;

void main() {
  vUv = uv;
  vLocalY = position.y;
  vShadeBias = aShadeBias;
  mat4 inst = modelMatrix * instanceMatrix;
  vec4 wp = inst * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(inst) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const PUFF_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D uPuffTex;
uniform vec3 uSunDir;
uniform vec3 uLitColor;
uniform vec3 uShadowColor;
uniform vec3 uBaseColor;
uniform vec3 uFogColor;
uniform vec3 uCamPos;
uniform float uNearEnd;
uniform float uImpostorStart;
uniform float uHalfDomain;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec2 vUv;
varying float vLocalY;
varying float vShadeBias;
${BAYER4_GLSL}

void main() {
  float b = bayer4(gl_FragCoord.xy);
  float dist = length(vWorldPos.xz - uCamPos.xz);
  // Complementary Bayer dither out as far impostors fade in (zero pop)
  float lodFade = 1.0 - smoothstep(uImpostorStart, uNearEnd, dist);
  // Smooth fade before wrapping edge so clouds never pop at domain boundary
  float rim = max(abs(vWorldPos.x), abs(vWorldPos.z)) / max(1.0, uHalfDomain);
  float edgeFade = 1.0 - smoothstep(0.84, 0.99, rim);
  float keep = lodFade * edgeFade;
  if (keep + b * 0.95 < 0.02 || keep < 0.01) discard;
  if (keep < 0.99 && (b + 0.5) > keep) discard;

  vec3 n = normalize(vWorldNormal);
  float ndotl = dot(n, normalize(uSunDir)) * 0.5 + 0.5;
  float texShade = texture2D(uPuffTex, vUv * 2.0).r;
  float heightShade = clamp(vLocalY * 0.55 + 0.5 + vShadeBias, 0.0, 1.0);

  // Quantized PS1 shading bands (darker base, shaded side, bright lit top)
  float shade = clamp(ndotl * 0.58 + heightShade * 0.42, 0.0, 1.0) * texShade;
  shade = floor(clamp(shade + b * 0.14, 0.0, 1.0) * 4.0 + 0.5) / 4.0;

  vec3 col = mix(uBaseColor, uShadowColor, smoothstep(0.0, 0.48, shade));
  col = mix(col, uLitColor, smoothstep(0.42, 0.95, shade));

  // Gentle distance aerial blend into horizon color
  float hFog = smoothstep(5500.0, 17500.0, length(vWorldPos - uCamPos));
  col = mix(col, uFogColor, hFog * 0.62);

  gl_FragColor = vec4(col, 1.0);
}
`;

const IMPOSTOR_VERT = /* glsl */ `
attribute float aShadeBias;
varying vec3 vWorldPos;
varying vec2 vUv;
varying float vShadeBias;

void main() {
  vUv = uv;
  vShadeBias = aShadeBias;
  vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const IMPOSTOR_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D uImpostorTex;
uniform vec3 uLitColor;
uniform vec3 uShadowColor;
uniform vec3 uFogColor;
uniform vec3 uCamPos;
uniform float uImpostorStart;
uniform float uNearEnd;
uniform float uHalfDomain;
varying vec3 vWorldPos;
varying vec2 vUv;
varying float vShadeBias;
${BAYER4_GLSL}

void main() {
  float b = bayer4(gl_FragCoord.xy);
  float dist = length(vWorldPos.xz - uCamPos.xz);
  // Complementary Bayer dither in where 3D puffs fade out
  float inFade = smoothstep(uImpostorStart, uNearEnd, dist);
  float outFade = 1.0 - smoothstep(19500.0, 26000.0, dist);
  float rim = max(abs(vWorldPos.x), abs(vWorldPos.z)) / max(1.0, uHalfDomain);
  float edgeFade = 1.0 - smoothstep(0.84, 0.99, rim);
  float vis = inFade * outFade * edgeFade;
  if (vis < 0.02 || (b + 0.5) > vis) discard;

  vec4 tex = texture2D(uImpostorTex, vUv);
  if (tex.a < 0.5) discard;

  float shade = clamp(tex.r + vShadeBias + b * 0.12, 0.0, 1.0);
  shade = floor(shade * 3.0 + 0.5) / 3.0;
  vec3 col = mix(uShadowColor, uLitColor, shade);

  float hFog = smoothstep(7500.0, 22000.0, length(vWorldPos - uCamPos));
  col = mix(col, uFogColor, hFog * 0.72);

  gl_FragColor = vec4(col, 1.0);
}
`;

const CIRRUS_VERT = /* glsl */ `
varying vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const CIRRUS_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D uCirrusTex;
uniform vec2 uWindOffset;
uniform float uScale;
uniform float uCoverage;
uniform vec3 uLitColor;
uniform vec3 uShadowColor;
uniform vec3 uFogColor;
uniform vec3 uCamPos;
uniform float uOpacity;
varying vec3 vWorldPos;
${BAYER4_GLSL}

void main() {
  float b = bayer4(gl_FragCoord.xy);
  // Sample strictly from world XZ + wind offset so cirrus stays anchored in world space
  vec2 uv = vWorldPos.xz * uScale + uWindOffset;
  float d = texture2D(uCirrusTex, uv).r;
  float thresh = mix(0.74, 0.34, clamp(uCoverage, 0.0, 1.0));
  float alpha = smoothstep(thresh, thresh + 0.24, d);
  if (alpha < 0.04) discard;
  // Ordered dither cutout for crisp PS1 look & clean occlusion of stars behind streaks
  float dAlpha = alpha * uOpacity;
  if (dAlpha + b * 0.18 < 0.22) discard;

  float dist = length(vWorldPos.xz - uCamPos.xz);
  float rimFade = 1.0 - smoothstep(14000.0, 28000.0, dist);
  if (rimFade < 0.02) discard;

  float shade = floor(clamp(d + b * 0.12, 0.0, 1.0) * 3.0 + 0.5) / 3.0;
  vec3 col = mix(uShadowColor, uLitColor, shade);
  col = mix(uFogColor, col, clamp(rimFade * 1.35, 0.0, 1.0));

  gl_FragColor = vec4(col, dAlpha * rimFade);
}
`;

/** Builds a low-poly faceted puff with a flattened base and rounded lumpy crown. */
function buildPuffGeometry(): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(1, 1);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    // Flatten underside for classic flat cumulus base
    if (y < 0) y *= 0.42;
    // Slight deterministic lumpiness per vertex so silhouettes aren't pure spheres
    const lump = 0.88 + hash1D(i, 3313) * 0.26;
    x *= lump;
    z *= lump;
    if (y > 0) y *= 0.92 + hash1D(i, 3391) * 0.22;
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

/** Builds a crossed 2-card impostor geometry (visible from any azimuth without CPU rotation). */
function buildCrossImpostorGeometry(): THREE.BufferGeometry {
  const a = new THREE.PlaneGeometry(2, 1);
  a.translate(0, 0.42, 0);
  const b = new THREE.PlaneGeometry(2, 1);
  b.rotateY(Math.PI * 0.5);
  b.translate(0, 0.42, 0);

  const posA = a.getAttribute('position');
  const posB = b.getAttribute('position');
  const uvA = a.getAttribute('uv');
  const uvB = b.getAttribute('uv');
  const idxA = a.getIndex()!;
  const idxB = b.getIndex()!;

  const pos = new Float32Array((posA.count + posB.count) * 3);
  pos.set(posA.array as Float32Array, 0);
  pos.set(posB.array as Float32Array, posA.count * 3);

  const uv = new Float32Array((uvA.count + uvB.count) * 2);
  uv.set(uvA.array as Float32Array, 0);
  uv.set(uvB.array as Float32Array, uvA.count * 2);

  const idx = new Uint16Array(idxA.count + idxB.count);
  idx.set(idxA.array as Uint16Array, 0);
  for (let i = 0; i < idxB.count; i++) {
    idx[idxA.count + i] = idxB.getX(i) + posA.count;
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  out.setIndex(new THREE.BufferAttribute(idx, 1));
  a.dispose();
  b.dispose();
  return out;
}

const _mat4 = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _litCol = new THREE.Color();
const _shadowCol = new THREE.Color();
const _baseCol = new THREE.Color();
const _whiteCol = new THREE.Color(0xffffff);
const _nightLitCol = new THREE.Color(0x5a709c);
const _nightShadowCol = new THREE.Color(0x1f2d4f);
const _nightBaseCol = new THREE.Color(0x121b33);

interface PuffRef {
  anchor: WorldCloudAnchor;
  ox: number;
  oy: number;
  oz: number;
  sx: number;
  sy: number;
  sz: number;
  rotY: number;
}

export class CloudLayers {
  /** World-anchored group placed at (0, 0, 0) in scene — NEVER parented to cameraPos. */
  readonly worldGroup = new THREE.Group();
  readonly shadowNoiseTex: THREE.DataTexture;
  readonly shadowOffset = new THREE.Vector2(0, 0);

  private readonly puffSurfaceTex: THREE.DataTexture;
  private readonly impostorTex: THREE.DataTexture;
  private readonly cirrusTex: THREE.DataTexture;

  private readonly anchors: WorldCloudAnchor[];
  private readonly puffRefs: PuffRef[] = [];
  private readonly puffMesh: THREE.InstancedMesh;
  private readonly puffMat: THREE.ShaderMaterial;
  private readonly impostorMesh: THREE.InstancedMesh;
  private readonly impostorMat: THREE.ShaderMaterial;
  private readonly cirrusLowMesh: THREE.Mesh;
  private readonly cirrusLowMat: THREE.ShaderMaterial;
  private readonly cirrusHighMesh: THREE.Mesh;
  private readonly cirrusHighMat: THREE.ShaderMaterial;

  private detailLevel: 0 | 1 | 2 = 2;
  private lastOffsetX = Infinity;
  private lastOffsetZ = Infinity;
  private lastBaseElev = Infinity;
  private lastCoverage = -1;

  constructor() {
    this.worldGroup.name = 'world-clouds-3d';

    this.shadowNoiseTex = buildTileableCloudNoiseTex(256, 4111, 5);
    this.puffSurfaceTex = buildPuffSurfaceTex(64);
    this.impostorTex = buildCloudPuffImpostorTex(64);
    this.cirrusTex = buildCirrusStreakTex(128);

    const layout = buildWorldCloudLayout(4111);
    this.anchors = layout.anchors;

    // 1. Near/mid instanced 3D puff clusters (opaque Bayer-cutout, depth-tested against mountains)
    const puffGeo = buildPuffGeometry();
    const shadeArr = new Float32Array(layout.totalPuffs);
    let pIdx = 0;
    for (const anchor of this.anchors) {
      const cy = Math.cos(anchor.yaw);
      const sy = Math.sin(anchor.yaw);
      for (const pf of anchor.puffs) {
        const rx = pf.ox * cy - pf.oz * sy;
        const rz = pf.ox * sy + pf.oz * cy;
        this.puffRefs.push({
          anchor,
          ox: rx,
          oy: pf.oy,
          oz: rz,
          sx: pf.sx,
          sy: pf.sy,
          sz: pf.sz,
          rotY: pf.rotY + anchor.yaw,
        });
        shadeArr[pIdx++] = pf.shadeBias;
      }
    }
    puffGeo.setAttribute('aShadeBias', new THREE.InstancedBufferAttribute(shadeArr, 1));

    this.puffMat = new THREE.ShaderMaterial({
      uniforms: {
        uPuffTex: { value: this.puffSurfaceTex },
        uSunDir: { value: new THREE.Vector3(0.4, 0.7, 0.3) },
        uLitColor: { value: new THREE.Color(0xfff6e8) },
        uShadowColor: { value: new THREE.Color(0x98aec8) },
        uBaseColor: { value: new THREE.Color(0x637690) },
        uFogColor: { value: new THREE.Color(0xb8d4ea) },
        uCamPos: { value: new THREE.Vector3() },
        uNearEnd: { value: CLOUD_LOD_NEAR_END_M },
        uImpostorStart: { value: CLOUD_LOD_IMPOSTOR_START_M },
        uHalfDomain: { value: CLOUD_HALF_DOMAIN_M },
      },
      vertexShader: PUFF_VERT,
      fragmentShader: PUFF_FRAG,
      transparent: false,
      depthWrite: true,
      depthTest: true,
      fog: false,
    });
    this.puffMesh = new THREE.InstancedMesh(puffGeo, this.puffMat, layout.totalPuffs);
    this.puffMesh.name = 'cloud-puffs-3d';
    this.puffMesh.frustumCulled = false;
    this.puffMesh.renderOrder = 0;

    // 2. Far crossed-card impostors (cheap nearest-filtered cutouts with complementary dither fade)
    const impGeo = buildCrossImpostorGeometry();
    const impShades = new Float32Array(this.anchors.length);
    for (let i = 0; i < this.anchors.length; i++) {
      impShades[i] = this.anchors[i].kind === 'cumulonimbus' ? -0.06 : 0.04;
    }
    impGeo.setAttribute('aShadeBias', new THREE.InstancedBufferAttribute(impShades, 1));

    this.impostorMat = new THREE.ShaderMaterial({
      uniforms: {
        uImpostorTex: { value: this.impostorTex },
        uLitColor: { value: new THREE.Color(0xfff6e8) },
        uShadowColor: { value: new THREE.Color(0x889fb8) },
        uFogColor: { value: new THREE.Color(0xb8d4ea) },
        uCamPos: { value: new THREE.Vector3() },
        uImpostorStart: { value: CLOUD_LOD_IMPOSTOR_START_M },
        uNearEnd: { value: CLOUD_LOD_NEAR_END_M },
        uHalfDomain: { value: CLOUD_HALF_DOMAIN_M },
      },
      vertexShader: IMPOSTOR_VERT,
      fragmentShader: IMPOSTOR_FRAG,
      transparent: false,
      depthWrite: true,
      depthTest: true,
      side: THREE.DoubleSide,
      fog: false,
    });
    this.impostorMesh = new THREE.InstancedMesh(impGeo, this.impostorMat, this.anchors.length);
    this.impostorMesh.name = 'cloud-impostors';
    this.impostorMesh.frustumCulled = false;
    this.impostorMesh.renderOrder = 0;

    // 3. World-anchored high Cirrus streak layers (6.8 km and 8.8 km above local ground)
    const cirrusGeoA = new THREE.PlaneGeometry(58000, 58000);
    cirrusGeoA.rotateX(Math.PI * 0.5);
    this.cirrusLowMat = this.makeCirrusMat(0.000095, 0.44);
    this.cirrusLowMesh = new THREE.Mesh(cirrusGeoA, this.cirrusLowMat);
    this.cirrusLowMesh.name = 'cloud-cirrus-low';
    this.cirrusLowMesh.renderOrder = -5;

    const cirrusGeoB = new THREE.PlaneGeometry(62000, 62000);
    cirrusGeoB.rotateX(Math.PI * 0.5);
    this.cirrusHighMat = this.makeCirrusMat(0.000062, 0.34);
    this.cirrusHighMesh = new THREE.Mesh(cirrusGeoB, this.cirrusHighMat);
    this.cirrusHighMesh.name = 'cloud-cirrus-high';
    this.cirrusHighMesh.renderOrder = -6;

    this.worldGroup.add(this.cirrusHighMesh, this.cirrusLowMesh, this.impostorMesh, this.puffMesh);
  }

  private makeCirrusMat(scale: number, opacity: number): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms: {
        uCirrusTex: { value: this.cirrusTex },
        uWindOffset: { value: new THREE.Vector2(0, 0) },
        uScale: { value: scale },
        uCoverage: { value: 0.4 },
        uLitColor: { value: new THREE.Color(0xfff6e8) },
        uShadowColor: { value: new THREE.Color(0x9fb8d4) },
        uFogColor: { value: new THREE.Color(0xb8d4ea) },
        uCamPos: { value: new THREE.Vector3() },
        uOpacity: { value: opacity },
      },
      vertexShader: CIRRUS_VERT,
      fragmentShader: CIRRUS_FRAG,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      fog: false,
    });
  }

  setDetailLevel(level: 0 | 1 | 2): void {
    this.detailLevel = level;
    this.puffMesh.visible = level >= 1;
    this.impostorMesh.visible = level >= 1;
    this.cirrusLowMesh.visible = level >= 1;
    this.cirrusHighMesh.visible = level >= 2;
  }

  private updateMatrices(weather: WeatherState, baseElevM: number): void {
    const cov = weather.cloudCoverage;
    for (let i = 0; i < this.puffRefs.length; i++) {
      const ref = this.puffRefs[i];
      if (cov < ref.anchor.appearThreshold) {
        _scale.set(0, 0, 0);
        _pos.set(0, -10000, 0);
        _quat.identity();
        _mat4.compose(_pos, _quat, _scale);
        this.puffMesh.setMatrixAt(i, _mat4);
        continue;
      }
      const w = evaluateCloudWorldPos(ref.anchor, weather.cloudOffsetX, weather.cloudOffsetZ, baseElevM, CLOUD_DOMAIN_M);
      _pos.set(w.x + ref.ox, w.y + ref.oy, w.z + ref.oz);
      _euler.set(0, ref.rotY, 0);
      _quat.setFromEuler(_euler);
      _scale.set(ref.sx, ref.sy, ref.sz);
      _mat4.compose(_pos, _quat, _scale);
      this.puffMesh.setMatrixAt(i, _mat4);
    }
    this.puffMesh.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < this.anchors.length; i++) {
      const anchor = this.anchors[i];
      if (cov < anchor.appearThreshold) {
        _scale.set(0, 0, 0);
        _pos.set(0, -10000, 0);
        _quat.identity();
        _mat4.compose(_pos, _quat, _scale);
        this.impostorMesh.setMatrixAt(i, _mat4);
        continue;
      }
      const w = evaluateCloudWorldPos(anchor, weather.cloudOffsetX, weather.cloudOffsetZ, baseElevM, CLOUD_DOMAIN_M);
      const h = Math.max(120, anchor.topY - anchor.baseY);
      _pos.set(w.x, w.y, w.z);
      _euler.set(0, anchor.yaw, 0);
      _quat.setFromEuler(_euler);
      _scale.set(anchor.radiusM * 1.15, h * 1.08, anchor.radiusM * 1.15);
      _mat4.compose(_pos, _quat, _scale);
      this.impostorMesh.setMatrixAt(i, _mat4);
    }
    this.impostorMesh.instanceMatrix.needsUpdate = true;

    // World-anchored cirrus layers at 6.8 km and 8.8 km above local ground (never follow player XZ)
    this.cirrusLowMesh.position.set(0, baseElevM + 6800, 0);
    this.cirrusHighMesh.position.set(0, baseElevM + 8800, 0);
  }

  update(
    _dt: number,
    enabled: boolean,
    pal: DayKeyframeConfig,
    cel: CelestialState,
    weather: WeatherState,
    cameraPos: THREE.Vector3,
    baseElevM = 0,
  ): void {
    this.worldGroup.visible = enabled && this.detailLevel > 0;
    if (!this.worldGroup.visible) return;

    // Keep shadow offset synced with world-space wind drift
    this.shadowOffset.set(
      (weather.cloudOffsetX * CLOUD_SHADOW_WORLD_SCALE) % 1,
      (weather.cloudOffsetZ * CLOUD_SHADOW_WORLD_SCALE) % 1,
    );

    // Recompute instance matrices only when wind drift, base elevation, or coverage changes
    const moved =
      Math.abs(weather.cloudOffsetX - this.lastOffsetX) > 0.25 ||
      Math.abs(weather.cloudOffsetZ - this.lastOffsetZ) > 0.25 ||
      Math.abs(baseElevM - this.lastBaseElev) > 1.0 ||
      Math.abs(weather.cloudCoverage - this.lastCoverage) > 0.005;
    if (moved) {
      this.updateMatrices(weather, baseElevM);
      this.lastOffsetX = weather.cloudOffsetX;
      this.lastOffsetZ = weather.cloudOffsetZ;
      this.lastBaseElev = baseElevM;
      this.lastCoverage = weather.cloudCoverage;
    }

    // Track basic sun/night lighting (Stage 3 expands golden/sunset/blue-hour/moon/rays)
    _litCol.setHex(pal.lightColor).lerp(_whiteCol, Math.max(0, 0.55 - cel.nightFactor * 0.65));
    _shadowCol.setHex(pal.ambientSky).lerp(_baseCol.setHex(pal.horizon), 0.28).multiplyScalar(0.76 + (1 - cel.nightFactor) * 0.14);
    _baseCol.copy(_shadowCol).multiplyScalar(0.72);
    if (cel.nightFactor > 0.55) {
      const nt = (cel.nightFactor - 0.55) / 0.45;
      _litCol.lerp(_nightLitCol, nt * 0.65);
      _shadowCol.lerp(_nightShadowCol, nt * 0.72);
      _baseCol.lerp(_nightBaseCol, nt * 0.78);
    }

    const pu = this.puffMat.uniforms;
    pu.uSunDir.value.set(cel.sunDir.x, cel.sunDir.y, cel.sunDir.z);
    pu.uLitColor.value.copy(_litCol);
    pu.uShadowColor.value.copy(_shadowCol);
    pu.uBaseColor.value.copy(_baseCol);
    pu.uFogColor.value.setHex(pal.horizon);
    pu.uCamPos.value.copy(cameraPos);

    const iu = this.impostorMat.uniforms;
    iu.uLitColor.value.copy(_litCol);
    iu.uShadowColor.value.copy(_shadowCol);
    iu.uFogColor.value.setHex(pal.horizon);
    iu.uCamPos.value.copy(cameraPos);

    const cLow = this.cirrusLowMat.uniforms;
    cLow.uWindOffset.value.set(
      (weather.cloudOffsetX * 0.000095 * 1.35) % 1,
      (weather.cloudOffsetZ * 0.000095 * 1.35) % 1,
    );
    cLow.uCoverage.value = Math.min(0.85, weather.cloudCoverage * 0.8 + 0.12);
    cLow.uLitColor.value.copy(_litCol);
    cLow.uShadowColor.value.copy(_shadowCol);
    cLow.uFogColor.value.setHex(pal.horizon);
    cLow.uCamPos.value.copy(cameraPos);

    const cHigh = this.cirrusHighMat.uniforms;
    cHigh.uWindOffset.value.set(
      (weather.cloudOffsetX * 0.000062 * 1.65 + 0.37) % 1,
      (weather.cloudOffsetZ * 0.000062 * 1.65 + 0.53) % 1,
    );
    cHigh.uCoverage.value = Math.min(0.75, weather.cloudCoverage * 0.72 + 0.1);
    cHigh.uLitColor.value.copy(_litCol);
    cHigh.uShadowColor.value.copy(_shadowCol);
    cHigh.uFogColor.value.setHex(pal.horizon);
    cHigh.uCamPos.value.copy(cameraPos);
  }

  getAnchorCount(): number {
    return this.anchors.length;
  }

  getPuffCount(): number {
    return this.puffRefs.length;
  }

  dispose(): void {
    this.worldGroup.parent?.remove(this.worldGroup);
    this.puffMesh.geometry.dispose();
    this.puffMat.dispose();
    this.impostorMesh.geometry.dispose();
    this.impostorMat.dispose();
    this.cirrusLowMesh.geometry.dispose();
    this.cirrusLowMat.dispose();
    this.cirrusHighMesh.geometry.dispose();
    this.cirrusHighMat.dispose();
    this.shadowNoiseTex.dispose();
    this.puffSurfaceTex.dispose();
    this.impostorTex.dispose();
    this.cirrusTex.dispose();
  }
}
