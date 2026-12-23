/**
 * Scenery-only low-poly outer landscape renderer (~8 km past every edge of the playable map):
 * - 1 draw call: concentric non-uniform ring terrain mesh (~16k tris) snapped exactly to border heights
 *   with a small downward tuck skirt, textured strictly from the PS1 biome RGBA map (zero raw imagery).
 * - 1 draw call: sparse outer river/lake/sea water surface sheet at matching heights & levels.
 * - 1 draw call: narrow thinning fringe of cheap forest impostors reusing the baked impostor atlas.
 * Zero collision, zero shadows, zero vegetation objects, < 40k triangles total.
 */

import * as THREE from 'three';
import { clamp, lerp } from '../core/math';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import {
  IMPOSTOR_ATLAS_COLS,
  IMPOSTOR_ATLAS_ROWS,
  type FoliageTextureSet,
} from '../textures/foliage';
import {
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_PINE,
} from '../world/forestField';
import type { OuterLandscapeData } from './mapTypes';

const RADIAL_FRACS: readonly number[] = [
  0.0, 0.005, 0.012, 0.022, 0.036, 0.056, 0.085, 0.125,
  0.175, 0.24, 0.32, 0.42, 0.54, 0.68, 0.84, 1.0,
];
const SIDE_SEGS = 128;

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

function buildImpostorCrossedGeo(): THREE.BufferGeometry {
  // Base at y=0, top at y=1, width=1 centered at origin (2 crossed planes = 4 tris per cluster)
  const hw = 0.5;
  const positions = new Float32Array([
    -hw, 0, 0, hw, 0, 0, -hw, 1, 0,
    hw, 0, 0, hw, 1, 0, -hw, 1, 0,
    0, 0, -hw, 0, 0, hw, 0, 1, -hw,
    0, 0, hw, 0, 1, hw, 0, 1, -hw,
  ]);
  // Default UVs span 0..1 across one impostor atlas cell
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

export class OuterLandscapeRenderer {
  private readonly group = new THREE.Group();
  private readonly shared: PsxSharedUniforms;
  private readonly foliage: FoliageTextureSet;

  private terrainMesh: THREE.Mesh | null = null;
  private terrainMat: THREE.MeshLambertMaterial | null = null;
  private biomeTex: THREE.DataTexture | null = null;

  private waterMesh: THREE.Mesh | null = null;
  private waterMat: THREE.MeshLambertMaterial | null = null;

  private impostorMesh: THREE.InstancedMesh | null = null;
  private impostorMat: THREE.MeshLambertMaterial | null = null;
  private impostorGeo: THREE.BufferGeometry | null = null;

  private waterTime = 0;
  private triangles = 0;

  constructor(scene: THREE.Scene, shared: PsxSharedUniforms, foliage: FoliageTextureSet) {
    this.shared = shared;
    this.foliage = foliage;
    this.group.name = 'outer-landscape';
    scene.add(this.group);
  }

  get triangleCount(): number {
    return this.triangles;
  }

  setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  load(data: OuterLandscapeData | null | undefined): void {
    this.clear();
    if (!data || data.gridSize < 4 || data.heights.length !== data.gridSize * data.gridSize) {
      return;
    }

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
    mat.customProgramCacheKey = () => 'psx-outer-landscape-v1';
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uFogColor = this.shared.uFogColor;
      shader.uniforms.uOuterInnerHalf = { value: innerHalf };
      shader.uniforms.uOuterExtent = { value: ext };
      shader.uniforms.uOuterTotalHalf = { value: outerHalf };

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vOuterWorldPos;`,
        )
        .replace(
          '#include <project_vertex>',
          `#include <project_vertex>
          vOuterWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uFogColor;
          uniform float uOuterInnerHalf;
          uniform float uOuterExtent;
          uniform float uOuterTotalHalf;
          varying vec3 vOuterWorldPos;`,
        )
        .replace(
          '#include <map_fragment>',
          `vec4 texSample = texture2D(map, vMapUv);
          float forestMask = texSample.a;
          // PS1 bumpy woodland & ground patch break-up (zero extra texture samplers!)
          float bumpA = sin(vOuterWorldPos.x * 0.022 + cos(vOuterWorldPos.z * 0.019)) * cos(vOuterWorldPos.z * 0.024);
          float bumpB = sin(vOuterWorldPos.x * 0.068 - vOuterWorldPos.z * 0.059);
          float macroShade = 0.88 + 0.12 * bumpA + 0.06 * bumpB;
          vec3 baseCol = texSample.rgb * macroShade;
          // Darker, dappled canopy patches suggest dense distant forests
          float canopyBump = smoothstep(-0.25, 0.72, bumpA * 0.65 + bumpB * 0.35);
          baseCol *= mix(1.0, 0.68 + canopyBump * 0.34, forestMask * 0.78);
          diffuseColor.rgb *= baseCol;`,
        )
        .replace(
          '#include <fog_fragment>',
          `#include <fog_fragment>
          // Guarantee the far end of the outer ring fully dissolves into horizon sky colour
          float overX = max(0.0, abs(vOuterWorldPos.x) - uOuterInnerHalf);
          float overZ = max(0.0, abs(vOuterWorldPos.z) - uOuterInnerHalf);
          float outerT = clamp(max(overX, overZ) / max(100.0, uOuterExtent), 0.0, 1.0);
          float endFade = smoothstep(0.68, 0.985, outerT);
          if (endFade > 0.001) {
            gl_FragColor.rgb = mix(gl_FragColor.rgb, uFogColor, endFade);
          }`,
        );
    };
    this.terrainMat = mat;

    const mesh = new THREE.Mesh(ring.geo, mat);
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.frustumCulled = false;
    mesh.renderOrder = -2;
    this.terrainMesh = mesh;
    this.group.add(mesh);
    this.triangles = ring.triangles;

    // 2. Sparse outer river/lake/sea water surface sheet
    const waterBuilt = buildOuterWaterGeometry(data);
    if (waterBuilt) {
      const wMat = new THREE.MeshLambertMaterial({
        color: 0x355362,
        transparent: true,
        opacity: 0.9,
        fog: true,
      });
      wMat.customProgramCacheKey = () => 'psx-outer-water-v1';
      wMat.onBeforeCompile = (shader) => {
        shader.uniforms.uFogColor = this.shared.uFogColor;
        shader.uniforms.uOuterInnerHalf = { value: innerHalf };
        shader.uniforms.uOuterExtent = { value: ext };
        shader.uniforms.uWaterT = { value: 0 };
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vOwPos;')
          .replace('#include <project_vertex>', '#include <project_vertex>\nvOwPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            '#include <common>\nuniform vec3 uFogColor;\nuniform float uOuterInnerHalf;\nuniform float uOuterExtent;\nuniform float uWaterT;\nvarying vec3 vOwPos;',
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float shim = sin(vOwPos.x * 0.015 + uWaterT * 0.65) * cos(vOwPos.z * 0.017 - uWaterT * 0.5) * 0.5 + 0.5;
            diffuseColor.rgb *= 0.88 + shim * 0.22;`,
          )
          .replace(
            '#include <fog_fragment>',
            `#include <fog_fragment>
            float wOx = max(0.0, abs(vOwPos.x) - uOuterInnerHalf);
            float wOz = max(0.0, abs(vOwPos.z) - uOuterInnerHalf);
            float wFade = smoothstep(0.66, 0.98, clamp(max(wOx, wOz) / max(100.0, uOuterExtent), 0.0, 1.0));
            if (wFade > 0.001) gl_FragColor.rgb = mix(gl_FragColor.rgb, uFogColor, wFade);`,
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
      this.triangles += waterBuilt.triangles;
    }

    // 3. Narrow thinning fringe of cheap forest impostors just beyond the border (1 InstancedMesh draw call)
    const count = Math.floor(data.impostorSites.length / 6);
    if (count > 0) {
      const geo = buildImpostorCrossedGeo();
      const uvOffsetArr = new Float32Array(count * 2);
      const scaleX = 1 / IMPOSTOR_ATLAS_COLS;
      const scaleY = 1 / IMPOSTOR_ATLAS_ROWS;
      const dummy = new THREE.Object3D();

      for (let i = 0; i < count; i++) {
        const sp = data.impostorSites[i * 6 + 5];
        // Canvas rows with flipY=true: top=row 2 (conifer), mid=row 1 (broadleaf), bot=row 0 (mixed)
        const glRow =
          sp === SPECIES_BROADLEAF || sp === SPECIES_BIRCH
            ? 1
            : sp === SPECIES_PINE
              ? i % 2 === 0
                ? 2
                : 0
              : 2;
        const col = i % IMPOSTOR_ATLAS_COLS;
        uvOffsetArr[i * 2] = col * scaleX;
        uvOffsetArr[i * 2 + 1] = glRow * scaleY;
      }
      geo.setAttribute('aAtlasOff', new THREE.InstancedBufferAttribute(uvOffsetArr, 2));
      this.impostorGeo = geo;

      const iMat = new THREE.MeshLambertMaterial({
        map: this.foliage.impostorAtlas,
        alphaTest: 0.44,
        side: THREE.DoubleSide,
        fog: true,
      });
      iMat.customProgramCacheKey = () => 'psx-outer-impostors-v1';
      iMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            '#include <common>\nattribute vec2 aAtlasOff;\nvarying vec2 vImpUv;',
          )
          .replace(
            '#include <uv_vertex>',
            `#include <uv_vertex>
            vImpUv = aAtlasOff + uv * vec2(${scaleX.toFixed(6)}, ${scaleY.toFixed(6)});`,
          );
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nvarying vec2 vImpUv;')
          .replace(
            '#include <map_fragment>',
            `vec4 impCol = texture2D(map, vImpUv);
            diffuseColor *= impCol;`,
          );
      };
      this.impostorMat = iMat;

      const iMesh = new THREE.InstancedMesh(geo, iMat, count);
      for (let i = 0; i < count; i++) {
        const o = i * 6;
        const x = data.impostorSites[o];
        const y = data.impostorSites[o + 1];
        const z = data.impostorSites[o + 2];
        const w = data.impostorSites[o + 3];
        const h = data.impostorSites[o + 4];
        dummy.position.set(x, y - 1.6, z);
        dummy.rotation.set(0, ((i * 2.39996) % (Math.PI * 2)), 0);
        dummy.scale.set(w, h, w);
        dummy.updateMatrix();
        iMesh.setMatrixAt(i, dummy.matrix);
      }
      iMesh.instanceMatrix.needsUpdate = true;
      iMesh.castShadow = false;
      iMesh.receiveShadow = false;
      iMesh.frustumCulled = false;
      this.impostorMesh = iMesh;
      this.group.add(iMesh);
      this.triangles += count * 4;
    }
  }

  update(dt: number): void {
    if (!this.group.visible) return;
    this.waterTime += dt;
    const u = this.waterMat?.userData.waterTimeUniform as THREE.IUniform<number> | undefined;
    if (u) u.value = this.waterTime;
  }

  clear(): void {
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
    this.triangles = 0;
  }

  dispose(): void {
    this.clear();
    this.group.parent?.remove(this.group);
  }
}
