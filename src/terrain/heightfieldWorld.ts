/**
 * Bounded heightfield world renderer built from the exact same GeneratedMapData
 * as the Map Generator 3D preview (ZERO OSM):
 * - Chunks the square (up to 7x7 km) with 3 LOD levels & physics-matched HeightSampler
 * - Uploads R8 biome mask, RG bank/beach blend map, and blurred RGB regional tint template
 * - Renders exact shared smooth vector river ribbons (per-vertex width & downhill water level)
 * - Renders optional flat sea plane and lightweight instanced shoreline reed tufts
 * - Supplies biome-mask-derived ForestField directly to VegetationSystem
 * - Hard border clamping helper for player movement
 */

import * as THREE from 'three';
import type { AppConfig } from '../config';
import { clamp, lerp } from '../core/math';
import { fbm2D, hash2D } from '../core/noise';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import type { FoliageTextureSet } from '../textures/foliage';
import type { GroundTextureSet } from '../textures/ground';
import { makeMipmappedTextureFromRgba } from '../textures/texUtils';
import type { WaterTextureSet } from '../textures/water';
import {
  estimateTreeLineM,
  findSafeSpawn,
  type SafeSpawnPoint,
} from '../world/biomeEcology';
import {
  sampleForestFieldUV,
  type ForestField,
} from '../world/forestField';
import {
  SHADOW_RECEIVER_HELPERS_GLSL,
  SHADOW_RECEIVER_UNIFORMS_GLSL,
} from '../world/shadowShaders';
import { buildForestFieldFromBiomeMaskPure } from './bakedForestBuilder';
import { createBiomeTerrainMaterial } from './biomeTerrainShader';
import { buildAdaptiveChunkGeometry } from './chunkLodBuilder';
import { sampleHeightfieldWorld, transformElevWithSliders } from './heightfield';
import { buildTreeLitterMap } from './litterMap';
import { buildTerrainCurvNormalMap } from './terrainCurvature';
import type { HeightSampler } from './heightSampler';
import { buildLakesGeometry } from './lakeGeometry';
import { buildWaterMeshFromSdf } from './waterMeshBuilder';
import { sampleWaterSdfWorld } from './waterSdf';
import { indexWaterTiles, sampleWaterTilesWithMargin, WATER_EDGE_TUCK_M } from './waterTiles';
import { validateWater, type WaterValidationResult } from './waterValidator';
import {
  BANK_GRAVEL,
  BANK_MUD,
  BANK_REEDS,
  BANK_SAND,
  type GeneratedMapData,
  type WaterTile,
} from './mapTypes';

interface ChunkEntry {
  key: string;
  cx: number;
  cz: number;
  minX: number;
  minZ: number;
  sizeM: number;
  hasWater: boolean;
  lod: 0 | 1 | 2;
  targetLod: 0 | 1 | 2;
  mesh: THREE.Mesh;
  triangles: number;
}

const TARGET_CHUNK_M = 512;
const LOD_SEGS: readonly [number, number, number] = [64, 32, 16];
const MAX_REED_TUFTS = 1600;
const FLOW_CELL_M = 128;

export interface WaterSample {
  surfaceY: number;
  depth: number;
  flow: { x: number; z: number };
}

interface RiverFlowSeg {
  ax: number;
  az: number;
  dx: number;
  dz: number;
  lenSq: number;
  dirX: number;
  dirZ: number;
  halfW0: number;
  halfW1: number;
  speed0: number;
  speed1: number;
}

export class HeightfieldWorld {
  private readonly group = new THREE.Group();
  private readonly waterGroup = new THREE.Group();
  private readonly reedGroup = new THREE.Group();
  private readonly borderGroup = new THREE.Group();
  private readonly sampler: HeightSampler;
  private readonly groundTex: GroundTextureSet;
  private readonly foliageTex: FoliageTextureSet | null;
  private readonly cliffTex: THREE.Texture;
  private readonly waterTex: WaterTextureSet;
  private readonly shared: PsxSharedUniforms;
  private readonly chunks: ChunkEntry[] = [];
  private readonly waterSamples: Array<{ x: number; y: number; z: number }> = [];
  private waterTileMap = new Map<number, WaterTile>();
  private riverFlowGrid = new Map<number, RiverFlowSeg[]>();
  private flowGridPerSide = 1;
  private map: GeneratedMapData | null = null;
  private forestField: ForestField | null = null;
  private biomeBankTex: THREE.DataTexture | null = null;
  private mainGroundAtlas: THREE.Texture | null = null;
  private extraGroundAtlas: THREE.Texture | null = null;
  private tintTex: THREE.DataTexture | null = null;
  private ecoTex: THREE.DataTexture | null = null;
  private litterTex: THREE.DataTexture | null = null;
  private curvTex: THREE.DataTexture | null = null;
  private terrainMat: THREE.MeshLambertMaterial | null = null;
  private waterMat: THREE.MeshLambertMaterial | null = null;
  private readonly waterSkyColor = { value: new THREE.Color(0x94b2ca) };
  private readonly waterNightFactor = { value: 0 };
  private reedMesh: THREE.InstancedMesh | null = null;
  private sedgeMesh: THREE.InstancedMesh | null = null;
  private driftwoodMesh: THREE.InstancedMesh | null = null;
  private violationMesh: THREE.InstancedMesh | null = null;
  private violationsVisible = false;
  private lastValidation: WaterValidationResult | null = null;
  private seaMesh: THREE.Mesh | null = null;
  private lastLodX = Infinity;
  private lastLodZ = Infinity;
  private totalTris = 0;

  constructor(
    scene: THREE.Scene,
    sampler: HeightSampler,
    groundTex: GroundTextureSet,
    cliffTex: THREE.Texture,
    waterTex: WaterTextureSet,
    shared: PsxSharedUniforms,
    foliageTex?: FoliageTextureSet,
  ) {
    this.sampler = sampler;
    this.groundTex = groundTex;
    this.foliageTex = foliageTex ?? null;
    this.cliffTex = cliffTex;
    this.waterTex = waterTex;
    this.shared = shared;
    this.group.name = 'heightfield-world';
    this.waterGroup.name = 'heightfield-water';
    this.reedGroup.name = 'heightfield-reeds';
    this.borderGroup.name = 'heightfield-border';
    this.group.add(this.waterGroup, this.reedGroup, this.borderGroup);
    scene.add(this.group);
  }

  get loadedMap(): GeneratedMapData | null {
    return this.map;
  }

  get triangles(): number {
    return this.totalTris;
  }

  get chunkCount(): number {
    return this.chunks.length;
  }

  setVisible(v: boolean): void {
    this.group.visible = v;
  }

  getWaterGroup(): THREE.Object3D {
    return this.waterGroup;
  }

  loadMap(data: GeneratedMapData, _cfg: AppConfig): ForestField {
    this.clear();
    this.map = data;
    this.sampler.clear();
    if (data.waterTileMeta && data.waterTiles && data.waterTiles.length > 0) {
      this.waterTileMap = indexWaterTiles(data.waterTileMeta, data.waterTiles);
    } else {
      this.waterTileMap.clear();
    }
    this.buildRiverFlowIndex(data);

    // 1. Combined RGBA biome+bank texture (R=warped biome, G=exact bank code, B=exact bank weight, A=255)
    // Keeps fragment shader texture units well under WebGL MAX_TEXTURE_IMAGE_UNITS (16).
    const texSize = Math.min(512, data.gridSize);
    const biomeBankBuf = new Uint8Array(texSize * texSize * 4);
    const ecoSrc = data.ecology;
    const ecoSize = ecoSrc ? ecoSrc.size : texSize;
    const ecoCellM = data.sizeM / Math.max(1, ecoSize - 1);
    // When upsampling a coarser ecology mask (e.g. 128 or 256 -> 512), warp land biome UVs
    // by ~1.1x cellM so zero square texel blocks survive (water & banks stay strictly unwarped).
    const upsampleWarpM = ecoSrc && ecoSize < texSize ? Math.min(68, ecoCellM * 1.15) : 0;
    const warpFreq = 0.0095 * (55 / Math.max(16, ecoCellM));
    const warpSeed = ((Math.round(data.params.lat * 1000) * 73856093) ^ (Math.round(data.params.lon * 1000) * 19349663)) >>> 0;
    for (let z = 0; z < texSize; z++) {
      const vz = z / (texSize - 1);
      const wz = -data.halfM + vz * data.sizeM;
      const sz = Math.min(data.gridSize - 1, Math.round(vz * (data.gridSize - 1)));
      for (let x = 0; x < texSize; x++) {
        const ux = x / (texSize - 1);
        const wx = -data.halfM + ux * data.sizeM;
        const sx = Math.min(data.gridSize - 1, Math.round(ux * (data.gridSize - 1)));
        const srcIdx = sz * data.gridSize + sx;
        const dstO = (z * texSize + x) * 4;
        const bw = data.bankWeight[srcIdx];
        if (ecoSrc) {
          let uBiome = ux;
          let vBiome = vz;
          if (upsampleWarpM > 0 && bw <= 60 && Number.isNaN(data.activeWaterSurface[srcIdx])) {
            const dxM = (fbm2D(wx * warpFreq, wz * warpFreq, 2, warpSeed + 131) - 0.5) * 2.0 * upsampleWarpM;
            const dzM = (fbm2D(wx * warpFreq + 17.3, wz * warpFreq - 11.7, 2, warpSeed + 277) - 0.5) * 2.0 * upsampleWarpM;
            uBiome = clamp(ux + dxM / data.sizeM, 0, 1);
            vBiome = clamp(vz + dzM / data.sizeM, 0, 1);
          }
          const ex = Math.min(ecoSize - 1, Math.round(uBiome * (ecoSize - 1)));
          const ez = Math.min(ecoSize - 1, Math.round(vBiome * (ecoSize - 1)));
          biomeBankBuf[dstO] = ecoSrc.warpedBiomeMask[ez * ecoSize + ex];
        } else {
          biomeBankBuf[dstO] = data.biomeMask[srcIdx];
        }
        biomeBankBuf[dstO + 1] = data.bankMask[srcIdx];
        biomeBankBuf[dstO + 2] = bw;
        biomeBankBuf[dstO + 3] = 255;
      }
    }

    this.biomeBankTex = new THREE.DataTexture(biomeBankBuf, texSize, texSize, THREE.RGBAFormat);
    this.biomeBankTex.magFilter = THREE.NearestFilter;
    this.biomeBankTex.minFilter = THREE.NearestFilter;
    this.biomeBankTex.generateMipmaps = false;
    this.biomeBankTex.unpackAlignment = 1;
    this.biomeBankTex.flipY = false;
    this.biomeBankTex.wrapS = THREE.ClampToEdgeWrapping;
    this.biomeBankTex.wrapT = THREE.ClampToEdgeWrapping;
    this.biomeBankTex.needsUpdate = true;

    if (!this.mainGroundAtlas) {
      const tilePx = 128;
      const atlasCanvas = document.createElement('canvas');
      atlasCanvas.width = tilePx * 2;
      atlasCanvas.height = tilePx * 2;
      const ctx = atlasCanvas.getContext('2d')!;
      ctx.imageSmoothingEnabled = false;
      // Top row (flipY=true => v in [0.5, 1.0]): forestFloor=(0,0), grass=(1,0)
      // Bottom row (flipY=true => v in [0.0, 0.5]): rock=(0,1), dirt=(1,1)
      ctx.drawImage(this.groundTex.forestFloor.image as CanvasImageSource, 0, 0, tilePx, tilePx);
      ctx.drawImage(this.groundTex.grass.image as CanvasImageSource, tilePx, 0, tilePx, tilePx);
      ctx.drawImage(this.groundTex.rock.image as CanvasImageSource, 0, tilePx, tilePx, tilePx);
      ctx.drawImage(this.groundTex.dirt.image as CanvasImageSource, tilePx, tilePx, tilePx, tilePx);
      const atlasImg = ctx.getImageData(0, 0, tilePx * 2, tilePx * 2);
      this.mainGroundAtlas = makeMipmappedTextureFromRgba(atlasImg.data, tilePx * 2, tilePx * 2, {
        opaque: true,
        cellWidth: tilePx,
        cellHeight: tilePx,
        maxLevels: 5,
        mipContrastSoften: 0.14,
        repeat: false,
        isColor: true,
      });
    }

    if (!this.extraGroundAtlas) {
      const tilePx = 128;
      const atlasCanvas = document.createElement('canvas');
      atlasCanvas.width = tilePx * 2;
      atlasCanvas.height = tilePx * 2;
      const ctx = atlasCanvas.getContext('2d')!;
      ctx.imageSmoothingEnabled = false;
      // Top row (flipY=true => v in [0.5, 1.0]): sand=(0,0), gravel=(1,0)
      // Bottom row (flipY=true => v in [0.0, 0.5]): mud=(0,1), snow=(1,1)
      ctx.drawImage(this.groundTex.sand.image as CanvasImageSource, 0, 0, tilePx, tilePx);
      ctx.drawImage(this.groundTex.gravel.image as CanvasImageSource, tilePx, 0, tilePx, tilePx);
      ctx.drawImage(this.groundTex.mud.image as CanvasImageSource, 0, tilePx, tilePx, tilePx);
      ctx.drawImage(this.groundTex.snow.image as CanvasImageSource, tilePx, tilePx, tilePx, tilePx);
      const atlasImg = ctx.getImageData(0, 0, tilePx * 2, tilePx * 2);
      this.extraGroundAtlas = makeMipmappedTextureFromRgba(atlasImg.data, tilePx * 2, tilePx * 2, {
        opaque: true,
        cellWidth: tilePx,
        cellHeight: tilePx,
        maxLevels: 5,
        mipContrastSoften: 0.14,
        repeat: false,
        isColor: true,
      });
    }

    // 2. Blurred natural RGB colour template texture (padded RGBA for universal WebGL2 compatibility)
    const tSize = data.colorTintSize;
    const tintRgba = new Uint8Array(tSize * tSize * 4);
    for (let i = 0; i < tSize * tSize; i++) {
      tintRgba[i * 4] = data.colorTintRgb[i * 3];
      tintRgba[i * 4 + 1] = data.colorTintRgb[i * 3 + 1];
      tintRgba[i * 4 + 2] = data.colorTintRgb[i * 3 + 2];
      tintRgba[i * 4 + 3] = 255;
    }
    this.tintTex = new THREE.DataTexture(tintRgba, tSize, tSize, THREE.RGBAFormat);
    this.tintTex.magFilter = THREE.LinearFilter;
    this.tintTex.minFilter = THREE.LinearFilter;
    this.tintTex.generateMipmaps = false;
    this.tintTex.unpackAlignment = 1;
    this.tintTex.flipY = false;
    this.tintTex.wrapS = THREE.ClampToEdgeWrapping;
    this.tintTex.wrapT = THREE.ClampToEdgeWrapping;
    this.tintTex.needsUpdate = true;

    if (ecoSrc && ecoSrc.ecoRgba.length === ecoSrc.size * ecoSrc.size * 4) {
      this.ecoTex = new THREE.DataTexture(
        new Uint8Array(ecoSrc.ecoRgba),
        ecoSrc.size,
        ecoSrc.size,
        THREE.RGBAFormat,
      );
      this.ecoTex.magFilter = THREE.LinearFilter;
      this.ecoTex.minFilter = THREE.LinearFilter;
      this.ecoTex.generateMipmaps = false;
      this.ecoTex.unpackAlignment = 1;
      this.ecoTex.flipY = false;
      this.ecoTex.wrapS = THREE.ClampToEdgeWrapping;
      this.ecoTex.wrapT = THREE.ClampToEdgeWrapping;
      this.ecoTex.needsUpdate = true;
    } else {
      this.ecoTex = null;
    }

    const litter = buildTreeLitterMap(data.bakedTrees, data.sizeM, data.halfM, 256);
    if (litter.hasAny) {
      this.litterTex = new THREE.DataTexture(
        new Uint8Array(litter.rgba),
        litter.size,
        litter.size,
        THREE.RGBAFormat,
      );
      this.litterTex.magFilter = THREE.LinearFilter;
      this.litterTex.minFilter = THREE.LinearFilter;
      this.litterTex.generateMipmaps = false;
      this.litterTex.unpackAlignment = 1;
      this.litterTex.flipY = false;
      this.litterTex.wrapS = THREE.ClampToEdgeWrapping;
      this.litterTex.wrapT = THREE.ClampToEdgeWrapping;
      this.litterTex.needsUpdate = true;
    } else {
      this.litterTex = null;
    }

    const curvNormal = buildTerrainCurvNormalMap(data.heights, data.gridSize, data.sizeM, 512);
    this.curvTex = new THREE.DataTexture(
      new Uint8Array(curvNormal.rgba),
      curvNormal.size,
      curvNormal.size,
      THREE.RGBAFormat,
    );
    this.curvTex.magFilter = THREE.LinearFilter;
    this.curvTex.minFilter = THREE.LinearFilter;
    this.curvTex.generateMipmaps = false;
    this.curvTex.unpackAlignment = 1;
    this.curvTex.flipY = false;
    this.curvTex.wrapS = THREE.ClampToEdgeWrapping;
    this.curvTex.wrapT = THREE.ClampToEdgeWrapping;
    this.curvTex.needsUpdate = true;

    const scaledMaxElev = transformElevWithSliders(data.maxElev, data.minElev, data.maxElev, data.params);
    this.terrainMat = createBiomeTerrainMaterial(
      this.biomeBankTex,
      texSize,
      this.tintTex,
      this.groundTex,
      this.mainGroundAtlas,
      this.extraGroundAtlas,
      this.cliffTex,
      this.shared,
      data.sizeM,
      data.minElev,
      Math.max(data.minElev + 1, scaledMaxElev),
      this.ecoTex ?? undefined,
      this.litterTex ?? undefined,
      this.curvTex,
      curvNormal.size,
      ecoSize,
    );

    // 3. Register exact final 4 m heightfield as single source of truth for player/world collision
    this.sampler.register({
      key: 'hf:world',
      minX: -data.halfM,
      minZ: -data.halfM,
      sizeM: data.sizeM,
      segments: data.gridSize - 1,
      heights: data.heights,
    });

    // 4. Split square world into even chunks (~512 m) with shoreline-preserving adaptive LOD & skirts
    const countPerSide = Math.max(2, Math.round(data.sizeM / TARGET_CHUNK_M));
    const chunkSizeM = data.sizeM / countPerSide;
    for (let cz = 0; cz < countPerSide; cz++) {
      for (let cx = 0; cx < countPerSide; cx++) {
        const minX = -data.halfM + cx * chunkSizeM;
        const minZ = -data.halfM + cz * chunkSizeM;
        const hasWater = this.chunkContainsWater(data, minX, minZ, chunkSizeM);
        const initLod: 0 | 1 | 2 = 2;
        const key = `hf:${cx},${cz}`;
        const built = this.buildChunkMesh(data, minX, minZ, chunkSizeM, LOD_SEGS[initLod]);
        const mesh = new THREE.Mesh(built.geo, this.terrainMat);
        mesh.name = key;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        this.group.add(mesh);
        this.chunks.push({
          key,
          cx,
          cz,
          minX,
          minZ,
          sizeM: chunkSizeM,
          hasWater,
          lod: initLod,
          targetLod: initLod,
          mesh,
          triangles: built.triangles,
        });
      }
    }

    this.buildWaterMeshes(data);
    this.buildReedTufts(data);
    this.buildBorderWalls(data);
    this.recountTris();
    this.lastLodX = Infinity;
    this.lastLodZ = Infinity;
    if (this.violationsVisible) {
      this.refreshViolationMarkers();
    }

    const treeLineM = estimateTreeLineM(data.params.lat);
    this.shared.uTreeLineM.value = treeLineM;
    const field = this.buildForestFieldFromBiomeMask(data, treeLineM);
    this.forestField = field;
    return field;
  }

  private buildChunkMesh(
    data: GeneratedMapData,
    minX: number,
    minZ: number,
    sizeM: number,
    seg: number,
  ): { geo: THREE.BufferGeometry; triangles: number } {
    const built = buildAdaptiveChunkGeometry({
      heights: data.heights,
      gridSize: data.gridSize,
      worldSizeM: data.sizeM,
      minX,
      minZ,
      chunkSizeM: sizeM,
      coarseSeg: seg,
      waterTileMeta: data.waterTileMeta,
      waterTileMap: this.waterTileMap,
      fineStepM: data.spacingM,
      skirtDepthM: 12,
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(built.positions, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(built.normals, 3));
    geo.setIndex(new THREE.BufferAttribute(built.indices, 1));
    return { geo, triangles: built.triangles };
  }

  private chunkContainsWater(data: GeneratedMapData, minX: number, minZ: number, sizeM: number): boolean {
    const maxX = minX + sizeM;
    const maxZ = minZ + sizeM;
    if (data.waterTiles && data.waterTiles.length > 0) {
      for (const t of data.waterTiles) {
        if (t.minX + t.sizeM >= minX && t.minX <= maxX && t.minZ + t.sizeM >= minZ && t.minZ <= maxZ) {
          return true;
        }
      }
      return false;
    }
    if (data.waterSdf && data.waterSdfSize >= 8) {
      const n = data.waterSdfSize;
      const ix0 = clamp(Math.floor(((minX + data.halfM) / data.sizeM) * (n - 1)), 0, n - 1);
      const ix1 = clamp(Math.ceil(((maxX + data.halfM) / data.sizeM) * (n - 1)), 0, n - 1);
      const iz0 = clamp(Math.floor(((minZ + data.halfM) / data.sizeM) * (n - 1)), 0, n - 1);
      const iz1 = clamp(Math.ceil(((maxZ + data.halfM) / data.sizeM) * (n - 1)), 0, n - 1);
      for (let iz = iz0; iz <= iz1; iz++) {
        const row = iz * n;
        for (let ix = ix0; ix <= ix1; ix++) {
          if (data.waterSdf[row + ix] <= 4) return true;
        }
      }
    }
    return false;
  }

  private buildWaterMeshes(data: GeneratedMapData): void {
    this.waterSamples.length = 0;
    this.waterMat = new THREE.MeshLambertMaterial({
      map: this.waterTex.surface,
      color: 0x8db2c4,
      transparent: true,
      opacity: 0.84,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -2,
    });
    this.waterMat.customProgramCacheKey = () => 'psx-hf-water-fresnel-v4';
    this.waterMat.onBeforeCompile = (shader) => {
      shader.uniforms.uUnderwater = this.shared.uUnderwater;
      shader.uniforms.uUnderwaterTime = this.shared.uUnderwaterTime;
      shader.uniforms.uUnderwaterNight = this.shared.uUnderwaterNight;
      shader.uniforms.uWaterSkyColor = this.waterSkyColor;
      shader.uniforms.uWaterNightFactor = this.waterNightFactor;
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
          varying vec3 vHfWaterWorldPos;`,
        )
        .replace(
          '#include <project_vertex>',
          `#include <project_vertex>
          vHfWaterWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uUnderwater;
          uniform float uUnderwaterTime;
          uniform float uUnderwaterNight;
          uniform vec3 uWaterSkyColor;
          uniform float uWaterNightFactor;
          varying vec3 vHfWaterWorldPos;
          ${SHADOW_RECEIVER_UNIFORMS_GLSL}
          ${SHADOW_RECEIVER_HELPERS_GLSL}`,
        )
        .replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          if (!gl_FrontFacing && uUnderwater > 0.5) {
            // Underwater underside: moving ripples + Snell's window overhead + dark reflection outside
            vec3 uRay = normalize(vHfWaterWorldPos - cameraPosition);
            vec2 wp = vHfWaterWorldPos.xz;
            float t = uUnderwaterTime;
            float rip1 = sin(wp.x * 0.65 + t * 2.1 + sin(wp.y * 0.43 - t * 1.4));
            float rip2 = sin(wp.y * 0.78 - t * 1.8 + cos(wp.x * 0.52 + t * 1.1));
            vec2 ripN = vec2(rip1 + rip2 * 0.5, rip2 - rip1 * 0.5) * 0.08;
            vec3 wNorm = normalize(vec3(ripN.x, 1.0, ripN.y));
            float cosUp = max(0.0, dot(uRay, wNorm));
            // Water->air critical angle ~48.6 deg -> cos(48.6) ~= 0.661
            float snell = smoothstep(0.60, 0.74, cosUp);
            float rim = exp(-pow((cosUp - 0.67) * 14.0, 2.0)) * (0.55 + 0.45 * rip1);
            float dayFade = mix(1.0, 0.22, clamp(uUnderwaterNight, 0.0, 1.0));
            vec3 skyWin = vec3(0.56, 0.86, 0.94) * dayFade * (0.85 + 0.15 * rip2);
            vec3 tirDark = vec3(0.04, 0.14, 0.17) * mix(1.0, 0.35, uUnderwaterNight) + vec3(0.06, 0.16, 0.18) * max(0.0, rip1);
            diffuseColor.rgb = mix(tirDark, skyWin, snell) + vec3(0.28, 0.58, 0.64) * rim * 0.45 * dayFade;
            diffuseColor.a = 0.96;
          } else {
            vec3 wViewDir = normalize(cameraPosition - vHfWaterWorldPos);
            float wFresnel = pow(1.0 - max(wViewDir.y, 0.0), 2.8);
            // Blend with live sky/horizon tint and maintain gentle cool sheen in evening/night
            vec3 dayTint = mix(vec3(0.54, 0.68, 0.78), uWaterSkyColor, 0.55);
            vec3 nightTint = vec3(0.18, 0.28, 0.40);
            vec3 wSkyTint = mix(dayTint, max(uWaterSkyColor * 1.15, nightTint), clamp(uWaterNightFactor, 0.0, 1.0));
            diffuseColor.rgb = mix(diffuseColor.rgb, wSkyTint, clamp(0.18 + wFresnel * 0.52, 0.0, 0.68));
            float rippleSheen = 0.5 + 0.5 * sin(vHfWaterWorldPos.x * 0.22 + vHfWaterWorldPos.z * 0.19 + uUnderwaterTime * 1.1);
            diffuseColor.rgb += mix(vec3(0.0), vec3(0.05, 0.09, 0.14) * (0.35 + wFresnel * 0.65) * (0.65 + rippleSheen * 0.35), clamp(uWaterNightFactor, 0.0, 1.0));
          }`,
        )
        .replace(
          '#include <opaque_fragment>',
          `if (gl_FrontFacing) {
            float _wLit = evalDistantShadowLit(vHfWaterWorldPos, vec3(0.0, 1.0, 0.0), 1.0);
            if (_wLit < 0.999) {
              float _ws = clamp(uShadowStrength, 0.0, 0.58);
              outgoingLight = mix(outgoingLight * mix(vec3(1.0), uShadowTint, _ws), outgoingLight, _wLit);
            }
          }
          #include <opaque_fragment>`,
        );
    };

    // Preferred: sparse 4 m water tiles (exact analytic river SDF, low memory, frustum-culled!)
    if (data.waterTiles && data.waterTiles.length > 0) {
      for (const tile of data.waterTiles) {
        const built = buildWaterMeshFromSdf(
          tile.sdf,
          tile.level,
          tile.gridSize,
          tile.sizeM,
          0,
          0.065,
          WATER_EDGE_TUCK_M,
          tile.minX,
          tile.minZ,
        );
        if (!built) continue;
        const mesh = new THREE.Mesh(built.geometry, this.waterMat);
        mesh.name = `water-tile:${tile.tx},${tile.tz}`;
        mesh.receiveShadow = true;
        this.waterGroup.add(mesh);
        for (const s of built.samples) {
          if (this.waterSamples.length < 96) this.waterSamples.push(s);
        }
      }
      return;
    }

    // Fallback: single dense unified SDF water surface mesh (older saved maps)
    if (data.waterSdf && data.waterSdfLevel && data.waterSdfSize >= 8) {
      const built = buildWaterMeshFromSdf(
        data.waterSdf,
        data.waterSdfLevel,
        data.waterSdfSize,
        data.sizeM,
        0,
        0.065,
        Math.max(0.8, (data.sizeM / data.waterSdfSize) * 0.2),
      );
      if (built) {
        const mesh = new THREE.Mesh(built.geometry, this.waterMat);
        mesh.receiveShadow = true;
        this.waterGroup.add(mesh);
        for (const s of built.samples) {
          if (this.waterSamples.length < 96) this.waterSamples.push(s);
        }
      }
      return;
    }

    // Legacy fallback for older v2/v3 saved maps lacking stored SDF arrays
    const builtLakes = buildLakesGeometry(data.lakes ?? [], data.sizeM, 0);
    if (builtLakes) {
      const mesh = new THREE.Mesh(builtLakes.geometry, this.waterMat);
      mesh.receiveShadow = true;
      this.waterGroup.add(mesh);
      for (const s of builtLakes.samples) {
        if (this.waterSamples.length < 96) this.waterSamples.push(s);
      }
    }
    if (data.params.seaLevelEnabled) {
      const seaY = data.minElev + data.params.seaLevelOffsetM;
      const seaGeo = new THREE.PlaneGeometry(data.sizeM, data.sizeM, 1, 1);
      seaGeo.rotateX(-Math.PI / 2);
      this.seaMesh = new THREE.Mesh(seaGeo, this.waterMat);
      this.seaMesh.position.y = seaY;
      this.seaMesh.receiveShadow = true;
      this.waterGroup.add(this.seaMesh);
    }
  }

  setWaterLighting(skyHex: number, nightFactor: number): void {
    this.waterSkyColor.value.setHex(skyHex);
    this.waterNightFactor.value = clamp(nightFactor, 0, 1);
  }

  private buildReedTufts(data: GeneratedMapData): void {
    // Skip all riparian vegetation & driftwood when map has no visible water bodies
    const hasWater =
      this.waterSamples.length > 0 ||
      this.seaMesh !== null ||
      (data.waterTiles && data.waterTiles.length > 0) ||
      data.params.seaLevelEnabled;
    if (!hasWater) return;

    // Grounded shoreline ecosystem: reeds/cattails in BANK_REEDS, sedge tussocks along moist banks,
    // and sparse weathered driftwood logs on sandy/gravelly beaches.
    const reedCandidates: Array<{ x: number; y: number; z: number; s: number; r: number }> = [];
    const sedgeCandidates: Array<{ x: number; y: number; z: number; s: number; r: number }> = [];
    const driftCandidates: Array<{ x: number; y: number; z: number; len: number; rad: number; r: number }> = [];
    const step = Math.max(2, Math.floor(data.gridSize / 190));
    const half = data.halfM;
    const MAX_SEDGE = 1200;
    const MAX_DRIFT = 220;

    for (let iz = 1; iz < data.gridSize - 1; iz += step) {
      const wzBase = -half + (iz / (data.gridSize - 1)) * data.sizeM;
      const row = iz * data.gridSize;
      for (let ix = 1; ix < data.gridSize - 1; ix += step) {
        const idx = row + ix;
        const bW = data.bankWeight[idx];
        if (bW < 110) continue;
        const bank = data.bankMask[idx];
        const n = hash2D(ix, iz, 9137);
        const wx = -half + (ix / (data.gridSize - 1)) * data.sizeM + (n - 0.5) * 4.5;
        const wz = wzBase + (hash2D(ix + 7, iz + 3, 9151) - 0.5) * 4.5;
        const y = this.sampler.heightAt(wx, wz) ?? sampleHeightfieldWorld(data.heights, data.gridSize, data.sizeM, wx, wz);
        const wSample = this.getWaterAt(wx, wz);
        const wSurf = wSample ? wSample.surfaceY : null;

        if (bank === BANK_REEDS && bW >= 135 && reedCandidates.length < MAX_REED_TUFTS) {
          // Only ground reeds right in shallow water or damp bank edge (never floating!)
          if (wSurf !== null && (y < wSurf - 0.48 || y > wSurf + 0.85)) continue;
          if (n < 0.30) continue;
          reedCandidates.push({
            x: wx,
            y: y - 0.10,
            z: wz,
            s: 0.9 + hash2D(ix, iz + 11, 9161) * 0.95,
            r: hash2D(ix + 5, iz, 9173) * Math.PI * 2,
          });
        } else if (
          (bank === BANK_REEDS || bank === BANK_MUD || bank === BANK_SAND) &&
          bW >= 120 &&
          wSample === null &&
          sedgeCandidates.length < MAX_SEDGE
        ) {
          const sdfD = this.getWaterSignedDistance(wx, wz);
          if (sdfD < 0.6 || sdfD > 9.5) continue;
          const threshold = bank === BANK_SAND ? 0.72 : 0.46;
          if (n < threshold) continue;
          sedgeCandidates.push({
            x: wx,
            y: y - 0.08,
            z: wz,
            s: 0.65 + hash2D(ix + 13, iz, 9203) * 0.75,
            r: hash2D(ix, iz + 17, 9221) * Math.PI * 2,
          });
        } else if (
          (bank === BANK_SAND || bank === BANK_GRAVEL) &&
          wSample === null &&
          driftCandidates.length < MAX_DRIFT
        ) {
          const sdfD = this.getWaterSignedDistance(wx, wz);
          if (sdfD < 1.5 || sdfD > 8.0 || n < 0.91) continue;
          driftCandidates.push({
            x: wx,
            y,
            z: wz,
            len: 2.2 + hash2D(ix + 19, iz + 3, 9311) * 3.0,
            rad: 0.12 + hash2D(ix, iz + 23, 9323) * 0.14,
            r: hash2D(ix + 3, iz + 29, 9337) * Math.PI * 2,
          });
        }
      }
    }

    const dummy = new THREE.Object3D();

    if (reedCandidates.length > 0) {
      const bladeGeo = new THREE.PlaneGeometry(1.1, 1.85, 1, 1);
      bladeGeo.translate(0, 0.88, 0);
      const bladeMat = this.foliageTex
        ? new THREE.MeshLambertMaterial({
            map: this.foliageTex.shoreReed,
            alphaTest: 0.45,
            side: THREE.DoubleSide,
          })
        : new THREE.MeshLambertMaterial({
            color: 0x7a8a44,
            side: THREE.DoubleSide,
          });
      this.reedMesh = new THREE.InstancedMesh(bladeGeo, bladeMat, reedCandidates.length * 2);
      let ptr = 0;
      for (const c of reedCandidates) {
        dummy.position.set(c.x, c.y, c.z);
        dummy.scale.set(c.s, c.s, c.s);
        dummy.rotation.set(0, c.r, 0);
        dummy.updateMatrix();
        this.reedMesh.setMatrixAt(ptr++, dummy.matrix);
        dummy.rotation.set(0, c.r + Math.PI * 0.5, 0);
        dummy.updateMatrix();
        this.reedMesh.setMatrixAt(ptr++, dummy.matrix);
      }
      this.reedMesh.instanceMatrix.needsUpdate = true;
      this.reedGroup.add(this.reedMesh);
    }

    if (sedgeCandidates.length > 0) {
      const sedgeGeo = new THREE.PlaneGeometry(1.0, 1.0, 1, 1);
      sedgeGeo.translate(0, 0.48, 0);
      const sedgeMat = this.foliageTex
        ? new THREE.MeshLambertMaterial({
            map: this.foliageTex.sedge,
            alphaTest: 0.45,
            side: THREE.DoubleSide,
          })
        : new THREE.MeshLambertMaterial({
            color: 0x6b7c3e,
            side: THREE.DoubleSide,
          });
      this.sedgeMesh = new THREE.InstancedMesh(sedgeGeo, sedgeMat, sedgeCandidates.length * 2);
      let ptr = 0;
      for (const c of sedgeCandidates) {
        dummy.position.set(c.x, c.y, c.z);
        dummy.scale.set(c.s, c.s, c.s);
        dummy.rotation.set(0, c.r, 0);
        dummy.updateMatrix();
        this.sedgeMesh.setMatrixAt(ptr++, dummy.matrix);
        dummy.rotation.set(0, c.r + Math.PI * 0.5, 0);
        dummy.updateMatrix();
        this.sedgeMesh.setMatrixAt(ptr++, dummy.matrix);
      }
      this.sedgeMesh.instanceMatrix.needsUpdate = true;
      this.reedGroup.add(this.sedgeMesh);
    }

    if (driftCandidates.length > 0) {
      const logGeo = new THREE.CylinderGeometry(0.75, 1.0, 1.0, 5, 1, false);
      const logMat = new THREE.MeshLambertMaterial({ color: 0x7a6c58 });
      this.driftwoodMesh = new THREE.InstancedMesh(logGeo, logMat, driftCandidates.length);
      for (let i = 0; i < driftCandidates.length; i++) {
        const c = driftCandidates[i];
        dummy.position.set(c.x, c.y + c.rad * 0.42, c.z);
        dummy.rotation.set(0, c.r, Math.PI * 0.5);
        dummy.scale.set(c.rad, c.len, c.rad);
        dummy.updateMatrix();
        this.driftwoodMesh.setMatrixAt(i, dummy.matrix);
      }
      this.driftwoodMesh.instanceMatrix.needsUpdate = true;
      this.reedGroup.add(this.driftwoodMesh);
    }
  }

  private buildBorderWalls(data: GeneratedMapData): void {
    const skirtMat = new THREE.MeshLambertMaterial({
      color: 0x3b3d33,
      side: THREE.DoubleSide,
      fog: true,
    });
    const h = 140;
    const half = data.halfM;
    const addSide = (w: number, x: number, z: number, ry: number) => {
      const g = new THREE.PlaneGeometry(w, h);
      const m = new THREE.Mesh(g, skirtMat);
      m.position.set(x, data.minElev - h * 0.5 - 0.5, z);
      m.rotation.y = ry;
      this.borderGroup.add(m);
    };
    addSide(data.sizeM, 0, -half, 0);
    addSide(data.sizeM, 0, half, Math.PI);
    addSide(data.sizeM, -half, 0, Math.PI * 0.5);
    addSide(data.sizeM, half, 0, -Math.PI * 0.5);
  }

  private buildForestFieldFromBiomeMask(data: GeneratedMapData, treeLineM: number): ForestField {
    return buildForestFieldFromBiomeMaskPure({
      lat: data.params.lat,
      lon: data.params.lon,
      sizeM: data.sizeM,
      halfM: data.halfM,
      gridSize: data.gridSize,
      spacingM: data.spacingM,
      heights: data.heights,
      activeWaterSurface: data.activeWaterSurface,
      waterSdfSize: data.waterSdfSize,
      waterSdf: data.waterSdf,
      waterTileMeta: data.waterTileMeta,
      waterTiles: data.waterTiles,
      waterTileMap: this.waterTileMap,
      biomeMask: data.biomeMask,
      bankMask: data.bankMask,
      bankWeight: data.bankWeight,
      treeLineM,
      ecology: data.ecology,
    });
  }

  /**
   * Returns a guaranteed dry, gentle, non-dense spawn point for the loaded generated map.
   */
  getSafeSpawnPoint(): SafeSpawnPoint {
    const d = this.map;
    if (!d) {
      return { x: 0, z: 0, y: this.sampler.heightAt(0, 0) ?? 0, inClearing: false };
    }
    const field = this.forestField;
    return findSafeSpawn({
      halfM: d.halfM,
      originX: 0,
      originZ: 0,
      stepM: 18,
      minWaterDistM: 10,
      maxForestDensity: 0.28,
      maxSlopeDeg: 24,
      getHeight: (x, z) =>
        this.sampler.heightAt(x, z) ?? sampleHeightfieldWorld(d.heights, d.gridSize, d.sizeM, x, z),
      isInWater: (x, z) => this.getWaterAt(x, z) !== null,
      getWaterDistM: (x, z) => this.getWaterSignedDistance(x, z),
      getForestDensity: (x, z) => {
        if (!field) return 0;
        const u = clamp((x + d.halfM) / d.sizeM, 0, 1);
        const v = clamp((z + d.halfM) / d.sizeM, 0, 1);
        return sampleForestFieldUV(field, u, v).density;
      },
    });
  }

  update(playerX: number, playerZ: number, dt: number): void {
    if (!this.map) return;
    if (this.waterMat?.map) {
      this.waterMat.map.offset.y = (this.waterMat.map.offset.y - dt * 0.12) % 1;
    }

    // Recompute target LODs whenever player moves > 20 m (or immediately at spawn)
    if (Math.hypot(playerX - this.lastLodX, playerZ - this.lastLodZ) >= 20) {
      this.lastLodX = playerX;
      this.lastLodZ = playerZ;
      for (const c of this.chunks) {
        const dist = Math.hypot(c.minX + c.sizeM * 0.5 - playerX, c.minZ + c.sizeM * 0.5 - playerZ);
        c.targetLod = dist < 950 ? 0 : dist < 2100 ? 1 : 2;
      }
    }

    // Upgrade ONE mismatched chunk per frame (nearest to player first) until ALL match target LOD
    let best: ChunkEntry | null = null;
    let bestDistSq = Infinity;
    for (const c of this.chunks) {
      if (c.lod === c.targetLod) continue;
      const dx = c.minX + c.sizeM * 0.5 - playerX;
      const dz = c.minZ + c.sizeM * 0.5 - playerZ;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = c;
      }
    }
    if (!best) return;

    const seg = LOD_SEGS[best.targetLod];
    const built = this.buildChunkMesh(this.map, best.minX, best.minZ, best.sizeM, seg);
    best.mesh.geometry.dispose();
    best.mesh.geometry = built.geo;
    best.lod = best.targetLod;
    best.triangles = built.triangles;
    this.recountTris();
  }

  /** Runs automated water validation against exact final 4 m heights & active water tiles. */
  validateCurrentWater(): WaterValidationResult {
    const empty: WaterValidationResult = {
      violations: [],
      counts: { total: 0, floatingEdge: 0, shallowBed: 0, uphill: 0 },
    };
    if (!this.map) {
      this.lastValidation = empty;
      return empty;
    }
    const d = this.map;
    const terrainAt = (wx: number, wz: number) =>
      this.sampler.heightAt(wx, wz) ?? sampleHeightfieldWorld(d.heights, d.gridSize, d.sizeM, wx, wz);
    const fallback =
      d.waterSdf && d.waterSdfLevel && d.waterSdfSize >= 8
        ? { sdf: d.waterSdf, level: d.waterSdfLevel, size: d.waterSdfSize, sizeM: d.sizeM }
        : undefined;
    const res = validateWater(d.rivers, terrainAt, d.waterTiles, fallback, {
      isoBiasM: d.waterTiles && d.waterTiles.length > 0 ? WATER_EDGE_TUCK_M : Math.max(0.8, (d.sizeM / Math.max(1, d.waterSdfSize)) * 0.2),
    });
    this.lastValidation = res;
    return res;
  }

  private refreshViolationMarkers(): WaterValidationResult {
    if (this.violationMesh) {
      this.group.remove(this.violationMesh);
      this.violationMesh.geometry.dispose();
      (this.violationMesh.material as THREE.Material).dispose();
      this.violationMesh = null;
    }
    const res = this.validateCurrentWater();
    if (!this.violationsVisible || res.violations.length === 0) return res;

    const markerGeo = new THREE.OctahedronGeometry(1.1, 0);
    markerGeo.scale(0.8, 2.2, 0.8);
    const markerMat = new THREE.MeshBasicMaterial({
      color: 0xff1e1e,
      depthTest: false,
      transparent: true,
      opacity: 0.92,
    });
    const inst = new THREE.InstancedMesh(markerGeo, markerMat, res.violations.length);
    inst.renderOrder = 99;
    inst.name = 'water-violation-markers';
    const dummy = new THREE.Object3D();
    for (let i = 0; i < res.violations.length; i++) {
      const v = res.violations[i];
      dummy.position.set(v.x, v.y + 1.5, v.z);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    inst.instanceMatrix.needsUpdate = true;
    this.violationMesh = inst;
    this.group.add(inst);
    return res;
  }

  setViolationMarkersVisible(visible: boolean): WaterValidationResult {
    this.violationsVisible = visible;
    return this.refreshViolationMarkers();
  }

  getLastValidation(): WaterValidationResult | null {
    return this.lastValidation;
  }

  clampToWorldBorder(pos: { x: number; z: number }): void {
    if (!this.map) return;
    const pad = 0.8;
    pos.x = clamp(pos.x, -this.map.halfM + pad, this.map.halfM - pad);
    pos.z = clamp(pos.z, -this.map.halfM + pad, this.map.halfM - pad);
  }

  /** Returns signed distance in metres to nearest water (<0 inside, >0 on land). */
  getWaterSignedDistance(wx: number, wz: number): number {
    if (!this.map) return Infinity;
    const d = this.map;
    // Strictly use 4 m water tiles whenever available (never fall back to coarse 320 grid)
    if (d.waterTileMeta) {
      const sd = sampleWaterTilesWithMargin(d.waterTileMeta, this.waterTileMap, wx, wz, 18);
      const gx = clamp(Math.round(((wx + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
      const gz = clamp(Math.round(((wz + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
      if (d.bankWeight[gz * d.gridSize + gx] > 105) return Math.min(sd, -1);
      return sd;
    }
    if (d.waterSdf && d.waterSdfSize >= 8) {
      const sd = sampleWaterSdfWorld(d.waterSdf, d.waterSdfSize, d.sizeM, wx, wz);
      const gx = clamp(Math.round(((wx + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
      const gz = clamp(Math.round(((wz + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
      if (d.bankWeight[gz * d.gridSize + gx] > 105) return Math.min(sd, -1);
      return sd;
    }
    const gx = clamp(Math.round(((wx + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
    const gz = clamp(Math.round(((wz + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
    const idx = gz * d.gridSize + gx;
    return !Number.isNaN(d.activeWaterSurface[idx]) || d.bankWeight[idx] > 105 ? -10 : Infinity;
  }

  private buildRiverFlowIndex(data: GeneratedMapData): void {
    this.riverFlowGrid.clear();
    this.flowGridPerSide = Math.max(1, Math.ceil(data.sizeM / FLOW_CELL_M));
    const perSide = this.flowGridPerSide;
    const half = data.halfM;
    for (let ri = 0; ri < data.rivers.length; ri++) {
      const pts = data.rivers[ri].points;
      for (let si = 0; si < pts.length - 1; si++) {
        const a = pts[si];
        const b = pts[si + 1];
        const dx = b.x - a.x;
        const dz = b.z - a.z;
        const lenSq = dx * dx + dz * dz;
        if (lenSq < 1e-4) continue;
        const len = Math.sqrt(lenSq);
        const halfW0 = Math.max(4, a.widthM * 0.5);
        const halfW1 = Math.max(4, b.widthM * 0.5);
        const r = Math.max(halfW0, halfW1) + 6;
        const seg: RiverFlowSeg = {
          ax: a.x,
          az: a.z,
          dx,
          dz,
          lenSq,
          dirX: dx / len,
          dirZ: dz / len,
          halfW0,
          halfW1,
          speed0: a.speed,
          speed1: b.speed,
        };
        const cx0 = clamp(Math.floor((Math.min(a.x, b.x) - r + half) / FLOW_CELL_M), 0, perSide - 1);
        const cx1 = clamp(Math.floor((Math.max(a.x, b.x) + r + half) / FLOW_CELL_M), 0, perSide - 1);
        const cz0 = clamp(Math.floor((Math.min(a.z, b.z) - r + half) / FLOW_CELL_M), 0, perSide - 1);
        const cz1 = clamp(Math.floor((Math.max(a.z, b.z) + r + half) / FLOW_CELL_M), 0, perSide - 1);
        for (let cz = cz0; cz <= cz1; cz++) {
          for (let cx = cx0; cx <= cx1; cx++) {
            const k = cz * perSide + cx;
            let list = this.riverFlowGrid.get(k);
            if (!list) {
              list = [];
              this.riverFlowGrid.set(k, list);
            }
            list.push(seg);
          }
        }
      }
    }
  }

  private sampleRiverFlowAt(wx: number, wz: number): { x: number; z: number } {
    const d = this.map;
    if (!d || this.riverFlowGrid.size === 0) return { x: 0, z: 0 };
    const cx = Math.floor((wx + d.halfM) / FLOW_CELL_M);
    const cz = Math.floor((wz + d.halfM) / FLOW_CELL_M);
    if (cx < 0 || cz < 0 || cx >= this.flowGridPerSide || cz >= this.flowGridPerSide) return { x: 0, z: 0 };
    const segs = this.riverFlowGrid.get(cz * this.flowGridPerSide + cx);
    if (!segs) return { x: 0, z: 0 };
    let bestSd = Infinity;
    let fx = 0;
    let fz = 0;
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const t = clamp(((wx - s.ax) * s.dx + (wz - s.az) * s.dz) / s.lenSq, 0, 1);
      const px = s.ax + s.dx * t;
      const pz = s.az + s.dz * t;
      const dist = Math.hypot(wx - px, wz - pz);
      const hw = s.halfW0 + (s.halfW1 - s.halfW0) * t;
      const sd = dist - hw;
      if (sd <= 4 && sd < bestSd) {
        bestSd = sd;
        const spd = clamp(s.speed0 + (s.speed1 - s.speed0) * t, 0.2, 2.2);
        fx = s.dirX * spd;
        fz = s.dirZ * spd;
      }
    }
    return { x: fx, z: fz };
  }

  /**
   * Read-only water query taking surfaceY from the exact same water level arrays
   * that build the visible water meshes (sparse 4 m water tiles first).
   * Returns null whenever dry or depth <= 0 (never treats banks as water).
   */
  getWaterAt(wx: number, wz: number): WaterSample | null {
    const d = this.map;
    if (!d) return null;
    if (wx < -d.halfM || wx > d.halfM || wz < -d.halfM || wz > d.halfM) return null;

    let surfaceY: number | null = null;

    // 1. Primary: sparse 4 m water tiles (exact match to rendered mesh)
    if (d.waterTileMeta && this.waterTileMap.size > 0) {
      const meta = d.waterTileMeta;
      const tileSizeM = meta.tileCells * meta.cellSizeM;
      const tx = Math.floor((wx + meta.halfM) / tileSizeM);
      const tz = Math.floor((wz + meta.halfM) / tileSizeM);
      if (tx >= 0 && tz >= 0 && tx < meta.tilesPerSide && tz < meta.tilesPerSide) {
        const tile = this.waterTileMap.get(tz * meta.tilesPerSide + tx);
        if (tile) {
          const fx = clamp(((wx - tile.minX) / tile.sizeM) * (tile.gridSize - 1), 0, tile.gridSize - 1.0001);
          const fz = clamp(((wz - tile.minZ) / tile.sizeM) * (tile.gridSize - 1), 0, tile.gridSize - 1.0001);
          const x0 = Math.floor(fx);
          const z0 = Math.floor(fz);
          const u = fx - x0;
          const v = fz - z0;
          const r0 = z0 * tile.gridSize;
          const r1 = r0 + tile.gridSize;
          const sd =
            (tile.sdf[r0 + x0] * (1 - u) + tile.sdf[r0 + x0 + 1] * u) * (1 - v) +
            (tile.sdf[r1 + x0] * (1 - u) + tile.sdf[r1 + x0 + 1] * u) * v;
          if (sd <= WATER_EDGE_TUCK_M) {
            const l00 = tile.level[r0 + x0];
            const l10 = tile.level[r0 + x0 + 1];
            const l01 = tile.level[r1 + x0];
            const l11 = tile.level[r1 + x0 + 1];
            let wSum = 0;
            let ySum = 0;
            const w00 = (1 - u) * (1 - v);
            const w10 = u * (1 - v);
            const w01 = (1 - u) * v;
            const w11 = u * v;
            if (!Number.isNaN(l00)) { wSum += w00; ySum += l00 * w00; }
            if (!Number.isNaN(l10)) { wSum += w10; ySum += l10 * w10; }
            if (!Number.isNaN(l01)) { wSum += w01; ySum += l01 * w01; }
            if (!Number.isNaN(l11)) { wSum += w11; ySum += l11 * w11; }
            if (wSum > 0) surfaceY = ySum / wSum;
          }
        }
      }
    } else if (d.waterSdf && d.waterSdfLevel && d.waterSdfSize >= 8) {
      // 2. Fallback: unified dense SDF level grid
      const n = d.waterSdfSize;
      const iso = Math.max(0.8, (d.sizeM / n) * 0.2);
      const sd = sampleWaterSdfWorld(d.waterSdf, n, d.sizeM, wx, wz);
      if (sd <= iso) {
        const fx = clamp(((wx + d.halfM) / d.sizeM) * (n - 1), 0, n - 1.0001);
        const fz = clamp(((wz + d.halfM) / d.sizeM) * (n - 1), 0, n - 1.0001);
        const x0 = Math.floor(fx);
        const z0 = Math.floor(fz);
        const u = fx - x0;
        const v = fz - z0;
        const r0 = z0 * n;
        const r1 = r0 + n;
        let wSum = 0;
        let ySum = 0;
        const add = (val: number, w: number) => {
          if (!Number.isNaN(val)) { wSum += w; ySum += val * w; }
        };
        add(d.waterSdfLevel[r0 + x0], (1 - u) * (1 - v));
        add(d.waterSdfLevel[r0 + x0 + 1], u * (1 - v));
        add(d.waterSdfLevel[r1 + x0], (1 - u) * v);
        add(d.waterSdfLevel[r1 + x0 + 1], u * v);
        if (wSum > 0) surfaceY = ySum / wSum;
      }
    } else {
      // 3. Legacy saved maps
      const gx = clamp(Math.round(((wx + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
      const gz = clamp(Math.round(((wz + d.halfM) / d.sizeM) * (d.gridSize - 1)), 0, d.gridSize - 1);
      const lv = d.activeWaterSurface[gz * d.gridSize + gx];
      if (!Number.isNaN(lv)) surfaceY = lv;
      else if (d.params.seaLevelEnabled) surfaceY = d.minElev + d.params.seaLevelOffsetM;
    }

    if (surfaceY === null || Number.isNaN(surfaceY)) return null;

    const terrainY = this.sampler.heightAt(wx, wz) ?? sampleHeightfieldWorld(d.heights, d.gridSize, d.sizeM, wx, wz);
    const depth = surfaceY - terrainY;
    if (depth <= 0) return null;

    return {
      surfaceY,
      depth,
      flow: this.sampleRiverFlowAt(wx, wz),
    };
  }

  getWaterSamples(): ReadonlyArray<{ x: number; y: number; z: number }> {
    return this.waterSamples;
  }

  private recountTris(): void {
    let t = 0;
    for (const c of this.chunks) t += c.triangles;
    this.totalTris = t;
  }

  clear(): void {
    for (const c of this.chunks) {
      this.group.remove(c.mesh);
      c.mesh.geometry.dispose();
    }
    this.chunks.length = 0;
    this.sampler.unregister('hf:world');
    this.waterTileMap.clear();
    this.riverFlowGrid.clear();
    while (this.waterGroup.children.length > 0) {
      const obj = this.waterGroup.children.pop()!;
      if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
    }
    if (this.reedMesh) {
      this.reedGroup.remove(this.reedMesh);
      this.reedMesh.geometry.dispose();
      (this.reedMesh.material as THREE.Material).dispose();
      this.reedMesh = null;
    }
    if (this.sedgeMesh) {
      this.reedGroup.remove(this.sedgeMesh);
      this.sedgeMesh.geometry.dispose();
      (this.sedgeMesh.material as THREE.Material).dispose();
      this.sedgeMesh = null;
    }
    if (this.driftwoodMesh) {
      this.reedGroup.remove(this.driftwoodMesh);
      this.driftwoodMesh.geometry.dispose();
      (this.driftwoodMesh.material as THREE.Material).dispose();
      this.driftwoodMesh = null;
    }
    if (this.violationMesh) {
      this.group.remove(this.violationMesh);
      this.violationMesh.geometry.dispose();
      (this.violationMesh.material as THREE.Material).dispose();
      this.violationMesh = null;
    }
    this.lastValidation = null;
    while (this.borderGroup.children.length > 0) {
      const obj = this.borderGroup.children.pop()!;
      if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
      if ((obj as THREE.Mesh).material) ((obj as THREE.Mesh).material as THREE.Material).dispose();
    }
    this.seaMesh = null;
    this.terrainMat?.dispose();
    this.terrainMat = null;
    this.waterMat?.dispose();
    this.waterMat = null;
    this.biomeBankTex?.dispose();
    this.biomeBankTex = null;
    this.tintTex?.dispose();
    this.tintTex = null;
    this.ecoTex?.dispose();
    this.ecoTex = null;
    this.litterTex?.dispose();
    this.litterTex = null;
    this.curvTex?.dispose();
    this.curvTex = null;
    this.map = null;
    this.forestField = null;
    this.totalTris = 0;
  }

  dispose(): void {
    this.clear();
    this.mainGroundAtlas?.dispose();
    this.mainGroundAtlas = null;
    this.extraGroundAtlas?.dispose();
    this.extraGroundAtlas = null;
    this.group.parent?.remove(this.group);
  }
}
