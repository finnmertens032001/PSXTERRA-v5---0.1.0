/**
 * Orchestrates living-world systems:
 * - GameClock, WeatherSystem, SkySystem, Vegetation (procedural undergrowth),
 *   BakedTreeRenderer, BlobShadowSystem, BirdFlock, AmbientParticles, MorningMist, SunnyGladeFx
 */

import * as THREE from 'three';
import type { AppConfig, DayKeyframeConfig } from '../config';
import type { WorldOrigin } from '../core/geo';
import type { HeightSampler } from '../terrain/heightSampler';
import type { FoliageTextureSet } from '../textures/foliage';
import type { PropTextureSet } from '../textures/props';
import type { SkyTextureSet } from '../textures/sky';
import type { WallTextureSet } from '../textures/walls';
import type { WaterTextureSet } from '../textures/water';
import { clamp } from '../core/math';
import type { BakedTreeData } from '../terrain/mapTypes';
import { BakedTreeRenderer } from './bakedTreeRenderer';
import { BlobShadowSystem, type BlobCaster } from './blobShadows';
import { computeCelestialState, type CelestialState } from './celestial';
import { samplePaletteByElevation } from './dayPalette';
import { BirdFlock } from './life/birds';
import { MorningMist } from './life/mist';
import { AmbientParticles } from './life/particles';
import { SkySystem } from './sky';
import { computeGoldenHourFactor, sampleSunnyGladeBlend, type SunnyGladeSite } from './sunnyGlade';
import { SunnyGladeFx } from './sunnyGladeFx';
import { GameClock, type ClockState } from './timeOfDay';
import { VegetationSystem, type TrunkCollider, type VegetationCounts } from './vegetation';
import { WeatherSystem, type WeatherState } from './weather';

export interface WorldTextures {
  sky: SkyTextureSet;
  water: WaterTextureSet;
  walls: WallTextureSet;
  props: PropTextureSet;
  foliage: FoliageTextureSet;
  bark: THREE.CanvasTexture;
}

export interface WorldFrameState {
  clock: ClockState;
  celestial: CelestialState;
  palette: DayKeyframeConfig;
  weather: WeatherState;
  blobCount: number;
  waterDistM: number;
  forestCover: number;
  vegetationCounts: VegetationCounts;
  goldenHourFactor: number;
  gladeAura: number;
  activeGladeId: number;
}

export class WorldManager {
  readonly clock: GameClock;
  readonly weather: WeatherSystem;
  readonly sky: SkySystem;
  readonly vegetation: VegetationSystem;
  readonly bakedTrees: BakedTreeRenderer;
  readonly blobShadows: BlobShadowSystem;
  private readonly birds: BirdFlock;
  private readonly particles: AmbientParticles;
  private readonly mist: MorningMist;
  private readonly sunnyGladeFx: SunnyGladeFx;
  private readonly sampler: HeightSampler;
  private readonly cfg: AppConfig;
  private readonly castersScratch: BlobCaster[] = [];
  private waterSampleProvider: (() => ReadonlyArray<{ x: number; y: number; z: number }>) | null = null;

  constructor(
    scene: THREE.Scene,
    sampler: HeightSampler,
    tex: WorldTextures,
    cfg: AppConfig,
  ) {
    this.sampler = sampler;
    this.cfg = cfg;
    this.clock = new GameClock(cfg.DEFAULT_START_HOUR, new Date(), cfg.DEFAULT_TIME_SCALE_INDEX);
    this.weather = new WeatherSystem(cfg.CLOUD_COVERAGE);
    this.sky = new SkySystem(scene, tex.sky);
    this.vegetation = new VegetationSystem(scene, tex.foliage, tex.bark, sampler, cfg);
    this.bakedTrees = new BakedTreeRenderer(scene, tex.foliage, tex.bark, sampler);
    this.blobShadows = new BlobShadowSystem(scene, cfg.MAX_BLOB_SHADOWS);
    this.birds = new BirdFlock(scene, cfg.MAX_BIRDS);
    this.particles = new AmbientParticles(scene, cfg.MAX_PARTICLES);
    this.mist = new MorningMist(scene);
    this.sunnyGladeFx = new SunnyGladeFx(scene, sampler);
  }

  setWaterSampleProvider(fn: (() => ReadonlyArray<{ x: number; y: number; z: number }>) | null): void {
    this.waterSampleProvider = fn;
  }

  setTerrainMode(isTerrain: boolean): void {
    this.vegetation.setVisible(isTerrain);
    this.bakedTrees.setVisible(isTerrain);
    this.mist.update(0, false, 90, 12, 0, [], this.weather.getState());
  }

  /** Attaches baked map trees (switches VegetationSystem to undergrowth-only) or clears. */
  setBakedMap(
    data: BakedTreeData | null,
    removedTreeIds: ReadonlyArray<number> = [],
    mapHalfM = 3500,
    viewDistanceM = 6600,
  ): void {
    this.bakedTrees.setBakedMap(data, removedTreeIds, mapHalfM, viewDistanceM);
    this.vegetation.setUndergrowthOnly(data !== null);
  }

  removeTreeById(treeId: number): number[] {
    return this.bakedTrees.removeTreeById(treeId);
  }

  getRemovedTreeIds(): number[] {
    return this.bakedTrees.getRemovedTreeIds();
  }

  collectNearbyTrunks(px: number, pz: number, radiusM: number, out: TrunkCollider[]): void {
    if (this.bakedTrees.hasBakedMap()) {
      out.length = 0;
      if (this.cfg.ENABLE_DENSE_FOREST) {
        this.bakedTrees.collectNearbyTrunks(px, pz, radiusM, out);
      }
      return;
    }
    this.vegetation.collectNearbyTrunks(px, pz, radiusM, out);
  }

  setSunnyGlades(sites: ReadonlyArray<SunnyGladeSite>): void {
    this.vegetation.setSunnyGlades(sites);
    this.bakedTrees.setSunnyGlades(sites);
  }

  getSunnyGlades(): ReadonlyArray<SunnyGladeSite> {
    return this.vegetation.getSunnyGlades();
  }

  resetForOrigin(): void {
    this.waterSampleProvider = null;
    this.vegetation.setWaterExclusion(null);
    this.vegetation.clear();
    this.vegetation.setUndergrowthOnly(false);
    this.vegetation.setSunnyGlades([]);
    this.bakedTrees.clear();
    this.bakedTrees.setSunnyGlades([]);
    this.mist.update(0, false, 90, 12, 0, [], this.weather.getState());
  }

  updateFrame(
    dt: number,
    elapsed: number,
    camera: THREE.Camera,
    cameraPos: THREE.Vector3,
    origin: WorldOrigin,
    isTerrain: boolean,
    morningMistEnabled = true,
  ): WorldFrameState {
    this.clock.update(dt);
    const clock = this.clock.getState();
    const weather = this.weather.update(dt);
    const cel = computeCelestialState(origin.lat, origin.lon, clock.date, clock.hour, -2);
    const pal = samplePaletteByElevation(cel.sunElevationDeg, this.cfg.DAY_KEYFRAMES);

    this.sky.update(dt, elapsed, cameraPos, pal, cel, weather, this.cfg);
    const hasBaked = this.bakedTrees.hasBakedMap();
    const forestOn = isTerrain && this.cfg.ENABLE_DENSE_FOREST;
    this.vegetation.update(elapsed, weather, camera, cameraPos, isTerrain);
    this.vegetation.setCastShadows(this.cfg.SHADOW_MODE === 'REAL');
    this.bakedTrees.setLightingState(this.sky.getSunDirection(), cel.nightFactor);
    this.bakedTrees.update(elapsed, weather, camera, cameraPos, forestOn && hasBaked);
    this.bakedTrees.setCastShadows(this.cfg.SHADOW_MODE === 'REAL');

    let blobCount = 0;
    if (this.cfg.SHADOW_MODE === 'BLOB') {
      this.castersScratch.length = 0;
      if (isTerrain && this.cfg.ENABLE_DENSE_FOREST) {
        if (hasBaked) {
          this.bakedTrees.collectNearbyCasters(cameraPos.x, cameraPos.z, 95, this.cfg.MAX_BLOB_SHADOWS, this.castersScratch);
        } else {
          this.vegetation.collectNearbyCasters(cameraPos.x, cameraPos.z, 95, this.cfg.MAX_BLOB_SHADOWS, this.castersScratch);
        }
        const nTmp = { x: 0, y: 1, z: 0 };
        for (const c of this.castersScratch) {
          if (this.sampler.normalAt(c.x, c.z, nTmp)) {
            c.nx = nTmp.x;
            c.ny = nTmp.y;
            c.nz = nTmp.z;
          }
        }
      }
      const gY = isTerrain ? (this.sampler.heightAt(cameraPos.x, cameraPos.z) ?? cameraPos.y - this.cfg.PLAYER_EYE_HEIGHT_M) : 0;
      blobCount = this.blobShadows.update(
        true,
        { x: cameraPos.x, y: gY, z: cameraPos.z },
        this.castersScratch,
        this.sky.getSunDirection(),
        cel.nightFactor,
      );
    } else {
      this.blobShadows.update(false, null, [], this.sky.getSunDirection(), cel.nightFactor);
    }

    const lifeOn = this.cfg.ENABLE_LIFE;
    this.birds.update(dt, elapsed, lifeOn && this.cfg.ENABLE_BIRDS, cameraPos, cel.sunElevationDeg, weather);
    this.particles.update(dt, elapsed, lifeOn && this.cfg.ENABLE_PARTICLES, cameraPos, cel.nightFactor, weather);

    const waterPts = isTerrain && this.waterSampleProvider ? this.waterSampleProvider() : [];
    if (isTerrain && lifeOn && waterPts.length > 0 && morningMistEnabled) {
      this.mist.update(
        elapsed,
        this.cfg.ENABLE_MORNING_MIST && morningMistEnabled,
        cel.sunElevationDeg,
        clock.hour,
        pal.fog,
        waterPts,
        weather,
        cameraPos,
      );
    } else {
      this.mist.update(elapsed, false, 90, 12, pal.fog, [], weather, cameraPos);
    }

    let waterDistM = Infinity;
    if (isTerrain && waterPts.length > 0) {
      let bestSq = Infinity;
      for (let i = 0; i < waterPts.length; i++) {
        const dx = waterPts[i].x - cameraPos.x;
        const dz = waterPts[i].z - cameraPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestSq) bestSq = dSq;
      }
      waterDistM = Math.sqrt(bestSq);
    }

    const fSample = isTerrain && this.cfg.ENABLE_DENSE_FOREST
      ? this.vegetation.sampleForestAt(cameraPos.x, cameraPos.z)
      : null;
    const forestCover = fSample ? fSample.density : 0;
    const vegCounts = this.vegetation.getCounts();
    const bakedCounts = hasBaked ? this.bakedTrees.getCounts() : null;
    const vegetationCounts: VegetationCounts = bakedCounts
      ? {
          nearTrees: bakedCounts.fullTrees + bakedCounts.billboards,
          midClumps: bakedCounts.impostorBlocks,
          undergrowth: vegCounts.undergrowth,
        }
      : vegCounts;

    const goldenHourFactor = computeGoldenHourFactor(cel.sunElevationDeg);
    this.vegetation.setGladeGoldenFactor(goldenHourFactor);
    this.bakedTrees.setGladeGoldenFactor(goldenHourFactor);
    const glades = this.vegetation.getSunnyGlades();
    const gladeSample = isTerrain
      ? sampleSunnyGladeBlend(cameraPos.x, cameraPos.z, glades)
      : { clearing: 0, rim: 0, aura: 0, site: null };
    const gladeAura = clamp(gladeSample.aura * goldenHourFactor, 0, 1);
    this.sunnyGladeFx.update(
      elapsed,
      goldenHourFactor,
      cameraPos,
      this.sky.getSunDirection(),
      glades,
      isTerrain,
    );

    return {
      clock,
      celestial: cel,
      palette: pal,
      weather,
      blobCount,
      waterDistM,
      forestCover,
      vegetationCounts,
      goldenHourFactor,
      gladeAura,
      activeGladeId: gladeSample.site?.id ?? -1,
    };
  }

  dispose(): void {
    this.sky.dispose();
    this.vegetation.dispose();
    this.bakedTrees.dispose();
    this.blobShadows.dispose();
    this.birds.dispose();
    this.particles.dispose();
    this.mist.dispose();
    this.sunnyGladeFx.dispose();
  }
}
