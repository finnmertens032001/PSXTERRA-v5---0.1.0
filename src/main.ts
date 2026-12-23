/**
 * Bootstrapper for Real Terrain Walker PSX:
 * - Main Menu, Map Generator, Load Map (IndexedDB), Pause Menu (Esc), and unified tabbed Options
 * - Clean in-game viewport with zero HUD clutter (optional FPS counter, off by default)
 * - Bounded 4m heightfield worlds with deterministic baked trees, swimming, sky, weather & audio
 * - Full memory disposal when quitting maps
 */

import * as THREE from 'three';
import './index.css';
import { AmbienceAudio, type FootstepSurface } from './audio/ambience';
import { CONFIG } from './config';
import { createWorldOrigin } from './core/geo';
import { clamp, lerp } from './core/math';
import { PostProcessPass } from './style/postProcess';
import { createPsxSharedUniforms } from './style/psxShaderChunks';
import { LowResTarget } from './style/renderTarget';
import { createTexturePack } from './textures/pack';
import { computeMapTreeSeed } from './terrain/bakedTrees';
import { HeightSampler } from './terrain/heightSampler';
import { HeightfieldWorld } from './terrain/heightfieldWorld';
import { OuterLandscapeRenderer } from './terrain/outerLandscapeRenderer';
import {
  BIOME_FOREST,
  BIOME_GRASS,
  type BiomeCode,
  type GeneratedMapData,
  type SavedMapMeta,
} from './terrain/mapTypes';
import { saveMapToDb } from './storage/mapStore';
import {
  cloneOptions,
  FOG_START_RATIO,
  loadOptions,
  resolveResolutionSize,
  saveOptions,
  type GameOptions,
} from './storage/optionsStore';
import { LightPool } from './world/lightPool';
import { buildCanopyHeightGrid } from './world/farShadowMask';
import { computeLocalTreeLineM } from './world/alpineZones';
import { computeBiomeSeed, estimateTreeLineM, FOREST_TYPE_NONE, type ForestTypeCode } from './world/biomeEcology';
import { evaluateSnowAt, resolveMapSnowConfig } from './world/snowZones';
import {
  BIOME_TELEPORT_OPTIONS,
  findBiomeTeleportTarget,
  findGoldenHourHour,
  findSunnyGladeSites,
  MAX_ACTIVE_GLADES,
  type BiomeSearchEnv,
  type BiomeTeleportId,
  type SunnyGladeSite,
} from './world/sunnyGlade';
import { UnderwaterFx } from './world/underwaterFx';
import { WorldBorder } from './world/worldBorder';
import { WorldManager } from './world/worldManager';
import { PlayerControls } from './player/controls';
import { stepPlayer, type ForestCollisionEnv, type PlayerState } from './player/collision';
import { CLOUD_CAMERA_FAR_M, resolveCloudCameraNearFar } from './world/sky/cloudSystem';
import { BiomeTeleportPanel } from './ui/biomeTeleportPanel';
import { MainMenu } from './ui/mainMenu';
import { OptionsPanel, type OptionsChangeMeta } from './ui/optionsPanel';
import { LoadMapPanel } from './ui/loadMapPanel';
import { PauseMenu } from './ui/pauseMenu';
import { MapGeneratorScreen } from './ui/mapGenerator';

type AppScreen = 'menu' | 'generator' | 'game';
type OverlayReturnTarget = 'menu' | 'pause';

interface SaveSnapshot {
  x: number;
  y: number;
  z: number;
  flyMode: boolean;
  timeHour: number;
  removedCount: number;
}

const isSoftwareGl = (() => {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return true;
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '').trim();
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
})();

const canvasRoot = document.getElementById('canvas-root')!;
const hudRoot = document.getElementById('hud-root')!;

// Minimal corner FPS readout (hidden unless Graphics → Show FPS is enabled)
const fpsReadout = document.createElement('div');
fpsReadout.className =
  'hidden pointer-events-none fixed right-3 top-2.5 z-20 border border-[#4f483b]/80 bg-[#0d0c0a]/80 px-2 py-0.5 font-mono text-[11px] tabular-nums text-[#e8be78]';
fpsReadout.textContent = '60 FPS';
hudRoot.appendChild(fpsReadout);

const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
renderer.shadowMap.enabled = false;
canvasRoot.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const fog = new THREE.Fog(CONFIG.FOG_COLOR, CONFIG.FOG_START_M, CONFIG.FOG_END_M);
scene.background = new THREE.Color(CONFIG.FOG_COLOR);
scene.fog = fog;

const camera = new THREE.PerspectiveCamera(68, CONFIG.INTERNAL_W / CONFIG.INTERNAL_H, 0.55, CLOUD_CAMERA_FAR_M);
camera.rotation.order = 'YXZ';
let lastCamNear = camera.near;

const hemi = new THREE.HemisphereLight(0x9ab8e0, 0x6a6a4a, 0.84);
const sun = new THREE.DirectionalLight(0xffe2b0, 1.62);
scene.add(hemi, sun, sun.target);

const lowRes = new LowResTarget(CONFIG.INTERNAL_W, CONFIG.INTERNAL_H);
const post = new PostProcessPass(lowRes, CONFIG);
const sharedUniforms = createPsxSharedUniforms(
  CONFIG.INTERNAL_W,
  CONFIG.INTERNAL_H,
  CONFIG.FOG_COLOR,
  CONFIG.FOG_START_M,
  CONFIG.FOG_END_M,
  CONFIG.ENABLE_VERTEX_SNAP,
  CONFIG.ENABLE_AFFINE_WARP,
);

const tex = createTexturePack();
const sampler = new HeightSampler();
const heightfieldWorld = new HeightfieldWorld(
  scene,
  sampler,
  tex.ground,
  tex.cliff,
  tex.water,
  sharedUniforms,
  tex.foliage,
);
heightfieldWorld.setVisible(false);

const BORDER_PAD_M = 0.8;
const outerLandscape = new OuterLandscapeRenderer(scene, sharedUniforms, tex.foliage);
outerLandscape.setVisible(false);
const worldBorder = new WorldBorder(scene);

const world = new WorldManager(scene, sampler, tex, CONFIG);
sharedUniforms.uCloudShadowTex.value = world.sky.getCloudShadowTex();
sharedUniforms.uCloudShadowScale.value = world.sky.getCloudShadowScale();
sharedUniforms.uTreeLineM.value = estimateTreeLineM(CONFIG.DEFAULT_LAT);
sharedUniforms.uForestMidRadiusM.value = CONFIG.FOREST_MID_RADIUS_M;
world.sky.setCloudDetailLevel(CONFIG.CLOUD_DETAIL_LEVEL);

const lightPool = new LightPool(renderer, sun, sharedUniforms);
lightPool.configureShadowQuality('medium', isSoftwareGl);
const _moonLightColor = new THREE.Color(0x9cb8ff);
const _activeShadowDir = new THREE.Vector3(0.4, 0.7, 0.3);
const underwaterFx = new UnderwaterFx(scene);

const audio = new AmbienceAudio(CONFIG.ENABLE_AUDIO, CONFIG.AUDIO_VOLUME);
const unlockAudio = () => audio.unlock();
window.addEventListener('pointerdown', unlockAudio, { passive: true });
window.addEventListener('keydown', unlockAudio, { passive: true });

let userOptions: GameOptions = loadOptions();
let appScreen: AppScreen = 'menu';
let paused = false;
let needsPausedRender = false;
let ignoreNextUnlockPause = false;
let optionsReturnTo: OverlayReturnTarget = 'menu';
let loadReturnTo: OverlayReturnTarget = 'menu';

let currentMapData: GeneratedMapData | null = null;
let currentMapMeta: SavedMapMeta | null = null;
let savedSnapshot: SaveSnapshot | null = null;

let origin = createWorldOrigin(CONFIG.DEFAULT_LAT, CONFIG.DEFAULT_LON, CONFIG.CHUNK_ZOOM);
const player: PlayerState = {
  x: 0,
  y: 1200,
  z: 0,
  vy: 0,
  grounded: false,
  waitingForTerrain: true,
  slopeDeg: 0,
  crouchOffset: 0,
};
const _playerVec = new THREE.Vector3();
let camUnderwater = false;
let camWaterSurfaceY = 0;

let lastGoldenHourFactor = 0;
let lastSunElevDeg = 0;
let lastActiveGladeId = -1;

const controls = new PlayerControls(renderer.domElement, (locked) => {
  if (!locked && appScreen === 'game' && !paused) {
    if (ignoreNextUnlockPause) {
      ignoreNextUnlockPause = false;
      return;
    }
    if (!optionsPanel.isOpen() && !loadMapPanel.isOpen() && !biomePanel.isOpen()) {
      openPauseMenu();
    }
  }
});

function releasePointerLockSilently(): void {
  if (document.pointerLockElement) {
    ignoreNextUnlockPause = true;
    document.exitPointerLock?.();
  }
}

function resetPlayerWaterState(): void {
  player.swimming = false;
  player.wading = false;
  player.waterDepth = 0;
  player.waterSurfaceY = undefined;
  player.swimVx = 0;
  player.swimVz = 0;
  player.wasInWater = false;
  player.splashEvent = 0;
  player.strokeEvent = false;
  player.crouchOffset = 0;
}

function resetUnderwaterVisuals(): void {
  camUnderwater = false;
  camWaterSurfaceY = 0;
  sharedUniforms.uUnderwater.value = 0;
  sharedUniforms.uWaterSurfaceY.value = 0;
  sharedUniforms.uUnderwaterNight.value = 0;
  post.setUnderwater(0, 0, 0, CONFIG);
  underwaterFx.reset();
  audio.setUnderwater(false, 0);
}

function syncGladeUniforms(sites: ReadonlyArray<SunnyGladeSite>): void {
  const capped = sites.slice(0, MAX_ACTIVE_GLADES);
  world.setSunnyGlades(capped);
  sharedUniforms.uGladeCount.value = capped.length;
  const arr = sharedUniforms.uGladeCenters.value;
  for (let i = 0; i < MAX_ACTIVE_GLADES; i++) {
    if (i < capped.length) {
      const s = capped[i];
      arr[i].set(s.cx, s.cz, s.radiusM * s.aspect * 0.92, 1.0);
    } else {
      arr[i].set(0, 0, 1, 0);
    }
  }
}

function computeTerrainSlopeDeg(x: number, z: number): number {
  const e = 8;
  const hW = sampler.heightAt(x - e, z);
  const hE = sampler.heightAt(x + e, z);
  const hN = sampler.heightAt(x, z - e);
  const hS = sampler.heightAt(x, z + e);
  if (hW === null || hE === null || hN === null || hS === null) return 99;
  const gx = (hE - hW) / (2 * e);
  const gz = (hS - hN) / (2 * e);
  return (Math.atan(Math.hypot(gx, gz)) * 180) / Math.PI;
}

function getDefaultSaveName(): string {
  if (currentMapMeta?.name) return currentMapMeta.name;
  if (currentMapData) {
    return `Map ${currentMapData.params.lat.toFixed(3)}, ${currentMapData.params.lon.toFixed(3)}`;
  }
  return 'Saved Map';
}

function captureSnapshot(): SaveSnapshot {
  const clock = world.clock.getState();
  return {
    x: player.x,
    y: player.y,
    z: player.z,
    flyMode: controls.flyMode,
    timeHour: clock.hour,
    removedCount: world.getRemovedTreeIds().length,
  };
}

function isGameDirty(): boolean {
  if (!currentMapData) return false;
  if (!savedSnapshot) return true;
  const moved = Math.hypot(
    player.x - savedSnapshot.x,
    player.y - savedSnapshot.y,
    player.z - savedSnapshot.z,
  );
  if (moved > 1.0) return true;
  if (controls.flyMode !== savedSnapshot.flyMode) return true;
  if (world.getRemovedTreeIds().length !== savedSnapshot.removedCount) return true;
  const curHour = world.clock.getState().hour;
  let hourDiff = Math.abs(curHour - savedSnapshot.timeHour);
  if (hourDiff > 12) hourDiff = 24 - hourDiff;
  if (hourDiff > 0.03) return true;
  return false;
}

async function saveCurrentGame(
  nameOverride?: string,
): Promise<{ ok: boolean; message: string; needsName?: boolean }> {
  if (!currentMapData) {
    return { ok: false, message: 'No active map to save.' };
  }
  const existingId = currentMapMeta?.id;
  if (!existingId && !nameOverride) {
    return { ok: false, message: '', needsName: true };
  }
  const name = (nameOverride ?? currentMapMeta?.name ?? getDefaultSaveName()).trim() || getDefaultSaveName();
  const clock = world.clock.getState();
  currentMapData.removedTreeIds = world.getRemovedTreeIds();
  currentMapData.playerState = {
    x: player.x,
    y: player.y,
    z: player.z,
    yaw: controls.yaw,
    pitch: controls.pitch,
    flyMode: controls.flyMode,
    timeHour: clock.hour,
    timeDateIso: clock.date.toISOString(),
  };
  try {
    const meta = await saveMapToDb(name, currentMapData, existingId);
    currentMapMeta = meta;
    savedSnapshot = captureSnapshot();
    return { ok: true, message: `Saved "${meta.name}".` };
  } catch (err) {
    return {
      ok: false,
      message: err instanceof Error ? err.message : 'Failed to save game.',
    };
  }
}

function buildBiomeSearchEnv(): BiomeSearchEnv {
  const loaded = heightfieldWorld.loadedMap;
  const halfM = loaded ? loaded.halfM : 1200;
  return {
    halfM,
    playerX: player.x,
    playerZ: player.z,
    glades: world.getSunnyGlades(),
    getHeight: (x, z) => sampler.heightAt(x, z),
    isInWater: (x, z) => heightfieldWorld.getWaterAt(x, z) !== null,
    getWaterDistM: (x, z) => heightfieldWorld.getWaterSignedDistance(x, z),
    getBiomeCode: loaded
      ? (x, z) => {
          const gx = clamp(
            Math.round(((x + loaded.halfM) / loaded.sizeM) * (loaded.gridSize - 1)),
            0,
            loaded.gridSize - 1,
          );
          const gz = clamp(
            Math.round(((z + loaded.halfM) / loaded.sizeM) * (loaded.gridSize - 1)),
            0,
            loaded.gridSize - 1,
          );
          const eco = loaded.ecology;
          if (eco && eco.warpedBiomeMask.length === eco.size * eco.size) {
            const ex = clamp(
              Math.round(((x + loaded.halfM) / loaded.sizeM) * (eco.size - 1)),
              0,
              eco.size - 1,
            );
            const ez = clamp(
              Math.round(((z + loaded.halfM) / loaded.sizeM) * (eco.size - 1)),
              0,
              eco.size - 1,
            );
            return eco.warpedBiomeMask[ez * eco.size + ex] as BiomeCode;
          }
          return loaded.biomeMask[gz * loaded.gridSize + gx] as BiomeCode;
        }
      : undefined,
    getForestType: (x, z) =>
      (world.vegetation.sampleForestAt(x, z)?.forestType ?? FOREST_TYPE_NONE) as ForestTypeCode,
    getForestDensity: (x, z) => world.vegetation.sampleForestAt(x, z)?.density ?? 0,
  };
}

function getActiveCoords(): { lat: number; lon: number } {
  if (heightfieldWorld.loadedMap) {
    return {
      lat: heightfieldWorld.loadedMap.params.lat,
      lon: heightfieldWorld.loadedMap.params.lon,
    };
  }
  return { lat: origin.lat, lon: origin.lon };
}

function refreshBiomePanelDistances(): void {
  const env = buildBiomeSearchEnv();
  const distances: Partial<Record<BiomeTeleportId, number | null>> = {};
  for (const opt of BIOME_TELEPORT_OPTIONS) {
    const target = findBiomeTeleportTarget(opt.id, env);
    distances[opt.id] = target ? target.distanceM : null;
  }
  const glades = world.getSunnyGlades();
  const organicGladeCount = glades.filter((g) => g.organic).length;
  biomePanel.syncState({
    sunElevationDeg: lastSunElevDeg,
    goldenHourFactor: lastGoldenHourFactor,
    activeGladeId: lastActiveGladeId,
    organicGladeCount,
    totalGladeCount: glades.length,
    distances,
  });
}

// Hidden biome teleport panel (toggled quietly with B; intentionally unlisted everywhere)
const biomePanel = new BiomeTeleportPanel(hudRoot, {
  onOpenChange: (open) => {
    if (open) {
      releasePointerLockSilently();
      controls.enabled = false;
      controls.clearInputs();
      refreshBiomePanelDistances();
    } else if (appScreen === 'game' && !paused && !optionsPanel.isOpen() && !loadMapPanel.isOpen()) {
      controls.enabled = true;
      prevMs = performance.now();
    }
  },
  onJumpGoldenHour: (preferEvening) => {
    const { lat, lon } = getActiveCoords();
    const hour = findGoldenHourHour(lat, lon, world.clock.getState().date, preferEvening, 9.0);
    world.clock.setTime(hour);
    const label = preferEvening ? 'evening' : 'morning';
    biomePanel.setStatus(`Jumped to ${label} Golden Hour (${world.clock.getState().formattedTime}).`);
    refreshBiomePanelDistances();
  },
  onJumpNoon: () => {
    world.clock.setTime(12.5);
    biomePanel.setStatus('Jumped to midday (12:30).');
    refreshBiomePanelDistances();
  },
  onTeleport: (id) => {
    const m = heightfieldWorld.loadedMap;
    if (!m) return;
    if (id === 'sunnyGlade' && world.getSunnyGlades().length === 0) {
      const { lat, lon } = getActiveCoords();
      const treeLineM = estimateTreeLineM(lat);
      const fallbackSites = findSunnyGladeSites({
        halfM: m.halfM,
        seedLat: m.params.lat,
        seedLon: m.params.lon,
        treeLineM,
        getHeight: (x, z) => sampler.heightAt(x, z),
        getWaterDistM: (x, z) => heightfieldWorld.getWaterSignedDistance(x, z),
        getSlopeDeg: computeTerrainSlopeDeg,
        isForestOrGrass: (x, z) => {
          const gx = clamp(Math.round(((x + m.halfM) / m.sizeM) * (m.gridSize - 1)), 0, m.gridSize - 1);
          const gz = clamp(Math.round(((z + m.halfM) / m.sizeM) * (m.gridSize - 1)), 0, m.gridSize - 1);
          const b = m.biomeMask[gz * m.gridSize + gx];
          return b === BIOME_FOREST || b === BIOME_GRASS;
        },
        maxSites: 2,
        ensureOneFallback: true,
      });
      syncGladeUniforms(fallbackSites);
    }
    const target = findBiomeTeleportTarget(id, buildBiomeSearchEnv());
    if (!target) {
      const label = BIOME_TELEPORT_OPTIONS.find((o) => o.id === id)?.label ?? id;
      biomePanel.setStatus(`No ${label} biome found on this map.`, true);
      return;
    }

    const groundY = sampler.heightAt(target.x, target.z) ?? target.y;
    player.x = target.x;
    player.z = target.z;
    player.y = groundY + CONFIG.PLAYER_EYE_HEIGHT_M + 0.35;
    player.vy = 0;
    player.grounded = false;
    player.waitingForTerrain = false;
    controls.flyMode = false;
    resetPlayerWaterState();
    resetUnderwaterVisuals();
    if (target.lookX !== undefined && target.lookZ !== undefined) {
      controls.yaw = Math.atan2(-(target.lookX - target.x), -(target.lookZ - target.z));
      controls.pitch = 0.04;
    }
    world.bakedTrees.warmAround(player.x, player.z);
    outerLandscape.warmAround(player.x, player.z);
    const distTag =
      target.distanceM < 1000 ? `${Math.round(target.distanceM)}m` : `${(target.distanceM / 1000).toFixed(1)}km`;
    biomePanel.setStatus(`Teleported to ${target.label} (${distTag})`);
    refreshBiomePanelDistances();
  },
});

function applyOptions(opts: GameOptions, meta?: OptionsChangeMeta): void {
  userOptions = cloneOptions(opts);
  saveOptions(userOptions);

  // Controls
  controls.sensitivity = userOptions.controls.mouseSensitivity;
  CONFIG.AUDIO_VOLUME = userOptions.controls.volume;
  audio.setVolume(userOptions.controls.volume);

  // Picture
  CONFIG.EXPOSURE_LIFT = userOptions.picture.exposure;
  CONFIG.SATURATION = userOptions.picture.saturation;
  CONFIG.FOG_DENSITY = userOptions.picture.fog;
  CONFIG.CLOUD_COVERAGE = userOptions.picture.clouds;
  CONFIG.ENABLE_CLOUDS = userOptions.picture.clouds > 0.01;
  CONFIG.CLOUD_DETAIL_LEVEL = userOptions.picture.clouds > 0.01 ? 2 : 0;
  world.weather.setCoverageOverride(userOptions.picture.clouds);
  world.sky.setCloudDetailLevel(CONFIG.CLOUD_DETAIL_LEVEL);
  if (meta?.timeChanged) {
    world.clock.setTime(userOptions.picture.timeHour);
  }

  // Forest (never moves or removes individual baked trees)
  CONFIG.FOREST_DENSITY_SCALE = userOptions.forest.undergrowthDensity;
  CONFIG.FOREST_NEAR_RADIUS_M = userOptions.forest.fullTreeDistM;
  CONFIG.FOREST_MID_RADIUS_M = userOptions.forest.billboardDistM;
  sharedUniforms.uForestMidRadiusM.value = userOptions.forest.billboardDistM;
  world.bakedTrees.setTierDistances(
    userOptions.forest.fullTreeDistM,
    userOptions.forest.billboardDistM,
    userOptions.forest.farForestDistM,
  );
  outerLandscape.setTierDistances(
    userOptions.forest.billboardDistM,
    userOptions.forest.farForestDistM,
  );
  world.vegetation.setUndergrowthDensityScale(userOptions.forest.undergrowthDensity);

  // Graphics
  CONFIG.FOG_END_M = userOptions.graphics.viewDistanceM;
  CONFIG.FOG_START_M = Math.round(userOptions.graphics.viewDistanceM * FOG_START_RATIO);
  CONFIG.SHADOW_MODE = userOptions.graphics.shadows === 'off' ? 'OFF' : 'REAL';
  lightPool.configureShadowQuality(userOptions.graphics.shadows, isSoftwareGl);

  const resSize = resolveResolutionSize(
    userOptions.graphics.resolution,
    window.innerWidth,
    window.innerHeight,
  );
  CONFIG.INTERNAL_W = resSize.w;
  CONFIG.INTERNAL_H = resSize.h;
  lowRes.resize(resSize.w, resSize.h);
  sharedUniforms.uResolution.value.set(resSize.w, resSize.h);
  camera.aspect = lowRes.width / lowRes.height;
  camera.updateProjectionMatrix();

  outerLandscape.setVisible(userOptions.graphics.outsideLandscape);
  fpsReadout.classList.toggle('hidden', !userOptions.graphics.showFps || appScreen !== 'game');

  // PS1 filter
  CONFIG.ENABLE_PS1_FILTER = userOptions.ps1.enabled;
  CONFIG.DITHER_STRENGTH = userOptions.ps1.ditherStrength;
  CONFIG.QUANTIZE_BITS = Math.round(clamp(userOptions.ps1.colorDepthBits, 4, 8));
  CONFIG.ENABLE_VERTEX_SNAP = userOptions.ps1.enabled && userOptions.ps1.vertexSnap;
  CONFIG.ENABLE_AFFINE_WARP = userOptions.ps1.enabled && userOptions.ps1.affineWarp;
  sharedUniforms.uSnapEnabled.value = CONFIG.ENABLE_VERTEX_SNAP ? 1.0 : 0.0;
  sharedUniforms.uAffineEnabled.value = CONFIG.ENABLE_AFFINE_WARP ? 1.0 : 0.0;

  post.updateConfig(CONFIG);
  if (paused) needsPausedRender = true;
}

const mainMenu = new MainMenu(document.body, {
  onNewMap: () => showScreen('generator'),
  onLoadMap: () => {
    loadReturnTo = 'menu';
    mainMenu.hide();
    loadMapPanel.show();
  },
  onOptions: () => {
    optionsReturnTo = 'menu';
    mainMenu.hide();
    optionsPanel.show(userOptions);
  },
});

const pauseMenu = new PauseMenu(document.body, {
  onResume: () => resumeGame(),
  onOptions: () => {
    optionsReturnTo = 'pause';
    pauseMenu.hide();
    optionsPanel.show(userOptions, world.clock.getState().hour);
  },
  onSave: (nameOverride) => saveCurrentGame(nameOverride),
  onLoad: () => {
    loadReturnTo = 'pause';
    pauseMenu.hide();
    loadMapPanel.show();
  },
  onQuitToMaps: () => {
    unloadActiveWorld();
    showScreen('menu');
    loadReturnTo = 'menu';
    mainMenu.hide();
    loadMapPanel.show();
  },
  onQuitToGenerator: () => {
    unloadActiveWorld();
    showScreen('generator');
  },
  isDirty: () => isGameDirty(),
  getDefaultSaveName: () => getDefaultSaveName(),
  hasSavedId: () => currentMapMeta !== null,
});

const optionsPanel = new OptionsPanel(document.body, userOptions, {
  onApply: (next, meta) => applyOptions(next, meta),
  onBack: () => {
    optionsPanel.hide();
    if (optionsReturnTo === 'pause' && appScreen === 'game') {
      pauseMenu.show(currentMapMeta?.name ?? getDefaultSaveName());
    } else {
      mainMenu.show();
    }
  },
});

const loadMapPanel = new LoadMapPanel(
  document.body,
  {
    onLoadMap: (data, meta) => {
      loadMapPanel.hide();
      unloadActiveWorld();
      startGeneratedMap(data, meta);
    },
    onBack: () => {
      loadMapPanel.hide();
      if (loadReturnTo === 'pause' && appScreen === 'game') {
        pauseMenu.show(currentMapMeta?.name ?? getDefaultSaveName());
      } else {
        mainMenu.show();
      }
    },
  },
  CONFIG.CHUNK_ZOOM,
);

const mapGenerator = new MapGeneratorScreen(
  document.body,
  CONFIG.DEFAULT_LAT,
  CONFIG.DEFAULT_LON,
  CONFIG.CHUNK_ZOOM,
  {
    onStartGame: (data) => {
      unloadActiveWorld();
      startGeneratedMap(data, null);
    },
    onBack: () => {
      mapGenerator.releaseWorker();
      showScreen('menu');
    },
  },
);

function openPauseMenu(): void {
  if (appScreen !== 'game' || paused) return;
  paused = true;
  controls.enabled = false;
  controls.clearInputs();
  biomePanel.setOpen(false);
  releasePointerLockSilently();
  pauseMenu.show(currentMapMeta?.name ?? getDefaultSaveName());
}

function resumeGame(): void {
  if (appScreen !== 'game') return;
  paused = false;
  pauseMenu.hide();
  optionsPanel.hide();
  loadMapPanel.hide();
  biomePanel.setOpen(false);
  controls.enabled = true;
  prevMs = performance.now();
  controls.requestLock();
}

function unloadActiveWorld(): void {
  paused = false;
  needsPausedRender = false;
  pauseMenu.hide();
  biomePanel.setOpen(false);
  releasePointerLockSilently();
  controls.enabled = false;
  controls.clearInputs();
  resetPlayerWaterState();
  resetUnderwaterVisuals();
  world.setBakedMap(null);
  lightPool.setFarShadowSource(null);
  world.bakedTrees.setSnowConfig(false, 1800, 0);
  world.vegetation.setSnowConfig(false, 1800);
  sharedUniforms.uSnowEnabled.value = 0;
  sharedUniforms.uSnowLineM.value = 1800;
  sharedUniforms.uSnowSeed.value = 0;
  world.resetForOrigin();
  syncGladeUniforms([]);
  heightfieldWorld.clear();
  heightfieldWorld.setVisible(false);
  outerLandscape.clear();
  outerLandscape.setVisible(false);
  worldBorder.clear();
  mapGenerator.releaseWorker();
  currentMapData = null;
  currentMapMeta = null;
  savedSnapshot = null;
  delete document.body.dataset.mode;
}

function showScreen(next: AppScreen): void {
  appScreen = next;
  document.body.dataset.screen = next;

  optionsPanel.hide();
  loadMapPanel.hide();
  pauseMenu.hide();
  if (next !== 'game') {
    paused = false;
    biomePanel.setOpen(false);
  }
  fpsReadout.classList.toggle('hidden', !userOptions.graphics.showFps || next !== 'game');

  if (next === 'menu') {
    releasePointerLockSilently();
    controls.enabled = false;
    controls.clearInputs();
    resetUnderwaterVisuals();
    canvasRoot.classList.add('hidden');
    mapGenerator.hide();
    mainMenu.show();
  } else if (next === 'generator') {
    releasePointerLockSilently();
    controls.enabled = false;
    controls.clearInputs();
    resetUnderwaterVisuals();
    canvasRoot.classList.add('hidden');
    mainMenu.hide();
    mapGenerator.show();
  } else {
    mainMenu.hide();
    mapGenerator.hide();
    canvasRoot.classList.remove('hidden');
    paused = false;
    controls.enabled = true;
    handleResize();
    prevMs = performance.now();
  }
}

function startGeneratedMap(data: GeneratedMapData, meta: SavedMapMeta | null): void {
  currentMapData = data;
  currentMapMeta = meta;
  origin = createWorldOrigin(data.params.lat, data.params.lon, CONFIG.CHUNK_ZOOM);

  world.resetForOrigin();
  world.setTerrainMode(true);
  world.vegetation.setVisible(true);

  const forestField = heightfieldWorld.loadMap(data, CONFIG);
  heightfieldWorld.setVisible(true);
  outerLandscape.load(data.outerLandscape, computeMapTreeSeed(data.params.lat, data.params.lon));
  outerLandscape.setTierDistances(
    userOptions.forest.billboardDistM,
    userOptions.forest.farForestDistM,
  );
  outerLandscape.setVisible(userOptions.graphics.outsideLandscape);
  worldBorder.build(data, BORDER_PAD_M);
  world.setWaterSampleProvider(() => heightfieldWorld.getWaterSamples());
  const treeLineM = estimateTreeLineM(data.params.lat);
  const mapSeed = computeBiomeSeed(data.params.lat, data.params.lon);
  const snowCfg = resolveMapSnowConfig(data.params, data.params.lat, treeLineM);
  sharedUniforms.uSnowEnabled.value = snowCfg.enabled ? 1 : 0;
  sharedUniforms.uSnowLineM.value = snowCfg.baseSnowLineM;
  sharedUniforms.uSnowSeed.value = mapSeed;
  world.vegetation.setSnowConfig(snowCfg.enabled, snowCfg.baseSnowLineM);
  const eco = data.ecology;
  const hasEcoMask = !!(eco && eco.warpedBiomeMask.length === eco.size * eco.size);
  const gridN = data.gridSize;
  const hasBankMask = data.bankMask && data.bankMask.length === gridN * gridN;
  const hasBankWeight = data.bankWeight && data.bankWeight.length === gridN * gridN;

  world.vegetation.setWaterExclusion((wx, wz) => heightfieldWorld.getWaterSignedDistance(wx, wz), 5);
  world.vegetation.setChunkField('hf', -data.halfM, -data.halfM, data.sizeM, forestField);
  world.vegetation.setGroundContext(mapSeed, (wx, wz, out) => {
    const u = clamp((wx + data.halfM) / data.sizeM, 0, 1);
    const v = clamp((wz + data.halfM) / data.sizeM, 0, 1);
    if (hasEcoMask && eco) {
      const ex = clamp(Math.round(u * (eco.size - 1)), 0, eco.size - 1);
      const ez = clamp(Math.round(v * (eco.size - 1)), 0, eco.size - 1);
      out.biomeCode = eco.warpedBiomeMask[ez * eco.size + ex];
    } else {
      const gx = clamp(Math.round(u * (gridN - 1)), 0, gridN - 1);
      const gz = clamp(Math.round(v * (gridN - 1)), 0, gridN - 1);
      out.biomeCode = data.biomeMask[gz * gridN + gx];
    }
    const bx = clamp(Math.round(u * (gridN - 1)), 0, gridN - 1);
    const bz = clamp(Math.round(v * (gridN - 1)), 0, gridN - 1);
    const bi = bz * gridN + bx;
    out.bankCode = hasBankMask ? data.bankMask[bi] : 0;
    out.bankWeight = hasBankWeight ? data.bankWeight[bi] / 255 : 0;
    const wDist = heightfieldWorld.getWaterSignedDistance(wx, wz);
    out.waterDistM = wDist;
    const slope = computeTerrainSlopeDeg(wx, wz);
    out.slopeDeg = slope;
    const elev = sampler.heightAt(wx, wz) ?? data.minElev;
    const localTl = computeLocalTreeLineM(wx, wz, treeLineM, mapSeed);
    out.altRatio = clamp(elev / Math.max(80, localTl), 0, 1.5);
    const waterWet = wDist < 42 ? clamp(1 - wDist / 42, 0, 1) * 0.55 : 0;
    const slopeDry = clamp((slope - 14) / 36, 0, 0.35);
    out.moisture = clamp(0.42 + waterWet - slopeDry, 0, 1);
    if (snowCfg.enabled && elev > snowCfg.baseSnowLineM - 220) {
      const d = 12;
      const hL = sampler.heightAt(wx - d, wz) ?? elev;
      const hR = sampler.heightAt(wx + d, wz) ?? elev;
      const hU = sampler.heightAt(wx, wz - d) ?? elev;
      const hD = sampler.heightAt(wx, wz + d) ?? elev;
      const dz = (hD - hU) / (2 * d);
      const dx = (hR - hL) / (2 * d);
      const nLen = Math.hypot(-dx, 1, -dz) || 1;
      const northFacing = clamp(dz / nLen, -1, 1);
      const lap = (hL + hR + hU + hD) * 0.25 - elev;
      const ridgeCurv = clamp((-lap / d) * 6.5, -1, 1);
      const s = evaluateSnowAt({
        wx,
        wz,
        elevM: elev,
        slopeDeg: slope,
        ridgeCurv,
        northFacing,
        baseSnowLineM: snowCfg.baseSnowLineM,
        enabled: true,
        seed: mapSeed,
      });
      out.snowCoverage = s.coverage;
      out.snowDeep = s.deep;
    } else {
      out.snowCoverage = 0;
      out.snowDeep = 0;
    }
  });

  if (data.sunnyGlades !== undefined) {
    syncGladeUniforms(data.sunnyGlades);
  } else {
    const organicGlades = findSunnyGladeSites({
      halfM: data.halfM,
      seedLat: data.params.lat,
      seedLon: data.params.lon,
      treeLineM,
      getHeight: (x, z) => sampler.heightAt(x, z),
      getWaterDistM: (x, z) => heightfieldWorld.getWaterSignedDistance(x, z),
      getSlopeDeg: computeTerrainSlopeDeg,
      isForestOrGrass: (x, z) => {
        const gx = clamp(Math.round(((x + data.halfM) / data.sizeM) * (data.gridSize - 1)), 0, data.gridSize - 1);
        const gz = clamp(Math.round(((z + data.halfM) / data.sizeM) * (data.gridSize - 1)), 0, data.gridSize - 1);
        const eco = data.ecology;
        if (eco && eco.warpedBiomeMask.length === eco.size * eco.size) {
          const ex = clamp(Math.round(((x + data.halfM) / data.sizeM) * (eco.size - 1)), 0, eco.size - 1);
          const ez = clamp(Math.round(((z + data.halfM) / data.sizeM) * (eco.size - 1)), 0, eco.size - 1);
          const b = eco.warpedBiomeMask[ez * eco.size + ex];
          return b === BIOME_FOREST || b === BIOME_GRASS;
        }
        const b = data.biomeMask[gz * data.gridSize + gx];
        return b === BIOME_FOREST || b === BIOME_GRASS;
      },
      maxSites: 2,
      ensureOneFallback: false,
    });
    syncGladeUniforms(organicGlades);
  }

  world.setBakedMap(
    data.bakedTrees ?? null,
    data.removedTreeIds ?? [],
    data.halfM,
    userOptions.forest.farForestDistM,
  );
  world.bakedTrees.setSnowConfig(snowCfg.enabled, snowCfg.baseSnowLineM, mapSeed);
  world.bakedTrees.setTierDistances(
    userOptions.forest.fullTreeDistM,
    userOptions.forest.billboardDistM,
    userOptions.forest.farForestDistM,
  );
  world.vegetation.setUndergrowthDensityScale(userOptions.forest.undergrowthDensity);
  const farCanopySize = 256;
  const canopyGrid = buildCanopyHeightGrid(
    data.sizeM,
    data.halfM,
    farCanopySize,
    data.bakedTrees,
    forestField,
  );
  lightPool.setFarShadowSource({
    sizeM: data.sizeM,
    halfM: data.halfM,
    gridSize: data.gridSize,
    heights: data.heights,
    canopyGrid,
    canopyGridSize: farCanopySize,
  });

  // Restore saved player state when present, otherwise use safe spawn
  resetPlayerWaterState();
  resetUnderwaterVisuals();
  if (data.playerState) {
    const ps = data.playerState;
    player.x = ps.x;
    player.y = ps.y;
    player.z = ps.z;
    player.vy = 0;
    player.grounded = false;
    player.waitingForTerrain = false;
    controls.yaw = ps.yaw;
    controls.pitch = ps.pitch;
    controls.flyMode = ps.flyMode;
    world.clock.setTime(ps.timeHour);
    const parsedDate = new Date(ps.timeDateIso);
    if (!Number.isNaN(parsedDate.getTime())) world.clock.setDate(parsedDate);
  } else {
    const spawn = heightfieldWorld.getSafeSpawnPoint();
    const groundY = sampler.heightAt(spawn.x, spawn.z) ?? spawn.y ?? data.minElev;
    player.x = spawn.x;
    player.z = spawn.z;
    player.y = groundY + CONFIG.PLAYER_EYE_HEIGHT_M + 0.35;
    player.vy = 0;
    player.grounded = false;
    player.waitingForTerrain = false;
    controls.yaw = 0.25;
    controls.pitch = -0.06;
    controls.flyMode = false;
    world.clock.setTime(userOptions.picture.timeHour);
  }

  world.bakedTrees.warmAround(player.x, player.z);
  outerLandscape.warmAround(player.x, player.z);
  // Loaded maps start clean; unsaved newly generated maps prompt before leaving
  savedSnapshot = meta ? captureSnapshot() : null;

  document.body.dataset.mode = 'generated';
  showScreen('game');
}

// Approved hotkeys only: F (fly in controls), Esc (pause), plus hidden B (biomes)
controls.onToggle('pause', () => {
  if (appScreen !== 'game') return;
  if (optionsPanel.isOpen() || loadMapPanel.isOpen() || biomePanel.isOpen() || pauseMenu.isOpen()) return;
  openPauseMenu();
});

controls.onToggle('biomes', () => {
  if (appScreen !== 'game' || paused || optionsPanel.isOpen() || loadMapPanel.isOpen()) return;
  biomePanel.toggle();
});

function handleResize(): void {
  renderer.setSize(Math.max(1, window.innerWidth), Math.max(1, window.innerHeight), true);
  if (userOptions.graphics.resolution === 'native') {
    const resSize = resolveResolutionSize('native', window.innerWidth, window.innerHeight);
    CONFIG.INTERNAL_W = resSize.w;
    CONFIG.INTERNAL_H = resSize.h;
    lowRes.resize(resSize.w, resSize.h);
    sharedUniforms.uResolution.value.set(resSize.w, resSize.h);
    post.updateConfig(CONFIG);
  }
  camera.aspect = lowRes.width / lowRes.height;
  camera.updateProjectionMatrix();
  if (paused) needsPausedRender = true;
}
window.addEventListener('resize', handleResize);
handleResize();

applyOptions(userOptions);
showScreen('menu');

let rafId = 0;
let disposed = false;
let prevMs = performance.now();
let elapsed = 0;
let fpsAccum = 0;
let smoothedFps = 60;

function afterDraw(cb: () => void): void {
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const sync = gl.fenceSync?.(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  gl.flush();
  const poll = () => {
    if (disposed) return;
    if (sync && gl.getSyncParameter(sync, gl.SYNC_STATUS) === gl.UNSIGNALED) {
      rafId = window.setTimeout(poll, 5);
    } else {
      if (sync) gl.deleteSync(sync);
      rafId = window.setTimeout(cb, 80);
    }
  };
  rafId = window.setTimeout(poll, 5);
}

const _forestFogTint = new THREE.Color(0x1f2d21);
const _gladeFogColor = new THREE.Color(0xf5d694);
const _gladeHemiSky = new THREE.Color(0xbfd9ff);
const _gladeHemiGround = new THREE.Color(0x9ea846);
const _gladeSunColor = new THREE.Color(0xffe49c);
const _uwFogColor = new THREE.Color(CONFIG.UNDERWATER_FOG_COLOR);
const _uwDeepColor = new THREE.Color(0x061b24);
const _uwNightColor = new THREE.Color(0x02080e);
const _waterQuery = (wx: number, wz: number) => heightfieldWorld.getWaterAt(wx, wz);
const _forestEnv: ForestCollisionEnv = {
  collectTrunks: (px, pz, rad, out) => {
    world.collectNearbyTrunks(px, pz, rad, out);
  },
  shrubDensityAt: (px, pz) => world.vegetation.sampleForestAt(px, pz)?.shrubDensity ?? 0,
};

function renderWorldFrame(dtSim: number): void {
  _playerVec.set(
    player.x,
    player.y - (player.crouchOffset ?? 0) + (player.bobOffsetY ?? 0),
    player.z,
  );
  camera.position.copy(_playerVec);
  camera.rotation.y = controls.yaw;
  camera.rotation.x = controls.pitch;

  // Waterline transition with ±3 cm hysteresis so bobbing at the surface never flickers
  const wasCamUnderwater = camUnderwater;
  const camWater = heightfieldWorld.getWaterAt(_playerVec.x, _playerVec.z);
  if (camUnderwater) {
    if (!camWater || _playerVec.y > camWater.surfaceY + 0.03) {
      camUnderwater = false;
    } else {
      camWaterSurfaceY = camWater.surfaceY;
    }
  } else if (camWater && _playerVec.y < camWater.surfaceY - 0.03) {
    camUnderwater = true;
    camWaterSurfaceY = camWater.surfaceY;
  }

  const baseElevM = heightfieldWorld.loadedMap?.minElev ?? 0;
  const groundAtPlayer = sampler.heightAt(player.x, player.z);
  const altAboveGround = Math.max(0, _playerVec.y - (groundAtPlayer ?? baseElevM));
  const nearFar = resolveCloudCameraNearFar(altAboveGround);
  if (Math.abs(nearFar.near - lastCamNear) > 0.05) {
    camera.near = nearFar.near;
    camera.far = nearFar.far;
    camera.updateProjectionMatrix();
    lastCamNear = nearFar.near;
  }

  sharedUniforms.uCameraPos.value.copy(_playerVec);
  const activeLat = heightfieldWorld.loadedMap?.params.lat ?? origin.lat;
  sharedUniforms.uTreeLineM.value = estimateTreeLineM(activeLat);
  sharedUniforms.uBaseElevation.value = baseElevM;
  sharedUniforms.uForestMidRadiusM.value = userOptions.forest.billboardDistM;

  const wf = world.updateFrame(dtSim, elapsed, camera, _playerVec, origin, true, baseElevM);
  const pal = wf.palette;
  heightfieldWorld.setWaterLighting(pal.horizon, wf.celestial.nightFactor);
  const fogScale = Math.max(0.25, CONFIG.FOG_DENSITY);
  lastGoldenHourFactor = wf.goldenHourFactor;
  lastSunElevDeg = wf.celestial.sunElevationDeg;
  lastActiveGladeId = wf.activeGladeId;
  sharedUniforms.uGladeGolden.value = wf.goldenHourFactor;

  const canopyHeightFade =
    groundAtPlayer !== null ? clamp(1 - (player.y - groundAtPlayer - 10) / 22, 0, 1) : 0;
  const canopyDim = CONFIG.ENABLE_DENSE_FOREST
    ? clamp((wf.forestCover - 0.30) / 0.60, 0, 1) * canopyHeightFade
    : 0;

  fog.color.setHex(pal.horizon).lerp(_forestFogTint, canopyDim * 0.42 * (1 - wf.celestial.nightFactor * 0.6));
  const baseFogNear = CONFIG.FOG_START_M / fogScale;
  const baseFogFar = CONFIG.FOG_END_M / fogScale;
  fog.near = baseFogNear * (1 - canopyDim * 0.72);
  fog.far = baseFogFar * (1 - canopyDim * 0.48);
  hemi.color.setHex(pal.ambientSky);
  hemi.groundColor.setHex(pal.ambientGround);
  hemi.intensity = pal.ambientIntensity * userOptions.picture.ambient * (1 - canopyDim * 0.24);
  sun.color.setHex(pal.lightColor);
  sun.intensity = pal.lightIntensity * userOptions.picture.sun * (1 - canopyDim * 0.38);

  if (!camUnderwater && wf.gladeAura > 0.005) {
    const ga = wf.gladeAura;
    fog.color.lerp(_gladeFogColor, ga * 0.48);
    fog.near = lerp(fog.near, Math.max(fog.near, 110), ga * 0.45);
    fog.far = lerp(fog.far, Math.max(fog.far, 580), ga * 0.28);
    hemi.color.lerp(_gladeHemiSky, ga * 0.42);
    hemi.groundColor.lerp(_gladeHemiGround, ga * 0.55);
    hemi.intensity *= 1 + ga * 0.28;
    sun.color.lerp(_gladeSunColor, ga * 0.48);
    sun.intensity *= 1 + ga * 0.24;
    post.setGladeAura(ga);
  } else {
    post.setGladeAura(0);
  }
  (scene.background as THREE.Color).copy(fog.color);

  if (camUnderwater) {
    const camDepth = Math.max(0, camWaterSurfaceY - _playerVec.y);
    const depthT = clamp(camDepth / Math.max(1, CONFIG.UNDERWATER_ABSORPTION_DEPTH_M), 0, 1);
    _uwFogColor
      .setHex(CONFIG.UNDERWATER_FOG_COLOR)
      .lerp(_uwDeepColor, depthT * 0.78)
      .lerp(_uwNightColor, wf.celestial.nightFactor * 0.75);
    fog.color.copy(_uwFogColor);
    fog.near = CONFIG.UNDERWATER_FOG_NEAR_M * (1 - depthT * 0.42);
    fog.far = Math.max(8, CONFIG.UNDERWATER_FOG_FAR_M * (1 - depthT * 0.40 - wf.celestial.nightFactor * 0.26));
    (scene.background as THREE.Color).copy(_uwFogColor);
    hemi.intensity *= 0.85 - depthT * 0.28;
    sun.intensity *= 0.78 - depthT * 0.35;

    sharedUniforms.uUnderwater.value = 1.0;
    sharedUniforms.uWaterSurfaceY.value = camWaterSurfaceY;
    sharedUniforms.uUnderwaterTime.value = elapsed;
    sharedUniforms.uUnderwaterNight.value = wf.celestial.nightFactor;
    post.setUnderwater(1.0, camDepth, wf.celestial.nightFactor, CONFIG);
    audio.setUnderwater(true, camDepth);

    if (!wasCamUnderwater && dtSim > 0) {
      underwaterFx.spawnBubbles(_playerVec.x, _playerVec.y - 0.15, _playerVec.z, 18, 0.55);
    }
    if (dtSim > 0) {
      underwaterFx.update(
        dtSim,
        elapsed,
        true,
        _playerVec,
        camWaterSurfaceY,
        player.moveSpeed ?? 0,
        wf.celestial.nightFactor,
      );
    }
  } else {
    if (wasCamUnderwater && dtSim > 0) {
      audio.playSurfaceGasp();
      resetUnderwaterVisuals();
    } else {
      sharedUniforms.uUnderwater.value = 0;
      post.setUnderwater(0, 0, 0, CONFIG);
      if (dtSim > 0) underwaterFx.update(dtSim, elapsed, false, _playerVec, 0, 0, 0);
    }
  }

  sharedUniforms.uFogColor.value.copy(fog.color);
  sharedUniforms.uFogStart.value = fog.near;
  sharedUniforms.uFogEnd.value = fog.far;
  const hiddenDuringMidPass = [
    ...world.getHiddenDuringMidShadowPass(),
    heightfieldWorld.getWaterGroup(),
    outerLandscape.getRootObject(),
  ];
  const activeShadow = lightPool.update(
    camera,
    _playerVec,
    groundAtPlayer ?? 0,
    wf.celestial,
    wf.weather.cloudCoverage,
    userOptions.picture.sun,
    dtSim,
    { scene, hiddenDuringMidPass },
  );
  if (activeShadow.source === 'moon') {
    const cloudScale = Math.max(0.2, 1 - wf.weather.cloudCoverage * 0.65);
    const moonPower = clamp(activeShadow.moonIllum * cloudScale, 0, 1);
    sun.color.lerp(_moonLightColor, 0.85);
    sun.intensity = Math.max(sun.intensity, (0.28 + moonPower * 0.34) * userOptions.picture.sun);
  }
  if (activeShadow.source !== 'none') {
    _activeShadowDir.set(activeShadow.dirX, activeShadow.dirY, activeShadow.dirZ).normalize();
    world.bakedTrees.setLightingState(_activeShadowDir, wf.celestial.nightFactor);
    outerLandscape.setLightingState(_activeShadowDir, wf.celestial.nightFactor);
  } else {
    outerLandscape.setLightingState(world.sky.getSunDirection(), wf.celestial.nightFactor);
  }
  outerLandscape.update(dtSim, camera, _playerVec);
  worldBorder.update(_playerVec, elapsed);

  sharedUniforms.uCloudShadowOffset.value.copy(world.sky.getCloudShadowOffset());
  sharedUniforms.uCloudCoverage.value = wf.weather.cloudCoverage;
  sharedUniforms.uCloudShadowsOn.value = CONFIG.ENABLE_CLOUDS && CONFIG.ENABLE_CLOUD_SHADOWS ? 1.0 : 0.0;

  if (dtSim > 0) {
    audio.update(dtSim, wf.weather.windSpeed, wf.celestial.nightFactor, wf.waterDistM, wf.gladeAura);
    if (player.splashEvent && player.splashEvent > 0) {
      audio.playSplash(player.splashEvent);
      if (camUnderwater || player.swimming) {
        underwaterFx.spawnBubbles(
          _playerVec.x,
          _playerVec.y - 0.25,
          _playerVec.z,
          Math.round(10 + player.splashEvent * 18),
          0.65,
        );
      }
    }
    if (player.strokeEvent) {
      audio.playSwimStroke();
      if (camUnderwater) {
        underwaterFx.spawnBubbles(_playerVec.x, _playerVec.y - 0.25, _playerVec.z, 6, 0.35);
      }
    }
    if (player.stepEvent) {
      const surf: FootstepSurface = player.wading ? 'splash' : player.slopeDeg > 28 ? 'rock' : 'grass';
      audio.playFootstep(surf, controls.input.run);
    }
  }

  post.setTime(elapsed);
  post.setFrameExposure(pal.exposure * CONFIG.EXPOSURE_LIFT);
  renderer.setRenderTarget(lowRes.target);
  renderer.clear();
  renderer.render(scene, camera);
  post.render(renderer, renderer.domElement.width, renderer.domElement.height);
}

function tick(): void {
  if (disposed) return;

  if (appScreen !== 'game') {
    prevMs = performance.now();
    rafId = window.setTimeout(tick, 120);
    return;
  }

  if (paused) {
    prevMs = performance.now();
    if (needsPausedRender) {
      needsPausedRender = false;
      renderWorldFrame(0);
    }
    rafId = window.setTimeout(tick, 80);
    return;
  }

  const now = performance.now();
  const rawFrameMs = Math.max(0.01, now - prevMs);
  const dt = Math.min(0.1, Math.max(0.001, rawFrameMs / 1000));
  prevMs = now;
  elapsed += dt;
  smoothedFps = smoothedFps * 0.9 + (1 / dt) * 0.1;

  const loadedForBounds = heightfieldWorld.loadedMap;
  const worldBounds = loadedForBounds ? { halfM: loadedForBounds.halfM, padM: BORDER_PAD_M } : undefined;
  stepPlayer(player, controls, sampler, CONFIG, dt, undefined, _forestEnv, _waterQuery, worldBounds);
  heightfieldWorld.update(player.x, player.z, dt);

  renderWorldFrame(dt);

  fpsAccum += dt;
  if (fpsAccum >= 0.25) {
    fpsAccum = 0;
    if (userOptions.graphics.showFps) {
      fpsReadout.textContent = `${Math.round(smoothedFps)} FPS`;
    }
    if (biomePanel.isOpen()) refreshBiomePanelDistances();
  }

  if (isSoftwareGl) afterDraw(tick);
  else rafId = requestAnimationFrame(tick);
}

if (isSoftwareGl) afterDraw(tick);
else rafId = requestAnimationFrame(tick);

window.addEventListener('beforeunload', () => {
  disposed = true;
  cancelAnimationFrame(rafId);
  clearTimeout(rafId);
  window.removeEventListener('resize', handleResize);
  window.removeEventListener('pointerdown', unlockAudio);
  window.removeEventListener('keydown', unlockAudio);
  unloadActiveWorld();
  mainMenu.dispose();
  pauseMenu.dispose();
  optionsPanel.dispose();
  loadMapPanel.dispose();
  mapGenerator.dispose();
  biomePanel.dispose();
  controls.dispose();
  world.dispose();
  lightPool.dispose();
  heightfieldWorld.dispose();
  outerLandscape.dispose();
  worldBorder.dispose();
  underwaterFx.dispose();
  audio.dispose();
  tex.dispose();
  lowRes.dispose();
  post.dispose();
  renderer.dispose();
});
