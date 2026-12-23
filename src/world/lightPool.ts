/**
 * Unified 3-tier PSX shadow pool:
 * - Near (0-80 m): Texel-snapped BasicShadowMap on `sunLight` (sharp hard cutouts, wind sway).
 * - Mid (80-300 m): Throttled orthographic DepthTexture render target (zero draw calls on reuse frames).
 * - Far (300 m-2 km): Incremental row-sliced terrain + forest shadow mask DataTexture.
 *
 * Handles seamless Sun <-> Moon cross-fades, flying ground-focus tracking, slope bias to prevent
 * acne/stripes, and Auto quality scaling that never drops below 1 km while shadows are enabled.
 */

import * as THREE from 'three';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import type { CelestialState } from './celestial';
import {
  FarShadowMaskUpdater,
  type FarShadowSourceData,
} from './farShadowMask';
import {
  computeActiveShadowLight,
  computeShadowFocusPoint,
  resolveShadowConfig,
  type ActiveShadowLight,
  type ShadowLevelConfig,
  type ShadowQualityOption,
} from './shadowSystem';

const _fwd = new THREE.Vector3();
const _right = new THREE.Vector3();
const _up = new THREE.Vector3();
const _worldUp = new THREE.Vector3(0, 1, 0);
const _fallbackUp = new THREE.Vector3(0, 0, 1);
const _biasMatrix = new THREE.Matrix4().set(
  0.5, 0, 0, 0.5,
  0, 0.5, 0, 0.5,
  0, 0, 0.5, 0.5,
  0, 0, 0, 1,
);

function snapInLightSpace(
  focusX: number,
  focusY: number,
  focusZ: number,
  dirX: number,
  dirY: number,
  dirZ: number,
  radiusM: number,
  mapSize: number,
): { x: number; y: number; z: number; texelM: number } {
  const texelM = (radiusM * 2) / Math.max(1, mapSize);
  _fwd.set(dirX, dirY, dirZ).normalize();
  const upRef = Math.abs(_fwd.y) > 0.96 ? _fallbackUp : _worldUp;
  _right.crossVectors(upRef, _fwd).normalize();
  _up.crossVectors(_fwd, _right).normalize();

  const u = focusX * _right.x + focusY * _right.y + focusZ * _right.z;
  const v = focusX * _up.x + focusY * _up.y + focusZ * _up.z;
  const w = focusX * _fwd.x + focusY * _fwd.y + focusZ * _fwd.z;
  const su = Math.round(u / texelM) * texelM;
  const sv = Math.round(v / texelM) * texelM;

  return {
    x: _right.x * su + _up.x * sv + _fwd.x * w,
    y: _right.y * su + _up.y * sv + _fwd.y * w,
    z: _right.z * su + _up.z * sv + _fwd.z * w,
    texelM,
  };
}

export interface ShadowSceneHooks {
  scene: THREE.Scene;
  /** Objects hidden during Mid depth capture (sky, clouds, water, particles, birds, outer rings). */
  hiddenDuringMidPass?: THREE.Object3D[];
}

export class LightPool {
  private readonly sunLight: THREE.DirectionalLight;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly shared: PsxSharedUniforms | null;

  private option: ShadowQualityOption = 'medium';
  private autoTier: 0 | 1 | 2 = 1;
  private levelCfg: ShadowLevelConfig = resolveShadowConfig('medium', 1);
  private softwareGl = false;

  // Near shadow state (Three.js sunLight BasicShadowMap)
  private nearLastX = Infinity;
  private nearLastY = Infinity;
  private nearLastZ = Infinity;
  private nearLastDir = new THREE.Vector3(0, -1, 0);
  private nearRebakeCount = 0;

  // Mid shadow state (lightweight DepthTexture orthographic target)
  private midTarget: THREE.WebGLRenderTarget | null = null;
  private midCam: THREE.OrthographicCamera;
  private midLastX = Infinity;
  private midLastZ = Infinity;
  private midLastDir = new THREE.Vector3(0, -1, 0);
  private midMapSize = 0;
  private midRebakeCount = 0;
  private readonly midDepthMatrix = new THREE.Matrix4();
  private readonly dummyShadowTex: THREE.DataTexture;

  // Far shadow state (gradual time-sliced heightfield + forest mask)
  private readonly farUpdater = new FarShadowMaskUpdater(256);
  private farTex: THREE.DataTexture | null = null;
  private farTexRgba: Uint8Array | null = null;
  private farTexSize = 0;

  private lastActiveLight: ActiveShadowLight = {
    source: 'sun',
    dirX: 0.4,
    dirY: 0.7,
    dirZ: 0.3,
    strength: 0.5,
    tintR: 0.22,
    tintG: 0.27,
    tintB: 0.36,
    moonIllum: 0.5,
    sunShare: 1,
  };

  // Auto quality FPS tracker (stays >= 1 km while shadows are on)
  private autoAccumTime = 0;
  private autoAccumFrames = 0;
  private autoBelowSec = 0;
  private autoAboveSec = 0;

  constructor(
    renderer: THREE.WebGLRenderer,
    sunLight: THREE.DirectionalLight,
    shared: PsxSharedUniforms | null = null,
  ) {
    this.renderer = renderer;
    this.sunLight = sunLight;
    this.shared = shared;

    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.type = THREE.BasicShadowMap;

    sunLight.shadow.mapSize.set(this.levelCfg.nearMapSize, this.levelCfg.nearMapSize);
    sunLight.shadow.camera.near = 10;
    sunLight.shadow.camera.far = 1100;
    sunLight.shadow.camera.left = -this.levelCfg.nearRadiusM;
    sunLight.shadow.camera.right = this.levelCfg.nearRadiusM;
    sunLight.shadow.camera.top = this.levelCfg.nearRadiusM;
    sunLight.shadow.camera.bottom = -this.levelCfg.nearRadiusM;
    sunLight.shadow.bias = -0.0005;
    sunLight.shadow.normalBias = 0.22;

    this.midCam = new THREE.OrthographicCamera(
      -this.levelCfg.midRadiusM,
      this.levelCfg.midRadiusM,
      this.levelCfg.midRadiusM,
      -this.levelCfg.midRadiusM,
      10,
      1450,
    );
    this.midCam.up.set(0, 1, 0);

    const dummyData = new Uint8Array([255, 255, 255, 255]);
    this.dummyShadowTex = new THREE.DataTexture(dummyData, 1, 1, THREE.RGBAFormat);
    this.dummyShadowTex.needsUpdate = true;
    if (this.shared) {
      this.shared.uMidShadowMap.value = this.dummyShadowTex;
      this.shared.uFarShadowMap.value = this.dummyShadowTex;
    }
  }

  private ensureMidTarget(size: 512 | 1024): void {
    if (this.midTarget && this.midMapSize === size) return;
    this.midTarget?.dispose();
    const depthTexture = new THREE.DepthTexture(size, size);
    depthTexture.type = THREE.UnsignedIntType;
    depthTexture.minFilter = THREE.NearestFilter;
    depthTexture.magFilter = THREE.NearestFilter;
    depthTexture.generateMipmaps = false;

    this.midTarget = new THREE.WebGLRenderTarget(size, size, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      stencilBuffer: false,
      depthTexture,
    });
    this.midMapSize = size;
    this.midLastX = Infinity;
    if (this.shared) {
      this.shared.uMidShadowMap.value = this.midTarget.depthTexture;
      this.shared.uHasMidShadow.value = 0;
    }
  }

  private ensureFarTexture(size: number): void {
    if (this.farTex && this.farTexSize === size) return;
    this.farTex?.dispose();
    this.farTexRgba = new Uint8Array(size * size * 4);
    this.farTexRgba.fill(255);
    const tex = new THREE.DataTexture(this.farTexRgba, size, size, THREE.RGBAFormat);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.flipY = false;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    this.farTex = tex;
    this.farTexSize = size;
    this.farUpdater.setResolution(size);
    if (this.shared) {
      this.shared.uFarShadowMap.value = tex;
    }
  }

  private uploadFarTexture(): void {
    if (!this.farTex || !this.farTexRgba) return;
    const src = this.farUpdater.pixels;
    const count = src.length;
    for (let i = 0; i < count; i++) {
      const v = src[i];
      const o = i * 4;
      this.farTexRgba[o] = v;
      this.farTexRgba[o + 1] = v;
      this.farTexRgba[o + 2] = v;
      this.farTexRgba[o + 3] = 255;
    }
    this.farTex.needsUpdate = true;
    if (this.shared) {
      this.shared.uHasFarShadow.value = this.farUpdater.ready ? 1 : 0;
      this.shared.uFarShadowWorldSize.value = this.farUpdater.worldSizeM;
      this.shared.uFarShadowHalfSize.value = this.farUpdater.halfSizeM;
    }
  }

  setFarShadowSource(src: FarShadowSourceData | null): void {
    this.farUpdater.setSource(src);
    if (this.shared) {
      this.shared.uHasFarShadow.value = 0;
      if (src) {
        this.shared.uFarShadowWorldSize.value = src.sizeM;
        this.shared.uFarShadowHalfSize.value = src.halfM;
      }
    }
    this.nearLastX = Infinity;
    this.midLastX = Infinity;
  }

  configureShadowQuality(option: ShadowQualityOption, isSoftwareGl: boolean): void {
    this.softwareGl = isSoftwareGl;
    const optionChanged = this.option !== option;
    this.option = option;
    if (option === 'auto' && optionChanged) {
      this.autoTier = 1;
      this.autoBelowSec = 0;
      this.autoAboveSec = 0;
    }
    this.applyLevelConfig(resolveShadowConfig(option, this.autoTier));
  }

  private applyLevelConfig(cfg: ShadowLevelConfig): void {
    this.levelCfg = cfg;
    const enableReal = cfg.enabled && !this.softwareGl;

    if (this.sunLight.shadow.mapSize.x !== cfg.nearMapSize) {
      this.sunLight.shadow.map?.dispose();
      this.sunLight.shadow.map = null;
      this.sunLight.shadow.mapSize.set(cfg.nearMapSize, cfg.nearMapSize);
    }

    const cam = this.sunLight.shadow.camera;
    cam.left = -cfg.nearRadiusM;
    cam.right = cfg.nearRadiusM;
    cam.top = cfg.nearRadiusM;
    cam.bottom = -cfg.nearRadiusM;
    cam.near = 10;
    cam.far = 1100;
    cam.updateProjectionMatrix();

    this.midCam.left = -cfg.midRadiusM;
    this.midCam.right = cfg.midRadiusM;
    this.midCam.top = cfg.midRadiusM;
    this.midCam.bottom = -cfg.midRadiusM;
    this.midCam.updateProjectionMatrix();

    this.renderer.shadowMap.enabled = enableReal;
    this.sunLight.castShadow = enableReal;

    if (enableReal) {
      this.ensureMidTarget(cfg.midMapSize);
      this.ensureFarTexture(cfg.farMaskSize);
      this.nearLastX = Infinity;
      this.midLastX = Infinity;
      this.renderer.shadowMap.needsUpdate = true;
    } else if (this.shared) {
      this.shared.uHasMidShadow.value = 0;
      this.shared.uHasFarShadow.value = 0;
      this.shared.uShadowEnabled.value = cfg.enabled ? 1 : 0;
    }

    if (this.shared) {
      this.shared.uShadowEnabled.value = cfg.enabled ? 1 : 0;
      this.shared.uShadowMaxRadius.value = cfg.maxRadiusM;
    }
  }

  /** Optionally adjusts Auto tier (0=High, 1=Medium, 2=Low) — never turns shadows off or below 1 km. */
  sampleAutoQuality(dtSeconds: number): void {
    if (this.option !== 'auto' || dtSeconds <= 0 || dtSeconds > 0.5) return;
    this.autoAccumTime += dtSeconds;
    this.autoAccumFrames += 1;
    if (this.autoAccumTime < 0.5) return;

    const fps = this.autoAccumFrames / this.autoAccumTime;
    this.autoAccumTime = 0;
    this.autoAccumFrames = 0;

    if (fps < 42) {
      this.autoBelowSec += 0.5;
      this.autoAboveSec = 0;
      if (this.autoBelowSec >= 2.5 && this.autoTier < 2) {
        this.autoTier = (this.autoTier + 1) as 0 | 1 | 2;
        this.autoBelowSec = 0;
        this.applyLevelConfig(resolveShadowConfig('auto', this.autoTier));
      }
    } else if (fps > 56) {
      this.autoAboveSec += 0.5;
      this.autoBelowSec = 0;
      if (this.autoAboveSec >= 6.0 && this.autoTier > 0) {
        this.autoTier = (this.autoTier - 1) as 0 | 1 | 2;
        this.autoAboveSec = 0;
        this.applyLevelConfig(resolveShadowConfig('auto', this.autoTier));
      }
    } else {
      this.autoBelowSec = Math.max(0, this.autoBelowSec - 0.25);
      this.autoAboveSec = Math.max(0, this.autoAboveSec - 0.25);
    }
  }

  getActiveShadowLight(): ActiveShadowLight {
    return this.lastActiveLight;
  }

  getLevelConfig(): ShadowLevelConfig {
    return this.levelCfg;
  }

  isRealShadowsEnabled(): boolean {
    return this.levelCfg.enabled && !this.softwareGl;
  }

  getShadowInfo(): string {
    if (!this.levelCfg.enabled) return 'OFF';
    const km = (this.levelCfg.maxRadiusM / 1000).toFixed(1);
    const src = this.lastActiveLight.source === 'moon' ? 'moon' : this.lastActiveLight.source === 'sun' ? 'sun' : 'twilight';
    return `${this.option.toUpperCase()} ${km}km ${this.levelCfg.nearMapSize} (${src} #${this.nearRebakeCount}/${this.midRebakeCount})`;
  }

  update(
    camera: THREE.Camera,
    camPos: THREE.Vector3,
    groundY: number,
    cel: CelestialState,
    cloudCoverage: number,
    sunIntensityScale: number,
    dtSeconds: number,
    sceneHooks?: ShadowSceneHooks,
  ): ActiveShadowLight {
    this.sampleAutoQuality(dtSeconds);

    const active = computeActiveShadowLight(cel, cloudCoverage, sunIntensityScale);
    this.lastActiveLight = active;

    // Update shared uniforms first so terrain/water/outer landscape match sun/moon every frame
    if (this.shared) {
      this.shared.uShadowEnabled.value = this.levelCfg.enabled ? 1 : 0;
      this.shared.uShadowStrength.value = this.levelCfg.enabled ? active.strength : 0;
      this.shared.uShadowMaxRadius.value = this.levelCfg.maxRadiusM;
      this.shared.uShadowTint.value.setRGB(active.tintR, active.tintG, active.tintB);
      this.shared.uShadowLightDir.value.set(active.dirX, active.dirY, active.dirZ);
      this.shared.uShadowCamPos.value.copy(camPos);
    }

    const useLight = active.source !== 'none';
    const dx = useLight ? active.dirX : 0.4;
    const dy = useLight ? active.dirY : 0.8;
    const dz = useLight ? active.dirZ : 0.3;

    // Lead focus point on ground ahead of camera so flying keeps crisp shadows below
    camera.getWorldDirection(_fwd);
    const focus = computeShadowFocusPoint(
      camPos.x,
      camPos.y,
      camPos.z,
      _fwd.x,
      _fwd.z,
      groundY,
      this.levelCfg.nearRadiusM,
    );

    if (!this.levelCfg.enabled || !useLight) {
      this.sunLight.castShadow = false;
      this.sunLight.target.position.set(focus.x, focus.y, focus.z);
      this.sunLight.target.updateMatrixWorld();
      this.sunLight.position.set(focus.x + dx * 480, focus.y + dy * 480, focus.z + dz * 480);
      return active;
    }

    // 1. Far shadow mask (gradual row-sliced update — zero FPS spikes!)
    if (!this.softwareGl) {
      this.ensureFarTexture(this.levelCfg.farMaskSize);
      const swapped = this.farUpdater.step(
        dx,
        dy,
        dz,
        this.levelCfg.farRowsPerFrame,
        this.levelCfg.farLightAngleDeg,
      );
      if (swapped) {
        this.uploadFarTexture();
      } else if (this.shared && this.farUpdater.ready) {
        this.shared.uHasFarShadow.value = 1;
      }
    }

    if (this.softwareGl) {
      this.sunLight.castShadow = false;
      this.sunLight.target.position.set(focus.x, focus.y, focus.z);
      this.sunLight.target.updateMatrixWorld();
      this.sunLight.position.set(focus.x + dx * 480, focus.y + dy * 480, focus.z + dz * 480);
      return active;
    }

    // 2. Near shadow map (0-80 m, sharp BasicShadowMap locked to light-space texel lattice)
    this.sunLight.castShadow = true;
    const nearMoved = Math.hypot(focus.x - this.nearLastX, focus.z - this.nearLastZ) + Math.abs(focus.y - this.nearLastY) * 0.5;
    const nearDot = Math.max(-1, Math.min(1, dx * this.nearLastDir.x + dy * this.nearLastDir.y + dz * this.nearLastDir.z));
    const nearDeg = (Math.acos(nearDot) * 180) / Math.PI;

    if (nearMoved >= this.levelCfg.nearMoveThresholdM || nearDeg >= this.levelCfg.lightAngleDeg) {
      const snap = snapInLightSpace(
        focus.x,
        focus.y,
        focus.z,
        dx,
        dy,
        dz,
        this.levelCfg.nearRadiusM,
        this.levelCfg.nearMapSize,
      );
      this.sunLight.target.position.set(snap.x, snap.y, snap.z);
      this.sunLight.target.updateMatrixWorld();
      this.sunLight.position.set(snap.x + dx * 480, snap.y + dy * 480, snap.z + dz * 480);
      this.nearLastX = snap.x;
      this.nearLastY = snap.y;
      this.nearLastZ = snap.z;
      this.nearLastDir.set(dx, dy, dz);
      this.renderer.shadowMap.needsUpdate = true;
      this.nearRebakeCount += 1;
    }

    // 3. Mid shadow map (80-300 m, throttled DepthTexture render pass — 0 extra draw calls when reused!)
    if (sceneHooks && this.midTarget) {
      const midMoved = Math.hypot(focus.x - this.midLastX, focus.z - this.midLastZ);
      const midDot = Math.max(-1, Math.min(1, dx * this.midLastDir.x + dy * this.midLastDir.y + dz * this.midLastDir.z));
      const midDeg = (Math.acos(midDot) * 180) / Math.PI;

      if (midMoved >= this.levelCfg.midMoveThresholdM || midDeg >= this.levelCfg.lightAngleDeg * 1.4) {
        this.renderMidShadowPass(sceneHooks, focus.x, focus.y, focus.z, dx, dy, dz);
      }
    }

    return active;
  }

  private renderMidShadowPass(
    hooks: ShadowSceneHooks,
    focusX: number,
    focusY: number,
    focusZ: number,
    dx: number,
    dy: number,
    dz: number,
  ): void {
    if (!this.midTarget) return;
    const snap = snapInLightSpace(
      focusX,
      focusY,
      focusZ,
      dx,
      dy,
      dz,
      this.levelCfg.midRadiusM,
      this.midMapSize,
    );

    this.midCam.position.set(snap.x + dx * 640, snap.y + dy * 640, snap.z + dz * 640);
    this.midCam.lookAt(snap.x, snap.y, snap.z);
    this.midCam.updateMatrixWorld();
    this.midCam.updateProjectionMatrix();

    // Hide non-caster objects (sky, clouds, water, particles, birds, outer ring) for speed
    const hidden = hooks.hiddenDuringMidPass ?? [];
    const savedVis: boolean[] = new Array(hidden.length);
    for (let i = 0; i < hidden.length; i++) {
      savedVis[i] = hidden[i].visible;
      hidden[i].visible = false;
    }

    const prevTarget = this.renderer.getRenderTarget();
    const prevAutoUpdate = this.renderer.shadowMap.autoUpdate;
    const prevShadowEnabled = this.renderer.shadowMap.enabled;
    const prevFog = hooks.scene.fog;
    const prevBg = hooks.scene.background;

    // Avoid WebGL2 framebuffer feedback loop while rendering into midTarget's depthTexture
    if (this.shared) {
      this.shared.uHasMidShadow.value = 0;
      this.shared.uMidShadowMap.value = this.dummyShadowTex;
    }

    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.enabled = false;
    hooks.scene.fog = null;
    hooks.scene.background = null;

    this.renderer.setRenderTarget(this.midTarget);
    this.renderer.clearDepth();
    this.renderer.render(hooks.scene, this.midCam);
    this.renderer.setRenderTarget(prevTarget);

    hooks.scene.fog = prevFog;
    hooks.scene.background = prevBg;
    this.renderer.shadowMap.enabled = prevShadowEnabled;
    this.renderer.shadowMap.autoUpdate = prevAutoUpdate;

    for (let i = 0; i < hidden.length; i++) {
      hidden[i].visible = savedVis[i];
    }

    this.midDepthMatrix
      .copy(_biasMatrix)
      .multiply(this.midCam.projectionMatrix)
      .multiply(this.midCam.matrixWorldInverse);

    if (this.shared) {
      this.shared.uMidShadowMatrix.value.copy(this.midDepthMatrix);
      this.shared.uMidShadowMap.value = this.midTarget.depthTexture;
      this.shared.uMidShadowTexel.value = snap.texelM;
      this.shared.uHasMidShadow.value = 1;
    }

    this.midLastX = snap.x;
    this.midLastZ = snap.z;
    this.midLastDir.set(dx, dy, dz);
    this.midRebakeCount += 1;
  }

  dispose(): void {
    this.sunLight.shadow.map?.dispose();
    this.midTarget?.dispose();
    this.farTex?.dispose();
    this.dummyShadowTex.dispose();
  }
}
