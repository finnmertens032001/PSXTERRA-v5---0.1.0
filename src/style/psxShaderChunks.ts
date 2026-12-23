/**
 * Reusable GLSL shader chunks for optional PS1 vertex snapping, affine UV warping,
 * and low-res tinted distance fog. Toggled via shared uniforms with zero recompiles.
 */

import * as THREE from 'three';

export interface PsxSharedUniforms {
  uResolution: THREE.IUniform<THREE.Vector2>;
  uSnapEnabled: THREE.IUniform<number>;
  uAffineEnabled: THREE.IUniform<number>;
  uFogColor: THREE.IUniform<THREE.Color>;
  uFogStart: THREE.IUniform<number>;
  uFogEnd: THREE.IUniform<number>;
  uCloudShadowTex: THREE.IUniform<THREE.Texture | null>;
  uCloudShadowOffset: THREE.IUniform<THREE.Vector2>;
  uCloudShadowScale: THREE.IUniform<number>;
  uCloudCoverage: THREE.IUniform<number>;
  uCloudShadowsOn: THREE.IUniform<number>;
  uCameraPos: THREE.IUniform<THREE.Vector3>;
  uTreeLineM: THREE.IUniform<number>;
  uBaseElevation: THREE.IUniform<number>;
  uForestMidRadiusM: THREE.IUniform<number>;
  uUnderwater: THREE.IUniform<number>;
  uWaterSurfaceY: THREE.IUniform<number>;
  uUnderwaterTime: THREE.IUniform<number>;
  uUnderwaterNight: THREE.IUniform<number>;
  uGladeGolden: THREE.IUniform<number>;
  uGladeCount: THREE.IUniform<number>;
  uGladeCenters: THREE.IUniform<THREE.Vector4[]>;
  uSnowEnabled: THREE.IUniform<number>;
  uSnowLineM: THREE.IUniform<number>;
  uSnowSeed: THREE.IUniform<number>;
  // Unified 3-tier PSX shadow system (Near 0-80 m, Mid 80-300 m, Far 300 m-2 km)
  uShadowEnabled: THREE.IUniform<number>;
  uShadowStrength: THREE.IUniform<number>;
  uShadowMaxRadius: THREE.IUniform<number>;
  uShadowTint: THREE.IUniform<THREE.Color>;
  uShadowLightDir: THREE.IUniform<THREE.Vector3>;
  uShadowCamPos: THREE.IUniform<THREE.Vector3>;
  uMidShadowMap: THREE.IUniform<THREE.Texture | null>;
  uMidShadowMatrix: THREE.IUniform<THREE.Matrix4>;
  uHasMidShadow: THREE.IUniform<number>;
  uMidShadowTexel: THREE.IUniform<number>;
  uFarShadowMap: THREE.IUniform<THREE.Texture | null>;
  uHasFarShadow: THREE.IUniform<number>;
  uFarShadowWorldSize: THREE.IUniform<number>;
  uFarShadowHalfSize: THREE.IUniform<number>;
}

export function createPsxSharedUniforms(
  w: number,
  h: number,
  fogColor: number,
  fogStart: number,
  fogEnd: number,
  snapEnabled: boolean,
  affineEnabled: boolean,
): PsxSharedUniforms {
  return {
    uResolution: { value: new THREE.Vector2(w, h) },
    uSnapEnabled: { value: snapEnabled ? 1.0 : 0.0 },
    uAffineEnabled: { value: affineEnabled ? 1.0 : 0.0 },
    uFogColor: { value: new THREE.Color(fogColor) },
    uFogStart: { value: fogStart },
    uFogEnd: { value: fogEnd },
    uCloudShadowTex: { value: null },
    uCloudShadowOffset: { value: new THREE.Vector2(0, 0) },
    uCloudShadowScale: { value: 0.00024 },
    uCloudCoverage: { value: 0.4 },
    uCloudShadowsOn: { value: 0.0 },
    uCameraPos: { value: new THREE.Vector3(0, 0, 0) },
    uTreeLineM: { value: 1800 },
    uBaseElevation: { value: 0 },
    uForestMidRadiusM: { value: 700 },
    uUnderwater: { value: 0 },
    uWaterSurfaceY: { value: 0 },
    uUnderwaterTime: { value: 0 },
    uUnderwaterNight: { value: 0 },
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
    uSnowSeed: { value: 0 },
    uShadowEnabled: { value: 1 },
    uShadowStrength: { value: 0.5 },
    uShadowMaxRadius: { value: 1500 },
    uShadowTint: { value: new THREE.Color(0.22, 0.27, 0.36) },
    uShadowLightDir: { value: new THREE.Vector3(0.4, 0.7, 0.3).normalize() },
    uShadowCamPos: { value: new THREE.Vector3(0, 0, 0) },
    uMidShadowMap: { value: null },
    uMidShadowMatrix: { value: new THREE.Matrix4() },
    uHasMidShadow: { value: 0 },
    uMidShadowTexel: { value: 1.0 },
    uFarShadowMap: { value: null },
    uHasFarShadow: { value: 0 },
    uFarShadowWorldSize: { value: 1000 },
    uFarShadowHalfSize: { value: 500 },
  };
}

/**
 * Patches a MeshLambertMaterial to support toggleable PS1 clip-space vertex snapping
 * and affine texture warping (uv * w / w) without shader recompilation.
 */
export function patchPsxMaterial(
  material: THREE.MeshLambertMaterial,
  shared: PsxSharedUniforms,
  affineScale = 1.0,
): THREE.MeshLambertMaterial {
  material.customProgramCacheKey = () => `psx-lambert-${affineScale.toFixed(2)}`;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uResolution = shared.uResolution;
    shader.uniforms.uSnapEnabled = shared.uSnapEnabled;
    shader.uniforms.uAffineEnabled = shared.uAffineEnabled;
    shader.uniforms.uAffineScale = { value: affineScale };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec2 uResolution;
        uniform float uSnapEnabled;
        uniform float uAffineEnabled;
        uniform float uAffineScale;
        varying vec3 vPsxAffineUv;`,
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        if (uSnapEnabled > 0.5) {
          vec2 grid = max(uResolution * 0.5, vec2(64.0));
          vec4 snapped = gl_Position;
          snapped.xy = floor((snapped.xy / max(snapped.w, 0.001)) * grid + 0.5) / grid * snapped.w;
          gl_Position = snapped;
        }
        #ifdef USE_MAP
          vPsxAffineUv = vec3(vMapUv * gl_Position.w, gl_Position.w);
        #else
          vPsxAffineUv = vec3(0.0, 0.0, 1.0);
        #endif`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uAffineEnabled;
        uniform float uAffineScale;
        varying vec3 vPsxAffineUv;`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec2 psxUv = vMapUv;
          if (uAffineEnabled > 0.5) {
            float invW = 1.0 / max(abs(vPsxAffineUv.z), 0.15);
            vec2 affineUv = vPsxAffineUv.xy * invW;
            psxUv = mix(vMapUv, affineUv, clamp(uAffineScale, 0.0, 1.0));
          }
          vec4 sampledDiffuseColor = texture2D( map, psxUv );
          diffuseColor *= sampledDiffuseColor;
        #endif`,
      );
  };
  return material;
}
