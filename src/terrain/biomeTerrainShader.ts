/**
 * Procedural PS1 ground material driven strictly by:
 * - Biome mask (4-tap bilinear blend, zero satellite imagery displayed)
 * - Filtered, heavily blurred regional natural colour tint template
 * - Smooth beaches & banks (gravel, sand, mud, rock, reeds) blended by RG bank map
 * - Slope cliffs, altitude snow/rock, and moving cloud shadows
 */

import * as THREE from 'three';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import type { GroundTextureSet } from '../textures/ground';
import {
  SHADOW_RECEIVER_HELPERS_GLSL,
  SHADOW_RECEIVER_UNIFORMS_GLSL,
} from '../world/shadowShaders';

export function createBiomeTerrainMaterial(
  biomeBankTex: THREE.DataTexture,
  biomeTexSize: number,
  tintTex: THREE.DataTexture,
  ground: GroundTextureSet,
  mainGroundAtlas: THREE.Texture,
  extraGroundAtlas: THREE.Texture,
  cliffMap: THREE.Texture,
  shared: PsxSharedUniforms,
  worldSizeM: number,
  minElev: number,
  maxElev: number,
  ecoTex?: THREE.DataTexture,
  litterTex?: THREE.DataTexture,
  curvTex?: THREE.DataTexture,
  curvTexSize = 512,
  biomeSourceSize?: number,
): THREE.MeshLambertMaterial {
  const mat = new THREE.MeshLambertMaterial({
    color: 0xffffff,
    flatShading: false,
  });

  const effectiveBiomeSrcSize = Math.max(8, biomeSourceSize ?? biomeTexSize);
  const biomeCellM = worldSizeM / Math.max(1, effectiveBiomeSrcSize - 1);

  mat.customProgramCacheKey = () =>
    `psx-biome-terrain-v16-${ecoTex ? 'eco' : 'noeco'}-${litterTex ? 'lit' : 'nolit'}-${curvTex ? 'curv' : 'nocuv'}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uBiomeBankMap = { value: biomeBankTex };
    shader.uniforms.uBiomeTexSize = { value: biomeTexSize };
    shader.uniforms.uBiomeCellM = { value: biomeCellM };
    shader.uniforms.uTintMap = { value: tintTex };
    shader.uniforms.uHasEcoMap = { value: ecoTex ? 1.0 : 0.0 };
    shader.uniforms.uEcoMap = { value: ecoTex ?? tintTex };
    shader.uniforms.uHasLitterMap = { value: litterTex ? 1.0 : 0.0 };
    shader.uniforms.uLitterMap = { value: litterTex ?? tintTex };
    shader.uniforms.uHasCurvMap = { value: curvTex ? 1.0 : 0.0 };
    shader.uniforms.uCurvMap = { value: curvTex ?? tintTex };
    shader.uniforms.uCurvTexSize = { value: Math.max(8, curvTexSize) };
    shader.uniforms.uWorldSizeM = { value: worldSizeM };
    shader.uniforms.uMinElev = { value: minElev };
    shader.uniforms.uMaxElev = { value: maxElev };
    shader.uniforms.uMainGroundAtlas = { value: mainGroundAtlas };
    shader.uniforms.uForestCanopyTex = { value: ground.forestCanopy };
    shader.uniforms.uExtraGroundAtlas = { value: extraGroundAtlas };
    shader.uniforms.uGrimeTex = { value: ground.grimeOverlay };
    shader.uniforms.uCliffTex = { value: cliffMap };

    shader.uniforms.uResolution = shared.uResolution;
    shader.uniforms.uSnapEnabled = shared.uSnapEnabled;
    shader.uniforms.uCloudShadowTex = shared.uCloudShadowTex;
    shader.uniforms.uCloudShadowOffset = shared.uCloudShadowOffset;
    shader.uniforms.uCloudShadowScale = shared.uCloudShadowScale;
    shader.uniforms.uCloudCoverage = shared.uCloudCoverage;
    shader.uniforms.uCloudShadowsOn = shared.uCloudShadowsOn;
    shader.uniforms.uCameraPos = shared.uCameraPos;
    shader.uniforms.uTreeLineM = shared.uTreeLineM;
    shader.uniforms.uUnderwater = shared.uUnderwater;
    shader.uniforms.uWaterSurfaceY = shared.uWaterSurfaceY;
    shader.uniforms.uUnderwaterTime = shared.uUnderwaterTime;
    shader.uniforms.uUnderwaterNight = shared.uUnderwaterNight;
    shader.uniforms.uGladeGolden = shared.uGladeGolden;
    shader.uniforms.uGladeCount = shared.uGladeCount;
    shader.uniforms.uGladeCenters = shared.uGladeCenters;
    shader.uniforms.uSnowEnabled = shared.uSnowEnabled;
    shader.uniforms.uSnowLineM = shared.uSnowLineM;
    shader.uniforms.uSnowSeed = shared.uSnowSeed;
    shader.uniforms.uShadowEnabled = shared.uShadowEnabled;
    shader.uniforms.uShadowStrength = shared.uShadowStrength;
    shader.uniforms.uShadowMaxRadius = shared.uShadowMaxRadius;
    shader.uniforms.uShadowTint = shared.uShadowTint;
    shader.uniforms.uShadowLightDir = shared.uShadowLightDir;
    shader.uniforms.uShadowCamPos = shared.uShadowCamPos;
    shader.uniforms.uMidShadowMap = shared.uMidShadowMap;
    shader.uniforms.uMidShadowMatrix = shared.uMidShadowMatrix;
    shader.uniforms.uHasMidShadow = shared.uHasMidShadow;
    shader.uniforms.uMidShadowTexel = shared.uMidShadowTexel;
    shader.uniforms.uFarShadowMap = shared.uFarShadowMap;
    shader.uniforms.uHasFarShadow = shared.uHasFarShadow;
    shader.uniforms.uFarShadowWorldSize = shared.uFarShadowWorldSize;
    shader.uniforms.uFarShadowHalfSize = shared.uFarShadowHalfSize;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec2 uResolution;
        uniform float uSnapEnabled;
        varying vec3 vBiomeWorldPos;
        varying vec3 vBiomeWorldNormal;`,
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vBiomeWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vBiomeWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        if (uSnapEnabled > 0.5) {
          vec2 grid = max(uResolution * 0.5, vec2(64.0));
          vec4 sn = gl_Position;
          sn.xy = floor((sn.xy / max(sn.w, 0.001)) * grid + 0.5) / grid * sn.w;
          gl_Position = sn;
        }`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uBiomeBankMap;
        uniform float uBiomeTexSize;
        uniform float uBiomeCellM;
        uniform sampler2D uTintMap;
        uniform float uHasEcoMap;
        uniform sampler2D uEcoMap;
        uniform float uHasLitterMap;
        uniform sampler2D uLitterMap;
        uniform float uHasCurvMap;
        uniform sampler2D uCurvMap;
        uniform float uCurvTexSize;
        uniform float uWorldSizeM;
        uniform float uMinElev;
        uniform float uMaxElev;
        uniform sampler2D uMainGroundAtlas;
        uniform sampler2D uForestCanopyTex;
        uniform sampler2D uExtraGroundAtlas;
        uniform sampler2D uGrimeTex;
        uniform sampler2D uCliffTex;
        uniform sampler2D uCloudShadowTex;
        uniform vec2 uCloudShadowOffset;
        uniform float uCloudShadowScale;
        uniform float uCloudCoverage;
        uniform float uCloudShadowsOn;
        uniform vec3 uCameraPos;
        uniform float uTreeLineM;
        uniform float uUnderwater;
        uniform float uWaterSurfaceY;
        uniform float uUnderwaterTime;
        uniform float uUnderwaterNight;
        uniform float uGladeGolden;
        uniform float uGladeCount;
        uniform vec4 uGladeCenters[4];
        uniform float uSnowEnabled;
        uniform float uSnowLineM;
        uniform float uSnowSeed;
        varying vec3 vBiomeWorldPos;
        varying vec3 vBiomeWorldNormal;
        ${SHADOW_RECEIVER_UNIFORMS_GLSL}
        ${SHADOW_RECEIVER_HELPERS_GLSL}

        // 2x2 main atlas quadrants (flipY = true): forestFloor=(0,0.5), grass=(0.5,0.5), rock=(0,0), dirt=(0.5,0)
        // Half-texel clamp inside each 128x128 quadrant (0.5 / 128 = 0.00390625) prevents neighbor bleed seams.
        vec3 sampleMainGround(vec2 qBase, vec2 tileUv) {
          vec2 qUv = qBase + clamp(fract(tileUv), 0.00390625, 0.99609375) * 0.5;
          return texture2D(uMainGroundAtlas, qUv).rgb;
        }

        // 2x2 extra atlas quadrants (flipY = true): sand=(0,0.5), gravel=(0.5,0.5), mud=(0,0), snow=(0.5,0)
        // Half-texel clamp inside each 128x128 quadrant (0.5 / 128 = 0.00390625) prevents neighbor bleed seams.
        vec3 sampleExtraGround(vec2 qBase, vec2 tileUv) {
          vec2 qUv = qBase + clamp(fract(tileUv), 0.00390625, 0.99609375) * 0.5;
          return texture2D(uExtraGroundAtlas, qUv).rgb;
        }

        vec3 sampleBiomeColor(float code, vec2 tileUv, float camDist, float elevM, vec3 wNorm) {
          int b = int(floor(code * 255.0 + 0.5));
          if (b == 1) {
            vec3 floorC = sampleMainGround(vec2(0.0, 0.5), tileUv * 1.1) * 0.92;
            // Organic cross-coupled leaf-litter warmth variation in temperate lowlands (no axis-aligned grid)
            float lwX = vBiomeWorldPos.x * 0.043 + vBiomeWorldPos.z * 0.029;
            float lwZ = vBiomeWorldPos.z * 0.041 - vBiomeWorldPos.x * 0.026;
            float litterPatch = sin(lwX + cos(lwZ * 1.13)) * cos(lwZ - sin(lwX * 0.91)) * 0.5 + 0.5;
            float temperate = 1.0 - smoothstep(0.35, 0.72, elevM / max(uTreeLineM, 100.0));
            floorC = mix(floorC, floorC * vec3(1.18, 0.96, 0.76), litterPatch * temperate * 0.42);
            float farB = smoothstep(220.0, 720.0, camDist);
            if (farB > 0.01) {
              vec3 canopy = texture2D(uForestCanopyTex, vBiomeWorldPos.xz * 0.018).rgb;
              float relief = clamp(0.84 + wNorm.x * 0.16 - wNorm.z * 0.22, 0.66, 1.16);
              float altConifer = smoothstep(0.32, 0.65, elevM / max(uTreeLineM, 100.0));
              vec3 tint = mix(vec3(1.06, 1.12, 0.88), vec3(0.72, 0.86, 0.76), altConifer);
              floorC = mix(floorC, canopy * tint * relief, farB * 0.88);
            }
            float softCanopy = smoothstep(520.0, 1400.0, camDist);
            if (softCanopy > 0.01) {
              vec3 canopyTone = mix(vec3(0.032, 0.062, 0.028), vec3(0.024, 0.050, 0.030), smoothstep(0.32, 0.65, elevM / max(uTreeLineM, 100.0)));
              float cRelief = clamp(0.86 + wNorm.x * 0.12 - wNorm.z * 0.14, 0.72, 1.14);
              floorC = mix(floorC, canopyTone * cRelief, softCanopy * 0.42);
            }
            return floorC;
          }
          if (b == 2) return sampleMainGround(vec2(0.5, 0.5), tileUv);
          if (b == 3) {
            vec3 rockC = sampleMainGround(vec2(0.0, 0.0), tileUv * 0.85);
            float slope = 1.0 - clamp(wNorm.y, 0.0, 1.0);
            // Soften legacy rock pixels on gentle slopes (both sub-treeline and grassy alpine summits)
            float gentleSlope = smoothstep(0.24, 0.05, slope);
            if (gentleSlope > 0.01) {
              float n1 = sin(vBiomeWorldPos.x * 0.028 + cos(vBiomeWorldPos.z * 0.023)) * cos(vBiomeWorldPos.z * 0.031) * 0.5 + 0.5;
              float n2 = sin(vBiomeWorldPos.x * 0.095 - vBiomeWorldPos.z * 0.082) * 0.5 + 0.5;
              float pocket = smoothstep(0.28, 0.70, n1 * 0.72 + n2 * 0.28);
              vec3 soilMoss = mix(
                sampleMainGround(vec2(0.0, 0.5), tileUv * 1.05) * 0.90,
                sampleMainGround(vec2(0.5, 0.5), tileUv) * 0.94,
                n2
              );
              float alpineDry = smoothstep(uTreeLineM * 0.90, uTreeLineM * 1.08, elevM);
              soilMoss = mix(soilMoss, vec3(0.42, 0.40, 0.23) * (0.85 + n2 * 0.30), alpineDry * n1 * 0.55);
              rockC = mix(rockC, soilMoss, pocket * gentleSlope * 0.72);
            }
            return rockC;
          }
          if (b == 4) return sampleMainGround(vec2(0.5, 0.0), tileUv);
          if (b == 5) return sampleExtraGround(vec2(0.0, 0.5), tileUv * 1.15);
          return sampleMainGround(vec2(0.5, 0.5), tileUv);
        }

        vec3 sampleBankColor(float code, vec2 tileUv) {
          int k = int(floor(code * 255.0 + 0.5));
          if (k == 1) return sampleExtraGround(vec2(0.5, 0.5), tileUv * 1.35);    // gravel (fast mountain water)
          if (k == 2) return sampleExtraGround(vec2(0.0, 0.5), tileUv * 1.15);    // sand (slow flat water)
          if (k == 3) return sampleExtraGround(vec2(0.0, 0.0), tileUv * 1.05);    // mud (slow flat inland)
          if (k == 4) return sampleMainGround(vec2(0.0, 0.0), tileUv * 0.9) * 0.88; // rock (steep bank)
          if (k == 5) {                                                           // reeds (calm shallows)
            vec3 g = sampleMainGround(vec2(0.5, 0.5), tileUv * 1.3);
            vec3 m = sampleExtraGround(vec2(0.0, 0.0), tileUv * 1.0);
            return mix(m, g * vec3(0.95, 1.06, 0.72), 0.62);
          }
          return sampleExtraGround(vec2(0.0, 0.5), tileUv);
        }`,
      )
      .replace(
        '#include <map_fragment>',
        `vec2 worldUv = clamp((vBiomeWorldPos.xz + uWorldSizeM * 0.5) / uWorldSizeM, 0.0, 1.0);
        // Multi-octave rotated organic warp scaled to biome cell size so forest clearings & biome edges
        // never show stair-stepped squares or 90-degree corners (water banks remain strictly on unwarped worldUv).
        vec2 wp = vBiomeWorldPos.xz;
        vec2 wr1 = vec2(wp.x * 0.80 - wp.y * 0.60, wp.x * 0.60 + wp.y * 0.80);
        vec2 wr2 = vec2(wp.x * 0.36 + wp.y * 0.93, -wp.x * 0.93 + wp.y * 0.36);
        float warpAmpM = clamp(uBiomeCellM * 1.45, 16.0, 95.0);
        vec2 edgeWarp = (
          vec2(
            sin(wr1.y * 0.017 + cos(wr1.x * 0.014)) * 0.72 + sin(wr2.x * 0.039 + cos(wr2.y * 0.033)) * 0.34,
            cos(wr1.x * 0.016 - sin(wr1.y * 0.015)) * 0.72 + cos(wr2.y * 0.037 - sin(wr2.x * 0.031)) * 0.34
          )
        ) * (warpAmpM / max(200.0, uWorldSizeM));
        vec2 warpedUv = clamp(worldUv + edgeWarp, 0.0, 1.0);

        // 4-tap bilinear biome blending on warped UVs
        vec2 tc = warpedUv * (uBiomeTexSize - 1.0);
        vec2 tc0 = floor(tc);
        vec2 f = tc - tc0;
        vec2 invS = 1.0 / max(vec2(1.0), vec2(uBiomeTexSize));
        vec2 uv00 = (tc0 + 0.5) * invS;
        vec2 uv10 = (tc0 + vec2(1.5, 0.5)) * invS;
        vec2 uv01 = (tc0 + vec2(0.5, 1.5)) * invS;
        vec2 uv11 = (tc0 + vec2(1.5, 1.5)) * invS;

        // Precomputed LOD-independent heightfield curvature & smooth normal (avoids dFdx/dFdy triangle/LOD seams)
        float ridgeCurvShared = 0.0;
        vec3 hfNorm = vBiomeWorldNormal;
        if (uHasCurvMap > 0.5) {
          vec2 curvUv = (worldUv * (uCurvTexSize - 1.0) + 0.5) / uCurvTexSize;
          vec3 curvData = texture2D(uCurvMap, curvUv).rgb;
          ridgeCurvShared = clamp(curvData.r * 2.0 - 1.0, -1.0, 1.0);
          float hnx = clamp(curvData.g * 2.0 - 1.0, -1.0, 1.0);
          float hnz = clamp(curvData.b * 2.0 - 1.0, -1.0, 1.0);
          float hny = sqrt(max(0.0, 1.0 - min(0.999, hnx * hnx + hnz * hnz)));
          hfNorm = normalize(vec3(hnx, hny, hnz));
        }

        vec2 tileUv = vBiomeWorldPos.xz * 0.065;
        float camDist = length(vBiomeWorldPos - uCameraPos);
        float elevM = vBiomeWorldPos.y;
        vec3 c00 = sampleBiomeColor(texture2D(uBiomeBankMap, uv00).r, tileUv, camDist, elevM, hfNorm);
        vec3 c10 = sampleBiomeColor(texture2D(uBiomeBankMap, uv10).r, tileUv, camDist, elevM, hfNorm);
        vec3 c01 = sampleBiomeColor(texture2D(uBiomeBankMap, uv01).r, tileUv, camDist, elevM, hfNorm);
        vec3 c11 = sampleBiomeColor(texture2D(uBiomeBankMap, uv11).r, tileUv, camDist, elevM, hfNorm);
        vec3 col = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

        // Blended forest-type ground floor & undergrowth apron colour from shared ecology map
        // (same 100-200 m weights & 60-180 m soft edges as the trees)
        if (uHasEcoMap > 0.5) {
          vec4 eco = texture2D(uEcoMap, warpedUv);
          vec3 ecoTint = clamp(eco.rgb * (1.0 / 0.83), vec3(0.68), vec3(1.26));
          float ecoW = clamp(eco.a, 0.0, 1.0);
          // Blend forest-floor leaf/needle/moss undergrowth tone smoothly across edge aprons & biome transitions
          vec3 floorTex = sampleMainGround(vec2(0.0, 0.5), tileUv * 1.1) * 0.92;
          col = mix(col, floorTex * ecoTint, ecoW * 0.42);
          col *= mix(vec3(1.0), ecoTint, ecoW * 0.65);
        }

        // Subtle regional colour template tint (heavily blurred — never displays raw imagery)
        vec3 regTint = texture2D(uTintMap, worldUv).rgb;
        float tLum = max(0.08, dot(regTint, vec3(0.299, 0.587, 0.114)));
        vec3 chromaTint = clamp(regTint / tLum, vec3(0.72), vec3(1.28));
        col *= mix(vec3(1.0), chromaTint, 0.32);

        // Dual-scale procedural grime detail break-up (fade fine grain out at distance to avoid speckle noise)
        float fineGrimeFade = 1.0 - smoothstep(140.0, 280.0, camDist);
        vec3 grime = texture2D(uGrimeTex, vBiomeWorldPos.xz * 0.025).rgb;
        vec3 grimeFine = mix(vec3(0.72), texture2D(uGrimeTex, vBiomeWorldPos.xz * 0.14).rgb, fineGrimeFade);
        col *= clamp(mix(vec3(1.0), grime * grimeFine * 1.9, 0.40), vec3(0.65), vec3(1.22));

        // Smooth beaches & banks on EXACT unwarped UVs (water never moves!) with true 4-tap weighted blending
        // across gravel, sand, mud, rock, and reeds
        vec2 btc = worldUv * (uBiomeTexSize - 1.0);
        vec2 btc0 = floor(btc);
        vec2 bf = btc - btc0;
        vec2 buv00 = (btc0 + 0.5) * invS;
        vec2 buv10 = (btc0 + vec2(1.5, 0.5)) * invS;
        vec2 buv01 = (btc0 + vec2(0.5, 1.5)) * invS;
        vec2 buv11 = (btc0 + vec2(1.5, 1.5)) * invS;
        vec2 bk00 = texture2D(uBiomeBankMap, buv00).gb;
        vec2 bk10 = texture2D(uBiomeBankMap, buv10).gb;
        vec2 bk01 = texture2D(uBiomeBankMap, buv01).gb;
        vec2 buvW = bf;
        vec2 bk11 = texture2D(uBiomeBankMap, buv11).gb;
        float w00 = (1.0 - buvW.x) * (1.0 - buvW.y) * bk00.g;
        float w10 = buvW.x * (1.0 - buvW.y) * bk10.g;
        float w01 = (1.0 - buvW.x) * buvW.y * bk01.g;
        float w11 = buvW.x * buvW.y * bk11.g;
        float bW = w00 + w10 + w01 + w11;
        if (bW > 0.01) {
          vec3 bSum = vec3(0.0);
          if (w00 > 0.002) bSum += sampleBankColor(bk00.r, tileUv) * w00;
          if (w10 > 0.002) bSum += sampleBankColor(bk10.r, tileUv) * w10;
          if (w01 > 0.002) bSum += sampleBankColor(bk01.r, tileUv) * w01;
          if (w11 > 0.002) bSum += sampleBankColor(bk11.r, tileUv) * w11;
          vec3 bCol = bSum / max(0.001, bW);
          // Soft wet-edge transition on real shorelines without harsh dark centers
          float wetEdge = smoothstep(0.65, 1.0, bW);
          bCol *= mix(1.0, 0.90, wetEdge);
          col = mix(col, bCol, clamp(bW, 0.0, 1.0));
        }

        // Side-projected cracked cliff rock on steep slopes (suppressed on gentle natural riverbanks)
        float slope = 1.0 - clamp(hfNorm.y, 0.0, 1.0);
        float bankFactor = clamp(bW, 0.0, 1.0);
        float cliffStart = mix(0.20, 0.44, bankFactor);
        float cliffEnd = mix(0.40, 0.64, bankFactor);
        float cliffMask = smoothstep(cliffStart, cliffEnd, slope);
        if (cliffMask > 0.01) {
          vec3 nAbs = abs(hfNorm);
          float wx = nAbs.x * nAbs.x;
          float wz = nAbs.z * nAbs.z;
          wx *= wx;
          wz *= wz;
          float blendX = wx / max(1e-6, wx + wz);
          vec3 cliffCol;
          if (blendX > 0.98) {
            cliffCol = texture2D(uCliffTex, vBiomeWorldPos.zy * 0.036).rgb;
          } else if (blendX < 0.02) {
            cliffCol = texture2D(uCliffTex, vBiomeWorldPos.xy * 0.036).rgb;
          } else {
            vec3 cX = texture2D(uCliffTex, vBiomeWorldPos.zy * 0.036).rgb;
            vec3 cZ = texture2D(uCliffTex, vBiomeWorldPos.xy * 0.036).rgb;
            cliffCol = mix(cZ, cX, blendX);
          }
          // Multi-tone rock variation (cool slate vs warm grey-brown) + grassy ledge pockets on moderate slopes
          float cVar = sin(vBiomeWorldPos.x * 0.021 + vBiomeWorldPos.z * 0.019 + vBiomeWorldPos.y * 0.035) * 0.5 + 0.5;
          float cCrack = sin(vBiomeWorldPos.x * 0.093 - vBiomeWorldPos.z * 0.081 + vBiomeWorldPos.y * 0.048) * 0.5 + 0.5;
          cliffCol *= mix(vec3(0.86, 0.88, 0.92), vec3(1.06, 0.98, 0.86), cVar);
          cliffCol *= mix(0.76, 1.08, cCrack);
          float ledgeGrass = smoothstep(0.42, 0.21, slope) * smoothstep(0.50, 0.82, cVar * 0.6 + cCrack * 0.4) * smoothstep(0.25, 0.85, max(0.0, hfNorm.y));
          if (ledgeGrass > 0.01) {
            vec3 lgCol = mix(vec3(0.32, 0.37, 0.20), vec3(0.42, 0.38, 0.22), cCrack) * (0.85 + grimeFine.g * 0.30);
            cliffCol = mix(cliffCol, lgCol, ledgeGrass * 0.55);
          }
          col = mix(col, cliffCol, cliffMask);
        }

        // Carpathian alpine & subalpine zones (wavy treeline; strictly dormant below ~0.78 * localTl)
        float snowMask = 0.0;
        float snowDeep = 0.0;
        float tlBase = max(120.0, uTreeLineM);
        float tlAmp = min(115.0, max(24.0, tlBase * 0.085));
        float tlWarpX = vBiomeWorldPos.x + sin(vBiomeWorldPos.z * 0.0012 + 0.7) * 120.0;
        float tlWarpZ = vBiomeWorldPos.z + cos(vBiomeWorldPos.x * 0.0013 - 0.5) * 120.0;
        float tlWave = (sin(tlWarpX * 0.0029 + cos(tlWarpZ * 0.0024)) * cos(tlWarpZ * 0.0031 - sin(tlWarpX * 0.0021)) * 0.5 + 0.5) * 2.0 - 1.0;
        float localTl = max(80.0, tlBase + tlWave * tlAmp);
        float localAltR = elevM / localTl;

        if (localAltR > 0.78 && bankFactor < 0.995) {
          float subW = smoothstep(0.84, 0.94, localAltR) * (1.0 - smoothstep(1.02, 1.12, localAltR));
          float alpW = smoothstep(0.95, 1.08, localAltR);
          float zoneW = clamp(max(subW, alpW), 0.0, 1.0) * (1.0 - bankFactor);

          if (zoneW > 0.005) {
            float ridgeCurv = ridgeCurvShared;

            // Multi-scale organic noise (zero extra texture samplers)
            float nMacro = sin(vBiomeWorldPos.x * 0.013 + cos(vBiomeWorldPos.z * 0.011)) * cos(vBiomeWorldPos.z * 0.015 - 0.6) * 0.5 + 0.5;
            float nPatch = sin(vBiomeWorldPos.x * 0.031 - cos(vBiomeWorldPos.z * 0.029)) * cos(vBiomeWorldPos.z * 0.034 + 1.1) * 0.5 + 0.5;
            float nFine = sin(vBiomeWorldPos.x * 0.11 + vBiomeWorldPos.z * 0.095) * cos(vBiomeWorldPos.z * 0.13 - vBiomeWorldPos.x * 0.07) * 0.5 + 0.5;
            float nStreak = sin((vBiomeWorldPos.x * 0.048 + vBiomeWorldPos.z * 0.044) + elevM * 0.14) * 0.5 + 0.5;
            float detailVar = 0.84 + grimeFine.r * 0.30;

            // Muted PS1 Carpathian meadow grass: green, olive, dry golden-brown tufts, and moss pockets
            float dryMix = smoothstep(0.36, 0.78, nMacro * 0.62 + nPatch * 0.38);
            vec3 grassBase = sampleMainGround(vec2(0.5, 0.5), tileUv * 1.15);
            vec3 oliveMeadow = mix(grassBase * vec3(0.84, 0.92, 0.66), vec3(0.33, 0.38, 0.21), 0.45);
            vec3 dryGolden = vec3(0.45, 0.40, 0.22) * detailVar;
            vec3 alpCol = mix(oliveMeadow, dryGolden, dryMix);
            float mossPocket = smoothstep(0.58, 0.88, (1.0 - nMacro) * 0.55 + nFine * 0.45);
            alpCol = mix(alpCol, vec3(0.24, 0.31, 0.17) * detailVar, mossPocket * 0.42);

            // Darker subalpine dwarf mountain pine, juniper, heather & blueberry shrub patches
            float shrubRaw = nMacro * 0.58 + nPatch * 0.42;
            float shrubMask = smoothstep(0.38, 0.72, shrubRaw) * clamp(subW + alpW * 0.20, 0.0, 1.0);
            float heatherT = smoothstep(0.52, 0.86, nPatch * 0.6 + nFine * 0.4);
            vec3 shrubCol = mix(vec3(0.16, 0.23, 0.15), vec3(0.27, 0.21, 0.21), heatherT) * (0.86 + grime.g * 0.28);
            alpCol = mix(alpCol, shrubCol, shrubMask * 0.76);

            // Rock only on steep slopes, convex ridge crests, and concave scree gullies — gentle summits stay grassy
            float slopeSteep = smoothstep(0.13, 0.28, slope); // ~30° -> ~44°
            float crestRock = smoothstep(0.24, 0.72, ridgeCurv) * smoothstep(0.025, 0.095, slope) * smoothstep(0.28, 0.72, nStreak);
            float gullyRock = smoothstep(0.22, 0.68, -ridgeCurv) * smoothstep(0.035, 0.12, slope) * smoothstep(0.24, 0.68, nStreak);
            float screeRock = clamp(max(slopeSteep, max(crestRock * 0.88, gullyRock * 0.82)), 0.0, 1.0);
            // Break rock with grassy ledges on moderate slopes
            float ledgeBreak = smoothstep(0.21, 0.06, slope) * smoothstep(0.40, 0.76, nPatch * 0.65 + nFine * 0.35) * 0.42;
            float rockExp = clamp(screeRock * (1.0 - ledgeBreak), 0.0, 1.0);
            if (rockExp > 0.01) {
              vec3 rkTex = sampleMainGround(vec2(0.0, 0.0), tileUv * 0.78);
              float warmRk = smoothstep(0.32, 0.76, nStreak);
              vec3 rkTint = mix(vec3(0.84, 0.86, 0.90), vec3(1.06, 0.97, 0.84), warmRk);
              float crackShade = 0.80 + nFine * 0.34;
              alpCol = mix(alpCol, rkTex * rkTint * crackShade, rockExp);
            }

            // Faint muted lichen-stone speckle on dry alpine flats for near & mid detail
            float stoneHint = smoothstep(0.80, 0.94, nFine * 0.65 + nPatch * 0.35) * alpW * (1.0 - rockExp);
            alpCol = mix(alpCol, vec3(0.46, 0.47, 0.41) * detailVar, stoneHint * 0.28);

            // Subtle ridge highlight & gully shadow so mountain silhouette reads crisply at distance
            float reliefShade = clamp(1.0 + ridgeCurv * 0.14, 0.82, 1.16);
            alpCol *= reliefShade;

            // Keep steep cliff texture dominant where sheer cliff already took over
            col = mix(col, alpCol, zoneW * (1.0 - cliffMask * 0.78));
          }
        }

        // Unified 3-zone procedural snow (dusting -> light -> deep over ~300 m, matching src/world/snowZones.ts)
        if (uSnowEnabled > 0.5 && bankFactor < 0.85) {
          float sSeed = uSnowSeed * 0.0173;
          vec2 swPos = vBiomeWorldPos.xz;
          float swX = swPos.x + sin(swPos.y * 0.0016 + sSeed) * 130.0;
          float swZ = swPos.y + cos(swPos.x * 0.0016 - sSeed * 0.7) * 130.0;
          float sMacro = sin(swX * 0.0028 + cos(swZ * 0.0025 + sSeed)) * cos(swZ * 0.0030 - sin(swX * 0.0021)) * 0.5 + 0.5;
          float sDetail = sin(swPos.x * 0.011 + cos(swPos.y * 0.009) - sSeed * 1.3) * cos(swPos.y * 0.010 - sin(swPos.x * 0.008) + sSeed * 0.9) * 0.5 + 0.5;
          float snowWave = ((sMacro - 0.5) * 1.7 + (sDetail - 0.5) * 0.7) * 95.0;
          float northFacing = clamp(-hfNorm.z, -1.0, 1.0);
          float localSnowLine = uSnowLineM + snowWave - northFacing * 78.0 + ridgeCurvShared * 68.0;
          float heightAbove = elevM - localSnowLine;

          if (heightAbove > -45.0) {
            float rawT = clamp(heightAbove / 300.0, 0.0, 1.35);
            float snowFineFade = 1.0 - smoothstep(140.0, 280.0, camDist);
            float patchN = sin(swPos.x * 0.017 + cos(swPos.y * 0.019 + sSeed)) * cos(swPos.y * 0.016 - sSeed) * 0.5 + 0.5;
            float fineN = sin(swPos.x * 0.052 + swPos.y * 0.047 + sSeed) * cos(swPos.y * 0.055 - swPos.x * 0.043) * 0.5 + 0.5;
            float edgeBreak = (patchN - 0.5) * 0.36 + (fineN - 0.5) * 0.16 * snowFineFade;

            float slopeDeg = degrees(acos(clamp(hfNorm.y, 0.0, 1.0)));
            float flatBonus = smoothstep(26.0, 4.0, slopeDeg) * 0.14;
            float gullyBonus = smoothstep(0.05, 0.72, -ridgeCurvShared) * 0.18;
            float crestShed = smoothstep(0.18, 0.85, ridgeCurvShared) * smoothstep(8.0, 26.0, slopeDeg) * 0.34;
            float cliffShed = smoothstep(29.0, 48.0, slopeDeg);
            float ledgeHold = smoothstep(0.55, 0.88, fineN) * 0.18 * mix(0.4, 1.0, snowFineFade);
            float slopeKeep = clamp(1.0 - cliffShed * (1.0 - ledgeHold), 0.0, 1.0);

            float covRaw = clamp(rawT + edgeBreak + flatBonus + gullyBonus - crestShed, 0.0, 1.0);
            float snowBottomFade = smoothstep(-45.0, -10.0, heightAbove);
            float snowCov = clamp(smoothstep(0.06, 0.94, covRaw) * slopeKeep, 0.0, 1.0) * snowBottomFade * (1.0 - smoothstep(0.42, 0.85, bankFactor));
            if (snowCov > 0.005) {
              snowMask = snowCov;
              snowDeep = smoothstep(0.62, 0.88, snowCov);

              // Sample mipmapped low-res procedural snow tile & smooth micro-contrast at distance
              vec3 snowTexRaw = sampleExtraGround(vec2(0.5, 0.0), tileUv * 0.82);
              float snowSmoothDist = smoothstep(160.0, 420.0, camDist);
              vec3 snowTex = mix(snowTexRaw, vec3(0.58, 0.63, 0.69), snowSmoothDist * 0.62);

              // Subtle wind-ripple faded out past 80..220 m so distant snow slopes never alias
              float rippleFade = 1.0 - smoothstep(80.0, 220.0, camDist);
              float ripple = mix(0.5, sin((swPos.y * 0.19 + swPos.x * 0.05) + sMacro * 3.1) * 0.5 + 0.5, rippleFade);
              float blueShadow = clamp(smoothstep(0.0, 0.75, -ridgeCurvShared) * 0.52 + (1.0 - ripple) * 0.24 * rippleFade, 0.0, 1.0);
              vec3 snowCol = mix(snowTex, snowTex * vec3(0.76, 0.85, 0.98), blueShadow * 0.58);

              // Subtle low-res sparkle glint pixels strictly up close (faded completely by 90 m)
              float glintFade = 1.0 - smoothstep(25.0, 90.0, camDist);
              if (glintFade > 0.01) {
                vec2 gCell = floor(swPos * 0.95);
                float gHash = fract(sin(dot(gCell, vec2(127.1, 311.7))) * 43758.5453);
                float glint = step(0.986, gHash) * snowDeep * smoothstep(0.35, 0.85, ripple) * glintFade;
                snowCol += vec3(0.055, 0.060, 0.068) * glint;
              }

              // Relief highlight/shadow so snowy ridges and gullies read sharply at distance
              snowCol *= clamp(1.0 + ridgeCurvShared * 0.11, 0.85, 1.09);

              // Hard cap well below pure white (never blows out under any exposure or time of day)
              snowCol = clamp(snowCol, vec3(0.14, 0.18, 0.24), vec3(0.74, 0.77, 0.81));

              // Ragged dusting lets grass tips & rocky patches poke through naturally
              float dustBreak = mix(smoothstep(0.24, 0.74, patchN * 0.65 + fineN * 0.35 * snowFineFade + 0.175 * (1.0 - snowFineFade)), 1.0, smoothstep(0.28, 0.68, snowCov));
              float snowBlend = clamp(smoothstep(0.04, 0.90, snowCov) * mix(0.65, 1.0, dustBreak), 0.0, 1.0);
              col = mix(col, snowCol, snowBlend);
            }
          }
        }

        // Moving ground cloud shadow multiply
        if (uCloudShadowsOn > 0.5) {
          vec2 cUv = vBiomeWorldPos.xz * uCloudShadowScale + uCloudShadowOffset;
          float cDen = texture2D(uCloudShadowTex, cUv).r;
          float cThresh = mix(0.76, 0.24, clamp(uCloudCoverage, 0.0, 1.0));
          float cMask = smoothstep(cThresh, cThresh + 0.22, cDen);
          col *= mix(1.0, 0.80, cMask);
        }

        // Underwater-only animated caustics on the bed (zero cost & zero change above water)
        if (uUnderwater > 0.5) {
          float bedDepth = uWaterSurfaceY - vBiomeWorldPos.y;
          if (bedDepth > 0.0) {
            float t = uUnderwaterTime;
            vec2 cp = vBiomeWorldPos.xz * 0.42;
            float c1 = sin(cp.x * 1.9 + sin(cp.y * 1.7 + t * 1.45) + t * 0.9);
            float c2 = sin(cp.y * 2.1 + cos(cp.x * 1.6 - t * 1.25) - t * 0.8);
            float c3 = sin((cp.x + cp.y) * 1.4 + t * 1.15);
            float caustic = pow(clamp((c1 * c2 + c3 * 0.35 + 0.55) * 0.65, 0.0, 1.0), 3.0);
            float depthFade = exp(-bedDepth * 0.22);
            float slopeFade = smoothstep(0.15, 0.72, max(0.0, hfNorm.y));
            float dayMult = mix(1.0, 0.18, clamp(uUnderwaterNight, 0.0, 1.0));
            col += vec3(0.24, 0.52, 0.50) * caustic * depthFade * slopeFade * dayMult * 0.95;
          }
        }

        // Sunny Glade Golden Hour transformation (strictly dormant outside Golden Hour)
        if (uGladeGolden > 0.005 && uGladeCount > 0.5 && bW < 0.35 && cliffMask < 0.35) {
          float gClear = 0.0;
          float gRim = 0.0;
          for (int gi = 0; gi < 4; gi++) {
            vec4 g = uGladeCenters[gi];
            if (g.w < 0.5) continue;
            vec2 gd = vBiomeWorldPos.xz - g.xy;
            float ga = atan(gd.y, gd.x);
            float gwob = clamp(1.0 + 0.12 * sin(ga * 3.0 + float(gi + 1) * 1.7) + 0.08 * cos(ga * 5.0 - float(gi + 1) * 2.9), 0.74, 1.30);
            float nd = length(gd) / max(12.0, g.z * gwob);
            gClear = max(gClear, 1.0 - smoothstep(0.60, 1.08, nd));
            float rimA = smoothstep(0.62, 0.94, nd);
            float rimB = 1.0 - smoothstep(1.06, 1.46, nd);
            gRim = max(gRim, rimA * rimB);
          }
          if (gClear > 0.01 || gRim > 0.01) {
            float mPatch = sin(vBiomeWorldPos.x * 0.075 + cos(vBiomeWorldPos.z * 0.068)) * cos(vBiomeWorldPos.z * 0.071) * 0.5 + 0.5;
            vec3 brightEmerald = vec3(0.46, 0.66, 0.16);
            vec3 sunlitChartreuse = vec3(0.76, 0.78, 0.22);
            vec3 gladeGrass = mix(brightEmerald, sunlitChartreuse, mPatch) * (0.85 + grimeFine.g * 0.35);
            vec3 warmLeafBed = mix(vec3(0.46, 0.44, 0.22), vec3(0.58, 0.40, 0.18), mPatch) * (0.88 + grime.r * 0.28);
            float maskClear = gClear * uGladeGolden * (1.0 - bW) * (1.0 - cliffMask);
            float maskRim = gRim * uGladeGolden * (1.0 - bW) * (1.0 - cliffMask);
            col = mix(col, gladeGrass, maskClear * 0.68);
            col = mix(col, warmLeafBed, maskRim * 0.18);
          }
        }

        // Baked-tree leaf litter, needle litter, and damp moss (single texture tap, zero extra objects)
        float litterStrength = 0.0;
        if (uHasLitterMap > 0.5 && cliffMask < 0.99 && bankFactor < 0.99 && snowMask < 0.99) {
          vec4 lit = texture2D(uLitterMap, worldUv);
          float litA = lit.a * (1.0 - cliffMask) * (1.0 - bankFactor) * (1.0 - snowMask);
          if (litA > 0.01) {
            float detail = 0.78 + grimeFine.r * 0.44;
            float mossNoise = sin(vBiomeWorldPos.x * 0.17 + cos(vBiomeWorldPos.z * 0.15)) * cos(vBiomeWorldPos.z * 0.19) * 0.5 + 0.5;
            vec3 leafCol = vec3(0.36, 0.27, 0.15) * detail;
            vec3 needleCol = vec3(0.28, 0.22, 0.14) * detail;
            vec3 mossCol = vec3(0.19, 0.27, 0.13) * (0.82 + grimeFine.g * 0.36);

            float leafW = lit.r * (1.0 - cliffMask) * (1.0 - bankFactor) * (1.0 - snowMask);
            float needleW = lit.g * (1.0 - cliffMask) * (1.0 - bankFactor) * (1.0 - snowMask);
            float mossW = lit.b * smoothstep(0.28, 0.78, mossNoise) * (1.0 - cliffMask) * (1.0 - bankFactor) * (1.0 - snowMask);

            // Fade slightly in very distant canopy view where canopy colour takes over
            float nearFloorFade = 1.0 - smoothstep(260.0, 680.0, camDist) * 0.55;
            col = mix(col, leafCol, clamp(leafW * 0.62, 0.0, 0.66) * nearFloorFade);
            col = mix(col, needleCol, clamp(needleW * 0.64, 0.0, 0.68) * nearFloorFade);
            col = mix(col, mossCol, clamp(mossW * 0.48, 0.0, 0.50) * nearFloorFade);
            litterStrength = litA;
          }
        }

        // Far-distance meadow grass colour hints beyond the ~60-80 m instanced ring
        float farHint = smoothstep(32.0, 88.0, camDist) * (1.0 - smoothstep(520.0, 1200.0, camDist));
        if (farHint > 0.01 && litterStrength < 0.68 && cliffMask < 0.99 && bankFactor < 0.99 && snowMask < 0.20) {
          float patchMask = 1.0 - smoothstep(0.28, 0.68, litterStrength);
          float altMeadow = 1.0 - smoothstep(uTreeLineM * 0.78, uTreeLineM * 1.02, elevM);
          float snowFade = 1.0 - smoothstep(0.05, 0.20, snowMask);
          float nMacro = sin(vBiomeWorldPos.x * 0.024 + cos(vBiomeWorldPos.z * 0.021)) * cos(vBiomeWorldPos.z * 0.027) * 0.5 + 0.5;
          float nSub = sin(vBiomeWorldPos.x * 0.072 - vBiomeWorldPos.z * 0.064) * 0.5 + 0.5;
          float dryPatch = smoothstep(0.56, 0.86, nMacro * 0.7 + nSub * 0.3);
          float lushPatch = smoothstep(0.45, 0.82, (1.0 - nMacro) * 0.65 + nSub * 0.35);
          // Subtle tall-grass olive & dry straw meadow shifts
          float mGain = farHint * patchMask * altMeadow * snowFade * (1.0 - cliffMask) * (1.0 - bankFactor);
          col = mix(col, col * vec3(1.10, 1.04, 0.78), dryPatch * mGain * 0.28);
          col = mix(col, col * vec3(0.90, 1.07, 0.82), lushPatch * mGain * 0.24);
        }

        // Blend distant ecology forest zones into rich canopy tone matching far clump impostors
        if (uHasEcoMap > 0.5) {
          float ecoFarCanopy = smoothstep(520.0, 1400.0, camDist);
          if (ecoFarCanopy > 0.01 && cliffMask < 0.95 && bankFactor < 0.85) {
            float ecoWFar = texture2D(uEcoMap, warpedUv).a;
            vec3 forestFarTone = mix(vec3(0.032, 0.062, 0.028), vec3(0.095, 0.125, 0.145), clamp(uSnowEnabled * snowMask * 0.55, 0.0, 1.0));
            float maskFar = ecoWFar * ecoFarCanopy * (1.0 - cliffMask) * (1.0 - bankFactor) * (1.0 - snowDeep * 0.65);
            col = mix(col, forestFarTone, maskFar * 0.38);
          }
        }

        diffuseColor.rgb *= max(col, vec3(0.03));`,
      )
      .replace(
        '#include <opaque_fragment>',
        `float _distLit = evalDistantShadowLit(vBiomeWorldPos, vBiomeWorldNormal, 1.0);
        if (_distLit < 0.999) {
          float _sAmt = clamp(uShadowStrength, 0.0, 0.62);
          outgoingLight = mix(outgoingLight * mix(vec3(1.0), uShadowTint, _sAmt), outgoingLight, _distLit);
        }
        #include <opaque_fragment>`,
      );
  };

  return mat;
}
