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

export function createBiomeTerrainMaterial(
  biomeBankTex: THREE.DataTexture,
  biomeTexSize: number,
  tintTex: THREE.DataTexture,
  ground: GroundTextureSet,
  extraGroundAtlas: THREE.Texture,
  cliffMap: THREE.Texture,
  shared: PsxSharedUniforms,
  worldSizeM: number,
  minElev: number,
  maxElev: number,
  ecoTex?: THREE.DataTexture,
  litterTex?: THREE.DataTexture,
): THREE.MeshLambertMaterial {
  const mat = new THREE.MeshLambertMaterial({
    color: 0xffffff,
    flatShading: false,
  });

  mat.customProgramCacheKey = () =>
    `psx-biome-terrain-v8-${ecoTex ? 'eco' : 'noeco'}-${litterTex ? 'lit' : 'nolit'}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uBiomeBankMap = { value: biomeBankTex };
    shader.uniforms.uBiomeTexSize = { value: biomeTexSize };
    shader.uniforms.uTintMap = { value: tintTex };
    shader.uniforms.uHasEcoMap = { value: ecoTex ? 1.0 : 0.0 };
    shader.uniforms.uEcoMap = { value: ecoTex ?? tintTex };
    shader.uniforms.uHasLitterMap = { value: litterTex ? 1.0 : 0.0 };
    shader.uniforms.uLitterMap = { value: litterTex ?? tintTex };
    shader.uniforms.uFogColor = shared.uFogColor;
    shader.uniforms.uWorldSizeM = { value: worldSizeM };
    shader.uniforms.uMinElev = { value: minElev };
    shader.uniforms.uMaxElev = { value: maxElev };
    shader.uniforms.uForestTex = { value: ground.forestFloor };
    shader.uniforms.uForestCanopyTex = { value: ground.forestCanopy };
    shader.uniforms.uGrassTex = { value: ground.grass };
    shader.uniforms.uRockTex = { value: ground.rock };
    shader.uniforms.uSoilTex = { value: ground.dirt };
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
        uniform sampler2D uTintMap;
        uniform float uHasEcoMap;
        uniform sampler2D uEcoMap;
        uniform float uHasLitterMap;
        uniform sampler2D uLitterMap;
        uniform vec3 uFogColor;
        uniform float uWorldSizeM;
        uniform float uMinElev;
        uniform float uMaxElev;
        uniform sampler2D uForestTex;
        uniform sampler2D uForestCanopyTex;
        uniform sampler2D uGrassTex;
        uniform sampler2D uRockTex;
        uniform sampler2D uSoilTex;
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
        varying vec3 vBiomeWorldPos;
        varying vec3 vBiomeWorldNormal;

        // 2x2 atlas quadrants (flipY = true): sand=(0,0.5), gravel=(0.5,0.5), mud=(0,0), snow=(0.5,0)
        vec3 sampleExtraGround(vec2 qBase, vec2 tileUv) {
          vec2 qUv = qBase + clamp(fract(tileUv), 0.001, 0.999) * 0.5;
          return texture2D(uExtraGroundAtlas, qUv).rgb;
        }

        vec3 sampleBiomeColor(float code, vec2 tileUv, float camDist, float elevM, vec3 wNorm) {
          int b = int(floor(code * 255.0 + 0.5));
          if (b == 1) {
            vec3 floorC = texture2D(uForestTex, tileUv * 1.1).rgb * 0.92;
            // Subtle packed leaf-litter warmth variation in temperate lowlands
            float litterPatch = sin(vBiomeWorldPos.x * 0.055) * cos(vBiomeWorldPos.z * 0.048) * 0.5 + 0.5;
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
            return floorC;
          }
          if (b == 2) return texture2D(uGrassTex, tileUv).rgb;
          if (b == 3) {
            vec3 rockC = texture2D(uRockTex, tileUv * 0.85).rgb;
            float slope = 1.0 - clamp(wNorm.y, 0.0, 1.0);
            float gentleSub = smoothstep(0.24, 0.05, slope) * smoothstep(uTreeLineM * 1.04, uTreeLineM * 0.62, elevM);
            if (gentleSub > 0.01) {
              float n1 = sin(vBiomeWorldPos.x * 0.028 + cos(vBiomeWorldPos.z * 0.023)) * cos(vBiomeWorldPos.z * 0.031) * 0.5 + 0.5;
              float n2 = sin(vBiomeWorldPos.x * 0.095 - vBiomeWorldPos.z * 0.082) * 0.5 + 0.5;
              float pocket = smoothstep(0.32, 0.72, n1 * 0.72 + n2 * 0.28);
              vec3 soilMoss = mix(
                texture2D(uForestTex, tileUv * 1.05).rgb * 0.92,
                texture2D(uGrassTex, tileUv).rgb * 0.96,
                n2
              );
              rockC = mix(rockC, soilMoss, pocket * gentleSub * 0.68);
            }
            return rockC;
          }
          if (b == 4) return texture2D(uSoilTex, tileUv).rgb;
          if (b == 5) return sampleExtraGround(vec2(0.0, 0.5), tileUv * 1.15);
          return texture2D(uGrassTex, tileUv).rgb;
        }

        vec3 sampleBankColor(float code, vec2 tileUv) {
          int k = int(floor(code * 255.0 + 0.5));
          if (k == 1) return sampleExtraGround(vec2(0.5, 0.5), tileUv * 1.35);    // gravel (fast mountain water)
          if (k == 2) return sampleExtraGround(vec2(0.0, 0.5), tileUv * 1.15);    // sand (slow flat water)
          if (k == 3) return sampleExtraGround(vec2(0.0, 0.0), tileUv * 1.05);    // mud (slow flat inland)
          if (k == 4) return texture2D(uRockTex, tileUv * 0.9).rgb * 0.88;        // rock (steep bank)
          if (k == 5) {                                                           // reeds (calm shallows)
            vec3 g = texture2D(uGrassTex, tileUv * 1.3).rgb;
            vec3 m = sampleExtraGround(vec2(0.0, 0.0), tileUv * 1.0);
            return mix(m, g * vec3(0.95, 1.06, 0.72), 0.62);
          }
          return sampleExtraGround(vec2(0.0, 0.5), tileUv);
        }`,
      )
      .replace(
        '#include <map_fragment>',
        `vec2 worldUv = clamp((vBiomeWorldPos.xz + uWorldSizeM * 0.5) / uWorldSizeM, 0.0, 1.0);
        // Subtle organic jitter breaks up biome texel diagonals (rock/sand/grass/forest) without moving water banks
        vec2 edgeWarp = vec2(
          sin(vBiomeWorldPos.z * 0.031 + cos(vBiomeWorldPos.x * 0.023)) + 0.5 * sin(vBiomeWorldPos.x * 0.067),
          cos(vBiomeWorldPos.x * 0.029 - sin(vBiomeWorldPos.z * 0.027)) + 0.5 * cos(vBiomeWorldPos.z * 0.061)
        ) * (10.5 / max(200.0, uWorldSizeM));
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

        vec2 tileUv = vBiomeWorldPos.xz * 0.065;
        float camDist = length(vBiomeWorldPos - uCameraPos);
        float elevM = vBiomeWorldPos.y;
        vec3 c00 = sampleBiomeColor(texture2D(uBiomeBankMap, uv00).r, tileUv, camDist, elevM, vBiomeWorldNormal);
        vec3 c10 = sampleBiomeColor(texture2D(uBiomeBankMap, uv10).r, tileUv, camDist, elevM, vBiomeWorldNormal);
        vec3 c01 = sampleBiomeColor(texture2D(uBiomeBankMap, uv01).r, tileUv, camDist, elevM, vBiomeWorldNormal);
        vec3 c11 = sampleBiomeColor(texture2D(uBiomeBankMap, uv11).r, tileUv, camDist, elevM, vBiomeWorldNormal);
        vec3 col = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

        // Blended forest-type ground floor & undergrowth apron colour from shared ecology map
        // (same 100-200 m weights & 60-180 m soft edges as the trees)
        if (uHasEcoMap > 0.5) {
          vec4 eco = texture2D(uEcoMap, worldUv);
          vec3 ecoTint = clamp(eco.rgb * (1.0 / 0.83), vec3(0.68), vec3(1.26));
          float ecoW = clamp(eco.a, 0.0, 1.0);
          // Blend forest-floor leaf/needle/moss undergrowth tone smoothly across edge aprons & biome transitions
          vec3 floorTex = texture2D(uForestTex, tileUv * 1.1).rgb * 0.92;
          col = mix(col, floorTex * ecoTint, ecoW * 0.42);
          col *= mix(vec3(1.0), ecoTint, ecoW * 0.65);
        }

        // Subtle regional colour template tint (heavily blurred — never displays raw imagery)
        vec3 regTint = texture2D(uTintMap, worldUv).rgb;
        float tLum = max(0.08, dot(regTint, vec3(0.299, 0.587, 0.114)));
        vec3 chromaTint = clamp(regTint / tLum, vec3(0.72), vec3(1.28));
        col *= mix(vec3(1.0), chromaTint, 0.32);

        // Dual-scale procedural grime detail break-up
        vec3 grime = texture2D(uGrimeTex, vBiomeWorldPos.xz * 0.025).rgb;
        vec3 grimeFine = texture2D(uGrimeTex, vBiomeWorldPos.xz * 0.14).rgb;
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
        float slope = 1.0 - clamp(vBiomeWorldNormal.y, 0.0, 1.0);
        float bankFactor = clamp(bW, 0.0, 1.0);
        float cliffStart = mix(0.18, 0.44, bankFactor);
        float cliffEnd = mix(0.38, 0.64, bankFactor);
        float cliffMask = smoothstep(cliffStart, cliffEnd, slope);
        if (cliffMask > 0.01) {
          vec3 nAbs = abs(vBiomeWorldNormal);
          vec2 cliffUv = (nAbs.x > nAbs.z) ? vBiomeWorldPos.zy * 0.036 : vBiomeWorldPos.xy * 0.036;
          vec3 cliffCol = texture2D(uCliffTex, cliffUv).rgb;
          col = mix(col, cliffCol, cliffMask);
        }

        // High-altitude alpine rock & snow dusting (gated against uTreeLineM so sub-treeline ridges stay vegetated)
        float altSpan = max(120.0, uMaxElev - uMinElev);
        float highNorm = (elevM - uMinElev) / altSpan;
        float treeGate = smoothstep(uTreeLineM * 0.86, uTreeLineM * 1.08, elevM);
        float alpineRock = smoothstep(0.76, 0.94, highNorm) * treeGate * (1.0 - cliffMask * 0.5);
        if (alpineRock > 0.01) {
          col = mix(col, texture2D(uRockTex, tileUv * 0.7).rgb * 1.05, alpineRock * 0.55);
        }
        float snowMask = smoothstep(uTreeLineM + 80.0, uTreeLineM + 420.0, elevM) * smoothstep(0.38, 0.12, slope);
        if (snowMask > 0.01) {
          col = mix(col, sampleExtraGround(vec2(0.5, 0.0), tileUv * 0.9), snowMask * 0.85);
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
            float slopeFade = smoothstep(0.15, 0.72, max(0.0, vBiomeWorldNormal.y));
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
        if (uHasLitterMap > 0.5 && cliffMask < 0.72 && bankFactor < 0.72 && snowMask < 0.5) {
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

        // Far-distance meadow grass & muted flower patch colour hints beyond the ~60-80 m instanced ring
        float farHint = smoothstep(32.0, 88.0, camDist) * (1.0 - smoothstep(520.0, 1200.0, camDist));
        if (farHint > 0.01 && litterStrength < 0.35 && cliffMask < 0.35 && bankFactor < 0.32 && snowMask < 0.2) {
          float patchMask = 1.0 - smoothstep(0.28, 0.68, litterStrength);
          float altMeadow = 1.0 - smoothstep(uTreeLineM * 0.78, uTreeLineM * 1.02, elevM);
          float nMacro = sin(vBiomeWorldPos.x * 0.024 + cos(vBiomeWorldPos.z * 0.021)) * cos(vBiomeWorldPos.z * 0.027) * 0.5 + 0.5;
          float nSub = sin(vBiomeWorldPos.x * 0.072 - vBiomeWorldPos.z * 0.064) * 0.5 + 0.5;
          float dryPatch = smoothstep(0.56, 0.86, nMacro * 0.7 + nSub * 0.3);
          float lushPatch = smoothstep(0.45, 0.82, (1.0 - nMacro) * 0.65 + nSub * 0.35);
          // Subtle tall-grass olive & dry straw meadow shifts
          float mGain = farHint * patchMask * altMeadow * (1.0 - cliffMask) * (1.0 - bankFactor);
          col = mix(col, col * vec3(1.10, 1.04, 0.78), dryPatch * mGain * 0.28);
          col = mix(col, col * vec3(0.90, 1.07, 0.82), lushPatch * mGain * 0.24);
          // Very faint muted blossom patch hints (warm cream/buttercup OR cool dusty lavender — never red/orange)
          float flCluster = smoothstep(0.76, 0.92, sin(vBiomeWorldPos.x * 0.041 + 1.3) * cos(vBiomeWorldPos.z * 0.038 - 0.7) * 0.5 + 0.5);
          float flKind = sin(vBiomeWorldPos.x * 0.011 + vBiomeWorldPos.z * 0.013);
          vec3 flTint = flKind > 0.0 ? vec3(0.74, 0.72, 0.50) : vec3(0.58, 0.57, 0.66);
          col = mix(col, flTint, flCluster * mGain * (0.35 + 0.65 * nSub) * 0.20);
        }

        diffuseColor.rgb *= max(col, vec3(0.03));`,
      )
      .replace(
        '#include <fog_fragment>',
        `#include <fog_fragment>
        // Soft map-border horizon haze so world boundaries stay seamlessly hidden at longer fog distances
        vec2 bUv = (vBiomeWorldPos.xz + uWorldSizeM * 0.5) / uWorldSizeM;
        float edgeDist = max(abs(bUv.x - 0.5), abs(bUv.y - 0.5)) * 2.0;
        float borderHaze = smoothstep(0.78, 0.995, edgeDist);
        if (borderHaze > 0.001) {
          gl_FragColor.rgb = mix(gl_FragColor.rgb, uFogColor, borderHaze);
        }`,
      );
  };

  return mat;
}
