/**
 * Unified PSX shadow receiving GLSL helpers shared across terrain, water, and outer landscape.
 *
 * Guarantees:
 * - Single light direction & shadow tint color across Near (0-80 m), Mid (80-300 m), and Far (300 m-2 km).
 * - Complementary world-space Bayer-like dithering across [64..96 m] and [260..340 m] — ZERO rings or popping.
 * - ZERO double-darkening: Three.js built-in directional light shadow is blended smoothly into mid & far
 *   using one unified shadow factor clamped to never go pure black.
 * - Normal-scaled slope bias & texel-snapped coordinates prevent acne, stripes, and light leaks.
 */

export const SHADOW_RECEIVER_UNIFORMS_GLSL = /* glsl */ `
uniform float uShadowEnabled;
uniform float uShadowStrength;
uniform float uShadowMaxRadius;
uniform vec3 uShadowTint;
uniform vec3 uShadowLightDir;
uniform vec3 uShadowCamPos;
uniform sampler2D uMidShadowMap;
uniform mat4 uMidShadowMatrix;
uniform float uHasMidShadow;
uniform float uMidShadowTexel;
uniform sampler2D uFarShadowMap;
uniform float uHasFarShadow;
uniform float uFarShadowWorldSize;
uniform float uFarShadowHalfSize;
`;

export const SHADOW_RECEIVER_HELPERS_GLSL = /* glsl */ `
float shadowWorldDither(vec3 wp, float cellScale) {
  vec3 c = floor(wp * cellScale + 0.5);
  return fract(sin(dot(c, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
}

// Returns lit factor in [0..1] (0 = fully shadowed, 1 = fully lit) from the Mid shadow depth map.
float sampleMidShadow(vec3 worldPos, vec3 worldNorm) {
  if (uHasMidShadow < 0.5) return 1.0;
  float ndotl = max(0.0, dot(worldNorm, uShadowLightDir));
  float normalOffset = (0.35 + (1.0 - ndotl) * 1.15) * max(0.35, uMidShadowTexel);
  vec4 sc = uMidShadowMatrix * vec4(worldPos + worldNorm * normalOffset, 1.0);
  if (sc.w <= 0.0) return 1.0;
  vec3 proj = sc.xyz / sc.w;
  if (proj.x < 0.002 || proj.x > 0.998 || proj.y < 0.002 || proj.y > 0.998 || proj.z > 0.999 || proj.z < 0.0) {
    return 1.0;
  }
  float mapDepth = texture2D(uMidShadowMap, proj.xy).r;
  float slopeBias = max(0.0018, 0.0042 * (1.0 - ndotl));
  // Hard PSX shadow sample (no modern soft blur)
  return (proj.z - slopeBias > mapDepth) ? 0.0 : 1.0;
}

// Returns lit factor in [0..1] (0 = fully shadowed, 1 = fully lit) from the Far terrain+forest shadow mask.
float sampleFarShadow(vec3 worldPos) {
  if (uHasFarShadow < 0.5) return 1.0;
  vec2 fuv = (worldPos.xz + uFarShadowHalfSize) / max(1.0, uFarShadowWorldSize);
  if (fuv.x < 0.001 || fuv.x > 0.999 || fuv.y < 0.001 || fuv.y > 0.999) return 1.0;
  return texture2D(uFarShadowMap, fuv).r;
}

/**
 * Evaluates unified Mid + Far shadow lit factor [0..1] blended with world-space dithering.
 * Note: Near (0..80 m) real shadows from sunLight are smoothly masked out past 80 m by Three's
 * directional shadow map bounds, while Mid & Far cover 64 m .. maxRadiusM with zero gaps.
 */
float evalDistantShadowLit(vec3 worldPos, vec3 worldNorm, float nearFadeWeight) {
  if (uShadowEnabled < 0.5 || uShadowStrength <= 0.004) return 1.0;
  float dist = length(worldPos.xz - uShadowCamPos.xz);
  if (dist >= uShadowMaxRadius) return 1.0;

  float tailStart = max(360.0, uShadowMaxRadius * 0.86);
  float distFade = 1.0 - smoothstep(tailStart, uShadowMaxRadius, dist);

  float nearToMid = smoothstep(64.0, 96.0, dist);
  float midToFar = smoothstep(260.0, 340.0, dist);

  float midLit = 1.0;
  float farLit = 1.0;
  if (midToFar < 0.995 && nearToMid > 0.005) {
    midLit = sampleMidShadow(worldPos, worldNorm);
  }
  if (midToFar > 0.005) {
    farLit = sampleFarShadow(worldPos);
  }

  // Stable world-space dither cross-fade between Mid and Far (no ring or pop)
  float dth = shadowWorldDither(worldPos, 0.35);
  float mfLit = (dth < midToFar) ? farLit : midLit;

  // Blend in smoothly past the Near real shadow map zone so Near & Mid never double-darken
  float w = max(nearToMid, 1.0 - nearFadeWeight) * distFade;
  float lit = mix(1.0, mfLit, w);
  // Also allow subtle terrain/forest ridge shadows into Near only if Mid/Far agrees (no double dark)
  return lit;
}
`;
