/**
 * Subtle, low, irregular morning-only mist wisps hovering just over real water surfaces.
 * Fades smoothly near the camera and when viewed from above so discs/spots never appear.
 */

import * as THREE from 'three';
import type { WeatherState } from '../weather';

const MIST_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vWorldPos;
void main() {
  vUv = uv;
  vec4 wp = instanceMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const MIST_FRAG = /* glsl */ `
precision highp float;
uniform float uOpacity;
uniform float uTime;
uniform vec3 uColor;
uniform vec3 uCamPos;
varying vec2 vUv;
varying vec3 vWorldPos;

float bayer4(vec2 p) {
  vec2 m = mod(floor(p), 4.0);
  int idx = int(m.y) * 4 + int(m.x);
  if (idx == 0) return 0.0 / 16.0;
  if (idx == 1) return 8.0 / 16.0;
  if (idx == 2) return 2.0 / 16.0;
  if (idx == 3) return 10.0 / 16.0;
  if (idx == 4) return 12.0 / 16.0;
  if (idx == 5) return 4.0 / 16.0;
  if (idx == 6) return 14.0 / 16.0;
  if (idx == 7) return 6.0 / 16.0;
  if (idx == 8) return 3.0 / 16.0;
  if (idx == 9) return 11.0 / 16.0;
  if (idx == 10) return 1.0 / 16.0;
  if (idx == 11) return 9.0 / 16.0;
  if (idx == 12) return 15.0 / 16.0;
  if (idx == 13) return 7.0 / 16.0;
  if (idx == 14) return 13.0 / 16.0;
  return 5.0 / 16.0;
}

void main() {
  // Irregular multi-lobe organic wisp shape (no circular disc silhouette)
  vec2 d = (vUv - 0.5) * 2.0;
  vec2 wp = vWorldPos.xz * 0.08;
  vec2 warp = vec2(
    sin(d.y * 3.1 + wp.x + uTime * 0.16) * 0.28 + cos(d.x * 2.7 - wp.y) * 0.18,
    cos(d.x * 3.4 - wp.y + uTime * 0.13) * 0.28 + sin(d.y * 2.5 + wp.x) * 0.18
  );
  float dist = length(d + warp);
  float env = 1.0 - smoothstep(0.18, 0.90, dist);
  float n1 = sin(vUv.x * 9.0 + wp.x * 1.4 + uTime * 0.22) * 0.5 + 0.5;
  float n2 = cos(vUv.y * 7.5 - wp.y * 1.6 - uTime * 0.17) * 0.5 + 0.5;
  float wisp = smoothstep(0.32, 0.88, n1 * 0.55 + n2 * 0.45);

  // Fade near the camera and when looking down from high altitude
  float camDist = distance(uCamPos, vWorldPos);
  float nearFade = smoothstep(4.0, 22.0, camDist);
  float altDelta = uCamPos.y - vWorldPos.y;
  float aboveFade = 1.0 - smoothstep(14.0, 58.0, altDelta);

  float mask = env * wisp * nearFade * aboveFade * uOpacity;
  if (mask <= bayer4(gl_FragCoord.xy) * 0.28 + 0.015) discard;
  gl_FragColor = vec4(uColor, clamp(mask * 0.95, 0.0, 0.24));
}
`;

const _dummy = new THREE.Object3D();

export class MorningMist {
  private readonly mesh: THREE.InstancedMesh;
  private readonly mat: THREE.ShaderMaterial;
  private readonly maxCount = 24;

  constructor(scene: THREE.Scene) {
    // Low, narrow organic ribbon geometry staying comfortably inside water shores
    const geo = new THREE.PlaneGeometry(28, 20);
    geo.rotateX(-Math.PI / 2);

    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        uOpacity: { value: 0 },
        uTime: { value: 0 },
        uColor: { value: new THREE.Color(0xdce6f0) },
        uCamPos: { value: new THREE.Vector3() },
      },
      vertexShader: MIST_VERT,
      fragmentShader: MIST_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.mesh = new THREE.InstancedMesh(geo, this.mat, this.maxCount);
    this.mesh.frustumCulled = false;
    this.mesh.count = 0;
    this.mesh.name = 'life-mist';
    scene.add(this.mesh);
  }

  update(
    elapsed: number,
    enabled: boolean,
    sunElevDeg: number,
    hour: number,
    fogHex: number,
    waterPoints: ReadonlyArray<{ x: number; y: number; z: number }>,
    weather: WeatherState,
    cameraPos?: THREE.Vector3,
  ): void {
    // Strictly morning only (04:30–09:30, sun between -2° and 14°)
    const inMorningHours = hour >= 4.5 && hour <= 9.5;
    const morningMask = inMorningHours ? Math.max(0, 1 - Math.abs(hour - 6.8) / 2.7) : 0;
    const elevFade =
      sunElevDeg >= -2 && sunElevDeg <= 14
        ? Math.max(0, Math.min(1, (14 - sunElevDeg) / 12)) * Math.max(0, Math.min(1, (sunElevDeg + 2) / 4))
        : 0;
    const opacity = Math.max(0, Math.min(0.22, morningMask * elevFade * 0.24));

    this.mesh.visible = enabled && opacity > 0.015 && waterPoints.length > 0;
    if (!this.mesh.visible) {
      this.mesh.count = 0;
      return;
    }

    this.mat.uniforms.uOpacity.value = opacity;
    this.mat.uniforms.uTime.value = elapsed;
    this.mat.uniforms.uColor.value.setHex(fogHex).lerp(new THREE.Color(0xeaf0f6), 0.35);
    if (cameraPos) {
      this.mat.uniforms.uCamPos.value.copy(cameraPos);
    }

    let count = 0;
    const stride = Math.max(1, Math.floor(waterPoints.length / this.maxCount));
    for (let i = 0; i < waterPoints.length && count < this.maxCount; i += stride) {
      const p = waterPoints[i];
      const drift = Math.sin(elapsed * 0.14 + i * 1.3) * 2.5 * weather.windSpeed;
      // Hover low (0.55 - 1.85 m) directly above real water surfaces
      _dummy.position.set(
        p.x + drift * weather.windDirX,
        p.y + 0.55 + (i % 3) * 0.65,
        p.z + drift * weather.windDirZ,
      );
      _dummy.rotation.set(0, i * 1.15, 0);
      const sx = 0.72 + (i % 4) * 0.16;
      const sz = 0.65 + ((i + 2) % 3) * 0.18;
      _dummy.scale.set(sx, 1, sz);
      _dummy.updateMatrix();
      this.mesh.setMatrixAt(count, _dummy.matrix);
      count += 1;
    }
    this.mesh.count = count;
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  dispose(): void {
    this.mesh.parent?.remove(this.mesh);
    this.mesh.geometry.dispose();
    this.mat.dispose();
  }
}
