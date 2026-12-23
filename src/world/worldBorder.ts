/**
 * Proximity-activated translucent blue pixel-grid world border (Minecraft-style):
 * - Completely invisible until within ~40 m of any map edge (zero draw cost when far away).
 * - Fades in smoothly, strongest right next to the player, with slowly scrolling diagonal stripes.
 * - Follows terrain height along all 4 perimeter walls and stays tall enough to read while flying.
 */

import * as THREE from 'three';
import { clamp } from '../core/math';
import { sampleHeightfieldWorld } from '../terrain/heightfield';
import type { GeneratedMapData } from '../terrain/mapTypes';

const BORDER_SHOW_DIST_M = 40;
const WALL_SEGMENTS = 128;
const WALL_BELOW_GROUND_M = 24;
const WALL_ABOVE_GROUND_M = 420;

const BORDER_VERT = /* glsl */ `
varying vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const BORDER_FRAG = /* glsl */ `
precision highp float;
uniform vec3 uPlayerPos;
uniform float uTime;
uniform float uHalfM;
uniform float uShowDist;
uniform float uWallHalf;
varying vec3 vWorldPos;

void main() {
  // Perpendicular distance from the player to the nearest point on this wall
  float dEdge = length(vWorldPos.xz - uPlayerPos.xz);
  float distFade = 1.0 - smoothstep(4.0, uShowDist, dEdge);
  if (distFade <= 0.004) discard;

  // Keep visible across a tall vertical window around the player when walking, swimming, or flying
  float dy = abs(vWorldPos.y - uPlayerPos.y);
  float vertFade = 1.0 - smoothstep(10.0, 42.0, dy);
  float vis = distFade * vertFade;
  if (vis <= 0.004) discard;

  // Tangential world coordinate along whichever perimeter wall this fragment belongs to
  bool isNS = abs(abs(vWorldPos.z) - uWallHalf) < abs(abs(vWorldPos.x) - uWallHalf);
  float tCoord = isNS ? vWorldPos.x : vWorldPos.z;
  float vCoord = vWorldPos.y;

  // Crisp Minecraft-style pixel grid (2 m coarse cells, subtle 0.5 m sub-grid)
  vec2 cell = vec2(tCoord * 0.5, vCoord * 0.5);
  vec2 frac = abs(fract(cell) - 0.5);
  float gridLine = step(0.42, max(frac.x, frac.y));

  vec2 sub = vec2(tCoord * 2.0, vCoord * 2.0);
  vec2 subFrac = abs(fract(sub) - 0.5);
  float subGrid = step(0.40, max(subFrac.x, subFrac.y)) * 0.16;

  // Slowly scrolling diagonal translucent stripes
  float diag = fract((tCoord + vCoord) * 0.16 - uTime * 0.34);
  float stripe = smoothstep(0.0, 0.12, diag) * (1.0 - smoothstep(0.32, 0.48, diag));
  float stripePixel = floor(stripe * 4.0 + 0.5) / 4.0;

  // Soft extra intensity right closest to the player
  float nearGlow = 1.0 - smoothstep(0.0, 14.0, dEdge);

  vec3 baseBlue = vec3(0.18, 0.56, 1.0);
  vec3 brightCyan = vec3(0.48, 0.84, 1.0);
  float pattern = clamp(0.16 + gridLine * 0.62 + subGrid + stripePixel * 0.52, 0.0, 1.0);
  vec3 col = mix(baseBlue, brightCyan, clamp(gridLine * 0.65 + stripePixel * 0.45 + nearGlow * 0.35, 0.0, 1.0));
  float alpha = vis * pattern * (0.58 + nearGlow * 0.32);

  gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.86));
}
`;

export class WorldBorder {
  private readonly group = new THREE.Group();
  private readonly mat: THREE.ShaderMaterial;
  private halfM = 0;
  private hasMap = false;

  constructor(scene: THREE.Scene) {
    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        uPlayerPos: { value: new THREE.Vector3() },
        uTime: { value: 0 },
        uHalfM: { value: 3500 },
        uShowDist: { value: BORDER_SHOW_DIST_M },
        uWallHalf: { value: 3500 },
      },
      vertexShader: BORDER_VERT,
      fragmentShader: BORDER_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      fog: false,
    });
    this.group.name = 'proximity-world-border';
    this.group.visible = false;
    this.group.renderOrder = 10;
    scene.add(this.group);
  }

  build(data: GeneratedMapData, padM = 0.8): void {
    this.clear();
    const half = data.halfM;
    const wallHalf = Math.max(10, half - padM);
    this.halfM = wallHalf;
    this.hasMap = true;
    this.mat.uniforms.uHalfM.value = half;
    this.mat.uniforms.uWallHalf.value = wallHalf;

    const addTerrainRibbon = (side: 'north' | 'south' | 'west' | 'east') => {
      const segs = WALL_SEGMENTS;
      const positions = new Float32Array((segs + 1) * 2 * 3);
      const indices: number[] = [];

      for (let i = 0; i <= segs; i++) {
        const t = i / segs;
        const coord = -wallHalf + t * (wallHalf * 2);
        let x = 0;
        let z = 0;
        if (side === 'north') { x = coord; z = -wallHalf; }
        else if (side === 'south') { x = coord; z = wallHalf; }
        else if (side === 'west') { x = -wallHalf; z = coord; }
        else { x = wallHalf; z = coord; }

        const groundY = sampleHeightfieldWorld(data.heights, data.gridSize, data.sizeM, x, z);
        const yBot = Math.min(data.minElev, groundY) - WALL_BELOW_GROUND_M;
        const yTop = Math.max(data.maxElev, groundY) + WALL_ABOVE_GROUND_M;

        const b = i * 6;
        positions[b] = x;
        positions[b + 1] = yBot;
        positions[b + 2] = z;
        positions[b + 3] = x;
        positions[b + 4] = yTop;
        positions[b + 5] = z;

        if (i < segs) {
          const i0 = i * 2;
          const i1 = i0 + 1;
          const i2 = i0 + 2;
          const i3 = i0 + 3;
          indices.push(i0, i2, i1);
          indices.push(i1, i2, i3);
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setIndex(indices);
      const mesh = new THREE.Mesh(geo, this.mat);
      mesh.frustumCulled = false;
      mesh.renderOrder = 10;
      this.group.add(mesh);
    };

    addTerrainRibbon('north');
    addTerrainRibbon('south');
    addTerrainRibbon('west');
    addTerrainRibbon('east');
  }

  update(playerPos: THREE.Vector3, elapsed: number): void {
    if (!this.hasMap) {
      this.group.visible = false;
      return;
    }
    const distToEdge = Math.min(
      this.halfM - Math.abs(playerPos.x),
      this.halfM - Math.abs(playerPos.z),
    );
    const shouldShow = distToEdge <= BORDER_SHOW_DIST_M + 2;
    this.group.visible = shouldShow;
    if (!shouldShow) return;

    this.mat.uniforms.uPlayerPos.value.copy(playerPos);
    this.mat.uniforms.uTime.value = elapsed;
    this.mat.uniforms.uShowDist.value = clamp(BORDER_SHOW_DIST_M, 10, 120);
  }

  clear(): void {
    while (this.group.children.length > 0) {
      const m = this.group.children.pop() as THREE.Mesh;
      m.geometry?.dispose();
    }
    this.group.visible = false;
    this.hasMap = false;
  }

  dispose(): void {
    this.clear();
    this.mat.dispose();
    this.group.parent?.remove(this.group);
  }
}
