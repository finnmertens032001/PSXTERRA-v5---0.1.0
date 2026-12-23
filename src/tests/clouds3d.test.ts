import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  buildWorldCloudLayout,
  CLOUD_ALTITUDE_BANDS,
  CLOUD_CAMERA_FAR_M,
  CLOUD_DOMAIN_M,
  CLOUD_FLIGHT_CEILING_ABOVE_GROUND_M,
  computeCloudFlightCeiling,
  evaluateCloudWorldPos,
  resolveCloudCameraNearFar,
  resolveCloudFlySpeed,
  selectCloudLod,
  SKY_DOME_RADIUS_M,
  STAR_FIELD_RADIUS_M,
  wrapCloudCoord,
} from '../world/sky/cloudSystem';

describe('Stage 1: world-anchored 3D cloud layout', () => {
  it('places every cloud band within required heights above local ground', () => {
    const layout = buildWorldCloudLayout(4111);
    expect(layout.anchors.length).toBeGreaterThan(80);
    expect(layout.totalPuffs).toBeGreaterThan(400);

    let maxCbTop = 0;
    for (const a of layout.anchors) {
      const band = CLOUD_ALTITUDE_BANDS[a.kind];
      expect(a.baseY).toBeGreaterThanOrEqual(band.minBaseM);
      expect(a.baseY).toBeLessThanOrEqual(band.maxBaseM);
      expect(a.topY).toBeLessThanOrEqual(band.maxTopM);
      if (a.kind === 'cumulonimbus') {
        maxCbTop = Math.max(maxCbTop, a.topY);
      }
      expect(a.puffs.length).toBeGreaterThan(0);
    }

    expect(CLOUD_ALTITUDE_BANDS.stratus.minBaseM).toBe(200);
    expect(CLOUD_ALTITUDE_BANDS.stratus.maxBaseM).toBe(1000);
    expect(CLOUD_ALTITUDE_BANDS.cumulus.minBaseM).toBe(800);
    expect(CLOUD_ALTITUDE_BANDS.cumulus.maxBaseM).toBe(2000);
    expect(CLOUD_ALTITUDE_BANDS.altocumulus.minBaseM).toBe(2000);
    expect(CLOUD_ALTITUDE_BANDS.altocumulus.maxBaseM).toBe(6000);
    expect(CLOUD_ALTITUDE_BANDS.cirrus.minBaseM).toBe(6000);
    expect(CLOUD_ALTITUDE_BANDS.cirrus.maxTopM).toBe(10000);
    expect(maxCbTop).toBeGreaterThan(7000);
    expect(maxCbTop).toBeLessThanOrEqual(10000);
  });

  it('keeps cloud world positions anchored to the world and drifting only with wind', () => {
    const layout = buildWorldCloudLayout(4111);
    const sample = layout.anchors[0];
    const t0 = evaluateCloudWorldPos(sample, 0, 0, 450);
    const t1 = evaluateCloudWorldPos(sample, 1200, -600, 450);

    // Height tracks local base ground elevation
    expect(t0.y).toBeCloseTo(450 + sample.baseY, 6);
    expect(t1.y).toBeCloseTo(450 + sample.baseY, 6);

    // Wind shifts coordinates smoothly within wrapped world domain
    expect(t1.x).toBeCloseTo(wrapCloudCoord(sample.x + 1200 * sample.windFactor, CLOUD_DOMAIN_M), 6);
    expect(t1.z).toBeCloseTo(wrapCloudCoord(sample.z - 600 * sample.windFactor, CLOUD_DOMAIN_M), 6);
    expect(Math.abs(t1.x)).toBeLessThanOrEqual(CLOUD_DOMAIN_M * 0.5);
    expect(Math.abs(t1.z)).toBeLessThanOrEqual(CLOUD_DOMAIN_M * 0.5);

    // SkySystem must mount clouds.worldGroup on scene (not camera-following this.group)
    const skySrc = readFileSync(resolve('src/world/sky.ts'), 'utf8');
    expect(skySrc).toContain('scene.add(this.clouds.worldGroup)');
    expect(skySrc).not.toContain('this.group.add(this.dome.mesh, this.stars.group, this.clouds');
  });

  it('raises flight ceiling, camera far plane, sky dome, and stars above 10 km cloud tops', () => {
    expect(computeCloudFlightCeiling(0)).toBeGreaterThanOrEqual(CLOUD_FLIGHT_CEILING_ABOVE_GROUND_M);
    expect(computeCloudFlightCeiling(1400)).toBeGreaterThan(10000 + 1400);

    expect(CLOUD_CAMERA_FAR_M).toBeGreaterThan(SKY_DOME_RADIUS_M);
    expect(SKY_DOME_RADIUS_M).toBeGreaterThan(STAR_FIELD_RADIUS_M);
    expect(STAR_FIELD_RADIUS_M).toBeGreaterThan(CLOUD_FLIGHT_CEILING_ABOVE_GROUND_M);

    const lowCam = resolveCloudCameraNearFar(2);
    const highCam = resolveCloudCameraNearFar(9000);
    expect(lowCam.near).toBeCloseTo(0.55, 4);
    expect(highCam.near).toBeGreaterThan(lowCam.near);
    expect(highCam.far).toBe(CLOUD_CAMERA_FAR_M);

    expect(resolveCloudFlySpeed(140, 0)).toBeCloseTo(140, 3);
    expect(resolveCloudFlySpeed(140, 6000)).toBeGreaterThan(400);
  });

  it('selects near, impostor, and far cloud LOD bands monotonically', () => {
    expect(selectCloudLod(500)).toBe('near');
    expect(selectCloudLod(8000)).toBe('impostor');
    expect(selectCloudLod(20000)).toBe('far');
  });

  it('uses PS1 nearest-filtered textures, instanced puffs/impostors, and Bayer dithering', () => {
    const texSrc = readFileSync(resolve('src/world/sky/cloudTextures.ts'), 'utf8');
    expect(texSrc).toContain('THREE.NearestFilter');
    expect(texSrc).toContain('BAYER4');

    const cloudsSrc = readFileSync(resolve('src/world/sky/clouds.ts'), 'utf8');
    expect(cloudsSrc).toContain('InstancedMesh');
    expect(cloudsSrc).toContain('bayer4');
    expect(cloudsSrc).toContain('depthTest: true');
  });
});
