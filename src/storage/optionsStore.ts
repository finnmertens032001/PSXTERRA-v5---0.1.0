/**
 * Persistent user Options stored in localStorage covering all 5 tabs:
 * Picture, Forest, Graphics, PS1 filter, and Controls, plus Low/Medium/High presets.
 */

import type { ShadowQualityOption } from '../world/shadowSystem';

export type OptionsPreset = 'low' | 'medium' | 'high';
export type OptionsPresetState = OptionsPreset | 'custom';
export type ShadowOption = ShadowQualityOption;
export type ResolutionOption = '400x225' | '560x315' | '640x360' | '960x540' | 'native';

export interface PictureOptions {
  exposure: number;    // 0.6 .. 1.6
  saturation: number;  // 0.5 .. 1.8
  ambient: number;     // 0.4 .. 1.8
  sun: number;         // 0.4 .. 1.8
  fog: number;         // 0.3 .. 2.0
  clouds: number;      // 0.0 .. 1.0
  timeHour: number;    // 0.0 .. 24.0
}

export interface ForestOptions {
  quality: OptionsPresetState;
  fullTreeDistM: number;      // 60 .. 250
  billboardDistM: number;     // 500 .. 900
  farForestDistM: number;     // 800 .. 8000
  undergrowthDensity: number; // 0.0 .. 1.5
}

export interface GraphicsOptions {
  viewDistanceM: number;        // 800 .. 8000
  shadows: ShadowOption;
  resolution: ResolutionOption;
  showFps: boolean;
  outsideLandscape: boolean;
}

export interface Ps1Options {
  enabled: boolean;
  ditherStrength: number;  // 0.0 .. 1.0
  colorDepthBits: number;  // 4 .. 8
  vertexSnap: boolean;
  affineWarp: boolean;
}

export interface ControlsOptions {
  mouseSensitivity: number; // 0.3 .. 2.5
  volume: number;           // 0.0 .. 1.0
}

export interface GameOptions {
  preset: OptionsPresetState;
  picture: PictureOptions;
  forest: ForestOptions;
  graphics: GraphicsOptions;
  ps1: Ps1Options;
  controls: ControlsOptions;
}

const STORAGE_KEY = 'rtw_psx_options_v3';
const LEGACY_V2_KEY = 'rtw_psx_options_v2';

/** Keeps default fog start at ~800 m for the 6600 m default view distance (~2x farther than 400/3300 m). */
export const FOG_START_RATIO = 800 / 6600;
export const MAX_VIEW_DISTANCE_M = 8000;

export const FOREST_PRESETS: Record<OptionsPreset, Omit<ForestOptions, 'quality'>> = {
  low: {
    fullTreeDistM: 100,
    billboardDistM: 500,
    farForestDistM: 3600,
    undergrowthDensity: 0.45,
  },
  medium: {
    fullTreeDistM: 150,
    billboardDistM: 500,
    farForestDistM: 6600,
    undergrowthDensity: 1.0,
  },
  high: {
    fullTreeDistM: 210,
    billboardDistM: 720,
    farForestDistM: 8000,
    undergrowthDensity: 1.35,
  },
};

export const PRESET_OPTIONS: Record<OptionsPreset, Pick<GameOptions, 'forest' | 'graphics'>> = {
  low: {
    forest: { quality: 'low', ...FOREST_PRESETS.low },
    graphics: {
      viewDistanceM: 3600,
      shadows: 'low',
      resolution: '400x225',
      showFps: false,
      outsideLandscape: true,
    },
  },
  medium: {
    forest: { quality: 'medium', ...FOREST_PRESETS.medium },
    graphics: {
      viewDistanceM: 6600,
      shadows: 'medium',
      resolution: '640x360',
      showFps: false,
      outsideLandscape: true,
    },
  },
  high: {
    forest: { quality: 'high', ...FOREST_PRESETS.high },
    graphics: {
      viewDistanceM: 8000,
      shadows: 'high',
      resolution: '960x540',
      showFps: false,
      outsideLandscape: true,
    },
  },
};

export function createDefaultOptions(): GameOptions {
  return {
    preset: 'medium',
    picture: {
      exposure: 1.04,
      saturation: 1.24,
      ambient: 1.0,
      sun: 1.0,
      fog: 1.0,
      clouds: 0.4,
      timeHour: 10.5,
    },
    forest: {
      quality: 'medium',
      ...FOREST_PRESETS.medium,
    },
    graphics: {
      viewDistanceM: 6600,
      shadows: 'medium',
      resolution: '640x360',
      showFps: false,
      outsideLandscape: true,
    },
    ps1: {
      enabled: true,
      ditherStrength: 0.28,
      colorDepthBits: 6,
      vertexSnap: false,
      affineWarp: false,
    },
    controls: {
      mouseSensitivity: 1.0,
      volume: 0.45,
    },
  };
}

export const DEFAULT_OPTIONS: GameOptions = createDefaultOptions();

export function cloneOptions(o: GameOptions): GameOptions {
  return {
    preset: o.preset,
    picture: { ...o.picture },
    forest: { ...o.forest },
    graphics: { ...o.graphics },
    ps1: { ...o.ps1 },
    controls: { ...o.controls },
  };
}

export function applyPreset(current: GameOptions, preset: OptionsPreset): GameOptions {
  const p = PRESET_OPTIONS[preset];
  return {
    preset,
    picture: { ...current.picture },
    forest: { ...p.forest },
    graphics: {
      ...p.graphics,
      showFps: current.graphics.showFps,
      outsideLandscape: current.graphics.outsideLandscape,
    },
    ps1: { ...current.ps1 },
    controls: { ...current.controls },
  };
}

export function applyForestPreset(current: GameOptions, preset: OptionsPreset): GameOptions {
  return {
    ...cloneOptions(current),
    preset: 'custom',
    forest: {
      quality: preset,
      ...FOREST_PRESETS[preset],
    },
  };
}

function clampNum(v: unknown, min: number, max: number, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
}

function isPresetState(v: unknown): v is OptionsPresetState {
  return v === 'low' || v === 'medium' || v === 'high' || v === 'custom';
}

function normalizeShadowOption(v: unknown, fallback: ShadowOption): ShadowOption {
  if (v === 'off' || v === 'low' || v === 'medium' || v === 'high' || v === 'auto') {
    return v;
  }
  // Migrate legacy saved shadow settings to real multi-tier shadow quality presets
  if (v === 'blob') return 'medium';
  if (v === 'real') return 'high';
  return fallback;
}

function isResolution(v: unknown): v is ResolutionOption {
  return v === '400x225' || v === '560x315' || v === '640x360' || v === '960x540' || v === 'native';
}

export function resolveResolutionSize(
  res: ResolutionOption,
  viewportW: number,
  viewportH: number,
): { w: number; h: number } {
  if (res === 'native') {
    return {
      w: Math.max(320, Math.round(viewportW)),
      h: Math.max(180, Math.round(viewportH)),
    };
  }
  const [wStr, hStr] = res.split('x');
  return { w: Number(wStr) || 640, h: Number(hStr) || 360 };
}

function parseStoredOptions(raw: string, def: GameOptions, migrateV2Defaults: boolean): GameOptions {
  const parsed = JSON.parse(raw) as Partial<GameOptions>;
  const pic = parsed.picture;
  const fo = parsed.forest;
  const gr = parsed.graphics;
  const ps = parsed.ps1;
  const ct = parsed.controls;

  let farForest = fo?.farForestDistM;
  let viewDist = gr?.viewDistanceM;
  if (migrateV2Defaults) {
    // Upgrade untouched old preset defaults to the new doubled fog/view distance while keeping custom values
    if (farForest === 1800) farForest = 3600;
    else if (farForest === 3400) farForest = 6600;
    else if (farForest === 4600) farForest = 8000;

    if (viewDist === 1800) viewDist = 3600;
    else if (viewDist === 3300) viewDist = 6600;
    else if (viewDist === 4500) viewDist = 8000;
  }

  return {
    preset: isPresetState(parsed.preset) ? parsed.preset : def.preset,
    picture: {
      exposure: clampNum(pic?.exposure, 0.6, 1.6, def.picture.exposure),
      saturation: clampNum(pic?.saturation, 0.5, 1.8, def.picture.saturation),
      ambient: clampNum(pic?.ambient, 0.4, 1.8, def.picture.ambient),
      sun: clampNum(pic?.sun, 0.4, 1.8, def.picture.sun),
      fog: clampNum(pic?.fog, 0.3, 2.0, def.picture.fog),
      clouds: clampNum(pic?.clouds, 0.0, 1.0, def.picture.clouds),
      timeHour: clampNum(pic?.timeHour, 0.0, 24.0, def.picture.timeHour),
    },
    forest: {
      quality: isPresetState(fo?.quality) ? fo.quality : def.forest.quality,
      fullTreeDistM: clampNum(fo?.fullTreeDistM, 60, 250, def.forest.fullTreeDistM),
      billboardDistM: clampNum(fo?.billboardDistM, 500, 900, def.forest.billboardDistM),
      farForestDistM: clampNum(farForest, 800, MAX_VIEW_DISTANCE_M, def.forest.farForestDistM),
      undergrowthDensity: clampNum(fo?.undergrowthDensity, 0.0, 1.5, def.forest.undergrowthDensity),
    },
    graphics: {
      viewDistanceM: clampNum(viewDist, 800, MAX_VIEW_DISTANCE_M, def.graphics.viewDistanceM),
      shadows: normalizeShadowOption(gr?.shadows, def.graphics.shadows),
      resolution: isResolution(gr?.resolution) ? gr.resolution : def.graphics.resolution,
      showFps: typeof gr?.showFps === 'boolean' ? gr.showFps : def.graphics.showFps,
      outsideLandscape: typeof gr?.outsideLandscape === 'boolean' ? gr.outsideLandscape : def.graphics.outsideLandscape,
    },
    ps1: {
      enabled: typeof ps?.enabled === 'boolean' ? ps.enabled : def.ps1.enabled,
      ditherStrength: clampNum(ps?.ditherStrength, 0.0, 1.0, def.ps1.ditherStrength),
      colorDepthBits: Math.round(clampNum(ps?.colorDepthBits, 4, 8, def.ps1.colorDepthBits)),
      vertexSnap: typeof ps?.vertexSnap === 'boolean' ? ps.vertexSnap : def.ps1.vertexSnap,
      affineWarp: typeof ps?.affineWarp === 'boolean' ? ps.affineWarp : def.ps1.affineWarp,
    },
    controls: {
      mouseSensitivity: clampNum(ct?.mouseSensitivity, 0.3, 2.5, def.controls.mouseSensitivity),
      volume: clampNum(ct?.volume, 0.0, 1.0, def.controls.volume),
    },
  };
}

export function loadOptions(): GameOptions {
  const def = createDefaultOptions();
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      return parseStoredOptions(raw, def, false);
    }

    // One-time migration from v2 options key: keeps custom tweaks while doubling untouched default fog/view distance
    const legacyV2 = localStorage.getItem(LEGACY_V2_KEY);
    if (legacyV2) {
      const migrated = parseStoredOptions(legacyV2, def, true);
      saveOptions(migrated);
      return migrated;
    }

    // One-time migration from legacy v1 options key if present
    const legacyRaw = localStorage.getItem('rtw_psx_options_v1');
    if (legacyRaw) {
      const legacy = JSON.parse(legacyRaw) as {
        quality?: OptionsPreset;
        mouseSensitivity?: number;
        volume?: number;
      };
      const base =
        legacy.quality === 'low' || legacy.quality === 'high' || legacy.quality === 'medium'
          ? applyPreset(def, legacy.quality)
          : def;
      base.controls.mouseSensitivity = clampNum(legacy.mouseSensitivity, 0.3, 2.5, def.controls.mouseSensitivity);
      base.controls.volume = clampNum(legacy.volume, 0.0, 1.0, def.controls.volume);
      return base;
    }
  } catch {
    // Fallback to defaults
  }
  return def;
}

export function saveOptions(opts: GameOptions): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(opts));
  } catch {
    // Ignore storage quota errors
  }
}
