/**
 * Unified tabbed Options screen shared by Main Menu and Pause Menu.
 * Tabs: Picture, Forest, Graphics, PS1 Filter, Controls.
 * Supports Low/Medium/High presets, Reset to defaults, live preview, keyboard navigation,
 * and compact responsive layout for small laptop screens.
 */

import {
  applyForestPreset,
  applyPreset,
  cloneOptions,
  createDefaultOptions,
  type GameOptions,
  type OptionsPreset,
  type ResolutionOption,
  type ShadowOption,
} from '../storage/optionsStore';

export type OptionsTab = 'picture' | 'forest' | 'graphics' | 'ps1' | 'controls';

export interface OptionsChangeMeta {
  timeChanged?: boolean;
}

export interface OptionsPanelCallbacks {
  onApply: (opts: GameOptions, meta?: OptionsChangeMeta) => void;
  onBack: () => void;
}

const TAB_DEFS: ReadonlyArray<{ id: OptionsTab; label: string }> = [
  { id: 'picture', label: 'Picture' },
  { id: 'forest', label: 'Forest' },
  { id: 'graphics', label: 'Graphics' },
  { id: 'ps1', label: 'PS1 Filter' },
  { id: 'controls', label: 'Controls' },
];

const RESOLUTION_OPTIONS: ReadonlyArray<{ value: ResolutionOption; label: string }> = [
  { value: '400x225', label: '400×225' },
  { value: '560x315', label: '560×315' },
  { value: '640x360', label: '640×360' },
  { value: '960x540', label: '960×540' },
  { value: 'native', label: 'Native' },
];

const SHADOW_OPTIONS: ReadonlyArray<{ value: ShadowOption; label: string }> = [
  { value: 'off', label: 'Off' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'auto', label: 'Auto' },
];

function formatHour(h: number): string {
  const norm = ((h % 24) + 24) % 24;
  const hh = Math.floor(norm);
  const mm = Math.floor((norm - hh) * 60);
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

export class OptionsPanel {
  private readonly el: HTMLElement;
  private readonly bodyEl: HTMLElement;
  private readonly presetBtns = new Map<OptionsPreset, HTMLButtonElement>();
  private readonly tabBtns = new Map<OptionsTab, HTMLButtonElement>();
  private readonly cb: OptionsPanelCallbacks;
  private draft: GameOptions;
  private activeTab: OptionsTab = 'picture';
  private open = false;

  constructor(parent: HTMLElement, initial: GameOptions, cb: OptionsPanelCallbacks) {
    this.draft = cloneOptions(initial);
    this.cb = cb;

    this.el = document.createElement('div');
    this.el.className = 'hidden pointer-events-auto fixed inset-0 z-40 flex items-center justify-center bg-[#0d0c0a]/90 p-4 text-[12px] text-[#e2dac6]';
    this.el.setAttribute('role', 'dialog');
    this.el.setAttribute('aria-modal', 'true');
    this.el.setAttribute('aria-label', 'Options');

    this.el.addEventListener('keydown', (e) => {
      if (!this.open) return;
      if (e.code === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        this.cb.onBack();
      }
    });

    const card = document.createElement('div');
    card.className = 'flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden border border-[#5f5848] bg-[#171511]';

    // Top bar: Title + Presets + Reset
    const header = document.createElement('div');
    header.className = 'flex flex-wrap items-center justify-between gap-3 border-b border-[#383227] bg-[#1b1813] px-5 py-3.5';

    const title = document.createElement('h2');
    title.className = 'text-sm font-bold uppercase tracking-[0.22em] text-[#e8be78]';
    title.textContent = 'Options';

    const topActions = document.createElement('div');
    topActions.className = 'flex flex-wrap items-center gap-1.5';

    const presetLabel = document.createElement('span');
    presetLabel.className = 'mr-1 text-[10px] uppercase tracking-[0.14em] text-[#a8a08d]';
    presetLabel.textContent = 'Preset';
    topActions.appendChild(presetLabel);

    for (const p of ['low', 'medium', 'high'] as const) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = p === 'low' ? 'Low' : p === 'medium' ? 'Medium' : 'High';
      btn.addEventListener('click', () => {
        this.draft = applyPreset(this.draft, p);
        this.emitAndRefresh();
      });
      this.presetBtns.set(p, btn);
      topActions.appendChild(btn);
    }

    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.textContent = 'Reset to defaults';
    resetBtn.className = 'ml-2 cursor-pointer border border-[#544d3e] bg-[#221f19] px-2.5 py-1 text-[10px] uppercase tracking-[0.1em] text-[#c7bfa8] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none';
    resetBtn.addEventListener('click', () => {
      this.draft = createDefaultOptions();
      this.emitAndRefresh({ timeChanged: true });
    });
    topActions.appendChild(resetBtn);

    header.append(title, topActions);
    card.appendChild(header);

    // Tabs bar
    const tabBar = document.createElement('div');
    tabBar.className = 'flex flex-wrap border-b border-[#383227] bg-[#13110d] px-4 pt-2';
    tabBar.setAttribute('role', 'tablist');

    for (const t of TAB_DEFS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = t.label;
      btn.setAttribute('role', 'tab');
      btn.addEventListener('click', () => {
        this.activeTab = t.id;
        this.renderChrome();
        this.renderBody();
      });
      btn.addEventListener('keydown', (e) => {
        if (e.code === 'ArrowRight' || e.code === 'ArrowLeft') {
          e.preventDefault();
          const idx = TAB_DEFS.findIndex((x) => x.id === t.id);
          const nextIdx = (idx + (e.code === 'ArrowRight' ? 1 : -1) + TAB_DEFS.length) % TAB_DEFS.length;
          const next = TAB_DEFS[nextIdx].id;
          this.activeTab = next;
          this.renderChrome();
          this.renderBody();
          this.tabBtns.get(next)?.focus();
        }
      });
      this.tabBtns.set(t.id, btn);
      tabBar.appendChild(btn);
    }
    card.appendChild(tabBar);

    // Scrollable body
    this.bodyEl = document.createElement('div');
    this.bodyEl.className = 'flex min-h-[250px] flex-1 flex-col gap-3.5 overflow-y-auto px-5 py-4';
    card.appendChild(this.bodyEl);

    // Footer
    const footer = document.createElement('div');
    footer.className = 'flex items-center justify-between gap-3 border-t border-[#383227] bg-[#13110d] px-5 py-3';
    const hint = document.createElement('span');
    hint.className = 'text-[10px] text-[#9b9380]';
    hint.textContent = 'Applied live · Saved automatically';
    const backBtn = document.createElement('button');
    backBtn.type = 'button';
    backBtn.textContent = 'Back';
    backBtn.className = 'cursor-pointer border border-[#a88246] bg-[#2f2414] px-6 py-1.5 text-[11px] font-bold uppercase tracking-[0.16em] text-[#f2cf8e] hover:bg-[#3f301b] focus:border-[#e8be78] focus:outline-none';
    backBtn.addEventListener('click', () => this.cb.onBack());
    footer.append(hint, backBtn);
    card.appendChild(footer);

    this.el.appendChild(card);
    parent.appendChild(this.el);

    this.renderChrome();
    this.renderBody();
  }

  private emitAndRefresh(meta?: OptionsChangeMeta): void {
    this.renderChrome();
    this.renderBody();
    this.cb.onApply(cloneOptions(this.draft), meta);
  }

  private emitLive(meta?: OptionsChangeMeta): void {
    this.renderChrome();
    this.cb.onApply(cloneOptions(this.draft), meta);
  }

  private renderChrome(): void {
    for (const [p, btn] of this.presetBtns.entries()) {
      const active = this.draft.preset === p;
      btn.className = active
        ? 'cursor-pointer border border-[#a88246] bg-[#2f2414] px-2.5 py-1 text-[10px] font-bold uppercase tracking-[0.12em] text-[#f2cf8e] focus:outline-none'
        : 'cursor-pointer border border-[#4f483b] bg-[#221f19] px-2.5 py-1 text-[10px] uppercase tracking-[0.12em] text-[#c7bfa8] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none';
    }

    for (const [id, btn] of this.tabBtns.entries()) {
      const active = this.activeTab === id;
      btn.setAttribute('aria-selected', String(active));
      btn.className = active
        ? 'cursor-pointer border border-b-0 border-[#5f5848] bg-[#171511] px-3.5 py-2 text-[11px] font-bold uppercase tracking-[0.12em] text-[#e8be78] focus:outline-none'
        : 'cursor-pointer border border-transparent px-3.5 py-2 text-[11px] uppercase tracking-[0.12em] text-[#a8a08d] hover:text-[#e2dac6] focus:text-[#e8be78] focus:outline-none';
    }
  }

  private makeSliderRow(
    label: string,
    min: number,
    max: number,
    step: number,
    value: number,
    format: (v: number) => string,
    onChange: (v: number) => void,
    disabled = false,
  ): HTMLElement {
    const row = document.createElement('div');
    row.className = `flex flex-col gap-1.5 border border-[#2f2a21] bg-[#12100d] px-3.5 py-2.5 ${disabled ? 'opacity-45' : ''}`;

    const top = document.createElement('div');
    top.className = 'flex items-center justify-between gap-3';
    const lbl = document.createElement('span');
    lbl.className = 'text-[11px] uppercase tracking-[0.1em] text-[#d8d0be]';
    lbl.textContent = label;
    const val = document.createElement('span');
    val.className = 'font-mono text-[11px] tabular-nums text-[#e8be78]';
    val.textContent = format(value);
    top.append(lbl, val);

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(value);
    input.disabled = disabled;
    input.className = 'h-1.5 w-full cursor-pointer accent-[#d8a760] disabled:cursor-not-allowed';
    input.addEventListener('input', () => {
      const next = Number(input.value);
      val.textContent = format(next);
      onChange(next);
    });

    row.append(top, input);
    return row;
  }

  private makeToggleRow(
    label: string,
    checked: boolean,
    onChange: (next: boolean) => void,
    subtitle?: string,
    disabled = false,
  ): HTMLElement {
    const row = document.createElement('div');
    row.className = `flex items-center justify-between gap-4 border border-[#2f2a21] bg-[#12100d] px-3.5 py-2.5 ${disabled ? 'opacity-45' : ''}`;

    const left = document.createElement('div');
    left.className = 'flex flex-col gap-0.5';
    const lbl = document.createElement('span');
    lbl.className = 'text-[11px] uppercase tracking-[0.1em] text-[#d8d0be]';
    lbl.textContent = label;
    left.appendChild(lbl);
    if (subtitle) {
      const sub = document.createElement('span');
      sub.className = 'text-[10px] text-[#9b9380]';
      sub.textContent = subtitle;
      left.appendChild(sub);
    }

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.disabled = disabled;
    btn.setAttribute('aria-pressed', String(checked));
    const paint = (on: boolean) => {
      btn.textContent = on ? 'On' : 'Off';
      btn.className = on
        ? 'min-w-[68px] cursor-pointer border border-[#a88246] bg-[#2f2414] px-3 py-1 text-[10px] font-bold uppercase tracking-[0.14em] text-[#f2cf8e] focus:border-[#e8be78] focus:outline-none disabled:cursor-not-allowed'
        : 'min-w-[68px] cursor-pointer border border-[#544d3e] bg-[#221f19] px-3 py-1 text-[10px] uppercase tracking-[0.14em] text-[#a8a08d] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none disabled:cursor-not-allowed';
    };
    paint(checked);
    btn.addEventListener('click', () => {
      if (disabled) return;
      const next = btn.getAttribute('aria-pressed') !== 'true';
      btn.setAttribute('aria-pressed', String(next));
      paint(next);
      onChange(next);
    });

    row.append(left, btn);
    return row;
  }

  private makeChoiceRow<T extends string>(
    label: string,
    options: ReadonlyArray<{ value: T; label: string }>,
    current: T,
    onSelect: (v: T) => void,
  ): HTMLElement {
    const row = document.createElement('div');
    row.className = 'flex flex-col gap-2 border border-[#2f2a21] bg-[#12100d] px-3.5 py-2.5';

    const lbl = document.createElement('span');
    lbl.className = 'text-[11px] uppercase tracking-[0.1em] text-[#d8d0be]';
    lbl.textContent = label;
    row.appendChild(lbl);

    const group = document.createElement('div');
    group.className = 'flex flex-wrap gap-1.5';
    const btns: Array<{ value: T; el: HTMLButtonElement }> = [];
    const paintAll = (activeVal: T) => {
      for (const b of btns) {
        const active = b.value === activeVal;
        b.el.setAttribute('aria-pressed', String(active));
        b.el.className = active
          ? 'flex-1 min-w-[72px] cursor-pointer border border-[#a88246] bg-[#2f2414] px-2.5 py-1.5 text-[10px] font-bold uppercase tracking-[0.12em] text-[#f2cf8e] focus:border-[#e8be78] focus:outline-none'
          : 'flex-1 min-w-[72px] cursor-pointer border border-[#4f483b] bg-[#221f19] px-2.5 py-1.5 text-[10px] uppercase tracking-[0.12em] text-[#c7bfa8] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none';
      }
    };

    for (const opt of options) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = opt.label;
      b.addEventListener('click', () => {
        paintAll(opt.value);
        onSelect(opt.value);
      });
      btns.push({ value: opt.value, el: b });
      group.appendChild(b);
    }
    paintAll(current);
    row.appendChild(group);
    return row;
  }

  private renderBody(): void {
    this.bodyEl.innerHTML = '';

    if (this.activeTab === 'picture') {
      const p = this.draft.picture;
      this.bodyEl.append(
        this.makeSliderRow('Exposure', 0.6, 1.6, 0.02, p.exposure, (v) => `${v.toFixed(2)}×`, (v) => {
          p.exposure = v;
          this.emitLive();
        }),
        this.makeSliderRow('Saturation', 0.5, 1.8, 0.02, p.saturation, (v) => `${Math.round(v * 100)}%`, (v) => {
          p.saturation = v;
          this.emitLive();
        }),
        this.makeSliderRow('Ambient Light', 0.4, 1.8, 0.05, p.ambient, (v) => `${Math.round(v * 100)}%`, (v) => {
          p.ambient = v;
          this.emitLive();
        }),
        this.makeSliderRow('Sun Light', 0.4, 1.8, 0.05, p.sun, (v) => `${Math.round(v * 100)}%`, (v) => {
          p.sun = v;
          this.emitLive();
        }),
        this.makeSliderRow('Fog Density', 0.3, 2.0, 0.05, p.fog, (v) => `${v.toFixed(2)}×`, (v) => {
          p.fog = v;
          this.emitLive();
        }),
        this.makeSliderRow('Clouds', 0.0, 1.0, 0.02, p.clouds, (v) => `${Math.round(v * 100)}%`, (v) => {
          p.clouds = v;
          this.emitLive();
        }),
        this.makeSliderRow('Time of Day', 0.0, 23.95, 0.05, p.timeHour, (v) => formatHour(v), (v) => {
          p.timeHour = v;
          this.emitLive({ timeChanged: true });
        }),
      );
      return;
    }

    if (this.activeTab === 'forest') {
      const f = this.draft.forest;
      const note = document.createElement('div');
      note.className = 'text-[10px] leading-relaxed text-[#9b9380]';
      note.textContent =
        'Adjusts level-of-detail distances and procedural undergrowth density. Individual baked trees never move or disappear.';

      this.bodyEl.append(
        this.makeChoiceRow<OptionsPreset>(
          'Forest Quality Preset',
          [
            { value: 'low', label: 'Low' },
            { value: 'medium', label: 'Medium' },
            { value: 'high', label: 'High' },
          ],
          (f.quality === 'custom' ? 'medium' : f.quality) as OptionsPreset,
          (preset) => {
            this.draft = applyForestPreset(this.draft, preset);
            this.emitAndRefresh();
          },
        ),
        this.makeSliderRow('Full-Tree Distance', 60, 250, 5, f.fullTreeDistM, (v) => `${Math.round(v)} m`, (v) => {
          f.fullTreeDistM = v;
          if (f.billboardDistM < v + 60) f.billboardDistM = Math.min(900, v + 60);
          f.quality = 'custom';
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        this.makeSliderRow('Billboard Distance', 500, 900, 10, f.billboardDistM, (v) => `${Math.round(v)} m`, (v) => {
          f.billboardDistM = Math.max(500, f.fullTreeDistM + 60, v);
          if (f.farForestDistM < f.billboardDistM + 150) f.farForestDistM = Math.min(8000, f.billboardDistM + 150);
          f.quality = 'custom';
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        this.makeSliderRow('Far Forest Distance', 800, 8000, 50, f.farForestDistM, (v) => `${Math.round(v)} m`, (v) => {
          f.farForestDistM = Math.max(f.billboardDistM + 150, v);
          f.quality = 'custom';
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        this.makeSliderRow('Undergrowth Density', 0.0, 1.5, 0.05, f.undergrowthDensity, (v) => `${Math.round(v * 100)}%`, (v) => {
          f.undergrowthDensity = v;
          f.quality = 'custom';
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        note,
      );
      return;
    }

    if (this.activeTab === 'graphics') {
      const g = this.draft.graphics;
      this.bodyEl.append(
        this.makeSliderRow('View Distance', 800, 8000, 100, g.viewDistanceM, (v) => `${Math.round(v)} m`, (v) => {
          g.viewDistanceM = v;
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        this.makeChoiceRow<ShadowOption>('Shadow Quality', SHADOW_OPTIONS, g.shadows, (v) => {
          g.shadows = v;
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        (() => {
          const hint = document.createElement('p');
          hint.className = 'text-[10px] leading-snug text-[#9a927f] -mt-1.5';
          hint.textContent = 'Low 1 km · Medium 1.5 km · High 2 km · Auto 1–2 km (sun and moon shadows).';
          return hint;
        })(),
        this.makeChoiceRow<ResolutionOption>('Resolution', RESOLUTION_OPTIONS, g.resolution, (v) => {
          g.resolution = v;
          this.draft.preset = 'custom';
          this.emitLive();
        }),
        this.makeToggleRow(
          'Show FPS',
          g.showFps,
          (on) => {
            g.showFps = on;
            this.emitLive();
          },
          'Minimal frame-rate readout during play (off by default).',
        ),
        this.makeToggleRow(
          'Outside landscape',
          g.outsideLandscape,
          (on) => {
            g.outsideLandscape = on;
            this.emitLive();
          },
          'Low-poly distant hills, rivers, and horizon trees beyond the border.',
        ),
      );
      return;
    }

    if (this.activeTab === 'ps1') {
      const p = this.draft.ps1;
      const disabled = !p.enabled;
      this.bodyEl.append(
        this.makeToggleRow(
          'PS1 Filter',
          p.enabled,
          (on) => {
            p.enabled = on;
            this.emitAndRefresh();
          },
          'Master toggle for dithering, color quantization, vertex snap, and affine warp.',
        ),
        this.makeSliderRow(
          'Dither Strength',
          0.0,
          1.0,
          0.02,
          p.ditherStrength,
          (v) => `${Math.round(v * 100)}%`,
          (v) => {
            p.ditherStrength = v;
            this.emitLive();
          },
          disabled,
        ),
        this.makeSliderRow(
          'Color Depth',
          4,
          8,
          1,
          p.colorDepthBits,
          (v) => `${Math.round(v)}-bit`,
          (v) => {
            p.colorDepthBits = Math.round(v);
            this.emitLive();
          },
          disabled,
        ),
        this.makeToggleRow(
          'Vertex Snap',
          p.vertexSnap,
          (on) => {
            p.vertexSnap = on;
            this.emitLive();
          },
          undefined,
          disabled,
        ),
        this.makeToggleRow(
          'Affine Texture Warp',
          p.affineWarp,
          (on) => {
            p.affineWarp = on;
            this.emitLive();
          },
          undefined,
          disabled,
        ),
      );
      return;
    }

    // Controls tab
    const c = this.draft.controls;
    const keysBox = document.createElement('div');
    keysBox.className = 'flex flex-col gap-2 border border-[#2f2a21] bg-[#12100d] px-3.5 py-3';
    const keysTitle = document.createElement('div');
    keysTitle.className = 'text-[10px] uppercase tracking-[0.14em] text-[#a8a08d]';
    keysTitle.textContent = 'Controls';
    const grid = document.createElement('div');
    grid.className = 'grid grid-cols-1 gap-x-6 gap-y-1.5 text-[11px] sm:grid-cols-2';
    const bindings: ReadonlyArray<[string, string]> = [
      ['WASD', 'Move'],
      ['Shift', 'Crouch / Descend'],
      ['Space', 'Jump / Ascend'],
      ['Ctrl / W×2', 'Run / Fast swim'],
      ['F', 'Fly toggle'],
      ['Esc', 'Pause'],
    ];
    for (const [k, desc] of bindings) {
      const item = document.createElement('div');
      item.className = 'flex items-center justify-between gap-2';
      const kEl = document.createElement('span');
      kEl.className = 'font-mono text-[#e8be78]';
      kEl.textContent = k;
      const dEl = document.createElement('span');
      dEl.className = 'text-[#c7bfa8]';
      dEl.textContent = desc;
      item.append(kEl, dEl);
      grid.appendChild(item);
    }
    keysBox.append(keysTitle, grid);

    this.bodyEl.append(
      this.makeSliderRow('Mouse Sensitivity', 0.3, 2.5, 0.05, c.mouseSensitivity, (v) => `${v.toFixed(2)}×`, (v) => {
        c.mouseSensitivity = v;
        this.emitLive();
      }),
      this.makeSliderRow('Volume', 0.0, 1.0, 0.02, c.volume, (v) => `${Math.round(v * 100)}%`, (v) => {
        c.volume = v;
        this.emitLive();
      }),
      keysBox,
    );
  }

  isOpen(): boolean {
    return this.open;
  }

  show(current: GameOptions, liveTimeHour?: number): void {
    this.open = true;
    this.draft = cloneOptions(current);
    if (typeof liveTimeHour === 'number' && Number.isFinite(liveTimeHour)) {
      this.draft.picture.timeHour = ((liveTimeHour % 24) + 24) % 24;
    }
    this.el.classList.remove('hidden');
    this.renderChrome();
    this.renderBody();
  }

  hide(): void {
    this.open = false;
    this.el.classList.add('hidden');
  }

  dispose(): void {
    this.el.remove();
  }
}
