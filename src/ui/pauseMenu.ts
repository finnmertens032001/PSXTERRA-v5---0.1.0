/**
 * Minimal retro Pause Menu overlay toggled with Esc or pointer lock release.
 * Provides Resume, Options, Save, Load, Quit to Map Selector, and Quit to Map Generator,
 * with inline save-name prompt and unsaved-changes confirmation (no window.alert/confirm).
 */

export type PauseAction = 'load' | 'quitMaps' | 'quitGenerator';

export interface PauseMenuCallbacks {
  onResume: () => void;
  onOptions: () => void;
  onSave: (nameOverride?: string) => Promise<{ ok: boolean; message: string; needsName?: boolean }>;
  onLoad: () => void;
  onQuitToMaps: () => void;
  onQuitToGenerator: () => void;
  isDirty: () => boolean;
  getDefaultSaveName: () => string;
  hasSavedId: () => boolean;
}

type PauseSubView = 'main' | 'saveName' | 'unsaved';

export class PauseMenu {
  private readonly el: HTMLElement;
  private readonly subtitleEl: HTMLElement;
  private readonly statusEl: HTMLElement;
  private readonly mainView: HTMLElement;
  private readonly saveNameView: HTMLElement;
  private readonly saveNameInput: HTMLInputElement;
  private readonly unsavedView: HTMLElement;
  private readonly unsavedText: HTMLElement;
  private readonly mainButtons: HTMLButtonElement[] = [];
  private readonly cb: PauseMenuCallbacks;

  private open = false;
  private busy = false;
  private subView: PauseSubView = 'main';
  private pendingAction: PauseAction | null = null;
  private afterSaveAction: PauseAction | null = null;

  constructor(parent: HTMLElement, cb: PauseMenuCallbacks) {
    this.cb = cb;

    this.el = document.createElement('div');
    this.el.className = 'hidden pointer-events-auto fixed inset-0 z-35 flex items-center justify-center bg-[#0d0c0a]/80 p-4 text-[#e2dac6]';
    this.el.setAttribute('role', 'dialog');
    this.el.setAttribute('aria-modal', 'true');
    this.el.setAttribute('aria-label', 'Pause Menu');

    this.el.addEventListener('keydown', (e) => {
      if (!this.open) return;
      if (e.code === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        if (this.subView !== 'main') {
          this.setSubView('main');
          return;
        }
        if (!this.busy) this.cb.onResume();
        return;
      }
      if (this.subView === 'main' && (e.code === 'ArrowDown' || e.code === 'ArrowUp')) {
        e.preventDefault();
        e.stopPropagation();
        const dir = e.code === 'ArrowDown' ? 1 : -1;
        const idx = this.mainButtons.indexOf(document.activeElement as HTMLButtonElement);
        const nextIdx =
          idx < 0
            ? (dir > 0 ? 0 : this.mainButtons.length - 1)
            : (idx + dir + this.mainButtons.length) % this.mainButtons.length;
        this.mainButtons[nextIdx]?.focus();
      }
    });

    const card = document.createElement('div');
    card.className = 'flex max-h-[90vh] w-full max-w-sm flex-col gap-5 overflow-y-auto border border-[#5f5848] bg-[#171511] px-7 py-7';

    // Header
    const header = document.createElement('div');
    header.className = 'flex flex-col gap-1 border-b border-[#383227] pb-3.5 text-center';
    const title = document.createElement('h2');
    title.className = 'text-base font-bold uppercase tracking-[0.22em] text-[#e8be78]';
    title.textContent = 'Paused';
    this.subtitleEl = document.createElement('div');
    this.subtitleEl.className = 'truncate text-[11px] text-[#a8a08d]';
    header.append(title, this.subtitleEl);
    card.appendChild(header);

    // Main menu buttons
    this.mainView = document.createElement('div');
    this.mainView.className = 'flex flex-col gap-2';

    const makeBtn = (label: string, primary: boolean, onClick: () => void) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = label;
      b.className = primary
        ? 'w-full cursor-pointer border border-[#a88246] bg-[#2f2414] py-2.5 text-[12px] font-bold uppercase tracking-[0.16em] text-[#f2cf8e] hover:bg-[#3f301b] focus:border-[#e8be78] focus:outline-none disabled:cursor-not-allowed disabled:opacity-50'
        : 'w-full cursor-pointer border border-[#544d3e] bg-[#221f19] py-2.5 text-[11px] uppercase tracking-[0.16em] text-[#e2dac6] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none disabled:cursor-not-allowed disabled:opacity-50';
      b.addEventListener('click', onClick);
      this.mainButtons.push(b);
      return b;
    };

    const resumeBtn = makeBtn('Resume', true, () => {
      if (!this.busy) this.cb.onResume();
    });
    const optionsBtn = makeBtn('Options', false, () => {
      if (!this.busy) this.cb.onOptions();
    });
    const saveBtn = makeBtn('Save', false, () => {
      if (!this.busy) void this.handleSaveClick(null);
    });
    const loadBtn = makeBtn('Load', false, () => {
      if (!this.busy) this.requestAction('load');
    });
    const quitMapsBtn = makeBtn('Quit to Map Selector', false, () => {
      if (!this.busy) this.requestAction('quitMaps');
    });
    const quitGenBtn = makeBtn('Quit to Map Generator', false, () => {
      if (!this.busy) this.requestAction('quitGenerator');
    });

    this.mainView.append(resumeBtn, optionsBtn, saveBtn, loadBtn, quitMapsBtn, quitGenBtn);
    card.appendChild(this.mainView);

    // Inline save name prompt
    this.saveNameView = document.createElement('div');
    this.saveNameView.className = 'hidden flex-col gap-3';
    const saveLabel = document.createElement('label');
    saveLabel.className = 'flex flex-col gap-1.5 text-[10px] uppercase tracking-[0.14em] text-[#a8a08d]';
    saveLabel.textContent = 'Save name';
    this.saveNameInput = document.createElement('input');
    this.saveNameInput.type = 'text';
    this.saveNameInput.maxLength = 64;
    this.saveNameInput.className = 'w-full border border-[#544d3e] bg-[#11100c] px-3 py-2 text-[12px] text-[#e2dac6] focus:border-[#e8be78] focus:outline-none';
    this.saveNameInput.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') {
        e.preventDefault();
        void this.confirmSaveName();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        this.setSubView('main');
      }
    });
    saveLabel.appendChild(this.saveNameInput);

    const saveRow = document.createElement('div');
    saveRow.className = 'flex gap-2';
    const saveConfirmBtn = document.createElement('button');
    saveConfirmBtn.type = 'button';
    saveConfirmBtn.textContent = 'Save';
    saveConfirmBtn.className = 'flex-1 cursor-pointer border border-[#a88246] bg-[#2f2414] py-2 text-[11px] font-bold uppercase tracking-[0.14em] text-[#f2cf8e] hover:bg-[#3f301b] focus:border-[#e8be78] focus:outline-none';
    saveConfirmBtn.addEventListener('click', () => void this.confirmSaveName());
    const saveCancelBtn = document.createElement('button');
    saveCancelBtn.type = 'button';
    saveCancelBtn.textContent = 'Cancel';
    saveCancelBtn.className = 'flex-1 cursor-pointer border border-[#544d3e] bg-[#221f19] py-2 text-[11px] uppercase tracking-[0.14em] text-[#e2dac6] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none';
    saveCancelBtn.addEventListener('click', () => {
      this.afterSaveAction = null;
      this.setSubView('main');
    });
    saveRow.append(saveConfirmBtn, saveCancelBtn);
    this.saveNameView.append(saveLabel, saveRow);
    card.appendChild(this.saveNameView);

    // Inline unsaved-changes confirmation view
    this.unsavedView = document.createElement('div');
    this.unsavedView.className = 'hidden flex-col gap-3';
    this.unsavedText = document.createElement('p');
    this.unsavedText.className = 'text-[12px] leading-relaxed text-[#e2dac6]';
    this.unsavedText.textContent = 'You have unsaved changes. Save before continuing?';

    const uBtns = document.createElement('div');
    uBtns.className = 'flex flex-col gap-2';
    const saveContinueBtn = document.createElement('button');
    saveContinueBtn.type = 'button';
    saveContinueBtn.textContent = 'Save & Continue';
    saveContinueBtn.className = 'w-full cursor-pointer border border-[#a88246] bg-[#2f2414] py-2 text-[11px] font-bold uppercase tracking-[0.14em] text-[#f2cf8e] hover:bg-[#3f301b] focus:border-[#e8be78] focus:outline-none';
    saveContinueBtn.addEventListener('click', () => {
      const act = this.pendingAction;
      this.pendingAction = null;
      if (act) void this.handleSaveClick(act);
    });

    const discardBtn = document.createElement('button');
    discardBtn.type = 'button';
    discardBtn.textContent = 'Discard & Continue';
    discardBtn.className = 'w-full cursor-pointer border border-[#7c4d41] bg-[#2d1c17] py-2 text-[11px] uppercase tracking-[0.14em] text-[#edb3a4] hover:bg-[#3d251e] focus:border-[#e89882] focus:outline-none';
    discardBtn.addEventListener('click', () => {
      const act = this.pendingAction;
      this.pendingAction = null;
      this.setSubView('main');
      if (act) this.runAction(act);
    });

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.className = 'w-full cursor-pointer border border-[#544d3e] bg-[#221f19] py-2 text-[11px] uppercase tracking-[0.14em] text-[#e2dac6] hover:bg-[#312c22] focus:border-[#a88246] focus:outline-none';
    cancelBtn.addEventListener('click', () => {
      this.pendingAction = null;
      this.setSubView('main');
    });

    uBtns.append(saveContinueBtn, discardBtn, cancelBtn);
    this.unsavedView.append(this.unsavedText, uBtns);
    card.appendChild(this.unsavedView);

    // Status line
    this.statusEl = document.createElement('div');
    this.statusEl.className = 'min-h-[16px] text-center text-[11px] text-[#a8a08d]';
    card.appendChild(this.statusEl);

    this.el.appendChild(card);
    parent.appendChild(this.el);
  }

  private setSubView(view: PauseSubView): void {
    this.subView = view;
    this.mainView.classList.toggle('hidden', view !== 'main');
    this.mainView.classList.toggle('flex', view === 'main');
    this.saveNameView.classList.toggle('hidden', view !== 'saveName');
    this.saveNameView.classList.toggle('flex', view === 'saveName');
    this.unsavedView.classList.toggle('hidden', view !== 'unsaved');
    this.unsavedView.classList.toggle('flex', view === 'unsaved');
    if (view === 'main') {
      this.mainButtons[0]?.focus();
    } else if (view === 'saveName') {
      this.saveNameInput.focus();
      this.saveNameInput.select();
    }
  }

  private setStatus(msg: string, tone: 'neutral' | 'ok' | 'err' = 'neutral'): void {
    this.statusEl.textContent = msg;
    this.statusEl.className =
      tone === 'ok'
        ? 'min-h-[16px] text-center text-[11px] text-[#9ec47c]'
        : tone === 'err'
          ? 'min-h-[16px] text-center text-[11px] text-[#e08b75]'
          : 'min-h-[16px] text-center text-[11px] text-[#a8a08d]';
  }

  private setBusy(busy: boolean): void {
    this.busy = busy;
    for (const b of this.mainButtons) b.disabled = busy;
  }

  private runAction(action: PauseAction): void {
    if (action === 'load') this.cb.onLoad();
    else if (action === 'quitMaps') this.cb.onQuitToMaps();
    else this.cb.onQuitToGenerator();
  }

  private requestAction(action: PauseAction): void {
    if (!this.cb.isDirty()) {
      this.runAction(action);
      return;
    }
    this.pendingAction = action;
    const label =
      action === 'load'
        ? 'loading another map'
        : action === 'quitMaps'
          ? 'quitting to the map selector'
          : 'quitting to the map generator';
    this.unsavedText.textContent = `You have unsaved changes. Save before ${label}?`;
    this.setSubView('unsaved');
  }

  private async handleSaveClick(thenAction: PauseAction | null): Promise<void> {
    if (!this.cb.hasSavedId()) {
      this.afterSaveAction = thenAction;
      this.saveNameInput.value = this.cb.getDefaultSaveName();
      this.setSubView('saveName');
      return;
    }
    await this.performSave(undefined, thenAction);
  }

  private async confirmSaveName(): Promise<void> {
    const name = this.saveNameInput.value.trim() || this.cb.getDefaultSaveName();
    const act = this.afterSaveAction;
    this.afterSaveAction = null;
    this.setSubView('main');
    await this.performSave(name, act);
  }

  private async performSave(nameOverride: string | undefined, thenAction: PauseAction | null): Promise<void> {
    this.setBusy(true);
    this.setStatus('Saving...');
    try {
      const res = await this.cb.onSave(nameOverride);
      if (res.needsName) {
        this.afterSaveAction = thenAction;
        this.saveNameInput.value = this.cb.getDefaultSaveName();
        this.setSubView('saveName');
        this.setStatus('');
        return;
      }
      this.setStatus(res.message, res.ok ? 'ok' : 'err');
      if (res.ok && thenAction) {
        this.runAction(thenAction);
      }
    } finally {
      this.setBusy(false);
    }
  }

  isOpen(): boolean {
    return this.open;
  }

  show(mapLabel?: string): void {
    this.open = true;
    this.pendingAction = null;
    this.afterSaveAction = null;
    this.subtitleEl.textContent = mapLabel ?? '';
    this.subtitleEl.classList.toggle('hidden', !mapLabel);
    this.setStatus(this.cb.isDirty() ? 'Unsaved changes' : '');
    this.el.classList.remove('hidden');
    this.setSubView('main');
  }

  hide(): void {
    this.open = false;
    this.pendingAction = null;
    this.afterSaveAction = null;
    this.el.classList.add('hidden');
  }

  dispose(): void {
    this.el.remove();
  }
}
