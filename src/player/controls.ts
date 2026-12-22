/**
 * First-person pointer-lock controls:
 * - WASD / Arrows: move
 * - Shift: crouch (descend when flying or swimming)
 * - Space: jump (ascend when flying or swimming)
 * - Ctrl or double-tap W: run (fast swim in water)
 * - F: fly toggle
 * - Esc: pause menu
 * Clears stuck inputs cleanly on blur/visibilitychange/pointer lock release.
 */

export interface InputState {
  forward: boolean;
  back: boolean;
  left: boolean;
  right: boolean;
  crouch: boolean;
  run: boolean;
  jump: boolean;
  swimSprint: boolean;
}

const DOUBLE_TAP_WINDOW_MS = 280;

export type HotkeyName = 'fly' | 'pause' | 'biomes';

export class PlayerControls {
  private readonly domElement: HTMLElement;
  private readonly listeners = new Map<HotkeyName, Set<() => void>>();
  private readonly onLockChangeCb?: (locked: boolean) => void;
  yaw = -0.35;
  pitch = -0.08;
  flyMode = false;
  isLocked = false;
  sensitivity = 1.0;
  enabled = true;
  readonly input: InputState = {
    forward: false,
    back: false,
    left: false,
    right: false,
    crouch: false,
    run: false,
    jump: false,
    swimSprint: false,
  };
  private ctrlHeld = false;
  private doubleTapRun = false;
  private lastForwardTapMs = 0;

  private readonly handleKeyDown: (e: KeyboardEvent) => void;
  private readonly handleKeyUp: (e: KeyboardEvent) => void;
  private readonly handleMouseMove: (e: MouseEvent) => void;
  private readonly handlePointerLockChange: () => void;
  private readonly handleClear: () => void;
  private readonly handleClick: () => void;

  constructor(domElement: HTMLElement, onLockChange?: (locked: boolean) => void) {
    this.domElement = domElement;
    this.onLockChangeCb = onLockChange;

    this.handleKeyDown = (e) => {
      const target = e.target as HTMLElement | null;
      const inField = Boolean(
        target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT'),
      );
      if (!this.enabled || inField) return;

      switch (e.code) {
        case 'KeyW':
        case 'ArrowUp':
          if (!e.repeat && !this.input.forward) {
            const now = performance.now();
            if (now - this.lastForwardTapMs <= DOUBLE_TAP_WINDOW_MS) {
              this.doubleTapRun = true;
            }
            this.lastForwardTapMs = now;
          }
          this.input.forward = true;
          this.syncRunFlags();
          break;
        case 'KeyS':
        case 'ArrowDown':
          this.input.back = true;
          break;
        case 'KeyA':
        case 'ArrowLeft':
          this.input.left = true;
          break;
        case 'KeyD':
        case 'ArrowRight':
          this.input.right = true;
          break;
        case 'ShiftLeft':
        case 'ShiftRight':
          this.input.crouch = true;
          break;
        case 'ControlLeft':
        case 'ControlRight':
          this.ctrlHeld = true;
          this.syncRunFlags();
          break;
        case 'Space':
          this.input.jump = true;
          e.preventDefault();
          break;
        case 'KeyF':
          if (!e.repeat) {
            this.flyMode = !this.flyMode;
            this.emit('fly');
          }
          break;
        case 'Escape':
          if (!e.repeat) {
            this.emit('pause');
          }
          break;
        case 'KeyB':
          if (!e.repeat) {
            this.emit('biomes');
          }
          break;
      }
    };

    this.handleKeyUp = (e) => {
      switch (e.code) {
        case 'KeyW':
        case 'ArrowUp':
          this.input.forward = false;
          this.doubleTapRun = false;
          this.syncRunFlags();
          break;
        case 'KeyS':
        case 'ArrowDown':
          this.input.back = false;
          break;
        case 'KeyA':
        case 'ArrowLeft':
          this.input.left = false;
          break;
        case 'KeyD':
        case 'ArrowRight':
          this.input.right = false;
          break;
        case 'ShiftLeft':
        case 'ShiftRight':
          this.input.crouch = false;
          break;
        case 'ControlLeft':
        case 'ControlRight':
          this.ctrlHeld = false;
          this.syncRunFlags();
          break;
        case 'Space':
          this.input.jump = false;
          break;
      }
    };

    this.handleMouseMove = (e) => {
      if (!this.enabled || !this.isLocked) return;
      const sens = 0.0022 * this.sensitivity;
      this.yaw -= e.movementX * sens;
      this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch - e.movementY * sens));
    };

    this.handlePointerLockChange = () => {
      this.isLocked = document.pointerLockElement === this.domElement;
      if (!this.isLocked) this.clearInputs();
      this.onLockChangeCb?.(this.isLocked);
    };

    this.handleClear = () => this.clearInputs();

    this.handleClick = () => {
      if (!this.enabled) return;
      this.requestLock();
    };

    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('mousemove', this.handleMouseMove);
    window.addEventListener('blur', this.handleClear);
    document.addEventListener('visibilitychange', this.handleClear);
    document.addEventListener('pointerlockchange', this.handlePointerLockChange);
    this.domElement.addEventListener('click', this.handleClick);
  }

  private syncRunFlags(): void {
    const running = this.ctrlHeld || this.doubleTapRun;
    this.input.run = running;
    this.input.swimSprint = running;
  }

  requestLock(): void {
    if (document.pointerLockElement === this.domElement) return;
    try {
      const res = this.domElement.requestPointerLock?.() as unknown as Promise<void> | undefined;
      if (res && typeof res.catch === 'function') {
        res.catch(() => {});
      }
    } catch {
      // Ignore iframe pointer-lock blocks silently
    }
  }

  onToggle(name: HotkeyName, cb: () => void): void {
    let set = this.listeners.get(name);
    if (!set) {
      set = new Set();
      this.listeners.set(name, set);
    }
    set.add(cb);
  }

  private emit(name: HotkeyName): void {
    const set = this.listeners.get(name);
    if (!set) return;
    for (const cb of set) cb();
  }

  clearInputs(): void {
    this.input.forward = false;
    this.input.back = false;
    this.input.left = false;
    this.input.right = false;
    this.input.crouch = false;
    this.input.run = false;
    this.input.jump = false;
    this.input.swimSprint = false;
    this.ctrlHeld = false;
    this.doubleTapRun = false;
    this.lastForwardTapMs = 0;
  }

  dispose(): void {
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('mousemove', this.handleMouseMove);
    window.removeEventListener('blur', this.handleClear);
    document.removeEventListener('visibilitychange', this.handleClear);
    document.removeEventListener('pointerlockchange', this.handlePointerLockChange);
    this.domElement.removeEventListener('click', this.handleClick);
  }
}
