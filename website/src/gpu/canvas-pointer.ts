// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneInstance, GpuSceneParameter, GpuScenePointerSnapshot} from './types';

type Position = [number, number];
type Drag = {pointerId: number; start: Position; hasDragged: boolean};

const DRAG_THRESHOLD_PIXELS = 6;
const KEY_DIRECTIONS = new Map<string, Position>([
  ['ArrowLeft', [-1, 0]],
  ['ArrowRight', [1, 0]],
  ['ArrowUp', [0, -1]],
  ['ArrowDown', [0, 1]]
]);

function clampUnit(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function getDragMotion(drag: Drag, event: PointerEvent) {
  const horizontal = Math.abs(event.clientX - drag.start[0]);
  const vertical = Math.abs(event.clientY - drag.start[1]);
  const distance = Math.max(horizontal, vertical);
  const hasDragged =
    drag.hasDragged ||
    (event.pointerType === 'touch'
      ? horizontal >= DRAG_THRESHOLD_PIXELS && horizontal > vertical
      : distance >= DRAG_THRESHOLD_PIXELS);
  return {distance, hasDragged};
}

/** Cursor over a picture with its own gesture (not on cards, whose surface is a link). */
const GESTURE_CURSORS: Record<string, string> = {
  place: 'crosshair',
  probe: 'crosshair',
  level: 'crosshair',
  reach: 'crosshair',
  aim: 'crosshair',
  window: 'move',
  drag: 'grab',
  swipe: 'ew-resize',
  time: 'ew-resize',
  pad: 'crosshair'
};

/** The initiating move can precede both React mounting the canvas and GPU scene compilation. */
const hoverPositions = new WeakMap<HTMLElement, Position>();

export function rememberCardHover(owner: HTMLElement, position: Position | null) {
  if (position) hoverPositions.set(owner, position);
  else hoverPositions.delete(owner);
}

/** Routes hero and card input to their live canvas, including pointer movement during startup. */
export function bindCanvasPointer(
  container: HTMLElement,
  isCard: boolean,
  onChange: () => void,
  onReadout: (parameter: GpuSceneParameter, value: number) => void,
  /** Gesture state for the chip: the scene's hint, whether the reader has moved, and pinning. */
  onGesture: (state: {hint?: string; hasMoved?: boolean; isPinned?: boolean}) => void = () => {}
) {
  const surface = (isCard && container.closest<HTMLElement>('.card')) || container;
  let instance: GpuSceneInstance | null = null;
  let scrub: GpuSceneParameter | undefined;
  let position: Position | null = null;
  let previousValue: number | undefined;
  let frame = 0;
  let hasMoved = false;
  // True while `position` is the placeholder a keyboard focus sent before the scene existed.
  let isPositionFromFocus = false;
  // On a page with controls a click pins the gesture, so the reader can go to the sliders.
  let isPinned = false;
  let drag: Drag | null = null;
  let ignoreClick = false;

  function apply() {
    frame = 0;
    if (!instance) return;
    if (instance.setPointer) {
      const ratio = window.devicePixelRatio || 1;
      instance.setPointer(
        position && [
          position[0] * Math.max(1, Math.round(container.clientWidth * ratio)),
          position[1] * Math.max(1, Math.round(container.clientHeight * ratio))
        ]
      );
    } else if (scrub && position && instance.setParameters) {
      const steps = Math.round((position[0] * (scrub.max - scrub.min)) / scrub.step);
      const value = Math.min(scrub.max, Number((scrub.min + steps * scrub.step).toPrecision(12)));
      if (value === previousValue) return;
      previousValue = value;
      instance.setParameters({[scrub.id]: value});
      onReadout(scrub, value);
    } else {
      return;
    }
    onChange();
  }

  function move(next: Position | null) {
    position = next;
    isPositionFromFocus = false;
    if (!frame) frame = requestAnimationFrame(apply);
  }

  function markMoved() {
    if (instance && !hasMoved) {
      hasMoved = true;
      onGesture({hasMoved});
    }
  }

  function handlePointerDown(event: PointerEvent) {
    if (isCard) {
      if (event.pointerType !== 'touch') moveClient(event.clientX, event.clientY);
      return;
    }
    if (!event.isPrimary || event.button !== 0 || drag) return;
    ignoreClick = false;
    const isStartingTouch = !instance && event.pointerType === 'touch';
    if (!isPinned && (isStartingTouch || (instance?.gesture && instance.setPointer))) {
      drag = {
        pointerId: event.pointerId,
        start: [event.clientX, event.clientY],
        hasDragged: false
      };
      surface.setPointerCapture(event.pointerId);
    }
    // A finger going down may be the start of a scroll. Wait for steering intent or a tap.
    if (!isPinned && (event.pointerType !== 'touch' || (instance && !instance.gesture))) {
      moveClient(event.clientX, event.clientY);
    }
  }

  function handlePointerMove(event: PointerEvent) {
    if (isPinned || (isCard && event.pointerType === 'touch')) return;
    if (!isCard) {
      if (!event.isPrimary || (drag && drag.pointerId !== event.pointerId)) return;
      if (drag && !drag.hasDragged) drag.hasDragged = getDragMotion(drag, event).hasDragged;
      if (event.pointerType === 'touch' && (!instance || (instance.gesture && !drag?.hasDragged))) {
        return;
      }
    }
    markMoved();
    moveClient(event.clientX, event.clientY, Boolean(drag?.hasDragged));
  }

  function releaseDrag() {
    if (!drag) return;
    const {pointerId} = drag;
    drag = null;
    if (surface.hasPointerCapture(pointerId)) surface.releasePointerCapture(pointerId);
  }

  function handlePointerUp(event: PointerEvent) {
    if (drag?.pointerId !== event.pointerId) return;
    const {distance, hasDragged} = getDragMotion(drag, event);
    ignoreClick = event.pointerType === 'touch' || hasDragged;
    if (hasDragged || distance < DRAG_THRESHOLD_PIXELS) {
      markMoved();
      moveClient(event.clientX, event.clientY, hasDragged);
    }
    releaseDrag();
  }

  function cancelDrag(event: PointerEvent) {
    if (
      drag?.pointerId !== event.pointerId ||
      (event.type === 'lostpointercapture' && event.target !== surface)
    ) {
      return;
    }
    ignoreClick = true;
    releaseDrag();
  }

  function handleClick(event: MouseEvent) {
    if (!instance?.gesture || ignoreClick || event.detail === 0) return;
    isPinned = !isPinned;
    onGesture({isPinned});
  }

  function moveClient(clientX: number, clientY: number, clamp = false) {
    const bounds = container.getBoundingClientRect();
    const x = (clientX - bounds.left) / bounds.width;
    const y = (clientY - bounds.top) / bounds.height;
    if (clamp && Number.isFinite(x) && Number.isFinite(y)) {
      move([clampUnit(x), clampUnit(y)]);
    } else {
      move(x >= 0 && x <= 1 && y >= 0 && y <= 1 ? [x, y] : null);
    }
  }

  function leave(event: Event) {
    if (isPinned) return;
    if (
      (isCard || !instance) &&
      event.type === 'pointerleave' &&
      (event as PointerEvent).pointerType === 'touch'
    ) {
      return;
    }
    // Hero gestures hold their last position. Keep it as the origin of the next arrow key.
    if (!isCard && (drag || instance?.gesture)) return;
    move(null);
  }

  function focus() {
    if (!surface.querySelector(':focus-visible')) return;
    // A scene with its own gesture stays at its rest position (the poster) until an arrow key.
    if (instance?.gesture) return;
    move([0.5, 0.5]);
    isPositionFromFocus = true;
  }

  function reset() {
    if (!instance?.resetPointer) return;
    cancelAnimationFrame(frame);
    frame = 0;
    position = null;
    isPositionFromFocus = false;
    if (!isCard) {
      if (drag) {
        ignoreClick = true;
        releaseDrag();
      }
      hasMoved = false;
      isPinned = false;
      onGesture({hasMoved, isPinned});
    }
    instance.resetPointer();
    onChange();
  }

  function handleKey(event: KeyboardEvent) {
    const isFocused = isCard
      ? surface.querySelector(':focus-visible')
      : event.target === surface && instance?.gesture;
    if (!isFocused || event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
    if (event.key === 'Home' && instance?.resetPointer) {
      // Back to the gesture's rest state: the picture of the poster.
      event.preventDefault();
      reset();
      return;
    }
    const delta = KEY_DIRECTIONS.get(event.key);
    if (!delta || (!instance?.setPointer && (!scrub || delta[1]))) return;
    event.preventDefault();
    markMoved();
    const [x, y] = position ?? instance?.gesture?.rest ?? [0.5, 0.5];
    const step = scrub && !instance?.setPointer ? scrub.step / (scrub.max - scrub.min) : 0.05;
    move([clampUnit(x + delta[0] * step), clampUnit(y + delta[1] * step)]);
  }

  surface.addEventListener('pointermove', handlePointerMove);
  surface.addEventListener('pointerdown', handlePointerDown);
  surface.addEventListener('pointerleave', leave);
  surface.addEventListener('keydown', handleKey);
  if (isCard) {
    surface.addEventListener('focusin', focus);
    surface.addEventListener('focusout', leave);
    for (let owner: HTMLElement | null = surface; owner; owner = owner.parentElement) {
      const initial = hoverPositions.get(owner);
      if (initial) {
        moveClient(...initial);
        break;
      }
    }
    focus();
  } else {
    surface.addEventListener('pointerup', handlePointerUp);
    surface.addEventListener('pointercancel', cancelDrag);
    surface.addEventListener('lostpointercapture', cancelDrag);
    surface.addEventListener('click', handleClick);
  }

  return {
    attach(
      created: GpuSceneInstance,
      parameters: readonly GpuSceneParameter[],
      restored?: {snapshot: GpuScenePointerSnapshot | undefined; isPinned: boolean}
    ) {
      instance = created;
      if (created.gesture) {
        isPinned = restored?.isPinned ?? false;
        if (isPinned) {
          cancelAnimationFrame(frame);
          frame = 0;
          position = null;
        }
        if (!isCard && (position || restored?.snapshot?.position)) hasMoved = true;
        onGesture({hint: created.gesture.hint, hasMoved, isPinned});
        if (!isCard) container.style.cursor = GESTURE_CURSORS[created.gesture.kind] ?? '';
        // Focus arrived before the scene: its centre placeholder must not move the gesture.
        if (isPositionFromFocus) position = null;
      }
      // A scene's own pointer interaction takes priority. Other cards scrub a real operation input.
      if (isCard && !created.setPointer && created.setParameters) {
        scrub =
          created.scrubParameter ??
          parameters.find(parameter => !parameter.options) ??
          parameters[0];
        if (scrub) onReadout(scrub, scrub.default);
      }
      if (position && !isPinned) move(position);
      else if (restored?.snapshot?.position) {
        // Startup already resolved this position. Keep it for keyboard steering.
        position = [...restored.snapshot.position];
      }
    },
    reset,
    destroy() {
      cancelAnimationFrame(frame);
      frame = 0;
      instance = null;
      releaseDrag();
      surface.removeEventListener('pointermove', handlePointerMove);
      surface.removeEventListener('pointerdown', handlePointerDown);
      surface.removeEventListener('pointerleave', leave);
      surface.removeEventListener('pointerup', handlePointerUp);
      surface.removeEventListener('pointercancel', cancelDrag);
      surface.removeEventListener('lostpointercapture', cancelDrag);
      surface.removeEventListener('click', handleClick);
      if (!isCard) container.style.cursor = '';
      surface.removeEventListener('focusin', focus);
      surface.removeEventListener('focusout', leave);
      surface.removeEventListener('keydown', handleKey);
    }
  };
}
