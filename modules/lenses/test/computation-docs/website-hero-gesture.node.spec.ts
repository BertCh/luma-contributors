// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import {bindCanvasPointer} from '../../../../website/src/gpu/canvas-pointer';
import {getDraggedShell} from '../../../../website/src/gpu/runs/entries/geometry-processing/shared/polygon-set';
import {
  carryNearestVertex,
  getHeroRest
} from '../../../../website/src/gpu/runs/entries/geometry-processing/shared/pointer-support';
import {
  chooseSticky,
  createPointIndex,
  resolveWithStickyPicks
} from '../../../../website/src/gpu/runs/pick';
import type {GpuScenePointerSnapshot} from '../../../../website/src/gpu/types';
import {
  createVertexDragFixture,
  HERO_REFERENCE,
  VERTEX_DRAG_REFERENCE
} from './website-hero-gesture-reference';

class PictureSurface extends EventTarget {
  readonly clientWidth = 200;
  readonly clientHeight = 100;
  readonly style = {cursor: ''};
  readonly captures = new Set<number>();
  parentElement: PictureSurface | null = null;
  card: PictureSurface | null = null;
  hasVisibleFocus = false;

  getBoundingClientRect() {
    return {left: 10, top: 20, width: this.clientWidth, height: this.clientHeight};
  }

  closest() {
    return this.card;
  }

  querySelector() {
    return this.hasVisibleFocus ? this : null;
  }

  setPointerCapture(pointerId: number) {
    this.captures.add(pointerId);
  }

  hasPointerCapture(pointerId: number) {
    return this.captures.has(pointerId);
  }

  releasePointerCapture(pointerId: number) {
    this.captures.delete(pointerId);
  }
}

function bindPicture(isCard = false, snapshot?: GpuScenePointerSnapshot, attachNow = true) {
  const picture = new PictureSurface();
  const surface = isCard ? new PictureSurface() : picture;
  if (isCard) picture.card = surface;
  const callbacks = new Map<number, FrameRequestCallback>();
  let handle = 0;
  vi.stubGlobal('window', {devicePixelRatio: 2});
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    callbacks.set(++handle, callback);
    return handle;
  });
  vi.stubGlobal('cancelAnimationFrame', (id: number) => callbacks.delete(id));
  const setPointer = vi.fn();
  const resetPointer = vi.fn();
  const onGesture = vi.fn();
  const binding = bindCanvasPointer(
    picture as unknown as HTMLElement,
    isCard,
    () => {},
    () => {},
    onGesture
  );
  function attach() {
    binding.attach(
      {
        gesture: {kind: 'drag', hint: 'move the handle', rest: HERO_REFERENCE.rest.position},
        setPointer,
        resetPointer,
        render() {},
        destroy() {}
      },
      [],
      {snapshot, isPinned: false}
    );
  }
  if (attachNow) attach();
  return {
    surface,
    setPointer,
    resetPointer,
    onGesture,
    binding,
    attach,
    frame() {
      const scheduled = [...callbacks.values()];
      callbacks.clear();
      for (const callback of scheduled) callback(0);
    }
  };
}

function pointer(
  surface: PictureSurface,
  type: string,
  pointerType: string,
  clientX: number,
  clientY: number,
  pointerId = 1
) {
  const event = Object.assign(new Event(type, {cancelable: true}), {
    button: 0,
    pointerType,
    pointerId,
    isPrimary: pointerId === 1,
    clientX,
    clientY
  });
  surface.dispatchEvent(event);
  expect(event.defaultPrevented).toBe(false);
}

function key(surface: PictureSurface, name: string, modifiers = {}) {
  const event = Object.assign(new Event('keydown', {cancelable: true}), {key: name}, modifiers);
  surface.dispatchEvent(event);
  return event.defaultPrevented;
}

afterEach(() => vi.unstubAllGlobals());

test('mouse hover, a touch drag and arrow keys land at the same canvas pixels', () => {
  const {surface, binding, setPointer, resetPointer, onGesture, frame} = bindPicture();
  try {
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    pointer(surface, 'pointermove', 'mouse', 70, 60);
    pointer(surface, 'pointerleave', 'mouse', 230, 60);
    frame();
    expect(setPointer).toHaveBeenLastCalledWith(HERO_REFERENCE.steered.pixelsAtDoubleDensity);
    expect(key(surface, 'Home')).toBe(true);

    setPointer.mockClear();
    pointer(surface, 'pointerdown', 'touch', 60, 65);
    expect(surface.captures).toEqual(new Set([1]));
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    pointer(surface, 'pointermove', 'touch', 70, 60, 2);
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    pointer(surface, 'pointermove', 'touch', 70, 60);
    pointer(surface, 'pointerup', 'touch', 70, 60);
    frame();
    expect(surface.captures.size).toBe(0);
    expect(setPointer).toHaveBeenCalledExactlyOnceWith(
      HERO_REFERENCE.steered.pixelsAtDoubleDensity
    );
    surface.dispatchEvent(Object.assign(new Event('click'), {detail: 1}));
    expect(onGesture).not.toHaveBeenCalledWith({isPinned: true});
    expect(key(surface, 'Home')).toBe(true);

    setPointer.mockClear();
    expect(key(surface, 'ArrowRight', {ctrlKey: true})).toBe(false);
    expect(key(surface, 'ArrowRight')).toBe(true);
    expect(key(surface, 'ArrowUp')).toBe(true);
    frame();
    expect(setPointer).toHaveBeenCalledExactlyOnceWith(
      HERO_REFERENCE.steered.pixelsAtDoubleDensity
    );
    expect(key(surface, 'ArrowDown')).toBe(true);
    expect(key(surface, 'Home')).toBe(true);
    frame();
    expect(setPointer).toHaveBeenCalledTimes(1);
    expect(resetPointer).toHaveBeenCalledTimes(3);
  } finally {
    binding.destroy();
  }
});

test('vertical pan, canceled drags, and a card tap leave native defaults available', () => {
  const {surface, setPointer, binding, frame} = bindPicture();
  try {
    pointer(surface, 'pointerdown', 'touch', 60, 65);
    pointer(surface, 'pointermove', 'touch', 62, 95);
    pointer(surface, 'pointercancel', 'touch', 62, 95);
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    expect(surface.captures.size).toBe(0);
    pointer(surface, 'pointerdown', 'touch', 60, 65);
    pointer(surface, 'pointermove', 'touch', 240, 95);
    frame();
    expect(setPointer).toHaveBeenLastCalledWith([400, 150]);
    surface.captures.delete(1);
    pointer(surface, 'lostpointercapture', 'touch', 240, 95);
    pointer(surface, 'pointermove', 'touch', 70, 60);
    pointer(surface, 'pointerup', 'touch', 70, 60);
    frame();
    expect(setPointer).toHaveBeenCalledTimes(1);
    pointer(surface, 'pointerdown', 'mouse', 60, 65);
    binding.destroy();
    frame();
    expect(surface.captures.size).toBe(0);
    expect(setPointer).toHaveBeenCalledTimes(1);
  } finally {
    binding.destroy();
  }

  const card = bindPicture(true);
  try {
    pointer(card.surface, 'pointerdown', 'touch', 70, 60);
    pointer(card.surface, 'pointerup', 'touch', 70, 60);
    pointer(card.surface, 'pointerleave', 'touch', 70, 60);
    const click = new Event('click', {cancelable: true});
    card.surface.dispatchEvent(click);
    card.frame();
    expect(click.defaultPrevented).toBe(false);
    expect(card.surface.captures.size).toBe(0);
    expect(card.setPointer).not.toHaveBeenCalled();
    card.surface.hasVisibleFocus = true;
    expect(key(card.surface, 'ArrowRight')).toBe(true);
    expect(key(card.surface, 'ArrowUp')).toBe(true);
    card.frame();
    expect(card.setPointer).toHaveBeenLastCalledWith(HERO_REFERENCE.steered.pixelsAtDoubleDensity);
  } finally {
    card.binding.destroy();
  }
});

test('a restarted binding continues from its resolved position without replaying input', () => {
  const {surface, frame, binding, setPointer, onGesture} = bindPicture(false, {
    position: HERO_REFERENCE.steered.position,
    isProbing: true
  });
  try {
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    expect(onGesture).toHaveBeenCalledWith({
      hint: 'move the handle',
      hasMoved: true,
      isPinned: false
    });
    expect(key(surface, 'ArrowLeft')).toBe(true);
    expect(key(surface, 'ArrowDown')).toBe(true);
    frame();
    expect(setPointer).toHaveBeenCalledExactlyOnceWith(HERO_REFERENCE.rest.pixelsAtDoubleDensity);
  } finally {
    binding.destroy();
  }
});

test('a released gesture retains its keyboard origin through restart', () => {
  const {surface, frame, binding, setPointer} = bindPicture(false, {
    position: [0.8, 0.4],
    isProbing: false,
    isReleased: true
  });
  try {
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    expect(key(surface, 'ArrowRight')).toBe(true);
    frame();
    expect(setPointer.mock.lastCall?.[0][0]).toBeCloseTo(340, 10);
    expect(setPointer.mock.lastCall?.[0][1]).toBe(80);
  } finally {
    binding.destroy();
  }
});

test.each([
  true,
  false
])('a horizontal touch release completes the drag (attached %s)', attached => {
  const {surface, frame, binding, attach, setPointer} = bindPicture(false, undefined, attached);
  try {
    pointer(surface, 'pointerdown', 'touch', 60, 60);
    pointer(surface, 'pointermove', 'touch', 64, 60);
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    pointer(surface, 'pointerup', 'touch', 70, 60);
    pointer(surface, 'pointerleave', 'touch', 70, 60);
    frame();
    if (!attached) {
      expect(setPointer).not.toHaveBeenCalled();
      attach();
      frame();
    }
    expect(setPointer).toHaveBeenCalledExactlyOnceWith(
      HERO_REFERENCE.steered.pixelsAtDoubleDensity
    );
    expect(surface.captures.size).toBe(0);
  } finally {
    binding.destroy();
  }
});

test.each([
  false,
  true
])('startup queues a touch tap only if it completes (canceled %s)', canceled => {
  const {surface, frame, binding, attach, setPointer} = bindPicture(false, undefined, false);
  try {
    pointer(surface, 'pointerdown', 'touch', 70, 60);
    if (canceled) pointer(surface, 'pointermove', 'touch', 110, 60);
    pointer(surface, canceled ? 'pointercancel' : 'pointerup', 'touch', 70, 60);
    pointer(surface, 'pointerleave', 'touch', 70, 60);
    attach();
    frame();
    if (canceled) expect(setPointer).not.toHaveBeenCalled();
    else
      expect(setPointer).toHaveBeenCalledExactlyOnceWith(
        HERO_REFERENCE.steered.pixelsAtDoubleDensity
      );
  } finally {
    binding.destroy();
  }
});

test('a restored sticky pick seeds the held row even when another row is slightly nearer', () => {
  const index = createPointIndex([0, 0.5, 1, 0.5]);
  const recorded = resolveWithStickyPicks(() => chooseSticky(index, 0.51, 0.5, 0));
  expect(recorded.result).toBe(0);
  const replacement = createPointIndex([0, 0.5, 1, 0.5]);
  expect(chooseSticky(replacement, 0.51, 0.5, -1)).toBe(1);
  expect(
    resolveWithStickyPicks(() => chooseSticky(replacement, 0.51, 0.5, -1), recorded.choices).result
  ).toBe(0);
  const changed = createPointIndex([0, 0.25, 1, 0.5]);
  expect(
    resolveWithStickyPicks(() => chooseSticky(changed, 0.51, 0.5, -1), recorded.choices).result
  ).toBe(1);
});

test('restoring a polygon drag moves the held vertex even when its neighbor is nearer', () => {
  const carry = (
    state: ReturnType<typeof createVertexDragFixture>,
    [x, y]: readonly [number, number]
  ) => carryNearestVertex(state, {x, y, unitX: x, unitY: 1 - y}, 0, 0.45);
  const original = createVertexDragFixture();
  carry(original, getHeroRest(original));
  carry(original, VERTEX_DRAG_REFERENCE.base);
  const recorded = resolveWithStickyPicks(() => carry(original, VERTEX_DRAG_REFERENCE.target));
  expect(original.drag).toMatchObject({feature: 0, vertex: 0});
  expect(Array.from(getDraggedShell(original.set, original.drag!))).toEqual(
    VERTEX_DRAG_REFERENCE.shell
  );

  const withoutSnapshot = createVertexDragFixture();
  carry(withoutSnapshot, getHeroRest(withoutSnapshot));
  carry(withoutSnapshot, VERTEX_DRAG_REFERENCE.target);
  expect(withoutSnapshot.drag).toMatchObject({feature: 0, vertex: 1});

  const restored = createVertexDragFixture();
  carry(restored, getHeroRest(restored));
  resolveWithStickyPicks(() => carry(restored, VERTEX_DRAG_REFERENCE.target), recorded.choices);
  expect(restored.drag).toMatchObject({feature: 0, vertex: 0});
  expect(Array.from(getDraggedShell(restored.set, restored.drag!))).toEqual(
    VERTEX_DRAG_REFERENCE.shell
  );

  const changed = createVertexDragFixture();
  changed.set.basePositions[0] = 0.125;
  carry(changed, getHeroRest(changed));
  resolveWithStickyPicks(() => carry(changed, VERTEX_DRAG_REFERENCE.target), recorded.choices);
  expect(changed.drag).toMatchObject({feature: 0, vertex: 1});
});

test('a mouse click still pins the hero while a captured mouse drag does not', () => {
  const {surface, frame, binding, setPointer, onGesture} = bindPicture();
  const click = () => surface.dispatchEvent(Object.assign(new Event('click'), {detail: 1}));
  try {
    pointer(surface, 'pointerdown', 'mouse', 60, 65);
    pointer(surface, 'pointermove', 'mouse', 240, 95);
    pointer(surface, 'pointerup', 'mouse', 240, 95);
    click();
    frame();
    expect(surface.captures.size).toBe(0);
    expect(setPointer).toHaveBeenLastCalledWith([400, 150]);
    expect(onGesture).not.toHaveBeenCalledWith({isPinned: true});

    pointer(surface, 'pointerdown', 'mouse', 70, 60);
    pointer(surface, 'pointerup', 'mouse', 70, 60);
    click();
    frame();
    expect(onGesture).toHaveBeenLastCalledWith({isPinned: true});
    setPointer.mockClear();
    pointer(surface, 'pointermove', 'mouse', 60, 65);
    frame();
    expect(setPointer).not.toHaveBeenCalled();
    pointer(surface, 'pointerdown', 'mouse', 70, 60);
    pointer(surface, 'pointerup', 'mouse', 70, 60);
    click();
    expect(onGesture).toHaveBeenLastCalledWith({isPinned: false});
  } finally {
    binding.destroy();
  }
});
