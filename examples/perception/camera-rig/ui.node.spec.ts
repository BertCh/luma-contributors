// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it, vi} from 'vitest';

const mocks = vi.hoisted(() => {
  const destroyDevice = vi.fn();
  return {
    WebGPUDevice: class {
      destroy = destroyDevice;
    },
    step: vi.fn(),
    destroyReplay: vi.fn(),
    destroyDisplay: vi.fn(),
    destroyDevice,
    requireCurrentSnapshot: vi.fn(),
    dispatch: vi.fn()
  };
});

vi.mock('@luma.gl/core/api', async importOriginal => ({
  ...(await importOriginal<typeof import('@luma.gl/core/api')>()),
  luma: {createDevice: async () => new mocks.WebGPUDevice()}
}));
vi.mock('@luma.gl/core/webgpu', () => ({WebGPUDevice: mocks.WebGPUDevice, webgpuAdapter: {}}));
vi.mock('./src/display', () => ({
  CAMERA_COLORS: [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    [10, 11, 12]
  ],
  RigDisplay: class {
    drawOverview() {}
    destroy = mocks.destroyDisplay;
  },
  createLiveDisplay: vi.fn()
}));
vi.mock('./src/pipeline', () => ({
  ReplayPipeline: {
    createCalibrated: async () => ({
      pipeline: {
        step: mocks.step,
        destroy: mocks.destroyReplay,
        requireCurrentSnapshot: mocks.requireCurrentSnapshot,
        reset: vi.fn()
      },
      estimates: []
    })
  }
}));
vi.mock('./src/queries', () => ({
  RigHistory: class {
    push() {}
    clear() {}
  },
  rigQuery: (pipeline: unknown, snapshot: unknown) => ({
    dispatch: (query: unknown) => mocks.dispatch(pipeline, snapshot, query)
  }),
  trackTrailSegments: vi.fn()
}));

class Element extends EventTarget {
  readonly style = {setProperty() {}, backgroundColor: ''};
  readonly children: Element[] = [];
  readonly options = [new EventTarget(), new EventTarget()];
  value = '0';
  selectedIndex = 0;
  textContent = '';
  append(...children: Element[]) {
    this.children.push(...children);
  }
  add() {}
  setAttribute() {}
  querySelector() {
    return new Element();
  }
}

function snapshot(frame: number) {
  return {frame, selection: {cameras: []}, tracks: [], centreDistance: null};
}

async function openPage() {
  vi.resetModules();
  const elements = new Map<string, Element>();
  const element = (id: string) => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id)!;
  };
  const window = new EventTarget();
  const animations = new Map<number, FrameRequestCallback>();
  let nextAnimation = 0;
  vi.stubGlobal('window', window);
  vi.stubGlobal('document', {getElementById: element, createElement: () => new Element()});
  vi.stubGlobal('Option', class {});
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    animations.set(++nextAnimation, callback);
    return nextAnimation;
  });
  vi.stubGlobal('cancelAnimationFrame', (animation: number) => animations.delete(animation));
  await import('./src/main');
  await settle();
  return {
    element,
    window,
    animations,
    async tick(time: number) {
      const next = animations.entries().next().value;
      if (!next) return;
      animations.delete(next[0]);
      next[1](time);
      await settle();
    }
  };
}

async function settle() {
  for (let turn = 0; turn < 12; turn++) await Promise.resolve();
}

function pageEvent(type: 'pagehide' | 'pageshow', persisted: boolean) {
  return Object.assign(new Event(type), {persisted});
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

it('binds a Locate click to the presented snapshot while the next step is in flight', async () => {
  const first = snapshot(29);
  const second = snapshot(30);
  let advance!: (value: typeof second) => void;
  mocks.step.mockResolvedValueOnce(first).mockImplementationOnce(
    () =>
      new Promise(resolve => {
        advance = resolve;
      })
  );
  mocks.dispatch.mockResolvedValue({
    value: {point: null, visibility: 'no-depth'},
    status: {inputIncomplete: 1}
  });
  const page = await openPage();
  await page.tick(0);
  await page.tick(100);
  expect(mocks.step).toHaveBeenCalledTimes(2);
  const northCanvas = page.element('sensors').children[0].children[0];
  northCanvas.dispatchEvent(Object.assign(new Event('keydown'), {key: 'Enter'}));
  const destination = page.element('query-camera');
  destination.value = 'East';
  page.element('locate').dispatchEvent(new Event('click'));
  destination.value = 'South';
  advance(second);
  await settle();
  await page.tick(200);
  expect(mocks.dispatch).toHaveBeenCalledWith(expect.anything(), first, {
    name: 'locateInView',
    arguments: {point: {view: 'North', x: 32, y: 24}, viewB: 'East'}
  });
});

it('resumes after a cached hide and closes resources on final hide', async () => {
  mocks.step.mockResolvedValue(snapshot(0));
  const page = await openPage();
  await page.tick(0);
  page.window.dispatchEvent(pageEvent('pagehide', true));
  expect(mocks.destroyDevice).not.toHaveBeenCalled();
  page.window.dispatchEvent(pageEvent('pageshow', true));
  page.element('step').dispatchEvent(new Event('click'));
  await page.tick(100);
  expect(mocks.step.mock.calls).toEqual([[0], [1]]);
  page.window.dispatchEvent(pageEvent('pagehide', false));
  expect(page.animations.size).toBe(0);
  expect(mocks.destroyDevice).toHaveBeenCalledTimes(1);
  expect(mocks.destroyDisplay).toHaveBeenCalledTimes(1);
  expect(mocks.destroyReplay).toHaveBeenCalledTimes(1);
});
