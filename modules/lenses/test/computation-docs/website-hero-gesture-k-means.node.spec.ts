// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterAll, expect, test, vi} from 'vitest';
import createKMeansScene from '../../../../website/src/gpu/demos/k-means';
import type {GpuSceneContext} from '../../../../website/src/gpu/types';

const {executed} = vi.hoisted(() => {
  vi.resetModules();
  return {executed: vi.fn()};
});

vi.mock('../../../../website/src/gpu/data/point-observations', () => ({
  getEarthquakes: () => ({positions: Float32Array.of(0.5, 0.5), count: 1})
}));
vi.mock('../../../../website/src/gpu/demos/japan-coast', () => ({
  createJapanCoast: () => ({layer: {update() {}}, destroy() {}})
}));
vi.mock('../../../../website/src/gpu/runs/pointer-driver', () => ({
  createPointerDriver: () => ({
    gesture: {kind: 'probe', hint: 'hover an epicenter'},
    advance() {},
    refresh() {},
    getLayers: () => [],
    destroy() {}
  })
}));
vi.mock('../../../../website/src/gpu/demos/kit', () => {
  function createBuffer(_device: unknown, data: number | ArrayLike<number>) {
    const length = typeof data === 'number' ? data : data.length;
    return {
      write() {},
      async readAsync() {
        return new Uint8Array(length * 4);
      },
      destroy() {}
    };
  }
  return {
    assertWebGPU() {},
    createEmptyStorageBuffer: createBuffer,
    createStorageBuffer: createBuffer,
    DotLayer: class {
      setInstanceCount() {}
      update() {}
      destroy() {}
    },
    DrawScheduler: class {
      constructor(private readonly draw: () => void) {}
      flush() {
        this.draw();
      }
      request() {}
      cancel() {}
    },
    drawLayers() {},
    getDemoTheme: () => ({muted: [], ink: []}),
    GraphRunner: {
      async create(_device: unknown, name: string) {
        return {run: () => executed(name), destroy() {}};
      }
    },
    importBufferView() {},
    makeRandom: () => () => 0.5
  };
});

afterAll(() => vi.resetModules());

test.each([
  {iterations: 7, controlsEdited: true, expected: 7},
  {iterations: 12, controlsEdited: true, expected: 12},
  {iterations: 12, controlsEdited: false, expected: 1}
])('the replacement runs $expected iterations at frame zero', async ({
  iterations,
  controlsEdited,
  expected
}) => {
  executed.mockClear();
  const scene = await createKMeansScene({
    device: {} as GpuSceneContext['device'],
    canvas: {} as HTMLCanvasElement,
    width: 200,
    height: 100,
    theme: 'light',
    reducedMotion: false,
    seed: 1,
    parameters: {iterations, seed: 1},
    controlsEdited
  });
  try {
    scene.render(0);
    expect(executed).toHaveBeenCalledExactlyOnceWith(`demo-k-means-${expected}`);
  } finally {
    scene.destroy();
  }
});
