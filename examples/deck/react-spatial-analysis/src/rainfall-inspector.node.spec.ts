// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strict as assert} from 'node:assert';
import {test, vi} from 'vitest';
import createScene from '../../../../website/src/gpu/demos/local-morans-i';
import type {PointerDriverOptions} from '../../../../website/src/gpu/runs/pointer-driver';
import type {GpuSceneContext} from '../../../../website/src/gpu/types';

const buffers = vi.hoisted(() => {
  function createBuffer(data?: Float32Array) {
    return {
      data,
      readAsync: vi.fn<() => Promise<Uint8Array>>(),
      write: vi.fn(),
      destroy: vi.fn()
    };
  }
  const created: ReturnType<typeof createBuffer>[] = [];
  const create = (data?: Float32Array) => {
    const buffer = createBuffer(data);
    created.push(buffer);
    return buffer;
  };
  return {
    byName: new Map<string, ReturnType<typeof createBuffer>>(),
    createBuffer: create,
    created,
    failure: '',
    layers: 0,
    destroyLayer: vi.fn(),
    destroyRunner: vi.fn()
  };
});

vi.mock('@luma-contributors/analysis/gpu-spatial-analysis', () => ({
  GPULocalMoran: class {},
  GPUNeighborSearch: class {},
  GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH: 1,
  GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH: 1,
  getGPUNeighborSearchParameterValues: () => Float32Array.of(0),
  getGPUSpatialAutocorrelationParameterValues: () => Float32Array.of(0)
}));

vi.mock(
  import('../../../../website/src/gpu/demos/kit'),
  async importOriginal =>
    ({
      ...(await importOriginal()),
      createEmptyStorageBuffer: () => buffers.createBuffer(),
      createStorageBuffer: (_device: unknown, data: Float32Array) => buffers.createBuffer(data),
      importBufferView: (
        _graph: unknown,
        name: string,
        buffer: ReturnType<typeof buffers.createBuffer>
      ) => {
        buffers.byName.set(name, buffer);
        return {};
      },
      DotLayer: class {
        constructor() {
          buffers.layers++;
          if (buffers.failure === 'layer' && buffers.layers === 2) throw new Error('layer failure');
        }
        update() {}
        destroy() {
          buffers.destroyLayer();
        }
      },
      DrawScheduler: class {
        constructor(private readonly draw: () => void) {}
        request() {}
        flush() {
          this.draw();
        }
        cancel() {}
      },
      GraphRunner: {
        async create(_device: unknown, _name: string, build: (graph: {add: () => void}) => void) {
          if (buffers.failure === 'graph') throw new Error('graph failure');
          build({add() {}});
          return {run() {}, destroy: buffers.destroyRunner};
        }
      },
      drawLayers() {}
    }) as unknown as Awaited<ReturnType<typeof importOriginal>>
);

vi.mock(import('../../../../website/src/gpu/runs/pointer-driver'), () => ({
  createPointerDriver(options: PointerDriverOptions) {
    let position: [number, number] | null = null;
    function refresh() {
      if (!position) return;
      const [x, y] = position;
      const result = options.resolve(
        {x, y, unitX: 0, unitY: 0},
        {pixelSize: 1, toUnit: point => point}
      );
      options.reportReadout?.(result.readout ?? null);
    }
    return {
      gesture: {kind: options.kind, hint: options.hint, rest: [0.5, 0.5]},
      setPointer(next: [number, number] | null) {
        position = next;
        refresh();
      },
      resetPointer() {},
      release() {},
      advance: () => false,
      refresh,
      getLayers: () => [],
      destroy() {}
    };
  }
}));

test('rainfall inspection clears immediately and rejects stale and failed classification reads', async () => {
  let readout: string | null = null;
  const scene = await createScene({
    device: {type: 'webgpu'} as GpuSceneContext['device'],
    canvas: {} as HTMLCanvasElement,
    width: 1280,
    height: 720,
    theme: 'light',
    reducedMotion: true,
    seed: 501,
    parameters: {radius: 5.5},
    reportReadout: text => {
      readout = text;
    }
  });
  try {
    const {data: positions} = buffers.byName.get('positions')!;
    const quadrants = buffers.byName.get('quadrants')!;
    const scores = buffers.byName.get('z-scores')!;
    const tested = new Uint8Array(new Float32Array(720).buffer);
    const untested = new Uint8Array(
      Float32Array.from({length: 720}, (_, index) => (index === 0 ? NaN : 0)).buffer
    );
    const waitForRead = () => new Promise(resolve => setImmediate(resolve));
    quadrants.readAsync.mockResolvedValue(new Uint8Array(new Uint32Array(720).buffer));
    scores.readAsync.mockResolvedValue(tested);
    scene.setPointer!([positions![0], positions![1]]);
    scene.render(0);
    await waitForRead();
    assert.match(readout ?? '', /Not significant$/);

    let finishRead!: (bytes: Uint8Array) => void;
    const delayed = new Promise<Uint8Array>(resolve => {
      finishRead = resolve;
    });
    scores.readAsync.mockReturnValueOnce(delayed);
    scene.setParameters!({radius: 2});
    assert.match(readout ?? '', /neighbors$/);
    scene.render(1);
    assert.match(readout ?? '', /neighbors$/);

    scene.setParameters!({radius: 2.5});
    finishRead(tested);
    await waitForRead();
    assert.match(readout ?? '', /neighbors$/);
    scores.readAsync.mockRejectedValueOnce(new Error('Readback failed'));
    scene.render(2);
    await waitForRead();
    assert.match(readout ?? '', /neighbors$/);

    scores.readAsync.mockResolvedValue(untested);
    const [snapshot] = await scene.readChartSeries!();
    assert.equal(snapshot.categories?.[snapshot.values[0]], 'Untested');
    assert.match(snapshot.label, /719 tested of 720/);
    assert.match(readout ?? '', /neighbors$/);

    scene.setParameters!({radius: 2});
    scene.render(3);
    await waitForRead();
    assert.match(readout ?? '', /Untested$/);
  } finally {
    scene.destroy();
  }
});

test.each([
  'graph',
  'layer'
])('rainfall scene rolls back owned resources after %s construction fails', async failure => {
  buffers.created.length = 0;
  buffers.layers = 0;
  buffers.destroyLayer.mockClear();
  buffers.destroyRunner.mockClear();
  buffers.failure = failure;
  const destroyDevice = vi.fn();
  try {
    await assert.rejects(
      createScene({
        device: {type: 'webgpu', destroy: destroyDevice} as unknown as GpuSceneContext['device'],
        canvas: {} as HTMLCanvasElement,
        width: 1280,
        height: 720,
        theme: 'light',
        reducedMotion: true,
        seed: 501,
        parameters: {}
      }) as Promise<unknown>,
      new RegExp(failure + ' failure')
    );
    assert.equal(buffers.created.length, 11);
    for (const buffer of buffers.created) assert.equal(buffer.destroy.mock.calls.length, 1);
    assert.equal(buffers.destroyLayer.mock.calls.length, failure === 'layer' ? 1 : 0);
    assert.equal(buffers.destroyRunner.mock.calls.length, failure === 'layer' ? 1 : 0);
    assert.equal(destroyDevice.mock.calls.length, 0);
  } finally {
    buffers.failure = '';
  }
});
