// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterEach, beforeEach, expect, expectTypeOf, test, vi} from 'vitest';
import {GraphRunner, type LookOptions} from '../../../../website/src/gpu/demos/kit';
import {
  defineOperationRun,
  type OperationRunSpec,
  type RunBuffer,
  type RunFormat,
  type RunInstance,
  type RunSceneContext
} from '../../../../website/src/gpu/runs/define-run';
import type {
  RunInteraction,
  RunInteractionState
} from '../../../../website/src/gpu/runs/interaction';

const testState = vi.hoisted(() => ({
  ranges: new Map<Buffer, readonly [number, number] | undefined>()
}));

vi.mock('../../../../website/src/gpu/runs/pointer-overlay', async importOriginal => ({
  ...(await importOriginal<typeof import('../../../../website/src/gpu/runs/pointer-overlay')>()),
  PointerOverlay: class {
    set() {}
    setSpotlightOn() {}
    fadeSpotlight() {
      return false;
    }
    getLayers() {
      return [];
    }
    destroy() {}
  }
}));

vi.mock('../../../../website/src/gpu/runs/layers', async importOriginal => ({
  ...(await importOriginal<typeof import('../../../../website/src/gpu/runs/layers')>()),
  ValuedLineLayer: class {
    constructor(
      _device: Device,
      _segments: Buffer,
      private readonly count: Buffer
    ) {}
    update(_view: unknown, _theme: unknown, look: LookOptions) {
      testState.ranges.set(this.count, look.range);
    }
    draw() {}
    destroy() {}
  }
}));

class MemoryBuffer {
  destroyed = false;
  readonly byteLength: number;
  readonly data: Uint8Array;

  constructor(
    readonly device: Device,
    readonly usage: number,
    byteLength: number,
    init?: Uint8Array
  ) {
    this.byteLength = byteLength;
    this.data = new Uint8Array(byteLength);
    if (init) this.data.set(init);
  }

  destroy() {
    this.destroyed = true;
  }
}

type MemoryCopy = {
  sourceBuffer: MemoryBuffer;
  destinationBuffer: MemoryBuffer;
  sourceOffset: number;
  destinationOffset: number;
  size: number;
};

function createSceneFixture() {
  const state = {rejectMap: false};
  const device = {
    type: 'webgpu',
    limits: {maxBufferSize: 1024},
    lost: new Promise<never>(() => {}),
    beginRenderPass: () => ({end() {}}),
    getDefaultCanvasContext: () => ({getDrawingBufferSize: () => [64, 64]}),
    createBuffer: ({usage, byteLength}: {usage: number; byteLength: number}) => {
      const storage = new MemoryBuffer(device, usage, byteLength);
      return Object.assign(storage, {
        readAsync: async (offset = 0, length = byteLength) => {
          if (state.rejectMap) throw new Error('staging map rejected');
          return storage.data.slice(offset, offset + length);
        }
      });
    },
    createCommandEncoder: () => {
      const copies: MemoryCopy[] = [];
      return {
        copyBufferToBuffer: (copy: MemoryCopy) => copies.push(copy),
        finish: () => copies,
        destroy() {}
      };
    },
    submit: (copies: MemoryCopy[] = []) => {
      for (const copy of copies) {
        copy.destinationBuffer.data.set(
          copy.sourceBuffer.data.subarray(copy.sourceOffset, copy.sourceOffset + copy.size),
          copy.destinationOffset
        );
      }
    }
  } as unknown as Device;
  const context: RunSceneContext = {
    canvas: {} as HTMLCanvasElement,
    device,
    width: 64,
    height: 64,
    theme: 'dark',
    reducedMotion: true,
    seed: 1,
    parameters: {}
  };
  const makeBuffer = <Format extends RunFormat>(
    format: Format,
    values: Float32Array | Uint32Array,
    length = values.length
  ): RunBuffer<Format> => {
    const memory = new MemoryBuffer(
      device,
      Buffer.COPY_SRC,
      values.byteLength,
      new Uint8Array(values.buffer)
    );
    return {
      id: format,
      format,
      length,
      buffer: memory as unknown as Buffer,
      view: {} as RunBuffer<Format>['view'],
      write: words =>
        memory.data.set(new Uint8Array(words.buffer, words.byteOffset, words.byteLength))
    };
  };
  return {context, makeBuffer, state};
}

const parameters = [{id: 'threshold', label: 'Threshold', min: 1, max: 3, default: 1, step: 1}];

beforeEach(() => {
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) =>
    setTimeout(() => callback(performance.now()), 0)
  );
  vi.stubGlobal('cancelAnimationFrame', clearTimeout);
  vi.spyOn(GraphRunner, 'create').mockImplementation(async (device, id, build) => {
    build(new GPUCommandGraph<void>(device, {id}));
    return {run() {}, destroy() {}, compiled: {}} as unknown as GraphRunner;
  });
  testState.ranges.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

test('interaction defaults accept two-argument states and explicit extras stay typed', () => {
  type DefaultInteraction = NonNullable<OperationRunSpec<unknown, unknown>['interaction']>;
  type DefaultState = RunInteractionState<unknown, unknown>;
  type RecordExtra = {count: number};
  type RecordInteraction = NonNullable<
    OperationRunSpec<unknown, unknown, RecordExtra>['interaction']
  >;
  expectTypeOf<Parameters<DefaultInteraction['resolve']>[1]>().toEqualTypeOf<DefaultState>();
  expectTypeOf<DefaultState['extra']>().toEqualTypeOf<undefined>();
  expectTypeOf<RunInteraction<unknown, unknown>>().toEqualTypeOf<DefaultInteraction>();
  expectTypeOf<Parameters<RecordInteraction['resolve']>[1]['extra']>().toEqualTypeOf<
    RecordExtra | undefined
  >();
});

test('a failed batched read leaves the last picture visible and prevents settlement', async () => {
  const fixture = createSceneFixture();
  const first = fixture.makeBuffer('uint32', Uint32Array.of(0));
  const second = fixture.makeBuffer('uint32', Uint32Array.of(0));
  const drawn: number[][] = [];
  vi.spyOn(console, 'error').mockImplementation(() => undefined);
  const scene = defineOperationRun({
    parameters,
    createInputs: () => null,
    build: () => ({
      outputs: {first, second},
      update: ({threshold}) => {
        first.write(Uint32Array.of(threshold));
        second.write(Uint32Array.of(threshold + 100));
      }
    }),
    async afterRun({outputs, read}) {
      const requested = await Promise.all([read(outputs.first), read(outputs.second)]);
      return requested.map(bytes => new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0]);
    },
    draw: ({extra}) => {
      drawn.push(extra);
      return [];
    }
  });
  const instance = (await scene(fixture.context)) as RunInstance;
  try {
    expect(drawn.at(-1)).toEqual([1, 101]);
    fixture.state.rejectMap = true;
    instance.setParameters?.({threshold: 2});
    await expect(instance.debug.settle(1000)).rejects.toThrow('staging map rejected');
    expect(drawn.at(-1)).toEqual([1, 101]);
    await expect(instance.debug.settle(1000)).rejects.toThrow('staging map rejected');
    fixture.state.rejectMap = false;
    instance.setParameters?.({threshold: 3});
    await expect(instance.debug.settle(1000)).resolves.toEqual({status: 'settled'});
    expect(drawn.at(-1)).toEqual([3, 103]);
  } finally {
    instance.destroy();
  }
});

test('startup refreshes existing peek subscriptions after a readback-driven execution', async () => {
  const fixture = createSceneFixture();
  const count = fixture.makeBuffer('uint32', Uint32Array.of(0));
  const scene = defineOperationRun({
    parameters,
    createInputs: () => null,
    build: () => ({
      outputs: {count},
      update: ({threshold}) => count.write(Uint32Array.of(threshold))
    }),
    interaction: {
      kind: 'probe',
      hint: 'probe count',
      resolve(_pointer, {outputs, peek}) {
        const liveCount = peek(outputs.count)?.[0];
        return {
          readout: liveCount === undefined ? 'count pending' : `count ${liveCount}`,
          values: liveCount === 1 ? {threshold: 2} : undefined
        };
      }
    },
    draw: []
  });
  const instance = (await scene(fixture.context)) as RunInstance;
  try {
    expect(instance.debug.getRunCount()).toBe(2);
    expect(instance.debug.getReadout()).toBe('count 2');
    instance.setPointer?.([16, 16]);
    expect(instance.debug.getReadout()).toBe('count 2');
  } finally {
    instance.destroy();
  }
});

test('auto line ramps use each drawn prefix of a shared resident values buffer', async () => {
  const fixture = createSceneFixture();
  const segments = fixture.makeBuffer('float32x4', new Float32Array(12), 3);
  const segmentValues = fixture.makeBuffer('float32', Float32Array.of(1, 2, 1000));
  const shortCount = fixture.makeBuffer('uint32', Uint32Array.of(2));
  const fullCount = fixture.makeBuffer('uint32', Uint32Array.of(3));
  const scene = defineOperationRun({
    parameters,
    createInputs: () => null,
    build: () => ({
      outputs: {},
      update: ({threshold}) => {
        shortCount.write(Uint32Array.of(threshold === 1 ? 2 : 1));
        segmentValues.write(Float32Array.of(1, 2, threshold === 3 ? -1000 : 1000));
      }
    }),
    draw: [
      {layer: 'lines', segments, segmentValues, count: shortCount},
      {layer: 'lines', segments, segmentValues, count: fullCount}
    ]
  });
  const instance = (await scene(fixture.context)) as RunInstance;
  try {
    await expect(instance.debug.settle(1000)).resolves.toEqual({status: 'settled'});
    expect(testState.ranges.get(shortCount.buffer)).toEqual([1, 2]);
    expect(testState.ranges.get(fullCount.buffer)).toEqual([1, 1000]);
    instance.setParameters?.({threshold: 3});
    await expect(instance.debug.settle(1000)).resolves.toEqual({status: 'settled'});
    expect(testState.ranges.get(shortCount.buffer)).toEqual([1, 1]);
    expect(testState.ranges.get(fullCount.buffer)).toEqual([-1000, 2]);
  } finally {
    instance.destroy();
  }
});

test('sequential uint32 line ranges ignore missing words and reset an all-missing prefix', async () => {
  const fixture = createSceneFixture();
  const missing = 0xffffffff;
  const segments = fixture.makeBuffer('float32x4', new Float32Array(16), 4);
  const count = fixture.makeBuffer('uint32', Uint32Array.of(3));
  const segmentValues = fixture.makeBuffer('uint32', Uint32Array.of(1, 2, missing, 1000));
  const scene = defineOperationRun({
    parameters,
    createInputs: () => null,
    build: () => ({
      outputs: {},
      update: ({threshold}) => {
        if (threshold === 2) segmentValues.write(Uint32Array.of(missing, missing, missing, 1000));
      }
    }),
    draw: [{layer: 'lines', segments, segmentValues, count, ramp: 'sequential'}]
  });
  const instance = (await scene(fixture.context)) as RunInstance;
  try {
    await expect(instance.debug.settle(1000)).resolves.toEqual({status: 'settled'});
    expect(testState.ranges.get(count.buffer)).toEqual([1, 2]);
    instance.setParameters?.({threshold: 2});
    await expect(instance.debug.settle(1000)).resolves.toEqual({status: 'settled'});
    expect(testState.ranges.get(count.buffer)).toEqual([0, 1]);
  } finally {
    instance.destroy();
  }
});
