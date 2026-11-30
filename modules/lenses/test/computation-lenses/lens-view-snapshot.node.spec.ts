// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {Buffer, type BufferProps, type Device} from '@luma.gl/core';
import {GPUCommandGraph, GraphDataView, createTransientView} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/index';
import {expect, test, vi, type MockInstance} from 'vitest';
import {
  addLensViewSnapshot,
  getLensCaptureNames,
  LensCommandGraph,
  readLensViewSnapshot,
  submitLensGraph
} from '../../src/computation-lenses/lens-view-snapshot';
import {
  runRasterLens,
  type RunRasterLensProps
} from '../../src/computation-lenses/scenarios/gpu-raster/raster-lens-harness';
import {runS2Lens} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/s2-lens-run';
import {runSpatialScenario} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/spatial-scenario-utils';
import {getSpatialOperatorEntry} from '../../src/gpu-spatial-analysis/computation-pack/pack';

function trackSnapshotBuffers(device: Device) {
  const createBuffer = device.createBuffer.bind(device);
  const snapshots: {
    buffer: Buffer;
    destroy: MockInstance<Buffer['destroy']>;
  }[] = [];
  vi.spyOn(device, 'createBuffer').mockImplementation((props: BufferProps | ArrayBufferView) => {
    const buffer = createBuffer(props);
    if (buffer.id.endsWith('-snapshots'))
      snapshots.push({buffer, destroy: vi.spyOn(buffer, 'destroy')});
    return buffer;
  });
  return snapshots;
}

test('failed attachment releases staging and preserves only previously attached capture names', () => {
  const device = createNullWebGPUDevice();
  const graph = new LensCommandGraph(device);
  const view = createTransientView(graph, 'source', 'uint32', 1);
  const snapshots = trackSnapshotBuffers(device);
  const first = addLensViewSnapshot(graph, device, {
    id: 'first',
    views: {retained: view}
  });
  const compiled = graph.compile();
  try {
    expect(() =>
      addLensViewSnapshot(graph, device, {
        id: 'second',
        views: {phantom: view}
      })
    ).toThrow(/already been compiled/);
    expect(snapshots).toHaveLength(2);
    expect(snapshots[1].buffer.destroyed).toBe(true);
    expect(snapshots[1].destroy).toHaveBeenCalledTimes(1);
    expect(snapshots[0].buffer.destroyed).toBe(false);
    expect(getLensCaptureNames(graph)).toEqual(['retained']);
  } finally {
    first.arena.destroy();
    compiled.destroy();
    vi.restoreAllMocks();
    device.destroy();
  }
});

test('a capture registered by a views getter remains visible after the outer attachment', () => {
  const device = createNullWebGPUDevice();
  const graph = new LensCommandGraph(device);
  const view = createTransientView(graph, 'source', 'uint32', 1);
  let inner: ReturnType<typeof addLensViewSnapshot> | undefined;
  let outer: ReturnType<typeof addLensViewSnapshot> | undefined;
  try {
    outer = addLensViewSnapshot(graph, device, {
      id: 'outer',
      views: {
        get outer() {
          inner ??= addLensViewSnapshot(graph, device, {id: 'inner', views: {inner: view}});
          return view;
        }
      }
    });
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder).toEqual(['inner-snapshot-tap', 'outer-snapshot-tap']);
      expect(getLensCaptureNames(graph)).toEqual(['outer', 'inner']);
    } finally {
      compiled.destroy();
    }
  } finally {
    outer?.arena.destroy();
    inner?.arena.destroy();
    device.destroy();
  }
});

test('a packed CommonJS graph data view retains its offset, shape and type in a snapshot', async () => {
  const require = createRequire(import.meta.url);
  const graphModule =
    require('@luma.gl/graph/gpu-core') as typeof import('@luma.gl/graph/gpu-core');
  const device = createNullWebGPUDevice();
  const graph = new graphModule.GPUCommandGraph(device);
  const data = new Float32Array([100, 1.25, -2.5, 200]);
  const buffer = device.createBuffer({data, usage: Buffer.COPY_SRC});
  try {
    const handle = graph.importBuffer(
      {id: 'source', byteLength: data.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format: 'float32x2',
      length: 1,
      byteOffset: 4
    });
    expect(view).not.toBeInstanceOf(GraphDataView);
    const snapshot = addLensViewSnapshot(graph, device, {
      id: 'mixed',
      views: {pair: view}
    });
    try {
      const compiled = graph.compile();
      try {
        submitLensGraph(device, compiled, {parameters: undefined});
        const captures = await readLensViewSnapshot(snapshot, {
          graphId: graph.id
        });
        expect(captures).toHaveLength(1);
        expect(captures[0]).toMatchObject({
          resource: 'source',
          components: 2,
          elementType: 'f32'
        });
        expect(Array.from(captures[0].values)).toEqual([1.25, -2.5]);
      } finally {
        compiled.destroy();
      }
    } finally {
      snapshot.arena.destroy();
    }
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

test.each(['native', 'CommonJS'])('strided %s snapshots keep their previous error', format => {
  const require = createRequire(import.meta.url);
  const graphModule =
    require('@luma.gl/graph/gpu-core') as typeof import('@luma.gl/graph/gpu-core');
  const device = createNullWebGPUDevice();
  const graph =
    format === 'native' ? new GPUCommandGraph(device) : new graphModule.GPUCommandGraph(device);
  const handle = graph.createTransientBuffer({
    id: 'strided',
    byteLength: 16,
    usage: Buffer.COPY_SRC
  });
  const view = graph.createDataView(handle, {format: 'uint32', length: 2, byteStride: 8});
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    expect(() => addLensViewSnapshot(graph, device, {id: 'test', views: {f: view}})).toThrow(
      format === 'native'
        ? 'Capture view "f" must be packed'
        : 'test-snapshots slot "f" byteLength must be a non-negative multiple of 4'
    );
    expect(createBuffer).not.toHaveBeenCalled();
    expect(getLensCaptureNames(graph)).toEqual([]);
  } finally {
    createBuffer.mockRestore();
    device.destroy();
  }
});

function rasterProps(device: Device, scenarioId = 'gpu-raster.snapshot-probe'): RunRasterLensProps {
  return {
    device,
    scenarioId,
    label: 'snapshot probe',
    domain: 'gpu-raster',
    grid: {
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    },
    coordinateModel: 'projected',
    unit: 'm',
    dataset: {id: 'fixture', version: '1'},
    async build(session) {
      session.input('source', 'uint32', [73]);
    }
  };
}

test.each([
  'compile',
  'description',
  'submit',
  'timing',
  'success'
] as const)('raster staging is released once through %s', async stage => {
  const device = createNullWebGPUDevice();
  const snapshots = trackSnapshotBuffers(device);
  try {
    const failure = new Error(`injected ${stage} failure`);
    const props = rasterProps(device, stage === 'description' ? 'gpu-raster.bad:id' : undefined);
    if (stage === 'compile')
      vi.spyOn(LensCommandGraph.prototype, 'compileAsync').mockRejectedValueOnce(failure);
    if (stage === 'submit')
      vi.spyOn(device, 'submit').mockImplementationOnce(() => {
        throw failure;
      });
    if (stage === 'timing') {
      const compileAsync = LensCommandGraph.prototype.compileAsync;
      vi.spyOn(LensCommandGraph.prototype, 'compileAsync').mockImplementationOnce(async function (
        this: LensCommandGraph,
        options
      ) {
        const compiled = await compileAsync.call(this, options);
        const encode = compiled.encode.bind(compiled);
        vi.spyOn(compiled, 'encode').mockImplementationOnce((encoder, options) => {
          const encoding = encode(encoder, options);
          Object.defineProperty(encoding, 'canReadGPUTimings', {
            value: true
          });
          vi.spyOn(encoding, 'readTimings').mockRejectedValueOnce(failure);
          return encoding;
        });
        return compiled;
      });
      vi.spyOn(device.features, 'has').mockReturnValue(true);
    }
    const run = runRasterLens(props);
    if (stage === 'success') {
      const result = await run;
      expect(Array.from(result.captures!.snapshots![0].values)).toEqual([73]);
    } else if (stage === 'description') {
      await expect(run).rejects.toThrow(/graph id.*must not contain/);
    } else {
      await expect(run).rejects.toThrow(failure);
    }
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0].destroy).toHaveBeenCalledTimes(1);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

test.each([
  's2',
  'spatial'
] as const)('%s snapshots are destroyed once after compile rejection', async runner => {
  const device = createNullWebGPUDevice();
  const snapshots = trackSnapshotBuffers(device);
  const failure = new Error('injected compile failure');
  vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockRejectedValueOnce(failure);
  try {
    const graph = new LensCommandGraph(device);
    const spatialView = createTransientView(graph, 'spatial-source', 'uint32', 1);
    const run =
      runner === 's2'
        ? runS2Lens(device, {
            scenarioId: 'gpu-spatial-analysis.snapshot-probe',
            element: 'fixture',
            datasets: [],
            build: (_graph, uploads) => ({
              source: {
                view: uploads.view('source', new Uint32Array([1]), 'uint32')
              }
            })
          })
        : runSpatialScenario({
            id: 'gpu-spatial-analysis.snapshot-probe',
            graph,
            encodeOptions: {parameters: undefined},
            views: {source: spatialView},
            entry: {
              ...getSpatialOperatorEntry('GPUSpatialTwoStageLeastSquares')!,
              choices: []
            },
            choices: {},
            datasetVersion: '1',
            seed: 1,
            axes: {},
            tags: {}
          });
    await expect(run).rejects.toThrow(failure);
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0].destroy).toHaveBeenCalledTimes(1);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

test.each([
  'raster',
  's2'
] as const)('%s releases buffers and staging when the first disposer throws after compile rejects', async runner => {
  const device = createNullWebGPUDevice();
  const snapshots = trackSnapshotBuffers(device);
  const createBuffer = vi.mocked(device.createBuffer);
  const cleanupFailure = new Error('injected disposer failure');
  const disposer = {
    destroy: vi.fn(() => {
      throw cleanupFailure;
    })
  };
  vi.spyOn(LensCommandGraph.prototype, 'compileAsync').mockRejectedValueOnce(
    new Error('injected compile failure')
  );
  try {
    const run =
      runner === 'raster'
        ? runRasterLens({
            ...rasterProps(device),
            async build(session) {
              session.track(disposer);
              session.output('output', 'uint32');
            }
          })
        : runS2Lens(device, {
            scenarioId: 'gpu-spatial-analysis.snapshot-probe',
            element: 'fixture',
            datasets: [],
            build: (_graph, uploads) => {
              uploads.own(disposer);
              return {output: {view: uploads.view('output', new Uint32Array([1]), 'uint32')}};
            }
          });
    await expect(run).rejects.toThrow(cleanupFailure);
    expect(disposer.destroy).toHaveBeenCalledTimes(1);
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0].destroy).toHaveBeenCalledTimes(1);
    const buffers = createBuffer.mock.results.map(result => result.value as Buffer);
    expect(buffers).toHaveLength(2);
    expect(buffers.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

test.each([
  -1,
  1.5,
  NaN,
  Infinity,
  2 ** 32
])('raster output length %s is rejected before device allocation', async length => {
  const device = createNullWebGPUDevice();
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    await expect(
      runRasterLens({
        ...rasterProps(device),
        async build(session) {
          session.output('output', 'uint32', false, length);
        }
      })
    ).rejects.toThrow(new RangeError('Invalid array length'));
    expect(createBuffer).not.toHaveBeenCalled();
  } finally {
    createBuffer.mockRestore();
    device.destroy();
  }
});

test('raster outputs are allocated by size without initial data for every format', async () => {
  const device = createNullWebGPUDevice();
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    const result = await runRasterLens({
      ...rasterProps(device),
      async build(session) {
        for (const format of ['float32', 'uint32', 'sint32'] as const) {
          for (const length of [0, 3]) {
            const name = `${format}-${length}`;
            const view = session.output(name, format, {role: 'output'}, length);
            expect(view).toMatchObject({
              format,
              length,
              buffer: {
                id: name,
                transient: false,
                byteLength: length * 4,
                usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
              }
            });
            expect(createBuffer.mock.calls.at(-1)?.[0]).toEqual({
              id: `gpu-raster-snapshot-probe-${name}`,
              byteLength: length * 4,
              usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
            });
          }
        }
      }
    });
    expect(result.captures!.snapshots.map(snapshot => Array.from(snapshot.values))).toEqual([
      [],
      [0, 0, 0],
      [],
      [0, 0, 0],
      [],
      [0, 0, 0]
    ]);
  } finally {
    createBuffer.mockRestore();
    device.destroy();
  }
});
