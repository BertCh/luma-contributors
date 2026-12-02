// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUNearestFeatureWeights} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-nearest-feature-weights';
import {
  GPU_PLANAR_SPATIAL_CONTEXT,
  type GPUSpatialContext
} from '../../../src/analysis-core/contracts/spatial-context';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {adaptMultipartNearestUniforms} from './multipart-nearest-executor';

function runInverseDistanceEmit(
  power: number,
  distances: Float32Array,
  options: {compareLegacy?: boolean; distanceFloor?: number} = {}
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const rowCount = distances.length;
    const input = <Format extends 'uint32' | 'float32'>(
      name: string,
      format: Format,
      values: Uint32Array | Float32Array
    ) => {
      const view = createTransientView(graph, name, format, values.length);
      memory.write(view, values);
      return view;
    };
    const neighborDistances = input('distances', 'float32', distances);
    const output = {
      offsets: input(
        'offsets',
        'uint32',
        Uint32Array.from({length: rowCount + 1}, (_, row) => row)
      ),
      neighbors: createTransientView(graph, 'neighbors', 'uint32', rowCount),
      weights: createTransientView(graph, 'weights', 'float32', rowCount),
      status: {overflow: createTransientView(graph, 'overflow', 'uint32', 1)}
    };
    const adapter = new GPUNearestFeatureWeights({
      neighborRows: input(
        'rows',
        'uint32',
        Uint32Array.from({length: rowCount}, (_, row) => row)
      ),
      neighborCounts: input('counts', 'uint32', new Uint32Array(rowCount).fill(1)),
      neighborDistances,
      slotCapacity: 1,
      weightType: 'inverse-distance',
      power,
      distanceFloor: options.distanceFloor,
      output
    });
    const emit = adapter.getCommandNodes(graph).find(node => node.id === `${adapter.id}-emit`);
    expect(emit).toBeDefined();
    executeCommandNodesOnCPU(adaptMultipartNearestUniforms([emit]), memory);
    if (options.compareLegacy) {
      const legacy = createTransientView(graph, 'legacy', 'float32', rowCount);
      executeCommandNodesOnCPU(
        [
          createWGSLKernelNode(graph, {
            id: 'legacy-inverse-distance',
            operation: 'nearest-weights-oracle',
            invocationCount: rowCount,
            bindings: [
              {name: 'distances', view: neighborDistances, type: 'f32', access: 'read'},
              {name: 'weights', view: legacy, type: 'f32', access: 'read_write'}
            ],
            declarations: `const POWER: f32 = ${Math.fround(power)};`,
            body: `let safeDistance = max(distances[distancesOffset + index], 1e-6);
  let weight = 1.0 / pow(safeDistance, POWER);
  weights[weightsOffset + index] = select(0.0, weight, weight < 3.0e38);`
          })
        ],
        memory
      );
      expect(memory.readUint32(output.weights)).toEqual(memory.readUint32(legacy));
    }
    return memory.readFloat32(output.weights);
  } finally {
    device.destroy();
  }
}

it.each([126.5, 127.9, 127.99999])('keeps a finite inverse-distance weight at power %s', power => {
  const [weight] = runInverseDistanceEmit(power, Float32Array.of(0.5));
  const expected = Math.fround(2 ** Math.fround(power));
  expect(Number.isFinite(weight)).toBe(true);
  expect(weight / expected).toBeCloseTo(1, 5);
});

it.each([
  128, 256
])('writes zero for an unrepresentable inverse-distance weight at power %s', power => {
  expect(runInverseDistanceEmit(power, Float32Array.of(0.5))[0]).toBe(0);
});

it.each([
  0.5, 1, 2, 2.5, 4
])('preserves the ordinary inverse-distance output words at power %s', power => {
  runInverseDistanceEmit(power, Float32Array.of(0, 0.25, 0.5, 1, 1.03, 2, 3.14, 10, 100), {
    compareLegacy: true
  });
});

it('preserves normal and subnormal weights at large distances', () => {
  const weights = runInverseDistanceEmit(2, Float32Array.of(2 ** 62, 2 ** 63, 2 ** 64, 2 ** 65));
  expect(new Uint32Array(weights.buffer)).toEqual(
    Uint32Array.of(0x01800000, 0x00800000, 0x00200000, 0x00080000)
  );
});

it('preserves the finite weight immediately above the subnormal distance overflow boundary', () => {
  const overflowDistance = 2 ** -128;
  const finiteDistance = overflowDistance + 2 ** -149;
  const [overflowWeight, finiteWeight] = runInverseDistanceEmit(
    1,
    Float32Array.of(overflowDistance, finiteDistance),
    {distanceFloor: 2 ** -149}
  );
  expect(overflowWeight).toBe(0);
  expect(finiteWeight / Math.fround(1 / finiteDistance)).toBeCloseTo(1, 5);
});

it('nearest feature weights carry the join context and require distance-compatible frames', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `context-${serial++}`, format, length);
  const create = (spatialContext?: GPUSpatialContext) =>
    new GPUNearestFeatureWeights({
      spatialContext,
      slotCapacity: 2,
      neighborRows: view('uint32', 6),
      neighborCounts: view('uint32', 3),
      neighborDistances: view('float32', 6),
      output: {
        offsets: view('uint32', 4),
        neighbors: view('uint32', 6),
        weights: view('float32', 6),
        distances: view('float32', 6),
        status: {overflow: view('uint32', 1)}
      }
    });
  const greatCircle = {
    coordinateSpace: 'longitude-latitude',
    metric: 'great-circle',
    units: 'kilometers'
  } as const;
  expect(create().outputWeights.spatialContext).toBe(GPU_PLANAR_SPATIAL_CONTEXT);
  const adapter = create(greatCircle);
  expect(adapter.outputWeights.spatialContext).toEqual(greatCircle);
  expect(adapter.outputWeights.spatialContext).not.toBe(greatCircle);
  Reflect.set(greatCircle, 'metric', 'native');
  expect(adapter.outputWeights.spatialContext?.metric).toBe('great-circle');
  expect(Object.isFrozen(adapter.props.spatialContext)).toBe(true);
  expect(adapter.outputWeights.distances).toBe(adapter.props.output.distances);
  expect(adapter.outputWeights.information?.provenance).toEqual({
    source: 'GPUNearestFeatureWeights',
    criterion: 'knn',
    neighborCount: 2
  });
  const lambert = {
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters',
    frame: {id: 'local', kind: 'local-lambert-equal-area'}
  } as const;
  expect(() => create(lambert)).toThrow(/measures distance/);
  expect(() =>
    create({...lambert, frame: {...lambert.frame, kind: 'local-azimuthal-equidistant'}})
  ).not.toThrow();
  device.destroy();
});
