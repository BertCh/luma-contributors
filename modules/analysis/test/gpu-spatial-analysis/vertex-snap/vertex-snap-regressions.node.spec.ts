// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, describe, expect, it, vi} from 'vitest';
import {
  getGPUVertexSnapParameterValues,
  GPUVertexSnap,
  GPU_VERTEX_SNAP_NO_REFERENCE
} from '../../../src/gpu-spatial-analysis/vertex-snap/gpu-vertex-snap';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

it('rejects float32 tolerance overflow before writing the target', () => {
  const target = new Float32Array(5).fill(7);
  expect(() => getGPUVertexSnapParameterValues({tolerance: 1e39}, target)).toThrow(/float32/);
  expect(target).toEqual(new Float32Array(5).fill(7));
});

it.each([
  0, 8
])('rejects co-bound writable ranges at offsets 0 and %i before adding any BVH nodes', byteOffset => {
  const graph = new GPUCommandGraph(device);
  const storage = createTransientView(graph, 'output-storage', 'uint32', 65);
  const positions = graph.createDataView(storage.buffer, {format: 'float32x2', length: 1});
  const props = {
    positions: createTransientView(graph, 'positions', 'float32x2', 1),
    referencePositions: createTransientView(graph, 'references', 'float32x2', 65),
    parameters: createTransientView(graph, 'parameters', 'float32', 4)
  };
  const overlapping = graph.createDataView(storage.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset
  });
  const additions = vi.spyOn(graph, 'addComputePass');
  expect(() =>
    graph.add(new GPUVertexSnap({...props, output: {positions, referenceRows: overlapping}}))
  ).toThrow(/output\.positions.*output\.referenceRows.*aligned/);
  expect(additions).not.toHaveBeenCalled();
  const referenceRows = graph.createDataView(storage.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  // A valid BVH contribution with the same prefix can still be added to this graph.
  graph.add(new GPUVertexSnap({...props, output: {positions, referenceRows}}));
  expect(additions.mock.calls.length).toBeGreaterThan(1);
});

function snapOnCPU(vertices: number[], references: number[], tolerance: number) {
  const graph = new GPUCommandGraph(device);
  const positionCount = vertices.length / 2;
  const positions = createTransientView(graph, 'positions', 'float32x2', positionCount);
  const referencePositions = createTransientView(
    graph,
    'references',
    'float32x2',
    references.length / 2
  );
  const parameters = createTransientView(graph, 'parameters', 'float32', 4);
  const output = {
    positions: createTransientView(graph, 'snapped', 'float32x2', positionCount),
    referenceRows: createTransientView(graph, 'reference-rows', 'uint32', positionCount)
  };
  const memory = createCPUGraphMemory();
  memory.write(positions, vertices);
  memory.write(referencePositions, references);
  memory.write(parameters, getGPUVertexSnapParameterValues({tolerance}));
  const snap = new GPUVertexSnap({positions, referencePositions, parameters, output});
  executeCommandNodesOnCPU(snap.getCommandNodes(graph), memory);
  return {
    referenceRows: Array.from(memory.readUint32(output.referenceRows)),
    positionWords: Array.from(memory.readUint32(output.positions))
  };
}

function positionWords(positions: number[]): number[] {
  return Array.from(new Uint32Array(Float32Array.from(positions).buffer));
}

describe('vertex snap distance comparisons', () => {
  useCPUExecutorTestHooks();

  it.each([
    {exponent: -80, referenceCount: 1},
    {exponent: 71, referenceCount: 1},
    {exponent: -80, referenceCount: 65},
    {exponent: 71, referenceCount: 65}
  ])('keeps a strict tolerance of 2^$exponent with $referenceCount references', ({
    exponent,
    referenceCount
  }) => {
    const tolerance = 2 ** exponent;
    const distance = tolerance / 2;
    const atLimit = distance + tolerance;
    const references = [distance, 0];
    for (let row = 1; row < referenceCount; row++) {
      // Put the other tied reference last in row order and first in spatial order.
      references.push(row === referenceCount - 1 ? -distance : 4 * tolerance, 0);
    }
    expect(snapOnCPU([0, 0, atLimit, 0], references, tolerance)).toEqual({
      referenceRows: [0, GPU_VERTEX_SNAP_NO_REFERENCE],
      positionWords: positionWords([distance, 0, atLimit, 0])
    });
  });

  it.each([3, 65])('preserves ordinary output words with %i references', referenceCount => {
    const references = [-1, 0, 1, 0, 3, 1];
    for (let row = 3; row < referenceCount; row++) references.push(20, 20);
    // Pin the words emitted by the original dot-product comparison, including an unsnapped -0.
    expect(snapOnCPU([0, 0, 3, 2, 5, 1, 8, -0], references, 2)).toEqual({
      referenceRows: [0, 2, GPU_VERTEX_SNAP_NO_REFERENCE, GPU_VERTEX_SNAP_NO_REFERENCE],
      positionWords: positionWords([-1, 0, 3, 1, 5, 1, 8, -0])
    });
  });

  it.each([
    2, 65
  ])('ranks tiny candidate distances with an ordinary tolerance and %i references', referenceCount => {
    const closer = 2 ** -81;
    const references = [closer * 2, 0, 0, closer];
    for (let row = 2; row < referenceCount; row++) references.push(2, 2);
    expect(snapOnCPU([0, 0], references, 1)).toEqual({
      referenceRows: [1],
      positionWords: positionWords([0, closer])
    });
  });
});
