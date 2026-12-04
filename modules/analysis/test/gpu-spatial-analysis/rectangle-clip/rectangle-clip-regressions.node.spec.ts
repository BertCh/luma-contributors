// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {GPURectangleClip} from '../../../src/gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

useCPUExecutorTestHooks();
const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createClip(
  coordinates: number[],
  offsets: number[],
  bounds: number[],
  geometryType: 'lines' | 'polygons',
  lineCapacity = offsets.length - 1,
  vertexCapacity = 12
) {
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  const positions = createTransientView(
    graph,
    'input-positions',
    'float32x2',
    coordinates.length / 2
  );
  const lineOffsets = createTransientView(graph, 'input-offsets', 'uint32', offsets.length);
  const parameters = createTransientView(graph, 'bounds', 'float32', 4);
  const output = {
    positions: createTransientView(graph, 'positions', 'float32x2', vertexCapacity),
    lineOffsets: createTransientView(graph, 'offsets', 'uint32', lineCapacity + 1),
    status: {
      count: createTransientView(graph, 'count', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1),
      requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
      vertexCount: createTransientView(graph, 'vertex-count', 'uint32', 1),
      requiredVertexCount: createTransientView(graph, 'required-vertices', 'uint32', 1)
    },
    sourceLineIndices:
      geometryType === 'lines' && lineCapacity > 0
        ? createTransientView(graph, 'sources', 'uint32', lineCapacity)
        : undefined
  };
  const geometry =
    geometryType === 'lines'
      ? ({geometryType, lineOffsets} as const)
      : ({
          geometryType,
          ringOffsets: lineOffsets,
          polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', 2),
          featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', 2)
        } as const);
  memory.write(positions, Float32Array.from(coordinates));
  memory.write(lineOffsets, Uint32Array.from(offsets));
  memory.write(parameters, Float32Array.from(bounds));
  memory.write(output.positions, new Float32Array(vertexCapacity * 2).fill(777));
  const contributor = new GPURectangleClip({...geometry, positions, parameters, output});
  return {graph, memory, output, contributor};
}

it.each([
  0, 1
])('publishes only the retained vertex prefix with %i output line slots', lineCapacity => {
  const {graph, memory, output, contributor} = createClip(
    [0, 0, 1, 0, 0, 1, 1, 1],
    [0, 2, 4],
    [-1, -1, 2, 2],
    'lines',
    lineCapacity,
    4
  );

  executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  expect(Array.from(memory.readUint32(output.lineOffsets))).toEqual(lineCapacity ? [0, 2] : [0]);
  if (output.sourceLineIndices)
    expect(Array.from(memory.readUint32(output.sourceLineIndices))).toEqual([0]);
  expect(Array.from(memory.readFloat32(output.positions, 8))).toEqual(
    lineCapacity ? [0, 0, 1, 0, 777, 777, 777, 777] : Array(8).fill(777)
  );
  expect(memory.readUint32(output.status.count)[0]).toBe(lineCapacity);
  expect(memory.readUint32(output.status.vertexCount)[0]).toBe(lineCapacity * 2);
  expect(memory.readUint32(output.status.requiredCount)[0]).toBe(2);
  expect(memory.readUint32(output.status.requiredVertexCount)[0]).toBe(4);
  expect(memory.readUint32(output.status.overflow)[0]).toBe(1);
});

it('keeps continuations of the retained line and skips continuations of the rejected line', () => {
  const {graph, memory, output, contributor} = createClip(
    [0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1],
    [0, 3, 6],
    [-1, -1, 3, 2],
    'lines',
    1
  );
  executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  expect(Array.from(memory.readUint32(output.lineOffsets))).toEqual([0, 3]);
  expect(Array.from(memory.readFloat32(output.positions, 12))).toEqual([
    0, 0, 1, 0, 2, 0, 777, 777, 777, 777, 777, 777
  ]);
  expect(memory.readUint32(output.status.vertexCount)[0]).toBe(3);
  expect(memory.readUint32(output.status.requiredVertexCount)[0]).toBe(6);
});

const LARGE_COORDINATE = 2 ** 25;

it.each([
  {
    geometryType: 'lines' as const,
    positions: [-4.25, -0.2, 7.5, 2.75],
    offsets: [0, 2],
    // Only the two x words were outside the represented bounds in the base output.
    words: [1060320051, 1065711962, 1075000115, 1069081685]
  },
  {
    geometryType: 'polygons' as const,
    positions: [-2.25, -0.2, 3.5, 4.75, 4.3, -2.5],
    offsets: [0, 3],
    words: [
      1075000115, 1074161254, 1075000115, 3209481421, 1060320051, 3209481421, 1060320051, 1074161254
    ]
  }
])('preserves ordinary in-bounds float32 output words for $geometryType', ({
  geometryType,
  positions,
  offsets,
  words
}) => {
  const {graph, memory, output, contributor} = createClip(
    positions,
    offsets,
    [0.7, -0.8, 2.3, 2.1],
    geometryType
  );
  executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  const count = memory.readUint32(output.status.vertexCount)[0];
  expect(Array.from(memory.readUint32(output.lineOffsets))).toEqual([0, words.length / 2]);
  expect(memory.readUint32(output.status.count)[0]).toBe(1);
  expect(memory.readUint32(output.status.requiredCount)[0]).toBe(1);
  expect(memory.readUint32(output.status.requiredVertexCount)[0]).toBe(words.length / 2);
  expect(memory.readUint32(output.status.overflow)[0]).toBe(0);
  expect(Array.from(memory.readUint32(output.positions, count * 2))).toEqual(words);
});

it.each([
  {lowerBound: 2 ** -25, endpoint: 2, expectedWord: 855638016},
  {lowerBound: -(2 ** -25), endpoint: 1, expectedWord: 0}
])('publishes the correct word for a crossing rounded to zero at $lowerBound', ({
  lowerBound,
  endpoint,
  expectedWord
}) => {
  const {graph, memory, output, contributor} = createClip(
    [-1, 0, endpoint, 0],
    [0, 2],
    [lowerBound, -1, 1, 1],
    'lines'
  );
  executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  expect(memory.readUint32(output.status.vertexCount)[0]).toBe(2);
  expect(Array.from(memory.readUint32(output.positions, 4))).toEqual([
    expectedWord,
    0,
    1065353216,
    0
  ]);
});

it.each([
  {
    name: 'true corner touch',
    line: [-LARGE_COORDINATE, -LARGE_COORDINATE, LARGE_COORDINATE, LARGE_COORDINATE],
    bounds: [0, -1, 1, 0],
    expected: []
  },
  {
    name: 'true corner touch away from zero',
    line: [
      -LARGE_COORDINATE,
      -LARGE_COORDINATE / 2 + 2,
      LARGE_COORDINATE,
      LARGE_COORDINATE / 2 + 2
    ],
    bounds: [-2, -1, 0, 1],
    expected: []
  },
  {
    name: 'corner miss with equal rounded parameters',
    line: [-LARGE_COORDINATE, -LARGE_COORDINATE, LARGE_COORDINATE, LARGE_COORDINATE],
    bounds: [0, -2, 1, -1],
    expected: []
  }
])('clips a line with $name', ({line, bounds, expected}) => {
  const {graph, memory, output, contributor} = createClip(line, [0, 2], bounds, 'lines');
  executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  const count = Number(expected.length > 0);
  expect(Array.from(memory.readUint32(output.lineOffsets))).toEqual([0, expected.length / 2]);
  expect(memory.readUint32(output.status.requiredCount)[0]).toBe(count);
  expect(memory.readUint32(output.status.requiredVertexCount)[0]).toBe(expected.length / 2);
  expect(memory.readUint32(output.status.overflow)[0]).toBe(0);
  if (count)
    expect(Array.from(memory.readFloat32(output.positions, expected.length))).toEqual(expected);
});

it('writes to the output and status views captured before lowering', () => {
  const {graph, memory, output, contributor} = createClip(
    [-2, 1, 2, 1],
    [0, 2],
    [0, 0, 1, 2],
    'lines'
  );
  const {
    positions,
    status: {count}
  } = output;
  output.positions = createTransientView(
    graph,
    'replacement-positions',
    'float32x2',
    positions.length
  );
  output.status.count = createTransientView(graph, 'replacement-count', 'uint32', 1);
  memory.write(output.positions, new Float32Array(24).fill(999));
  memory.write(count, new Uint32Array([777]));
  memory.write(output.status.count, new Uint32Array([999]));
  executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  expect(Array.from(memory.readFloat32(positions, 4))).toEqual([0, 1, 1, 1]);
  expect(Array.from(memory.readFloat32(output.positions, 4))).toEqual([999, 999, 999, 999]);
  expect(memory.readUint32(count)[0]).toBe(1);
  expect(memory.readUint32(output.status.count)[0]).toBe(999);
});
