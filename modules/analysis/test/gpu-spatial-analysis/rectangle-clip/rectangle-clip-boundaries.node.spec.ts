// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createLineClipCountNode,
  createLineClipEmitNode
} from '../../../src/gpu-spatial-analysis/rectangle-clip/rectangle-clip-kernels';
import {RECTANGLE_CROSSING_WGSL} from '../../../src/gpu-spatial-analysis/rectangle-clip/rectangle-crossing-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createRandom} from '../outline-geometry/geometry-fixture';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {LINE_BOUNDARY_FIXTURES} from './rectangle-clip-boundary-fixtures';
import {reverseClipCoordinates, TIED_FACE_LINE_FIXTURE} from './rectangle-clip-extreme-fixtures';
import {getFloat32Words, getLineFaceCrossingWords} from './rectangle-clip-rational-reference';

function runClip(coordinates: number[], offsets: number[], bounds: number[]) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  const vertexCount = coordinates.length / 2;
  const positions = createTransientView(graph, 'positions', 'float32x2', vertexCount);
  const lineOffsets = createTransientView(graph, 'line-offsets', 'uint32', offsets.length);
  const parameters = createTransientView(graph, 'parameters', 'float32', bounds.length);
  const counts = createTransientView(graph, 'counts', 'uint32', vertexCount);
  const startFlags = createTransientView(graph, 'start-flags', 'uint32', vertexCount);
  const starts = createTransientView(graph, 'starts', 'uint32', vertexCount);
  const lineIndices = createTransientView(graph, 'line-indices', 'uint32', vertexCount);
  const outputPositions = createTransientView(graph, 'out-positions', 'float32x2', vertexCount * 2);
  const outputLineOffsets = createTransientView(graph, 'out-offsets', 'uint32', vertexCount + 1);
  memory.write(positions, Float32Array.from(coordinates));
  memory.write(lineOffsets, Uint32Array.from(offsets));
  memory.write(parameters, Float32Array.from(bounds));
  const inputs = {operation: 'rectangle-clip', positions, lineOffsets, parameters};
  try {
    executeCommandNodesOnCPU(
      [createLineClipCountNode(graph, {...inputs, id: 'count', counts, startFlags})],
      memory
    );
    let vertices = 0;
    let lines = 0;
    memory.write(
      starts,
      memory.readUint32(counts).map(count => {
        const start = vertices;
        vertices += count;
        return start;
      })
    );
    memory.write(
      lineIndices,
      memory.readUint32(startFlags).map(flag => {
        const line = lines;
        lines += flag;
        return line;
      })
    );
    executeCommandNodesOnCPU(
      [
        createLineClipEmitNode(graph, {
          ...inputs,
          id: 'emit',
          starts,
          lineIndices,
          outputPositions,
          outputLineOffsets
        })
      ],
      memory
    );
    return {
      words: memory.readUint32(outputPositions, vertices * 2),
      offsets: memory.readUint32(outputLineOffsets, lines)
    };
  } finally {
    device.destroy();
  }
}

it.each(LINE_BOUNDARY_FIXTURES)('clips a line at the $name in both directions', fixture => {
  const {words, offsets} = runClip(fixture.coordinates, [0, 2, 4], fixture.bounds);
  expect(Array.from(offsets)).toEqual([0, 2]);
  expect(words).toEqual(new Uint32Array(Float32Array.from(fixture.expected).buffer));
});

it('shares the numerical zero key while retaining the distinct binary32 keys', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const storageWords = Uint32Array.of(0x80000001, 0x80000000, 0, 1);
    const input = createTransientView(graph, 'input-words', 'uint32', storageWords.length);
    const output = createTransientView(graph, 'output-keys', 'uint32x2', storageWords.length);
    memory.write(input, storageWords);
    const node = createWGSLKernelNode(graph, {
      id: 'rectangle-clip-ordering',
      operation: 'rectangle-clip',
      bindings: [
        {name: 'inputWords', view: input, type: 'u32', access: 'read'},
        {name: 'outputKeys', view: output, type: 'u32', access: 'read_write'}
      ],
      invocationCount: storageWords.length,
      declarations: RECTANGLE_CROSSING_WGSL,
      body: `let bits = inputWords[inputWordsOffset + index];
  let slot = outputKeysOffset + 2u * index;
  outputKeys[slot] = getOrderedKeyFromBits(bits);
  outputKeys[slot + 1u] = getZeroNormalizedOrderedKeyFromBits(bits);`
    });
    executeCommandNodesOnCPU([node], memory);
    expect(Array.from(memory.readUint32(output, 8))).toEqual([
      0x7ffffffe,
      0x7ffffffe, // Negative minimum subnormal.
      0x7fffffff,
      0x80000000, // Negative zero.
      0x80000000,
      0x80000000, // Positive zero.
      0x80000001,
      0x80000001 // Positive minimum subnormal.
    ]);
  } finally {
    device.destroy();
  }
});

it.each([
  {bound: 0, coordinates: [-0, -0, 0, 1]},
  {bound: -0, coordinates: [0, 0, -0, 1]}
])('keeps a line along a zero-width boundary with either stored sign', ({bound, coordinates}) => {
  const {words, offsets} = runClip(coordinates, [0, 2], [bound, bound, bound, 2]);
  expect(Array.from(offsets)).toEqual([0]);
  expect(Array.from(words)).toEqual(getFloat32Words(coordinates));
});

it('rounds the Y3 9 right-edge midpoint to the even float32 word', () => {
  const {words, offsets} = runClip([0, 0, 16777216, 5592409], [0, 2], [0, 0, 3, 10]);
  expect(Array.from(offsets)).toEqual([0]);
  expect(Array.from(words)).toEqual([0, 0, 0x40400000, 0x3f800006]);
});

it('recovers both directional crossings when the entering or exiting parameters tie', () => {
  const {
    positions,
    bounds,
    pieces: [expected]
  } = TIED_FACE_LINE_FIXTURE;
  const {words, offsets} = runClip(
    [...positions, ...reverseClipCoordinates(positions)],
    [0, 2, 4],
    bounds
  );
  expect(Array.from(offsets)).toEqual([0, 2]);
  expect(Array.from(words)).toEqual(
    getFloat32Words([...expected, ...reverseClipCoordinates(expected)])
  );
});

const LEGACY_FACE_BOUND_SLOTS = [0, 2, 1, 3];

/** The base float32 evaluation, including vertices rounded outside its bounds. */
function clipLegacySweep(coordinates: number[], offsets: number[], bounds: number[]) {
  const input = Float32Array.from(coordinates);
  const output: number[] = [];
  const outputOffsets: number[] = [];
  const correctedWords: number[] = [];
  const round = Math.fround;
  for (let line = 1; line < offsets.length; line++) {
    let previousReachedFix = false;
    for (let row = offsets[line - 1]; row + 1 < offsets[line]; row++) {
      const start = input.slice(row * 2, row * 2 + 2);
      const end = input.slice(row * 2 + 2, row * 2 + 4);
      const delta = end.map((value, axis) => round(value - start[axis]));
      const slopes = [-delta[0], delta[0], -delta[1], delta[1]];
      const distances = [
        round(start[0] - bounds[0]),
        round(bounds[2] - start[0]),
        round(start[1] - bounds[1]),
        round(bounds[3] - start[1])
      ];
      let enter = 0;
      let exit = 1;
      let enteringFace = -1;
      let exitingFace = -1;
      for (let face = 0; face < 4; face++) {
        const slope = slopes[face];
        if (slope === 0) {
          if (distances[face] < 0) {
            enter = 1;
            exit = 0;
            break;
          }
        } else {
          const parameter = round(distances[face] / slope);
          if (slope < 0 && parameter > enter) {
            enter = parameter;
            enteringFace = face;
          }
          if (slope > 0 && parameter < exit) {
            exit = parameter;
            exitingFace = face;
          }
        }
      }
      if (exit < enter || (exit === enter && delta.some(value => value !== 0))) {
        previousReachedFix = false;
        continue;
      }
      const interpolate = (parameter: number) =>
        start.map((value, axis) => round(value + round(delta[axis] * parameter)));
      const publish = (point: Float32Array, face: number) => {
        output.push(...point);
        const axis = face < 2 ? 0 : 1;
        const otherAxis = axis === 0 ? 1 : 0;
        const bound = bounds[LEGACY_FACE_BOUND_SLOTS[face]];
        if (
          face >= 0 &&
          (point[otherAxis] < bounds[otherAxis] || point[otherAxis] > bounds[otherAxis + 2])
        ) {
          correctedWords.push(...getLineFaceCrossingWords(start, end, axis, bound));
          return;
        }
        const expected = Array.from(point);
        if (face >= 0 && (point[axis] < bounds[axis] || point[axis] > bounds[axis + 2])) {
          expected[axis] = bound;
        }
        correctedWords.push(...getFloat32Words(expected));
      };
      if (!previousReachedFix || enter !== 0) {
        outputOffsets.push(output.length / 2);
        publish(enter === 0 ? start : interpolate(enter), enteringFace);
      }
      publish(exit === 1 ? end : interpolate(exit), exitingFace);
      previousReachedFix = exit === 1;
    }
  }
  return {output, outputOffsets, correctedWords};
}

it('preserves in-bounds words and offsets across a seeded ordinary line sweep', () => {
  const random = createRandom(9);
  const coordinates: number[] = [];
  const offsets = [0];
  for (let line = 0; line < 150; line++) {
    const length = 2 + Math.floor(random() * 6);
    for (let vertex = 0; vertex < length; vertex++) {
      coordinates.push(random() * 24 - 7, random() * 24 - 7);
    }
    offsets.push(coordinates.length / 2);
  }
  let corrected = 0;
  const digest = createHash('sha256');
  for (const bounds of [
    [0, 0, 10, 10],
    [3.5, -2, 8, 6]
  ]) {
    const {words, offsets: actualOffsets} = runClip(coordinates, offsets, bounds);
    const {output, outputOffsets, correctedWords} = clipLegacySweep(coordinates, offsets, bounds);
    const legacyWords = getFloat32Words(output);
    for (const historical of [outputOffsets, legacyWords]) {
      const bytes = Buffer.alloc(historical.length * 4);
      historical.forEach((word, index) => bytes.writeUInt32LE(word, index * 4));
      digest.update(bytes);
    }
    const actual = new Float32Array(words.buffer, words.byteOffset, words.length);
    const isInside = (horizontal: number, vertical: number) =>
      horizontal >= bounds[0] &&
      horizontal <= bounds[2] &&
      vertical >= bounds[1] &&
      vertical <= bounds[3];
    expect(Array.from(actualOffsets)).toEqual(outputOffsets);
    expect(words.length).toBe(legacyWords.length);
    for (let index = 0; index < output.length; index += 2) {
      expect(isInside(actual[index], actual[index + 1])).toBe(true);
      const actualVertex = Array.from(words.slice(index, index + 2));
      const legacyVertex = legacyWords.slice(index, index + 2);
      const expectedVertex = isInside(output[index], output[index + 1])
        ? legacyVertex
        : correctedWords.slice(index, index + 2);
      expect(actualVertex).toEqual(expectedVertex);
      if (actualVertex[0] !== legacyVertex[0] || actualVertex[1] !== legacyVertex[1]) corrected++;
    }
  }
  // Historical offsets and position words from bed78b077, serialized little endian.
  expect(digest.digest('hex')).toBe(
    '59c88573f069c7db985dcd82c73d952127a5bc798ef3b26858a558a98d054822'
  );
  expect(corrected).toBeGreaterThan(0);
});
