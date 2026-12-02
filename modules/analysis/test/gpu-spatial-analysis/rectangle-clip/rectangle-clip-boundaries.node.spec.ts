// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createLineClipCountNode,
  createLineClipEmitNode
} from '../../../src/gpu-spatial-analysis/rectangle-clip/rectangle-clip-kernels';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createRandom} from '../outline-geometry/geometry-fixture';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {LINE_BOUNDARY_FIXTURES} from './rectangle-clip-boundary-fixtures';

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

it('rounds the Y3 9 right-edge midpoint to the even float32 word', () => {
  const {words, offsets} = runClip([0, 0, 16777216, 5592409], [0, 2], [0, 0, 3, 10]);
  expect(Array.from(offsets)).toEqual([0]);
  expect(Array.from(words)).toEqual([0, 0, 0x40400000, 0x3f800006]);
});

it('preserves output words across a seeded ordinary line sweep', () => {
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
  // SHA-256 of the output offsets and position words, serialized in little-endian order,
  // from bed78b077 on the same sweep.
  const digest = createHash('sha256');
  for (const bounds of [
    [0, 0, 10, 10],
    [3.5, -2, 8, 6]
  ]) {
    const result = runClip(coordinates, offsets, bounds);
    for (const words of [result.offsets, result.words]) {
      const bytes = Buffer.alloc(words.length * 4);
      words.forEach((word, index) => bytes.writeUInt32LE(word, index * 4));
      digest.update(bytes);
    }
  }
  expect(digest.digest('hex')).toBe(
    '59c88573f069c7db985dcd82c73d952127a5bc798ef3b26858a558a98d054822'
  );
});
