// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraph, GPUGraphCompiler} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  gpuGreatCircleDestination,
  gpuGreatCirclePairs
} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-great-circle-pairs';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const BINDINGS = {
  origins: 'starts',
  targets: 'ends',
  midpoints: 'centers',
  distances: 'meters',
  approximation: 'flags'
};

it('checks graph input and selected output formats before a run', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUGraph();
    graph.addInput('starts', {type: 'vector', format: 'float32x2'});
    graph.addInput('ends', {type: 'vector', format: 'float32x2'});
    graph.add(gpuGreatCirclePairs, BINDINGS);
    expect(() =>
      graph.compile(device, {outputs: {meters: {type: 'vector', format: 'uint32'}}})
    ).toThrow();
    const invalid = new GPUGraph();
    invalid.addInput('starts', {type: 'vector', format: 'float32'});
    invalid.addInput('ends', {type: 'vector', format: 'float32x2'});
    invalid.add(gpuGreatCirclePairs, BINDINGS);
    expect(() => invalid.compile(device)).toThrow();
  } finally {
    device.destroy();
  }
});

it('rejects mismatched target rows and preserves the input partition on all outputs', () => {
  const device = createNullWebGPUDevice();
  const compile = (length: number, chunkLengths: number[]) => {
    const graph = new GPUGraph();
    graph.compiler.vector('starts', 'float32x2', {length: 3, chunkLengths: [2, 1]});
    graph.compiler.vector('ends', 'float32x2', {length, chunkLengths});
    graph.add(gpuGreatCirclePairs, BINDINGS);
    return new GPUGraphCompiler(device).compile(graph);
  };
  try {
    const result = compile(3, [2, 1]);
    for (const name of ['meters', 'centers', 'flags']) {
      expect(result.vectors.get(name)?.data.map(chunk => chunk.length)).toEqual([2, 1]);
    }
    expect(() => compile(2, [1, 1])).toThrow(/targets/);
    expect(() => compile(3, [1, 2])).toThrow(/targets/);
  } finally {
    device.destroy();
  }
});

it('checks destination partitions and lowers a packed projection to one dispatch', () => {
  const device = createNullWebGPUDevice();
  const compile = (chunkLengths: number[], bearingChunks = chunkLengths) => {
    const graph = new GPUGraph();
    graph.compiler.vector('starts', 'float32x2', {length: 3, chunkLengths});
    graph.compiler.vector('headings', 'float32', {length: 3, chunkLengths: bearingChunks});
    graph.compiler.vector('meters', 'float32', {length: 3, chunkLengths});
    graph.add(gpuGreatCircleDestination, {
      origins: 'starts',
      bearings: 'headings',
      distances: 'meters',
      destinations: 'ends',
      finalBearings: 'arrivals',
      approximation: 'flags'
    });
    return new GPUGraphCompiler(device).compile(graph);
  };
  try {
    expect(() => compile([2, 1], [1, 2])).toThrow(/bearings/);
    for (const chunks of [[3], [1, 2]]) {
      const result = compile(chunks);
      try {
        if (chunks.length === 1) expect(result.lowering.nodes).toHaveLength(1);
        for (const name of ['ends', 'arrivals', 'flags']) {
          expect(result.vectors.get(name)?.data.map(chunk => chunk.length)).toEqual(chunks);
        }
      } finally {
        result.graph.destroy();
      }
    }
  } finally {
    device.destroy();
  }
});
