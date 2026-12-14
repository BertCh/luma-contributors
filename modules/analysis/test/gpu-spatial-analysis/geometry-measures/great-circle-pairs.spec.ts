// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCPUVectorRows} from '../../utils/mixed-execution-test-utils';
import {CPUVector, CPUData, GPUGraph, GPUGraphCompiler} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  gpuGreatCircleDestination,
  gpuGreatCirclePairs
} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-great-circle-pairs';
import {GPUGeodesicPairsOperation} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-geodesic-pairs-operation';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '../../../src/testing/require-test-device';

const BINDINGS = {
  origins: 'starts',
  targets: 'ends',
  midpoints: 'centers',
  distances: 'meters',
  approximation: 'flags'
};

it('lowers named great-circle ports to the same annotated packed dispatch as the configured operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const original = new GPUGeodesicPairsOperation({
    id: 'great-circle-pairs-0-0',
    pairCount: 513,
    spatialContext: {
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: 'meters'
    },
    origins: 'starts',
    targets: 'ends',
    output: {distances: 'meters', midpoints: 'centers', status: {approximation: 'flags'}}
  });
  const compile = (fixed: boolean) => {
    const graph = new GPUGraph();
    graph.compiler.vector('starts', 'float32x2', 513);
    graph.compiler.vector('ends', 'float32x2', 513);
    if (fixed) graph.add(gpuGreatCirclePairs, BINDINGS);
    else graph.add(original);
    const result = new GPUGraphCompiler(device).compile(graph);
    const compiled = result.graph.compile();
    try {
      return {nodes: result.lowering.nodes, preflight: compiled.preflight.nodes};
    } finally {
      compiled.destroy();
    }
  };
  try {
    const fixed = compile(true);
    const configured = compile(false);
    expect(fixed.nodes).toEqual([
      {
        nodeId: 'great-circle-pairs-0-0-pairs',
        nodeType: 'compute',
        operationPath: ['great-circle-pairs-0']
      }
    ]);
    expect(fixed.preflight).toEqual(configured.preflight);
    expect(fixed.preflight[0]).toMatchObject({
      operation: 'GPUGeodesicPairs',
      variant: 'sphere',
      commandCount: 1
    });
  } finally {
    original.destroy();
  }
});

it('inherits the current partition and returns checked CPU results for seam and antipodal pairs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUGraph();
  graph.addInput('starts', {type: 'vector', format: 'float32x2'});
  graph.addInput('ends', {type: 'vector', format: 'float32x2'});
  graph.add(gpuGreatCirclePairs, BINDINGS);
  const compiled = graph.compile(device, {
    outputs: {
      meters: {type: 'vector', format: 'float32'},
      centers: {type: 'vector', format: 'float32x2'},
      flags: {type: 'vector', format: 'uint32'}
    },
    outputLocations: {meters: 'cpu', centers: 'cpu', flags: 'cpu'}
  });
  const positions = (...chunks: number[][]) =>
    new CPUVector({
      format: 'float32x2',
      data: chunks.map(
        values =>
          new CPUData({
            buffer: Float32Array.from(values),
            format: 'float32x2',
            length: values.length / 2
          })
      )
    });
  try {
    expect(compiled.supportsCallerOwnedEncoding).toBe(false);
    const first = await compiled.run({
      inputs: {starts: positions([0, 0]), ends: positions([0, 0])}
    });
    expect(Array.from(getCPUVectorRows(first.meters))).toEqual([0]);
    const second = await compiled.run({
      inputs: {
        starts: positions([179, 0, 0, 0], [0, 0]),
        ends: positions([-179, 0, 179.9, 0], [0, 2])
      }
    });
    for (const vector of Object.values(second)) {
      expect(vector.data.map(chunk => chunk.length)).toEqual([2, 1]);
    }
    expect(Array.from(getCPUVectorRows(second.flags))).toEqual([0, 1, 0]);
    const distances = getCPUVectorRows(second.meters);
    const centers = getCPUVectorRows(second.centers);
    const twoDegrees = (6371008.8 * Math.PI) / 90;
    for (const row of [0, 2]) expect(Math.abs(distances[row] - twoDegrees)).toBeLessThan(1);
    expect(centers[0]).toBeCloseTo(180, 4);
    expect(centers[1]).toBeCloseTo(0, 4);
    expect(centers[4]).toBeCloseTo(0, 4);
    expect(centers[5]).toBeCloseTo(1, 4);
  } finally {
    compiled.destroy();
  }
});

it('feeds checked destination vectors directly into great-circle pairs across a seam and near a pole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUGraph();
  graph.addInput('starts', {type: 'vector', format: 'float32x2'});
  graph.addInput('headings', {type: 'vector', format: 'float32'});
  graph.addInput('lengths', {type: 'vector', format: 'float32'});
  graph
    .add(gpuGreatCircleDestination, {
      origins: 'starts',
      bearings: 'headings',
      distances: 'lengths',
      destinations: 'ends',
      finalBearings: 'arrivals',
      approximation: 'polar'
    })
    .add(gpuGreatCirclePairs, BINDINGS);
  const compiled = graph.compile(device, {
    outputs: {
      ends: {type: 'vector', format: 'float32x2'},
      arrivals: {type: 'vector', format: 'float32'},
      polar: {type: 'vector', format: 'uint32'},
      meters: {type: 'vector', format: 'float32'}
    },
    outputLocations: {ends: 'cpu', arrivals: 'cpu', polar: 'cpu', meters: 'cpu'}
  });
  const angle = (6371008.8 * Math.PI) / 180;
  const column = <Format extends 'float32x2' | 'float32'>(format: Format, chunks: number[][]) =>
    new CPUVector({
      format,
      data: chunks.map(
        values =>
          new CPUData({
            format,
            buffer: Float32Array.from(values),
            length: values.length / (format === 'float32x2' ? 2 : 1)
          })
      )
    });
  try {
    const result = await compiled.run({
      inputs: {
        starts: column('float32x2', [
          [179, 0, 0, 0],
          [0, 88]
        ]),
        headings: column('float32', [[90, 0], [0]]),
        lengths: column('float32', [[2 * angle, 0], [angle]])
      }
    });
    for (const vector of Object.values(result)) {
      expect(vector.data.map(chunk => chunk.length)).toEqual([2, 1]);
    }
    expect(Array.from(getCPUVectorRows(result.polar))).toEqual([0, 0, 1]);
    const ends = getCPUVectorRows(result.ends);
    expect(ends[0]).toBeCloseTo(181, 3);
    expect(ends[5]).toBeCloseTo(89, 3);
    expect(getCPUVectorRows(result.arrivals)[0]).toBeCloseTo(90, 3);
    const distances = getCPUVectorRows(result.meters);
    expect(Math.abs(distances[0] - 2 * angle)).toBeLessThan(2);
    expect(distances[1]).toBe(0);
    expect(Math.abs(distances[2] - angle)).toBeLessThan(30);
  } finally {
    compiled.destroy();
  }
});
