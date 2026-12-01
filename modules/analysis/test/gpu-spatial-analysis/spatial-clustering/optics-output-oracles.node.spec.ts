// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {computeOPTICSOnCPU} from '../../../src/gpu-spatial-analysis/spatial-clustering/cpu-optics-operation';
import {GPUOPTICS} from '../../../src/gpu-spatial-analysis/spatial-clustering/gpu-optics';
import {GPUOPTICSOperation} from '../../../src/gpu-spatial-analysis/spatial-clustering/gpu-optics-operation';
import {GPUGraph, GPUGraphCompiler} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('isolated unequal pairs have literal OPTICS core distances, reachability and predecessors', () => {
  // Self-inclusive minimumSamples=2 gives the distance to the only other point.
  // Each component starts with infinite reachability and no predecessor; its partner
  // is reached from that first row. The 7-unit gap exceeds maximumDistance=3.
  const result = computeOPTICSOnCPU(Float32Array.of(0, 0, 1, 0, 8, 0, 10, 0), {
    minimumSamples: 2,
    maximumDistance: 3,
    extractionDistance: 3
  });
  expect(Array.from(result.coreDistances)).toEqual([1, 1, 2, 2]);
  expect(Array.from(result.reachability)).toEqual([Infinity, 1, Infinity, 2]);
  expect(Array.from(result.predecessors)).toEqual([0xffffffff, 0, 0xffffffff, 2]);
  expect(Array.from(result.candidateOverflow)).toEqual([0]);
});

it('OPTICS graph compilation resolves gridLoss and rejects a missing port declaration', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUGraph();
  const operation = new GPUOPTICSOperation({
    positions: 'positions',
    rowCount: 4,
    minimumSamples: 2,
    maximumDistance: 3,
    extractionDistance: 3,
    neighborIndex: 'grid',
    neighborCapacity: 1,
    output: {
      ordering: 'ordering',
      coreDistances: 'coreDistances',
      reachability: 'reachability',
      predecessors: 'predecessors',
      labels: 'labels',
      ports: {status: {candidateOverflow: 'gridLoss'}}
    }
  });
  graph.vector('positions', 'float32x2', 4);
  graph.add(operation);
  const factory = vi.spyOn(operation, 'createContributor');
  try {
    const compiler = new GPUGraphCompiler(device);
    const {vectors} = compiler.compile(graph);
    const contributor = factory.mock.results[0].value;
    expect(contributor).toBeInstanceOf(GPUOPTICS);
    expect((contributor as GPUOPTICS).props.output.ports?.status.candidateOverflow).toBe(
      vectors.get('gridLoss')?.data[0]
    );

    const outputs = {...operation.outputs};
    delete outputs['candidateOverflow'];
    Reflect.set(operation, 'outputs', outputs);
    expect(() => compiler.compile(graph)).toThrow('has no port "candidateOverflow"');
  } finally {
    operation.destroy();
    device.destroy();
  }
});
