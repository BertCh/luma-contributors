// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {GPUNetworkFacilityOptimization} from '../../../src/gpu-network/network-optimization/gpu-network-facility-optimization';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

function runCandidateScores(demand: Float32Array, costs: Float32Array, capacities: Float32Array) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `capacity-${sequence++}`, format, length);
  const candidateCount = capacities.length ** demand.length;
  try {
    const contributor = new GPUNetworkFacilityOptimization({
      operation: 'capacitated-p-median',
      facilityCount: capacities.length,
      selectCount: capacities.length,
      costs: view('float32', costs.length),
      demand: view('float32', demand.length),
      capacities: view('float32', capacities.length),
      threshold: view('float32', 1),
      output: {
        selectedFacilities: view('uint32', capacities.length),
        assignments: view('uint32', demand.length),
        objective: view('float32', 1),
        summary: view('uint32', 4)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    const kernel = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id.endsWith('-score-0'))
    )[0];
    const scores = new Uint32Array(candidateCount * 4);
    const source = kernel.source
      .replace(/^\s*_\s*=[^;]*;/gm, '')
      .replace(/@workgroup_size\(\d+\)/, '@workgroup_size(1)')
      .replace(
        /workgroupIndex \* \d+u \+ localInvocationIndex/,
        'workgroupIndex + localInvocationIndex'
      );
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
      'main',
      [candidateCount, 1, 1],
      {
        0: {
          0: costs,
          1: new Uint32Array(demand.buffer),
          2: new Uint32Array(capacities.buffer),
          3: Float32Array.of(0),
          4: Uint32Array.of(0, 0, 0, 0, 0, 1, 0),
          5: scores
        }
      },
      {constants: kernel.constants}
    );
    return Array.from(scores);
  } finally {
    device.destroy();
  }
}

it('retains the original candidate score words in the ordinary magnitude range', () => {
  const demand = Float32Array.of(1.5, 2.25, 3.125);
  const costs = Float32Array.of(1.375, 1.25, 1.125, 0.875, 1.75, 2.125);
  const capacities = Float32Array.of(4, 6);
  const originalScores = Array.from({length: 8}, (_, candidate) => {
    const used = new Float32Array(capacities.length);
    let score = 0;
    let feasible = true;
    demand.forEach((weight, row) => {
      const facility = (candidate >> row) & 1;
      used[facility] = Math.fround(used[facility] + weight);
      if (used[facility] > capacities[facility]) feasible = false;
      score = Math.fround(score + Math.fround(weight * costs[row * capacities.length + facility]));
    });
    return feasible
      ? [0, new Uint32Array(Float32Array.of(score).buffer)[0], candidate, 0]
      : [0xffffffff, 0xffffffff, 0xffffffff, 0];
  }).flat();
  expect(runCandidateScores(demand, costs, capacities)).toEqual(originalScores);
});

it.each([
  {demand: [16777216, 1], capacity: 16777216, feasible: false},
  {demand: [16777216, 1.25, 1.25, 1.25], capacity: 16777220, feasible: true},
  {demand: [2 ** -149, 2 ** -149], capacity: 2 ** -149, feasible: false},
  {demand: [2 ** -149, 2 ** -149], capacity: 2 ** -148, feasible: true},
  {demand: [3.4028234663852886e38, 2 ** -149], capacity: 3.4028234663852886e38, feasible: false},
  {demand: new Array<number>(64).fill(2 ** 126), capacity: 3.4028234663852886e38, feasible: false}
])('scores an ambiguous or extreme load against $capacity exactly', ({
  demand,
  capacity,
  feasible
}) => {
  expect(
    runCandidateScores(
      Float32Array.from(demand),
      new Float32Array(demand.length),
      Float32Array.of(capacity)
    )
  ).toEqual(feasible ? [0, 0, 0, 0] : [0xffffffff, 0xffffffff, 0xffffffff, 0]);
});
