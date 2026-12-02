// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  createNetworkCentralityContinuation,
  GPUNetworkCentrality
} from '../../../src/gpu-network/network-centrality/index';
import {CLOSENESS_WORKGROUP_SIZE} from '../../../src/gpu-network/network-centrality/network-centrality-passes';
import {requireTestDevice} from '../../utils/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';

const EXTREME_COST = 2 ** 126;
const EXTREME_CLOSENESS = 2 ** -126;

it.each([
  {
    name: 'workgroup reduction of large costs',
    spacing: 1,
    weights: Array(4).fill(EXTREME_COST),
    expected: EXTREME_CLOSENESS
  },
  {
    name: 'lane-local reduction of large costs',
    spacing: CLOSENESS_WORKGROUP_SIZE,
    weights: Array(4).fill(EXTREME_COST),
    expected: EXTREME_CLOSENESS
  },
  {
    name: 'ordinary cost reduction',
    spacing: 1,
    weights: [1, 2, 5, 8],
    expected: 0.25
  }
])('publishes the expected closeness word for $name on both callers', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  const neighbors = fixture.weights.map((_, edge) => 1 + edge * fixture.spacing);
  const nodeCount = neighbors.at(-1)! + 1;
  const closeness = output('closeness', 'float32');
  const reachedCounts = output('reached', 'uint32');
  const converged = output('converged', 'uint32');
  const props = {
    topology: {
      offsets: input('offsets', 'uint32', [0, ...Array<number>(nodeCount).fill(neighbors.length)]),
      neighbors: input('neighbors', 'uint32', neighbors),
      weights: input('weights', 'float32', fixture.weights)
    },
    pivotNodes: input('pivots', 'uint32', [0]),
    maximumIterations: 4,
    localIterations: 1,
    output: {closeness, reachedCounts, status: {converged}}
  };
  const word = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];
  const verify = async () => {
    expect(word((await context.read(closeness))[0])).toBe(word(fixture.expected));
    expect(Array.from(await context.read(reachedCounts))).toEqual([5]);
    expect(Array.from(await context.read(converged))).toEqual([1]);
  };
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    graph.add(new GPUNetworkCentrality(props));
    context.run();
    await verify();
    context.write(closeness, [913]);
    context.write(reachedCounts, [913]);
    context.write(converged, [913]);
    runner = createNetworkCentralityContinuation(graph, {...props, roundsPerStep: 1});
    await runner.runBatch();
    await verify();
  } finally {
    runner?.destroy();
    context.destroy();
  }
});
