// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUNetworkCostWeights,
  getGPUNetworkCostWeightsParameterValues
} from '../../../src/gpu-network/network-cost-weights/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';

it('F2 keeps the ordered CSR prefix when capacity runs out in the second workgroup chunk', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  try {
    const {graph, input, output, read} = context;
    const capacity = 256;
    const columnCount = 260;
    const firstRow = Array<number>(columnCount).fill(0.25);
    firstRow[1] = Infinity;
    firstRow[257] = Infinity;
    const costs = input('costs', 'float32', [...firstRow, ...Array<number>(columnCount).fill(0.5)]);
    const parameters = input(
      'parameters',
      'float32',
      Array.from(getGPUNetworkCostWeightsParameterValues({costLimit: 1}))
    );
    const offsets = output('offsets', 'uint32', 3);
    const neighbors = output('neighbors', 'uint32', capacity);
    const weights = output('weights', 'float32', capacity);
    const distances = output('distances', 'float32', capacity);
    const overflow = output('overflow', 'uint32');
    const requiredCount = output('required-count', 'uint32');
    graph.add(
      new GPUNetworkCostWeights({
        costs,
        parameters,
        rowCount: 2,
        output: {offsets, neighbors, weights, distances, status: {overflow, requiredCount}}
      })
    );
    context.run();

    expect(await read(offsets)).toEqual([0, capacity, capacity]);
    expect(await read(neighbors)).toEqual([
      0,
      ...Array.from({length: capacity - 1}, (_, index) => index + 2)
    ]);
    expect(await read(weights)).toEqual(Array<number>(capacity).fill(1));
    expect(await read(distances)).toEqual(Array<number>(capacity).fill(0.25));
    expect(await read(overflow)).toEqual([1]);
    expect(await read(requiredCount)).toEqual([2 * columnCount - 2]);
  } finally {
    context.destroy();
  }
});
