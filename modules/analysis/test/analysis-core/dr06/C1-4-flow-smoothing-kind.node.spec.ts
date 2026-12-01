// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUKernelFlowSmoothing} from '../../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {createOracleContext} from '../../gpu-network/adjacency-matrix/network-output-oracle-test-utils';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('retains the flow kind from the first getter read', () => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {input, output} = context;
  try {
    const matrix = input('matrix', 'float32', [1]);
    let kindReads = 0;
    const smoothing = new GPUKernelFlowSmoothing({
      positions: input('positions', 'float32x2', [0, 0]),
      locationWeights: input('locations', 'float32', [1]),
      parameters: input('parameters', 'float32', [0, 0.5, 0, 0]),
      flows: {
        get kind() {
          return ++kindReads === 1 ? 'matrix' : 'pairs';
        },
        matrix,
        originZoneIds: input('origin', 'uint32', [0]),
        destinationZoneIds: input('destination', 'uint32', [0]),
        weights: input('weights', 'float32', [1]),
        completeness: 'known-complete'
      },
      output: {smoothed: output('smoothed', 'float32', 1)}
    });

    expect(kindReads).toBe(1);
    expect(smoothing.props.flows).toEqual({kind: 'matrix', matrix});
  } finally {
    context.destroy();
    device.destroy();
  }
});
