// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUPointPatternIndices} from '../../../src/dataframe-analysis/pair-statistics/gpu-point-pattern-indices';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

it('CORE-118 named host limits preserve gamma and the six-field guard initialization', () => {
  const device = createNullWebGPUDevice();
  const hashes: Record<string, string> = {};
  try {
    for (const quadratGrid of [
      [3, 2],
      [16, 16]
    ] as const) {
      const graph = new GPUCommandGraph(device);
      const contributor = new GPUPointPatternIndices({
        id: 'bounds',
        positions: createTransientView(graph, 'positions', 'float32x2', 3),
        parameters: createTransientView(graph, 'parameters', 'float32', 8),
        gridSize: [2, 2],
        quadratGrid,
        output: {
          clarkEvans: createTransientView(graph, 'clark-evans', 'float32', 7),
          quadratStatistics: createTransientView(graph, 'statistics', 'float32', 7)
        }
      });
      const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      const guard = kernels.find(kernel => kernel.id === 'bounds-guard-clark-evans');
      expect(guard?.source).toContain(
        'for (var row = 1u; row < 7u; row++) { clarkEvans[clarkEvansOffset + row] = nan; }'
      );
      expect(guard?.source).toContain('if ((missingDistances[missingDistancesOffset] & 2u) == 0u)');
      const quadrats = kernels.find(kernel => kernel.id === 'bounds-quadrat-statistics')!;
      // Exclude the comment added by CORE-118 from the historical comparison.
      const source = quadrats.source.replace(
        '  // LOG_GAMMA_MAXIMUM_SHIFT_COUNT = 9, including eager shape -0.5.\n',
        ''
      );
      hashes[`${quadratGrid[0] * quadratGrid[1]}:${quadrats.id}`] = createHash('sha256')
        .update(source)
        .digest('hex');
    }
    // Derived from the pre-sprint shader (ad6721bf9) with two changes: the finite test
    // delegates to the equivalent exponent-bit helper, and the 256-quadrat summary reads
    // its sum of squares from a fixed-order reduction. The gamma code and serial sum stay pinned.
    expect(hashes).toEqual({
      '256:bounds-quadrat-statistics':
        '73c1bdace7f62a91db33076de0c8a75bd747b10231c46ecc40298f4a8d054c70',
      '6:bounds-quadrat-statistics':
        '8d24fa1dfdde43dd9699d55416036ab3e1f2aa6ed9217169e6e36ba89baa5e1f'
    });
  } finally {
    device.destroy();
  }
});
