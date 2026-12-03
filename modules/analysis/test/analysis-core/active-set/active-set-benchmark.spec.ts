// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../utils/require-test-device';
import {getOracleWorkCounts, propagateOnCPU} from './active-set-oracle';
import {createPropagationRun} from './active-set-test-utils';

it('reports active fraction, issued work, and warm queue completion for sparse and dense fronts', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const queue = (device.handle as GPUDevice).queue;
  const grid = {width: 128, height: 64};
  const cellCount = grid.width * grid.height;
  const mask = new Uint32Array(cellCount).fill(1);
  const budget = 24;
  const sparseSeeds = Uint32Array.from(mask, (_, cell) => {
    const column = cell % grid.width;
    const row = Math.floor(cell / grid.width);
    return Number((row === 0 && column < 16) || (column === 0 && row < 16));
  });
  const denseSeeds = Uint32Array.from(mask, (_, cell) => Number(cell % 4 !== 0));
  for (const [scene, seeds] of [
    ['sparse', sparseSeeds],
    ['dense', denseSeeds]
  ] as const) {
    const expected = propagateOnCPU(grid.width, grid.height, mask, seeds, budget);
    if (scene === 'dense') {
      expect(expected.arrivals.filter(arrival => arrival === 0)).toHaveLength(6_144);
      expect(expected.arrivals.filter(arrival => arrival === 1)).toHaveLength(1_984);
      expect(expected.arrivals.filter(arrival => arrival === 0xffffffff)).toHaveLength(64);
    }
    for (const mode of ['whole-grid', 'active-set', 'adaptive'] as const) {
      const run = createPropagationRun(device, onTestFinished, grid, mask, seeds, budget, mode);
      run.submit();
      await queue.onSubmittedWorkDone();
      const {arrivals, activeCounts, status} = await run.read();
      expect(arrivals).toEqual(expected.arrivals);
      expect(activeCounts).toEqual(expected.activeCounts);
      expect(status).toEqual({
        ...expected.status,
        ...getOracleWorkCounts(expected.activeCounts, cellCount, mode)
      });
      const elapsedMilliseconds: number[] = [];
      let encodedNodeCount = 0;
      for (let repeat = 0; repeat < 5; repeat++) {
        const start = performance.now();
        const encoding = run.submit();
        await queue.onSubmittedWorkDone();
        elapsedMilliseconds.push(performance.now() - start);
        encodedNodeCount = encoding.stats.nodeCount;
      }
      console.info(
        JSON.stringify({
          scene,
          mode,
          cellCount,
          activeFractionByIteration: activeCounts.map(activeCount => activeCount / cellCount),
          expansionDispatchesWithWork: status.iterationCount,
          wholeGridExpansionDispatches: status.wholeGridIterationCount,
          encodedNodeCount,
          processedCellCount: status.processedCellCount,
          avoidedLogicalInvocations: status.iterationCount * cellCount - status.processedCellCount,
          elapsedMilliseconds
        })
      );
    }
  }
});
