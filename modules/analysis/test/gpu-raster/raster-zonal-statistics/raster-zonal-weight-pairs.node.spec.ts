// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {GPURasterZonalStatistics} from '../../../src/raster-analysis/raster-zonal-statistics/gpu-raster-zonal-statistics';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {computeZonalStatistics} from './raster-zonal-statistics-oracle';

it('keeps both whole-cell observations in the CPU reference after cancellation', () => {
  const result = computeZonalStatistics([0, 0], [0, 1], {
    zoneCapacity: 1,
    cellWeights: [1, 2 ** -54]
  });
  expect(result.sampleVariance[0]).toBe(0.5);
});

const OPERATION_ID = 'weighted';

function makeWeightedStatistics(
  graph: GPUCommandGraph,
  width: number,
  height: number,
  zoneCount: number,
  sumOrder: 'sorted' | 'atomic'
) {
  const cellCount = width * height;
  const variances = createTransientView(graph, 'variance', 'float32', zoneCount);
  const deviations = createTransientView(graph, 'deviation', 'float32', zoneCount);
  return new GPURasterZonalStatistics({
    id: OPERATION_ID,
    grid: makeGPURasterMetadata({width, height}),
    cellSizeMode: 'geographic',
    parameters: createTransientView(graph, 'parameters', 'float32', 7),
    zones: createTransientView(graph, 'zones', 'uint32', cellCount),
    values: {
      id: 'values',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'values', 'float32', cellCount)
      }
    },
    sumOrder,
    zoneCapacity: zoneCount,
    output: {sampleVariance: variances, standardDeviation: deviations}
  });
}

function findComputeNode(nodes: readonly GPUCommandNode[], suffix: string) {
  const node = nodes.find(node => node.id === `${OPERATION_ID}-${suffix}`);
  if (node?.type !== 'compute' || !node.kernel) {
    throw new Error(`Expected compute node ${suffix}`);
  }
  return node;
}

function getBindingView(node: ReturnType<typeof findComputeNode>, name: string): GraphDataView {
  const index = node.kernel!.bindings.findIndex(binding => binding.name === name);
  return (node.resources![index] as {buffer: GraphDataView}).buffer;
}

it.each([
  'sorted',
  'atomic'
] as const)('marks only ill-conditioned zones and retains the ordinary output words (%s)', sumOrder => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const zoneCount = 6;
  const statistics = makeWeightedStatistics(graph, 2, zoneCount, zoneCount, sumOrder);
  const {sampleVariance: variances, standardDeviation: standardDeviations} =
    statistics.props.output;
  try {
    const nodes = statistics.getCommandNodes(graph);
    const reset = findComputeNode(nodes, 'weight-pair-reset');
    const denominator = findComputeNode(nodes, 'weight-denominators');
    const variance = findComputeNode(nodes, 'variances');
    const dispatch = findComputeNode(nodes, 'weight-pair-reduce-dispatch');
    const pairReduction = findComputeNode(nodes, 'weight-pair-reduce');
    const memory = createCPUGraphMemory();
    const weights = [
      [1, 4],
      [1, 2 ** -26],
      [1, 5 * 2 ** -25],
      [2 ** 100, 2 ** 60],
      [2 ** -100, 2 ** -100],
      [1, 0]
    ];
    const round = Math.fround;
    const totals = weights.map(([first, second]) => round(first + second));
    const squares = weights.map(([first, second]) => round(round(first ** 2) + round(second ** 2)));
    const counts = Uint32Array.of(2, 2, 2, 2, 2, 1);
    memory.write(getBindingView(denominator, 'weightSums'), Float32Array.from(totals));
    memory.write(getBindingView(denominator, 'weightSquareSums'), Float32Array.from(squares));
    memory.write(getBindingView(denominator, 'valueCounts'), counts);
    memory.write(getBindingView(variance, 'valueCounts'), counts);
    memory.write(getBindingView(variance, 'linearDeviationSums'), new Float32Array(zoneCount));
    memory.write(getBindingView(variance, 'squaredDeviationSums'), Float32Array.of(3));
    executeCommandNodesOnCPU([reset, denominator, dispatch, variance], memory);
    const flagCount = getBindingView(denominator, 'flaggedCount');
    const flagRows = getBindingView(denominator, 'flaggedZones');
    expect(memory.readUint32(flagCount)[0]).toBe(4);
    expect(Array.from(memory.readUint32(flagRows, 4)).sort()).toEqual([1, 2, 3, 4]);
    expect(memory.readUint32(getBindingView(dispatch, 'dispatch'))[0]).toBe(4);
    const oldDenominator = round(totals[0] - round(squares[0] / totals[0]));
    const oldVariance = round(3 / oldDenominator);
    const expectedWords = new Uint32Array(
      Float32Array.of(oldVariance, Math.sqrt(oldVariance)).buffer
    );
    expect(memory.readUint32(variances!)[0]).toBe(expectedWords[0]);
    expect(memory.readUint32(standardDeviations!)[0]).toBe(expectedWords[1]);

    // The very next ordinary submission clears the active count and dispatches no pair work.
    memory.write(getBindingView(denominator, 'weightSums'), new Float32Array(zoneCount).fill(5));
    memory.write(
      getBindingView(denominator, 'weightSquareSums'),
      new Float32Array(zoneCount).fill(17)
    );
    executeCommandNodesOnCPU([reset, denominator, dispatch, pairReduction], memory);
    expect(memory.readUint32(flagCount)[0]).toBe(0);
    expect(memory.workgroupCounts.get(pairReduction.id)).toBe(0);
  } finally {
    device.destroy();
  }
});

it.each([
  'sorted',
  'atomic'
] as const)('bounds the geographic weight-pair scratch on a 2048 by 2048 raster (%s)', sumOrder => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const statistics = makeWeightedStatistics(graph, 2048, 2048, 100, sumOrder);
    const nodes = statistics.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(statistics.estimatedCommandNodeCount);
    const sortPasses = nodes.filter(node => node.id.endsWith('-sort-prepare'));
    expect(sortPasses.map(node => node.id)).toEqual(
      sumOrder === 'sorted' ? ['weighted-sorted-sort-prepare'] : []
    );
    expect(nodes.some(node => node.id.includes('-weight-pair-sort'))).toBe(false);
    const scratch = new Map<string, number>();
    for (const node of nodes) {
      for (const resource of node.resources ?? []) {
        if (!('buffer' in resource)) continue;
        const handle = 'byteStride' in resource.buffer ? resource.buffer.buffer : resource.buffer;
        if (handle.id.startsWith('weighted-weight-pair-')) {
          scratch.set(handle.id, handle.byteLength);
        }
      }
    }
    const expectedBytes = 100 * 4 + 4 + 12 + (sumOrder === 'atomic' ? 100 * 1024 * 8 + 12 : 0);
    expect([...scratch.values()].reduce((sum, bytes) => sum + bytes, 0)).toBe(expectedBytes);
    expect(findComputeNode(nodes, 'weight-pair-reduce').condition?.source).toBe('gpu');
    if (sumOrder === 'atomic') {
      expect(findComputeNode(nodes, 'weight-pair-merge').condition?.source).toBe('gpu');
    }
  } finally {
    device.destroy();
  }
});
