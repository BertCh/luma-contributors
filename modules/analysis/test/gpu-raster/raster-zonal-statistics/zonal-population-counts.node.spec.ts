// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, expectTypeOf, it} from 'vitest';
import {
  GPURasterCellStatistics,
  GPURasterZonalStatistics,
  getGPURasterCellStatisticsParameterValues,
  type CPURasterFractionalZonalDistributionResult,
  type CPURasterFractionalZonalStatisticsResult,
  type GPURasterCellStatisticsOutput,
  type GPURasterFractionalZonalDistributionOutput,
  type GPURasterFractionalZonalStatisticsProps,
  type GPURasterTemporalProps,
  type GPURasterZonalStatisticsMomentOutput,
  type GPURasterZonalStatisticsOutput,
  type GPURasterZonalStatisticsProps,
  type RasterFractionalZonalStatisticsOperationProps
} from '@luma-contributors/analysis/raster-analysis';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {computeZonalStatistics} from './raster-zonal-statistics-oracle';

type ZonalColumns = 'cellCount' | 'validCount' | 'sum' | 'mean' | 'minimum' | 'maximum';
type MomentColumns = 'weightSum' | 'sampleVariance' | 'populationVariance' | 'standardDeviation';
type FractionalDistributionColumns =
  | 'mean'
  | 'populationVariance'
  | 'sampleVariance'
  | 'weightSum'
  | 'squaredWeightSum';
type FormerColumns =
  | 'counts'
  | 'cellCounts'
  | 'valueCounts'
  | 'sums'
  | 'means'
  | 'minimums'
  | 'maximums'
  | 'weightSums'
  | 'variances'
  | 'populationVariances'
  | 'sampleVariances'
  | 'standardDeviations'
  | 'squaredWeightSums';

it('exposes singular statistic ports and population-specific count ports', () => {
  expectTypeOf<keyof GPURasterZonalStatisticsOutput>().toEqualTypeOf<ZonalColumns | 'status'>();
  expectTypeOf<keyof GPURasterZonalStatisticsMomentOutput>().toEqualTypeOf<MomentColumns>();
  expectTypeOf<keyof GPURasterZonalStatisticsProps['output']>().toEqualTypeOf<
    ZonalColumns | MomentColumns | 'status' | 'sourceZoneIds' | 'denseZoneRows'
  >();
  expectTypeOf<keyof GPURasterTemporalProps['output']>().toEqualTypeOf<
    'values' | 'validCount' | 'chosenSlice' | 'status'
  >();
  expectTypeOf<keyof GPURasterCellStatisticsOutput>().toEqualTypeOf<
    | 'validCount'
    | 'minimum'
    | 'maximum'
    | 'range'
    | 'sum'
    | 'mean'
    | 'standardDeviation'
    | 'majority'
    | 'minority'
    | 'variety'
  >();
  type FractionalStatisticsColumns = 'totals' | 'mean' | 'coveredArea' | 'validArea' | 'validity';
  expectTypeOf<
    keyof GPURasterFractionalZonalStatisticsProps['output']
  >().toEqualTypeOf<FractionalStatisticsColumns>();
  expectTypeOf<
    keyof RasterFractionalZonalStatisticsOperationProps['output']
  >().toEqualTypeOf<FractionalStatisticsColumns>();
  expectTypeOf<
    keyof CPURasterFractionalZonalStatisticsResult
  >().toEqualTypeOf<FractionalStatisticsColumns>();

  type DistributionColumns =
    | FractionalDistributionColumns
    | 'effectiveSampleSizes'
    | 'coveredArea'
    | 'validArea'
    | 'quantiles'
    | 'quantileValidity'
    | 'validity'
    | 'status';
  expectTypeOf<keyof GPURasterFractionalZonalDistributionOutput>().toEqualTypeOf<
    DistributionColumns | 'zoneStatus'
  >();
  expectTypeOf<
    keyof CPURasterFractionalZonalDistributionResult
  >().toEqualTypeOf<DistributionColumns>();
  expectTypeOf<
    Extract<keyof GPURasterZonalStatisticsProps['output'] | DistributionColumns, FormerColumns>
  >().toBeNever();
});

it('counts two assigned cells and one valid value when one cell is nodata', () => {
  const result = computeZonalStatistics([0, 0], [13, -9999], {
    zoneCapacity: 1,
    noDataValue: -9999
  });
  expect(result.cellCount).toEqual([2]);
  expect(result.validCount).toEqual([1]);
});

it('uses different divisors for sample and population variance with unequal weights', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const values = createTransientView(graph, 'values', 'float32', 2);
    const sampleVariance = createTransientView(graph, 'sample', 'float32', 1);
    const populationVariance = createTransientView(graph, 'population', 'float32', 1);
    const nodes = new GPURasterZonalStatistics({
      grid: {width: 1, height: 2, affine: [1, 0, 0, 0, -30, 60], pixelInterpretation: 'area'},
      zones: createTransientView(graph, 'zones', 'uint32', 2),
      zoneCapacity: 1,
      cellSizeMode: 'geographic',
      parameters: createTransientView(graph, 'parameters', 'float32', 7),
      values: {id: 'values', format: 'float32', storage: {kind: 'buffer', values}},
      output: {sampleVariance, populationVariance}
    }).getCommandNodes(graph);
    const findKernel = (suffix: string) => {
      const node = nodes.find(candidate => candidate.id.endsWith(suffix));
      if (node?.type !== 'compute' || !node.kernel) throw new Error(`Missing kernel ${suffix}`);
      return node;
    };
    const memory = createCPUGraphMemory();
    const variance = findKernel('-variances');
    const denominator = findKernel('-weight-denominators');
    const binding = (node: typeof variance, name: string): GraphDataView => {
      const index = node.kernel!.bindings.findIndex(candidate => candidate.name === name);
      return (node.resources![index] as {buffer: GraphDataView}).buffer;
    };
    // Values 2 and 6 with weights 1 and 3 have mean 5 and weighted squared deviation 12.
    memory.write(binding(denominator, 'weightSums'), Float32Array.of(4));
    memory.write(binding(denominator, 'weightSquareSums'), Float32Array.of(10));
    memory.write(binding(variance, 'valueCounts'), Uint32Array.of(2));
    memory.write(binding(variance, 'linearDeviationSums'), Float32Array.of(0));
    memory.write(binding(variance, 'squaredDeviationSums'), Float32Array.of(12));

    executeCommandNodesOnCPU([findKernel('-weight-pair-reset'), denominator, variance], memory);
    expect(memory.readFloat32(populationVariance)[0]).toBe(3);
    expect(memory.readFloat32(sampleVariance)[0]).toBe(8);
  } finally {
    device.destroy();
  }
});

it('counts only the readable layers in a cell-statistics stack', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const stack = createTransientView(graph, 'stack', 'float32', 3);
    const parameters = createTransientView(graph, 'parameters', 'float32', 4);
    const validCount = createTransientView(graph, 'readable-layers', 'uint32', 1);
    const statistics = new GPURasterCellStatistics({
      stack,
      cellCount: 1,
      layerCount: 3,
      noDataValue: -9999,
      parameters,
      output: {validCount}
    });
    const memory = createCPUGraphMemory();
    memory.write(stack, Float32Array.of(2, -9999, 6));
    memory.write(parameters, getGPURasterCellStatisticsParameterValues({noDataPolicy: 'ignore'}));
    executeCommandNodesOnCPU(statistics.getCommandNodes(graph), memory);
    expect(memory.readUint32(validCount)[0]).toBe(2);
  } finally {
    device.destroy();
  }
});
