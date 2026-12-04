// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUClassBreaksParameterLength,
  getGPUClassBreaksParameterValues
} from '../../../src/dataframe-analysis/column-classification/class-breaks-parameters';
import {getExactPercentileFilterRankOnCPU} from '../../../src/dataframe-analysis/column-classification/classification-ranks-on-cpu';
import {computeClassBreaksOnCPU} from '../../../src/dataframe-analysis/column-classification/cpu-class-breaks-operation';
import {GPUClassBreaks} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks';
import {GPUColumnQuantiles} from '../../../src/dataframe-analysis/column-classification/gpu-column-quantiles';
import {createNullWebGPUDevice, createVectorView} from '../../utils/gpu-contributor-test-utils';
import {
  getFilterRanksOracle,
  getFloatWords,
  getLegacyClassBreaksOracle,
  getQuantileRankOracle,
  getRepeatedValue,
  RANK_BOUNDARY_COUNTS
} from './exact-classification-ranks-oracle';

it('interpolates ordinary edges and includes ties across adjacent percentile ranks', () => {
  expect(Array.from(getLegacyClassBreaksOracle([0, 2, 8, 10], 4))).toEqual([0, 1.5, 5, 8.5, 10]);
  const runs = [
    [0, 1],
    [7, 2],
    [9, 1]
  ] as const;
  expect(getFilterRanksOracle(4, [1n, 2n]).map(rank => getRepeatedValue(rank, runs))).toEqual([
    7, 7
  ]);
});

it('rounds a rank fraction just below a binary32 midpoint without a binary64 intermediate', () => {
  const rank = getQuantileRankOracle(1_619_001_344, [2n ** 23n + 1n, 2n ** 55n]);
  expect(rank.lower).toBe(0);
  expect(getFloatWords(Float32Array.of(rank.fraction))).toEqual([0x3ec10001]);
});

it('uses the exact neighboring observations for large quantile-only CPU class breaks', () => {
  const count = 16_777_217;
  const values = new Float32Array(count).fill(30);
  values.fill(6, 0, 5_592_406);
  values.fill(18, 5_592_406, 8_388_608);
  const result = computeClassBreaksOnCPU(
    values,
    getGPUClassBreaksParameterValues({method: 'quantile', classCount: 3}, 3),
    {maximumClassCount: 3, methods: ['quantile']}
  );
  expect(Array.from(result.breaks)).toEqual([6, 10, 30, 30]);
  expect(Array.from(result.classCounts)).toEqual([5_592_406, 2_796_202, 8_388_609]);
}, 45_000);

it('keeps the exact CPU upper percentile rank when the product rounds to an integer in binary64', () => {
  const count = 2 ** 31 - 1;
  const upper = 1 - 2 ** -24;
  expect(count * upper).toBe(2_147_483_519);
  expect(getExactPercentileFilterRankOnCPU(count, upper, true)).toBe(2_147_483_519);
});

it('pins exact thirds and both half-percentile ranks across the float32 row boundary', () => {
  expect(RANK_BOUNDARY_COUNTS.map(count => getQuantileRankOracle(count, [1n, 3n]))).toEqual([
    {lower: 5_592_404, fraction: Math.fround(2 / 3)},
    {lower: 5_592_405, fraction: 0},
    {lower: 5_592_405, fraction: Math.fround(1 / 3)}
  ]);
  expect(RANK_BOUNDARY_COUNTS.map(count => getFilterRanksOracle(count, [1n, 2n]))).toEqual([
    [8_388_607, 8_388_607],
    [8_388_608, 8_388_607],
    [8_388_608, 8_388_608]
  ]);

  const count = RANK_BOUNDARY_COUNTS[2];
  const runs = [
    [0, 8_388_607],
    [2, 1],
    [7, 2],
    [11, count - 8_388_610]
  ] as const;
  const legacyUpper = Math.ceil(Math.fround(Math.fround(count) * 0.5)) - 1;
  expect(getRepeatedValue(legacyUpper, runs)).toBe(2);
  expect(getFilterRanksOracle(count, [1n, 2n]).map(rank => getRepeatedValue(rank, runs))).toEqual([
    7, 7
  ]);
});

it('admits only quantile class breaks beyond the float32 limit in both planning and construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const shape = {
      rowCount: 16_777_217,
      chunkRowCounts: [8_388_608, 0, 8_388_609],
      maximumClassCount: 3
    };
    const methods = ['quantile'] as const;
    const mixedMethods = ['quantile', 'standard-deviation'] as const;
    const plan = GPUClassBreaks.getExecutionPlan({...shape, methods});
    expect(plan.feasible).toBe(true);
    expect(plan.constraints.find(constraint => constraint.name === 'quantile-rows')).toMatchObject({
      maximum: 2_147_483_647,
      satisfied: true
    });
    expect(GPUClassBreaks.getExecutionPlan({...shape, methods: mixedMethods}).feasible).toBe(false);

    const packed = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const values = createVectorView(
      'large-values',
      'float32',
      shape.chunkRowCounts.map((rows, chunkIndex) =>
        packed(`values-${chunkIndex}`, 'float32', rows)
      )
    );
    const props = {
      values,
      maximumClassCount: shape.maximumClassCount,
      parameters: packed('class-parameters', 'float32', getGPUClassBreaksParameterLength(3)),
      output: {breaks: packed('breaks', 'float32', 4), classCount: packed('classes', 'uint32', 1)}
    };
    expect(() => new GPUClassBreaks({...props, methods: mixedMethods})).toThrow(
      /^class-breaks values length must be in \[1, 16777216\] \(2\^24\): moment counts and quantile ranks are held in float32 and are exact only up to 2\^24$/
    );
    expect(
      () =>
        new GPUClassBreaks({
          ...props,
          values: packed('too-long-values', 'float32', 2 ** 31),
          methods
        })
    ).toThrow(
      /^class-breaks quantile-rows values rows received 2147483648; requires \[1, 2147483647\]/
    );

    new GPUClassBreaks({...props, methods}).getCommandNodes(graph);
    expect(getWGSLKernelNodeRecord(graph, 'class-breaks-prepare')?.body).toContain(
      'quantileParameters[quantileParametersOffset + 3u] = f32(classCount)'
    );
    const classSelect = getWGSLKernelNodeRecord(graph, 'class-breaks-quantiles-select-0');
    expect(classSelect?.body).toContain('getTargetRank(targetIndex, sharedValidCount)');
    expect(classSelect?.declarations).toMatch(
      /if \(validCount > 16777216u\) \{\s*let rank = getClassBreaksIntegerQuantileRank\(validCount, targetIndex/
    );
    const classFinish = getWGSLKernelNodeRecord(graph, 'class-breaks-quantiles-finish');
    expect(classFinish?.body).toMatch(
      /if \(validCount > 16777216u\) \{\s*let rank = getClassBreaksIntegerQuantileRank\(validCount, index/
    );
    expect(classFinish?.body).toContain(
      'interpolateOrderStatistic(first, second, rank.fraction, zero)'
    );
    expect(classFinish?.declarations).toContain('bits <= 0x3f800000u || bits == 0x80000000u');

    const quantiles = new GPUColumnQuantiles({
      values,
      quantileCount: 1,
      parameters: packed('quantile-parameters', 'float32', 5),
      rationalProbabilities: packed('rational', 'uint32', 2),
      output: {
        quantiles: packed('quantiles', 'float32', 1),
        validCount: packed('valid-count', 'uint32', 1),
        filterBounds: packed('filter-bounds', 'float32', 2)
      }
    });
    quantiles.getCommandNodes(graph);
    const filterSelect = getWGSLKernelNodeRecord(graph, 'column-quantiles-select-0');
    for (const upper of [false, true]) {
      expect(filterSelect?.declarations).toContain(
        `if (validCount > 16777216u) { return getExactPercentileFilterRank(validCount, fraction, ${upper}); }`
      );
    }
    expect(filterSelect?.body).toMatch(
      /let count = histogram\[[^\n]+[\s\S]+?\n  }\n  workgroupBarrier\(\);\s*(?:\/\/[^\n]*\n\s*)?storageBarrier\(\);\s*if \(isEnabled\) \{\s*for \(var cell/
    );
  } finally {
    device.destroy();
  }
});
