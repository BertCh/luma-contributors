// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {
  getGPUClassBreaksParameterValues,
  getGPUColorScaleParameterValues
} from '../../src/dataframe-analysis/column-classification/index';
import {GPUGroupStatistics} from '../../src/dataframe-analysis/group-statistics/gpu-group-statistics';
import {addPeriodComparisonRecipe} from '../../src/gpu-spatial-analysis/recipes/period-comparison-recipe';
import {computeRestrictedRegimeRegressionOnCPU} from '../../src/gpu-spatial-analysis/spatial-regression/cpu-restricted-regime-regression-operation';
import {GPURestrictedRegimeRegression} from '../../src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression';
import {RecipeTestFixture} from '../gpu-spatial-analysis/recipes/recipe-harness';
import {requireTestDevice} from '../utils/require-test-device';
import {
  createHACReferenceInput,
  getCardinalityReference,
  getSingleCellComparisonReference
} from './status-capture-reference';

it('writes bounded group status into the original accessor and Proxy views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'status-capture-groups');
  try {
    const keys = [9, 4, 7, 4];
    const capacity = 2;
    const expected = getCardinalityReference(keys, capacity);
    const outputKeys = fixture.output('output-keys', 'uint32', capacity);
    const rowCount = fixture.output('row-count', 'uint32', capacity);
    const count = fixture.output('count', 'uint32', 1);
    const overflow = fixture.output('overflow', 'uint32', 1);
    const requiredCount = fixture.output('required', 'uint32', 1);
    const spare = fixture.output('spare', 'uint32', 1);
    spare.buffer.write(Uint32Array.of(41));
    const readCount = vi.fn().mockReturnValueOnce(count.view).mockReturnValue(spare.view);
    const readRequired = vi
      .fn()
      .mockReturnValueOnce(requiredCount.view)
      .mockReturnValue(spare.view);
    const status = new Proxy<{
      count: typeof count.view;
      overflow: typeof overflow.view;
      requiredCount?: typeof requiredCount.view;
    }>(
      {
        get count() {
          return readCount();
        },
        overflow: overflow.view
      },
      {
        get(record, field, receiver) {
          return field === 'requiredCount' ? readRequired() : Reflect.get(record, field, receiver);
        }
      }
    );
    const contributor = new GPUGroupStatistics({
      keys: fixture.input('keys', Uint32Array.from(keys), 'uint32', keys.length),
      columns: [],
      output: {keys: outputKeys.view, rowCount: rowCount.view, status}
    });
    expect(contributor.props.output.status.count).toBe(count.view);
    expect(contributor.props.output.status.requiredCount).toBe(requiredCount.view);
    fixture.graph.add(contributor);
    fixture.run();
    expect(await fixture.readUint32(outputKeys, capacity)).toEqual(expected.keys);
    expect(await fixture.readUint32(rowCount, capacity)).toEqual(expected.rowCount);
    expect(await fixture.readUint32(count, 1)).toEqual([expected.count]);
    expect(await fixture.readUint32(overflow, 1)).toEqual([expected.overflow]);
    expect(await fixture.readUint32(requiredCount, 1)).toEqual([expected.requiredCount]);
    expect(await fixture.readUint32(spare, 1)).toEqual([41]);
    expect(readCount).toHaveBeenCalledTimes(1);
    expect(readRequired).toHaveBeenCalledTimes(1);
  } finally {
    fixture.destroy();
  }
});

it('period comparison publishes identical bytes with plain fields and status getters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const earlier = [1];
  const later = [4, 2];
  const expected = getSingleCellComparisonReference(earlier, later);
  const run = async (useGetters: boolean) => {
    const fixture = new RecipeTestFixture(device, `status-capture-period-${useGetters}`);
    try {
      const count = fixture.output('count', 'uint32', 1);
      const overflow = fixture.output('overflow', 'uint32', 1);
      const requiredCount = fixture.output('required', 'uint32', 1);
      const delta = fixture.output('delta', 'float32', 1);
      overflow.buffer.write(Uint32Array.of(91));
      const readCount = vi.fn(() => count.view);
      const status = useGetters
        ? {
            get count() {
              return readCount();
            },
            overflow: overflow.view,
            requiredCount: requiredCount.view
          }
        : {count: count.view, overflow: overflow.view, requiredCount: requiredCount.view};
      const recipe = addPeriodComparisonRecipe(fixture.graph, {
        family: 'quadbin',
        resolution: 0,
        tableCapacity: 1,
        unionCapacity: 1,
        measure: 'sum',
        before: {
          positions: fixture.input('before-positions', Float32Array.of(0, 0), 'float32x2', 1),
          values: fixture.input('before-values', Float32Array.from(earlier), 'float32', 1)
        },
        after: {
          positions: fixture.input('after-positions', Float32Array.of(0, 0, 0, 0), 'float32x2', 2),
          values: fixture.input('after-values', Float32Array.from(later), 'float32', 2)
        },
        output: {comparison: {status, delta: delta.view}},
        maximumClassCount: 2,
        methods: ['custom'],
        classBreaksParameters: fixture.parameters(
          'breaks',
          'float32',
          getGPUClassBreaksParameterValues({method: 'custom', customEdges: [-10, 0, 10]}, 2)
        ),
        palette: fixture.input('palette', Uint32Array.of(1, 2), 'uint32', 2),
        maximumPaletteCount: 2,
        colorScaleParameters: fixture.parameters(
          'colors',
          'float32',
          getGPUColorScaleParameterValues({scale: 'threshold', domainCount: 3, paletteCount: 2})
        )
      });
      fixture.run();
      expect(recipe.comparison.status.count).toBe(count.view);
      expect(recipe.comparison.status.requiredCount).toBe(requiredCount.view);
      expect(readCount).toHaveBeenCalledTimes(useGetters ? 1 : 0);
      expect(await fixture.readFloat32(delta, 1)).toEqual([expected.delta]);
      const words = await Promise.all(
        [count, overflow, requiredCount, delta].map(output => fixture.readUint32(output, 1))
      );
      expect(words.slice(0, 3)).toEqual([
        [expected.count],
        [expected.overflow],
        [expected.requiredCount]
      ]);
      return words;
    } finally {
      fixture.destroy();
    }
  };
  expect(await run(true)).toEqual(await run(false));
});

it('retains the first HAC certificate and suppresses incomplete covariance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'status-capture-hac');
  try {
    const {predictors, response, regimes, offsets, neighbors, weights} = createHACReferenceInput();
    const common = [false, true];
    const certificate = fixture.output('certificate', 'uint32', 1);
    const replacement = fixture.input('replacement', Uint32Array.of(1), 'uint32', 1);
    const read = vi.fn().mockReturnValueOnce(certificate.view).mockReturnValue(replacement);
    const robustStatus = fixture.output('robust-status', 'uint32', 1);
    const robustCovariance = fixture.output('robust-covariance', 'float32', 9);
    const expected = computeRestrictedRegimeRegressionOnCPU(
      {predictors, response, regimes},
      {
        predictorCount: 1,
        regimeCount: 2,
        common,
        robust: {
          type: 'hac',
          kernelWeights: {offsets, neighbors, weights, status: {complete: Uint32Array.of(0)}}
        }
      }
    );
    const contributor = new GPURestrictedRegimeRegression({
      predictors: fixture.input('predictors', predictors, 'float32', 8),
      response: fixture.input('response', response, 'float32', 8),
      regimes: fixture.input('regimes', regimes, 'uint32', 8),
      predictorCount: 1,
      regimeCount: 2,
      common,
      robust: {
        type: 'hac',
        kernelWeights: {
          offsets: fixture.input('offsets', offsets, 'uint32', 9),
          neighbors: fixture.input('neighbors', neighbors, 'uint32', 8),
          weights: fixture.input('weights', weights, 'float32', 8),
          status: {
            get complete() {
              return read();
            }
          }
        }
      },
      output: {
        coefficients: fixture.output('coefficients', 'float32', 3).view,
        covariance: fixture.output('covariance', 'float32', 9).view,
        fitted: fixture.output('fitted', 'float32', 8).view,
        chow: fixture.output('chow', 'float32', 3).view,
        status: fixture.output('status', 'uint32', 1).view,
        robust: {
          covariance: robustCovariance.view,
          chow: fixture.output('robust-chow', 'float32', 3).view,
          stability: fixture.output('robust-stability', 'float32', 9).view,
          status: robustStatus.view
        }
      }
    });
    fixture.graph.add(contributor);
    const robust = contributor.props.robust;
    expect(robust?.type === 'hac' && robust.kernelWeights.status?.complete).toBe(certificate.view);
    expect(expected.robust?.status[0]).toBe(2);
    for (const complete of [0, 1, 0]) {
      certificate.buffer.write(Uint32Array.of(complete));
      fixture.run();
      const status = await fixture.readUint32(robustStatus, 1);
      const covariance = await fixture.readFloat32(robustCovariance, 9);
      if (complete) {
        expect(status).toEqual([0]);
        // For each regime, the slope influence is centered x divided by the pooled sum of
        // squares (10). The squared influences weighted by squared residuals sum to 15.67/100.
        expect(covariance.every(Number.isFinite)).toBe(true);
        expect(covariance[8]).toBeCloseTo(0.1567, 5);
      } else {
        expect(status).toEqual(Array.from(expected.robust!.status));
        expect(covariance).toEqual(Array(9).fill(Number.NaN));
      }
    }
    expect(read).toHaveBeenCalledTimes(1);
  } finally {
    fixture.destroy();
  }
});
