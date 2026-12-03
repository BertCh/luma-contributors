// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {computeRestrictedRegimeRegressionOnCPU} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-restricted-regime-regression-operation';
import {GPURestrictedRegimeRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression';
import {
  createRegressionTestContext,
  getNormalDistribution
} from '../../gpu-spatial-analysis/spatial-regression/math-review-regression-test-utils';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {
  getSmallSampleOracle,
  SMALL_SAMPLE_COEFFICIENT_COUNT,
  SMALL_SAMPLE_INPUT,
  SMALL_SAMPLE_MODEL
} from './restricted-regime-small-sample-oracle';

it.each([false, true])('direct GPU matches the CPU reference with HC1=%s', async smallSample => {
  let readCount = 0;
  class WhiteOptions {
    readonly type = 'white';
    get smallSample() {
      return ++readCount === 1 ? smallSample : !smallSample;
    }
  }

  const context = await createRegressionTestContext();
  const {graph, input, output} = context;
  const covarianceLength = SMALL_SAMPLE_COEFFICIENT_COUNT ** 2;
  try {
    const robustCovariance = output('float32', covarianceLength);
    const robustChow = output('float32', 3);
    const robustStability = output('float32', 9);
    const robustStatus = output('uint32', 1);
    robustStatus.buffer.write(Uint32Array.of(0xffffffff));
    graph.add(
      new GPURestrictedRegimeRegression({
        ...SMALL_SAMPLE_MODEL,
        predictors: input('float32', SMALL_SAMPLE_INPUT.predictors),
        response: input('float32', SMALL_SAMPLE_INPUT.response),
        regimes: input('uint32', SMALL_SAMPLE_INPUT.regimes),
        mask: input('uint32', SMALL_SAMPLE_INPUT.mask),
        robust: new WhiteOptions(),
        output: {
          coefficients: output('float32', SMALL_SAMPLE_COEFFICIENT_COUNT).view,
          covariance: output('float32', covarianceLength).view,
          fitted: output('float32', SMALL_SAMPLE_INPUT.response.length).view,
          chow: output('float32', 3).view,
          status: output('uint32', 1).view,
          robust: {
            covariance: robustCovariance.view,
            chow: robustChow.view,
            stability: robustStability.view,
            status: robustStatus.view
          }
        }
      })
    );
    context.run();
    const status = await readUint32(robustStatus.buffer, 1);
    const covariance = await readFloat32(robustCovariance.buffer, covarianceLength);
    const chow = await readFloat32(robustChow.buffer, 3);
    const stability = await readFloat32(robustStability.buffer, 9);
    expect(readCount).toBe(1);
    expect(status[0]).toBe(0);

    const cpu = computeRestrictedRegimeRegressionOnCPU(SMALL_SAMPLE_INPUT, {
      ...SMALL_SAMPLE_MODEL,
      robust: {type: 'white', smallSample}
    }).robust!;
    const expected = getSmallSampleOracle(smallSample);
    expect(cpu.status[0]).toBe(0);
    expected.covariance.forEach((value, index) => {
      expect(Math.abs(covariance[index] - value)).toBeLessThan(1e-5);
      expect(Math.abs(covariance[index] - cpu.covariance[index])).toBeLessThan(1e-5);
    });
    // For one degree of freedom, erfc(sqrt(W / 2)) is twice the normal tail at -sqrt(W).
    const expectedPValue = 2 * getNormalDistribution(-Math.sqrt(expected.wald));
    for (const [actualChow, actualStability] of [
      [chow, stability],
      [cpu.chow, cpu.stability]
    ] as const) {
      for (const [wald, degrees, pValue] of [
        actualChow,
        actualStability.slice(0, 3),
        actualStability.slice(6, 9)
      ]) {
        expect(Math.abs(wald - expected.wald)).toBeLessThan(1e-4);
        expect(degrees).toBe(1);
        expect(Math.abs(pValue - expectedPValue)).toBeLessThan(1e-5);
      }
      expect(Array.from(actualStability.slice(3, 6))).toEqual([NaN, 0, NaN]);
    }
  } finally {
    context.destroy();
  }
});
