// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computeRestrictedRegimeRegressionOnCPU,
  type CPURestrictedRegimeRegressionOptions
} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-restricted-regime-regression-operation';
import {
  GPURestrictedRegimeRegression,
  type GPURestrictedRegimeRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getSmallSampleOracle,
  SMALL_SAMPLE_COEFFICIENT_COUNT,
  SMALL_SAMPLE_INPUT,
  SMALL_SAMPLE_MODEL
} from './restricted-regime-small-sample-oracle';

function createGPUProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'uint32'>(id: string, format: Format, length: number) =>
    createTransientView(graph, id, format, length);
  const rowCount = SMALL_SAMPLE_INPUT.response.length;
  return {
    ...SMALL_SAMPLE_MODEL,
    predictors: view('predictors', 'float32', rowCount),
    response: view('response', 'float32', rowCount),
    regimes: view('regimes', 'uint32', rowCount),
    mask: view('mask', 'uint32', rowCount),
    output: {
      coefficients: view('coefficients', 'float32', SMALL_SAMPLE_COEFFICIENT_COUNT),
      covariance: view('covariance', 'float32', SMALL_SAMPLE_COEFFICIENT_COUNT ** 2),
      fitted: view('fitted', 'float32', rowCount),
      chow: view('chow', 'float32', 3),
      status: view('status', 'uint32', 1),
      robust: {
        covariance: view('robust-covariance', 'float32', SMALL_SAMPLE_COEFFICIENT_COUNT ** 2),
        chow: view('robust-chow', 'float32', 3),
        stability: view('robust-stability', 'float32', 9),
        status: view('robust-status', 'uint32', 1)
      }
    }
  };
}

function createWhiteOptions(
  property: 'inherited' | 'non-enumerable' | 'enumerable',
  get: () => boolean | undefined
) {
  const options: {type: 'white'; smallSample?: boolean} = {type: 'white'};
  const descriptor = {get, enumerable: property === 'enumerable'};
  if (property === 'inherited') {
    Object.setPrototypeOf(options, Object.defineProperty({}, 'smallSample', descriptor));
  } else {
    Object.defineProperty(options, 'smallSample', descriptor);
  }
  return options;
}

it.each([
  'inherited',
  'non-enumerable',
  'enumerable'
] as const)('captures a %s smallSample getter once in the direct GPU constructor', property => {
  let readCount = 0;
  const robust = createWhiteOptions(property, () => ++readCount === 1);
  const contributor = new GPURestrictedRegimeRegression({...createGPUProps(), robust});
  expect(contributor.props.robust).toEqual({type: 'white', smallSample: true});
  expect(readCount).toBe(1);
});

it('keeps all four views from the first direct GPU robust output map', () => {
  const props = createGPUProps();
  const firstDestination = props.output.robust;
  const laterDestination = createGPUProps().output.robust;
  let outputReadCount = 0;
  let robustOutputReadCount = 0;
  const output = {
    ...props.output,
    get robust() {
      return ++robustOutputReadCount === 1 ? firstDestination : laterDestination;
    }
  };
  const contributor = new GPURestrictedRegimeRegression({
    ...props,
    get output() {
      outputReadCount++;
      return output;
    },
    robust: {type: 'white'}
  });
  expect(outputReadCount).toBe(1);
  expect(robustOutputReadCount).toBe(1);
  for (const port of ['covariance', 'chow', 'stability', 'status'] as const) {
    expect(contributor.props.output.robust?.[port]).toBe(firstDestination[port]);
  }
});

it('accepts undefined smallSample without a proxy membership query', () => {
  let readCount = 0;
  const robust = new Proxy(
    {
      type: 'white' as const,
      get smallSample() {
        readCount++;
        return undefined;
      }
    },
    {
      has() {
        throw new Error('unexpected White options membership query');
      }
    }
  );
  const contributor = new GPURestrictedRegimeRegression({...createGPUProps(), robust});
  expect(contributor.props.robust).toStrictEqual({type: 'white', smallSample: undefined});
  expect(readCount).toBe(1);
});

it('refuses a primitive robust option with the direct GPU contributor ID', () => {
  const robust = 'white' as unknown as GPURestrictedRegimeRegressionProps['robust'];
  expect(() => new GPURestrictedRegimeRegression({...createGPUProps(), robust})).toThrow(
    /^restricted-regime-regression robust\.type must be 'white' or 'hac'$/
  );
});

it.each([
  true,
  false,
  undefined
])('uses the first smallSample value (%s) for CPU covariance and Wald inference', smallSample => {
  let readCount = 0;
  const robust = createWhiteOptions('inherited', () =>
    ++readCount === 1 ? smallSample : !smallSample
  );
  const result = computeRestrictedRegimeRegressionOnCPU(SMALL_SAMPLE_INPUT, {
    ...SMALL_SAMPLE_MODEL,
    robust
  });
  const expected = getSmallSampleOracle(smallSample);
  expect(readCount).toBe(1);
  expect(result.robust?.status[0]).toBe(0);
  const robustResult = result.robust!;
  expected.covariance.forEach((value, index) => {
    expect(Math.abs(robustResult.covariance[index] - value)).toBeLessThan(1e-6);
  });
  expect(Math.abs(robustResult.chow[0] - expected.wald)).toBeLessThan(1e-6);
  expect(robustResult.chow[1]).toBe(1);
});

it('keeps White HC1 when its CPU smallSample getter switches the caller to HAC', () => {
  const rowCount = SMALL_SAMPLE_INPUT.response.length;
  // This valid CSR kernel is (I + J) / 2. It would halve the covariance of zero-sum scores.
  const kernelWeights = {
    offsets: Uint32Array.from({length: rowCount + 1}, (_, row) => row * rowCount),
    neighbors: Uint32Array.from({length: rowCount ** 2}, (_, slot) => slot % rowCount),
    weights: Float32Array.from({length: rowCount ** 2}, (_, slot) =>
      Math.floor(slot / rowCount) === slot % rowCount ? 1 : 0.5
    )
  };
  let type: 'white' | 'hac' = 'white';
  let typeReadCount = 0;
  let smallSampleReadCount = 0;
  const robust = {
    get type() {
      typeReadCount++;
      return type;
    },
    get smallSample() {
      smallSampleReadCount++;
      type = 'hac';
      return true;
    },
    kernelWeights
  } as CPURestrictedRegimeRegressionOptions['robust'];
  const result = computeRestrictedRegimeRegressionOnCPU(SMALL_SAMPLE_INPUT, {
    ...SMALL_SAMPLE_MODEL,
    robust
  });
  const expected = getSmallSampleOracle(true);
  expect(result.robust?.status[0]).toBe(0);
  expect(result.robust?.covariance[0]).toBeCloseTo(expected.covariance[0], 6);
  expect(result.robust?.chow[0]).toBeCloseTo(expected.wald, 6);
  expect(typeReadCount).toBe(1);
  expect(smallSampleReadCount).toBe(1);
});

it('rejects a non-boolean first smallSample value on both direct routes', () => {
  let readCount = 0;
  const robust = createWhiteOptions('inherited', () =>
    ++readCount === 1 ? ('true' as unknown as boolean) : true
  );
  expect(() => new GPURestrictedRegimeRegression({...createGPUProps(), robust})).toThrow(
    /^restricted-regime-regression robust\.smallSample must be boolean$/
  );
  expect(readCount).toBe(1);

  readCount = 0;
  expect(() =>
    computeRestrictedRegimeRegressionOnCPU(SMALL_SAMPLE_INPUT, {...SMALL_SAMPLE_MODEL, robust})
  ).toThrow(/^computeRestrictedRegimeRegressionOnCPU robust\.smallSample must be boolean$/);
  expect(readCount).toBe(1);
});
