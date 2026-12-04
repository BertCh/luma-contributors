// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CPUGlobalPoissonGLMInput,
  GlobalPoissonGLMOperationProps,
  GlobalPoissonGLMOptions
} from '../../../../src/gpu-spatial-analysis/spatial-regression/global-glm/index';

type GlobalPoissonGLMExpected = {
  coefficients: readonly number[];
  fittedMeans: readonly number[];
  validCount: number;
  invalidCount: number;
  code: number;
  converged: number;
  iterationLimitReached: number;
  iterationCount?: number;
};

export type GlobalPoissonGLMFixture = {
  name: string;
  input: CPUGlobalPoissonGLMInput;
  options: GlobalPoissonGLMOptions;
  expected: GlobalPoissonGLMExpected;
  expectedGPU?: GlobalPoissonGLMExpected;
};

// Every 2x2 cell's total count equals the exposure total times its specified rate.
// Consequently the intercept and both slope score sums vanish at [log(2), log(2), -log(2)].
// Different counts within each cell avoid a saturated fit or perfect prediction.
const GROUP_RESPONSES = [0, 8, 7, 5, 2, 4, 3, 9];
const GROUP_EXPOSURES = [1, 3, 2, 1, 1, 5, 2, 4];
const GROUP_PREDICTORS = [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1];
const GROUP_MEANS = [2, 6, 8, 4, 1, 5, 4, 8];
const GROUP_COEFFICIENTS = [Math.log(2), Math.log(2), -Math.log(2)];
const PASSED = {code: 0, converged: 1, iterationLimitReached: 0};
const FAILED = {converged: 0, iterationLimitReached: 0};
const EXHAUSTED = {code: 0, converged: 0, iterationLimitReached: 1};
const ONE_TOLERANCE = Float32Array.of(1e-5);

function logExposures(exposure: readonly number[]) {
  return Float32Array.from(exposure, value => Math.log(value));
}

const multipleTiles = {
  response: Float32Array.from([...Array.from({length: 32}, () => GROUP_RESPONSES).flat(), 5]),
  predictors: Float32Array.from([...Array.from({length: 32}, () => GROUP_PREDICTORS).flat(), 0, 0]),
  offset: logExposures([...Array.from({length: 32}, () => GROUP_EXPOSURES).flat(), 1]),
  parameters: ONE_TOLERANCE
};
// Subtract three from the first tile and return them on the one-row tile. Dropping that tile
// alters the score and counts even though the final coefficients have the same closed form.
multipleTiles.response[1] = 5;

export const GLOBAL_POISSON_GLM_FIXTURES: readonly GlobalPoissonGLMFixture[] = [
  {
    name: 'unequal exposures with two slopes and excluded rows',
    input: {
      response: Float32Array.of(...GROUP_RESPONSES, 999, 4, 2, -1, 3),
      predictors: Float32Array.of(...GROUP_PREDICTORS, 1, 1, NaN, NaN, 0, 1, 1, 1, 0, Infinity),
      offset: logExposures([...GROUP_EXPOSURES, 1, NaN, Infinity, 1, 1]),
      mask: Uint32Array.of(1, 2, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 2, maximumIterations: 12},
    expected: {
      ...PASSED,
      validCount: 8,
      invalidCount: 3,
      coefficients: GROUP_COEFFICIENTS,
      fittedMeans: [...GROUP_MEANS, NaN, NaN, NaN, NaN, NaN]
    }
  },
  {
    name: 'intercept only',
    input: {
      response: Float32Array.of(0, 1, 8),
      offset: logExposures([1, 2, 3]),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 0, maximumIterations: 4},
    expected: {
      ...PASSED,
      validCount: 3,
      invalidCount: 0,
      coefficients: [Math.log(9 / 6)],
      fittedMeans: [1.5, 3, 4.5],
      iterationCount: 1
    }
  },
  {
    name: 'rank deficient with two proportional columns',
    input: {
      response: Float32Array.of(2, 4, 3, 8),
      predictors: Float32Array.of(0, 0, 1, 2, 2, 4, 3, 6),
      offset: logExposures([1, 2, 3, 4]),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 2, maximumIterations: 0},
    expected: {
      ...FAILED,
      code: 3,
      validCount: 4,
      invalidCount: 0,
      coefficients: [NaN, NaN, NaN],
      fittedMeans: [NaN, NaN, NaN, NaN],
      iterationCount: 0
    }
  },
  {
    name: 'converges after four completed updates',
    input: {
      response: Float32Array.of(1, 3),
      predictors: Float32Array.of(0, 1),
      parameters: Float32Array.of(1e-3)
    },
    options: {predictorCount: 1, maximumIterations: 8},
    // With two distinct rows, each log mean follows eta += y / exp(eta) - 1.
    // The row with y=1 has pre-update errors of about 0.693, 0.193, 0.0175 and 0.000152.
    // It first meets the undamped 0.001 tolerance on update four, after the y=3 row.
    expected: {
      ...PASSED,
      validCount: 2,
      invalidCount: 0,
      coefficients: [0, Math.log(3)],
      fittedMeans: [1, 3],
      iterationCount: 4
    }
  },
  {
    name: 'truly zero column is rank deficient',
    input: {
      response: Float32Array.of(1, 2),
      predictors: Float32Array.of(0, 0),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 1, maximumIterations: 0},
    expected: {
      ...FAILED,
      code: 3,
      validCount: 2,
      invalidCount: 0,
      coefficients: [NaN, NaN],
      fittedMeans: [NaN, NaN],
      iterationCount: 0
    }
  },
  {
    name: 'nonzero column underflows in the GPU information matrix',
    input: {
      response: Float32Array.of(1, 2),
      predictors: Float32Array.of(0, 2 ** -80),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 1, maximumIterations: 12},
    expected: {
      ...PASSED,
      validCount: 2,
      invalidCount: 0,
      coefficients: [0, 2 ** 80 * Math.log(2)],
      fittedMeans: [1, 2]
    },
    // At initialization the slope diagonal is (3/2) * 2^-160, which rounds to zero.
    expectedGPU: {
      ...FAILED,
      code: 7,
      validCount: 2,
      invalidCount: 0,
      coefficients: [NaN, NaN],
      fittedMeans: [NaN, NaN],
      iterationCount: 0
    }
  },
  {
    name: 'partial second reduction tile',
    input: multipleTiles,
    options: {predictorCount: 2, maximumIterations: 12},
    expected: {
      ...PASSED,
      validCount: 257,
      invalidCount: 0,
      coefficients: GROUP_COEFFICIENTS,
      fittedMeans: [...Array.from({length: 32}, () => GROUP_MEANS).flat(), 2]
    }
  },
  {
    name: 'one damped update along a recession direction',
    input: {
      response: Float32Array.of(0, 0, 0, 8),
      predictors: Float32Array.of(0, 0, 0, 1),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 1, maximumIterations: 1},
    // At mean two the undamped shifts at predictor 0 and 1 are -1 and +3.
    expected: {
      ...EXHAUSTED,
      validCount: 4,
      invalidCount: 0,
      coefficients: [Math.log(2) - 1 / 3, 4 / 3],
      fittedMeans: [2 * Math.exp(-1 / 3), 2 * Math.exp(-1 / 3), 2 * Math.exp(-1 / 3), 2 * Math.E],
      iterationCount: 1
    }
  },
  {
    name: 'zero budget with usable initialization',
    input: {
      response: Float32Array.of(1, 8, 3),
      predictors: Float32Array.of(1, 0, 1),
      offset: logExposures([1, 3, 2]),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 1, maximumIterations: 0},
    expected: {
      ...EXHAUSTED,
      validCount: 3,
      invalidCount: 0,
      coefficients: [Math.log(12 / 6), 0],
      fittedMeans: [2, 6, 4],
      iterationCount: 0
    }
  },
  {
    name: 'positive exposure with all counts zero',
    input: {
      response: Float32Array.of(0, 0),
      offset: logExposures([1, 2]),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 0, maximumIterations: 4},
    expected: {
      ...FAILED,
      code: 2,
      validCount: 2,
      invalidCount: 0,
      coefficients: [NaN],
      fittedMeans: [NaN, NaN],
      iterationCount: 0
    }
  },
  {
    name: 'no usable rows',
    input: {
      response: Float32Array.of(10, 1.5),
      mask: Uint32Array.of(0, 1),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 0, maximumIterations: 4},
    expected: {
      ...FAILED,
      code: 1,
      validCount: 0,
      invalidCount: 1,
      coefficients: [NaN],
      fittedMeans: [NaN, NaN],
      iterationCount: 0
    }
  },
  {
    name: 'nonfinite tolerance',
    input: {response: Float32Array.of(1, 2), parameters: Float32Array.of(NaN)},
    options: {predictorCount: 0, maximumIterations: 4},
    expected: {
      ...FAILED,
      code: 5,
      validCount: 2,
      invalidCount: 0,
      coefficients: [NaN],
      fittedMeans: [NaN, NaN],
      iterationCount: 0
    }
  },
  {
    // The zero-count group starts at -40 - log(2) in log-mean space and drops
    // by one per round. The final update exceeds the supported log-mean range.
    name: 'log mean leaves supported range on the final update',
    input: {
      response: Float32Array.of(0, 0, 1),
      predictors: Float32Array.of(1, 0, 0),
      offset: Float32Array.of(-20, 20, 20),
      parameters: ONE_TOLERANCE
    },
    options: {predictorCount: 1, maximumIterations: 20},
    expected: {
      ...FAILED,
      code: 4,
      validCount: 3,
      invalidCount: 0,
      coefficients: [NaN, NaN],
      fittedMeans: [NaN, NaN, NaN],
      iterationCount: 20
    }
  }
];

export function getGlobalPoissonGLMTestOperationProps(
  input: CPUGlobalPoissonGLMInput,
  options: GlobalPoissonGLMOptions
): GlobalPoissonGLMOperationProps {
  return {
    ...options,
    rowCount: input.response.length,
    response: 'response',
    parameters: 'parameters',
    predictors: input.predictors === undefined ? undefined : 'predictors',
    offset: input.offset === undefined ? undefined : 'offset',
    mask: input.mask === undefined ? undefined : 'mask',
    output: {
      fittedMeans: 'fittedMeans',
      coefficients: 'coefficients',
      validity: 'validity',
      status: {
        validCount: 'validCount',
        invalidCount: 'invalidCount',
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached',
        code: 'code'
      }
    }
  };
}
