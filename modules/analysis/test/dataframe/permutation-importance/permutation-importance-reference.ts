// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import {
  PERMUTATION_IMPORTANCE_ORDER_PURPOSE,
  type GPUPermutationImportanceMetric
} from '../../../src/dataframe-analysis/permutation-importance/permutation-importance-parameters';

type Permutation = {
  rowCount: number;
  featureIndex: number;
  repeatIndex: number;
  seed: readonly [number, number];
  blockIds?: Uint32Array;
};

/** Assign destinations by grouping original rows directly, independently of the GPU's two sorts. */
export function getReferencePermutation({
  rowCount,
  featureIndex,
  repeatIndex,
  seed,
  blockIds
}: Permutation): Uint32Array {
  const permutation = Uint32Array.from({length: rowCount}, (_, row) => row);
  const groups = new Map<number, {row: number; key: number}[]>();
  for (let row = 0; row < rowCount; row++) {
    const block = blockIds?.[row] ?? 0;
    if (block === 0xffffffff) continue;
    const key = getPhilox4x32(
      [row, repeatIndex, featureIndex + 1, PERMUTATION_IMPORTANCE_ORDER_PURPOSE],
      seed
    )[0];
    const group = groups.get(block) ?? [];
    group.push({row, key});
    groups.set(block, group);
  }
  for (const group of groups.values()) {
    const shuffled = group
      .slice()
      .sort((left, right) => left.key - right.key || left.row - right.row);
    group.forEach(({row}, rank) => {
      permutation[row] = shuffled[rank].row;
    });
  }
  return permutation;
}

type ReferencePredictor = (features: Float32Array, row: number, rowCount: number) => number;

export type ReferenceInput = {
  features: Float32Array;
  targets: Float32Array;
  featureCount: number;
  repeatCount: number;
  metric: GPUPermutationImportanceMetric;
  seed: readonly [number, number];
  blockIds?: Uint32Array;
  predict: ReferencePredictor;
};

function meanScore(losses: Float64Array): number {
  const mean = losses.reduce((sum, value) => sum + value, 0) / losses.length;
  // The oracle computes statistics in float64 but shares the output's representable range.
  return Number.isFinite(Math.fround(mean)) ? mean : NaN;
}

export function computeReferenceImportance(input: ReferenceInput) {
  const {features, targets, featureCount, repeatCount, metric, seed, blockIds, predict} = input;
  const rowCount = targets.length;
  const predictRows = (matrix: Float32Array) =>
    Float64Array.from({length: rowCount}, (_, row) => Math.fround(predict(matrix, row, rowCount)));
  function rowLoss(predicted: number, row: number): number {
    const observed = targets[row];
    if (!Number.isFinite(predicted) || !Number.isFinite(observed)) return NaN;
    if (metric === 'accuracy') {
      const isClass = (label: number) =>
        Number.isInteger(label) && label >= 0 && label < 16_777_216;
      return isClass(predicted) && isClass(observed) ? Number(predicted !== observed) : NaN;
    }
    const residual = predicted - observed;
    return metric === 'mse' ? residual ** 2 : Math.abs(residual);
  }

  const baseline = predictRows(features);
  const baselineLosses = baseline.map(rowLoss);
  const baselineScore = meanScore(baselineLosses);
  const differences = Array.from({length: featureCount}, (_, featureIndex) => {
    const offset = featureIndex * rowCount;
    return Array.from({length: repeatCount}, (_, repeatIndex) => {
      const permutation = getReferencePermutation({
        rowCount,
        featureIndex,
        repeatIndex,
        seed,
        blockIds
      });
      const permuted = features.slice();
      permutation.forEach((source, row) => {
        permuted[offset + row] = features[offset + source];
      });
      const predicted = predictRows(permuted);
      const losses = predicted.map(rowLoss);
      if (!Number.isFinite(baselineScore) || !Number.isFinite(meanScore(losses))) return NaN;
      const changes = losses.map((loss, row) => {
        const before = baseline[row] - targets[row];
        const after = predicted[row] - targets[row];
        const predictionChange = predicted[row] - baseline[row];
        // Cancel opposite predictions before subtracting the target, even in float64.
        const residualSum = predicted[row] + baseline[row] - 2 * targets[row];
        if (metric === 'mse') return predictionChange * residualSum;
        if (metric === 'mae') {
          const signedChange = before >= 0 === after >= 0 ? predictionChange : residualSum;
          return after >= 0 ? signedChange : -signedChange;
        }
        return loss - baselineLosses[row];
      });
      return meanScore(changes);
    });
  });
  const mean = differences.map(
    repeats => repeats.reduce((sum, value) => sum + value, 0) / repeatCount
  );
  const standardDeviation = differences.map((repeats, featureIndex) =>
    Math.sqrt(
      repeats.reduce((sum, value) => sum + (value - mean[featureIndex]) ** 2, 0) / repeatCount
    )
  );
  const validity = mean.map((value, index) =>
    Number(Number.isFinite(value) && Number.isFinite(standardDeviation[index]))
  );
  return {
    baselineScore,
    mean,
    standardDeviation,
    validity,
    complete: Number(validity.every(Boolean)),
    differences
  };
}

export function getLinearReferencePredictor(
  coefficients: Float32Array,
  intercept: number
): ReferencePredictor {
  return (features, row, rowCount) =>
    coefficients.reduce(
      (prediction, coefficient, feature) =>
        coefficient === 0
          ? prediction
          : prediction + coefficient * features[feature * rowCount + row],
      intercept
    );
}

export function createImportanceFixture() {
  const features = Float32Array.of(
    0,
    1,
    3,
    2,
    7,
    6,
    4,
    5,
    6,
    3,
    4,
    1,
    9,
    12,
    15,
    18,
    9,
    -2,
    9,
    -2,
    9,
    -2,
    9,
    -2
  );
  const coefficients = Float32Array.of(7, 0, 1);
  const intercept = 3;
  const predict = getLinearReferencePredictor(coefficients, intercept);
  const targets = Float32Array.from(
    {length: 8},
    (_, row) => predict(features, row, 8) + (row % 2 ? 1 : -1)
  );
  return {
    features,
    targets,
    coefficients,
    intercept,
    predict,
    blockIds: Uint32Array.of(100, 7, 100, 7, 100, 7, 100, 7),
    featureCount: 3,
    repeatCount: 5,
    seed: [0xfedcba98, 0x89abcdef] as const
  };
}

/** Hand-derived regression cases. The permutations are [0, 1, ...] and [1, 0, ...]. */
export function getImportanceScoreRegressionCases() {
  const linear = (coefficient: number, intercept: number) => {
    const coefficients = Float32Array.of(coefficient);
    return {coefficients, intercept, predict: getLinearReferencePredictor(coefficients, intercept)};
  };
  const shape = {featureCount: 1, repeatCount: 2, seed: [17, 29] as const};
  const mse = {...shape, metric: 'mse' as const};
  const identity = linear(1, 0);
  const zero = linear(0, 0);
  const roundedClass = linear(1, 1);
  const cancellingCoefficients = Float32Array.of(1, 1, 1);
  const cancellingModel = {coefficients: cancellingCoefficients, intercept: 0};
  const largeResidual = 2 ** 64;
  return [
    ...[13, 40].map(exponent => {
      const features = Float32Array.of(0, 2 ** (exponent === 13 ? 0 : 20), 2 ** exponent);
      return {
        name: `gives exactly zero MSE increase when reordering losses up to 2^${2 * exponent}`,
        input: {
          ...mse,
          seed: [0, 0] as const,
          repeatCount: 1,
          predict: identity.predict,
          features,
          targets: new Float32Array(3)
        },
        model: identity,
        expected: {
          baselineScore: Math.fround((features[1] ** 2 + features[2] ** 2) / 3),
          mean: [0],
          standardDeviation: [0],
          validity: [1],
          complete: 1
        }
      };
    }),
    ...[
      {magnitude: 512, target: 2 ** -20},
      {magnitude: 2 ** 40, target: 1},
      {magnitude: 2 ** 60, target: 1},
      {magnitude: Math.fround(1.1 * 2 ** 60), target: 1}
    ].flatMap(({magnitude, target}) =>
      (['mse', 'mae'] as const).map(metric => {
        // The swap increases the total squared loss by 4H * target, or absolute loss by 2 * target.
        // Averaging over two rows and two repeats divides each by four.
        const statistic = metric === 'mse' ? magnitude * target : target / 2;
        return {
          name: `retains the target in ${metric.toUpperCase()} when swapping opposite predictions of magnitude ${magnitude}`,
          input: {
            ...shape,
            metric,
            predict: identity.predict,
            features: Float32Array.of(magnitude, -magnitude),
            targets: Float32Array.of(target, 0)
          },
          model: identity,
          expected: {
            baselineScore: metric === 'mse' ? Math.fround(magnitude ** 2) : magnitude,
            mean: [statistic],
            standardDeviation: [statistic],
            validity: [1],
            complete: 1
          }
        };
      })
    ),
    {
      name: 'predicts exactly one when large linear terms cancel around a unit term',
      input: {
        ...mse,
        featureCount: 3,
        repeatCount: 1,
        predict: getLinearReferencePredictor(cancellingCoefficients, 0),
        features: Float32Array.of(2 ** 24, 1, -(2 ** 24)),
        targets: Float32Array.of(1)
      },
      model: cancellingModel,
      expected: {
        baselineScore: 0,
        mean: [0, 0, 0],
        standardDeviation: [0, 0, 0],
        validity: [1, 1, 1],
        complete: 1
      }
    },
    {
      name: 'retains an ordinary MSE when one scaled square can underflow',
      input: {
        ...mse,
        predict: zero.predict,
        features: new Float32Array(4),
        targets: Float32Array.of(1, 2 ** -62, 0, 0)
      },
      model: zero,
      expected: {
        baselineScore: 0.25,
        mean: [0],
        standardDeviation: [0],
        validity: [1],
        complete: 1
      }
    },
    ...[14, 30].map(exponent => ({
      name: `preserves a paired change beside a residual of 2^${exponent}`,
      input: {
        ...mse,
        predict: identity.predict,
        features: Float32Array.of(0, 1, 0, 0),
        targets: Float32Array.of(0, 1, 2 ** exponent, 0),
        blockIds: Uint32Array.of(7, 7, 8, 9)
      },
      model: identity,
      expected: {
        baselineScore: 2 ** (2 * exponent - 2),
        mean: [0.25],
        standardDeviation: [0.25],
        validity: [1],
        complete: 1
      }
    })),
    {
      name: 'preserves a small prediction change on the same row as a large MSE residual',
      input: {
        ...mse,
        predict: identity.predict,
        features: Float32Array.of(0, 1),
        targets: Float32Array.of(2 ** 40, 0)
      },
      model: identity,
      expected: {
        baselineScore: 2 ** 79,
        mean: [-(2 ** 39)],
        standardDeviation: [2 ** 39],
        validity: [1],
        complete: 1
      }
    },
    {
      name: 'keeps representable MSE when an unscaled squared residual overflows',
      input: {
        ...mse,
        predict: zero.predict,
        features: Float32Array.of(0, 1, 2, 3),
        targets: Float32Array.of(largeResidual, 0, 0, 0)
      },
      model: zero,
      expected: {
        baselineScore: 2 ** 126,
        mean: [0],
        standardDeviation: [0],
        validity: [1],
        complete: 1
      }
    },
    {
      name: 'invalidates MSE when the final mean overflows despite individually usable contributions',
      input: {
        ...mse,
        predict: zero.predict,
        features: Float32Array.of(0, 1, 2, 3),
        targets: new Float32Array(4).fill(largeResidual)
      },
      model: zero,
      expected: {
        baselineScore: NaN,
        mean: [NaN],
        standardDeviation: [NaN],
        validity: [0],
        complete: 0
      }
    },
    {
      name: 'invalidates an overflowing permuted MSE while retaining a valid baseline',
      input: {
        ...mse,
        predict: identity.predict,
        features: Float32Array.of(largeResidual, -largeResidual),
        targets: Float32Array.of(largeResidual, -largeResidual)
      },
      model: identity,
      expected: {
        baselineScore: 0,
        mean: [NaN],
        standardDeviation: [NaN],
        validity: [0],
        complete: 0
      }
    },
    {
      name: 'validates accuracy after the one-row prediction rounds to float32',
      input: {
        ...shape,
        metric: 'accuracy' as const,
        predict: roundedClass.predict,
        features: Float32Array.of(2 ** -25),
        targets: Float32Array.of(1)
      },
      model: roundedClass,
      expected: {baselineScore: 0, mean: [0], standardDeviation: [0], validity: [1], complete: 1}
    }
  ];
}

/** Mathematically finite scores that hit the documented limits of the float32 scoring scale. */
export function getImportanceScoreLimitCases() {
  const model = {coefficients: Float32Array.of(0), intercept: 0};
  const largestFloat32 = (2 - 2 ** -23) * 2 ** 127;
  const shape = {
    featureCount: 1,
    repeatCount: 1,
    seed: [17, 29] as const,
    predict: getLinearReferencePredictor(model.coefficients, model.intercept)
  };
  return [
    {
      name: 'reports the scaled-square underflow of an otherwise normal MSE',
      model,
      input: {
        ...shape,
        metric: 'mse' as const,
        features: new Float32Array(4096),
        targets: new Float32Array(4096).fill(2 ** -62)
      },
      baselineScore: 2 ** -124
    },
    {
      name: 'reports the upper limit of the MAE scale at the seven-row float32 endpoint',
      model,
      input: {
        ...shape,
        metric: 'mae' as const,
        features: new Float32Array(7),
        targets: new Float32Array(7).fill(largestFloat32)
      },
      baselineScore: largestFloat32
    }
  ];
}
