// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CPUDynamicSpatialPanelRegressionInput,
  DynamicPanelOptions
} from '../../../src/gpu-spatial-analysis/spatial-regression/dynamic-panel/index';
import {createDynamicPanelFixture} from './dynamic-panel-oracle';

/** Four entities, three coefficients and two usable equations per entity. */
export function createDynamicPanelCovarianceFixture(reordered = false) {
  const fixture = createDynamicPanelFixture();
  const {input, options} = fixture;
  const entityCount = 4;
  const addEntity = (values: Float32Array, levels: number[]) =>
    Float32Array.from(
      levels.flatMap((level, period) => [...values.subarray(3 * period, 3 * period + 3), level])
    );
  input.response = addEntity(input.response, [40, 42, 45, 46]);
  input.predictors = addEntity(input.predictors!, [NaN, 3, 4, 6]);
  input.weights = {
    offsets: Uint32Array.of(0, 1, 2, 2, 3),
    neighbors: Uint32Array.of(1, 2, 1, 0xffffffff),
    weights: Float32Array.of(2, 0.5, 0.25, NaN)
  };
  // Mix indicators for four disjoint supports into correlated instruments.
  // The supports are equations {0,5}, {1,6}, {2,7} and {3,4}.
  const indicators = [
    [1, 0, 0, 1],
    [0, 1, 0, -1],
    [1, 0, 1, 0],
    [0, 1, 0, 1]
  ];
  const instrumentRows = [0, 1, 2, 3, 3, 0, 1, 2].flatMap(group => indicators[group]);
  input.instruments = new Float32Array(
    options.periodCount * entityCount * options.instrumentCount
  ).fill(NaN);
  input.instruments.set(instrumentRows, 2 * entityCount * options.instrumentCount);
  if (!reordered) return fixture;

  const entityOrder = [2, 0, 3, 1];
  const reorderRows = (values: Float32Array, width: number) => {
    const reorderedValues = new Float32Array(values.length);
    for (let period = 0; period < options.periodCount; period++) {
      for (const [entity, originalEntity] of entityOrder.entries()) {
        const original = (period * entityOrder.length + originalEntity) * width;
        reorderedValues.set(
          values.subarray(original, original + width),
          (period * entityOrder.length + entity) * width
        );
      }
    }
    return reorderedValues;
  };
  input.response = reorderRows(input.response, 1);
  input.predictors = reorderRows(input.predictors!, options.predictorCount);
  input.instruments = reorderRows(input.instruments, options.instrumentCount);
  // Order is C, A, D, B. The fourth slot remains outside the CSR's retained prefix.
  input.weights = {
    offsets: Uint32Array.of(0, 0, 1, 2, 3),
    neighbors: Uint32Array.of(3, 3, 0, 0xffffffff),
    weights: Float32Array.of(2, 0.25, 0.5, NaN)
  };
  return fixture;
}

function dot(left: number[], right: number[]): number {
  return left.reduce((sum, value, column) => sum + value * right[column], 0);
}

function cross(left: number[], right: number[]): number[] {
  return [
    left[1] * right[2] - left[2] * right[1],
    left[2] * right[0] - left[0] * right[2],
    left[0] * right[1] - left[1] * right[0]
  ];
}

/** Binary64 normal-equation sandwich using explicit projected rows and a 3-by-3 adjugate. */
export function computeDynamicPanelCovarianceOracle() {
  // First differences of y are [2,-1,3,2], then [3,4,-1,3], then [-1,2,5,1].
  // The instrument span averages each two-row support.
  const dependent = [3, 4, -1, 3, -1, 2, 5, 1];
  const design = [
    [2, 8, 0],
    [-1, -0.5, 1],
    [3, 0, 2],
    [2, 1, 1],
    [3, 4, 2],
    [4, 2.5, -3],
    [-1, 0, 1],
    [3, 0.5, 2]
  ];
  const projectedDesign = [
    [3, 5.25, -1.5],
    [-1, -0.25, 1],
    [3, 0.25, 2],
    [2.5, 2.5, 1.5],
    [2.5, 2.5, 1.5],
    [3, 5.25, -1.5],
    [-1, -0.25, 1],
    [3, 0.25, 2]
  ];
  // Once the first column is projected out, the predictor has greater normalized
  // squared norm than the spatial lag. The GPU must scatter both covariance axes back.
  const columns = [0, 1, 2].map(column => projectedDesign.map(row => row[column]));
  const normal = columns.map(left => columns.map(right => dot(left, right)));
  const [first, second, third] = normal;
  const cofactorColumns = [cross(second, third), cross(third, first), cross(first, second)];
  const determinant = dot(first, cofactorColumns[0]);
  const bread = normal.map((_, row) => cofactorColumns.map(column => column[row] / determinant));
  const right = columns.map(column => dot(column, dependent));
  const coefficients = bread.map(row => dot(row, right));
  const residuals = dependent.map((value, row) => value - dot(design[row], coefficients));
  // Rows are period-major. Both usable periods contribute to each entity score.
  const scores = [0, 1, 2, 3].map(entity =>
    columns.map(
      column => column[entity] * residuals[entity] + column[entity + 4] * residuals[entity + 4]
    )
  );
  const scoreColumns = [0, 1, 2].map(column => scores.map(score => score[column]));
  const meat = scoreColumns.map(left => scoreColumns.map(right => dot(left, right)));
  const covariance = bread.flatMap(left =>
    bread.map(right =>
      dot(
        meat.map(row => dot(row, left)),
        right
      )
    )
  );
  return {coefficients, covariance};
}

/** Exact fit of y = 1 + ((d - 1) / d) WΔy, with y = d in the cancellation row. */
export function createDynamicPanelExactFitFixture(): {
  input: CPUDynamicSpatialPanelRegressionInput;
  options: DynamicPanelOptions;
  coefficients: number[];
} {
  const difference = 2 ** -26;
  const instruments = new Float32Array(3 * 4 * 4).fill(NaN);
  instruments.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 2 * 4 * 4);
  return {
    input: {
      response: Float32Array.of(-1, -1, -1, -1, 0, 0, 0, 0, difference, 1, 1, 1),
      instruments,
      weights: {
        offsets: Uint32Array.of(0, 1, 1, 1, 1),
        neighbors: Uint32Array.of(1),
        weights: Float32Array.of(difference)
      }
    },
    options: {periodCount: 3, instrumentCount: 4, predictorCount: 0},
    coefficients: [1, (difference - 1) / difference]
  };
}

/**
 * The normalized predictor pivot is 0.0104 / sqrt(1 + 0.0104^2), above the GPU's 0.01 cutoff.
 * Its first supported entity has |q_i u_i| / (2^-32 * 0.0104) about 2.4e19.
 */
export function createDynamicPanelCovarianceOverflowFixture(): {
  input: CPUDynamicSpatialPanelRegressionInput;
  options: DynamicPanelOptions;
} {
  const entityCount = 147;
  const response = new Float32Array(3 * entityCount);
  const predictors = new Float32Array(response.length);
  const instruments = new Float32Array(response.length * 3);
  const usableStart = 2 * entityCount;
  // On the first two rows the lag design and instruments are both identity.
  response[0] = -1;
  response[usableStart] = 1;
  instruments[3 * usableStart] = 1;
  instruments[3 * (usableStart + 1) + 1] = 1;

  for (let entity = 2; entity < entityCount; entity++) {
    response[entity] = -65536;
    response[entityCount + entity] = -65536;
    const row = usableStart + entity;
    response[row] = 65536;
    const projectedBasis = (entity === 2 ? 1 : 1 / 12) / Math.SQRT2;
    const orthogonalBasis = entity === 2 ? projectedBasis : -projectedBasis;
    instruments[3 * row + 2] = projectedBasis;
    predictors[row] = 2 ** -32 * (orthogonalBasis + 0.0104 * projectedBasis);
  }
  // Entity one points to entity zero, yielding spatial lag one only at entity one.
  const offsets = new Uint32Array(entityCount + 1).fill(1, 2);
  return {
    input: {
      response,
      predictors,
      instruments,
      weights: {
        offsets,
        neighbors: Uint32Array.of(0),
        weights: Float32Array.of(1)
      }
    },
    options: {periodCount: 3, instrumentCount: 3, predictorCount: 1}
  };
}
