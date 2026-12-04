// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CPUDynamicSpatialPanelRegressionInput,
  DynamicPanelOptions
} from '../../../src/gpu-spatial-analysis/spatial-regression/dynamic-panel/index';

const RESPONSE_BY_PERIOD = [
  [10, 20, 30],
  [12, 19, 33],
  [15, 23, 32],
  [14, 25, 37]
];
const PREDICTOR_BY_PERIOD = [
  [NaN, NaN, NaN],
  [5, 8, -2],
  [5, 9, 0],
  [7, 6, 1]
];
const DENSE_WEIGHTS = [
  [0, 2, 0],
  [0, 0, 0.5],
  [0, 0, 0]
];
const INSTRUMENTS_BY_EQUATION = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
  [0, 0, 0, 0],
  [0, 0, 0, 1]
];

export function createDynamicPanelFixture(periodCount = 4): {
  input: CPUDynamicSpatialPanelRegressionInput;
  options: DynamicPanelOptions;
} {
  const instrumentCount = periodCount === 4 ? 4 : 3;
  return {
    options: {periodCount, instrumentCount, predictorCount: 1},
    input: {
      response: Float32Array.from(RESPONSE_BY_PERIOD.slice(0, periodCount).flat()),
      predictors: Float32Array.from(PREDICTOR_BY_PERIOD.slice(0, periodCount).flat()),
      instruments: Float32Array.from([
        ...new Array<number>(Math.min(periodCount, 2) * 3 * instrumentCount).fill(NaN),
        ...INSTRUMENTS_BY_EQUATION.slice(0, Math.max(0, periodCount - 2) * 3).flatMap(row =>
          row.slice(0, instrumentCount)
        )
      ]),
      weights: {
        // The spare slot is poisoned and should be ignored. The third entity is an island.
        offsets: Uint32Array.of(0, 1, 2, 2),
        neighbors: Uint32Array.of(1, 2, 0xffffffff),
        weights: Float32Array.of(2, 0.5, NaN)
      }
    }
  };
}

function dot(left: number[], right: number[]) {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

function determinant(matrix: number[][]) {
  const [first, second, third] = matrix;
  return (
    first[0] * (second[1] * third[2] - second[2] * third[1]) -
    first[1] * (second[0] * third[2] - second[2] * third[0]) +
    first[2] * (second[0] * third[1] - second[1] * third[0])
  );
}

/** Independent fixture oracle. Uses a dense W, an explicit instrument basis and Cramer's rule. */
export function computeDynamicPanelFixtureOracle(periodCount: 3 | 4) {
  const differences = RESPONSE_BY_PERIOD.slice(1).map((period, previous) =>
    period.map((value, entity) => value - RESPONSE_BY_PERIOD[previous][entity])
  );
  const dependent: number[] = [];
  const design: number[][] = [];
  for (let period = 2; period < periodCount; period++) {
    for (const [entity, weights] of DENSE_WEIGHTS.entries()) {
      const currentDifference = differences[period - 1];
      dependent.push(currentDifference[entity]);
      design.push([
        differences[period - 2][entity],
        dot(weights, currentDifference),
        PREDICTOR_BY_PERIOD[period][entity] - PREDICTOR_BY_PERIOD[period - 1][entity]
      ]);
    }
  }

  // The fixture's columns have disjoint supports and are already orthogonal. Only the fourth
  // column needs normalization: it averages two t=3 rows and discards the middle t=3 row.
  const instrumentCount = periodCount === 3 ? 3 : 4;
  const basis = Array.from({length: instrumentCount}, (_, column) => {
    const values = INSTRUMENTS_BY_EQUATION.slice(0, design.length).map(row => row[column]);
    const scale = Math.sqrt(dot(values, values));
    return values.map(value => value / scale);
  });
  const projectedDesign = [0, 1, 2].map(column =>
    basis.map(instrument =>
      dot(
        instrument,
        design.map(row => row[column])
      )
    )
  );
  const projectedResponse = basis.map(instrument => dot(instrument, dependent));
  const normal = projectedDesign.map(left => projectedDesign.map(right => dot(left, right)));
  const right = projectedDesign.map(column => dot(column, projectedResponse));
  return {
    design,
    dependent,
    normal,
    right,
    coefficients: right.map(
      (_, column) =>
        determinant(
          normal.map((row, index) =>
            row.map((value, entry) => (entry === column ? right[index] : value))
          )
        ) / determinant(normal)
    )
  };
}

export function makeDuplicateDynamicPanelInstruments(instruments: Float32Array) {
  const duplicate = instruments.slice();
  for (let row = 0; row < duplicate.length; row += 4) duplicate[row + 3] = duplicate[row];
  return duplicate;
}

export function makeUnidentifiedDynamicPanelInstruments() {
  // Four independent columns, all orthogonal to WΔy = [8, -0.5, 0, 4, 2.5, 0].
  return Float32Array.of(
    ...new Array<number>(24).fill(NaN),
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    5,
    1,
    0,
    0,
    0,
    0,
    0,
    -2,
    0,
    0,
    0,
    0,
    1,
    0,
    1,
    0,
    0
  );
}

export function makeCorrelatedDynamicPanelInstruments(instruments: Float32Array) {
  const correlated = instruments.slice();
  for (let row = 0; row < correlated.length; row += 4) {
    correlated[row + 3] += correlated[row];
  }
  return correlated;
}

/** Exact rank-two columns [1,0,0], [cosine,sine,0], [0,1,0]. */
export function createPanelRankCounterexample(where: 'design' | 'instruments') {
  const fixture = createDynamicPanelFixture(3);
  const cosine = 1 - 2 ** -14;
  const sine = Math.fround(0.0110474);
  if (where === 'design') {
    fixture.input.response = Float32Array.of(0, 0, 0, 1, 0, 0, 1, 0, 1);
    fixture.input.predictors = Float32Array.of(0, 0, 0, 0, 0, 0, 0, 1, 0);
    fixture.input.weights = {
      offsets: Uint32Array.of(0, 1, 2, 2),
      neighbors: Uint32Array.of(2, 2),
      weights: Float32Array.of(cosine, sine)
    };
  } else {
    fixture.input.instruments.set([1, cosine, 0, 0, sine, 1, 0, 0, 0], 18);
  }
  return fixture;
}

export function createAllIslandDynamicPanelFixture(padded: boolean) {
  const fixture = createDynamicPanelFixture(3);
  fixture.input.weights = {
    offsets: Uint32Array.of(0, 0, 0, 0),
    neighbors: padded ? Uint32Array.of(0xffffffff) : new Uint32Array(0),
    weights: padded ? Float32Array.of(NaN) : new Float32Array(0)
  };
  return fixture;
}

export const DYNAMIC_PANEL_OPERATION_NAMES = {
  response: 'response',
  predictors: 'predictors',
  instruments: 'instruments',
  weights: {
    offsets: 'offsets',
    neighbors: 'neighbors',
    weights: 'weights',
    status: {complete: 'complete'}
  },
  output: {
    coefficients: 'coefficients',
    rowCount: 'rowCount',
    status: {code: 'code', validity: 'validity'}
  }
};
