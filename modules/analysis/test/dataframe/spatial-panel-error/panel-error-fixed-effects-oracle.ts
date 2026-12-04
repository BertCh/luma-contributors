// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const ENTITY_COUNT = 6;
export const PERIOD_COUNT = 11;
export const PREDICTOR_COUNT = 2;
export const ENTITY_CLUSTER_IDS = Uint32Array.of(1, 1, 1, 4, 4, 0);
export const TIME_CLUSTER_IDS = Uint32Array.of(0, 0, 0, 8, 8, 8, 8, 1, 1, 1, 5);
export const ENTITY_PERMUTATION = [4, 0, 5, 2, 1, 3];
export const IDENTITY_ENTITY_COUNT = 4;

function makeIdentityWeightPanel(
  periodPredictors: readonly number[],
  slope: number,
  residualAt: (period: number, entity: number) => number
) {
  const periodCount = periodPredictors.length;
  const predictors = new Float32Array(IDENTITY_ENTITY_COUNT * periodCount);
  const response = new Float32Array(predictors.length);
  periodPredictors.forEach((predictor, period) => {
    for (let entity = 0; entity < IDENTITY_ENTITY_COUNT; entity++) {
      const row = period * IDENTITY_ENTITY_COUNT + entity;
      predictors[row] = predictor;
      response[row] = slope * predictor + residualAt(period, entity);
    }
  });
  return {
    periodCount,
    predictors,
    response,
    eigenvalues: new Float32Array(IDENTITY_ENTITY_COUNT).fill(1),
    weights: {
      offsets: Uint32Array.from({length: IDENTITY_ENTITY_COUNT + 1}, (_, index) => index),
      neighbors: Uint32Array.from({length: IDENTITY_ENTITY_COUNT}, (_, index) => index),
      weights: new Float32Array(IDENTITY_ENTITY_COUNT).fill(1)
    }
  };
}

/** Exact slope is 2^23 + 1/4. Float32 publication rounds it to 2^23. */
export function makeRoundedSlopePanel() {
  const step = 2 ** -23;
  const periods = [step, -step, step, -step];
  return makeIdentityWeightPanel(periods, 2 ** 23, (period, entity) =>
    entity === 3 ? periods[period] : 0
  );
}

/** Unit fit with four signed predictor rows per entity, including the first row of score tile 2. */
export function makeLastScoreTilePanel() {
  const periods = Array.from({length: 65}, (_, period) =>
    period === 0 || period === 63 ? -1 : period === 1 || period === 64 ? 1 : 0
  );
  const lastPairWeights = [0, -2, -1, -1];
  return makeIdentityWeightPanel(
    periods,
    2,
    (period, entity) => periods[period] * (period < 63 ? 1 : lastPairWeights[entity])
  );
}

export function makePanelFixture(permutation = [0, 1, 2, 3, 4, 5]) {
  const spatialWeights = permutation.map(entity =>
    permutation.map(neighbor =>
      neighbor === (entity + 1) % ENTITY_COUNT
        ? (3 + entity) / 8
        : neighbor === (entity + ENTITY_COUNT - 1) % ENTITY_COUNT
          ? (2 + (entity % 3)) / 16
          : 0
    )
  );
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  for (const row of spatialWeights) {
    row.forEach((weight, neighbor) => {
      if (weight !== 0) {
        neighbors.push(neighbor);
        weights.push(weight);
      }
    });
    offsets.push(neighbors.length);
  }
  const predictors: number[] = [];
  const response: number[] = [];
  for (let period = 0; period < PERIOD_COUNT; period++) {
    for (const entity of permutation) {
      const first = ((5 * entity + 3 * period + entity * period) % 13) - 6;
      const second = ((4 * entity + 7 * period + 2 * entity * period) % 17) - 8;
      const amplitude = ((3 * period) % 7) - 3;
      const spatialPattern = [2, 2, 1, -1, -2, -1][entity];
      const noise = ((((3 * period + 5 * entity) % 11) - 5) * (entity + 2)) / 16;
      predictors.push(first, second);
      response.push(
        2 * entity -
          0.5 * period +
          1.25 * first -
          0.75 * second +
          amplitude * spatialPattern +
          noise
      );
    }
  }
  return {
    spatialWeights,
    clusterIds: Uint32Array.from(permutation, entity => ENTITY_CLUSTER_IDS[entity]),
    predictors: Float32Array.from(predictors),
    response: Float32Array.from(response),
    weights: {
      offsets: Uint32Array.from(offsets),
      neighbors: Uint32Array.from(neighbors),
      weights: Float32Array.from(weights)
    }
  };
}

type PanelFixture = ReturnType<typeof makePanelFixture>;

function transpose(matrix: number[][]): number[][] {
  return matrix[0].map((_, column) => matrix.map(row => row[column]));
}

function dot(left: readonly number[], right: readonly number[]): number {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

function multiply(left: number[][], right: number[][]): number[][] {
  const columns = transpose(right);
  return left.map(row => columns.map(column => dot(row, column)));
}

// Small independent Gauss-Jordan inverse with partial pivoting. This is used only on fixtures.
function inverse(matrix: number[][]): number[][] {
  const width = matrix.length;
  const augmented = matrix.map((row, index) => [
    ...row,
    ...Array.from({length: width}, (_, column) => Number(column === index))
  ]);
  for (let pivot = 0; pivot < width; pivot++) {
    let largest = pivot;
    for (let row = pivot + 1; row < width; row++)
      if (Math.abs(augmented[row][pivot]) > Math.abs(augmented[largest][pivot])) largest = row;
    [augmented[pivot], augmented[largest]] = [augmented[largest], augmented[pivot]];
    const divisor = augmented[pivot][pivot];
    if (Math.abs(divisor) < 1e-12) throw new Error('Singular oracle fixture');
    augmented[pivot] = augmented[pivot].map(value => value / divisor);
    for (let row = 0; row < width; row++) {
      if (row === pivot) continue;
      const multiple = augmented[row][pivot];
      augmented[row] = augmented[row].map(
        (value, column) => value - multiple * augmented[pivot][column]
      );
    }
  }
  return augmented.map(row => row.slice(width));
}

function regress(design: number[][], response: number[]) {
  const designTranspose = transpose(design);
  const bread = inverse(multiply(designTranspose, design));
  const right = designTranspose.map(column => dot(column, response));
  const coefficients = bread.map(row => dot(row, right));
  const fitted = design.map(row => dot(row, coefficients));
  return {bread, fitted, residuals: response.map((value, index) => value - fitted[index])};
}

export function oracleSandwich(design: number[][], response: number[], labels: number[]) {
  const {bread, residuals} = regress(design, response);
  const width = design[0].length;
  const meat = Array.from({length: width}, () => new Array<number>(width).fill(0));
  for (const label of new Set(labels)) {
    const score = transpose(design).map(column =>
      column.reduce(
        (sum, value, row) => sum + (labels[row] === label ? value * residuals[row] : 0),
        0
      )
    );
    for (let first = 0; first < width; first++)
      for (let second = 0; second < width; second++)
        meat[first][second] += score[first] * score[second];
  }
  return multiply(multiply(bread, meat), transpose(bread));
}

/** The filtered Gram is representable in float32; its two slope inverse rows overflow. */
export function makeExtremeScalePanel(innovationScale = 2 ** -10) {
  const entityCount = 4;
  const periodCount = 4;
  const predictorScale = 2 ** -62;
  const contrastScale = 0.01;
  const alternating = [1, -1, 1, -1];
  const contrast = [1, 1, -1, -1];
  const rowCount = entityCount * periodCount;
  const predictors = new Float32Array(rowCount * 2);
  const singularPredictors = new Float32Array(predictors.length);
  const dependentPredictors = new Float32Array(rowCount * 3);
  const profileResiduals = new Float32Array(rowCount);
  for (let period = 0; period < periodCount; period++) {
    const alternatingSign = alternating[period];
    const contrastSign = contrast[period];
    for (let entity = 0; entity < entityCount; entity++) {
      const row = period * entityCount + entity;
      const first = predictorScale * alternatingSign;
      predictors[2 * row] = first;
      predictors[2 * row + 1] =
        2 * predictorScale * (alternatingSign + contrastScale * contrastSign);
      singularPredictors[2 * row] = first;
      singularPredictors[2 * row + 1] = first;
      const dependentScale = 2 ** -60;
      dependentPredictors[3 * row] = dependentScale * alternatingSign;
      dependentPredictors[3 * row + 1] = dependentScale * contrastSign;
      dependentPredictors[3 * row + 2] = dependentScale * (alternatingSign + contrastSign);
      // The added period term sums to zero against both design columns within each entity,
      // but gives time clusters nonzero scores distinct from the entity scores.
      profileResiduals[row] =
        innovationScale * (contrastSign * alternating[entity] + 2 * alternatingSign * contrastSign);
    }
  }
  return {
    entityCount,
    periodCount,
    predictorScale,
    innovationScale,
    predictors,
    ordinaryPredictors: predictors.map(value => value / predictorScale),
    singularPredictors,
    dependentPredictors,
    profileResiduals
  };
}

export function oracleExtremeScalePanelCovariance(
  fixture: ReturnType<typeof makeExtremeScalePanel>,
  axis: 'entity' | 'time'
): number[] {
  const {predictors, profileResiduals, predictorScale, entityCount} = fixture;
  const predictorCount = predictors.length / profileResiduals.length;
  // Change slope units by an exact power of two so the oracle's absolute pivot check is
  // meaningful. The resulting covariance is in normalized slope units until rescaled below.
  const design = Array.from(profileResiduals, (_, row) => [
    1,
    ...Array.from(
      {length: predictorCount},
      (_, column) => predictors[row * predictorCount + column] / predictorScale
    )
  ]);
  const labels = Array.from(profileResiduals, (_, row) =>
    axis === 'entity' ? row % entityCount : Math.floor(row / entityCount)
  );
  return oracleSandwich(design, Array.from(profileResiduals), labels)
    .slice(1)
    .flatMap(row => row.slice(1).map(value => value / predictorScale ** 2));
}

function lag(weights: number[][], values: number[]): number[] {
  return values.map((_, row) => {
    const entity = row % ENTITY_COUNT;
    const start = row - entity;
    return dot(weights[entity], values.slice(start, start + ENTITY_COUNT));
  });
}

function panelDesign(fixture: PanelFixture): number[][] {
  return Array.from(fixture.response, (_, row) => [
    1,
    ...fixture.predictors.subarray(row * PREDICTOR_COUNT, (row + 1) * PREDICTOR_COUNT)
  ]);
}

export function oraclePanelCovariance(
  fixture: PanelFixture,
  effects: 'unit' | 'time' | 'twoWay',
  lambda: number,
  axis: 'entity' | 'time',
  clusterIds?: Uint32Array
): number[] {
  const design = panelDesign(fixture);
  const response = Array.from(fixture.response);
  // Time effects are explicit period dummies. Subtracting period means before filtering changes
  // the intercept and dummy coefficients but leaves their span and the slope coordinates intact.
  if (effects !== 'time') {
    for (let entity = 0; entity < ENTITY_COUNT; entity++) {
      const indices = Array.from(
        {length: PERIOD_COUNT},
        (_, period) => period * ENTITY_COUNT + entity
      );
      const responseMean = indices.reduce((total, row) => total + response[row], 0) / PERIOD_COUNT;
      const means = design[0]
        .slice(1)
        .map(
          (_, column) =>
            indices.reduce((total, row) => total + design[row][column + 1], 0) / PERIOD_COUNT
        );
      for (const row of indices) {
        response[row] -= responseMean;
        means.forEach((mean, column) => {
          design[row][column + 1] -= mean;
        });
      }
    }
  }
  if (effects !== 'unit') {
    design.forEach((row, index) => {
      const period = Math.floor(index / ENTITY_COUNT);
      for (let other = 0; other < PERIOD_COUNT - 1; other++) row.push(Number(period === other));
    });
  }
  const filterColumn = (column: number[]) => {
    const lagged = lag(fixture.spatialWeights, column);
    return column.map((value, row) => value - lambda * lagged[row]);
  };
  const labels = response.map((_, row) => {
    const index = axis === 'entity' ? row % ENTITY_COUNT : Math.floor(row / ENTITY_COUNT);
    return clusterIds?.[index] ?? index;
  });
  const sandwich = oracleSandwich(
    transpose(transpose(design).map(filterColumn)),
    filterColumn(response),
    labels
  );
  return sandwich.slice(1, 1 + PREDICTOR_COUNT).flatMap(row => row.slice(1, 1 + PREDICTOR_COUNT));
}

export function oraclePanelDiagnostics(fixture: PanelFixture): number[] {
  const design = panelDesign(fixture);
  const {fitted, residuals} = regress(design, Array.from(fixture.response));
  const laggedFit = lag(fixture.spatialWeights, fitted);
  const projected = regress(design, laggedFit).residuals;
  const variance = dot(residuals, residuals) / (residuals.length - design[0].length);
  const denseWeights = fixture.spatialWeights;
  const panelTrace =
    PERIOD_COUNT *
    denseWeights.reduce(
      (total, row, entity) =>
        total +
        row.reduce(
          (sum, value, neighbor) => sum + value ** 2 + value * denseWeights[neighbor][entity],
          0
        ),
      0
    );
  const errorScore = dot(residuals, lag(fixture.spatialWeights, residuals)) / variance;
  const lagScore =
    dot(residuals, lag(fixture.spatialWeights, Array.from(fixture.response))) / variance;
  const totalInformation = dot(projected, projected) / variance + panelTrace;
  return [
    errorScore ** 2 / panelTrace,
    (lagScore - errorScore) ** 2 / (totalInformation - panelTrace),
    (errorScore - (panelTrace / totalInformation) * lagScore) ** 2 /
      (panelTrace - panelTrace ** 2 / totalInformation)
  ];
}

/** Chi-square(1) survival is twice the standard normal upper tail at sqrt(statistic). */
export function oracleChiSquareOneSurvival(statistic: number): number {
  const lower = Math.sqrt(statistic);
  const upper = 12;
  if (lower >= upper) return 0;
  const intervals = 2048;
  const step = (upper - lower) / intervals;
  const densityWithoutScale = (value: number) => Math.exp(-0.5 * value ** 2);
  let sum = densityWithoutScale(lower) + densityWithoutScale(upper);
  for (let index = 1; index < intervals; index++) {
    const multiplier = index % 2 === 0 ? 2 : 4;
    sum += multiplier * densityWithoutScale(lower + index * step);
  }
  return (sum * step * Math.sqrt(2 / Math.PI)) / 3;
}
