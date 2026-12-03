// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type InteractionCell = {
  flow: number;
  covariates: readonly number[];
  offset?: number;
  state?: number;
};

// At mu = [2, 4, 6, 12] and dispersion = 0.5 the four score residuals
// (y - mu) / (1 + 0.5 * mu) are [1, -1, -1, 1] and annihilate all three design columns.
export const INTERACTION_CELLS: readonly InteractionCell[] = [
  {flow: 4, covariates: [0, 0]},
  {flow: 1, covariates: [1, 0]},
  {flow: 2, covariates: [0, 1]},
  {flow: 19, covariates: [1, 1]}
];

export const INTERACTION_OFFSETS: readonly InteractionCell[] = [
  {flow: 8, covariates: [0, 0], offset: Math.log(2)},
  {flow: 4, covariates: [1, 0]},
  {flow: 6, covariates: [0, 1]},
  {flow: 24, covariates: [1, 1], offset: Math.log(2)},
  // This observed zero stays in the likelihood. Combined with the first row its mean is 4.
  {flow: 0, covariates: [0, 0], offset: Math.log(2)}
];

/** Float64 test oracle with observed-Hessian Newton steps and a likelihood line search. */
export function fitInteractionGLMOnCPU(cells: readonly InteractionCell[], dispersion = 0) {
  const observed = cells.filter(cell => (cell.state ?? 1) === 1);
  const coefficientCount = observed[0].covariates.length + 1;
  const design = observed.map(cell => [1, ...cell.covariates]);
  const evaluate = (coefficients: number[]) => {
    const gradient = Array<number>(coefficientCount).fill(0);
    const curvature = zeros(coefficientCount);
    const information = zeros(coefficientCount);
    let likelihood = 0;
    observed.forEach(({flow, offset = 0}, row) => {
      const features = design[row];
      const logMean = features.reduce(
        (sum, feature, column) => sum + feature * coefficients[column],
        offset
      );
      const mean = Math.exp(logMean);
      const denominator = 1 + dispersion * mean;
      likelihood +=
        flow * logMean -
        (dispersion === 0 ? mean : (flow + 1 / dispersion) * Math.log1p(dispersion * mean));
      const residual = (flow - mean) / denominator;
      const expected = mean / denominator;
      const observedCurvature = (mean * (1 + dispersion * flow)) / denominator ** 2;
      features.forEach((feature, first) => {
        gradient[first] += feature * residual;
        features.forEach((other, second) => {
          curvature[first][second] += observedCurvature * feature * other;
          information[first][second] += expected * feature * other;
        });
      });
    });
    return {gradient, curvature, information, likelihood};
  };

  let coefficients = Array<number>(coefficientCount).fill(0);
  for (let iteration = 0; iteration < 100; iteration++) {
    const {gradient, curvature, information, likelihood} = evaluate(coefficients);
    const direction = solveByElimination(curvature, gradient);
    if (Math.max(...direction.map(Math.abs)) < 1e-8) {
      const predictions = cells.map(cell => {
        if (cell.state === 0) return 0;
        if (cell.state === 2) return NaN;
        return Math.exp(
          cell.covariates.reduce(
            (sum, value, column) => sum + value * coefficients[column + 1],
            coefficients[0] + (cell.offset ?? 0)
          )
        );
      });
      const standardErrors = coefficients.map((_, column) => {
        const unit = coefficients.map((_, row) => Number(row === column));
        return Math.sqrt(solveByElimination(information, unit)[column]);
      });
      return {coefficients, predictions, standardErrors};
    }
    let step = 1;
    let accepted = false;
    while (step >= 2 ** -30) {
      const trial = coefficients.map((value, column) => value + step * direction[column]);
      if (evaluate(trial).likelihood >= likelihood - 1e-12 * Math.max(1, Math.abs(likelihood))) {
        coefficients = trial;
        accepted = true;
        break;
      }
      step /= 2;
    }
    if (!accepted) throw new Error('The interaction reference line search failed');
  }
  throw new Error('The interaction reference failed to converge');
}

function zeros(size: number): number[][] {
  return Array.from({length: size}, () => Array<number>(size).fill(0));
}

function solveByElimination(matrix: number[][], response: number[]): number[] {
  const size = response.length;
  const augmented = matrix.map((row, index) => [...row, response[index]]);
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const diagonal = augmented[column][column];
    if (diagonal === 0 || !Number.isFinite(diagonal)) throw new Error('Singular reference fit');
    for (let entry = column; entry <= size; entry++) augmented[column][entry] /= diagonal;
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiple = augmented[row][column];
      for (let entry = column; entry <= size; entry++) {
        augmented[row][entry] -= multiple * augmented[column][entry];
      }
    }
  }
  return augmented.map(row => row[size]);
}
