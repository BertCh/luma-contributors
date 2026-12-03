// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Kernel = 'gaussian' | 'bisquare';

function weightsAt(
  positions: readonly number[],
  focus: number,
  bandwidth: number,
  kernel: Kernel
): number[] {
  const distances = positions.map(position => Math.abs(position - focus));
  if (kernel === 'bisquare') {
    return distances.map(distance => Math.max(0, 1 - (distance / bandwidth) ** 2) ** 2);
  }
  const logWeights = distances.map(distance => -0.5 * (distance / bandwidth) ** 2);
  const largest = Math.max(...logWeights);
  return logWeights.map(logWeight => Math.exp(logWeight - largest));
}

/** One-predictor GWR oracle via weighted means and centered covariance. */
export function predictSingleScaleOnCPU(
  positions: readonly number[],
  predictors: readonly number[],
  response: readonly number[],
  queryPosition: number,
  queryPredictor: number,
  bandwidth: number,
  kernel: Kernel
): number {
  const weights = weightsAt(positions, queryPosition, bandwidth, kernel);
  const sum = weights.reduce((total, value) => total + value, 0);
  const predictorMean =
    weights.reduce((total, value, row) => total + value * predictors[row], 0) / sum;
  const responseMean =
    weights.reduce((total, value, row) => total + value * response[row], 0) / sum;
  const covariance = weights.reduce(
    (total, value, row) =>
      total + value * (predictors[row] - predictorMean) * (response[row] - responseMean),
    0
  );
  const variance = weights.reduce(
    (total, value, row) => total + value * (predictors[row] - predictorMean) ** 2,
    0
  );
  return responseMean + ((queryPredictor - predictorMean) * covariance) / variance;
}

function smooth(
  positions: readonly number[],
  values: readonly number[],
  partialResponse: readonly number[],
  focus: number,
  bandwidth: number
): number {
  const weights = weightsAt(positions, focus, bandwidth, 'gaussian');
  const numerator = weights.reduce(
    (total, value, row) => total + value * values[row] * partialResponse[row],
    0
  );
  const denominator = weights.reduce((total, value, row) => total + value * values[row] ** 2, 0);
  return numerator / denominator;
}

/** Closed-form global OLS followed by sequential two-component Gaussian MGWR sweeps. */
export function fitMultiscaleSweepsOnCPU(
  positions: readonly number[],
  predictors: readonly number[],
  response: readonly number[],
  bandwidths: readonly [number, number],
  sweepCount = 1
) {
  const meanPredictor = predictors.reduce((sum, value) => sum + value, 0) / predictors.length;
  const slope =
    predictors.reduce((sum, value, row) => sum + (value - meanPredictor) * response[row], 0) /
    predictors.reduce((sum, value) => sum + (value - meanPredictor) ** 2, 0);
  const constant = positions.map(() => 1);
  let slopes = positions.map(() => slope);
  let interceptPartial: number[] = [];
  let predictorPartial: number[] = [];
  for (let sweep = 0; sweep < sweepCount; sweep++) {
    interceptPartial = response.map((value, row) => value - slopes[row] * predictors[row]);
    const intercepts = positions.map(position =>
      smooth(positions, constant, interceptPartial, position, bandwidths[0])
    );
    predictorPartial = response.map((value, row) => value - intercepts[row]);
    slopes = positions.map(position =>
      smooth(positions, predictors, predictorPartial, position, bandwidths[1])
    );
  }
  return {
    partialResponses: interceptPartial.flatMap((value, row) => [value, predictorPartial[row]]),
    predict: (position: number, predictor: number) =>
      smooth(positions, constant, interceptPartial, position, bandwidths[0]) +
      predictor * smooth(positions, predictors, predictorPartial, position, bandwidths[1])
  };
}

/** Dense matrix multiplication supplies an independent oracle for the GPU CSR lag. */
export function lagDesignOnCPU(
  weights: readonly (readonly number[])[],
  predictors: readonly number[],
  predictorCount: number
) {
  return weights.flatMap(neighbors =>
    Array.from({length: predictorCount}, (_, column) =>
      neighbors.reduce(
        (sum, weight, row) => sum + weight * predictors[row * predictorCount + column],
        0
      )
    )
  );
}

export function toCSR(weights: readonly (readonly number[])[]) {
  const offsets = [0];
  const neighbors: number[] = [];
  const values: number[] = [];
  for (const row of weights) {
    row.forEach((value, column) => {
      if (value !== 0) {
        neighbors.push(column);
        values.push(value);
      }
    });
    offsets.push(neighbors.length);
  }
  return {
    offsets: Uint32Array.from(offsets),
    neighbors: Uint32Array.from(neighbors),
    weights: Float32Array.from(values)
  };
}

export function createLaggedRegressionScene(directed = false) {
  const first = [-3, 1, -4, 2, 5, -2, 4, 0, -1, 3, -5, 1];
  const second = [4, -2, -5, 0, 5, 3, 1, -4, 6, -1, 2, 0];
  const rows = first.length;
  // A symmetric path with a separate island and differently weighted, nonstandardized rows.
  const weights: number[][] = first.map((_, row) =>
    first.map((_, column) =>
      Math.abs(row - column) === 1 && Math.max(row, column) < rows - 1
        ? Math.min(row, column) % 2
          ? 0.25
          : 0.5
        : 0
    )
  );
  if (directed) weights[0][1] = 1.25;
  const lag = lagDesignOnCPU(weights, first, 1);
  const predictorColumns = first.flatMap((value, row) => [value, second[row]]);
  const noise = [1, -1, -1.5, 0.5, 1.5, -0.25, 0.125, 1, -0.5, 0.25, -1, -0.125];
  const signal = first.map((value, row) => 4 + 0.75 * value - 1.5 * lag[row] + noise[row]);
  let response = signal;
  // Generate a nonzero response lag by solving (I - 0.4 W)y = signal geometrically.
  for (let iteration = 0; iteration < 24; iteration++) {
    response = lagDesignOnCPU(weights, response, 1).map((value, row) => signal[row] + 0.4 * value);
  }
  return {
    first,
    predictorColumns,
    weights,
    csr: toCSR(weights),
    response: Float32Array.from(response)
  };
}
