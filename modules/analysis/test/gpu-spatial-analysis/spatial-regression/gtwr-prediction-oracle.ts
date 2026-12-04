// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';

export type GTWRPredictionCase = {
  bandwidth: number;
  timeScale: number;
  kernel?: 'bisquare' | 'gaussian';
  adaptive?: boolean;
  gaussianCutoff?: number;
};

export function makeGTWRPredictionScene() {
  const temporalContext: GPUTemporalContext = {
    unit: 'second',
    epoch: 1700000000n,
    encoding: 'float32-relative',
    axis: {kind: 'irregular'}
  };
  return {
    temporalContext,
    predictorCount: 1,
    positions: new Float32Array(18),
    times: Float32Array.of(0, 0, 4, 4, 8, 8, NaN, Infinity, 0),
    predictors: Float32Array.of(0, 2, 0, 2, 1, 1, 1, 1, 1),
    response: Float32Array.of(1, 5, 10, 12, 18, 20, 10000, -4000, 3000),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 0),
    queryPositions: Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1.5, 2, 0, 0),
    queryTimes: Float32Array.of(0, 4, 2, 8, NaN, Infinity, 2, 1),
    queryPredictors: new Float32Array(8).fill(3)
  };
}

export type GTWRPredictionScene = ReturnType<typeof makeGTWRPredictionScene>;

function makeCoincidentScene(
  predictorCount: number,
  predictors: Float32Array<ArrayBuffer>,
  response: Float32Array<ArrayBuffer>,
  queryPredictors: Float32Array<ArrayBuffer>
): GTWRPredictionScene {
  const rowCount = response.length;
  const queryCount = queryPredictors.length / predictorCount;
  return {
    temporalContext: makeGTWRPredictionScene().temporalContext,
    predictorCount,
    positions: new Float32Array(2 * rowCount),
    times: new Float32Array(rowCount),
    predictors,
    response,
    mask: new Uint32Array(rowCount).fill(1),
    queryPositions: new Float32Array(2 * queryCount),
    queryTimes: new Float32Array(queryCount),
    queryPredictors
  };
}

export function makeGTWRPredictionReviewCases() {
  const gaussian = {bandwidth: 1, timeScale: 1} as const;
  const bisquare = {bandwidth: 2, timeScale: 1, kernel: 'bisquare'} as const;
  const remote = makeCoincidentScene(
    1,
    Float32Array.of(0, 1),
    Float32Array.of(1, 3),
    Float32Array.of(2)
  );
  remote.queryTimes[0] = 40;
  const deficient = makeCoincidentScene(
    2,
    Float32Array.from({length: 8000}, (_, index) => [-1, -259, 1, 259][index % 4]),
    new Float32Array(4000),
    Float32Array.of(0, 1)
  );
  const largeResponse = makeCoincidentScene(
    1,
    Float32Array.of(0, 0, 1, 1),
    Float32Array.of(33554432, 33554432, 1, 1),
    Float32Array.of(1)
  );
  const remoteLeverage = makeCoincidentScene(
    1,
    Float32Array.of(2 ** 60, 0, 1),
    Float32Array.of(0, 0, 1),
    Float32Array.of(2)
  );
  remoteLeverage.times[0] = 18;
  const separateDesigns = makeCoincidentScene(
    2,
    Float32Array.of(0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1),
    Float32Array.of(1, 3, 4, 10, 9, 14),
    Float32Array.of(2, 3, 4, -1)
  );
  separateDesigns.positions.set([0, 0, 0, 1, 1, 0, 10, 0, 10, 1, 11, 0]);
  separateDesigns.queryPositions.set([0, 0, 10, 0]);
  const neighborLimit = makeCoincidentScene(
    1,
    Float32Array.from({length: 129}, (_, row) => row % 2),
    Float32Array.from({length: 129}, (_, row) => 1 + 2 * (row % 2)),
    Float32Array.of(2)
  );
  neighborLimit.queryTimes[0] = 1;
  return [
    {name: 'remote Gaussian equal weights', scene: remote, settings: gaussian, expected: [5]},
    {
      name: 'remote Gaussian outside explicit cutoff',
      scene: remote,
      settings: {...gaussian, gaussianCutoff: 3},
      expected: [NaN]
    },
    {name: '4000 collinear predictor pairs', scene: deficient, settings: gaussian, expected: [NaN]},
    {
      name: 'small response after large values',
      scene: largeResponse,
      settings: gaussian,
      expected: [1]
    },
    {
      name: 'small response before large values',
      scene: {
        ...largeResponse,
        predictors: largeResponse.predictors.slice().reverse(),
        response: largeResponse.response.slice().reverse()
      },
      settings: gaussian,
      expected: [1]
    },
    {
      name: 'negligible remote predictor first',
      scene: remoteLeverage,
      settings: gaussian,
      expected: [2]
    },
    {
      name: 'negligible remote predictor last',
      scene: {
        ...remoteLeverage,
        times: remoteLeverage.times.slice().reverse(),
        predictors: remoteLeverage.predictors.slice().reverse(),
        response: remoteLeverage.response.slice().reverse()
      },
      settings: gaussian,
      expected: [2]
    },
    {
      name: 'distinct positions and two-predictor query designs',
      scene: separateDesigns,
      settings: bisquare,
      // The two local planes are 1 + 2x + 3z and 10 - x + 4z.
      expected: [14, 2]
    },
    {
      name: '128 neighbors among 129 eligible rows',
      scene: neighborLimit,
      settings: {...gaussian, bandwidth: 128, adaptive: true},
      expected: [5]
    },
    {
      name: '129 neighbors among 129 eligible rows',
      scene: neighborLimit,
      settings: {...gaussian, bandwidth: 129, adaptive: true},
      expected: [NaN]
    }
  ];
}

export function makeGTWRIneligibleNeighborsScene() {
  const scene = makeCoincidentScene(
    1,
    Float32Array.of(0, 1, 0, 1, 1, NaN, 1),
    Float32Array.of(1, 3, 11, 13, NaN, 3000, -4000),
    Float32Array.of(2)
  );
  scene.times.set([1, 1, 2, 4, 0, 0, 0]);
  scene.positions[12] = NaN;
  return scene;
}

export const GTWR_PREDICTION_CASES = {
  fixedBisquare: {bandwidth: 3, timeScale: 1, kernel: 'bisquare'},
  bisquareWithCutoff: {bandwidth: 3, timeScale: 1, kernel: 'bisquare', gaussianCutoff: 0.1},
  fixedGaussian: {bandwidth: 3, timeScale: 0.25},
  truncatedGaussian: {bandwidth: 3, timeScale: 1, gaussianCutoff: 1},
  spatialOnly: {bandwidth: 3, timeScale: 0, kernel: 'bisquare'},
  adaptive: {bandwidth: 5, timeScale: 1, kernel: 'bisquare', adaptive: true},
  adaptiveTies: {bandwidth: 1, timeScale: 1, kernel: 'bisquare', adaptive: true},
  fractionalCount: {bandwidth: 4.5, timeScale: 1, adaptive: true},
  insufficientCount: {bandwidth: 7, timeScale: 1, adaptive: true},
  invalidTimeScale: {bandwidth: 3, timeScale: -1},
  invalidBandwidth: {bandwidth: Infinity, timeScale: 1}
} as const satisfies Record<string, GTWRPredictionCase>;

/** Solve [1, predictor] weighted least squares independently with Cramer's rule. */
export function predictGTWROnCPU(
  scene: GTWRPredictionScene,
  settings: GTWRPredictionCase
): number[] {
  if (scene.predictorCount !== 1) throw new Error('The closed-form oracle requires one predictor');
  return Array.from(scene.queryTimes, (queryTime, query) => {
    const {adaptive, kernel, gaussianCutoff} = settings;
    const timeScale = Math.fround(settings.timeScale);
    let bandwidth = Math.fround(settings.bandwidth);
    if (
      !Number.isFinite(queryTime) ||
      !Number.isFinite(scene.queryPositions[2 * query]) ||
      !Number.isFinite(scene.queryPositions[2 * query + 1]) ||
      !Number.isFinite(scene.queryPredictors[query]) ||
      !Number.isFinite(timeScale) ||
      timeScale < 0 ||
      !Number.isFinite(bandwidth) ||
      bandwidth <= 0
    )
      return NaN;

    const neighbors = Array.from(scene.times)
      .flatMap((time, row) => {
        if (
          !scene.mask[row] ||
          !Number.isFinite(time) ||
          !Number.isFinite(scene.positions[2 * row]) ||
          !Number.isFinite(scene.positions[2 * row + 1]) ||
          !Number.isFinite(scene.predictors[row]) ||
          !Number.isFinite(scene.response[row])
        )
          return [];
        const deltaX = scene.positions[2 * row] - scene.queryPositions[2 * query];
        const deltaY = scene.positions[2 * row + 1] - scene.queryPositions[2 * query + 1];
        const distanceSquared = deltaX ** 2 + deltaY ** 2 + timeScale * (time - queryTime) ** 2;
        return [{distanceSquared, predictor: scene.predictors[row], response: scene.response[row]}];
      })
      .sort((first, second) => first.distanceSquared - second.distanceSquared);
    if (!neighbors.length) return NaN;
    if (adaptive) {
      if (!Number.isInteger(bandwidth) || bandwidth > 128 || bandwidth > neighbors.length) {
        return NaN;
      }
      bandwidth = 1.0000001 * Math.sqrt(neighbors[bandwidth - 1].distanceSquared);
      if (bandwidth === 0) return NaN;
    }

    let weightSum = 0;
    let predictorSum = 0;
    let predictorSquaredSum = 0;
    let responseSum = 0;
    let productSum = 0;
    const nearestSquared = neighbors[0].distanceSquared;
    for (const {distanceSquared, predictor, response} of neighbors) {
      const ratioSquared = distanceSquared / bandwidth ** 2;
      const weight =
        kernel === 'bisquare'
          ? ratioSquared < 1
            ? (1 - ratioSquared) ** 2
            : 0
          : gaussianCutoff !== undefined && Math.sqrt(distanceSquared) > gaussianCutoff * bandwidth
            ? 0
            : Math.exp((nearestSquared - distanceSquared) / (2 * bandwidth ** 2));
      weightSum += weight;
      predictorSum += weight * predictor;
      predictorSquaredSum += weight * predictor ** 2;
      responseSum += weight * response;
      productSum += weight * predictor * response;
    }
    const determinant = weightSum * predictorSquaredSum - predictorSum ** 2;
    if (determinant <= Number.EPSILON * weightSum * predictorSquaredSum) return NaN;
    const intercept = (predictorSquaredSum * responseSum - predictorSum * productSum) / determinant;
    const slope = (weightSum * productSum - predictorSum * responseSum) / determinant;
    return intercept + slope * scene.queryPredictors[query];
  });
}
