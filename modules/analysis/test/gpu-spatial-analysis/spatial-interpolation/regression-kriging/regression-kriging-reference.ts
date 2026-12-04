// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import fixture from './regression-kriging-gstat-fixture.json';

export type Point = readonly [number, number];
export type Sample = {position: Point; predictor: number; response: number; keep?: boolean};
export type Query = {position: Point; predictor: number};
export type SphericalModel = {nugget: number; sill: number; range: number};

/** Binary64 reference for one covariate, positive covariance and two conditioning samples. */
export function predictRegressionKrigingReference(
  samples: readonly Sample[],
  queries: readonly Query[],
  model: SphericalModel
) {
  const usable = samples.filter(
    ({position, predictor, response, keep}) =>
      keep !== false &&
      position.every(Number.isFinite) &&
      Number.isFinite(predictor) &&
      Number.isFinite(response)
  );
  const predictorMean = usable.reduce((sum, sample) => sum + sample.predictor, 0) / usable.length;
  const responseMean = usable.reduce((sum, sample) => sum + sample.response, 0) / usable.length;
  const crossProduct = usable.reduce(
    (sum, {predictor, response}) => sum + (predictor - predictorMean) * (response - responseMean),
    0
  );
  const squareSum = usable.reduce((sum, {predictor}) => sum + (predictor - predictorMean) ** 2, 0);
  const slope = crossProduct / squareSum;
  const intercept = responseMean - slope * predictorMean;
  const distance = (first: Point, second: Point) =>
    Math.hypot(first[0] - second[0], first[1] - second[1]);
  const covariance = (lag: number) => {
    if (lag === 0) return model.sill + model.nugget;
    if (lag >= model.range) return 0;
    const ratio = lag / model.range;
    return model.sill * (1 - ratio) ** 2 * (1 + ratio / 2);
  };
  const marginal = covariance(0);
  return queries.map(({position, predictor}) => {
    if (!position.every(Number.isFinite) || !Number.isFinite(predictor)) {
      return {prediction: NaN, variance: NaN};
    }
    const trend = intercept + predictor * slope;
    const [first, second] = usable
      .map(sample => ({
        ...sample,
        distance: distance(position, sample.position),
        residual: sample.response - (intercept + sample.predictor * slope)
      }))
      .sort((left, right) => left.distance - right.distance);
    const cross = covariance(distance(first.position, second.position));
    const firstCovariance = covariance(first.distance);
    const secondCovariance = covariance(second.distance);
    // Invert the two-by-two covariance by its determinant, independent of the GPU LU.
    const determinant = marginal ** 2 - cross ** 2;
    const firstWeight = (marginal * firstCovariance - cross * secondCovariance) / determinant;
    const secondWeight = (marginal * secondCovariance - cross * firstCovariance) / determinant;
    return {
      prediction: trend + firstWeight * first.residual + secondWeight * second.residual,
      variance: Math.max(
        0,
        marginal - firstWeight * firstCovariance - secondWeight * secondCovariance
      )
    };
  });
}

export const RAMP_SAMPLES: readonly Sample[] = fixture.ramp.sampleEast.map((east, index) => ({
  position: [east, 0],
  predictor: fixture.ramp.samplePredictors[index],
  response: fixture.ramp.sampleResponse[index]
}));

export const RAMP_QUERIES: readonly Query[] = fixture.ramp.queryEast.map((east, index) => ({
  position: [east, fixture.ramp.queryNorth[index]],
  predictor: fixture.ramp.queryPredictors[index]
}));

// The residual ramp [-3,-1,1,3] is orthogonal to [1,predictor]. Its three bins are
// (lag, semivariance) = (1,2), (2,8), (3,18). With three ladder steps the largest range
// is 9. All shorter candidates fit worse and at 9 the nugget constraint binds. The
// spherical shapes are [121,239,351]/729, so the fitted sill is their projection.
export const RAMP_MODEL = fixture.ramp.model;
export const RAMP_FROZEN = fixture.ramp.expected;
export const PURE_TREND_LIMIT = fixture.ramp.pureTrend;
export const PURE_TREND_SAMPLES = RAMP_SAMPLES.map((sample, index) => ({
  ...sample,
  response: PURE_TREND_LIMIT.sampleResponse[index]
}));

// Binary64 fit over five 110 m bins, unweighted with three ladder points and two initial
// bracket evaluations. The lower bracket evaluation wins (weighted residual 0.0004328588).
export const MEUSE_MODEL = fixture.meuse.model;
// Freeze the gstat simple-kriging equations with the fitted OLS coefficients and the model
// above. One-based conditioning rows in query order are [1,2], [3,1], [5,7].
export const MEUSE_FROZEN = fixture.meuse.expected;
export const MEUSE_SAMPLE_COUNT = fixture.meuse.sampleCount;
export const MEUSE_ORIGIN = fixture.meuse.origin;
export const MEUSE_QUERIES: readonly Query[] = fixture.meuse.queryEast.map((east, index) => ({
  position: [east, fixture.meuse.queryNorth[index]],
  predictor: fixture.meuse.queryPredictors[index]
}));
