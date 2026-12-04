// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';
import type {
  GPUParticleFilterLocalizationParameters,
  GPUParticleFilterLocalizationRandomKey,
  GPUParticleFilterLocalizationRange
} from '../../../src/analysis-core/ensemble-kalman/particle-localization/index';

export type ParticlePose = readonly [number, number, number];
export type ParticleOracleObservation =
  | {
      kind: 'occupancy';
      grid: GPURasterMetadata;
      values: readonly number[];
      validity?: readonly number[];
      noDataValue?: number;
    }
  | ({kind: 'range'} & GPUParticleFilterLocalizationRange);

export type ParticleOracleInput = {
  poses: readonly ParticlePose[];
  weights: readonly number[];
  observation: ParticleOracleObservation;
  parameters?: GPUParticleFilterLocalizationParameters;
  randomKey: GPUParticleFilterLocalizationRandomKey;
};

const MISSING_ANCESTOR = 0xffffffff;
const MISSING_POSE: ParticlePose = [NaN, NaN, NaN];
const LENGTH_LIMIT = 2 ** 24;
const HEADING_LIMIT = Math.fround(2 * Math.PI);

function within(value: number, minimum: number, maximum: number): boolean {
  return value >= minimum && value <= maximum;
}

function propagateParticle(
  pose: ParticlePose,
  {seed, scenario = 0, step = 0}: GPUParticleFilterLocalizationRandomKey,
  particleRow: number,
  parameters: GPUParticleFilterLocalizationParameters
): ParticlePose {
  const [positionX, positionY, heading] = pose;
  const drawNormal = (draw: number) =>
    getCounterRandomSample({seed, scenario, cell: particleRow, step, draw}).normal;
  const motionForward =
    (parameters.forward ?? 0) + (parameters.forwardStandardDeviation ?? 0) * drawNormal(0);
  const motionLateral =
    (parameters.lateral ?? 0) + (parameters.lateralStandardDeviation ?? 0) * drawNormal(1);
  const updatedHeading =
    heading +
    (parameters.headingDelta ?? 0) +
    (parameters.headingStandardDeviation ?? 0) * drawNormal(2);
  const rotationCosine = Math.cos(heading);
  const rotationSine = Math.sin(heading);
  return [
    positionX + rotationCosine * motionForward - rotationSine * motionLateral,
    positionY + rotationSine * motionForward + rotationCosine * motionLateral,
    Math.atan2(Math.sin(updatedHeading), Math.cos(updatedHeading))
  ];
}

/** NaN denotes a malformed sampled cell. -Infinity denotes zero likelihood. */
function evaluateLogLikelihood(observation: ParticleOracleObservation, pose: ParticlePose): number {
  if (observation.kind === 'range') {
    const predicted = Math.hypot(pose[0] - observation.landmarkX, pose[1] - observation.landmarkY);
    return -0.5 * ((predicted - observation.range) / observation.standardDeviation) ** 2;
  }
  const {grid, values, validity, noDataValue} = observation;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const relativeX = pose[0] - originX;
  const relativeY = pose[1] - originY;
  const determinant = columnX * rowY - columnY * rowX;
  const column = (relativeX * rowY - relativeY * rowX) / determinant;
  const row = (columnX * relativeY - columnY * relativeX) / determinant;
  const address = grid.pixelInterpretation === 'point' ? Math.round : Math.floor;
  const columnIndex = address(column);
  const rowIndex = address(row);
  if (columnIndex < 0 || columnIndex >= grid.width || rowIndex < 0 || rowIndex >= grid.height)
    return -Infinity;
  const index = rowIndex * grid.width + columnIndex;
  const occupancy = Math.fround(values[index]);
  const packedNoData = noDataValue === undefined ? NaN : Math.fround(noDataValue);
  if (validity?.[index] === 0 || occupancy === packedNoData || Number.isNaN(occupancy))
    return -Infinity;
  return within(occupancy, 0, 1) ? Math.log1p(-occupancy) : NaN;
}

/**
 * Float64 bootstrap filter oracle. Uses the published counter addresses for draws, direct doubles
 * for Gaussian log likelihoods and normalization, and a linear CDF walk for systematic resampling.
 * The GPU quantizes masses for ancestor selection. Angles, ESS and cell boundaries can differ
 * near ties. Distinct extreme Gaussian log likelihoods that round to one binary64 value are
 * treated as equal by this oracle.
 */
export function computeParticleLocalizationOracle(input: ParticleOracleInput) {
  const {poses, weights, observation, randomKey, parameters = {}} = input;
  const particleCount = poses.length;
  const {seed, scenario = 0, step = 0} = randomKey;
  const threshold = parameters.resampleThreshold ?? 0.5;
  const validParameters =
    within(parameters.forward ?? 0, -LENGTH_LIMIT, LENGTH_LIMIT) &&
    within(parameters.lateral ?? 0, -LENGTH_LIMIT, LENGTH_LIMIT) &&
    within(parameters.headingDelta ?? 0, -HEADING_LIMIT, HEADING_LIMIT) &&
    within(parameters.forwardStandardDeviation ?? 0, 0, LENGTH_LIMIT) &&
    within(parameters.lateralStandardDeviation ?? 0, 0, LENGTH_LIMIT) &&
    within(parameters.headingStandardDeviation ?? 0, 0, HEADING_LIMIT) &&
    within(threshold, 0, 1);
  const validObservation =
    observation.kind === 'occupancy' ||
    (within(observation.landmarkX, -LENGTH_LIMIT, LENGTH_LIMIT) &&
      within(observation.landmarkY, -LENGTH_LIMIT, LENGTH_LIMIT) &&
      within(observation.range, 0, LENGTH_LIMIT) &&
      within(observation.standardDeviation, 2 ** -16, LENGTH_LIMIT));
  const rejected = {pose: MISSING_POSE, logPrior: -Infinity, logLikelihood: -Infinity};
  let invalidCount = Number(!validObservation);
  const candidates = poses.map((pose, particleRow) => {
    const weight = weights[particleRow];
    if (!validParameters) return rejected;
    if (Number.isFinite(weight) && weight >= 0 && weight < 2 ** -126) {
      return rejected;
    }
    const priorValid =
      Number.isFinite(weight) &&
      weight > 0 &&
      within(pose[0], -LENGTH_LIMIT, LENGTH_LIMIT) &&
      within(pose[1], -LENGTH_LIMIT, LENGTH_LIMIT) &&
      within(pose[2], -HEADING_LIMIT, HEADING_LIMIT);
    if (!priorValid) {
      invalidCount++;
      return rejected;
    }
    const moved = propagateParticle(pose, randomKey, particleRow, parameters);
    if (
      !within(moved[0], -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !within(moved[1], -LENGTH_LIMIT, LENGTH_LIMIT)
    ) {
      invalidCount++;
      return rejected;
    }
    if (!validObservation) return rejected;
    const logLikelihood = evaluateLogLikelihood(observation, moved);
    if (Number.isNaN(logLikelihood)) {
      invalidCount++;
      return rejected;
    }
    return {pose: moved, logPrior: Math.log(weight), logLikelihood};
  });

  const likelihoodReference = Math.max(...candidates.map(candidate => candidate.logLikelihood));
  const logMasses = candidates.map(({logPrior, logLikelihood}) =>
    Number.isFinite(likelihoodReference)
      ? logPrior + (logLikelihood - likelihoodReference)
      : -Infinity
  );
  const peak = Math.max(...logMasses);
  const hasPosterior = Number.isFinite(peak);
  const masses = logMasses.map(logMass => (hasPosterior ? Math.exp(logMass - peak) : 0));
  const total = masses.reduce((sum, mass) => sum + mass, 0);
  const posteriorWeights = masses.map(mass => (hasPosterior ? mass / total : 0));
  const squaredWeightTotal = posteriorWeights.reduce((sum, weight) => sum + weight ** 2, 0);
  const uniform = hasPosterior && masses.every(mass => mass === masses[0]);
  const effectiveSampleSize = uniform ? particleCount : hasPosterior ? 1 / squaredWeightTotal : 0;
  const resampled = hasPosterior && effectiveSampleSize < threshold * particleCount;
  let estimate: ParticlePose = MISSING_POSE;
  if (hasPosterior) {
    const weighted = (scalar: (pose: ParticlePose) => number) =>
      candidates.reduce(
        (sum, candidate, row) =>
          posteriorWeights[row] > 0 ? sum + posteriorWeights[row] * scalar(candidate.pose) : sum,
        0
      );
    const cosine = weighted(pose => Math.cos(pose[2]));
    const sine = weighted(pose => Math.sin(pose[2]));
    estimate = [
      weighted(pose => pose[0]),
      weighted(pose => pose[1]),
      Math.hypot(cosine, sine) > 1e-6 ? Math.atan2(sine, cosine) : NaN
    ];
  }

  let ancestorIds = posteriorWeights.map((weight, row) => (weight > 0 ? row : MISSING_ANCESTOR));
  if (resampled) {
    const offset = getCounterRandomSample({seed, scenario, step, cell: 0, draw: 3}).uniform;
    // In unnormalized units, accumulate the double masses once in input order.
    let ancestor = 0;
    let cumulative = masses[0];
    ancestorIds = poses.map((_, row) => {
      const thresholdMass = (total * (row + offset)) / particleCount;
      while (cumulative <= thresholdMass && ancestor < particleCount - 1) {
        ancestor++;
        cumulative += masses[ancestor];
      }
      return ancestor;
    });
  }
  return {
    poses: ancestorIds.map(row => (row === MISSING_ANCESTOR ? MISSING_POSE : candidates[row].pose)),
    weights: resampled ? poses.map(() => 1 / particleCount) : posteriorWeights,
    posteriorWeights,
    ancestorIds,
    validity: ancestorIds.map(row => Number(row !== MISSING_ANCESTOR)),
    estimate,
    effectiveSampleSize,
    resampled: Number(resampled),
    status: {
      approximation: Number(resampled), // Expected GPU status for the quantized ancestor CDF.
      complete: Number(hasPosterior && invalidCount === 0),
      invalidCount,
      unresolvedCount: hasPosterior ? 0 : particleCount
    }
  };
}
