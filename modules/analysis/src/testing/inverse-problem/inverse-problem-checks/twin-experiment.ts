// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  copyTestVector,
  type InverseProblemVectorOperator,
  meetsTestTolerance,
  validatePositiveTestNumber,
  validateTestTolerance
} from './inverse-problem-utils';

const CONTRIBUTOR_ID = 'inverse-problem-twin-experiment';

/** Additive observation noise. Supply a deterministic sampler for this seed and zero-based index. */
export type InverseProblemObservationNoise = {
  seed: number;
  sample: (seed: number, observationIndex: number) => number;
};

export type TwinExperimentProps = {
  forward: InverseProblemVectorOperator;
  trueParameters: ArrayLike<number>;
  noise?: InverseProblemObservationNoise;
  /** Receives just the noisy observations. The caller sets the routine's iteration budget. */
  invert: InverseProblemVectorOperator;
  /** Maximum Euclidean distance from the true parameters. */
  recoveryTolerance: number;
  /** Maximum relative error allowed in each parameter. */
  parameterRelativeTolerance: number;
  /** Denominator floor for relative error at or near zero. Defaults to 1e-12. */
  parameterScaleFloor?: number;
};

export type TwinExperimentResult = {
  cleanObservations: Float64Array;
  observations: Float64Array;
  recoveredParameters: Float64Array;
  recoveryError: number;
  relativeErrorPerParameter: Float64Array;
  status: {
    /** Both operators returned finite, correctly sized results and the errors were computed. */
    complete: true;
    passed: boolean;
  };
};

/** Generates synthetic observations and checks a caller-supplied inversion against the truth. */
export class TwinExperiment {
  private readonly props: Readonly<
    Omit<TwinExperimentProps, 'trueParameters' | 'parameterScaleFloor'>
  >;
  private readonly trueParameters: Float64Array;
  private readonly parameterScaleFloor: number;

  constructor(inputProps: TwinExperimentProps) {
    const {forward, invert, recoveryTolerance, parameterRelativeTolerance} = inputProps;
    const noise = inputProps.noise;
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof forward === 'function',
      'forward must be a function'
    );
    validateRequirement(CONTRIBUTOR_ID, typeof invert === 'function', 'invert must be a function');
    validateTestTolerance(CONTRIBUTOR_ID, 'recoveryTolerance', recoveryTolerance);
    validateTestTolerance(CONTRIBUTOR_ID, 'parameterRelativeTolerance', parameterRelativeTolerance);
    this.parameterScaleFloor = inputProps.parameterScaleFloor ?? 1e-12;
    validatePositiveTestNumber(CONTRIBUTOR_ID, 'parameterScaleFloor', this.parameterScaleFloor);
    let noiseSnapshot: InverseProblemObservationNoise | undefined;
    if (noise) {
      const {seed, sample} = noise;
      validateCapacity(CONTRIBUTOR_ID, 'noise.seed', seed, 0, 0xffffffff);
      validateRequirement(
        CONTRIBUTOR_ID,
        typeof sample === 'function',
        'noise.sample must be a function'
      );
      noiseSnapshot = {seed, sample: sample.bind(noise)};
    }
    this.trueParameters = copyTestVector(
      CONTRIBUTOR_ID,
      'trueParameters',
      inputProps.trueParameters
    );
    this.props = {
      forward,
      invert,
      noise: noiseSnapshot,
      recoveryTolerance,
      parameterRelativeTolerance
    };
  }

  async run(): Promise<TwinExperimentResult> {
    const {forward, invert, noise, recoveryTolerance, parameterRelativeTolerance} = this.props;
    const cleanObservations = copyTestVector(
      CONTRIBUTOR_ID,
      'forward result',
      await forward(this.trueParameters.slice())
    );
    const observations = cleanObservations.slice();
    if (noise) {
      const {seed, sample} = noise;
      for (let index = 0; index < observations.length; index++) {
        const perturbation = sample(seed, index);
        validateRequirement(
          CONTRIBUTOR_ID,
          Number.isFinite(perturbation),
          `noise.sample result at index ${index} must be a finite number`
        );
        const observation = observations[index] + perturbation;
        validateRequirement(
          CONTRIBUTOR_ID,
          Number.isFinite(observation),
          `observations[${index}] must be finite after adding noise`
        );
        observations[index] = observation;
      }
    }
    const recoveredParameters = copyTestVector(
      CONTRIBUTOR_ID,
      'invert result',
      await invert(observations.slice()),
      this.trueParameters.length
    );
    let maximumAbsoluteError = 0;
    let parametersPassed = true;
    const relativeErrorPerParameter = new Float64Array(this.trueParameters.length);
    for (let index = 0; index < this.trueParameters.length; index++) {
      const truth = this.trueParameters[index];
      const absoluteError = Math.abs(recoveredParameters[index] - truth);
      const scale = Math.max(Math.abs(truth), this.parameterScaleFloor);
      const relativeError = absoluteError / scale;
      validateRequirement(
        CONTRIBUTOR_ID,
        Number.isFinite(relativeError),
        `relativeErrorPerParameter[${index}] must be finite`
      );
      maximumAbsoluteError = Math.max(maximumAbsoluteError, absoluteError);
      relativeErrorPerParameter[index] = relativeError;
      parametersPassed &&= meetsTestTolerance(absoluteError, scale, 0, parameterRelativeTolerance);
    }
    const recoveryError = getRecoveryError(
      recoveredParameters,
      this.trueParameters,
      maximumAbsoluteError
    );
    validateRequirement(
      CONTRIBUTOR_ID,
      Number.isFinite(recoveryError),
      'recoveryError must be finite'
    );
    return {
      cleanObservations,
      observations,
      recoveredParameters,
      recoveryError,
      relativeErrorPerParameter,
      status: {complete: true, passed: parametersPassed && recoveryError <= recoveryTolerance}
    };
  }
}

/** Compensate the scaled sum of squares before taking the square root once. */
function getRecoveryError(
  recovered: Float64Array,
  truth: Float64Array,
  maximumAbsoluteError: number
): number {
  if (maximumAbsoluteError === 0) return 0;
  let sumSquares = 0;
  let correction = 0;
  for (let index = 0; index < truth.length; index++) {
    const scaledError = (recovered[index] - truth[index]) / maximumAbsoluteError;
    const adjustedSquare = scaledError ** 2 - correction;
    const next = sumSquares + adjustedSquare;
    correction = next - sumSquares - adjustedSquare;
    sumSquares = next;
  }
  return maximumAbsoluteError * Math.sqrt(sumSquares);
}
