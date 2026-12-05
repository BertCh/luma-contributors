// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_QUATERNION_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const RIG_CALIBRATION_ID = 'rig-extrinsic-calibration';
export const RIG_CALIBRATION_PARAMETER_COUNT = 8;
export const RIG_EDGE_WORDS = 4 + GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount;
export const RIG_HYPOTHESIS_WORDS = 10;
export const MAXIMUM_RIG_CAMERA_COUNT = 6; // 30 unknowns in the anchored dense normal system.
export const MAXIMUM_RIG_OBSERVATION_COUNT = 32; // Limits serial passes over the small pose graph.
export const MAXIMUM_RIG_MATCH_COUNT = 256; // Bounds all per-hypothesis row scans and depth median.
export const MAXIMUM_RIG_KEYPOINT_COUNT = 65536; // Only indexed gathers touch these views.
export const MAXIMUM_RIG_HYPOTHESIS_COUNT = 256; // Bounds the exhaustive winner reduction.
export const MAXIMUM_RIG_ITERATION_COUNT = 32; // One indirect dense step and gate update per round.
export const DEFAULT_RIG_HYPOTHESIS_COUNT = 96;
export const DEFAULT_RIG_ITERATION_COUNT = 12;
// At the minimum Huber radius, a float32 ULP near one metre can change the normalized gradient.
export const RIG_HUBER_GRADIENT_TOLERANCE_FLOOR = 0.004;

export const RIG_CALIBRATION_EDGE_STATUS = {
  ok: 0,
  insufficientOverlap: 1,
  degenerateGeometry: 2,
  noConsensus: 3,
  missingMetricScale: 4,
  inputIncomplete: 5,
  invalidInput: 6,
  unavailable: 7
} as const;

export const RIG_CALIBRATION_STATUS = {
  ok: 0,
  notConverged: 1,
  partial: 2,
  invalidInput: 3,
  numericalFailure: 4
} as const;

export type GPURigExtrinsicCalibrationParameters = {
  /** Counter random stream key. Use a dedicated scenario for each calibration replay. */
  seed?: number;
  scenario?: number;
  /** Sampson radius in pixels, with each camera's focal lengths applied separately. */
  maximumSampsonError?: number;
  /** Minimum sine of the angle between corresponding rays after rotation compensation. */
  minimumParallax?: number;
  minimumInliers?: number;
  /** Huber radius in the joint norm of radians and scaled metres. */
  huberThreshold?: number;
  /** Metres per radian of residual weight. One metre has weight 1 / translationScale. */
  translationScale?: number;
  /** Tolerance for the scaled step and relative Huber gradient, with a 0.004 gradient floor. */
  convergenceTolerance?: number;
};

const FLOAT_PARAMETER_RANGES = {
  maximumSampsonError: [1e-3, 64],
  minimumParallax: [1e-4, 0.5],
  huberThreshold: [1e-5, 10],
  translationScale: [1e-3, 1e5],
  convergenceTolerance: [1e-7, 0.1]
} as const;

/** Packs the two counter keys, three thresholds, and joint solver settings as eight uint32 words. */
export function getGPURigExtrinsicCalibrationParameterValues(
  parameters: GPURigExtrinsicCalibrationParameters = {}
): Uint32Array {
  const {
    seed = 0,
    scenario = 0,
    maximumSampsonError = 1,
    minimumParallax = 0.005,
    minimumInliers = 8,
    huberThreshold = 0.08,
    translationScale = 1,
    convergenceTolerance = 1e-5
  } = parameters;
  validateCapacity(RIG_CALIBRATION_ID, 'seed', seed, 0, 0xffffffff);
  validateCapacity(RIG_CALIBRATION_ID, 'scenario', scenario, 0, 0xffffffff);
  validateCapacity(
    RIG_CALIBRATION_ID,
    'minimumInliers',
    minimumInliers,
    8,
    MAXIMUM_RIG_MATCH_COUNT
  );
  const values = {
    maximumSampsonError,
    minimumParallax,
    huberThreshold,
    translationScale,
    convergenceTolerance
  };
  for (const name of Object.keys(values) as (keyof typeof values)[]) {
    const [minimum, maximum] = FLOAT_PARAMETER_RANGES[name];
    const value = values[name];
    validateRequirement(
      RIG_CALIBRATION_ID,
      Number.isFinite(value) && value >= minimum && value <= maximum,
      `${name} must be finite and in [${minimum}, ${maximum}]`
    );
  }
  const words = new Uint32Array(RIG_CALIBRATION_PARAMETER_COUNT);
  new Float32Array(words.buffer).set([
    0,
    0,
    maximumSampsonError,
    minimumParallax,
    0,
    huberThreshold,
    translationScale,
    convergenceTolerance
  ]);
  words[0] = seed;
  words[1] = scenario;
  words[4] = minimumInliers;
  return words;
}

export const RIG_EDGE_CODES_WGSL = /* wgsl */ `
const EDGE_OK = ${RIG_CALIBRATION_EDGE_STATUS.ok}u;
const EDGE_INSUFFICIENT_OVERLAP = ${RIG_CALIBRATION_EDGE_STATUS.insufficientOverlap}u;
const EDGE_DEGENERATE_GEOMETRY = ${RIG_CALIBRATION_EDGE_STATUS.degenerateGeometry}u;
const EDGE_NO_CONSENSUS = ${RIG_CALIBRATION_EDGE_STATUS.noConsensus}u;
const EDGE_MISSING_METRIC_SCALE = ${RIG_CALIBRATION_EDGE_STATUS.missingMetricScale}u;
const EDGE_INPUT_INCOMPLETE = ${RIG_CALIBRATION_EDGE_STATUS.inputIncomplete}u;
const EDGE_INVALID_INPUT = ${RIG_CALIBRATION_EDGE_STATUS.invalidInput}u;
const EDGE_UNAVAILABLE = ${RIG_CALIBRATION_EDGE_STATUS.unavailable}u;
const EDGE_WORDS = ${RIG_EDGE_WORDS}u;
const POSE_WORDS = ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}u;
const RIG_MISSING = 0x7fc00000u;
`;

export const RIG_FINITE_WGSL = IS_FINITE_VALUE_WGSL;

export const RIG_PARAMETERS_WGSL = /* wgsl */ `
fn rigParameter(word: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + word]);
}

fn inRigRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

fn rigParametersAreValid() -> bool {
  let inliers = parameters[parametersOffset + 4u];
  return inRigRange(rigParameter(2u), 0.001, 64.0) &&
    inRigRange(rigParameter(3u), 0.0001, 0.5) &&
    inliers >= 8u && inliers <= ${MAXIMUM_RIG_MATCH_COUNT}u &&
    inRigRange(rigParameter(5u), 0.00001, 10.0) &&
    inRigRange(rigParameter(6u), 0.001, 100000.0) &&
    inRigRange(rigParameter(7u), 0.0000001, 0.1);
}
`;
