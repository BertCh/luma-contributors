// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const TWO_VIEW_TRIANGULATION_ID = 'two-view-triangulation';
// The nine-word diagnostic scratch stays within 36 MiB at the correspondence cap.
export const MAXIMUM_MATCH_COUNT = 2 ** 20;
// Cap the pair-selection and calibration tables to a single small storage binding each.
export const MAXIMUM_PAIR_COUNT = 2 ** 16;
export const MAXIMUM_CAMERA_COUNT = 2 ** 16;

export const INTRINSIC_WORDS = 9;
export const EXTRINSIC_WORDS = 12;
export const DIAGNOSTIC_WORDS = 9;
export const PAIR_STATE_WORDS = 8;
export const PARAMETER_WORDS = 2;
export const MAXIMUM_PARALLAX = Math.fround(Math.PI / 2);
// Resolving a midpoint divides by the squared sine of the angle between the bearings.
export const MINIMUM_SOLVABLE_SINE = 1e-6;
// A fixed local solve, independent of the number of matches and graph node count.
export const MAXIMUM_DLT_SWEEPS = 12;
export const DLT_EIGEN_TOLERANCE = 1e-7;
// Normal equations square singular values. Keep the two smallest modes separated from each
// other by a gap well above float32 Gram-matrix roundoff, relative to the largest eigenvalue.
export const MINIMUM_DLT_RELATIVE_EIGENGAP = 1e-4;
// Unit homogeneous vectors this close to W = 0 describe a point near infinity in baseline units.
export const MINIMUM_DLT_HOMOGENEOUS_SCALE = 1e-5;
// Leave float32 headroom for inverse rotations, center differences and baseline norms.
export const MAXIMUM_TRANSLATION_MAGNITUDE = 2 ** 120;
// With the focal floor, the largest supported pixel, center and skew values keep K^-1
// intermediates below the float32 overflow limit, including the skew correction.
export const MAXIMUM_PIXEL_MAGNITUDE = 2 ** 24;
export const MINIMUM_FOCAL_LENGTH = 2 ** -16;
// Tolerance on rotation row norms squared and their pairwise dot products.
export const ROTATION_TOLERANCE = 1e-3;

export type GPUTwoViewTriangulationParameters = {
  /** Minimum acute bearing angle in radians, inclusive. Defaults to one degree. */
  minimumParallax?: number;
  /** Maximum Euclidean pixel residual in each image, inclusive. Defaults to two pixels. */
  maximumReprojectionResidual?: number;
};

/** Packs the two float32 words for a caller-owned GPUParameterBuffer. */
export function getGPUTwoViewTriangulationParameterValues(
  parameters: GPUTwoViewTriangulationParameters = {}
): Float32Array {
  const {minimumParallax = Math.PI / 180, maximumReprojectionResidual = 2} = parameters;
  validateFiniteNumber(
    TWO_VIEW_TRIANGULATION_ID,
    'minimumParallax',
    minimumParallax,
    0,
    MAXIMUM_PARALLAX
  );
  validateFiniteNumber(
    TWO_VIEW_TRIANGULATION_ID,
    'maximumReprojectionResidual',
    maximumReprojectionResidual,
    0
  );
  return new Float32Array([minimumParallax, maximumReprojectionResidual]);
}
