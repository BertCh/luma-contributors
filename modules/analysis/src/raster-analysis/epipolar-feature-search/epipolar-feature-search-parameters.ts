// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Matrix3} from '@math.gl/core/matrix';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPoseRecord,
  validateGPUPinholeRecord
} from '../../analysis-core/contracts/camera-geometry';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const EPIPOLAR_FEATURE_SEARCH_ID = 'epipolar-feature-search';
export const EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH = 10;
export const EPIPOLAR_FEATURE_SEARCH_CALIBRATED_PARAMETER_LENGTH = 12;
export const EPIPOLAR_RATIO_WORD = 9;
// In the extended record, map the nonnegative float32 threshold bit range to finite
// values above one. A verbatim ten-word write always overwrites this mode tag.
export const EPIPOLAR_TAGGED_RATIO_FIRST_WORD = 0x3f800001;
export const EPIPOLAR_TAGGED_RATIO_LAST_WORD = EPIPOLAR_TAGGED_RATIO_FIRST_WORD + 0x3f800000;
export const EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH = 1;

// Keeps the candidate and channel loops bounded and workgroup storage within 5 KiB.
export const MAXIMUM_EPIPOLAR_SEARCH_STEPS = 128;
export const MAXIMUM_EPIPOLAR_EMBEDDING_WIDTH = 1024;
export const EPIPOLAR_SEARCH_WORKGROUP_SIZE = 32;
export const DEFAULT_EPIPOLAR_SEARCH_STEPS = 64;
// One workgroup per query. The dispatch helper handles more than one dispatch axis if needed.
export const MAXIMUM_EPIPOLAR_QUERY_COUNT = 65536;
// Exactly representable float32 dimensions, with headroom for subpixel arithmetic.
export const MAXIMUM_EPIPOLAR_IMAGE_AXIS = 65536;
// Exceeds the diagonal of every supported destination image.
export const MAXIMUM_EPIPOLAR_RUNNER_UP_SEPARATION = 2 ** 17;
// Bounds a packed feature binding to 128 MiB before device and aligned-range checks.
export const MAXIMUM_EPIPOLAR_FEATURE_WORD_COUNT = 2 ** 25;
// The sum of up to 1024 squared components stays well inside the float32 range.
export const MAXIMUM_EPIPOLAR_FEATURE_COMPONENT = 2 ** 48;
// Keeps squared norms well above the normal float32 floor.
export const MINIMUM_EPIPOLAR_FEATURE_NORM_SQUARED = 2 ** -100;
// Eight float32 unit roundoffs cover packing and evaluating the line at a border.
export const EPIPOLAR_BORDER_ROUNDING_FACTOR = 2 ** -21;
// Cap the allowance in the dependent pixel coordinate for ill-conditioned lines.
export const MAXIMUM_EPIPOLAR_BORDER_ALLOWANCE_PIXELS = 1 / 16;

// Bounds the pinhole inverse and matrix products in host precision.
const MAXIMUM_INTRINSIC_MAGNITUDE = 2 ** 24;
const MINIMUM_FOCAL_LENGTH = 2 ** -16;
const DEFAULT_MAXIMUM_SECOND_BEST_RATIO = 0.8;

export const EPIPOLAR_FEATURE_SEARCH_STATUS = Object.freeze({
  found: 0,
  ambiguous: 1,
  lineOutsideImage: 2,
  noFeature: 3
} as const);

export type GPUEpipolarFeatureSearchCalibration = {
  /** Shared four-word [fx, fy, cx, cy] pinhole records in undistorted pixel-centre coordinates. */
  intrinsicsA: ArrayLike<number>;
  intrinsicsB: ArrayLike<number>;
  /** Shared twelve-word row-major [R | t] pose from A to B, with a nonzero baseline in metres. */
  viewAToViewB: ArrayLike<number>;
};

export type GPUEpipolarFeatureSearchParameters = {
  /** The best-to-runner-up squared normalized distance ratio is ambiguous at or above this value. */
  maximumSecondBestRatio?: number;
} & (
  | {
      /** Row-major 3×3 F with x_B^T F x_A = 0, in undistorted integer-centred pixels. */
      fundamentalMatrix: ArrayLike<number>;
      calibration?: never;
      preserveExactEpipole?: never;
    }
  | {
      fundamentalMatrix?: never;
      calibration: GPUEpipolarFeatureSearchCalibration;
      /** Opt into a twelve-word record that distinguishes an exact A epipole from nearby rays. */
      preserveExactEpipole?: boolean;
    }
);

/**
 * Packs nine row-major F coefficients, scaled by a power of two into [-1, 1], then one
 * ambiguity threshold (default 0.8) for a caller-owned float32 GPUParameterBuffer. Repack and
 * write when the cameras or threshold change. Both intrinsics use the feature images' pixels.
 * Raw matrices and calibration both return ten words by default and share a replay buffer.
 * With preserveExactEpipole, use a twelve-word view. The tagged threshold is followed by an
 * exactly representable A epipole or [-1, -1] when none is in the supported image domain.
 * A subsequent ten-word write also resets the mode to matrix evaluation.
 */
export function getGPUEpipolarFeatureSearchParameterValues({
  fundamentalMatrix,
  calibration,
  preserveExactEpipole,
  maximumSecondBestRatio = DEFAULT_MAXIMUM_SECOND_BEST_RATIO
}: GPUEpipolarFeatureSearchParameters): Float32Array {
  const id = EPIPOLAR_FEATURE_SEARCH_ID;
  validateFiniteNumber(id, 'maximumSecondBestRatio', maximumSecondBestRatio, 0, 1);
  validateRequirement(
    id,
    (fundamentalMatrix === undefined) !== (calibration === undefined),
    'parameters must supply exactly one of fundamentalMatrix or calibration'
  );

  if (calibration === undefined) {
    const matrix = readFiniteValues('fundamentalMatrix', fundamentalMatrix, 9);
    return new Float32Array([
      ...scaleByPowerOfTwo('fundamentalMatrix', matrix),
      maximumSecondBestRatio
    ]);
  }
  const {matrix, pose, pinholeA} = deriveFundamentalMatrix(calibration);
  const normalized = scaleByPowerOfTwo('fundamentalMatrix', matrix);
  if (!preserveExactEpipole) {
    return new Float32Array([...normalized, maximumSecondBestRatio]);
  }
  const packed = new Float32Array([
    ...normalized,
    maximumSecondBestRatio + 0,
    ...getExactSourceEpipole(pose, pinholeA)
  ]);
  const words = new Uint32Array(packed.buffer);
  words[EPIPOLAR_RATIO_WORD] += EPIPOLAR_TAGGED_RATIO_FIRST_WORD;
  return packed;
}

/** Packs the ambiguity threshold for a search with a per-query epipolarLines view. */
export function getGPUEpipolarFeatureSearchLineParameterValues(
  maximumSecondBestRatio = DEFAULT_MAXIMUM_SECOND_BEST_RATIO
): Float32Array {
  validateFiniteNumber(
    EPIPOLAR_FEATURE_SEARCH_ID,
    'maximumSecondBestRatio',
    maximumSecondBestRatio,
    0,
    1
  );
  return new Float32Array([maximumSecondBestRatio]);
}

function deriveFundamentalMatrix(calibration: GPUEpipolarFeatureSearchCalibration) {
  const id = EPIPOLAR_FEATURE_SEARCH_ID;
  validateRequirement(
    id,
    Boolean(calibration) && typeof calibration === 'object',
    'calibration must supply intrinsicsA, intrinsicsB and viewAToViewB'
  );
  const pinholeA = readPinhole('calibration.intrinsicsA', calibration.intrinsicsA);
  const pinholeB = readPinhole('calibration.intrinsicsB', calibration.intrinsicsB);
  const inverseA = getInverseIntrinsics(pinholeA);
  const inverseTransposeB = getInverseIntrinsics(pinholeB).transpose();
  const pose = packGPUPoseRecord(calibration.viewAToViewB, `${id} calibration.viewAToViewB`);
  const {rowStride, translationX, translationY, translationZ} = GPU_POSE_RECORD_LAYOUT;
  const rotation = new Matrix3().setRowMajor(
    pose[0],
    pose[1],
    pose[2],
    pose[rowStride],
    pose[rowStride + 1],
    pose[rowStride + 2],
    pose[2 * rowStride],
    pose[2 * rowStride + 1],
    pose[2 * rowStride + 2]
  );
  const [horizontal, vertical, depth] = scaleByPowerOfTwo('calibration.viewAToViewB translation', [
    pose[translationX],
    pose[translationY],
    pose[translationZ]
  ]);
  const crossTranslation = new Matrix3().setRowMajor(
    0,
    -depth,
    vertical,
    depth,
    0,
    -horizontal,
    -vertical,
    horizontal,
    0
  );

  // X_B, translation, and R * X_A are coplanar, so
  // x_B^T K_B^-T [translation]_cross R K_A^-1 x_A = 0.
  const matrix = inverseTransposeB
    .multiplyRight(crossTranslation)
    .multiplyRight(rotation)
    .multiplyRight(inverseA);
  return {matrix: Array.from(matrix.transpose()), pose, pinholeA};
}

function getInverseIntrinsics([
  focalX,
  focalY,
  principalX,
  principalY
]: readonly number[]): Matrix3 {
  return new Matrix3().setRowMajor(focalX, 0, principalX, 0, focalY, principalY, 0, 0, 1).invert();
}

function readPinhole(name: string, input: ArrayLike<number>) {
  const id = EPIPOLAR_FEATURE_SEARCH_ID;
  const {wordCount, fx, fy, cx, cy} = GPU_PINHOLE_RECORD_LAYOUT;
  const intrinsics = readFiniteValues(name, input, wordCount);
  validateGPUPinholeRecord(id, name, intrinsics);
  const focalX = Math.fround(intrinsics[fx]);
  const focalY = Math.fround(intrinsics[fy]);
  const principalX = Math.fround(intrinsics[cx]);
  const principalY = Math.fround(intrinsics[cy]);
  validateFiniteNumber(id, `${name}.fx`, focalX, MINIMUM_FOCAL_LENGTH, MAXIMUM_INTRINSIC_MAGNITUDE);
  validateFiniteNumber(id, `${name}.fy`, focalY, MINIMUM_FOCAL_LENGTH, MAXIMUM_INTRINSIC_MAGNITUDE);
  validateFiniteNumber(
    id,
    `${name}.cx`,
    principalX,
    -MAXIMUM_INTRINSIC_MAGNITUDE,
    MAXIMUM_INTRINSIC_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    `${name}.cy`,
    principalY,
    -MAXIMUM_INTRINSIC_MAGNITUDE,
    MAXIMUM_INTRINSIC_MAGNITUDE
  );
  return [focalX, focalY, principalX, principalY] as const;
}

function getExactSourceEpipole(pose: Float32Array, pinhole: readonly number[]): readonly number[] {
  // Use integer multiples of 2^-149 so the zero test survives arbitrary cancellation.
  // Cramer's rule gives R^-1 t up to a common determinant, which cancels in projection.
  const storage = new Float32Array(1);
  const bits = new Uint32Array(storage.buffer);
  function units(value: number): bigint {
    storage[0] = value;
    const word = bits[0];
    const exponent = (word >>> 23) & 255;
    const fraction = (word & 0x7fffff) | (exponent ? 0x800000 : 0);
    return (
      (word >>> 31 ? -BigInt(fraction) : BigInt(fraction)) << BigInt(Math.max(0, exponent - 1))
    );
  }
  const stride = GPU_POSE_RECORD_LAYOUT.rowStride;
  const [horizontal, vertical, axial, translation] = [0, 1, 2, 3].map(column =>
    [0, stride, 2 * stride].map(row => units(pose[row + column]))
  );
  const determinant = (first: bigint[], second: bigint[], third: bigint[]) =>
    first[0] * (second[1] * third[2] - second[2] * third[1]) +
    first[1] * (second[2] * third[0] - second[0] * third[2]) +
    first[2] * (second[0] * third[1] - second[1] * third[0]);
  const depth = determinant(horizontal, vertical, translation);
  if (depth === 0n) return [-1, -1];
  const x = determinant(translation, vertical, axial);
  const y = determinant(horizontal, translation, axial);
  const denominator = depth << 149n;
  const coordinates = [x, y].map((component, axis) => {
    const numerator = units(pinhole[axis]) * component + units(pinhole[axis + 2]) * depth;
    const rounded = Math.fround(Number(numerator) / Number(denominator));
    return rounded >= 0 &&
      rounded < MAXIMUM_EPIPOLAR_IMAGE_AXIS &&
      units(rounded) * depth === numerator
      ? rounded
      : -1;
  });
  return coordinates.every(coordinate => coordinate >= 0) ? coordinates : [-1, -1];
}

function readFiniteValues(
  name: string,
  input: ArrayLike<number> | undefined,
  length: number
): number[] {
  const id = EPIPOLAR_FEATURE_SEARCH_ID;
  validateRequirement(
    id,
    input != null && input.length === length,
    `${name} must have ${length} entries`
  );
  const values = Array.from(input);
  validateRequirement(id, values.every(Number.isFinite), `${name} must contain finite numbers`);
  return values;
}

function scaleByPowerOfTwo(name: string, values: number[]): number[] {
  const magnitude = Math.max(...values.map(Math.abs));
  validateRequirement(
    EPIPOLAR_FEATURE_SEARCH_ID,
    Number.isFinite(magnitude) && magnitude > 0,
    `${name} must have a positive finite maximum absolute entry`
  );
  // Divide in two stages when rounding up would require an unrepresentable 2^1024.
  const divisor = 2 ** Math.min(1023, Math.floor(Math.log2(magnitude)));
  const multiplier = magnitude / divisor > 1 ? 0.5 : 1;
  return values.map(value => (value / divisor) * multiplier);
}
