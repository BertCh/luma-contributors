// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MAPPING_RIGID_POSE_WGSL} from './mapping-rigid-pose-wgsl';
import {UINT64_WGSL} from '../kernels/uint64-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION,
  QUATERNION_NORM_FIXED_POINT
} from './camera-geometry';
import type {GPUPoseRecordConvertMode} from './gpu-pose-record-convert';

/** Per-pose status, independent of the other rows in the batch. */
export const GPU_POSE_RECORD_CONVERT_ROW_STATUS = Object.freeze({
  ok: 0,
  invalidInput: 1
} as const);

/** Shared rigid-basis validation for consumers of resident matrix poses. @internal */
export const VALID_MATRIX_POSE_BASIS_WGSL = /* wgsl */ `
${MAPPING_RIGID_POSE_WGSL}

fn matrixPoseGramError(first: vec3f, second: vec3f, third: vec3f) -> f32 {
  let diagonal = abs(vec3f(dot(first, first), dot(second, second), dot(third, third)) - vec3f(1.0));
  let offDiagonal = abs(vec3f(dot(first, second), dot(first, third), dot(second, third)));
  let error = max(diagonal, offDiagonal);
  return max(error.x, max(error.y, error.z));
}

fn poseConvertIsRigid(rotation: mat3x3f) -> bool {
  // A component above 2 cannot have squared norm within 1/500 of one.
  // The ordered comparisons also screen out nonfinite values.
  let limit = vec3f(2.0);
  if (!all(abs(rotation[0]) <= limit) || !all(abs(rotation[1]) <= limit) ||
      !all(abs(rotation[2]) <= limit)) { return false; }

  let rows = transpose(rotation);
  let columnError = matrixPoseGramError(rotation[0], rotation[1], rotation[2]);
  let rowError = matrixPoseGramError(rows[0], rows[1], rows[2]);
  let determinantError = abs(dot(rotation[0], cross(rotation[1], rotation[2])) - 1.0);
  let error = max(determinantError, max(columnError, rowError));
  // With components bounded by 2, the determinant sums six signed terms of
  // magnitude at most 8. Seven rounded operations along any term's path,
  // including the final subtraction, give an error < (48 + 1) * gamma(7).
  // 2^-15 bounds that error and the smaller Gram errors.
  if (error < 0.002 - ${2 ** -15}) { return true; }
  if (error > 0.002 + ${2 ** -15}) { return false; }
  return hasValidSharedMappingRotation(rotation);
}
`;

function getUint64Literal(value: number): string {
  const high = Math.floor(value / 2 ** 32);
  const low = value % 2 ** 32;
  return `vec2u(${high}u, ${low}u)`;
}

const VALID_QUATERNION_WGSL = /* wgsl */ `
${UINT64_WGSL}
fn poseConvertHasUnitQuaternion(quaternion: vec4f) -> bool {
  let magnitudes = abs(quaternion);
  if (any(magnitudes > vec4f(${QUATERNION_NORM_FIXED_POINT.maximumComponent}.0))) {
    return false;
  }
  // Scaling by a power of two is exact at magnitudes that survive truncation to u32.
  let units = vec4u(magnitudes * ${QUATERNION_NORM_FIXED_POINT.scale}.0);
  let firstPair = addUint64(multiplyUint32Wide(units.x, units.x), multiplyUint32Wide(units.y, units.y));
  let secondPair = addUint64(multiplyUint32Wide(units.z, units.z), multiplyUint32Wide(units.w, units.w));
  let squaredNorm = addUint64(firstPair, secondPair);
  return isLessOrEqualUint64(${getUint64Literal(QUATERNION_NORM_FIXED_POINT.minimumSquaredNorm)}, squaredNorm) &&
    isLessOrEqualUint64(squaredNorm, ${getUint64Literal(QUATERNION_NORM_FIXED_POINT.maximumSquaredNorm)});
}
`;

const VALID_INVERSE_TRANSLATION_WGSL = /* wgsl */ `
fn poseConvertHasBoundedTranslation(pose: array<f32, 12>) -> bool {
  return all(abs(poseRecordTranslation(pose)) <= vec3f(${MAXIMUM_GPU_POSE_INVERSION_TRANSLATION}));
}
`;

const CONVERT_WGSL: Record<GPUPoseRecordConvertMode, string> = {
  matrixToQuaternion: /* wgsl */ `
  if (valid && poseConvertIsRigid(poseRecordRotation(sourcePose))) {
    let quaternion = rotationToQuaternion(poseRecordRotation(sourcePose));
    let translation = poseRecordTranslation(sourcePose);
    result = array<f32, 7>(
      quaternion.x, quaternion.y, quaternion.z, quaternion.w,
      translation.x, translation.y, translation.z
    );
  } else {
    valid = false;
  }`,
  quaternionToMatrix: /* wgsl */ `
  if (valid) {
    let quaternion = vec4f(sourcePose[0], sourcePose[1], sourcePose[2], sourcePose[3]);
    valid = poseConvertHasUnitQuaternion(quaternion);
    if (valid) {
      let translation = vec3f(sourcePose[4], sourcePose[5], sourcePose[6]);
      result = makePoseRecord(quaternionToRotation(quaternion), translation);
    }
  }`,
  invert: /* wgsl */ `
  if (valid && poseConvertHasBoundedTranslation(sourcePose) &&
      poseConvertIsRigid(poseRecordRotation(sourcePose))) {
    // Even with a rotation entry of magnitude 2, three products at this bound sum to
    // at most 6 * 2^125. Keep the inverse in the same translation domain as the input.
    result = invertPoseRecord(sourcePose);
    valid = poseConvertHasBoundedTranslation(result);
  } else {
    valid = false;
  }`
};

/** Builds one gather/write invocation per pose, with no shared or transient state. */
export function getPoseRecordConvertKernel(mode: GPUPoseRecordConvertMode): {
  declarations: string;
  body: string;
} {
  const fromQuaternion = mode === 'quaternionToMatrix';
  const inputWordCount = fromQuaternion
    ? GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount
    : GPU_POSE_RECORD_LAYOUT.wordCount;
  const outputWordCount =
    mode === 'matrixToQuaternion'
      ? GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount
      : GPU_POSE_RECORD_LAYOUT.wordCount;
  const {ok, invalidInput} = GPU_POSE_RECORD_CONVERT_ROW_STATUS;
  return {
    declarations: `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('inputRecords', fromQuaternion ? 'quaternionPose' : 'pose')}
${fromQuaternion ? VALID_QUATERNION_WGSL : VALID_MATRIX_POSE_BASIS_WGSL}
${mode === 'invert' ? VALID_INVERSE_TRANSLATION_WGSL : ''}`,
    body: /* wgsl */ `
  let sourcePose = load_inputRecords(inputRecordsOffset + index * ${inputWordCount}u);
  let outputWordOffset = convertedRecordsOffset + index * ${outputWordCount}u;
  var valid = true;
  for (var word = 0u; word < ${inputWordCount}u; word += 1u) {
    valid = valid && isFiniteValue(sourcePose[word]);
  }
  var result: array<f32, ${outputWordCount}>;
  ${CONVERT_WGSL[mode]}
  for (var word = 0u; word < ${outputWordCount}u; word += 1u) {
    valid = valid && isFiniteValue(result[word]);
  }
  for (var word = 0u; word < ${outputWordCount}u; word += 1u) {
    convertedRecords[outputWordOffset + word] = select(getNaN(), result[word], valid);
  }
  rowStatus[rowStatusOffset + index] = select(${invalidInput}u, ${ok}u, valid);`
  };
}
