// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../kernels/uint64-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION,
  QUATERNION_NORM_FIXED_POINT
} from './camera-geometry';
import type {GPUPoseRecordConvertMode} from './gpu-pose-record-convert';

/** Per-pose status, independent of the other rows in the batch. */
export const GPU_POSE_RECORD_CONVERT_ROW_STATUS = Object.freeze({ok: 0, invalidInput: 1} as const);

/** Shared rigid-basis validation for consumers of resident matrix poses. @internal */
export const VALID_MATRIX_POSE_BASIS_WGSL = /* wgsl */ `
fn poseConvertHasRigidBasis(rotation: mat3x3f) -> bool {
  let tolerance = vec3f(${GPU_POSE_RIGIDITY_TOLERANCE});
  let gram = rotation * transpose(rotation);
  return abs(determinant(rotation) - 1.0) <= tolerance.x &&
    all(abs(gram[0] - vec3f(1.0, 0.0, 0.0)) <= tolerance) &&
    all(abs(gram[1] - vec3f(0.0, 1.0, 0.0)) <= tolerance) &&
    all(abs(gram[2] - vec3f(0.0, 0.0, 1.0)) <= tolerance);
}

fn poseConvertIsRigid(rotation: mat3x3f) -> bool {
  let componentLimit = vec3f(2.0);
  if (any(abs(rotation[0]) > componentLimit) || any(abs(rotation[1]) > componentLimit) ||
      any(abs(rotation[2]) > componentLimit)) {
    return false;
  }
  return poseConvertHasRigidBasis(rotation) && poseConvertHasRigidBasis(transpose(rotation));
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
