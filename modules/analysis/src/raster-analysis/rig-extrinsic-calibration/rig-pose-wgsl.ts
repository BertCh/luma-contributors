// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE,
  GPU_QUATERNION_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const RIG_POSE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}

struct RigidPose {
  rotation: vec4f,
  translation: vec3f,
}

fn finiteVec3(vector: vec3f) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y) && isFiniteValue(vector.z);
}

fn conjugateRigRotation(quaternion: vec4f) -> vec4f {
  return vec4f(-quaternion.xyz, quaternion.w);
}

fn composeRigRotation(first: vec4f, second: vec4f) -> vec4f {
  return normalize(vec4f(
    first.w * second.xyz + second.w * first.xyz + cross(first.xyz, second.xyz),
    first.w * second.w - dot(first.xyz, second.xyz)
  ));
}

fn rotateRigVector(quaternion: vec4f, vector: vec3f) -> vec3f {
  let doubledCross = 2.0 * cross(quaternion.xyz, vector);
  return vector + quaternion.w * doubledCross + cross(quaternion.xyz, doubledCross);
}

fn poseIsValid(pose: RigidPose) -> bool {
  let squared = dot(pose.rotation, pose.rotation);
  return isFiniteValue(squared) && abs(squared - 1.0) <= ${GPU_POSE_RIGIDITY_TOLERANCE} &&
    finiteVec3(pose.translation);
}

fn rigIdentityPose() -> RigidPose {
  return RigidPose(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0));
}

fn composeRigPose(left: RigidPose, right: RigidPose) -> RigidPose {
  return RigidPose(
    composeRigRotation(left.rotation, right.rotation),
    left.translation + rotateRigVector(left.rotation, right.translation)
  );
}

fn inverseRigPose(pose: RigidPose) -> RigidPose {
  let reverse = conjugateRigRotation(pose.rotation);
  return RigidPose(reverse, rotateRigVector(reverse, -pose.translation));
}

fn relativeRigPose(left: RigidPose, right: RigidPose) -> RigidPose {
  let reverse = conjugateRigRotation(left.rotation);
  return RigidPose(composeRigRotation(reverse, right.rotation),
    rotateRigVector(reverse, right.translation - left.translation));
}

${VALID_MATRIX_POSE_BASIS_WGSL}

fn rigRotationIsProper(rotation: mat3x3f) -> bool {
  if (!finiteVec3(rotation[0]) || !finiteVec3(rotation[1]) || !finiteVec3(rotation[2])) {
    return false;
  }
  return poseConvertIsRigid(rotation);
}

fn relativeRigTargetRotation(first: mat3x3f, second: mat3x3f) -> mat3x3f {
  let rows = transpose(first);
  let axes = transpose(second);
  return mat3x3f(
    vec3f(dot(rows[0], axes[0]), dot(rows[1], axes[0]), dot(rows[2], axes[0])),
    vec3f(dot(rows[0], axes[1]), dot(rows[1], axes[1]), dot(rows[2], axes[1])),
    vec3f(dot(rows[0], axes[2]), dot(rows[1], axes[2]), dot(rows[2], axes[2]))
  );
}

fn rigPoseWords(pose: RigidPose) -> array<f32, ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}> {
  return array<f32, ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}>(
    pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w,
    pose.translation.x, pose.translation.y, pose.translation.z
  );
}
`;

export const WRITE_RIG_EDGE_WGSL = /* wgsl */ `
fn writeRigEdge(
  edgeIndex: u32, leftCamera: u32, rightCamera: u32, code: u32,
  support: u32, measurement: RigidPose
) {
  let offset = edgesOffset + edgeIndex * EDGE_WORDS;
  edges[offset] = min(leftCamera, rightCamera);
  edges[offset + 1u] = max(leftCamera, rightCamera);
  edges[offset + 2u] = code;
  edges[offset + 3u] = support;
  var canonical = measurement;
  if (code == EDGE_OK && leftCamera > rightCamera) {
    canonical = inverseRigPose(measurement);
  }
  let words = rigPoseWords(canonical);
  for (var word = 0u; word < POSE_WORDS; word++) {
    edges[offset + 4u + word] = select(RIG_MISSING, bitcast<u32>(words[word]), code == EDGE_OK);
  }
}
`;

export function getTargetPoseWGSL(
  binding: 'leftTransform' | 'rightTransform',
  hasFocalScale: boolean
): string {
  return /* wgsl */ `
${getGPUCameraRecordLoadWGSL(binding, 'pose', `read_${binding}`)}
fn load_${binding}() -> RigidPose {
  let offset = ${binding}Offset;
  let pose = read_${binding}(offset);
  let rotation = poseRecordRotation(pose);
  let position = poseRecordTranslation(pose);
  if (${hasFocalScale ? `${binding}[offset + ${GPU_POSE_RECORD_LAYOUT.wordCount}u] != 1.0 ||` : ''}
      !rigRotationIsProper(rotation) ||
      !finiteVec3(position)) {
    return RigidPose(vec4f(0.0), vec3f(0.0));
  }
  return RigidPose(rotationToQuaternion(rotation), position);
}
`;
}

export const RIG_TARGET_BODY = /* wgsl */ `
var code = EDGE_UNAVAILABLE;
var measurement = rigIdentityPose();
if (leftValidity[leftValidityOffset] != 0u && rightValidity[rightValidityOffset] != 0u) {
  var left = load_leftTransform();
  var right = load_rightTransform();
  // Compose in canonical order so exchanging PnP ports also preserves float32 arithmetic.
  if (LEFT_CAMERA > RIGHT_CAMERA) {
    let previousLeft = left;
    left = right;
    right = previousLeft;
  }
  code = EDGE_INVALID_INPUT;
  if (poseIsValid(left) && poseIsValid(right)) {
    // A_left and A_right map target coordinates to camera coordinates. A_left A_right^-1
    // maps the right camera into the left camera, independent of the target's placement.
    var rotation = composeRigRotation(left.rotation, conjugateRigRotation(right.rotation));
    let largeOrigin = any(max(abs(left.translation), abs(right.translation)) > vec3f(100000.0));
    // The scalar of a near-pi quaternion is the difference of nearly equal products
    // when composed from two quaternions. Recompute from the skew of the relative matrix.
    // Four binary32 unit roundoffs cover the scalar cancellation in the normalized product.
    let nearCut = abs(rotation.w) <= 2.384185791015625e-7;
    var translation = left.translation - rotateRigVector(rotation, right.translation);
    if (largeOrigin || nearCut) {
      let first = poseRecordRotation(read_leftTransform(leftTransformOffset));
      let second = poseRecordRotation(read_rightTransform(rightTransformOffset));
      var relative = relativeRigTargetRotation(first, second);
      if (LEFT_CAMERA > RIGHT_CAMERA) { relative = relativeRigTargetRotation(second, first); }
      // Preserve the encoded axes in the large absolute terms before subtracting.
      if (largeOrigin) {
        let rows = transpose(relative);
        let position = right.translation;
        let rotated = vec3f(dot(rows[0], position), dot(rows[1], position), dot(rows[2], position));
        translation = left.translation - rotated;
      }
      if (nearCut) { rotation = rotationToQuaternion(relative); }
    }
    measurement = RigidPose(rotation, translation);
    if (poseIsValid(measurement) && all(abs(measurement.translation) <= vec3f(100000.0))) {
      code = EDGE_OK;
    }
  }
}
writeRigEdge(EDGE_INDEX, min(LEFT_CAMERA, RIGHT_CAMERA), max(LEFT_CAMERA, RIGHT_CAMERA), code, 0u, measurement);
`;
