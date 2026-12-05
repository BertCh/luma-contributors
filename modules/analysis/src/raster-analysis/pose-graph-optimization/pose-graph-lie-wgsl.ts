// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

/**
 * Tangents order rotation before translation. Transforms map local to parent coordinates.
 * See Solà, Deray and Atchuthan, "A micro Lie theory for state estimation in robotics",
 * sections II–III and appendix D. The translational log derivative is expanded below.
 */
export const POSE_GRAPH_LIE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}

alias PoseTangent = array<f32, 6>;
alias PoseMatrix = array<f32, 36>;

struct RigidPose {
  rotation: vec4f,
  translation: vec3f,
}

struct PoseTwist {
  rotation: vec3f,
  translation: vec3f,
}

struct PoseLog {
  twist: PoseTwist,
  inverseCoefficient: f32,
  inverseDerivative: f32,
  valid: bool,
  differentiable: bool,
}

fn finiteVec3(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn conjugateQuaternion(value: vec4f) -> vec4f {
  return vec4f(-value.xyz, value.w);
}

fn composeQuaternion(left: vec4f, right: vec4f) -> vec4f {
  return vec4f(
    left.w * right.xyz + right.w * left.xyz + cross(left.xyz, right.xyz),
    left.w * right.w - dot(left.xyz, right.xyz)
  );
}

fn rotatePoseVector(rotation: vec4f, value: vec3f) -> vec3f {
  let twiceCross = 2.0 * cross(rotation.xyz, value);
  return value + rotation.w * twiceCross + cross(rotation.xyz, twiceCross);
}

fn poseIsValid(pose: RigidPose) -> bool {
  let squaredNorm = dot(pose.rotation, pose.rotation);
  return finiteVec3(pose.rotation.xyz) && isFiniteValue(pose.rotation.w) &&
    isFiniteValue(squaredNorm) && abs(squaredNorm - 1.0) <= 1e-3 &&
    finiteVec3(pose.translation);
}

fn relativePose(left: RigidPose, right: RigidPose) -> RigidPose {
  let reverse = conjugateQuaternion(normalize(left.rotation));
  return RigidPose(
    normalize(composeQuaternion(reverse, normalize(right.rotation))),
    rotatePoseVector(reverse, right.translation - left.translation)
  );
}

fn tangentWords(twist: PoseTwist) -> PoseTangent {
  return PoseTangent(
    twist.rotation.x, twist.rotation.y, twist.rotation.z,
    twist.translation.x, twist.translation.y, twist.translation.z
  );
}

// V^-1 = I - W/2 + coefficient * W^2, where W = [omega]_x.
// Return the coefficient and its derivative with respect to squared angle.
fn inverseCoefficients(squaredAngle: f32) -> vec2f {
  if (squaredAngle < 0.25) {
    let squaredSquared = squaredAngle * squaredAngle;
    return vec2f(
      1.0 / 12.0 + squaredAngle / 720.0 + squaredSquared / 30240.0 +
        squaredSquared * squaredAngle / 1209600.0,
      1.0 / 720.0 + squaredAngle / 15120.0 + squaredSquared / 403200.0
    );
  }
  let halfAngle = 0.5 * sqrt(squaredAngle);
  let cotangentTerm = halfAngle * cos(halfAngle) / sin(halfAngle);
  let coefficient = (1.0 - cotangentTerm) / squaredAngle;
  let scaledSine = halfAngle / sin(halfAngle);
  let derivative =
    (scaledSine * scaledSine + cotangentTerm - 2.0) / (2.0 * squaredAngle * squaredAngle);
  return vec2f(coefficient, derivative);
}

fn poseLog(pose: RigidPose) -> PoseLog {
  // At exactly pi, choose the sign of the first nonzero axis component for a
  // deterministic objective. The principal Log can be evaluated there, but not differentiated.
  let axis = pose.rotation.xyz;
  let firstNonzero = select(select(axis.z, axis.y, axis.y != 0.0), axis.x, axis.x != 0.0);
  let flip = pose.rotation.w < 0.0 || (pose.rotation.w == 0.0 && firstNonzero < 0.0);
  let rotation = select(pose.rotation, -pose.rotation, flip);
  let sine = length(rotation.xyz);
  var rotationVector = 2.0 * rotation.xyz;
  if (sine > 1e-5) {
    rotationVector = rotation.xyz * (2.0 * guardedAtan2(sine, rotation.w) / sine);
  }
  let coefficients = inverseCoefficients(dot(rotationVector, rotationVector));
  let firstCross = cross(rotationVector, pose.translation);
  let translation = pose.translation - 0.5 * firstCross +
    coefficients.x * cross(rotationVector, firstCross);
  return PoseLog(
    PoseTwist(rotationVector, translation), coefficients.x, coefficients.y,
    finiteVec3(rotationVector) && finiteVec3(translation), rotation.w > 1e-6
  );
}

fn rightLogDerivative(pose: RigidPose, logarithm: PoseLog, direction: PoseTwist) -> PoseTwist {
  let omega = logarithm.twist.rotation;
  let coefficient = logarithm.inverseCoefficient;
  let angularCross = cross(omega, direction.rotation);
  // The right SO(3) log derivative is V^-1 with the sign of the linear term reversed.
  let omegaDerivative = direction.rotation + 0.5 * angularCross +
    coefficient * cross(omega, angularCross);
  // Under a right perturbation the translational derivative before Log is R * direction.translation.
  let positionDerivative = rotatePoseVector(pose.rotation, direction.translation);
  let firstCross = cross(omega, pose.translation);
  let firstDerivative = cross(omegaDerivative, pose.translation) + cross(omega, positionDerivative);
  let secondCross = cross(omega, firstCross);
  let secondDerivative = cross(omegaDerivative, firstCross) + cross(omega, firstDerivative);
  let coefficientDerivative = 2.0 * dot(omega, omegaDerivative) * logarithm.inverseDerivative;
  return PoseTwist(
    omegaDerivative,
    positionDerivative - 0.5 * firstDerivative + coefficient * secondDerivative +
      coefficientDerivative * secondCross
  );
}

fn negativeInverseAdjoint(pose: RigidPose, direction: PoseTwist) -> PoseTwist {
  let reverse = conjugateQuaternion(pose.rotation);
  return PoseTwist(
    -rotatePoseVector(reverse, direction.rotation),
    -rotatePoseVector(reverse, direction.translation - cross(pose.translation, direction.rotation))
  );
}

fn applyRightPoseStep(pose: RigidPose, direction: PoseTwist) -> RigidPose {
  let squaredAngle = dot(direction.rotation, direction.rotation);
  let angle = sqrt(squaredAngle);
  var quaternionScale = 0.5 - squaredAngle / 48.0;
  var firstCoefficient = 0.5 - squaredAngle / 24.0;
  var secondCoefficient = 1.0 / 6.0 - squaredAngle / 120.0;
  if (squaredAngle > 0.01) {
    quaternionScale = sin(angle * 0.5) / angle;
    firstCoefficient = (1.0 - cos(angle)) / squaredAngle;
    secondCoefficient = (1.0 - sin(angle) / angle) / squaredAngle;
  } else {
    quaternionScale += squaredAngle * squaredAngle / 3840.0;
    firstCoefficient += squaredAngle * squaredAngle / 720.0;
    secondCoefficient += squaredAngle * squaredAngle / 5040.0;
  }
  let rotation = normalize(pose.rotation);
  let deltaRotation = vec4f(direction.rotation * quaternionScale, cos(angle * 0.5));
  let firstCross = cross(direction.rotation, direction.translation);
  let deltaTranslation = direction.translation + firstCoefficient * firstCross +
    secondCoefficient * cross(direction.rotation, firstCross);
  return RigidPose(
    normalize(composeQuaternion(rotation, deltaRotation)),
    pose.translation + rotatePoseVector(rotation, deltaTranslation)
  );
}
`;
