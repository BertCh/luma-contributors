// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCameraPoint} from '../../analysis-core/contracts/camera-geometry';

/**
 * Stable v1 box record in the coordinate frame declared by its producer. The packed view has 16 words
 * (64 bytes) per object. Offsets below are in words. Reinterpret geometric fields and
 * confidence as IEEE binary32; read all other words as uint32. GPUObjectBoxes3D uses camera
 * right/down/forward, in meters. GPUObjectBoxTransform moves records between declared frames.
 * Frame identity and age belong to the accompanying scene or frame context.
 *
 * Size contains full extents along heading, up, and cross(up, heading), in that order.
 * Recover heading by projecting frame +X onto the plane normal to normalized up and normalizing
 * (use frame +Z instead when abs(recorded up.x) > 0.9). If this reference is R, heading is
 * cos(yaw) * R + sin(yaw) * cross(up, R). Yaw is in radians, in [-pi/2, pi/2).
 *
 * The support count is valid labeled pixels before trimming. Object IDs are the zero-based
 * label slots by default, or the caller IDs from the corresponding objectIds table rows.
 * Zero is a valid label and object ID. GPU_BACKGROUND_LABEL (0xffffffff) is background or missing.
 * Only ok and partial records have usable geometry.
 * Other rows have NaN for center, size and yaw and zero confidence. Up is still reported if
 * available. Interpret the status as an enum and flags as a bit mask.
 */
export const GPU_OBJECT_BOX_RECORD_LAYOUT = {
  strideWords: 16,
  strideBytes: 64,
  center: 0,
  size: 3,
  yaw: 6,
  up: 7,
  supportPixelCount: 10,
  status: 11,
  confidence: 12,
  classId: 13,
  objectId: 14,
  flags: 15
} as const;

/** A failed fit takes precedence over a partial observation. The flags retain the evidence. */
export const GPU_OBJECT_BOX_STATUS = {
  ok: 0,
  partial: 1,
  tooFewPoints: 2,
  degenerate: 3
} as const;

/** Independent evidence carried by the record's flags word. */
export const GPU_OBJECT_BOX_FLAGS = {
  touchesImageBorder: 1,
  invalidFractionExceeded: 2,
  upUnavailable: 4,
  candidateOverflow: 8,
  invalidParameters: 16,
  /** The up vector came from the quantized scene-normal reduction. */
  approximation: 32,
  /** A hull turn or edge distance could not be certified in the supported numeric range. */
  uncertifiedGeometry: 64,
  /** The supplied objectIds table is duplicate, unsorted or contains the missing ID. */
  invalidObjectIds: 2048,
  /** At least one pixel carried this label, even when none supported the fit. */
  occupied: 4096
} as const;

// The threshold compares against a stored float32 on both the host and the GPU.
const BOX_YAW_SEED_THRESHOLD = Math.fround(0.9);

/** Column axes in record size order, from a usable recorded up and finite yaw. */
export function getGPUObjectBoxAxes(
  recordedUp: GPUCameraPoint,
  yaw = 0
): readonly [GPUCameraPoint, GPUCameraPoint, GPUCameraPoint] {
  const magnitude = Math.max(
    Math.abs(recordedUp[0]),
    Math.abs(recordedUp[1]),
    Math.abs(recordedUp[2])
  );
  const scaled: GPUCameraPoint = [
    recordedUp[0] / magnitude,
    recordedUp[1] / magnitude,
    recordedUp[2] / magnitude
  ];
  const upLength = Math.hypot(...scaled);
  const up: GPUCameraPoint = [scaled[0] / upLength, scaled[1] / upLength, scaled[2] / upLength];
  const seedAxis = Math.abs(Math.fround(recordedUp[0])) > BOX_YAW_SEED_THRESHOLD ? 2 : 0;
  const seed: GPUCameraPoint = seedAxis === 0 ? [1, 0, 0] : [0, 0, 1];
  const projected =
    Math.abs(up[seedAxis]) > 0.99
      ? crossAxes(up, crossAxes(seed, up))
      : up.map((component, axis) => seed[axis] - up[seedAxis] * component);
  const referenceLength = Math.hypot(...projected);
  const reference: GPUCameraPoint = [
    projected[0] / referenceLength,
    projected[1] / referenceLength,
    projected[2] / referenceLength
  ];
  const referenceAcross = crossAxes(up, reference);
  const cosine = Math.cos(yaw);
  const sine = Math.sin(yaw);
  const heading: GPUCameraPoint = [
    cosine * reference[0] + sine * referenceAcross[0],
    cosine * reference[1] + sine * referenceAcross[1],
    cosine * reference[2] + sine * referenceAcross[2]
  ];
  return [heading, up, crossAxes(up, heading)];
}

function crossAxes(first: GPUCameraPoint, second: GPUCameraPoint): GPUCameraPoint {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

// The negative endpoint rounds outward. The positive endpoint rounds inward.
export const OBJECT_BOX_YAW_MINIMUM = -1.5707963267948966;
export const OBJECT_BOX_YAW_MAXIMUM = 1.570796251296997;

// The usable projected unit seed begins at this sine of the seed/up angle.
const OBJECT_BOX_MINIMUM_YAW_SEED_LENGTH = 2 ** -20;

/** WGSL equivalent of getGPUObjectBoxAxes. The columns are heading, up and cross(up, heading). */
export const GPU_OBJECT_BOX_AXES_WGSL = /* wgsl */ `
fn getObjectBoxUnitUp(recordedUp: vec3f) -> vec3f {
  let magnitude = abs(recordedUp);
  return normalize(recordedUp / max(magnitude.x, max(magnitude.y, magnitude.z)));
}

fn getObjectBoxYawSeed(recordedUp: vec3f) -> vec3f {
  return select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(recordedUp.x) > ${BOX_YAW_SEED_THRESHOLD});
}

fn hasUsableObjectBoxYawSeed(recordedUp: vec3f) -> bool {
  let perpendicular = cross(recordedUp, getObjectBoxYawSeed(recordedUp));
  let minimumLength = ${OBJECT_BOX_MINIMUM_YAW_SEED_LENGTH};
  return dot(perpendicular, perpendicular) >= minimumLength * minimumLength * dot(recordedUp, recordedUp);
}

fn getObjectBoxProjectedYawSeed(recordedUp: vec3f, unitUp: vec3f) -> vec3f {
  let seed = getObjectBoxYawSeed(recordedUp);
  // Near a parallel seed, projection by subtraction loses the leading component.
  // The triple product retains it as the product of the two small components.
  if (abs(dot(seed, unitUp)) > 0.99) {
    return cross(unitUp, cross(seed, unitUp));
  }
  return seed - dot(seed, unitUp) * unitUp;
}

fn getObjectBoxAxes(recordedUp: vec3f, yaw: f32) -> mat3x3f {
  let up = getObjectBoxUnitUp(recordedUp);
  let reference = normalize(getObjectBoxProjectedYawSeed(recordedUp, up));
  let heading = cos(yaw) * reference + sin(yaw) * cross(up, reference);
  return mat3x3f(heading, up, cross(up, heading));
}
`;
