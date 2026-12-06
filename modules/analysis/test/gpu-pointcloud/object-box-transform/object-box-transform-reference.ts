// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  OBJECT_BOX_TRANSFORM_MAXIMUM_COMPONENT,
  OBJECT_BOX_TRANSFORM_MINIMUM_DIRECTION_LENGTH,
  OBJECT_BOX_TRANSFORM_MINIMUM_HEADING_SINE
} from '../../../src/pointcloud-analysis/object-box-transform/object-box-transform-kernels';
import {
  GPU_OBJECT_BOX_TRANSFORM_FLAGS as TRANSFORM_FLAGS,
  MAXIMUM_RIGIDITY_TOLERANCE,
  MINIMUM_RIGIDITY_TOLERANCE
} from '../../../src/pointcloud-analysis/object-box-transform/object-box-transform-parameters';
import {
  GPU_OBJECT_BOX_FLAGS as BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';

type Vector = readonly [number, number, number];
const AXES = [0, 1, 2] as const;
const MISSING: Vector = [NaN, NaN, NaN];
const MAXIMUM_YAW = 1.570796251296997;
const MAXIMUM_SUPPORT = 0xffffffff;

export type ReferenceBox = {
  center: Vector;
  size: Vector;
  yaw: number;
  up: Vector;
  supportPixelCount: number;
  status: number;
  confidence: number;
  classId: number;
  objectId: number;
  flags: number;
};

const dot = (first: Vector, second: Vector) =>
  first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
const cross = (first: Vector, second: Vector): Vector => [
  first[1] * second[2] - first[2] * second[1],
  first[2] * second[0] - first[0] * second[2],
  first[0] * second[1] - first[1] * second[0]
];
const vectorFrom = (value: (axis: (typeof AXES)[number]) => number): Vector => [
  value(0),
  value(1),
  value(2)
];
const directionLength = (value: Vector) => Math.hypot(...value);
const unit = (value: Vector): Vector => {
  const magnitude = directionLength(value);
  return vectorFrom(axis => value[axis] / magnitude);
};
const subtract = (first: Vector, second: Vector): Vector =>
  vectorFrom(axis => first[axis] - second[axis]);
const usableDirection = (value: Vector) =>
  directionLength(value) >= OBJECT_BOX_TRANSFORM_MINIMUM_DIRECTION_LENGTH;
const bounded = (value: Vector) =>
  value.every(component => Math.abs(component) <= OBJECT_BOX_TRANSFORM_MAXIMUM_COMPONENT);
const usableStatus = (box: ReferenceBox) =>
  box.status === BOX_STATUS.ok || box.status === BOX_STATUS.partial;

function hasGramError(basis: readonly Vector[], tolerance: number): boolean {
  return basis.some((vector, index) =>
    basis.some(
      (other, otherIndex) => Math.abs(dot(vector, other) - Number(index === otherIndex)) > tolerance
    )
  );
}

function projectedSeed(up: Vector, recordedUp: Vector): Vector {
  const seed: Vector = Math.abs(recordedUp[0]) > 0.9 ? [0, 0, 1] : [1, 0, 0];
  // The vector triple product computes the projection independently of the shader expression.
  return cross(up, cross(seed, up));
}

function getAxes(up: Vector, recordedUp: Vector, yaw: number): readonly [Vector, Vector, Vector] {
  const reference = unit(projectedSeed(up, recordedUp));
  const crossReference = cross(up, reference);
  const heading = vectorFrom(
    axis => Math.cos(yaw) * reference[axis] + Math.sin(yaw) * crossReference[axis]
  );
  return [heading, up, cross(up, heading)];
}

export function packReferenceBoxes(boxes: readonly ReferenceBox[]): Uint32Array {
  const words = new Uint32Array(boxes.length * BOX.strideWords);
  const floats = new Float32Array(words.buffer);
  boxes.forEach((box, row) => {
    const offset = row * BOX.strideWords;
    floats.set(box.center, offset + BOX.center);
    floats.set(box.size, offset + BOX.size);
    floats.set(box.up, offset + BOX.up);
    floats[offset + BOX.yaw] = box.yaw;
    floats[offset + BOX.confidence] = box.confidence;
    words[offset + BOX.supportPixelCount] = box.supportPixelCount;
    words[offset + BOX.status] = box.status;
    words[offset + BOX.classId] = box.classId;
    words[offset + BOX.objectId] = box.objectId;
    words[offset + BOX.flags] = box.flags;
  });
  return words;
}

export function unpackReferenceBoxes(words: Uint32Array): ReferenceBox[] {
  const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
  return Array.from({length: Math.floor(words.length / BOX.strideWords)}, (_, row) => {
    const offset = row * BOX.strideWords;
    return {
      center: vectorFrom(axis => floats[offset + BOX.center + axis]),
      size: vectorFrom(axis => floats[offset + BOX.size + axis]),
      up: vectorFrom(axis => floats[offset + BOX.up + axis]),
      yaw: floats[offset + BOX.yaw],
      confidence: floats[offset + BOX.confidence],
      supportPixelCount: words[offset + BOX.supportPixelCount],
      status: words[offset + BOX.status],
      classId: words[offset + BOX.classId],
      objectId: words[offset + BOX.objectId],
      flags: words[offset + BOX.flags]
    };
  });
}

/** Float64 geometry on the encoded inputs, with an independent row-wise pose implementation. */
export function transformReferenceBoxes(
  boxes: readonly ReferenceBox[],
  poses: Float32Array,
  poseIndices?: Uint32Array,
  tolerance = Math.fround(GPU_POSE_RIGIDITY_TOLERANCE)
): ReferenceBox[] {
  return boxes.map((box, index) => {
    const withheldFrame = (flags: number): ReferenceBox => ({
      ...box,
      center: MISSING,
      up: MISSING,
      yaw: NaN,
      flags: box.flags | flags
    });
    if (
      !Number.isFinite(tolerance) ||
      tolerance < MINIMUM_RIGIDITY_TOLERANCE ||
      tolerance > MAXIMUM_RIGIDITY_TOLERANCE
    ) {
      return withheldFrame(BOX_FLAGS.invalidParameters);
    }
    const offset = (poseIndices?.[index] ?? 0) * GPU_POSE_RECORD_LAYOUT.wordCount;
    if (offset >= poses.length) return withheldFrame(TRANSFORM_FLAGS.invalidPose);
    const rows = AXES.map(row =>
      vectorFrom(column => poses[offset + row * GPU_POSE_RECORD_LAYOUT.rowStride + column])
    );
    const columns = AXES.map(column => vectorFrom(row => rows[row][column]));
    const translation = vectorFrom(
      row => poses[offset + row * GPU_POSE_RECORD_LAYOUT.rowStride + 3]
    );
    if (!rows.every(bounded) || !bounded(translation))
      return withheldFrame(TRANSFORM_FLAGS.invalidPose);
    // Check the volume as well as angles and lengths. An orthogonal reflection has volume −1.
    const signedVolume = dot(cross(rows[0], rows[1]), rows[2]);
    const nonRigid =
      Math.abs(signedVolume - 1) > tolerance ||
      hasGramError(rows, tolerance) ||
      hasGramError(columns, tolerance);
    const flags = box.flags | (nonRigid ? TRANSFORM_FLAGS.nonRigidTransform : 0);
    if (!bounded(box.up) || !usableDirection(box.up)) {
      return usableStatus(box)
        ? withheldFrame(flags | BOX_FLAGS.uncertifiedGeometry)
        : {...box, flags};
    }
    const sourceUp = unit(box.up);
    const rotate = (value: Vector) => vectorFrom(axis => dot(rows[axis], value));
    const rotatedUp = rotate(sourceUp);
    if (!usableDirection(rotatedUp)) return withheldFrame(flags | TRANSFORM_FLAGS.invalidPose);
    const up = unit(rotatedUp);
    if (!usableStatus(box)) return {...box, up, flags};
    if (
      !bounded(box.center) ||
      !bounded(box.size) ||
      box.size.some(extent => extent <= 0) ||
      !(box.yaw >= Math.fround(-Math.PI / 2) && box.yaw <= MAXIMUM_YAW) ||
      directionLength(projectedSeed(sourceUp, box.up)) < 2 ** -20
    ) {
      return {...box, center: MISSING, yaw: NaN, up, flags: flags | BOX_FLAGS.uncertifiedGeometry};
    }
    const [sourceHeading] = getAxes(sourceUp, box.up, box.yaw);
    const rotatedHeading = rotate(sourceHeading);
    const horizontalLength = directionLength(cross(up, rotatedHeading));
    if (
      horizontalLength < OBJECT_BOX_TRANSFORM_MINIMUM_DIRECTION_LENGTH ||
      horizontalLength <=
        OBJECT_BOX_TRANSFORM_MINIMUM_HEADING_SINE * directionLength(rotatedHeading)
    ) {
      return {...box, center: MISSING, yaw: NaN, up, flags: flags | TRANSFORM_FLAGS.invalidPose};
    }
    const [zeroYaw, , across] = getAxes(up, up, 0);
    const angle = Math.atan2(dot(rotatedHeading, across), dot(rotatedHeading, zeroYaw));
    const axialYaw =
      angle >= Math.PI / 2 ? angle - Math.PI : angle < -Math.PI / 2 ? angle + Math.PI : angle;
    const yaw = Math.min(MAXIMUM_YAW, axialYaw);
    const center = vectorFrom(axis => dot(rows[axis], box.center) + translation[axis]);
    return {...box, center, up, yaw, flags};
  });
}

function getCorners(box: ReferenceBox): Vector[] {
  const axes = getAxes(unit(box.up), box.up, box.yaw);
  const corners: Vector[] = [];
  for (const headingSign of [-1, 1]) {
    for (const upSign of [-1, 1]) {
      for (const acrossSign of [-1, 1]) {
        corners.push(
          vectorFrom(
            axis =>
              box.center[axis] +
              0.5 *
                (headingSign * box.size[0] * axes[0][axis] +
                  upSign * box.size[1] * axes[1][axis] +
                  acrossSign * box.size[2] * axes[2][axis])
          )
        );
      }
    }
  }
  return corners;
}

/** Explicitly enumerates member corners in float64. The shader uses projected radii instead. */
export function mergeReferenceBoxes(boxes: readonly ReferenceBox[], capacity = boxes.length) {
  const groups = new Map<number, number[]>();
  const representatives: number[] = [];
  boxes.forEach((box, row) => {
    const eligible =
      usableStatus(box) && Number.isFinite(box.center[0]) && box.objectId !== GPU_BACKGROUND_LABEL;
    const group = eligible ? groups.get(box.objectId) : undefined;
    if (group) {
      group.push(row);
    } else {
      representatives.push(row);
      if (eligible) groups.set(box.objectId, [row]);
    }
  });
  const sourceRows = representatives.slice(0, capacity);
  const merged = sourceRows.map(row => {
    const first = boxes[row];
    const group = groups.get(first.objectId);
    if (!group || group[0] !== row || group.length === 1) return first;
    const members = group.map(member => boxes[member]);
    const support = members.reduce((sum, box) => sum + box.supportPixelCount, 0);
    const center = vectorFrom(
      axis =>
        members.reduce(
          (sum, box) => sum + box.center[axis] * (support ? box.supportPixelCount : 1),
          0
        ) / (support || members.length)
    );
    const axes = getAxes(unit(first.up), first.up, first.yaw);
    const corners = members.flatMap(getCorners);
    const size = vectorFrom(
      axis =>
        2 * Math.max(...corners.map(corner => Math.abs(dot(axes[axis], subtract(corner, center)))))
    );
    const status = Math.max(...members.map(box => box.status));
    const flags =
      members
        .slice(1)
        .reduce(
          (union, box) => union | (box.flags & ~BOX_FLAGS.approximation),
          first.flags | TRANSFORM_FLAGS.mergedApproximation
        ) | (support > MAXIMUM_SUPPORT ? TRANSFORM_FLAGS.supportCountSaturated : 0);
    return {
      ...first,
      center,
      size,
      status,
      supportPixelCount: Math.min(support, MAXIMUM_SUPPORT),
      flags
    };
  });
  return {
    boxes: merged,
    sourceRows,
    count: sourceRows.length,
    requiredCount: representatives.length,
    overflow: Number(representatives.length > capacity),
    approximation: Number(
      merged.some(
        box =>
          ((box.flags & BOX_FLAGS.approximation) !== 0 && box.up.every(Number.isFinite)) ||
          ((box.flags &
            (TRANSFORM_FLAGS.nonRigidTransform | TRANSFORM_FLAGS.mergedApproximation)) !==
            0 &&
            usableStatus(box) &&
            Number.isFinite(box.center[0]))
      )
    )
  };
}
