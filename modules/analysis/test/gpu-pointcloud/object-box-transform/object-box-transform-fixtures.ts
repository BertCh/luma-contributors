// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_BACKGROUND_LABEL} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPU_OBJECT_BOX_FLAGS as BOX_FLAGS,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {
  ONE_SIDED_POSE,
  ONE_SIDED_POSE_TRANSPOSE
} from '../../analysis-core/contracts-camera-geometry/camera-geometry-oracle';
import {packReferenceBoxes, type ReferenceBox} from './object-box-transform-reference';

import {createSeededRandom} from '../../utils/wgsl-module-harness';

export const IDENTITY_POSE = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);

export const TRANSLATED_QUARTER_TURN = new Float32Array([0, -1, 0, 10, 1, 0, 0, 20, 0, 0, 1, 30]);

export const DOUBLE_X_POSE = new Float32Array([2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);

// Source heading +X and up −Y become (64,64,0) and (1,1,0), respectively.
const COLLINEAR_HEADING_POSE = [64, -1, 0, 0, 64, -1, 0, 0, 0, 0, 1, 0] as const;

export const SMALL_ROTATION_PERTURBATION = 2 ** -13;
export const SMALL_ROTATION_RESIDUAL_POSE = new Float32Array([
  1,
  -SMALL_ROTATION_PERTURBATION,
  0,
  0,
  SMALL_ROTATION_PERTURBATION,
  1,
  0,
  0,
  0,
  0,
  1,
  0
]);

export function makeBox(overrides: Partial<ReferenceBox> = {}): ReferenceBox {
  return {
    center: [1, 2, 3],
    size: [4, 2, 1],
    yaw: Math.PI / 4,
    up: [0, -1, 0],
    supportPixelCount: 11,
    status: BOX_STATUS.ok,
    confidence: 0.75,
    classId: 47,
    objectId: 0,
    flags: 0,
    ...overrides
  };
}

function makeFailedBox(): ReferenceBox {
  return makeBox({
    center: [NaN, NaN, NaN],
    size: [NaN, NaN, NaN],
    yaw: NaN,
    status: BOX_STATUS.tooFewPoints,
    supportPixelCount: 2,
    confidence: 0
  });
}

export function makeTransformFixture() {
  const poses = new Float32Array([
    ...IDENTITY_POSE,
    ...TRANSLATED_QUARTER_TURN,
    // Small X scale drift: rigidity error ~0.001, between loose and strict replay tolerances.
    1.0005,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    // Orthogonal reflection, distinguishable from rotation by its determinant.
    -1,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    // Direction collapses with yaw zero. The up direction is still defined.
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    1,
    0,
    0,
    NaN,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    // A shear changes up and introduces a component of heading along the transformed up.
    1,
    0.25,
    0,
    2,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    ...COLLINEAR_HEADING_POSE,
    ...ONE_SIDED_POSE,
    ...ONE_SIDED_POSE_TRANSPOSE,
    ...SMALL_ROTATION_RESIDUAL_POSE
  ]);
  const poseIndices = new Uint32Array([
    1,
    0,
    2,
    3,
    4,
    GPU_BACKGROUND_LABEL,
    1,
    5,
    6,
    0,
    7,
    8,
    9,
    10
  ]);
  const boxes = packReferenceBoxes([
    makeBox({status: BOX_STATUS.partial, flags: BOX_FLAGS.touchesImageBorder}),
    makeBox({objectId: 8}),
    makeBox(),
    makeBox(),
    makeBox({yaw: 0}),
    makeBox(),
    makeFailedBox(),
    makeBox(),
    makeBox(),
    makeBox({size: [4, 0, 1]}),
    makeBox({yaw: 0}),
    makeBox(),
    makeBox(),
    makeBox()
  ]);
  return {poses, poseIndices, boxes, objectCount: poseIndices.length};
}

export function makeMergeFixture() {
  const boxes = packReferenceBoxes([
    makeBox({center: [0, 0, 0], size: [2, 2, 2], yaw: 0, supportPixelCount: 1}),
    makeBox({center: [0, 0, 0], size: [2, 2, 2], yaw: 0, supportPixelCount: 0, objectId: 8}),
    makeBox({
      center: [1, 0, 0],
      size: [2, 4, 6],
      yaw: -Math.PI / 2,
      supportPixelCount: 3,
      status: BOX_STATUS.partial,
      flags: BOX_FLAGS.touchesImageBorder | BOX_FLAGS.approximation,
      classId: 233,
      confidence: 0.5
    }),
    makeFailedBox(),
    makeBox({
      center: [2, 0, 0],
      size: [2, 2, 2],
      yaw: Math.PI / 4,
      supportPixelCount: 0,
      objectId: 8
    }),
    makeBox({objectId: GPU_BACKGROUND_LABEL}),
    makeBox({objectId: GPU_BACKGROUND_LABEL}),
    makeBox({yaw: 0})
  ]);
  const poses = new Float32Array([
    ...IDENTITY_POSE,
    1,
    0,
    0,
    5,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    ...COLLINEAR_HEADING_POSE
  ]);
  const poseIndices = new Uint32Array([0, 0, 1, 0, 0, 0, 0, 2]);
  return {boxes, objectCount: poseIndices.length, poses, poseIndices};
}

export function makeWeightedCenterFixture() {
  const unsupported = makeBox({center: [65536, 0, 0], yaw: 0, supportPixelCount: 0, objectId: 17});
  const supported = makeBox({center: [2 ** -10, 0, 0], yaw: 0, supportPixelCount: 1, objectId: 17});
  const boxes = packReferenceBoxes([
    unsupported,
    supported,
    {...supported, objectId: 18},
    {...unsupported, objectId: 18}
  ]);
  return {boxes, objectCount: 4};
}

export function makeSeededTransformPairs() {
  const random = createSeededRandom(0x24dfba79);
  const quantized = (scale: number) => Math.floor(random() * scale) / 8;
  const pairs = Array.from({length: 24}, (_, objectId) => {
    const first = makeBox({
      objectId,
      center: [2 + quantized(48), -3 + quantized(19), 4 + quantized(45)],
      size: [2 + quantized(16), 0.5 + quantized(8), 1 + quantized(9)],
      yaw: 0,
      supportPixelCount: 1
    });
    const second = makeBox({
      ...first,
      center: [first.center[0] + 1 + quantized(20), first.center[1] - 0.5, first.center[2] + 0.25],
      supportPixelCount: 3
    });
    return [first, second] as const;
  });
  const boxes = pairs.flat();
  // The quarter turn sends +X to +Y and +Y to -X. Record extents stay in local-axis order.
  const targetCenter = ([first, second, third]: ReferenceBox['center']): ReferenceBox['center'] => [
    10 - second,
    20 + first,
    30 + third
  ];
  const expected = boxes.map(box => ({
    ...box,
    center: targetCenter(box.center)
  }));
  const fused = pairs.map(([first, second]) => ({
    center: targetCenter(
      first.center.map(
        (component, axis) => (component + 3 * second.center[axis]) / 4
      ) as unknown as ReferenceBox['center']
    ),
    size: first.size.map(
      (extent, axis) => extent + 1.5 * Math.abs(first.center[axis] - second.center[axis])
    ),
    supportPixelCount: 4
  }));
  return {boxes, expected, fused};
}
