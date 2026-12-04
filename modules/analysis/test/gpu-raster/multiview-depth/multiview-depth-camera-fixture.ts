// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MultiviewDepthCameraConditioning} from '../../../src/raster-analysis/multiview-depth/multiview-depth-camera-conditioning';

export function makeDepthCameraFixture() {
  // Camera centers (1, 2, 3) and (-2, 5, -4), with +90° about Z and 180° about X.
  // View 1 has an image and no calibration. The nonzero mask values both keep a view.
  const intrinsics = [
    21,
    0,
    18,
    0,
    28,
    15,
    0,
    0,
    1,
    ...new Array<number>(9).fill(NaN),
    42,
    0,
    21,
    0,
    7,
    14,
    0,
    0,
    1
  ];
  const extrinsics = [
    0,
    1,
    0,
    -2,
    -1,
    0,
    0,
    1,
    0,
    0,
    1,
    -3,
    ...new Array<number>(12).fill(NaN),
    1,
    0,
    0,
    2,
    0,
    -1,
    0,
    5,
    0,
    0,
    -1,
    -4
  ];
  const cameraToWorld = [
    0,
    -1,
    0,
    1,
    1,
    0,
    0,
    2,
    0,
    0,
    1,
    3,
    ...new Array<number>(12).fill(NaN),
    1,
    0,
    0,
    -2,
    0,
    -1,
    0,
    5,
    0,
    0,
    -1,
    -4
  ];
  // Width 42, height 28. Half of each axis divided by its own focal length.
  const expectedPoses = [
    [1, 2, 3, 0, 0, Math.SQRT1_2, Math.SQRT1_2, 2 * Math.atan(0.5), Math.PI / 2],
    [-2, 5, -4, 1, 0, 0, 0, 2 * Math.atan(2), 2 * Math.atan(0.5)]
  ];
  const cameraConditioning = {
    intrinsics,
    extrinsics,
    extrinsicDirection: 'world-to-camera',
    mask: [7, 0, 1]
  } satisfies MultiviewDepthCameraConditioning;
  return {cameraConditioning, cameraToWorld, expectedPoses};
}
