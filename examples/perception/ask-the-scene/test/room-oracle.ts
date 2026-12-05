// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ROOM_CUBOIDS,
  ROOM_FOCAL_SCALE,
  ROOM_VERTICAL_OFFSET,
  type ImageSize,
  type Vector
} from '../src/room';

/** Intersect parametric slab intervals in float64. The shader intersects six faces explicitly. */
export function intersectRoomOnCPU(size: ImageSize, column: number, row: number) {
  const focal = size.width * ROOM_FOCAL_SCALE;
  const ray: Vector = [
    (column + 0.5 - size.width / 2) / focal,
    (row + 0.5 - size.height / 2) / focal + ROOM_VERTICAL_OFFSET,
    1
  ];
  let result: {depth: number; normal: Vector; label: number; position: Vector} | undefined;
  cuboids: for (const solid of ROOM_CUBOIDS) {
    let entry = -Infinity;
    let exit = Infinity;
    let entryAxis = 0;
    let exitAxis = 0;
    for (let axis = 0; axis < 3; axis++) {
      const component = ray[axis];
      if (component === 0) {
        if (solid.minimum[axis] > 0 || solid.maximum[axis] < 0) {
          continue cuboids;
        }
        continue;
      }
      const minimum = solid.minimum[axis] / component;
      const maximum = solid.maximum[axis] / component;
      const near = Math.min(minimum, maximum);
      const far = Math.max(minimum, maximum);
      if (near > entry) {
        entry = near;
        entryAxis = axis;
      }
      if (far < exit) {
        exit = far;
        exitAxis = axis;
      }
    }
    if (entry > exit || exit <= 0) continue;
    const depth = entry > 0 ? entry : exit;
    if (result && depth >= result.depth) continue;
    const normal: Vector = [0, 0, 0];
    const axis = entry > 0 ? entryAxis : exitAxis;
    normal[axis] = (entry > 0 ? -1 : 1) * Math.sign(ray[axis]);
    result = {depth, normal, label: solid.label, position: [ray[0] * depth, ray[1] * depth, depth]};
  }
  return result;
}

export const FIXTURE_IMAGE_SIZE = {width: 96, height: 60};
export const ODD_WIDTH_MISS = {size: {width: 97, height: 61}, column: 48, row: 0};

/** Coordinates selected by hand from the camera equations and the room's cuboid limits. */
export const PROBES = [
  {column: 48, row: 29, label: 0xffffffff, depth: 8, normal: [0, 0, -1]},
  {column: 48, row: 35, label: 0, depth: 4.4, normal: [0, 0, -1]},
  {column: 13, row: 47, label: 1, depth: 0.98 / (17.5 / 81.6 + 0.025), normal: [0, -1, 0]},
  {column: 74, row: 44, label: 2, depth: 0.98 / (14.5 / 81.6 + 0.025), normal: [0, -1, 0]},
  {column: 55, row: 22, label: 3, depth: 4.56, normal: [0, 0, -1]},
  {column: 48, row: 55, label: 0xffffffff, depth: 1.55 / (25.5 / 81.6 + 0.025), normal: [0, -1, 0]},
  {column: 48, row: 0, label: 0xffffffff, depth: 0, normal: [0, 0, 0]}
] as const;
