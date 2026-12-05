// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  composePoseRecords,
  invertPoseRecord,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  transformPosePoint,
  unprojectPinhole
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';

export type Position = [number, number, number];
export type Camera = {
  name: string;
  offsetMilliseconds: number;
  jitterMilliseconds: number;
  dropPeriod: number;
  origin: Position;
  right: Position;
  down: Position;
  forward: Position;
};
export type Bounds = {minimum: Position; maximum: Position; label: number};

export const IMAGE = {width: 64, height: 48, focal: 45, column: 31.5, row: 23.5};
export const PINHOLE = {
  focalLengthX: IMAGE.focal,
  focalLengthY: IMAGE.focal,
  principalPointX: IMAGE.column,
  principalPointY: IMAGE.row
};
export const PINHOLE_RECORD = packGPUPinholeRecord({
  fx: IMAGE.focal,
  fy: IMAGE.focal,
  cx: IMAGE.column,
  cy: IMAGE.row
});
export const PIXELS = IMAGE.width * IMAGE.height;
export const FRAME_COUNT = 120;
export const STEP_MILLISECONDS = 1000 / 12;
export const MAXIMUM_SKEW_MILLISECONDS = 14;
export const MAP = {width: 16, height: 16, minimum: -6, cellSize: 0.75};
export const CELL_COUNT = MAP.width * MAP.height;
export const VOLUME = {width: 32, height: 32, levels: 12, minimum: -6, voxelSize: 0.375};
export const ROUTE_SOURCE = 4 + 3 * MAP.width;
export const DEFAULT_GOAL = 11 + 10 * MAP.width;
export const TRACK_CAPACITY = 2;
export const BACKGROUND_LABEL = GPU_BACKGROUND_LABEL;
export const FLOOR_LABEL = 3;
export const STRUCTURE_LABEL = 4;
export const CLASS_NAME = 'cart';
export const RIG_SPATIAL_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
} as const;

export const FIXTURES: Bounds[] = [
  {minimum: [-0.6, -1.25, 0], maximum: [0.6, 1.25, 2.1], label: STRUCTURE_LABEL},
  {minimum: [-6.1, -6.1, 0], maximum: [-5.94, 6.1, 3.6], label: STRUCTURE_LABEL},
  {minimum: [5.94, -6.1, 0], maximum: [6.1, 6.1, 3.6], label: STRUCTURE_LABEL},
  {minimum: [-6.1, -6.1, 0], maximum: [6.1, -5.94, 3.6], label: STRUCTURE_LABEL},
  {minimum: [-6.1, 5.94, 0], maximum: [6.1, 6.1, 3.6], label: STRUCTURE_LABEL}
];

export const CALIBRATION_POINTS: Position[] = [
  [-1.4, -1.9, 0.9],
  [1.3, -1.9, 0.9],
  [-1.0, 0.4, 1.7],
  [1.8, 1.3, 0.3],
  [0.3, -0.5, 1.4],
  [-1.4, 1.3, 1.1],
  [1.1, 0.0, 1.95],
  [0.45, 0.9, 0.48]
];

export function dot(first: Position, second: Position): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

export function difference(first: Position, second: Position): Position {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function cross(first: Position, second: Position): Position {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function normalize(vector: Position): Position {
  const length = Math.hypot(...vector);
  return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function makeCamera(
  name: string,
  offsetMilliseconds: number,
  jitterMilliseconds: number,
  dropPeriod: number,
  origin: Position,
  lookAt: Position
): Camera {
  const forward = normalize(difference(lookAt, origin));
  const right = normalize(cross(forward, [0, 0, 1]));
  return {
    name,
    offsetMilliseconds,
    jitterMilliseconds,
    dropPeriod,
    origin,
    right,
    down: cross(forward, right),
    forward
  };
}

export const CAMERAS: readonly Camera[] = [
  makeCamera('North', 18, 3, 19, [-2.6, 5.15, 3.15], [0, 0.2, 0.25]),
  makeCamera('East', -25, -5, 13, [5.2, 1.8, 3.1], [-0.1, 0, 0.25]),
  makeCamera('South', 42, 9, 17, [2.55, -5.1, 3.2], [0, -0.2, 0.25]),
  makeCamera('West', -33, -7, 11, [-5.2, -1.65, 3.05], [0.1, 0, 0.25])
];

export function cameraToWorld(camera: Camera): Float32Array {
  return packGPUPoseRecord(
    [0, 1, 2].flatMap(axis => [
      camera.right[axis],
      camera.down[axis],
      camera.forward[axis],
      camera.origin[axis]
    ])
  );
}

export function worldToCamera(camera: Camera, point: Position): Position {
  return [...transformPosePoint(invertPoseRecord(cameraToWorld(camera)), point)];
}

export function ray(camera: Camera, column: number, row: number): Position {
  const direction = unprojectPinhole([column, row], 1, PINHOLE_RECORD);
  return [0, 1, 2].map(
    axis =>
      camera.forward[axis] + direction[0] * camera.right[axis] + direction[1] * camera.down[axis]
  ) as Position;
}

export function viewAToViewB(first: Camera, second: Camera): Float32Array {
  return packGPUPoseRecord(
    composePoseRecords(cameraToWorld(first), invertPoseRecord(cameraToWorld(second)))
  );
}

export function getBoxes(timeMilliseconds: number): Bounds[] {
  const phase = (timeMilliseconds / (FRAME_COUNT * STEP_MILLISECONDS)) * Math.PI * 2;
  const first = [-4.1 * Math.cos(phase), -2.05 + 0.26 * Math.sin(phase), 0] as const;
  const second = [3.85 * Math.cos(phase + 0.18), 2.1, 0] as const;
  return [
    {
      minimum: [first[0] - 0.43, first[1] - 0.37, 0],
      maximum: [first[0] + 0.43, first[1] + 0.37, 0.95],
      label: 0
    },
    {
      minimum: [second[0] - 0.4, second[1] - 0.4, 0],
      maximum: [second[0] + 0.4, second[1] + 0.4, 1.25],
      label: 1
    },
    ...FIXTURES
  ];
}
