// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode, validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_PINHOLE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  pixelEdgeToCentre
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {SceneBuffers} from './scene-buffers';

export type Vector = [number, number, number];
export type ImageSize = {width: number; height: number};
export type GeometryFrame = {
  rgb: GraphDataView<'uint32'>;
  pointMap: GraphDataView<'float32x3'>;
  normals: GraphDataView<'float32x3'>;
  depth: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  labels: GraphDataView<'uint32'>;
};

export const ROOM_SIZE = {width: 320, height: 200};
export const BACKGROUND_LABEL = GPU_BACKGROUND_LABEL;
export const ROOM_OBJECTS = [
  {name: 'Table', classId: 0},
  {name: 'Left chair', classId: 1},
  {name: 'Right chair', classId: 1},
  {name: 'Lamp', classId: 2}
] as const;
export const ROOM_CLASSES = ['Table', 'Chair', 'Lamp'] as const;
export const ROOM_FOCAL_SCALE = 0.85;
export const ROOM_VERTICAL_OFFSET = 0.025;

export function getRoomIntrinsics({width, height}: ImageSize): [number, number, number, number] {
  const focal = width * ROOM_FOCAL_SCALE;
  const intrinsics = packGPUPinholeRecord({
    fx: focal,
    fy: focal,
    cx: pixelEdgeToCentre(width / 2),
    cy: pixelEdgeToCentre(height / 2) - focal * ROOM_VERTICAL_OFFSET
  });
  const {fx, fy, cx, cy} = GPU_PINHOLE_RECORD_LAYOUT;
  return [intrinsics[fx], intrinsics[fy], intrinsics[cx], intrinsics[cy]];
}

type Cuboid = {minimum: Vector; maximum: Vector; label: number; color: Vector};

function cuboid(minimum: Vector, maximum: Vector, label: number, color: Vector): Cuboid {
  return {minimum, maximum, label, color};
}

const WALL: Vector = [53, 73, 96];
const FLOOR: Vector = [105, 115, 136];
const TABLE: Vector = [225, 158, 91];
const CHAIR_LEFT: Vector = [83, 202, 188];
const CHAIR_RIGHT: Vector = [109, 163, 241];
const LAMP: Vector = [249, 219, 126];

function chair(left: number, front: number, label: number, color: Vector): Cuboid[] {
  const right = left + 0.78;
  const back = front + 0.68;
  return [
    cuboid([left, 0.98, front], [right, 1.1, back], label, color),
    cuboid([left, 0.45, back - 0.12], [right, 0.98, back], label, color),
    cuboid([left + 0.04, 1.1, front + 0.04], [left + 0.15, 1.55, back - 0.04], label, color),
    cuboid([right - 0.15, 1.1, front + 0.04], [right - 0.04, 1.55, back - 0.04], label, color)
  ];
}

/** Closed cuboid meshes in camera right/down/forward coordinates, in metres. */
export const ROOM_CUBOIDS: readonly Cuboid[] = [
  cuboid([-3.2, 1.55, 0.45], [3.2, 1.65, 8.1], BACKGROUND_LABEL, FLOOR),
  cuboid([-3.3, -2.45, 8], [3.3, 1.55, 8.1], BACKGROUND_LABEL, WALL),
  cuboid([-3.3, -2.45, 0.45], [-3.2, 1.55, 8], BACKGROUND_LABEL, WALL),
  cuboid([3.2, -2.45, 0.45], [3.3, 1.55, 8], BACKGROUND_LABEL, WALL),
  cuboid([-0.91, 0.35, 4.4], [0.91, 0.46, 5.61], 0, TABLE),
  cuboid([-0.81, 0.46, 4.51], [-0.7, 1.55, 5.49], 0, TABLE),
  cuboid([0.7, 0.46, 4.51], [0.81, 1.55, 5.49], 0, TABLE),
  ...chair(-2.03, 3.85, 1, CHAIR_LEFT),
  ...chair(1.29, 4.7, 2, CHAIR_RIGHT),
  cuboid([0.15, 0.28, 4.63], [0.58, 0.35, 5.06], 3, LAMP),
  cuboid([0.31, -0.28, 4.79], [0.42, 0.28, 4.9], 3, LAMP),
  cuboid([0.08, -0.61, 4.56], [0.66, -0.28, 5.13], 3, LAMP)
];

function packCuboids(): Uint32Array {
  // Three minimums, three maximums, one ID and one little-endian packed RGBA word.
  const words = new Uint32Array(ROOM_CUBOIDS.length * 8);
  const floats = new Float32Array(words.buffer);
  ROOM_CUBOIDS.forEach(({minimum, maximum, label, color}, index) => {
    const offset = index * 8;
    floats.set(minimum, offset);
    floats.set(maximum, offset + 3);
    words[offset + 6] = label;
    words[offset + 7] = color[0] | (color[1] << 8) | (color[2] << 16) | 0xff000000;
  });
  return words;
}

export function addRoomFrame(buffers: SceneBuffers, {width, height}: ImageSize): GeometryFrame {
  const operation = 'ask-the-scene-room';
  const maximumDimension = 512;
  validateCapacity(operation, 'width', width, 1, maximumDimension);
  validateCapacity(operation, 'height', height, 1, maximumDimension);
  const pixelCount = width * height;
  const meshes = buffers.view('room-cuboids', 'uint32', ROOM_CUBOIDS.length * 8, packCuboids());
  const rgb = buffers.view('room-rgb', 'uint32', pixelCount);
  const pointMap = buffers.view('room-points', 'float32x3', pixelCount);
  const depth = buffers.view('room-depth', 'float32', pixelCount);
  const normals = buffers.view('room-normals', 'float32x3', pixelCount);
  const validity = buffers.view('room-validity', 'uint32', pixelCount);
  const labels = buffers.view('room-instance-ids', 'uint32', pixelCount);
  const [focalX, focalY, centerX, centerY] = getRoomIntrinsics({width, height});

  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: operation,
      operation,
      workgroupSize: 64,
      invocationCount: pixelCount,
      constants: {
        WIDTH: width,
        CUBOID_COUNT: ROOM_CUBOIDS.length,
        BACKGROUND: GPU_BACKGROUND_LABEL,
        FOCAL_X: focalX,
        FOCAL_Y: focalY,
        CENTER_X: centerX,
        CENTER_Y: centerY
      },
      declarations: /* wgsl */ `
override WIDTH: u32;
override CUBOID_COUNT: u32;
override BACKGROUND: u32;
override FOCAL_X: f32;
override FOCAL_Y: f32;
override CENTER_X: f32;
override CENTER_Y: f32;
${GPU_CAMERA_GEOMETRY_WGSL}

fn readRoomVector(start: u32) -> vec3f {
  return vec3f(bitcast<f32>(meshes[start]), bitcast<f32>(meshes[start + 1u]),
    bitcast<f32>(meshes[start + 2u]));
}
`,
      bindings: [
        {name: 'meshes', view: meshes, type: 'u32', access: 'read'},
        {name: 'rgb', view: rgb, type: 'u32', access: 'read_write'},
        {name: 'points', view: pointMap, type: 'f32', access: 'read_write'},
        {name: 'depth', view: depth, type: 'f32', access: 'read_write'},
        {name: 'normals', view: normals, type: 'f32', access: 'read_write'},
        {name: 'validity', view: validity, type: 'u32', access: 'read_write'},
        {name: 'labels', view: labels, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let pixel = vec2f(f32(index % WIDTH), f32(index / WIDTH));
  let direction = unprojectPinhole(pixel, 1.0, array<f32, 4>(FOCAL_X, FOCAL_Y, CENTER_X, CENTER_Y));
  var distance = 1e20;
  var normal = vec3f(0.0);
  var label = BACKGROUND;
  var color = vec4f(0.0);
  // Intersect the fixed mesh list and at most six faces per mesh.
  for (var mesh = 0u; mesh < CUBOID_COUNT; mesh++) {
    let start = meshesOffset + mesh * 8u;
    let lower = readRoomVector(start);
    let upper = readRoomVector(start + 3u);
    for (var axis = 0u; axis < 3u; axis++) {
      if (abs(direction[axis]) < 1e-8) { continue; }
      for (var side = 0u; side < 2u; side++) {
        let face = select(lower[axis], upper[axis], side == 1u);
        let hitDepth = face / direction[axis];
        let firstOtherAxis = (axis + 1u) % 3u;
        let secondOtherAxis = (axis + 2u) % 3u;
        let hit = direction * hitDepth;
        if (hitDepth > 0.0 && hitDepth < distance &&
            hit[firstOtherAxis] >= lower[firstOtherAxis] &&
            hit[firstOtherAxis] <= upper[firstOtherAxis] &&
            hit[secondOtherAxis] >= lower[secondOtherAxis] &&
            hit[secondOtherAxis] <= upper[secondOtherAxis]) {
          distance = hitDepth;
          normal = vec3f(0.0);
          normal[axis] = select(-1.0, 1.0, side == 1u);
          label = meshes[start + 6u];
          color = unpack4x8unorm(meshes[start + 7u]);
        }
      }
    }
  }
  let valid = distance < 1e20;
  let position = select(vec3f(0.0), direction * distance, valid);
  let light = 0.78 + 0.22 * max(0.0, dot(normal, vec3f(-0.37, -0.72, -0.59)));
  rgb[rgbOffset + index] = pack4x8unorm(vec4f(color.rgb * light, color.a));
  depth[depthOffset + index] = select(0.0, distance, valid);
  validity[validityOffset + index] = select(0u, 1u, valid);
  labels[labelsOffset + index] = label;
  points[pointsOffset + 3u * index] = position.x;
  points[pointsOffset + 3u * index + 1u] = position.y;
  points[pointsOffset + 3u * index + 2u] = position.z;
  normals[normalsOffset + 3u * index] = normal.x;
  normals[normalsOffset + 3u * index + 1u] = normal.y;
  normals[normalsOffset + 3u * index + 2u] = normal.z;`
    })
  );

  return {rgb, pointMap, normals, depth, validity, labels};
}
