// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {
  composePoseRecords,
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL,
  invertPoseRecord,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  pixelEdgeToCentre,
  type GPUPinholeIntrinsics
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  getGPUVideoFrameTensorIntrinsics,
  getGPUVideoFrameTensorPlan
} from '../../../../modules/analysis/src/raster-analysis/video-frame-tensor/index';

export const WALKAROUND_ID = 'walkaround';
// Fixed working sets keep replay and the integration test independent of device limits.
export const IMAGE = {width: 160, height: 96, focalLength: 100};
export const IMAGE_GRID = {
  width: IMAGE.width,
  height: IMAGE.height,
  affine: [1, 0, 0, 0, 1, 0] as const,
  pixelInterpretation: 'point' as const
};
export const INTRINSICS = {
  fx: IMAGE.focalLength,
  fy: IMAGE.focalLength,
  cx: pixelEdgeToCentre(IMAGE.width / 2),
  cy: pixelEdgeToCentre(IMAGE.height / 2)
};
export const PINHOLE = packGPUPinholeRecord(INTRINSICS, WALKAROUND_ID);
export const WALKAROUND_VIDEO_TENSOR_SETTINGS = {
  preset: 'custom',
  layout: 'NCHW',
  dtype: 'float32',
  tensorSize: [IMAGE.width, IMAGE.height],
  resizeMode: 'center-crop'
} as const;
export const PIXELS = IMAGE.width * IMAGE.height;
// Buffer-to-texture copies require 256-byte row alignment. Ignore the padding columns.
export const REPLAY_ROW_WORDS = Math.ceil((IMAGE.width * 4) / 256) * (256 / 4);
export const REPLAY_RATE = 30;
export const REPLAY_FRAMES = 360;
export const DEPTH_INTERVAL = 6;
export const MAXIMUM_VIDEO_AXIS = 4096;
export const VOLUME = {
  dimensions: [32, 12, 32] as const,
  origin: [-4, -1.5, -1] as const,
  cellSize: 0.25
};
export const VOXELS = VOLUME.dimensions.reduce((product, size) => product * size, 1);
export const MAP = {
  width: VOLUME.dimensions[0],
  height: VOLUME.dimensions[2],
  affine: [VOLUME.cellSize, 0, VOLUME.origin[0], 0, VOLUME.cellSize, VOLUME.origin[2]] as const
};
export const MAP_CELLS = MAP.width * MAP.height;
export const NO_CELL = 0xffffffff;

type Position = readonly [number, number, number];

/** Match the scripted map kernel's float32 subtraction before flooring each grid axis. */
export function getScriptedRouteCell(position: Position): number {
  const [x, , z] = position;
  const column = Math.floor(Math.fround(Math.fround(x) - VOLUME.origin[0]) / VOLUME.cellSize);
  const row = Math.floor(Math.fround(Math.fround(z) - VOLUME.origin[2]) / VOLUME.cellSize);
  return column >= 0 && column < MAP.width && row >= 0 && row < MAP.height
    ? row * MAP.width + column
    : NO_CELL;
}

// World axes match the initial pinhole: +X right, +Y down, +Z forward. All lengths are metres.
export const OBJECTS = [
  {
    name: 'Coral crate',
    minimum: [-1.48, 0.14, 2.35],
    maximum: [-0.62, 1.25, 3.16],
    color: [0.96, 0.36, 0.23]
  },
  {
    name: 'Jade plinth',
    minimum: [0.56, -0.24, 3.12],
    maximum: [1.31, 1.25, 3.8],
    color: [0.2, 0.77, 0.63]
  },
  {
    name: 'Ochre cabinet',
    minimum: [-0.6, -0.47, 4.63],
    maximum: [0.28, 1.25, 5.23],
    color: [0.93, 0.68, 0.23]
  }
] as const;
const ROOM: {minimum: Position; maximum: Position} = {
  minimum: [-3.7, -1.4, -1.6],
  maximum: [3.7, 1.25, 6.75]
};

export type ReplayCamera = {position: Position; yaw: number};

export function getReplayCamera(frameIndex: number): ReplayCamera {
  validateCapacity(WALKAROUND_ID, 'frameIndex', frameIndex, 0, REPLAY_FRAMES - 1);
  const progress = frameIndex / (REPLAY_FRAMES - 1);
  return {
    position: [0.72 * Math.sin(progress * Math.PI * 2), 0, progress * 1.65],
    yaw: 0.29 * Math.sin(progress * Math.PI * 2)
  };
}

export function validateVideoDimensions(width: number, height: number): void {
  validateCapacity(WALKAROUND_ID, 'video.width', width, 1, MAXIMUM_VIDEO_AXIS);
  validateCapacity(WALKAROUND_ID, 'video.height', height, 1, MAXIMUM_VIDEO_AXIS);
}

/** Calibration is in the displayed, aspect-corrected and oriented source raster before tensor crop. */
export function getWalkaroundVideoIntrinsics({
  width,
  height,
  displayIntrinsics
}: {
  width: number;
  height: number;
  displayIntrinsics?: GPUPinholeIntrinsics;
}): GPUPinholeIntrinsics {
  validateVideoDimensions(width, height);
  if (!displayIntrinsics) return INTRINSICS;
  packGPUPinholeRecord(displayIntrinsics, WALKAROUND_ID);
  const plan = getGPUVideoFrameTensorPlan(
    [width, height],
    WALKAROUND_VIDEO_TENSOR_SETTINGS,
    WALKAROUND_ID
  );
  const intrinsics = getGPUVideoFrameTensorIntrinsics(plan.cropTransform, displayIntrinsics);
  packGPUPinholeRecord(intrinsics, WALKAROUND_ID);
  return intrinsics;
}

export function packReplayCameraToWorld(camera: ReplayCamera): Float32Array {
  const cosine = Math.cos(camera.yaw);
  const sine = Math.sin(camera.yaw);
  return packGPUPoseRecord(
    [
      cosine,
      0,
      sine,
      camera.position[0],
      0,
      1,
      0,
      camera.position[1],
      -sine,
      0,
      cosine,
      camera.position[2]
    ],
    WALKAROUND_ID
  );
}

/** Row-major transform from the source pinhole into the current pinhole. */
export function packReplayRelativeTransform(
  previous: ReplayCamera,
  current: ReplayCamera
): Float32Array {
  return packGPUPoseRecord(
    composePoseRecords(
      packReplayCameraToWorld(previous),
      invertPoseRecord(packReplayCameraToWorld(current))
    ),
    WALKAROUND_ID
  );
}

function vector(position: Position): string {
  return `vec3f(${position.map(value => value.toFixed(5)).join(', ')})`;
}

export const IMAGE_WGSL = /* wgsl */ `
${GPU_CAMERA_GEOMETRY_WGSL}
const BACKGROUND_LABEL = ${GPU_BACKGROUND_LABEL}u;
const IMAGE_WIDTH = ${IMAGE.width}u;
const IMAGE_HEIGHT = ${IMAGE.height}u;
const PIXELS = IMAGE_WIDTH * IMAGE_HEIGHT;
const PINHOLE = array<f32, 4>(${Array.from(PINHOLE, word => word.toFixed(5)).join(', ')});

fn pixelAt(index: u32) -> vec2f {
  return vec2f(f32(index % IMAGE_WIDTH), f32(index / IMAGE_WIDTH));
}
fn rayAt(pixel: vec2f) -> vec3f {
  return unprojectPinhole(pixel, 1.0, PINHOLE);
}
fn projectPixel(point: vec3f) -> vec2f {
  return projectPinhole(point, PINHOLE);
}
fn insideImage(pixel: vec2f) -> bool {
  return all(pixel >= vec2f(-0.5)) && all(pixel < vec2f(f32(IMAGE_WIDTH), f32(IMAGE_HEIGHT)) - 0.5);
}
fn nearestPixelIndex(pixel: vec2f) -> u32 {
  let cell = vec2u(floor(pixel + 0.5));
  return cell.y * IMAGE_WIDTH + cell.x;
}
fn isDisplacementInImage(pixel: vec2i, displacement: vec2f) -> bool {
  let firstEdge = vec2f(-pixel) - 0.5;
  let endEdge = vec2f(vec2i(i32(IMAGE_WIDTH), i32(IMAGE_HEIGHT)) - pixel) - 0.5;
  return all(displacement >= firstEdge) && all(displacement < endEdge);
}
// Odometry's coordinate port needs a float32 endpoint. The caller has already
// admitted the displacement, so round an upper-edge tie back inside that pixel.
fn liveDisplacedPosition(pixel: vec2f, displacement: vec2f) -> vec2f {
  let upperEdge = vec2f(f32(IMAGE_WIDTH), f32(IMAGE_HEIGHT)) - 0.5;
  let insideUpperEdge = bitcast<vec2f>(bitcast<vec2u>(upperEdge) - vec2u(1u));
  return min(pixel + displacement, insideUpperEdge);
}
// Round the offset before adding the integer centre to preserve float32 values
// immediately on either side of a half-pixel edge (also at nonzero columns).
fn displacedPixelIndex(index: u32, displacement: vec2f) -> u32 {
  let pixel = vec2i(i32(index % IMAGE_WIDTH), i32(index / IMAGE_WIDTH));
  if (!isDisplacementInImage(pixel, displacement)) { return PIXELS; }
  let lower = floor(displacement);
  let stepUp = select(vec2i(0), vec2i(1), displacement >= lower + vec2f(0.5));
  let cell = vec2u(pixel + vec2i(lower) + stepUp);
  return cell.x + IMAGE_WIDTH * cell.y;
}
fn validDepth(depth: f32) -> bool {
  return depth >= 0.12 && depth <= 12.0;
}
fn rotateYaw(point: vec3f, yaw: f32) -> vec3f {
  let cosine = cos(yaw);
  let sine = sin(yaw);
  return vec3f(cosine * point.x + sine * point.z, point.y, -sine * point.x + cosine * point.z);
}
`;

export const MAP_WGSL = /* wgsl */ `
const GRID = vec3u(${VOLUME.dimensions.map(size => `${size}u`).join(', ')});
const GRID_ORIGIN = ${vector(VOLUME.origin)};
const CELL_SIZE = ${VOLUME.cellSize};
const NO_CELL = 0xffffffffu;
fn mapIndex(world: vec3f) -> u32 {
  let cell = vec2i(floor((world.xz - GRID_ORIGIN.xz) / CELL_SIZE));
  if (any(cell < vec2i(0)) || any(cell >= vec2i(GRID.xz))) { return NO_CELL; }
  return u32(cell.x) + GRID.x * u32(cell.y);
}
`;

export const SCENE_WGSL = /* wgsl */ `
struct WalkaroundHit {
  depth: f32,
  label: u32,
  color: vec3f
}

// Branch per axis before division so an axis-parallel ray on a slab face stays defined.
fn intersectSlabs(origin: vec3f, direction: vec3f, minimum: vec3f, maximum: vec3f) -> vec2f {
  var first = -1e6;
  var last = 1e6;
  for (var axis = 0u; axis < 3u; axis++) {
    if (abs(direction[axis]) < 1e-8) {
      if (origin[axis] < minimum[axis] || origin[axis] > maximum[axis]) {
        return vec2f(1.0, -1.0);
      }
    } else {
      let lower = (minimum[axis] - origin[axis]) / direction[axis];
      let upper = (maximum[axis] - origin[axis]) / direction[axis];
      first = max(first, min(lower, upper));
      last = min(last, max(lower, upper));
    }
  }
  return vec2f(first, last);
}

fn traceRoom(origin: vec3f, direction: vec3f) -> WalkaroundHit {
  let room = intersectSlabs(origin, direction, ${vector(ROOM.minimum)}, ${vector(ROOM.maximum)});
  var hit = WalkaroundHit(room.y, BACKGROUND_LABEL, vec3f(0.44, 0.54, 0.66));
  ${OBJECTS.map(
    (object, index) => /* wgsl */ `{
    let box = intersectSlabs(origin, direction, ${vector(object.minimum)}, ${vector(object.maximum)});
    if (box.x >= 0.12 && box.x <= box.y && box.x < hit.depth) {
      hit = WalkaroundHit(box.x, ${index}u, ${vector(object.color)});
    }
  }`
  ).join('\n')}
  let world = origin + direction * hit.depth;
  // World-space texture preserves correspondence across image frames.
  let stripe = sin(world.x * 23.0) * sin(world.z * 19.0 + world.y * 21.0);
  let tile = (i32(floor(world.x * 2.0) + floor(world.y * 2.0) + floor(world.z * 2.0)) & 1) != 0;
  var base = hit.color;
  if (hit.label == BACKGROUND_LABEL && world.y > 1.249) { base = vec3f(0.27, 0.35, 0.43); }
  hit.color = clamp(base * (select(0.8, 1.0, tile) + 0.075 * stripe), vec3f(0.0), vec3f(1.0));
  return hit;
}
`;
