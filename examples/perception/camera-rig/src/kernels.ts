// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_AVAILABILITY,
  GPU_POSE_RECORD_LAYOUT,
  GPU_CAMERA_GEOMETRY_WGSL
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../../../modules/analysis/src/analysis-core/contracts/pose-record-convert-kernels';
import {IS_FINITE_VALUE_WGSL} from '../../../../modules/analysis/src/analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  BACKGROUND_LABEL,
  CAMERAS,
  FIXTURES,
  FLOOR_LABEL,
  IMAGE,
  PINHOLE_RECORD,
  PIXELS,
  STRUCTURE_LABEL,
  TRACK_CAPACITY,
  type Camera,
  type Position
} from './scene';

function vector(position: Position): string {
  return `vec3f(${position.map(value => value.toPrecision(10)).join(', ')})`;
}

export function cameraDeclarations(cameras: readonly Camera[]): string {
  return /* wgsl */ `
struct RigCamera { origin: vec3f, right: vec3f, down: vec3f, forward: vec3f };
const CAMERAS = array<RigCamera, ${cameras.length}>(
  ${cameras
    .map(
      camera =>
        `RigCamera(${vector(camera.origin)}, ${vector(camera.right)}, ${vector(camera.down)}, ${vector(camera.forward)})`
    )
    .join(',\n  ')}
);
const CAMERA_COUNT = ${cameras.length}u;
const WIDTH = ${IMAGE.width}u;
const HEIGHT = ${IMAGE.height}u;
const PIXELS = ${PIXELS}u;
const INTRINSICS = array<f32, 4>(${Array.from(PINHOLE_RECORD, value => value.toPrecision(10)).join(', ')});
${GPU_CAMERA_GEOMETRY_WGSL}
fn rayFor(camera: RigCamera, pixel: vec2f) -> vec3f {
  let imageRay = unprojectPinhole(pixel, 1.0, INTRINSICS);
  return camera.forward + imageRay.x * camera.right + imageRay.y * camera.down;
}
fn project(camera: RigCamera, world: vec3f) -> vec3f {
  let delta = world - camera.origin;
  return vec3f(dot(delta, camera.right), dot(delta, camera.down), dot(delta, camera.forward));
}
`;
}

export const SCENE_DECLARATIONS = /* wgsl */ `
struct Box { minimum: vec3f, maximum: vec3f, label: u32 };
struct Hit { depth: f32, label: u32 };
const BOXES = array<Box, ${FIXTURES.length}>(
  ${FIXTURES.map(box => `Box(${vector(box.minimum)}, ${vector(box.maximum)}, ${box.label}u)`).join(',\n  ')}
);
fn carts(phase: f32) -> array<Box, 2> {
  let first = vec3f(-4.1 * cos(phase), -2.05 + 0.26 * sin(phase), 0.0);
  let second = vec3f(3.85 * cos(phase + 0.18), 2.1, 0.0);
  return array<Box, 2>(
    Box(first + vec3f(-0.43, -0.37, 0.0), first + vec3f(0.43, 0.37, 0.95), 0u),
    Box(second + vec3f(-0.4, -0.4, 0.0), second + vec3f(0.4, 0.4, 1.25), 1u)
  );
}
fn intersectBox(origin: vec3f, direction: vec3f, box: Box) -> f32 {
  var entry = 0.0;
  var exit = 100.0;
  for (var axis = 0u; axis < 3u; axis++) {
    if (abs(direction[axis]) < 1e-9) {
      if (origin[axis] < box.minimum[axis] || origin[axis] > box.maximum[axis]) { return 100.0; }
    } else {
      let first = (box.minimum[axis] - origin[axis]) / direction[axis];
      let second = (box.maximum[axis] - origin[axis]) / direction[axis];
      entry = max(entry, min(first, second));
      exit = min(exit, max(first, second));
    }
  }
  if (entry > exit || exit <= 0.0) { return 100.0; }
  return select(exit, entry, entry > 0.0);
}
fn trace(origin: vec3f, direction: vec3f, phase: f32) -> Hit {
  var hit = Hit(100.0, ${BACKGROUND_LABEL}u);
  if (direction.z < -1e-9) {
    let depth = -origin.z / direction.z;
    let floorPoint = origin.xy + depth * direction.xy;
    if (depth < hit.depth && all(abs(floorPoint) <= vec2f(6.0))) {
      hit = Hit(depth, ${FLOOR_LABEL}u);
    }
  }
  for (var boxIndex = 0u; boxIndex < ${FIXTURES.length}u; boxIndex++) {
    let box = BOXES[boxIndex];
    let depth = intersectBox(origin, direction, box);
    if (depth < hit.depth) { hit = Hit(depth, box.label); }
  }
  let moving = carts(phase);
  for (var boxIndex = 0u; boxIndex < 2u; boxIndex++) {
    let box = moving[boxIndex];
    let depth = intersectBox(origin, direction, box);
    if (depth < hit.depth) { hit = Hit(depth, box.label); }
  }
  return hit;
}
`;

export const RENDER = /* wgsl */ `
  let cameraIndex = index / PIXELS;
  let pixelIndex = index % PIXELS;
  let pixel = vec2f(f32(pixelIndex % WIDTH), f32(pixelIndex / WIDTH));
  let camera = CAMERAS[cameraIndex];
  var hit = Hit(100.0, ${BACKGROUND_LABEL}u);
  if (cameraValidity[cameraIndex] == ${GPU_CAMERA_AVAILABILITY.available}u) {
    hit = trace(camera.origin, rayFor(camera, pixel), framePhases[cameraIndex]);
  }
  let hasHit = hit.label != ${BACKGROUND_LABEL}u;
  depth[index] = select(0.0, hit.depth, hasHit);
  surfaces[index] = hit.label;
  labels[index] = select(${BACKGROUND_LABEL}u, hit.label, hit.label < ${TRACK_CAPACITY}u);
  validity[index] = u32(hasHit);
  staticValidity[index] = u32(hit.label == ${FLOOR_LABEL}u || hit.label == ${STRUCTURE_LABEL}u);
`;

/** One count and a border bit per camera and raster instance slot. */
export const DETECTION_SUPPORT = /* wgsl */ `
  let objectSlot = labels[index];
  if (objectSlot >= ${TRACK_CAPACITY}u) { return; }
  let word = (index / PIXELS) * ${TRACK_CAPACITY}u + objectSlot;
  let pixel = index % PIXELS;
  let column = pixel % WIDTH;
  let row = pixel / WIDTH;
  atomicAdd(&support[word], 1u);
  if (column == 0u || column + 1u == WIDTH || row == 0u || row + 1u == HEIGHT) {
    // At most PIXELS increments can affect the low bits.
    atomicOr(&support[word], 0x80000000u);
  }
`;

export const CAMERA_DECLARATIONS = cameraDeclarations(CAMERAS);

/** Complete camera-local v1 records from the known cuboids in permuted storage rows. */
export function detectionRecords(cameraIndex: number): string {
  return /* wgsl */ `
  let cameraIndex = ${cameraIndex}u;
  let boxSlot = (index + cameraIndex) % ${TRACK_CAPACITY}u;
  let camera = CAMERAS[cameraIndex];
  let box = carts(framePhases[cameraIndex])[boxSlot];
  let centre = project(camera, (box.minimum + box.maximum) * 0.5);
  let projected = projectPinhole(vec3f(centre.xy, max(centre.z, 1e-6)), INTRINSICS);
  let packedSupport = support[cameraIndex * ${TRACK_CAPACITY}u + box.label];
  let supportCount = packedSupport & 0x7fffffffu;
  let touchesBorder = (packedSupport & 0x80000000u) != 0u;
  let evidence = select(0u, ${GPU_OBJECT_BOX_FLAGS.touchesImageBorder}u, touchesBorder) |
    select(0u, ${GPU_OBJECT_BOX_FLAGS.occupied}u, supportCount > 0u);
  var seen = false;
  if (cameraValidity[cameraIndex] == ${GPU_CAMERA_AVAILABILITY.available}u && centre.z > 0.0 &&
    all(projected >= vec2f(-0.5)) && all(projected < vec2f(f32(WIDTH), f32(HEIGHT)) - vec2f(0.5))) {
    let pixel = vec2u(floor(projected + vec2f(0.5)));
    seen = labels[cameraIndex * PIXELS + pixel.x + WIDTH * pixel.y] == box.label;
  }

  let base = ${BOX.strideWords}u * index;
  let up = normalize(vec3f(camera.right.z, camera.down.z, camera.forward.z));
  for (var axis = 0u; axis < 3u; axis++) {
    boxes[base + ${BOX.up}u + axis] = bitcast<u32>(up[axis]);
  }
  if (!seen) {
    for (var word = 0u; word <= ${BOX.yaw}u; word++) { boxes[base + word] = 0x7fc00000u; }
    for (var word = ${BOX.supportPixelCount}u; word < ${BOX.strideWords}u; word++) { boxes[base + word] = 0u; }
    boxes[base + ${BOX.supportPixelCount}u] = supportCount;
    boxes[base + ${BOX.status}u] = ${BOX_STATUS.tooFewPoints}u;
    boxes[base + ${BOX.objectId}u] = ${BACKGROUND_LABEL}u;
    boxes[base + ${BOX.classId}u] = ${BACKGROUND_LABEL}u;
    boxes[base + ${BOX.flags}u] = evidence;
    return;
  }

  let extent = (box.maximum - box.minimum).xzy;
  let heading = normalize(vec3f(camera.right.x, camera.down.x, camera.forward.x));
  let seed = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(up.x) > 0.9);
  let reference = normalize(seed - dot(seed, up) * up);
  var cosine = dot(heading, reference);
  var sine = dot(heading, cross(up, reference));
  if (cosine < 0.0 || (cosine == 0.0 && sine > 0.0)) {
    cosine = -cosine;
    sine = -sine;
  }
  var yaw = -1.5707963;
  if (cosine > 0.0) {
    yaw = clamp(atan2(sine, cosine), -1.5707963, 1.5707963);
  }
  for (var axis = 0u; axis < 3u; axis++) {
    boxes[base + ${BOX.center}u + axis] = bitcast<u32>(centre[axis]);
    boxes[base + ${BOX.size}u + axis] = bitcast<u32>(extent[axis]);
  }
  boxes[base + ${BOX.yaw}u] = bitcast<u32>(yaw);
  boxes[base + ${BOX.supportPixelCount}u] = supportCount;
  boxes[base + ${BOX.status}u] = select(${BOX_STATUS.ok}u, ${BOX_STATUS.partial}u, touchesBorder);
  boxes[base + ${BOX.confidence}u] = bitcast<u32>(1.0);
  boxes[base + ${BOX.classId}u] = 1u;
  boxes[base + ${BOX.objectId}u] = box.label;
  boxes[base + ${BOX.flags}u] = evidence;
`;
}

// The startup column stores the rig anchor, the camera-to-rig table, then the
// existing CPU-packed camera-to-world table. Reuse those exact float32 words
// when the resident pose has not changed.
export const RIG_RECONSTRUCTION_POSE_DECLARATIONS = /* wgsl */ `
${GPU_CAMERA_GEOMETRY_WGSL}
${IS_FINITE_VALUE_WGSL}
${VALID_MATRIX_POSE_BASIS_WGSL}
${getGPUCameraRecordLoadWGSL('cameraToRig', 'pose')}
${getGPUCameraRecordLoadWGSL('rigToWorld', 'pose')}
fn usableRigPose(pose: array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}>) -> bool {
  let translation = poseRecordTranslation(pose);
  return poseConvertIsRigid(poseRecordRotation(pose)) &&
    isFiniteValue(translation.x) && isFiniteValue(translation.y) && isFiniteValue(translation.z);
}
`;

export const RIG_RECONSTRUCTION_POSE = /* wgsl */ `
  let poseWords = ${GPU_POSE_RECORD_LAYOUT.wordCount}u;
  let row = index * poseWords;
  let camera = load_cameraToRig(cameraToRigOffset + row);
  let world = load_rigToWorld(rigToWorldOffset);
  var result: array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}>;
  if (usableRigPose(camera) && usableRigPose(world)) {
    var atStartup = true;
    for (var word = 0u; word < poseWords; word++) {
      atStartup = atStartup &&
        bitcast<u32>(world[word]) == bitcast<u32>(startup[startupOffset + word]) &&
        bitcast<u32>(camera[word]) == bitcast<u32>(startup[startupOffset + poseWords + row + word]);
    }
    if (atStartup) {
      let start = startupOffset + (${CAMERAS.length}u + 1u) * poseWords + row;
      for (var word = 0u; word < poseWords; word++) { result[word] = startup[start + word]; }
    } else {
      result = composePoseRecords(camera, world);
    }
  }
  // The zero record rejects an invalid pose in TSDF's existing pose validator.
  for (var word = 0u; word < poseWords; word++) { cameraToWorld[cameraToWorldOffset + row + word] = result[word]; }
`;
