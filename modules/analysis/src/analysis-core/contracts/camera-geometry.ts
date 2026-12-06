// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Camera axes are X right, Y down and Z forward in metres. Pixel centres are integer coordinates.
// The math helpers take calibrated inputs; validate or pack calibration once at its boundary.
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../kernels/gpu-contributor-utils';

/** Float32 row-major [R | t], mapping source-frame points to the target frame in metres. */
export const GPU_POSE_RECORD_LAYOUT = Object.freeze({
  wordCount: 12,
  rowStride: 4,
  translationX: 3,
  translationY: 7,
  translationZ: 11
} as const);

/** Float32 (qx, qy, qz, qw, tx, ty, tz), with the same direction as the matrix record. */
export const GPU_QUATERNION_POSE_RECORD_LAYOUT = Object.freeze({
  wordCount: 7,
  rotation: 0,
  translation: 4
} as const);

/** Zero-skew pinhole intrinsics in integer pixel-centre coordinates. */
export const GPU_PINHOLE_RECORD_LAYOUT = Object.freeze({
  wordCount: 4,
  fx: 0,
  fy: 1,
  cx: 2,
  cy: 3
} as const);

/** Separate Brown–Conrady coefficients for normalized camera coordinates. */
export const GPU_BROWN_CONRADY_RECORD_LAYOUT = Object.freeze({
  wordCount: 5,
  k1: 0,
  k2: 1,
  p1: 2,
  p2: 3,
  k3: 4
} as const);

/** Matches getGPUVideoFrameStampWords. The timestamp uses signed 64-bit two's complement. */
export const GPU_FRAME_STAMP_LAYOUT = Object.freeze({
  wordCount: 4,
  frameIndexLow: 0,
  frameIndexHigh: 1,
  timestampMicrosecondsLow: 2,
  timestampMicrosecondsHigh: 3
} as const);

/** Background or missing object ID. Zero is a valid object slot. */
export const GPU_BACKGROUND_LABEL = 0xffffffff;

/** One uint32 per camera. Stale frames are unavailable unless explicitly allowed by the caller. */
export const GPU_CAMERA_AVAILABILITY = Object.freeze({unavailable: 0, available: 1} as const);

/** Allows float32 drift in both Gram matrices, the determinant, and quaternion squared norm. */
export const GPU_POSE_RIGIDITY_TOLERANCE = 0.002;

/** Per-component translation limit for a GPU inverse input and result, in metres. */
export const MAXIMUM_GPU_POSE_INVERSION_TRANSLATION = 2 ** 125;

// Quantize magnitudes down in units of 2^-24 before squaring. With four components of magnitude
// at most 2, the integer sum is at most 2^52 and is exact in binary64 and paired WGSL u32 words.
const QUATERNION_NORM_SCALE = 2 ** 24;
const QUATERNION_UNIT_NORM_SQUARED = QUATERNION_NORM_SCALE ** 2;
const QUATERNION_NORM_TOLERANCE = Math.floor(
  GPU_POSE_RIGIDITY_TOLERANCE * QUATERNION_UNIT_NORM_SQUARED
);

/** Shared integer thresholds for quaternion validation over the encoded float32 words. @internal */
export const QUATERNION_NORM_FIXED_POINT = Object.freeze({
  scale: QUATERNION_NORM_SCALE,
  minimumSquaredNorm: QUATERNION_UNIT_NORM_SQUARED - QUATERNION_NORM_TOLERANCE,
  maximumSquaredNorm: QUATERNION_UNIT_NORM_SQUARED + QUATERNION_NORM_TOLERANCE,
  maximumComponent: 2
});

export type GPUCameraPoint = readonly [number, number, number];
export type GPUCameraPixel = readonly [number, number];
export type GPUCameraQuaternion = readonly [number, number, number, number];
export type GPUPinholeIntrinsics = Readonly<{
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}>;
export type GPUBrownConradyDistortion = Readonly<{
  k1: number;
  k2: number;
  p1: number;
  p2: number;
  k3: number;
}>;
export type GPUCameraFrameStamp = Readonly<{
  frameIndex: number | bigint;
  timestampMicroseconds: number | bigint;
}>;

const CAMERA_GEOMETRY_ID = 'camera-geometry';
/** A positive normal focal length remains nonzero on devices that flush subnormals. */
const MINIMUM_FOCAL_LENGTH = 2 ** -126;
const MAXIMUM_FRAME_INDEX = (1n << 64n) - 1n;
const MINIMUM_TIMESTAMP = -(1n << 63n);
const MAXIMUM_TIMESTAMP = (1n << 63n) - 1n;
const FRAME_STAMP_WORD_MASK = 0xffffffffn;

function getValidatedFloat32Record(
  id: string,
  name: string,
  record: ArrayLike<number>,
  wordCount: number
): Float32Array {
  validateViewLength(id, name, record, wordCount);
  const encoded = new Float32Array(wordCount);
  for (let word = 0; word < wordCount; word++) {
    const value = record[word];
    validateFiniteNumber(id, `${name}[${word}]`, value);
    encoded[word] = value;
  }
  return encoded;
}

/** Validates the encoded float32 record, including a proper rotation (no reflection or scale). */
export function validateGPUPoseRecord(id: string, name: string, record: ArrayLike<number>): void {
  getValidatedPoseRecord(id, name, record);
}

function getValidatedPoseRecord(id: string, name: string, record: ArrayLike<number>): Float32Array {
  const encoded = getValidatedFloat32Record(id, name, record, GPU_POSE_RECORD_LAYOUT.wordCount);
  const rows = [
    [encoded[0], encoded[1], encoded[2]],
    [encoded[4], encoded[5], encoded[6]],
    [encoded[8], encoded[9], encoded[10]]
  ] as const;
  const columns = [
    [encoded[0], encoded[4], encoded[8]],
    [encoded[1], encoded[5], encoded[9]],
    [encoded[2], encoded[6], encoded[10]]
  ] as const;
  validateRequirement(
    id,
    isRigidPoseBasis(...rows) && isRigidPoseBasis(...columns),
    `${name} rotation must have determinant +1 and orthonormal rows and columns within ${GPU_POSE_RIGIDITY_TOLERANCE}`
  );
  return encoded;
}

function isRigidPoseBasis(
  first: GPUCameraPoint,
  second: GPUCameraPoint,
  third: GPUCameraPoint
): boolean {
  const determinant =
    first[0] * (second[1] * third[2] - second[2] * third[1]) +
    first[1] * (second[2] * third[0] - second[0] * third[2]) +
    first[2] * (second[0] * third[1] - second[1] * third[0]);
  const tolerance = GPU_POSE_RIGIDITY_TOLERANCE;
  return (
    Math.abs(determinant - 1) <= tolerance &&
    Math.abs(dotCameraPoints(first, first) - 1) <= tolerance &&
    Math.abs(dotCameraPoints(second, second) - 1) <= tolerance &&
    Math.abs(dotCameraPoints(third, third) - 1) <= tolerance &&
    Math.abs(dotCameraPoints(first, second)) <= tolerance &&
    Math.abs(dotCameraPoints(first, third)) <= tolerance &&
    Math.abs(dotCameraPoints(second, third)) <= tolerance
  );
}

export function packGPUPoseRecord(
  record: ArrayLike<number>,
  id = CAMERA_GEOMETRY_ID
): Float32Array {
  return getValidatedPoseRecord(id, 'pose', record);
}

/** Validates the squared norm after truncating the encoded magnitudes to multiples of 2^-24. */
export function validateGPUQuaternionPoseRecord(
  id: string,
  name: string,
  record: ArrayLike<number>
): void {
  getValidatedQuaternionPoseRecord(id, name, record);
}

function getValidatedQuaternionPoseRecord(
  id: string,
  name: string,
  record: ArrayLike<number>
): Float32Array {
  const encoded = getValidatedFloat32Record(
    id,
    name,
    record,
    GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount
  );
  const {scale, minimumSquaredNorm, maximumSquaredNorm, maximumComponent} =
    QUATERNION_NORM_FIXED_POINT;
  let squaredNorm = 0;
  for (let component = 0; component < GPU_QUATERNION_POSE_RECORD_LAYOUT.translation; component++) {
    const magnitude = Math.abs(encoded[component]);
    if (magnitude > maximumComponent) {
      squaredNorm = Infinity;
      break;
    }
    const units = Math.floor(magnitude * scale);
    squaredNorm += units * units;
  }
  validateRequirement(
    id,
    squaredNorm >= minimumSquaredNorm && squaredNorm <= maximumSquaredNorm,
    `${name} quaternion squared norm must be within ${GPU_POSE_RIGIDITY_TOLERANCE} of 1 after quantizing magnitudes to multiples of 2^-24`
  );
  return encoded;
}

export function packGPUQuaternionPoseRecord(
  record: ArrayLike<number>,
  id = CAMERA_GEOMETRY_ID
): Float32Array {
  return getValidatedQuaternionPoseRecord(id, 'quaternionPose', record);
}

/** Validates a packed pinhole record with positive normal float32 focal lengths. */
export function validateGPUPinholeRecord(
  id: string,
  name: string,
  record: ArrayLike<number>
): void {
  validateViewLength(id, name, record, GPU_PINHOLE_RECORD_LAYOUT.wordCount);
  validateFiniteNumber(id, `${name}.fx`, record[0], MINIMUM_FOCAL_LENGTH);
  validateFiniteNumber(id, `${name}.fy`, record[1], MINIMUM_FOCAL_LENGTH);
  validateFiniteNumber(id, `${name}.cx`, record[2]);
  validateFiniteNumber(id, `${name}.cy`, record[3]);
}

export function packGPUPinholeRecord(
  {fx, fy, cx, cy}: GPUPinholeIntrinsics,
  id = CAMERA_GEOMETRY_ID
): Float32Array {
  const record = [fx, fy, cx, cy];
  validateGPUPinholeRecord(id, 'intrinsics', record);
  return new Float32Array(record);
}

/** Validates the separate radial/tangential record without imposing a camera-specific model range. */
export function validateGPUBrownConradyRecord(
  id: string,
  name: string,
  record: ArrayLike<number>
): void {
  getValidatedFloat32Record(id, name, record, GPU_BROWN_CONRADY_RECORD_LAYOUT.wordCount);
}

export function packGPUBrownConradyRecord(
  {k1, k2, p1, p2, k3}: GPUBrownConradyDistortion,
  id = CAMERA_GEOMETRY_ID
): Float32Array {
  return getValidatedFloat32Record(
    id,
    'distortion',
    [k1, k2, p1, p2, k3],
    GPU_BROWN_CONRADY_RECORD_LAYOUT.wordCount
  );
}

/** Encodes a single camera's per-frame usability as a uint32 word. */
export function packGPUCameraAvailability(
  availability: number,
  id = CAMERA_GEOMETRY_ID
): Uint32Array {
  validateCapacity(id, 'availability', availability, 0, 1);
  return new Uint32Array([availability]);
}

function validateFrameStampInteger(
  id: string,
  name: string,
  value: number | bigint,
  minimum: bigint,
  maximum: bigint
): bigint {
  if (typeof value === 'number') {
    validateCapacity(
      id,
      name,
      value,
      minimum < 0n ? -Number.MAX_SAFE_INTEGER : 0,
      Number.MAX_SAFE_INTEGER
    );
    return BigInt(value);
  }
  validateRequirement(
    id,
    typeof value === 'bigint' && value >= minimum && value <= maximum,
    `${name} must be an integer in [${minimum}, ${maximum}]`
  );
  return value;
}

/** Packs the video stamp ABI and accepts exact bigint values outside the safe number range. */
export function packGPUFrameStamp(
  {frameIndex, timestampMicroseconds}: GPUCameraFrameStamp,
  id = CAMERA_GEOMETRY_ID
): Uint32Array {
  const index = validateFrameStampInteger(id, 'frameIndex', frameIndex, 0n, MAXIMUM_FRAME_INDEX);
  const timestamp = BigInt.asUintN(
    64,
    validateFrameStampInteger(
      id,
      'timestampMicroseconds',
      timestampMicroseconds,
      MINIMUM_TIMESTAMP,
      MAXIMUM_TIMESTAMP
    )
  );
  return new Uint32Array([
    Number(index & FRAME_STAMP_WORD_MASK),
    Number(index >> 32n),
    Number(timestamp & FRAME_STAMP_WORD_MASK),
    Number(timestamp >> 32n)
  ]);
}

/** Validates a frame-index delta for a uint32 per-submission frameGap. */
export function validateGPUFrameGap(id: string, frameGap: number): void {
  validateCapacity(id, 'frameGap', frameGap, 1, 0xffffffff);
}

function dotCameraPoints(first: GPUCameraPoint, second: GPUCameraPoint): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

/** CPU float64 transform of a point by a validated source-to-target pose. */
export function transformPosePoint(pose: ArrayLike<number>, point: GPUCameraPoint): GPUCameraPoint {
  const [horizontal, vertical, depth] = point;
  return [
    pose[0] * horizontal + pose[1] * vertical + pose[2] * depth + pose[3],
    pose[4] * horizontal + pose[5] * vertical + pose[6] * depth + pose[7],
    pose[8] * horizontal + pose[9] * vertical + pose[10] * depth + pose[11]
  ];
}

/** CPU float64 inverse of a validated rigid pose, [Rᵀ | −Rᵀt]. */
export function invertPoseRecord(pose: ArrayLike<number>): Float64Array {
  const translation: GPUCameraPoint = [pose[3], pose[7], pose[11]];
  const first: GPUCameraPoint = [pose[0], pose[4], pose[8]];
  const second: GPUCameraPoint = [pose[1], pose[5], pose[9]];
  const third: GPUCameraPoint = [pose[2], pose[6], pose[10]];
  return new Float64Array([
    ...first,
    -dotCameraPoints(first, translation),
    ...second,
    -dotCameraPoints(second, translation),
    ...third,
    -dotCameraPoints(third, translation)
  ]);
}

/** CPU float64 composition. Applies sourceToIntermediate first, then intermediateToTarget. */
export function composePoseRecords(
  sourceToIntermediate: ArrayLike<number>,
  intermediateToTarget: ArrayLike<number>
): Float64Array {
  const result = new Float64Array(GPU_POSE_RECORD_LAYOUT.wordCount);
  for (let row = 0; row < 3; row++) {
    const offset = row * GPU_POSE_RECORD_LAYOUT.rowStride;
    for (let column = 0; column < 4; column++) {
      result[offset + column] =
        intermediateToTarget[offset] * sourceToIntermediate[column] +
        intermediateToTarget[offset + 1] * sourceToIntermediate[column + 4] +
        intermediateToTarget[offset + 2] * sourceToIntermediate[column + 8];
    }
    result[offset + 3] += intermediateToTarget[offset + 3];
  }
  return result;
}

/** CPU float64 row-major 3×3 rotation from a finite, nonzero xyzw quaternion. */
export function quaternionToRotation(quaternion: GPUCameraQuaternion): Float64Array {
  const scale = Math.max(...quaternion.map(Math.abs));
  const scaled = quaternion.map(component => component / scale);
  const norm = Math.hypot(...scaled);
  const [x, y, z, w] = scaled.map(component => component / norm);
  return new Float64Array([
    1 - 2 * (y * y + z * z),
    2 * (x * y - z * w),
    2 * (x * z + y * w),
    2 * (x * y + z * w),
    1 - 2 * (x * x + z * z),
    2 * (y * z - x * w),
    2 * (x * z - y * w),
    2 * (y * z + x * w),
    1 - 2 * (x * x + y * y)
  ]);
}

/**
 * CPU float64 xyzw quaternion from a proper row-major 3×3 rotation. Choose the largest squared
 * component before normalization for stability near a half turn. For w=0 the dominant axis
 * component is positive (ties prefer x, then y, then z).
 */
export function rotationToQuaternion(rotation: ArrayLike<number>): GPUCameraQuaternion {
  const trace = rotation[0] + rotation[4] + rotation[8];
  const diagonalX = 1 + 2 * rotation[0] - trace;
  const diagonalY = 1 + 2 * rotation[4] - trace;
  const diagonalZ = 1 + 2 * rotation[8] - trace;
  const diagonalW = 1 + trace;
  const skewX = rotation[7] - rotation[5];
  const skewY = rotation[2] - rotation[6];
  const skewZ = rotation[3] - rotation[1];
  const symmetricXY = rotation[1] + rotation[3];
  const symmetricXZ = rotation[2] + rotation[6];
  const symmetricYZ = rotation[5] + rotation[7];
  let quaternion: GPUCameraQuaternion;
  if (diagonalW >= Math.max(diagonalX, diagonalY, diagonalZ)) {
    quaternion = [skewX, skewY, skewZ, diagonalW];
  } else if (diagonalX >= Math.max(diagonalY, diagonalZ)) {
    quaternion = [diagonalX, symmetricXY, symmetricXZ, skewX];
  } else if (diagonalY >= diagonalZ) {
    quaternion = [symmetricXY, diagonalY, symmetricYZ, skewY];
  } else {
    quaternion = [symmetricXZ, symmetricYZ, diagonalZ, skewZ];
  }
  const norm = Math.hypot(...quaternion);
  const sign = quaternion[3] < 0 ? -1 : 1;
  return [
    (sign * quaternion[0]) / norm,
    (sign * quaternion[1]) / norm,
    (sign * quaternion[2]) / norm,
    (sign * quaternion[3]) / norm
  ];
}

/** CPU float64 ideal pinhole projection of a finite point with positive camera Z to pixel centres. */
export function projectPinhole(
  point: GPUCameraPoint,
  intrinsics: ArrayLike<number>
): GPUCameraPixel {
  return [
    (point[0] / point[2]) * intrinsics[0] + intrinsics[2],
    (point[1] / point[2]) * intrinsics[1] + intrinsics[3]
  ];
}

/** CPU float64 ideal pinhole unprojection from pixel centres at positive axial Z in metres. */
export function unprojectPinhole(
  pixel: GPUCameraPixel,
  depth: number,
  intrinsics: ArrayLike<number>
): GPUCameraPoint {
  return [
    ((pixel[0] - intrinsics[2]) / intrinsics[0]) * depth,
    ((pixel[1] - intrinsics[3]) / intrinsics[1]) * depth,
    depth
  ];
}

/** Converts one pixel coordinate from integer centres to edge-origin coordinates. */
export function pixelCentreToEdge(coordinate: number): number {
  return coordinate + 0.5;
}

/** Converts one edge-origin pixel coordinate to integer-centre coordinates. */
export function pixelEdgeToCentre(coordinate: number): number {
  return coordinate - 0.5;
}

const CAMERA_RECORD_WORD_COUNTS = {
  pose: GPU_POSE_RECORD_LAYOUT.wordCount,
  quaternionPose: GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount,
  pinhole: GPU_PINHOLE_RECORD_LAYOUT.wordCount,
  brownConrady: GPU_BROWN_CONRADY_RECORD_LAYOUT.wordCount
} as const;

/**
 * Emits a loader for a shader's named array<f32> storage binding. Pass a word offset including
 * the binding's element offset. The generated function returns an ordinary fixed-size array,
 * so it needs no WGSL extension for storage pointer parameters.
 */
export function getGPUCameraRecordLoadWGSL(
  binding: string,
  layout: keyof typeof CAMERA_RECORD_WORD_COUNTS,
  functionName = `load_${binding}`
): string {
  const wordCount = CAMERA_RECORD_WORD_COUNTS[layout];
  const words = Array.from({length: wordCount}, (_, word) => `${binding}[wordOffset + ${word}u]`);
  return /* wgsl */ `
fn ${functionName}(wordOffset: u32) -> array<f32, ${wordCount}> {
  return array<f32, ${wordCount}>(${words.join(', ')});
}
`;
}

/** Struct-free WGSL counterparts. Include once per shader, with generated loaders as needed. */
export const GPU_CAMERA_GEOMETRY_WGSL = /* wgsl */ `
fn poseRecordRotation(pose: array<f32, 12>) -> mat3x3f {
  return mat3x3f(
    vec3f(pose[0], pose[4], pose[8]),
    vec3f(pose[1], pose[5], pose[9]),
    vec3f(pose[2], pose[6], pose[10])
  );
}

fn poseRecordTranslation(pose: array<f32, 12>) -> vec3f {
  return vec3f(pose[3], pose[7], pose[11]);
}

fn makePoseRecord(rotation: mat3x3f, translation: vec3f) -> array<f32, 12> {
  return array<f32, 12>(
    rotation[0].x, rotation[1].x, rotation[2].x, translation.x,
    rotation[0].y, rotation[1].y, rotation[2].y, translation.y,
    rotation[0].z, rotation[1].z, rotation[2].z, translation.z
  );
}

fn applyPoseRecord(pose: array<f32, 12>, point: vec3f) -> vec3f {
  return poseRecordRotation(pose) * point + poseRecordTranslation(pose);
}

// For a rigid pose, the converter's translation limit keeps this dot product finite.
fn invertPoseRecord(pose: array<f32, 12>) -> array<f32, 12> {
  let inverseRotation = transpose(poseRecordRotation(pose));
  return makePoseRecord(inverseRotation, -(inverseRotation * poseRecordTranslation(pose)));
}

fn composePoseRecords(
  sourceToIntermediate: array<f32, 12>,
  intermediateToTarget: array<f32, 12>
) -> array<f32, 12> {
  let secondRotation = poseRecordRotation(intermediateToTarget);
  return makePoseRecord(
    secondRotation * poseRecordRotation(sourceToIntermediate),
    applyPoseRecord(intermediateToTarget, poseRecordTranslation(sourceToIntermediate))
  );
}

fn quaternionToRotation(quaternion: vec4f) -> mat3x3f {
  let components = abs(quaternion);
  let maximum = max(max(components.x, components.y), max(components.z, components.w));
  var scaled = quaternion;
  // Outside this range the sum of squares can overflow or lose normal precision.
  // Leave the ordinary path intact and rescale extreme runtime values by a power of two.
  if (maximum > 0.0 && (maximum < ${2 ** -60} || maximum > ${2 ** 60}.0)) {
    let exponent = frexp(maximum).exp;
    scaled = ldexp(quaternion, vec4i(-exponent));
  }
  let unit = normalize(scaled);
  let x = unit.x;
  let y = unit.y;
  let z = unit.z;
  let w = unit.w;
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
    vec3f(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
    vec3f(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y))
  );
}

fn rotationToQuaternion(rotation: mat3x3f) -> vec4f {
  let diagonal = vec3f(rotation[0].x, rotation[1].y, rotation[2].z);
  let trace = diagonal.x + diagonal.y + diagonal.z;
  let sizes = vec4f(1.0 + 2.0 * diagonal - vec3f(trace), 1.0 + trace);
  let skew = vec3f(
    rotation[1].z - rotation[2].y, rotation[2].x - rotation[0].z, rotation[0].y - rotation[1].x
  );
  let symmetric = vec3f(
    rotation[1].x + rotation[0].y, rotation[2].x + rotation[0].z, rotation[2].y + rotation[1].z
  );
  var quaternion = vec4f(skew, sizes.w);
  if (sizes.w < max(sizes.x, max(sizes.y, sizes.z))) {
    if (sizes.x >= max(sizes.y, sizes.z)) {
      quaternion = vec4f(sizes.x, symmetric.x, symmetric.y, skew.x);
    } else if (sizes.y >= sizes.z) {
      quaternion = vec4f(symmetric.x, sizes.y, symmetric.z, skew.y);
    } else {
      quaternion = vec4f(symmetric.y, symmetric.z, sizes.z, skew.z);
    }
  }
  let unit = normalize(quaternion);
  return select(unit, -unit, unit.w < 0.0);
}

fn projectPinhole(point: vec3f, intrinsics: array<f32, 4>) -> vec2f {
  let focalLength = vec2f(intrinsics[0], intrinsics[1]);
  let principalPoint = vec2f(intrinsics[2], intrinsics[3]);
  return (point.xy / point.z) * focalLength + principalPoint;
}

fn unprojectPinhole(pixel: vec2f, depth: f32, intrinsics: array<f32, 4>) -> vec3f {
  let focalLength = vec2f(intrinsics[0], intrinsics[1]);
  let principalPoint = vec2f(intrinsics[2], intrinsics[3]);
  return vec3f(((pixel - principalPoint) / focalLength) * depth, depth);
}

fn pixelCentreToEdge(coordinate: f32) -> f32 {
  return coordinate + 0.5;
}

fn pixelEdgeToCentre(coordinate: f32) -> f32 {
  return coordinate - 0.5;
}
`;
