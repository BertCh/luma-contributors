// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  validateGPUBrownConradyRecord,
  validateGPUPinholeRecord,
  validateGPUPoseRecord
} from '../../analysis-core/contracts/camera-geometry';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const CAMERA_RIG_FRAMES_ID = 'camera-rig-frames';

/** Bounds delegated video pipelines and the work to certify a batch. */
export const MAXIMUM_CAMERA_RIG_CAMERA_COUNT = 16;
const MAXIMUM_DURATION_MICROSECONDS = Number.MAX_SAFE_INTEGER;
const LEGACY_INTRINSIC_MATRIX_WORD_COUNT = 9;

/** Zero-skew pinhole calibration in integer-centred pixel coordinates. */
export type GPUCameraRigPinholeIntrinsics = readonly [
  focalColumn: number,
  focalRow: number,
  principalColumn: number,
  principalRow: number
];

/** Shared [k1, k2, p1, p2, k3] coefficients in normalized camera coordinates. */
export type GPUCameraRigBrownConrady = readonly [
  radialFirst: number,
  radialSecond: number,
  tangentialFirst: number,
  tangentialSecond: number,
  radialThird: number
];

export type GPUCameraRigCamera = Readonly<{
  id: string;
  pixelOrigin: 'integer-centres';
  intrinsics: GPUCameraRigPinholeIntrinsics;
  distortion: GPUCameraRigBrownConrady;
  /** Row-major 3 by 4 [R | t]. Camera uses +X right, +Y down, +Z forward. Translation in metres. */
  cameraToRig: ArrayLike<number>;
  /** Positive nominal frames per second. Metadata for scheduling. */
  nominalRateHz: number;
  /** Signed integer microseconds added to the source timestamp to obtain rig time. */
  timestampOffsetMicroseconds: number;
}>;

export type GPUCameraRigCameraDescription = Omit<
  GPUCameraRigCamera,
  'pixelOrigin' | 'intrinsics' | 'distortion'
> &
  Readonly<{
    /** Intrinsics on this pixel grid. The top-left pixel centre is (0, 0). */
    pixelOrigin?: GPUCameraRigCamera['pixelOrigin'];
    /** [fx, fy, cx, cy] or a row-major zero-skew 3 by 3 K. */
    intrinsics: ArrayLike<number>;
    /** [k1, k2, p1, p2, k3], or grouped radial and tangential coefficients. Defaults to zero. */
    distortion?:
      | ArrayLike<number>
      | Readonly<{
          radial?: readonly [number, number, number];
          tangential?: readonly [number, number];
        }>;
  }>;

export type CameraRigFrameSynchronizerProps = {
  id?: string;
  cameras: readonly GPUCameraRigCameraDescription[];
  /** Inclusive maximum absolute skew to the supplied reference clock, in integer microseconds. */
  toleranceMicroseconds: number;
};

export function captureCameraRigCameras(
  id: string,
  cameras: readonly GPUCameraRigCameraDescription[]
): readonly GPUCameraRigCamera[] {
  validateRequirement(id, Array.isArray(cameras), 'cameras must be an array');
  const cameraCount = cameras.length;
  validateCapacity(id, 'cameras.length', cameraCount, 1, MAXIMUM_CAMERA_RIG_CAMERA_COUNT);
  const cameraIds = new Set<string>();
  return Object.freeze(
    Array.from({length: cameraCount}, (_, cameraIndex) => {
      const input = cameras[cameraIndex];
      const path = `cameras[${cameraIndex}]`;
      validateRequirement(id, input != null, `${path} must supply a camera description`);
      const camera = captureConstructionFields(input, [
        'id',
        'pixelOrigin',
        'intrinsics',
        'distortion',
        'cameraToRig',
        'nominalRateHz',
        'timestampOffsetMicroseconds'
      ]);
      validateRequirement(
        id,
        typeof camera.id === 'string' && camera.id.trim().length > 0 && !cameraIds.has(camera.id),
        `${path}.id must be a unique nonempty string`
      );
      cameraIds.add(camera.id);
      validateRequirement(
        id,
        camera.pixelOrigin === undefined || camera.pixelOrigin === 'integer-centres',
        `${path}.pixelOrigin must be integer-centres`
      );
      const intrinsics = captureIntrinsics(id, `${path}.intrinsics`, camera.intrinsics);
      const cameraToRig = captureWords(
        id,
        `${path}.cameraToRig`,
        camera.cameraToRig,
        GPU_POSE_RECORD_LAYOUT.wordCount
      );
      validateGPUPoseRecord(id, `${path}.cameraToRig`, cameraToRig);
      validateFiniteNumber(id, `${path}.nominalRateHz`, camera.nominalRateHz, 2 ** -126);
      validateCameraRigDuration(
        id,
        `${path}.timestampOffsetMicroseconds`,
        camera.timestampOffsetMicroseconds,
        -MAXIMUM_DURATION_MICROSECONDS
      );
      return Object.freeze({
        ...camera,
        pixelOrigin: 'integer-centres' as const,
        intrinsics,
        cameraToRig: Object.freeze(cameraToRig.map(Math.fround)),
        distortion: captureDistortion(id, `${path}.distortion`, camera.distortion)
      });
    })
  );
}

function captureIntrinsics(
  id: string,
  path: string,
  input: ArrayLike<number>
): GPUCameraRigPinholeIntrinsics {
  const length = input?.length;
  const {wordCount, fx, fy, cx, cy} = GPU_PINHOLE_RECORD_LAYOUT;
  validateRequirement(
    id,
    length === wordCount || length === LEGACY_INTRINSIC_MATRIX_WORD_COUNT,
    `${path} must have ${wordCount} pinhole values or ${LEGACY_INTRINSIC_MATRIX_WORD_COUNT} matrix values`
  );
  const words = captureWords(id, path, input, length);
  let record = words;
  if (length === LEGACY_INTRINSIC_MATRIX_WORD_COUNT) {
    validateRequirement(
      id,
      words[1] === 0 && words[3] === 0 && words[6] === 0 && words[7] === 0 && words[8] === 1,
      `${path} matrix must have zero-skew pinhole rows [fx, 0, cx], [0, fy, cy], [0, 0, 1]; rectify skewed pixels first`
    );
    record = [words[0], words[4], words[2], words[5]];
  }
  validateGPUPinholeRecord(id, path, record);
  return Object.freeze([
    Math.fround(record[fx]),
    Math.fround(record[fy]),
    Math.fround(record[cx]),
    Math.fround(record[cy])
  ] as const);
}

function captureDistortion(
  id: string,
  path: string,
  input: GPUCameraRigCameraDescription['distortion']
): GPUCameraRigBrownConrady {
  if (input === undefined) return Object.freeze([0, 0, 0, 0, 0] as const);
  validateRequirement(
    id,
    input != null && typeof input === 'object',
    `${path} must contain Brown-Conrady coefficients`
  );
  const {wordCount, k1, k2, p1, p2, k3} = GPU_BROWN_CONRADY_RECORD_LAYOUT;
  let record: number[];
  if ('length' in input) {
    record = captureWords(id, path, input, wordCount);
  } else {
    const {radial: inputRadial = [0, 0, 0], tangential: inputTangential = [0, 0]} = input;
    const radial = captureWords(id, `${path}.radial`, inputRadial, 3);
    const tangential = captureWords(id, `${path}.tangential`, inputTangential, 2);
    record = [radial[0], radial[1], tangential[0], tangential[1], radial[2]];
  }
  validateGPUBrownConradyRecord(id, path, record);
  return Object.freeze([
    Math.fround(record[k1]),
    Math.fround(record[k2]),
    Math.fround(record[p1]),
    Math.fround(record[p2]),
    Math.fround(record[k3])
  ] as const);
}

export function validateCameraRigDuration(
  id: string,
  prop: string,
  duration: number,
  minimum = 0
): void {
  validateCapacity(id, prop, duration, minimum, MAXIMUM_DURATION_MICROSECONDS);
}

function captureWords(
  id: string,
  path: string,
  input: ArrayLike<number>,
  length: number
): number[] {
  validateViewLength(id, path, input, length);
  return Array.from({length}, (_, index) => input[index]);
}
