// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {Matrix3} from '@math.gl/core/matrix';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatPerspectiveCameraFromCalibration,
  type GPUSplatPerspectiveCamera
} from '../../../splat-analysis/operations/splat-camera';

export const RASTER_SCENE_FLOW_ID = 'raster-scene-flow';

/** Keeps integer pixel coordinates exact in float32. */
export const MAXIMUM_RASTER_SCENE_FLOW_AXIS = 8192;
/** Keeps the packed XYZ output at or below 96 MiB, before aligned binding overhead. */
export const MAXIMUM_RASTER_SCENE_FLOW_PIXELS = 2 ** 23;
/** Two 15-word cameras, three words of scene-space translation, and one depth threshold. */
export const GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH = 34;
/** The calibration words followed by a metric visibility tolerance. */
export const GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH =
  GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH + 1;

// Keep both accepted depth values and their reciprocals normal in float32.
export const SCENE_FLOW_MINIMUM_NORMAL = 2 ** -126;
export const SCENE_FLOW_MAXIMUM_DEPTH = 2 ** 126;
/** Leaves headroom for float32 ray evaluation, basis rotation and endpoint subtraction. */
export const SCENE_FLOW_MAXIMUM_RAY_COMPONENT = 2 ** 124;
const FLOAT32_MAXIMUM = 3.4028234663852886e38;

// Offsets in words. Each camera stores four intrinsics, three scene-space basis columns,
// and its inclusive camera-Z range. Store the relative origin separately from the bases.
export const SCENE_FLOW_PARAMETER_LAYOUT = {
  firstCamera: 0,
  secondCamera: 15,
  focalLength: 0,
  principalPoint: 2,
  right: 4,
  down: 7,
  forward: 10,
  near: 13,
  far: 14,
  originDifference: 30,
  maximumDepthDifference: 33,
  visibilityDepthTolerance: GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH
} as const;

type RasterSceneFlowCalibration = {
  /** Zero-skew row-major 3×3 K, in integer-centered pixel coordinates. */
  intrinsics: ArrayLike<number>;
  /** Row-major 3×4 [R | t], mapping world to camera. */
  extrinsics: ArrayLike<number>;
  near: number;
  far: number;
};

export type GPURasterSceneFlowParameters = {
  /** Cameras share a right-handed scene frame in metres. Splat records retain their native grid. */
  firstCamera: RasterSceneFlowCalibration | GPUSplatPerspectiveCamera;
  secondCamera: RasterSceneFlowCalibration | GPUSplatPerspectiveCamera;
  /**
   * Maximum spread in metres among destination depths with positive interpolation weight.
   * Zero requires equal depths. Omission allows any spread.
   */
  maximumDepthDifference?: number;
  /** Absolute camera-Z tolerance in metres. The packed float32 value must be zero or positive normal. */
  visibilityDepthTolerance?: number;
};

/** Packs per-frame calibration for a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterSceneFlowParameterValues({
  firstCamera,
  secondCamera,
  maximumDepthDifference = FLOAT32_MAXIMUM,
  visibilityDepthTolerance
}: GPURasterSceneFlowParameters): Float32Array {
  const id = RASTER_SCENE_FLOW_ID;
  validateFiniteNumber(id, 'maximumDepthDifference', maximumDepthDifference, 0, FLOAT32_MAXIMUM);
  if (visibilityDepthTolerance !== undefined) {
    validateFiniteNumber(
      id,
      'visibilityDepthTolerance',
      visibilityDepthTolerance,
      0,
      FLOAT32_MAXIMUM
    );
    const encodedTolerance = Math.fround(visibilityDepthTolerance);
    validateRequirement(
      id,
      encodedTolerance === 0 || encodedTolerance >= SCENE_FLOW_MINIMUM_NORMAL,
      `visibilityDepthTolerance must encode as zero or a normal float32 of at least ${SCENE_FLOW_MINIMUM_NORMAL} metres`
    );
  }
  const values = new Float32Array(
    visibilityDepthTolerance === undefined
      ? GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH
      : GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH
  );
  const firstOrigin = packCamera(values, 'firstCamera', firstCamera);
  const secondOrigin = packCamera(values, 'secondCamera', secondCamera);
  for (let component = 0; component < 3; component++) {
    // Subtract camera origins in double precision before encoding the small displacement.
    const difference = secondOrigin[component] - firstOrigin[component];
    validateFiniteNumber(id, `camera origin difference[${component}]`, difference);
    values[SCENE_FLOW_PARAMETER_LAYOUT.originDifference + component] = difference;
  }
  values[SCENE_FLOW_PARAMETER_LAYOUT.maximumDepthDifference] = maximumDepthDifference;
  if (visibilityDepthTolerance !== undefined) {
    values[SCENE_FLOW_PARAMETER_LAYOUT.visibilityDepthTolerance] = visibilityDepthTolerance;
  }
  return values;
}

function packCamera(
  values: Float32Array,
  name: 'firstCamera' | 'secondCamera',
  calibration: GPURasterSceneFlowParameters['firstCamera']
): readonly [number, number, number] {
  const id = RASTER_SCENE_FLOW_ID;
  const isRasterCalibration = calibration != null && 'intrinsics' in calibration;
  const camera = isRasterCalibration
    ? getGPUSplatPerspectiveCameraFromCalibration(
        calibration.intrinsics,
        calibration.extrinsics,
        calibration,
        `${id} ${name}`
      )
    : calibration;
  validateRequirement(id, camera?.kind === 'perspective', `${name}.kind must be 'perspective'`);
  const packed = getGPUSplatCameraParameterValues(camera, `${id} ${name}`);
  const [focalColumn, focalRow] = camera.focalLength;
  validateFiniteNumber(id, `${name}.focalLength[0]`, focalColumn, SCENE_FLOW_MINIMUM_NORMAL);
  validateFiniteNumber(id, `${name}.focalLength[1]`, focalRow, SCENE_FLOW_MINIMUM_NORMAL);
  validateFiniteNumber(id, `${name}.near`, camera.near, SCENE_FLOW_MINIMUM_NORMAL);
  validateFiniteNumber(
    id,
    `${name}.far`,
    camera.far,
    SCENE_FLOW_MINIMUM_NORMAL,
    SCENE_FLOW_MAXIMUM_DEPTH
  );

  // The validated original matrix is nonsingular. Solve its R C = -t in host precision
  // so the orthonormalization used for the packed ray basis preserves the supplied centre.
  const matrix = camera.viewMatrix;
  const origin: [number, number, number] = [0, 0, 0];
  new Matrix3()
    .fromMatrix4(matrix)
    .invert()
    .transform([-matrix[12], -matrix[13], -matrix[14]], origin);

  const layout = SCENE_FLOW_PARAMETER_LAYOUT;
  const start = layout[name];
  values.set(camera.focalLength, start + layout.focalLength);
  const principalPoint = isRasterCalibration
    ? [calibration.intrinsics[2], calibration.intrinsics[5]]
    : [camera.principalPoint[0] - 0.5, camera.principalPoint[1] - 0.5];
  values.set(principalPoint, start + layout.principalPoint);
  // R maps scene to camera. Each row is a column of R^T, the camera-to-scene rotation.
  values.set([packed[0], packed[4], packed[8]], start + layout.right);
  values.set([packed[1], packed[5], packed[9]], start + layout.down);
  values.set([packed[2], packed[6], packed[10]], start + layout.forward);
  values[start + layout.near] = camera.near;
  values[start + layout.far] = camera.far;

  return origin;
}

/** Captures the shared image shape before validating its indexing and storage bounds. @internal */
export function resolveRasterSceneFlowShape(
  id: string,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>
): {width: number; height: number; pixelCount: number} {
  validateRequirement(id, grid != null, 'grid must declare width and height');
  const {width, height} = grid;
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_RASTER_SCENE_FLOW_AXIS);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_RASTER_SCENE_FLOW_AXIS);
  const pixelCount = width * height;
  validateCapacity(id, 'grid pixel count', pixelCount, 1, MAXIMUM_RASTER_SCENE_FLOW_PIXELS);
  return {width, height, pixelCount};
}
