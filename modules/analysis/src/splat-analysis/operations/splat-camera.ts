// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RasterGridAffine} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS
} from './splat-limits';

/**
 * How a frame maps the scene to pixels (compile-time):
 *
 * - `'perspective'`: pinhole projection, `u = fx x / z + cx`, `v = fy y / z + cy`.
 * - `'orthographic'`: parallel projection, `u = x / sx + cx`, `v = y / sy + cy`.
 * - `'slice'`: the orthographic mapping, but each Gaussian is restricted to the plane `z = 0`
 *   instead of being projected along `z`.
 *
 * `(x, y, z)` is a point in camera space: x right, y down, z forward.
 */
export type GPUSplatCameraKind = 'perspective' | 'orthographic' | 'slice';

type GPUSplatCameraBase = {
  /**
   * Column-major 4x4 rigid transform from the scene frame to camera space (x right, y down,
   * z forward). Sixteen numbers. The upper 3x3 block must be a proper rotation within
   * the validation tolerance. Packing corrects excess Gram error before float32 encoding.
   */
  viewMatrix: readonly number[];
  /** Pixel coordinates `[cx, cy]` of the camera-space origin, with half-integer pixel centers. */
  principalPoint: readonly [number, number];
};

/** Pinhole camera. Depth is camera `z`; rows outside `[near, far]` are culled. */
export type GPUSplatPerspectiveCamera = GPUSplatCameraBase & {
  kind: 'perspective';
  /** Focal lengths `[fx, fy]` in pixels. */
  focalLength: readonly [number, number];
  /** Nearest accepted centre depth; positive. */
  near: number;
  /** Farthest accepted centre depth. */
  far: number;
};

/** Packs one splat pinhole as integer-centered row-major K and world-to-camera [R | t]. */
export function getGPUSplatPerspectiveCameraCalibration(camera: GPUSplatPerspectiveCamera): {
  intrinsics: Float32Array;
  extrinsics: Float32Array;
} {
  validateRequirement(
    CAMERA_IDENTIFIER,
    camera?.kind === 'perspective',
    "camera.kind must be 'perspective'"
  );
  const packed = getGPUSplatCameraParameterValues(camera);
  const layout = SPLAT_CAMERA_LAYOUT;
  return {
    intrinsics: new Float32Array([
      packed[layout.scaleX],
      0,
      packed[layout.principalPointX] - 0.5,
      0,
      packed[layout.scaleY],
      packed[layout.principalPointY] - 0.5,
      0,
      0,
      1
    ]),
    extrinsics: new Float32Array([
      packed[0],
      packed[4],
      packed[8],
      packed[12],
      packed[1],
      packed[5],
      packed[9],
      packed[13],
      packed[2],
      packed[6],
      packed[10],
      packed[14]
    ])
  };
}

/** Adapts zero-skew, integer-centered calibration to a splat pinhole's half-integer grid. */
export function getGPUSplatPerspectiveCameraFromCalibration(
  intrinsics: ArrayLike<number>,
  extrinsics: ArrayLike<number>,
  {near, far}: Pick<GPUSplatPerspectiveCamera, 'near' | 'far'>,
  id = CAMERA_IDENTIFIER
): GPUSplatPerspectiveCamera {
  validateRequirement(
    id,
    intrinsics?.length === 9 && extrinsics?.length === 12,
    'intrinsics and extrinsics must contain 9 and 12 row-major words'
  );
  validateRequirement(
    id,
    intrinsics[1] === 0 &&
      intrinsics[3] === 0 &&
      intrinsics[6] === 0 &&
      intrinsics[7] === 0 &&
      intrinsics[8] === 1,
    'intrinsics must be a zero-skew pinhole with homogeneous row [0, 0, 1]'
  );
  const camera: GPUSplatPerspectiveCamera = {
    kind: 'perspective',
    viewMatrix: [
      extrinsics[0],
      extrinsics[4],
      extrinsics[8],
      0,
      extrinsics[1],
      extrinsics[5],
      extrinsics[9],
      0,
      extrinsics[2],
      extrinsics[6],
      extrinsics[10],
      0,
      extrinsics[3],
      extrinsics[7],
      extrinsics[11],
      1
    ],
    focalLength: [intrinsics[0], intrinsics[4]],
    principalPoint: [intrinsics[2] + 0.5, intrinsics[5] + 0.5],
    near,
    far
  };
  validateSplatCamera(id, camera);
  return camera;
}

/** Parallel camera. Depth is camera `z`; rows outside `[near, far]` are culled. */
export type GPUSplatOrthographicCamera = GPUSplatCameraBase & {
  kind: 'orthographic';
  /** Scene units per pixel `[sx, sy]`. */
  pixelSize: readonly [number, number];
  /** Nearest accepted centre depth; may be zero or negative. */
  near: number;
  /** Farthest accepted centre depth. */
  far: number;
  /** Exact float32 scene z cutoff carried by cameras from {@link getSplatNadirCamera}. */
  nadirBottomElevation?: number;
};

/** Section plane `z = 0` of camera space, sampled on the orthographic pixel grid. */
export type GPUSplatSliceCamera = GPUSplatCameraBase & {
  kind: 'slice';
  /** Scene units per pixel `[sx, sy]`. */
  pixelSize: readonly [number, number];
};

/** Camera of one splat frame. The kind is compile-time; every number is per-frame. */
export type GPUSplatCamera =
  | GPUSplatPerspectiveCamera
  | GPUSplatOrthographicCamera
  | GPUSplatSliceCamera;

/**
 * North-up square-cell grid in the scene frame's horizontal plane: scene x is east, scene y is
 * north, scene z is up. Row 0 is the northern row; cell `(column, row)` covers
 * `[westEdge + column * cellSize, westEdge + (column + 1) * cellSize)` in x and
 * `(northEdge - (row + 1) * cellSize, northEdge - row * cellSize]` in y.
 */
export type GPUSplatRasterGrid = {
  /** Scene x of the west edge of column 0. */
  westEdge: number;
  /** Scene y of the north edge of row 0. */
  northEdge: number;
  /** Cell edge length in scene units. */
  cellSize: number;
  /** Number of columns. */
  width: number;
  /** Number of rows. */
  height: number;
};

const CAMERA_IDENTIFIER = 'gpu-splat-camera';

/** Largest departure from orthonormality accepted in a view matrix's rotation block. */
const VIEW_MATRIX_ROTATION_TOLERANCE = 1e-4;
/** Packed bases within one float32 epsilon of orthonormal stay byte-identical. */
const PACKED_VIEW_MATRIX_ROTATION_TOLERANCE = 2 ** -23;

function getPackedRotationGramError(matrix: ArrayLike<number>): number {
  let error = 0;
  for (let first = 0; first < 3; first++) {
    for (let second = first; second < 3; second++) {
      let product = 0;
      for (let row = 0; row < 3; row++) {
        product += Math.fround(matrix[first * 4 + row]) * Math.fround(matrix[second * 4 + row]);
      }
      error = Math.max(error, Math.abs(product - Number(first === second)));
    }
  }
  return error;
}

/**
 * Throws unless an image or section size is a pair of integers in
 * `[1, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS]`.
 *
 * @param id Contributor ID, for the message.
 * @param width Pixel columns.
 * @param height Pixel rows.
 */
export function validateSplatImageSize(id: string, width: number, height: number): void {
  validateCapacity(
    id,
    'width',
    width,
    1,
    GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
    'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'
  );
  validateCapacity(
    id,
    'height',
    height,
    1,
    GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
    'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'
  );
}

/**
 * Throws unless a grid has finite edges, a positive finite cell size and an accepted size.
 *
 * @param id Contributor ID, for the message.
 * @param grid Grid to check.
 */
export function validateSplatRasterGrid(id: string, grid: GPUSplatRasterGrid): void {
  validateRequirement(id, grid !== undefined && grid !== null, 'grid must be given');
  validateFiniteNumber(id, 'grid.westEdge', grid.westEdge);
  validateFiniteNumber(id, 'grid.northEdge', grid.northEdge);
  validateFiniteNumber(id, 'grid.cellSize', grid.cellSize);
  validateRequirement(id, Math.fround(grid.cellSize) > 0, 'grid.cellSize must be positive');
  validateSplatImageSize(id, grid.width, grid.height);
}

/**
 * Throws unless a camera has a rigid view matrix and finite, positive scales, and a consistent
 * depth range. Values are checked after rounding to float32, the precision the kernel receives.
 *
 * @param id Contributor ID, for the message.
 * @param camera Camera to check.
 */
export function validateSplatCamera(id: string, camera: GPUSplatCamera): void {
  validateRequirement(id, camera !== undefined && camera !== null, 'camera must be given');
  validateRequirement(
    id,
    camera.kind === 'perspective' || camera.kind === 'orthographic' || camera.kind === 'slice',
    "camera.kind must be 'perspective', 'orthographic' or 'slice'"
  );
  const matrix = camera.viewMatrix;
  validateRequirement(
    id,
    matrix !== undefined && matrix !== null && matrix.length === 16,
    'camera.viewMatrix must have 16 numbers'
  );
  for (let index = 0; index < 16; index++) {
    validateFiniteNumber(id, `camera.viewMatrix[${index}]`, matrix[index] as number);
  }
  const element = (row: number, column: number): number =>
    Math.fround(matrix[column * 4 + row] as number);
  const hasAffineLastRow =
    element(3, 0) === 0 && element(3, 1) === 0 && element(3, 2) === 0 && element(3, 3) === 1;
  const determinant =
    element(0, 0) * (element(1, 1) * element(2, 2) - element(1, 2) * element(2, 1)) -
    element(0, 1) * (element(1, 0) * element(2, 2) - element(1, 2) * element(2, 0)) +
    element(0, 2) * (element(1, 0) * element(2, 1) - element(1, 1) * element(2, 0));
  validateRequirement(
    id,
    hasAffineLastRow &&
      determinant > 0 &&
      getPackedRotationGramError(matrix) <= VIEW_MATRIX_ROTATION_TOLERANCE,
    'camera.viewMatrix must be a rigid transform: a rotation with determinant 1, a translation and a last row of 0, 0, 0, 1'
  );
  validateRequirement(
    id,
    camera.principalPoint !== undefined &&
      camera.principalPoint !== null &&
      camera.principalPoint.length === 2,
    'camera.principalPoint must have 2 numbers'
  );
  validateFiniteNumber(id, 'camera.principalPoint[0]', camera.principalPoint[0]);
  validateFiniteNumber(id, 'camera.principalPoint[1]', camera.principalPoint[1]);
  const scales = camera.kind === 'perspective' ? camera.focalLength : camera.pixelSize;
  const scaleName = camera.kind === 'perspective' ? 'camera.focalLength' : 'camera.pixelSize';
  validateRequirement(
    id,
    scales !== undefined && scales !== null && scales.length === 2,
    `${scaleName} must have 2 numbers`
  );
  for (let index = 0; index < 2; index++) {
    const scale = scales[index] as number;
    validateFiniteNumber(id, `${scaleName}[${index}]`, scale);
    const encoded = camera.kind === 'perspective' ? Math.fround(scale) : Math.fround(1 / scale);
    validateRequirement(
      id,
      scale > 0 && encoded > 0 && Number.isFinite(encoded),
      `${scaleName}[${index}] must be positive with a finite nonzero float32 encoding`
    );
  }
  if (camera.kind !== 'slice') {
    validateFiniteNumber(id, 'camera.near', camera.near);
    validateFiniteNumber(id, 'camera.far', camera.far);
    validateRequirement(
      id,
      Math.fround(camera.near) < Math.fround(camera.far),
      'camera.near must be less than camera.far'
    );
    if (camera.kind === 'perspective') {
      validateRequirement(
        id,
        Math.fround(camera.near) > 0,
        'camera.near must be positive for a perspective camera'
      );
    } else if (camera.nadirBottomElevation !== undefined) {
      validateFiniteNumber(id, 'camera.nadirBottomElevation', camera.nadirBottomElevation);
      validateRequirement(
        id,
        element(2, 0) === 0 &&
          element(2, 1) === 0 &&
          element(2, 2) === -1 &&
          Math.fround(camera.near) === 0 &&
          Math.fround(element(2, 3) - Math.fround(camera.nadirBottomElevation)) ===
            Math.fround(camera.far),
        'camera.nadirBottomElevation requires a downward world-z axis, near 0 and far matching the encoded elevation range'
      );
    }
  }
}

/**
 * Packs the per-frame numbers of a camera into `GPU_SPLAT_CAMERA_PARAMETER_LENGTH` float32 words:
 *
 * | Words | Value |
 * | --- | --- |
 * | 0 to 15 | view matrix, column-major |
 * | 16, 17 | pixels per camera unit: `fx, fy` (perspective) or `1 / sx, 1 / sy` (orthographic, slice) |
 * | 18, 19 | principal point `cx, cy` |
 * | 20, 21 | `near`, `far` (0 and 0 for a slice) |
 * | 22 | one when a nadir scene-elevation cutoff is supplied, zero otherwise |
 * | 23 | encoded nadir bottom elevation when word 22 is one, zero otherwise |
 *
 * The camera kind is compile-time and is not packed.
 * Rotation blocks with packed Gram error above one float32 epsilon are orthonormalized in
 * float64 before encoding. Forward projection and transpose-based inverse users should use
 * these same packed words. The camera translation is encoded independently.
 * A transpose round trip can move a point by up to `3 * e * |cameraPoint - translation|`
 * in camera units from basis error, where `e` is the largest absolute entry of
 * `RᵀR - I` (about one float32 epsilon, `2^-23`). For orthographic pixels, divide this
 * bound by the smaller pixel size. For perspective, use the local projection scale, including
 * its sensitivity to depth. Keep this error small compared with a pixel and use
 * GPUSplatTransform to keep scene coordinates and camera translation near the origin.
 *
 * @param camera Camera to pack.
 * @param id Contributor ID for validation messages.
 */
export function getGPUSplatCameraParameterValues(
  camera: GPUSplatCamera,
  id: string = CAMERA_IDENTIFIER
): Float32Array {
  validateSplatCamera(id, camera);
  const values = new Float32Array(GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  values.set(camera.viewMatrix, 0);
  if (getPackedRotationGramError(values) > PACKED_VIEW_MATRIX_ROTATION_TOLERANCE) {
    const matrix = camera.viewMatrix;
    const right = getUnitVector(id, 'camera x axis', [matrix[0], matrix[4], matrix[8]]);
    const forward = getUnitVector(
      id,
      'camera z axis',
      getCrossProduct(right, [matrix[1], matrix[5], matrix[9]])
    );
    const down = getCrossProduct(forward, right);
    for (let column = 0; column < 3; column++) {
      values[column * 4] = right[column];
      values[column * 4 + 1] = down[column];
      values[column * 4 + 2] = forward[column];
    }
  }
  if (camera.kind === 'perspective') {
    values[SPLAT_CAMERA_LAYOUT.scaleX] = camera.focalLength[0];
    values[SPLAT_CAMERA_LAYOUT.scaleY] = camera.focalLength[1];
  } else {
    values[SPLAT_CAMERA_LAYOUT.scaleX] = 1 / camera.pixelSize[0];
    values[SPLAT_CAMERA_LAYOUT.scaleY] = 1 / camera.pixelSize[1];
  }
  values[SPLAT_CAMERA_LAYOUT.principalPointX] = camera.principalPoint[0];
  values[SPLAT_CAMERA_LAYOUT.principalPointY] = camera.principalPoint[1];
  if (camera.kind !== 'slice') {
    values[SPLAT_CAMERA_LAYOUT.near] = camera.near;
    values[SPLAT_CAMERA_LAYOUT.far] = camera.far;
  }
  if (camera.kind === 'orthographic' && camera.nadirBottomElevation !== undefined) {
    values[SPLAT_CAMERA_LAYOUT.hasNadirBottomElevation] = 1;
    values[SPLAT_CAMERA_LAYOUT.nadirBottomElevation] = camera.nadirBottomElevation;
  }
  return values;
}

type Vector3 = readonly [number, number, number];

function getDifference(first: Vector3, second: Vector3): [number, number, number] {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function getCrossProduct(first: Vector3, second: Vector3): [number, number, number] {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function getDotProduct(first: Vector3, second: Vector3): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function getUnitVector(id: string, name: string, vector: Vector3): [number, number, number] {
  const length = Math.hypot(vector[0], vector[1], vector[2]);
  validateRequirement(
    id,
    Number.isFinite(length) && length > 0,
    `${name} must have a finite nonzero length`
  );
  return [vector[0] / length, vector[1] / length, vector[2] / length];
}

/** Column-major view matrix whose rows are the camera axes and whose camera origin is `origin`. */
function getViewMatrixFromAxes(
  right: Vector3,
  down: Vector3,
  forward: Vector3,
  origin: Vector3
): number[] {
  return [
    right[0],
    down[0],
    forward[0],
    0,
    right[1],
    down[1],
    forward[1],
    0,
    right[2],
    down[2],
    forward[2],
    0,
    -getDotProduct(right, origin),
    -getDotProduct(down, origin),
    -getDotProduct(forward, origin),
    1
  ];
}

/** Props of {@link getSplatLookAtCamera}. */
export type SplatLookAtCameraProps = {
  /** Camera centre in the scene frame. */
  eye: Vector3;
  /** A scene point on the optical axis. */
  target: Vector3;
  /** Scene direction that appears upward in the image. Defaults to scene z. */
  up?: Vector3;
  /** Full vertical field of view in degrees, in `(0, 180)`. */
  verticalFieldOfViewDegrees: number;
  /** Pixel columns. */
  width: number;
  /** Pixel rows. */
  height: number;
  /** Nearest accepted centre depth; positive. */
  near: number;
  /** Farthest accepted centre depth. */
  far: number;
};

/**
 * Returns the perspective camera at `eye` looking at `target`, with square pixels and the
 * principal point at the image centre.
 */
export function getSplatLookAtCamera(props: SplatLookAtCameraProps): GPUSplatPerspectiveCamera {
  const id = CAMERA_IDENTIFIER;
  validateSplatImageSize(id, props.width, props.height);
  validateFiniteNumber(id, 'verticalFieldOfViewDegrees', props.verticalFieldOfViewDegrees);
  validateRequirement(
    id,
    props.verticalFieldOfViewDegrees > 0 && props.verticalFieldOfViewDegrees < 180,
    'verticalFieldOfViewDegrees must be in (0, 180)'
  );
  const forward = getUnitVector(id, 'target - eye', getDifference(props.target, props.eye));
  const right = getUnitVector(
    id,
    'cross(target - eye, up)',
    getCrossProduct(forward, props.up ?? [0, 0, 1])
  );
  const down = getCrossProduct(forward, right);
  const focalLength =
    props.height / 2 / Math.tan((props.verticalFieldOfViewDegrees * Math.PI) / 360);
  const camera: GPUSplatPerspectiveCamera = {
    kind: 'perspective',
    viewMatrix: getViewMatrixFromAxes(right, down, forward, props.eye),
    focalLength: [focalLength, focalLength],
    principalPoint: [props.width / 2, props.height / 2],
    near: props.near,
    far: props.far
  };
  validateSplatCamera(id, camera);
  return camera;
}

/** Elevation range of {@link getSplatNadirCamera}. */
export type SplatNadirCameraProps = {
  /** Scene z of the camera plane; splat centres above it are culled. */
  topElevation: number;
  /** Lowest scene z kept; splat centres below it are culled. */
  bottomElevation: number;
};

/**
 * Returns the orthographic camera that looks straight down on a north-up grid: camera x is east,
 * camera y is south, camera z is down, pixel `(column, row)` is grid cell `(column, row)`, and
 * `elevation = topElevation - depth` using the float32-encoded top elevation. Both elevation
 * endpoints are encoded before forming the inclusive depth range. The encoded lower elevation
 * is also included separately because adjacent elevations can round to the same float32 depth.
 *
 * The principal point carries the horizontal grid-edge residuals left by float32 translation
 * rounding. Scene positions still round independently. To keep position rounding below one
 * eighth of a cell, use a local origin once float32 coordinate spacing reaches one quarter of a
 * cell. For 0.25 m cells this starts at 524,288 m on either horizontal axis. Rebase both the
 * scene positions and the grid edges by the same origin.
 */
export function getSplatNadirCamera(
  grid: GPUSplatRasterGrid,
  props: SplatNadirCameraProps
): GPUSplatOrthographicCamera {
  const id = CAMERA_IDENTIFIER;
  validateSplatRasterGrid(id, grid);
  validateFiniteNumber(id, 'topElevation', props.topElevation);
  validateFiniteNumber(id, 'bottomElevation', props.bottomElevation);
  const topElevation = Math.fround(props.topElevation);
  const bottomElevation = Math.fround(props.bottomElevation);
  validateRequirement(
    id,
    bottomElevation < topElevation,
    'bottomElevation must be less than topElevation in float32'
  );
  const westEdge = Math.fround(grid.westEdge);
  const northEdge = Math.fround(grid.northEdge);
  const camera: GPUSplatOrthographicCamera = {
    kind: 'orthographic',
    viewMatrix: getViewMatrixFromAxes(
      [1, 0, 0],
      [0, -1, 0],
      [0, 0, -1],
      [westEdge, northEdge, topElevation]
    ),
    pixelSize: [grid.cellSize, grid.cellSize],
    principalPoint: [
      (westEdge - grid.westEdge) / grid.cellSize,
      (grid.northEdge - northEdge) / grid.cellSize
    ],
    near: 0,
    far: topElevation - bottomElevation,
    nadirBottomElevation: bottomElevation
  };
  validateSplatCamera(id, camera);
  return camera;
}

/** Props of {@link getSplatSliceCamera}. */
export type SplatSliceCameraProps = {
  /** Scene position of the top-left corner of pixel `(0, 0)`; a point on the plane. */
  origin: Vector3;
  /** In-plane scene direction of increasing column. */
  columnDirection: Vector3;
  /** In-plane scene direction of increasing row; must be perpendicular to `columnDirection`. */
  rowDirection: Vector3;
  /** Scene units per pixel along columns and rows. */
  pixelSize: number;
};

/**
 * Returns the slice camera of the plane through `origin` spanned by `columnDirection` and
 * `rowDirection`. The plane normal (camera z) is `cross(columnDirection, rowDirection)`.
 */
export function getSplatSliceCamera(props: SplatSliceCameraProps): GPUSplatSliceCamera {
  const id = CAMERA_IDENTIFIER;
  const right = getUnitVector(id, 'columnDirection', props.columnDirection);
  const rowDirection = getUnitVector(id, 'rowDirection', props.rowDirection);
  validateRequirement(
    id,
    Math.abs(getDotProduct(right, rowDirection)) <= VIEW_MATRIX_ROTATION_TOLERANCE,
    'columnDirection and rowDirection must be perpendicular'
  );
  // Remove the accepted rounding residual so the returned basis has an orthogonal inverse.
  const forward = getUnitVector(id, 'section plane normal', getCrossProduct(right, rowDirection));
  const down = getCrossProduct(forward, right);
  const camera: GPUSplatSliceCamera = {
    kind: 'slice',
    viewMatrix: getViewMatrixFromAxes(right, down, forward, props.origin),
    pixelSize: [props.pixelSize, props.pixelSize],
    principalPoint: [0, 0]
  };
  validateSplatCamera(id, camera);
  return camera;
}

/** Props of {@link getSplatVerticalSectionCamera}. */
export type SplatVerticalSectionCameraProps = {
  /** Scene `[x, y]` where the section starts (column 0). */
  start: readonly [number, number];
  /** Scene `[x, y]` where the section ends. */
  end: readonly [number, number];
  /** Scene z of the top row's upper edge. */
  topElevation: number;
  /** Scene z the section reaches down to. */
  bottomElevation: number;
  /** Scene units per pixel along the line and vertically. */
  pixelSize: number;
};

/** Slice camera of a vertical section with its pixel size. */
export type SplatVerticalSection = {
  camera: GPUSplatSliceCamera;
  /** Pixel columns: distance along the line. */
  width: number;
  /** Pixel rows: row 0 is the top. */
  height: number;
};

function getSectionCellCount(
  start: readonly [number, number],
  end: readonly [number, number],
  pixelSize: number
): number {
  // Decode the original endpoints before subtracting so both axes use their exact binary
  // spans. Squared distances on a common binary scale can be compared as integers.
  const encoding = new DataView(new ArrayBuffer(8));
  const values = [...start, ...end, pixelSize].map(value => {
    encoding.setFloat64(0, value);
    const bits = encoding.getBigUint64(0);
    const exponentBits = Number((bits >> 52n) & 0x7ffn);
    const magnitude = (bits & 0x000fffffffffffffn) | (exponentBits ? 1n << 52n : 0n);
    const significand = bits >> 63n ? -magnitude : magnitude;
    return {significand, exponent: Math.max(1, exponentBits) - 1075};
  });
  const commonExponent = Math.min(...values.map(value => value.exponent));
  const [startX, startY, endX, endY, cell] = values.map(
    ({significand, exponent}) => significand << BigInt(exponent - commonExponent)
  );
  const squaredLength = (endX - startX) ** 2n + (endY - startY) ** 2n;
  let lower = 0;
  let upper = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1;
  while (lower < upper) {
    const middle = Math.floor((lower + upper) / 2);
    const edge = BigInt(middle) * cell;
    if (squaredLength <= edge * edge) upper = middle;
    else lower = middle + 1;
  }
  return lower;
}

/**
 * Returns the slice camera of the vertical section from `start` to `end`: columns run along the
 * line, rows run downward from `topElevation`, so pixel `(column, row)` is centred at distance
 * `(column + 0.5) * pixelSize` along the line and elevation
 * `topElevation - (row + 0.5) * pixelSize`. Both dimensions count cells using the exact
 * binary values of the supplied endpoints and pixel size.
 */
export function getSplatVerticalSectionCamera(
  props: SplatVerticalSectionCameraProps
): SplatVerticalSection {
  const id = CAMERA_IDENTIFIER;
  validateFiniteNumber(id, 'pixelSize', props.pixelSize);
  validateRequirement(id, Math.fround(props.pixelSize) > 0, 'pixelSize must be positive');
  validateFiniteNumber(id, 'topElevation', props.topElevation);
  validateFiniteNumber(id, 'bottomElevation', props.bottomElevation);
  validateRequirement(
    id,
    props.bottomElevation < props.topElevation,
    'bottomElevation must be less than topElevation'
  );
  validateRequirement(id, props.start.every(Number.isFinite), 'start must have finite coordinates');
  validateRequirement(id, props.end.every(Number.isFinite), 'end must have finite coordinates');
  const horizontal: Vector3 = [props.end[0] - props.start[0], props.end[1] - props.start[1], 0];
  const width = getSectionCellCount(props.start, props.end, props.pixelSize);
  const height = getSectionCellCount(
    [0, props.bottomElevation],
    [0, props.topElevation],
    props.pixelSize
  );
  validateSplatImageSize(id, width, height);
  return {
    camera: getSplatSliceCamera({
      origin: [props.start[0], props.start[1], props.topElevation],
      columnDirection: horizontal,
      rowDirection: [0, 0, -1],
      pixelSize: props.pixelSize
    }),
    width,
    height
  };
}

/**
 * Returns the raster grid contract (size and affine, area pixels) of a splat grid, for handing an
 * elevation or orthomosaic raster to the raster and terrain contributors.
 */
export function getRasterGridAffineFromSplatGrid(grid: GPUSplatRasterGrid): RasterGridAffine {
  validateSplatRasterGrid(CAMERA_IDENTIFIER, grid);
  return {
    width: grid.width,
    height: grid.height,
    affine: [grid.cellSize, 0, grid.westEdge, 0, -grid.cellSize, grid.northEdge],
    pixelInterpretation: 'area'
  };
}
