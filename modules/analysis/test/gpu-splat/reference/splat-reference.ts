// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatCameraParameterValues,
  type GPUSplatCamera,
  type GPUSplatCameraKind
} from '../../../src/splat-analysis/operations/splat-camera';
import {
  GPU_SPLAT_FRAME_RECORD_AMPLITUDE,
  GPU_SPLAT_FRAME_RECORD_CONIC_A,
  GPU_SPLAT_FRAME_RECORD_CONIC_B,
  GPU_SPLAT_FRAME_RECORD_CONIC_C,
  GPU_SPLAT_FRAME_RECORD_DEPTH,
  GPU_SPLAT_FRAME_RECORD_MEAN_X,
  GPU_SPLAT_FRAME_RECORD_MEAN_Y,
  GPU_SPLAT_FRAME_RECORD_RADIUS
} from '../../../src/splat-analysis/operations/splat-frame-port';
import {
  GPU_SPLAT_DEFAULT_LOW_PASS_VARIANCE,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_DEFAULT_SUPPORT_SIGMA,
  GPU_SPLAT_DEFAULT_TILE_SIZE,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_ALPHA,
  GPU_SPLAT_TRANSMITTANCE_FLOOR
} from '../../../src/splat-analysis/operations/splat-limits';

/** Decoded scene columns in the formats and component order documented for GPUSplatScene. */
export type SplatReferenceScene = {
  positions: ArrayLike<number>;
  scales: ArrayLike<number>;
  rotations: ArrayLike<number>;
  opacities: ArrayLike<number>;
  colors?: ArrayLike<number>;
  semanticIds?: ArrayLike<number>;
  mask?: ArrayLike<number>;
};

/** Image and projection settings; an omitted pair capacity retains every listed pair. */
export type SplatReferenceFrameOptions = {
  width: number;
  height: number;
  tileSize?: number;
  lowPassVariance?: number;
  supportSigma?: number;
  pairCapacity?: number;
  /** Use authored values only for independent mathematical oracles. Default: packed. */
  cameraPrecision?: 'packed' | 'authored';
};

/** Float64 frame records, their raw rounded words, and a bounded CSR built from float64. */
export type SplatReferenceFrame = {
  cameraKind: GPUSplatCameraKind;
  width: number;
  height: number;
  tileSize: number;
  rowCount: number;
  /** Original pair limit, if the caller supplied one. */
  pairCapacity?: number;
  /** Rounded record words. For a checked GPU fixture, use `packSplatReferenceFrameForGPU`. */
  records: Float32Array;
  recordsFloat64: Float64Array;
  tileOffsets: Uint32Array;
  sceneRows: Uint32Array;
  count: number;
  requiredCount: number;
  overflow: number;
  invalidCount: number;
};

/** One accepted alpha sample, its blending weight, incoming transmittance and centre depth. */
export type SplatReferenceContribution = {
  row: number;
  alpha: number;
  weight: number;
  transmittanceBefore: number;
  depth: number;
};

/** The contributing rows and the total opacity and transmittance at a position. */
export type SplatReferenceComposite = {
  contributions: SplatReferenceContribution[];
  opacity: number;
  transmittance: number;
};

/** Alpha acceptance, ordering and support controls for the brute-force walk. */
export type SplatReferenceCompositeOptions = {
  minimumAlpha?: number;
  transmittanceFloor?: number;
  /** Defaults to front-to-back, except for slices. False uses alpha weights and visits all rows. */
  ordered?: boolean;
  /** Defaults to the GPU's conservative tile membership. False retains the Gaussian tails. */
  clipToSupport?: boolean;
};

type Vector3 = [number, number, number];
type TileRectangle = {left: number; right: number; top: number; bottom: number};
type FrameShape = Pick<SplatReferenceFrame, 'width' | 'height' | 'tileSize'>;
type FrameRecords = Float32Array | Float64Array;

// Packing must retain the quadratic to within this relative error in every direction.
const PACKED_CONIC_RELATIVE_TOLERANCE = 1e-4;

function readVector3(column: ArrayLike<number>, row: number): Vector3 {
  return [column[row * 3], column[row * 3 + 1], column[row * 3 + 2]];
}

function dot(first: Vector3, second: Vector3): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Vector3, second: Vector3): Vector3 {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function transformToCamera(matrix: readonly number[], vector: Vector3, point: boolean): Vector3 {
  function transformComponent(row: number): number {
    return (
      matrix[row] * vector[0] +
      matrix[4 + row] * vector[1] +
      matrix[8 + row] * vector[2] +
      (point ? matrix[12 + row] : 0)
    );
  }
  return [transformComponent(0), transformComponent(1), transformComponent(2)];
}

type CameraPrecision = NonNullable<SplatReferenceFrameOptions['cameraPrecision']>;
type ReferenceCamera = GPUSplatCamera & {packedPixelScale?: readonly [number, number]};

function getReferenceCamera(camera: GPUSplatCamera, precision: CameraPrecision): ReferenceCamera {
  const words = getGPUSplatCameraParameterValues(camera, 'splat-reference');
  if (precision === 'authored') return camera;
  const viewMatrix = Array.from(words.subarray(0, 16));
  const principalPoint = [words[18], words[19]] as const;
  if (camera.kind === 'perspective') {
    return {
      ...camera,
      viewMatrix,
      principalPoint,
      focalLength: [words[16], words[17]],
      near: words[20],
      far: words[21]
    };
  }
  const packedPixelScale = [words[16], words[17]] as const;
  const pixelSize = [1 / packedPixelScale[0], 1 / packedPixelScale[1]] as const;
  if (camera.kind === 'slice') {
    return {...camera, viewMatrix, principalPoint, pixelSize, packedPixelScale};
  }
  return {
    ...camera,
    viewMatrix,
    principalPoint,
    pixelSize,
    packedPixelScale,
    near: words[20],
    far: words[21],
    nadirBottomElevation: words[22] === 1 ? words[23] : undefined
  };
}

function isExactCircularRadius(factors: readonly number[], radius: number): boolean {
  const encoding = new DataView(new ArrayBuffer(8));
  let mantissa = 1n;
  let exponent = 0;
  for (const factor of factors) {
    encoding.setFloat64(0, factor);
    const word = encoding.getBigUint64(0);
    const biased = Number((word >> 52n) & 0x7ffn);
    const fraction = word & 0xfffffffffffffn;
    mantissa *= biased === 0 ? fraction : (1n << 52n) | fraction;
    exponent += Math.max(1, biased) - 1075;
  }
  return exponent >= 0
    ? mantissa << BigInt(exponent) === BigInt(radius)
    : mantissa === BigInt(radius) << BigInt(-exponent);
}

/** Apply the quaternion to a vector using the double cross product form. */
function rotate(vector: Vector3, scalar: number, imaginary: Vector3): Vector3 {
  const first = cross(imaginary, vector);
  const second = cross(imaginary, first);
  return [
    vector[0] + 2 * (scalar * first[0] + second[0]),
    vector[1] + 2 * (scalar * first[1] + second[1]),
    vector[2] + 2 * (scalar * first[2] + second[2])
  ];
}

function computeRecord(
  camera: ReferenceCamera,
  position: Vector3,
  scales: Vector3,
  rotation: readonly number[],
  amplitude: number,
  lowPassVariance: number,
  supportSigma: number,
  cameraPrecision: CameraPrecision
): number[] | undefined {
  const [horizontal, vertical, depth] = transformToCamera(camera.viewMatrix, position, true);
  if (camera.kind === 'orthographic' && camera.nadirBottomElevation !== undefined) {
    if (
      position[2] < Math.fround(camera.nadirBottomElevation) ||
      position[2] > Math.fround(camera.viewMatrix[14])
    ) {
      return undefined;
    }
  } else if (camera.kind !== 'slice') {
    const clipDepth = cameraPrecision === 'packed' ? Math.fround(depth) : depth;
    if (clipDepth < camera.near || clipDepth > camera.far) return undefined;
  }

  const localAxes: Vector3[] = [
    [scales[0], 0, 0],
    [0, scales[1], 0],
    [0, 0, scales[2]]
  ];
  // A rotation about a symmetry axis leaves the covariance invariant. Keep the original
  // factor in this case so rotation roundoff cannot cross an integer support boundary.
  const spherical = scales[0] === scales[1] && scales[1] === scales[2];
  const symmetryRotation =
    (scales[1] === scales[2] && rotation[2] === 0 && rotation[3] === 0) ||
    (scales[0] === scales[2] && rotation[1] === 0 && rotation[3] === 0) ||
    (scales[0] === scales[1] && rotation[1] === 0 && rotation[2] === 0);
  let axes = localAxes;
  if (!spherical && !symmetryRotation) {
    const largest = Math.max(...rotation.map(Math.abs));
    const [scalar, first, second, third] = rotation.map(component => component / largest);
    const length = Math.hypot(scalar, first, second, third);
    const imaginary: Vector3 = [first / length, second / length, third / length];
    axes = localAxes.map(axis => rotate(axis, scalar / length, imaginary));
  }
  if (!spherical) axes = axes.map(axis => transformToCamera(camera.viewMatrix, axis, false));
  let meanHorizontal = horizontal;
  let meanVertical = vertical;
  let horizontalScale: number;
  let verticalScale: number;
  let projectedAxes = axes;
  if (camera.kind === 'perspective') {
    horizontalScale = camera.focalLength[0] / depth;
    verticalScale = camera.focalLength[1] / depth;
    projectedAxes = axes.map(([firstAxis, secondAxis, thirdAxis]) => [
      firstAxis - (horizontal / depth) * thirdAxis,
      secondAxis - (vertical / depth) * thirdAxis,
      0
    ]);
  } else {
    horizontalScale = camera.packedPixelScale?.[0] ?? 1 / camera.pixelSize[0];
    verticalScale = camera.packedPixelScale?.[1] ?? 1 / camera.pixelSize[1];
    if (camera.kind === 'slice') {
      // Conditioning on z = 0 subtracts the linear regression on z from the mean
      // and from each covariance-factor row. This is equivalent to the precision block.
      const depthCoefficients: Vector3 = [axes[0][2], axes[1][2], axes[2][2]];
      const depthDeviation = Math.hypot(...depthCoefficients);
      if (!(depthDeviation > 0) || !Number.isFinite(depthDeviation)) return undefined;
      const normal: Vector3 = [
        depthCoefficients[0] / depthDeviation,
        depthCoefficients[1] / depthDeviation,
        depthCoefficients[2] / depthDeviation
      ];
      const horizontalAlongNormal = dot([axes[0][0], axes[1][0], axes[2][0]], normal);
      const verticalAlongNormal = dot([axes[0][1], axes[1][1], axes[2][1]], normal);
      const standardDistance = depth / depthDeviation;
      meanHorizontal -= horizontalAlongNormal * standardDistance;
      meanVertical -= verticalAlongNormal * standardDistance;
      amplitude *= Math.exp(-0.5 * standardDistance ** 2);
      projectedAxes = axes.map(([firstAxis, secondAxis], axis) => [
        firstAxis - horizontalAlongNormal * normal[axis],
        secondAxis - verticalAlongNormal * normal[axis],
        0
      ]);
    }
  }
  const meanX = meanHorizontal * horizontalScale + camera.principalPoint[0];
  const meanY = meanVertical * verticalScale + camera.principalPoint[1];
  const screenX: Vector3 = [
    projectedAxes[0][0] * horizontalScale,
    projectedAxes[1][0] * horizontalScale,
    projectedAxes[2][0] * horizontalScale
  ];
  const screenY: Vector3 = [
    projectedAxes[0][1] * verticalScale,
    projectedAxes[1][1] * verticalScale,
    projectedAxes[2][1] * verticalScale
  ];
  const diagonalVariance = camera.kind === 'slice' ? 0 : lowPassVariance;
  const varianceX = dot(screenX, screenX) + diagonalVariance;
  const varianceY = dot(screenY, screenY) + diagonalVariance;
  const covariance = dot(screenX, screenY);
  // Gram determinant plus the low-pass terms. No subtraction of nearly equal variances.
  const minors = cross(screenX, screenY);
  const determinant =
    dot(minors, minors) + diagonalVariance * (varianceX + varianceY - diagonalVariance);
  if (!(determinant > 0) || !Number.isFinite(determinant)) return undefined;
  const majorVariance =
    (varianceX + varianceY + Math.hypot(varianceX - varianceY, 2 * covariance)) / 2;
  let radius = Math.ceil(supportSigma * Math.sqrt(majorVariance));
  if (
    camera.kind === 'orthographic' &&
    lowPassVariance === 0 &&
    !spherical &&
    !symmetryRotation &&
    horizontalScale === verticalScale &&
    radius > 1 &&
    radius <= 2 ** 24
  ) {
    const [major, middle] = [...scales].sort((first, second) => second - first);
    const candidate = radius - 1;
    if (
      major === middle &&
      [0, 4, 8].every(column => {
        const axis = camera.viewMatrix.slice(column, column + 3).map(Math.abs);
        return (
          axis.every(value => value === 0 || value === 1) &&
          axis.reduce<number>((sum, value) => sum + value, 0) === 1
        );
      }) &&
      isExactCircularRadius([major, horizontalScale, supportSigma], candidate)
    ) {
      // The projection plane intersects the two-dimensional major eigenspace, so the
      // projected major deviation is exactly the circular scale in square pixels.
      radius = candidate;
    }
  }
  const record = [
    meanX,
    meanY,
    depth,
    varianceY / determinant,
    -covariance / determinant,
    varianceX / determinant,
    amplitude,
    radius
  ];
  return record.every(Number.isFinite) ? record : undefined;
}

function getTileRectangle(
  meanX: number,
  meanY: number,
  radius: number,
  {width, height, tileSize}: FrameShape
): TileRectangle | undefined {
  if (radius <= 0) return undefined;
  const left = getSupportEndpoint(meanX, -radius);
  const right = getSupportEndpoint(meanX, radius);
  const top = getSupportEndpoint(meanY, -radius);
  const bottom = getSupportEndpoint(meanY, radius);
  if (right < 0 || left >= width || bottom < 0 || top >= height) return undefined;
  return {
    left: Math.floor(Math.max(left, 0) / tileSize),
    right: Math.floor(Math.min(right, width - 1) / tileSize),
    top: Math.floor(Math.max(top, 0) / tileSize),
    bottom: Math.floor(Math.min(bottom, height - 1) / tileSize)
  };
}

function getSupportEndpoint(mean: number, signedRadius: number): number {
  // Radius is integral. Floor before adding it to retain a centre just below a tile edge.
  // Large opposite-signed operands near the image cancel exactly by Sterbenz's lemma.
  return Math.max(Math.abs(mean), Math.abs(signedRadius)) <= 2 ** 52
    ? Math.floor(mean) + signedRadius
    : Math.floor(mean + signedRadius);
}

function getDepthComparison(records: FrameRecords) {
  return (first: number, second: number) =>
    records[first * GPU_SPLAT_FRAME_RECORD_STRIDE + GPU_SPLAT_FRAME_RECORD_DEPTH] -
      records[second * GPU_SPLAT_FRAME_RECORD_STRIDE + GPU_SPLAT_FRAME_RECORD_DEPTH] ||
    first - second;
}

function getSplatLists(records: FrameRecords, shape: FrameShape, pairCapacity?: number) {
  const tileColumns = Math.ceil(shape.width / shape.tileSize);
  const tiles: number[][] = Array.from(
    {length: tileColumns * Math.ceil(shape.height / shape.tileSize)},
    () => []
  );
  let requiredCount = 0;
  let count = 0;
  const pairLimit = pairCapacity ?? Infinity;
  for (let offset = 0; offset < records.length; offset += GPU_SPLAT_FRAME_RECORD_STRIDE) {
    const rectangle = getTileRectangle(
      records[offset + GPU_SPLAT_FRAME_RECORD_MEAN_X],
      records[offset + GPU_SPLAT_FRAME_RECORD_MEAN_Y],
      records[offset + GPU_SPLAT_FRAME_RECORD_RADIUS],
      shape
    );
    if (!rectangle) continue;
    requiredCount +=
      (rectangle.right - rectangle.left + 1) * (rectangle.bottom - rectangle.top + 1);
    const row = offset / GPU_SPLAT_FRAME_RECORD_STRIDE;
    for (let tileRow = rectangle.top; tileRow <= rectangle.bottom && count < pairLimit; tileRow++) {
      for (let column = rectangle.left; column <= rectangle.right && count < pairLimit; column++) {
        tiles[tileRow * tileColumns + column].push(row);
        count++;
      }
    }
  }
  const sceneRows = new Uint32Array(pairCapacity ?? requiredCount);
  const tileOffsets = new Uint32Array(tiles.length + 1);
  const compareDepth = getDepthComparison(records);
  for (const [tile, rows] of tiles.entries()) {
    sceneRows.set(rows.sort(compareDepth), tileOffsets[tile]);
    tileOffsets[tile + 1] = tileOffsets[tile] + rows.length;
  }
  return {tileOffsets, sceneRows, count, requiredCount, overflow: Number(count < requiredCount)};
}

/**
 * Projects and bins a small scene in float64 using actual packed camera words by default.
 * Set cameraPrecision to authored for an independent mathematical oracle.
 * Masked rows are discarded before validation.
 * Culled records are zeroed. On overflow, pairs are retained in scene row order and then tile
 * order before each tile's retained rows are sorted by depth and row.
 */
export function computeSplatFrameOnCPU(
  scene: SplatReferenceScene,
  camera: GPUSplatCamera,
  options: SplatReferenceFrameOptions
): SplatReferenceFrame {
  const {
    width,
    height,
    tileSize = GPU_SPLAT_DEFAULT_TILE_SIZE,
    lowPassVariance = GPU_SPLAT_DEFAULT_LOW_PASS_VARIANCE,
    supportSigma = GPU_SPLAT_DEFAULT_SUPPORT_SIGMA,
    pairCapacity,
    cameraPrecision = 'packed'
  } = options;
  const referenceCamera = getReferenceCamera(camera, cameraPrecision);
  for (const [name, value] of Object.entries({width, height, tileSize})) {
    if (!Number.isSafeInteger(value) || value < 1) {
      throw new Error(`splat-reference ${name} must be a positive integer`);
    }
  }
  if (!Number.isFinite(lowPassVariance) || lowPassVariance < 0) {
    throw new Error('splat-reference lowPassVariance must be finite and nonnegative');
  }
  if (!Number.isFinite(supportSigma) || supportSigma <= 0) {
    throw new Error('splat-reference supportSigma must be finite and positive');
  }
  if (
    pairCapacity !== undefined &&
    (!Number.isSafeInteger(pairCapacity) || pairCapacity < 0 || pairCapacity > 0xffffffff)
  ) {
    throw new Error('splat-reference pairCapacity must be an integer in [0, 4294967295]');
  }

  const rowCount = scene.opacities.length;
  for (const [name, stride] of [
    ['positions', 3],
    ['scales', 3],
    ['rotations', 4],
    ['colors', 4],
    ['semanticIds', 1],
    ['mask', 1]
  ] as const) {
    const column = scene[name];
    if (column === undefined && (name === 'colors' || name === 'semanticIds' || name === 'mask')) {
      continue;
    }
    if (column?.length !== rowCount * stride) {
      throw new Error(`splat-reference scene.${name} must have ${rowCount * stride} values`);
    }
  }
  const recordsFloat64 = new Float64Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const shape = {width, height, tileSize};
  let invalidCount = 0;
  for (let row = 0; row < rowCount; row++) {
    if (scene.mask?.[row] === 0) continue;
    const position = readVector3(scene.positions, row);
    const scales = readVector3(scene.scales, row);
    const rotation = Array.from(
      {length: 4},
      (_, component) => scene.rotations[row * 4 + component]
    );
    const opacity = scene.opacities[row];
    if (
      ![...position, ...scales, ...rotation, opacity].every(Number.isFinite) ||
      scales.some(scale => scale <= 0) ||
      rotation.every(component => component === 0) ||
      opacity < 0 ||
      opacity > 1
    ) {
      invalidCount++;
      continue;
    }
    const record = computeRecord(
      referenceCamera,
      position,
      scales,
      rotation,
      opacity,
      lowPassVariance,
      supportSigma,
      cameraPrecision
    );
    if (!record) continue;
    const rectangle = getTileRectangle(
      record[GPU_SPLAT_FRAME_RECORD_MEAN_X],
      record[GPU_SPLAT_FRAME_RECORD_MEAN_Y],
      record[GPU_SPLAT_FRAME_RECORD_RADIUS],
      shape
    );
    if (!rectangle) continue;
    recordsFloat64.set(record, row * GPU_SPLAT_FRAME_RECORD_STRIDE);
  }
  return {
    cameraKind: camera.kind,
    ...shape,
    rowCount,
    pairCapacity,
    records: Float32Array.from(recordsFloat64),
    recordsFloat64,
    ...getSplatLists(recordsFloat64, shape, pairCapacity),
    invalidCount
  };
}

/**
 * Prepares a checked fixture for GPU upload. The CSR is rebuilt from the packed means and
 * radii and sorts by packed depth, so a depth tie introduced by rounding uses scene row order.
 * Throws if the conic's packing error cannot be bounded to a relative 1e-4 in every direction.
 * The float64 reference continues to retain those rows for mathematical comparisons.
 */
export function packSplatReferenceFrameForGPU(
  frame: SplatReferenceFrame
): Omit<SplatReferenceFrame, 'recordsFloat64'> {
  const {recordsFloat64, cameraKind, width, height, tileSize, rowCount, invalidCount} = frame;
  // Hand-built fixtures predating pairCapacity use their supplied pair view as the limit.
  const pairCapacity = Object.hasOwn(frame, 'pairCapacity')
    ? frame.pairCapacity
    : frame.sceneRows.length;
  const shape = {width, height, tileSize};
  const records = Float32Array.from(recordsFloat64);
  for (let offset = 0; offset < records.length; offset += GPU_SPLAT_FRAME_RECORD_STRIDE) {
    const radiusIndex = offset + GPU_SPLAT_FRAME_RECORD_RADIUS;
    if (recordsFloat64[radiusIndex] === 0) continue;
    const end = offset + GPU_SPLAT_FRAME_RECORD_STRIDE;
    const row = offset / GPU_SPLAT_FRAME_RECORD_STRIDE;
    if (!records.subarray(offset, end).every(Number.isFinite)) {
      throw new Error(`splat-reference row ${row} has nonfinite float32 record words`);
    }
    const firstIndex = offset + GPU_SPLAT_FRAME_RECORD_CONIC_A;
    const crossIndex = offset + GPU_SPLAT_FRAME_RECORD_CONIC_B;
    const secondIndex = offset + GPU_SPLAT_FRAME_RECORD_CONIC_C;
    const first = recordsFloat64[firstIndex];
    const crossTerm = recordsFloat64[crossIndex];
    const second = recordsFloat64[secondIndex];
    const normalization = Math.sqrt(first) * Math.sqrt(second);
    // Scaling the axes by the square roots of the precision diagonals gives a matrix
    // whose weakest eigenvalue is 1 - |correlation|. Bound its packing error by max row sum.
    const weakest = 1 - Math.abs(crossTerm / normalization);
    const crossError = Math.abs(records[crossIndex] - crossTerm) / normalization;
    const error =
      crossError +
      Math.max(
        Math.abs(records[firstIndex] - first) / first,
        Math.abs(records[secondIndex] - second) / second
      );
    if (!(weakest > 0 && error <= PACKED_CONIC_RELATIVE_TOLERANCE * weakest)) {
      throw new Error(`splat-reference row ${row} conic cannot preserve the quadratic in float32`);
    }
    if (
      !getTileRectangle(
        records[offset + GPU_SPLAT_FRAME_RECORD_MEAN_X],
        records[offset + GPU_SPLAT_FRAME_RECORD_MEAN_Y],
        records[radiusIndex],
        shape
      )
    )
      records.fill(0, offset, end);
  }
  return {
    cameraKind,
    ...shape,
    rowCount,
    invalidCount,
    records,
    pairCapacity,
    ...getSplatLists(records, shape, pairCapacity)
  };
}

function getCompositeRows(frame: SplatReferenceFrame): number[] {
  const rows = [];
  for (let row = 0; row < frame.rowCount; row++) {
    if (
      frame.recordsFloat64[row * GPU_SPLAT_FRAME_RECORD_STRIDE + GPU_SPLAT_FRAME_RECORD_RADIUS] > 0
    ) {
      rows.push(row);
    }
  }
  return rows.sort(getDepthComparison(frame.recordsFloat64));
}

function compositePosition(
  frame: SplatReferenceFrame,
  position: readonly [number, number],
  options: SplatReferenceCompositeOptions,
  ordered: boolean,
  rows: number[]
): SplatReferenceComposite {
  const {
    clipToSupport = true,
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    transmittanceFloor = GPU_SPLAT_TRANSMITTANCE_FLOOR
  } = options;
  const contributions: SplatReferenceContribution[] = [];
  let transmittance = 1;
  let opacity = 0;
  const [positionX, positionY] = position;
  if (!(positionX >= 0 && positionX < frame.width && positionY >= 0 && positionY < frame.height)) {
    return {contributions, opacity: 0, transmittance};
  }
  const tileColumn = Math.floor(positionX / frame.tileSize);
  const tileRow = Math.floor(positionY / frame.tileSize);
  const records = frame.recordsFloat64;
  for (const row of rows) {
    const offset = row * GPU_SPLAT_FRAME_RECORD_STRIDE;
    const meanX = records[offset + GPU_SPLAT_FRAME_RECORD_MEAN_X];
    const meanY = records[offset + GPU_SPLAT_FRAME_RECORD_MEAN_Y];
    if (clipToSupport) {
      const rectangle = getTileRectangle(
        meanX,
        meanY,
        records[offset + GPU_SPLAT_FRAME_RECORD_RADIUS],
        frame
      );
      if (
        !rectangle ||
        tileColumn < rectangle.left ||
        tileColumn > rectangle.right ||
        tileRow < rectangle.top ||
        tileRow > rectangle.bottom
      )
        continue;
    }
    const differenceX = positionX - meanX;
    const differenceY = positionY - meanY;
    const quadratic =
      records[offset + GPU_SPLAT_FRAME_RECORD_CONIC_A] * differenceX ** 2 +
      2 * records[offset + GPU_SPLAT_FRAME_RECORD_CONIC_B] * differenceX * differenceY +
      records[offset + GPU_SPLAT_FRAME_RECORD_CONIC_C] * differenceY ** 2;
    if (!Number.isFinite(quadratic)) continue;
    const alpha = Math.min(
      GPU_SPLAT_MAXIMUM_ALPHA,
      records[offset + GPU_SPLAT_FRAME_RECORD_AMPLITUDE] * Math.exp(-0.5 * Math.max(0, quadratic))
    );
    if (alpha < minimumAlpha) continue;
    const weight = transmittance * alpha;
    contributions.push({
      row,
      alpha,
      weight: ordered ? weight : alpha,
      transmittanceBefore: ordered ? transmittance : 1,
      depth: records[offset + GPU_SPLAT_FRAME_RECORD_DEPTH]
    });
    opacity += weight;
    transmittance *= 1 - alpha;
    if (ordered && transmittance < transmittanceFloor) break;
  }
  return {contributions, opacity: Math.min(opacity, 1), transmittance};
}

/**
 * Walks every non-culled row in ascending depth and row order. In unordered mode, the visit order
 * is deterministic and does not affect the per-row weights. Tile membership is recomputed per
 * row, independently of the CSR and its capacity. With clipToSupport false
 * even rows outside the position's tile can contribute. An isotropic unit-opacity splat at
 * three standard deviations still has alpha exp(-4.5), above the default minimum alpha.
 */
export function compositeSplatPositionOnCPU(
  frame: SplatReferenceFrame,
  position: readonly [number, number],
  options: SplatReferenceCompositeOptions = {}
): SplatReferenceComposite {
  const ordered = options.ordered ?? frame.cameraKind !== 'slice';
  return compositePosition(frame, position, options, ordered, getCompositeRows(frame));
}

/** Returns a composite at each pixel centre, in row-major order. */
export function compositeSplatImageOnCPU(
  frame: SplatReferenceFrame,
  options: SplatReferenceCompositeOptions = {}
): SplatReferenceComposite[] {
  const ordered = options.ordered ?? frame.cameraKind !== 'slice';
  const rows = getCompositeRows(frame);
  return Array.from({length: frame.width * frame.height}, (_, pixel) =>
    compositePosition(
      frame,
      [(pixel % frame.width) + 0.5, Math.floor(pixel / frame.width) + 0.5],
      options,
      ordered,
      rows
    )
  );
}

/**
 * Maps a pixel position at camera-space depth back to the scene frame using the same
 * camera as the CPU projection. A transpose round trip has a basis error bound of
 * `3 * e * |cameraPoint - translation|` in camera units, where `e` is the largest
 * absolute entry of `RᵀR - I` (about `2^-23` for a packed camera). Divide by the
 * smaller orthographic pixel size for a pixel bound. Perspective also depends on the
 * local depth and viewing angle. Keep the bound well below a pixel and use
 * GPUSplatTransform to keep the scene near its origin.
 */
export function unprojectSplatPositionOnCPU(
  camera: GPUSplatCamera,
  position: readonly [number, number],
  depth: number,
  cameraPrecision: CameraPrecision = 'packed'
): Vector3 {
  return unprojectReferenceCamera(getReferenceCamera(camera, cameraPrecision), position, depth);
}

function unprojectReferenceCamera(
  camera: GPUSplatCamera,
  position: readonly [number, number],
  depth: number
): Vector3 {
  const horizontal = position[0] - camera.principalPoint[0];
  const vertical = position[1] - camera.principalPoint[1];
  const cameraX =
    camera.kind === 'perspective'
      ? (horizontal * depth) / camera.focalLength[0]
      : horizontal * camera.pixelSize[0];
  const cameraY =
    camera.kind === 'perspective'
      ? (vertical * depth) / camera.focalLength[1]
      : vertical * camera.pixelSize[1];
  const matrix = camera.viewMatrix;
  const shifted: Vector3 = [cameraX - matrix[12], cameraY - matrix[13], depth - matrix[14]];
  return [
    dot([matrix[0], matrix[1], matrix[2]], shifted),
    dot([matrix[4], matrix[5], matrix[6]], shifted),
    dot([matrix[8], matrix[9], matrix[10]], shifted)
  ];
}

/** Returns the scene-frame origin and unit direction of a ray through a pixel position. */
export function getSplatRayOnCPU(
  camera: GPUSplatCamera,
  position: readonly [number, number],
  cameraPrecision: CameraPrecision = 'packed'
): {origin: Vector3; direction: Vector3} {
  const referenceCamera = getReferenceCamera(camera, cameraPrecision);
  const origin = unprojectReferenceCamera(referenceCamera, position, 0);
  const matrix = referenceCamera.viewMatrix;
  const cameraX =
    referenceCamera.kind === 'perspective'
      ? (position[0] - referenceCamera.principalPoint[0]) / referenceCamera.focalLength[0]
      : 0;
  const cameraY =
    referenceCamera.kind === 'perspective'
      ? (position[1] - referenceCamera.principalPoint[1]) / referenceCamera.focalLength[1]
      : 0;
  const direction: Vector3 = [
    matrix[0] * cameraX + matrix[1] * cameraY + matrix[2],
    matrix[4] * cameraX + matrix[5] * cameraY + matrix[6],
    matrix[8] * cameraX + matrix[9] * cameraY + matrix[10]
  ];
  const length = Math.hypot(...direction);
  return {origin, direction: [direction[0] / length, direction[1] / length, direction[2] / length]};
}
