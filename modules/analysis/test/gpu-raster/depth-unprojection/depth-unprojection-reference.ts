// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUDepthUnprojectionDepthKind,
  GPUDepthUnprojectionParameters
} from '../../../src/raster-analysis/depth-unprojection/depth-unprojection-parameters';

type Pair = readonly [number, number];
type Triple = readonly [number, number, number];
type Distortion = NonNullable<GPUDepthUnprojectionParameters['distortion']>;

const IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

function distort([column, row]: Pair, distortion: Distortion): Pair {
  const [linear, quadratic, cubic] = distortion.radial ?? [0, 0, 0];
  const [first, second] = distortion.tangential ?? [0, 0];
  const radius = Math.hypot(column, row);
  const factor = 1 + linear * radius ** 2 + quadratic * radius ** 4 + cubic * radius ** 6;
  return [
    column * factor + 2 * first * column * row + second * (3 * column ** 2 + row ** 2),
    row * factor + first * (column ** 2 + 3 * row ** 2) + 2 * second * column * row
  ];
}

/** Float64 inverse by numerical Newton, independent of the shader's fixed-point updates. */
function invertDistortion(observed: Pair, distortion: Distortion): Pair | undefined {
  let [column, row] = observed;
  const step = 1e-6;
  for (let iteration = 0; iteration < 20; iteration++) {
    const projected = distort([column, row], distortion);
    const deltaColumn = projected[0] - observed[0];
    const deltaRow = projected[1] - observed[1];
    if (Math.hypot(deltaColumn, deltaRow) <= 1e-13) return [column, row];
    const right = distort([column + step, row], distortion);
    const left = distort([column - step, row], distortion);
    const below = distort([column, row + step], distortion);
    const above = distort([column, row - step], distortion);
    const horizontalColumn = (right[0] - left[0]) / (2 * step);
    const horizontalRow = (right[1] - left[1]) / (2 * step);
    const verticalColumn = (below[0] - above[0]) / (2 * step);
    const verticalRow = (below[1] - above[1]) / (2 * step);
    const determinant = horizontalColumn * verticalRow - horizontalRow * verticalColumn;
    if (!Number.isFinite(determinant) || Math.abs(determinant) < 1e-12) return undefined;
    column -= (verticalRow * deltaColumn - verticalColumn * deltaRow) / determinant;
    row -= (horizontalColumn * deltaRow - horizontalRow * deltaColumn) / determinant;
  }
  return undefined;
}

type ReferenceInput = {
  width: number;
  height: number;
  stride?: number;
  depthKind?: GPUDepthUnprojectionDepthKind;
  parameters: GPUDepthUnprojectionParameters;
  depth: Float32Array;
  mask?: Uint32Array;
  inputComplete?: number;
  colors?: Float32Array;
  colorMask?: Uint32Array;
  normals?: Float32Array;
  normalMask?: Uint32Array;
};

function transform(vector: Triple, pose: ArrayLike<number>, isPoint: boolean): Triple {
  return [0, 4, 8].map(
    base =>
      pose[base] * vector[0] +
      pose[base + 1] * vector[1] +
      pose[base + 2] * vector[2] +
      (isPoint ? pose[base + 3] : 0)
  ) as [number, number, number];
}

/** Ordinary bounded fixtures use a float64 solution and independent attribute gather. */
export function unprojectDepthReference(input: ReferenceInput) {
  const {width, height, stride = 1, parameters, depthKind = 'z-depth'} = input;
  const intrinsics = parameters.intrinsics;
  const [focalColumn, focalRow, principalColumn, principalRow, skew] =
    intrinsics.length === 4
      ? [intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3], 0]
      : [intrinsics[0], intrinsics[4], intrinsics[2], intrinsics[5], intrinsics[1]];
  const pose = parameters.cameraToWorld ?? IDENTITY_POSE;
  const rows = [];
  for (let row = 0; row < height; row += stride) {
    for (let column = 0; column < width; column += stride) {
      const pixelRow = row * width + column;
      const source = input.depth[pixelRow];
      const depth =
        depthKind === 'relative'
          ? source * (parameters.depthScale ?? 1) + (parameters.depthShift ?? 0)
          : source;
      const observedRow = (row - principalRow) / focalRow;
      const observed = [
        (column - principalColumn - skew * observedRow) / focalColumn,
        observedRow
      ] as const;
      const undistorted = parameters.distortion
        ? invertDistortion(observed, parameters.distortion)
        : observed;
      const usable =
        (input.inputComplete === undefined || input.inputComplete === 1) &&
        (input.mask === undefined || input.mask[pixelRow] !== 0) &&
        Number.isFinite(depth) &&
        depth >= 2 ** -126 &&
        depth <= 2 ** 48 &&
        undistorted !== undefined &&
        undistorted.every(Number.isFinite);
      let position: Triple = [NaN, NaN, NaN];
      let color = [0, 0, 0, 0];
      let normal = [0, 0, 0];
      let colorValidity = 0;
      let normalValidity = 0;
      if (usable && undistorted) {
        const [horizontal, vertical] = undistorted;
        const axial =
          depthKind === 'ray-distance' ? depth / Math.hypot(horizontal, vertical, 1) : depth;
        position = transform([horizontal * axial, vertical * axial, axial], pose, true);
        if (input.colors && (input.colorMask === undefined || input.colorMask[pixelRow] !== 0)) {
          const sourceColor = Array.from(input.colors.slice(4 * pixelRow, 4 * pixelRow + 4));
          if (sourceColor.every(Number.isFinite)) {
            color = sourceColor;
            colorValidity = 1;
          }
        }
        if (input.normals && (input.normalMask === undefined || input.normalMask[pixelRow] !== 0)) {
          const base = pixelRow * 3;
          const sourceNormal: Triple = [
            input.normals[base],
            input.normals[base + 1],
            input.normals[base + 2]
          ];
          const sourceMagnitude = Math.max(...sourceNormal.map(Math.abs));
          if (sourceMagnitude >= 2 ** -60 && sourceMagnitude <= 2 ** 60) {
            const direction = transform(sourceNormal, pose, false);
            const length = Math.hypot(...direction);
            if (Number.isFinite(length) && length > 0) {
              normal = direction.map(component => component / length);
              normalValidity = 1;
            }
          }
        }
      }
      rows.push({
        pixelRow,
        position,
        validity: Number(usable),
        color,
        normal,
        colorValidity,
        normalValidity
      });
    }
  }
  return rows;
}

export function makeStridedDepthFixture() {
  const depth = new Float32Array(15).fill(3);
  depth[0] = 4;
  depth[4] = 0;
  depth[10] = Infinity;
  depth[12] = 6;
  depth[14] = 8;
  const mask = new Uint32Array(15).fill(7);
  mask[2] = 0;
  const colors = new Float32Array(15 * 4);
  const normals = new Float32Array(15 * 3);
  for (let pixel = 0; pixel < 15; pixel++) {
    colors.set([pixel / 16, 1, 0.25, 0.5], 4 * pixel);
    normals.set([2, 0, 0], 3 * pixel);
  }
  // Output row four must gather from source pixel twelve, not source pixel four.
  normals.set([0, 0, -3], 3 * 12);
  const colorMask = new Uint32Array(15).fill(1);
  colorMask[12] = 0;
  const normalMask = new Uint32Array(15).fill(1);
  normalMask[14] = 0;
  return {
    width: 5,
    height: 3,
    stride: 2,
    depth,
    mask,
    colors,
    normals,
    colorMask,
    normalMask,
    parameters: {
      intrinsics: [2, 0.5, 0, 0, 4, 0, 0, 0, 1],
      cameraToWorld: [0, 0, 1, 10, 1, 0, 0, -4, 0, 1, 0, 2]
    }
  } satisfies ReferenceInput;
}

export const KNOWN_DISTORTED_RAY = [0.4, 0.3, 1] as const;

export function makeDistortedDepthFixture() {
  const distortion = {
    radial: [0.2, -0.03, 0.04],
    tangential: [0.01, -0.02]
  } as const;
  // Pin the forward math independently. At (0.4, 0.3), r² = 1/4 and the radial
  // factor is 1.04875. The tangential offset is (-0.009, -0.0005).
  const [distortedColumn, distortedRow] = [0.4105, 0.314125];
  const focalColumn = 1.5;
  const focalRow = 2;
  const skew = 0.25;
  const intrinsics = [
    focalColumn,
    skew,
    1 - focalColumn * distortedColumn - skew * distortedRow,
    0,
    focalRow,
    1 - focalRow * distortedRow,
    0,
    0,
    1
  ];
  return {
    width: 2,
    height: 2,
    depth: Float32Array.of(2, 6, -2, 3),
    parameters: {intrinsics, distortion, depthScale: -2, depthShift: 7}
  } satisfies ReferenceInput;
}

/** Bracket the optical-axis solution without seeding an inverse at the folded root x = 1. */
export function bracketFoldedLensRoot() {
  const horizontalResidual = (coordinate: number) =>
    coordinate + 2 * coordinate ** 3 - 2 * coordinate ** 5 - 1;
  let lower = 0.65;
  let upper = 0.7;
  for (let iteration = 0; iteration < 30; iteration++) {
    const middle = (lower + upper) / 2;
    if (horizontalResidual(middle) < 0) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return {
    lower,
    upper,
    lowerResidual: horizontalResidual(lower),
    upperResidual: horizontalResidual(upper),
    foldedRootResidual: horizontalResidual(1)
  };
}
