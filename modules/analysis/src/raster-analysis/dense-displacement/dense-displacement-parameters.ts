// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';

export const DENSE_DISPLACEMENT_OPERATION = 'GPURasterDenseDisplacement';

/** Base window radius cap. The Gaussian rule can extend this to 31 taps on each side. */
export const MAXIMUM_DENSE_DISPLACEMENT_RADIUS = 15;
/** Pyramid depth cap, including the original raster. Bounds graph size. */
export const MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS = 10;
/** Per-level warp cap. Bounds the number of unrolled GPU passes. */
export const MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS = 64;
/** Side cap keeps raster coordinates and subpixel offsets well within float32 precision. */
export const MAXIMUM_DENSE_DISPLACEMENT_DIMENSION = 16384;
/** Cell cap keeps each seven-float moment buffer at or below 112 MiB. */
export const MAXIMUM_DENSE_DISPLACEMENT_CELL_COUNT = 4194304;
/** Number of float32 words consumed by the runtime parameter binding. */
export const DENSE_DISPLACEMENT_PARAMETER_COUNT = 5;

export const DENSE_DISPLACEMENT_DEFAULT_TOLERANCE = 0.01;
export const DENSE_DISPLACEMENT_MAXIMUM_TOLERANCE = 1;
export const DENSE_DISPLACEMENT_PYRAMID_SIGMA = 2 / 3;
export const DENSE_DISPLACEMENT_PYRAMID_RADIUS = 3;
// Each published Gaussian pass sums at most 1.67 times the largest input magnitude.
export const DENSE_DISPLACEMENT_MAXIMUM_PYRAMID_INTENSITY = 2 ** 127;
export const DENSE_DISPLACEMENT_MOMENT_WORD_COUNT = 7;
export const DENSE_DISPLACEMENT_LINEARIZATION_WORD_COUNT = 5;
/** Shared raster iteration gate uses 256-wide workgroups. */
export const DENSE_DISPLACEMENT_WORKGROUP_SIZE = 256;
/** Stop halving when either side is at most twice the minimum coarse side. */
const MINIMUM_PYRAMID_SIDE = 16;

export type DenseDisplacementLevel = {width: number; height: number; cellCount: number};

/** Packs [tolerance, columnX, rowX, columnY, rowY] from the current raster affine. */
export function getGPURasterDenseDisplacementParameterValues({
  tolerance = DENSE_DISPLACEMENT_DEFAULT_TOLERANCE,
  affine = [1, 0, 0, 0, 1, 0]
}: {
  tolerance?: number;
  affine?: GPURasterMetadata['affine'];
} = {}): Float32Array {
  validateFiniteNumber(
    DENSE_DISPLACEMENT_OPERATION,
    'tolerance',
    tolerance,
    0,
    DENSE_DISPLACEMENT_MAXIMUM_TOLERANCE
  );
  return new Float32Array([
    tolerance,
    ...getDenseDisplacementLinearAffine(DENSE_DISPLACEMENT_OPERATION, 'affine', affine)
  ]);
}

export function getDenseDisplacementLinearAffine(
  id: string,
  name: string,
  affine: GPURasterMetadata['affine']
): readonly [number, number, number, number] {
  const [columnX, rowX, , columnY, rowY] = affine;
  for (const index of [0, 1, 3, 4] as const) {
    validateFiniteNumber(id, `${name}[${index}]`, affine[index]);
  }
  const packed = [
    Math.fround(columnX),
    Math.fround(rowX),
    Math.fround(columnY),
    Math.fround(rowY)
  ] as const;
  validateRequirement(
    id,
    columnX * rowY - rowX * columnY !== 0 && packed[0] * packed[3] - packed[1] * packed[2] !== 0,
    `${name} must be invertible before and after float32 packing`
  );
  return packed;
}

export function usesDenseDisplacementIntegerOrigin(
  reference: {format: string; scale?: number},
  moving: {format: string; scale?: number}
): boolean {
  const scale = Math.fround(reference.scale ?? 1);
  return (
    reference.format !== 'float32' &&
    moving.format !== 'float32' &&
    scale !== 0 &&
    scale === Math.fround(moving.scale ?? 1)
  );
}

export function getDenseDisplacementLevels(
  width: number,
  height: number,
  maximumLevelCount: number
): DenseDisplacementLevel[] {
  const levels = [{width, height, cellCount: width * height}];
  while (levels.length < maximumLevelCount && Math.min(width, height) > 2 * MINIMUM_PYRAMID_SIDE) {
    width = Math.ceil(width / 2);
    height = Math.ceil(height / 2);
    levels.push({width, height, cellCount: width * height});
  }
  return levels;
}

export function getDenseDisplacementWindow(radius: number, gaussian: boolean): string {
  // Match the scikit-image iLK integration rule: Gaussian sigma is nominal width/4, with
  // radius round(4*sigma), or a uniform window of the nominal width.
  const sigma = (2 * radius + 1) / 4;
  const integrationRadius = gaussian ? Math.round(4 * sigma) : radius;
  const weights = Array.from({length: 2 * integrationRadius + 1}, (_, index) =>
    gaussian ? Math.exp(-0.5 * ((index - integrationRadius) / sigma) ** 2) : 1
  );
  const weightSum = weights.reduce((total, weight) => total + weight, 0);
  return `const WINDOW_RADIUS: i32 = ${integrationRadius};
const WINDOW_WEIGHTS = array<f32, ${weights.length}>(${weights
    .map(weight => getWGSLFloatLiteral(weight / weightSum))
    .join(', ')});`;
}
