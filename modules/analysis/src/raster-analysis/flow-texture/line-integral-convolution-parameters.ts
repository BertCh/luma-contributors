// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveFlowRasterPlacement,
  resolveFlowLocalOrigin,
  type FlowRasterPlacement
} from './flow-raster-placement';

import {
  validateCapacity,
  validateFiniteNumber,
  validateNonZeroFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {RasterGridAffine} from '../../analysis-core/contracts/raster-grid';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

/** Number of float32 elements in a {@link GPULineIntegralConvolution} parameter view. */
export const GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH = 16;

/**
 * Minimum normalized determinant of the packed float32 output affine. At 2^-12,
 * float32 product cancellation in the inverse leaves at least about 11 significant bits.
 */
export const GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT = 2 ** -12;

/** Number of uint32 elements in a {@link GPULineIntegralConvolution} uint32 parameter view. */
export const GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH = 4;

/** Philox key word 1 of the LIC white-noise stream, shared by the GPU kernel and the CPU oracle. @internal */
export const LINE_INTEGRAL_CONVOLUTION_NOISE_PURPOSE =
  PHILOX_PURPOSES.lineIntegralConvolutionNoise.id;

/** Per-frame settings of {@link GPULineIntegralConvolution}. */
export type GPULineIntegralConvolutionSettings = {
  /** Common origin subtracted from the field and grid origins in binary64 before packing.
   * Defaults to [0, 0]. Use [grid.affine[2], grid.affine[5]] for precise relative placement. */
  localOrigin?: readonly [number, number];
  /**
   * Field placement uses an outer-corner `origin` and signed `cellSize`.
   * Sample `(column, row)` is at origin + `(column + 0.5, row + 0.5)` times
   * cell size. Positive cellHeight places row zero at the smallest y; signed cell sizes set the
   * direction of increasing indices. Zero or non-finite sizes throw. The field is sampled
   * bilinearly between centers, with edge clamping inside its half-open outer bounds.
   */
  fieldPlacement: FlowRasterPlacement;
  /**
   * Streamline step in output pixel units measured along the output grid's axes. Defaults to 0.5.
   * The step follows the field in world space.
   */
  stepLength?: number;
  /** A streamline stops where the field is slower than this. Defaults to 0. */
  minimumSpeed?: number;
  /** Animation phase in kernel periods; advance it every frame to make the texture flow. Defaults to 0. */
  phase?: number;
  /** Ripple period in steps. `0` disables the animated ripple (static LIC). Defaults to 0. */
  period?: number;
  /** Seed of the white noise. Defaults to 0. */
  seed?: number;
};

/** Settings accepted by the float parameter packer. */
export type GPULineIntegralConvolutionParameterSettings = GPULineIntegralConvolutionSettings;

/** Validates and packs the LIC affine, selecting a scaled inverse for extreme axes. @internal */
export function packLineIntegralConvolutionGrid(
  id: string,
  grid: RasterGridAffine,
  localOrigin: readonly [number, number]
) {
  validateRequirement(
    id,
    grid.affine.length === 6 && grid.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const [worldColumnX, worldRowX, worldOriginX, worldColumnY, worldRowY, worldOriginY] =
    grid.affine;
  const [originX, originY, columnX, rowX, columnY, rowY] = Float32Array.of(
    worldOriginX - localOrigin[0],
    worldOriginY - localOrigin[1],
    worldColumnX,
    worldRowX,
    worldColumnY,
    worldRowY
  );
  validateRequirement(
    id,
    [originX, originY, columnX, rowX, columnY, rowY].every(Number.isFinite),
    'grid.affine relative to localOrigin must be finite in float32'
  );
  const largestAxis = Math.max(
    Math.abs(columnX),
    Math.abs(rowX),
    Math.abs(columnY),
    Math.abs(rowY)
  );
  // Scale the packed axes by a power of two in binary64 to preserve their significands.
  const axisScale = 2 ** -Math.floor(Math.log2(largestAxis || 1));
  const diagonalProduct = columnX * axisScale * (rowY * axisScale);
  const offDiagonalProduct = rowX * axisScale * (columnY * axisScale);
  const scaledDeterminant = diagonalProduct - offDiagonalProduct;
  const productMagnitude = Math.abs(diagonalProduct) + Math.abs(offDiagonalProduct);
  const normalizedDeterminant =
    productMagnitude === 0 ? 0 : Math.abs(scaledDeterminant) / productMagnitude;
  const minimum = GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT;
  validateRequirement(
    id,
    normalizedDeterminant >= minimum,
    `grid.affine packed normalized determinant must be at least GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT (${minimum})`,
    {code: 'REQUIREMENT', path: 'grid.affine', received: normalizedDeterminant, expected: {minimum}}
  );
  validateRequirement(
    id,
    worldColumnX * worldRowY !== worldRowX * worldColumnY,
    'grid.affine must be invertible before float32 conversion'
  );
  const determinant = scaledDeterminant / (axisScale * axisScale);
  // Shader steps use only the direction of the inverse. Switch to the scaled adjugate
  // when squaring the inverse axes approaches float32 range limits or the determinant
  // cannot be represented in float32. Store only the determinant's sign on that path.
  const packedDeterminant = Math.fround(determinant);
  const scaledInverse =
    largestAxis > 2 ** 60 ||
    largestAxis / Math.abs(determinant) > 2 ** 60 ||
    !Number.isFinite(packedDeterminant) ||
    packedDeterminant === 0;
  return {
    originX,
    originY,
    columnX,
    rowX,
    columnY,
    rowY,
    determinant: scaledInverse ? Math.sign(determinant) : packedDeterminant,
    scaledInverse: Number(scaledInverse)
  };
}

/**
 * Packs float parameters of {@link GPULineIntegralConvolution}.
 *
 * Layout: `[fieldOriginX, fieldOriginY, fieldCellWidth, fieldCellHeight, gridOriginX,
 * gridOriginY, columnX, rowY, stepLength, minimumSpeed, phase, period, rowX, columnY,
 * determinant, scaledInverse]`. The determinant belongs to the packed affine axes.
 * When scaledInverse is 1, only its sign is stored.
 *
 * @param settings Per-frame settings.
 * @param grid Output grid. Repack to change its affine, keeping dimensions and pixel interpretation fixed.
 * @param target Optional destination of at least 16 elements.
 */
export function getGPULineIntegralConvolutionParameterValues(
  settings: GPULineIntegralConvolutionParameterSettings,
  grid: RasterGridAffine,
  target: Float32Array = new Float32Array(GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH)
): Float32Array {
  if (target.length < GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH) {
    throw new Error(
      `Line integral convolution parameter target must hold ${GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH} elements`
    );
  }
  const fieldPlacementWords = resolveFlowRasterPlacement(
    'GPULineIntegralConvolution',
    settings,
    'fieldPlacement'
  );
  const [fieldOriginX, fieldOriginY, fieldCellWidth, fieldCellHeight] = fieldPlacementWords;
  validateNonZeroFiniteNumber(
    'GPULineIntegralConvolution',
    'fieldPlacement cellWidth',
    fieldCellWidth
  );
  validateNonZeroFiniteNumber(
    'GPULineIntegralConvolution',
    'fieldPlacement cellHeight',
    fieldCellHeight
  );
  const localOrigin = resolveFlowLocalOrigin('GPULineIntegralConvolution', settings.localOrigin);
  const relativeFieldOriginX = fieldOriginX - localOrigin[0];
  const relativeFieldOriginY = fieldOriginY - localOrigin[1];
  validateFiniteNumber(
    'GPULineIntegralConvolution',
    'fieldPlacement originX - localOrigin',
    relativeFieldOriginX
  );
  validateFiniteNumber(
    'GPULineIntegralConvolution',
    'fieldPlacement originY - localOrigin',
    relativeFieldOriginY
  );
  const id = 'GPULineIntegralConvolution';
  validateCapacity(id, 'grid.width', grid.width, 1);
  validateCapacity(id, 'grid.height', grid.height, 1);
  validateCapacity(id, 'grid cells', grid.width * grid.height, 1);
  const {originX, originY, columnX, rowX, columnY, rowY, determinant, scaledInverse} =
    packLineIntegralConvolutionGrid(id, grid, localOrigin);
  target.set([
    relativeFieldOriginX,
    relativeFieldOriginY,
    fieldCellWidth,
    fieldCellHeight,
    originX,
    originY,
    columnX,
    rowY,
    settings.stepLength ?? 0.5,
    settings.minimumSpeed ?? 0,
    settings.phase ?? 0,
    settings.period ?? 0,
    rowX,
    columnY,
    determinant,
    scaledInverse
  ]);
  return target;
}

/**
 * Packs integer parameters of {@link GPULineIntegralConvolution}. Layout: `[seed, 0, 0, 0]`.
 *
 * @param settings Per-frame settings; only `seed` is read.
 * @param target Optional destination of at least 4 elements.
 */
export function getGPULineIntegralConvolutionUint32ParameterValues(
  settings: Pick<GPULineIntegralConvolutionSettings, 'seed'> = {},
  target: Uint32Array = new Uint32Array(GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH)
): Uint32Array {
  if (target.length < GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH) {
    throw new Error(
      `Line integral convolution uint32 parameter target must hold ${GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH} elements`
    );
  }
  const seed = settings.seed ?? 0;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new Error('Line integral convolution seed must be a uint32 integer');
  }
  target.set([seed, 0, 0, 0]);
  return target;
}
