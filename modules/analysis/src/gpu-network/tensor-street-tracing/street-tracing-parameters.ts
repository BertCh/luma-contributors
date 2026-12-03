// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {resolveGPURasterContext} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const STREET_TRACING_ID = 'tensor-street-tracing';
export const STREET_TRACING_OPERATION = 'GPUTensorFieldStreetTracing';
/** Eight affine words followed by the four tracing settings. */
export const GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH = 12;
/** Float32 words per basis element. */
export const GPU_TENSOR_STREET_BASIS_STRIDE = 8;
/** Bounds the per-cell basis evaluation loop. */
export const GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT = 64;
/** Keeps radial polynomial evaluation and distance products within the float32 range. */
export const STREET_TRACING_MAXIMUM_COORDINATE = 1e12;
/** Keeps radial terms, their weighted sum and terrain contributions within the float32 range. */
export const STREET_TRACING_MAXIMUM_WEIGHT = 1e6;
/** Bounds the float32 inverse and reduces sensitivity to near-singular affines. */
export const STREET_TRACING_MINIMUM_DETERMINANT = 1e-20;
/** Bounds affine cancellation when forming pixel displacements. */
export const STREET_TRACING_MAXIMUM_CONDITION = 1024;
/** Eight float32 unit roundoffs, bounding both multiplications, additions and the pixel shift. */
export const STREET_TRACING_COORDINATE_ERROR_FACTOR = 2 ** -21;
/** Bounds packed-coordinate error to one eighth of the requested separation. */
export const STREET_TRACING_SEPARATION_ERROR_DIVISOR = 8;
/** Two accepted raw samples can be subtracted without exceeding float32 range. */
export const STREET_TRACING_MAXIMUM_RAW_ELEVATION = 1.5e38;

/** One planar design element; centers use the same local coordinates as the output positions. */
export type GPUTensorStreetBasis = {
  center: readonly [number, number];
  /** Gaussian coefficient in inverse squared length units. Zero applies no decay. */
  decay?: number;
  /** Nonnegative multiplier of the basis tensor. Defaults to one. */
  weight?: number;
} & ({kind: 'grid'; angle: number} | {kind: 'radial'});

/** Per-frame settings in the planar frame's length unit. */
export type GPUTensorFieldStreetTracingSettings = {
  /** Planar length of an RK2 step. Each inverse-affine row norm times this length must be at most 0.5. */
  stepLength: number;
  /** Positive minimum separation between the retained polylines of each eigenvector family. */
  separationDistance: number;
  /** Maximum magnitude of the terrain gradient, as rise/run. Defaults to 1. */
  maximumSlope?: number;
  /** Multiplier of the contour-aligned terrain tensor. Defaults to 0. */
  terrainWeight?: number;
  /** Fraction of each seed tile used for jitter, from 0 (tile center) to 1 (whole tile). Defaults to 1. */
  seedJitter?: number;
  /** Origin subtracted before rounding. Use a nearby origin when affine roundoff exceeds a spacing budget. */
  localOrigin?: readonly [number, number];
};

/**
 * Packs an affine and settings. The first seven words are origin x/y, column x, row x, column y,
 * row y and determinant. Word 7 is seed jitter. Words 8–11 are step length, separation distance,
 * maximum slope and terrain weight. Changing the affine preserves dimensions and pixel interpretation.
 */
export function getGPUTensorFieldStreetTracingParameterValues(
  settings: GPUTensorFieldStreetTracingSettings,
  grid: GPURasterMetadata,
  destination = new Float32Array(GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH)
): Float32Array {
  const id = STREET_TRACING_ID;
  validateRequirement(
    id,
    destination.length >= GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH,
    `destination must hold at least ${GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH} float32 words`
  );
  const affine = getStreetTracingAffineValues(id, grid, settings.localOrigin);
  const stepLength = Math.fround(settings.stepLength);
  const separationDistance = Math.fround(settings.separationDistance);
  const maximumSlope = settings.maximumSlope ?? 1;
  const terrainWeight = settings.terrainWeight ?? 0;
  const seedJitter = settings.seedJitter ?? 1;
  const maximum = Math.fround(STREET_TRACING_MAXIMUM_COORDINATE);
  validateFiniteNumber(id, 'stepLength', stepLength, 0, maximum);
  validateRequirement(
    id,
    stepLength > 0 && stepLength * getMaximumInverseRowNorm(affine) <= 0.5,
    'stepLength must be positive and at most 0.5 / maximum inverse-affine row norm'
  );
  validateFiniteNumber(id, 'separationDistance', separationDistance, 0, maximum);
  validateRequirement(id, separationDistance > 0, 'separationDistance must be positive in float32');
  validateRequirement(
    id,
    Math.hypot(...getStreetTracingAffineExtent(affine, grid)) *
      STREET_TRACING_COORDINATE_ERROR_FACTOR <=
      separationDistance / STREET_TRACING_SEPARATION_ERROR_DIVISOR,
    'localOrigin must bound float32 coordinate error to at most separationDistance / 8'
  );
  validateFiniteNumber(id, 'maximumSlope', maximumSlope, 0, STREET_TRACING_MAXIMUM_WEIGHT);
  validateFiniteNumber(id, 'terrainWeight', terrainWeight, 0, STREET_TRACING_MAXIMUM_WEIGHT);
  validateFiniteNumber(id, 'seedJitter', seedJitter, 0, 1);
  destination.set(affine);
  destination[7] = seedJitter;
  destination.set([stepLength, separationDistance, maximumSlope, terrainWeight], 8);
  return destination;
}

/**
 * Packs planar elements as [centerX, centerY, cos(2θ), sin(2θ), weight, decay, kind, 0].
 * The angle is in radians counterclockwise from world +x. Kind 0 is grid and kind 1 is radial.
 * Radial strength grows as squared distance from the center before Gaussian decay.
 */
export function getGPUTensorStreetBasisValues(
  elements: readonly GPUTensorStreetBasis[],
  destination = new Float32Array(elements.length * GPU_TENSOR_STREET_BASIS_STRIDE)
): Float32Array {
  const id = STREET_TRACING_ID;
  validateCapacity(
    id,
    'elements length',
    elements.length,
    0,
    GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT
  );
  const requiredWords = elements.length * GPU_TENSOR_STREET_BASIS_STRIDE;
  validateRequirement(
    id,
    destination.length >= requiredWords,
    `destination must hold at least ${requiredWords} basis words`
  );
  for (const [row, element] of elements.entries()) {
    const {center, kind} = element;
    const weight = element.weight ?? 1;
    const decay = element.decay ?? 0;
    const path = `elements[${row}]`;
    validateRequirement(
      id,
      kind === 'grid' || kind === 'radial',
      `${path}.kind must be grid or radial`
    );
    validateRequirement(id, center.length === 2, `${path}.center must contain two coordinates`);
    validateFiniteNumber(
      id,
      `${path}.center[0]`,
      center[0],
      -STREET_TRACING_MAXIMUM_COORDINATE,
      STREET_TRACING_MAXIMUM_COORDINATE
    );
    validateFiniteNumber(
      id,
      `${path}.center[1]`,
      center[1],
      -STREET_TRACING_MAXIMUM_COORDINATE,
      STREET_TRACING_MAXIMUM_COORDINATE
    );
    validateFiniteNumber(id, `${path}.weight`, weight, 0, STREET_TRACING_MAXIMUM_WEIGHT);
    validateFiniteNumber(id, `${path}.decay`, decay, 0, STREET_TRACING_MAXIMUM_WEIGHT);
    const angle = kind === 'grid' ? element.angle : 0;
    validateFiniteNumber(id, `${path}.angle`, angle);
    destination.set(
      [
        center[0],
        center[1],
        Math.cos(2 * angle),
        Math.sin(2 * angle),
        weight,
        decay,
        Number(kind === 'radial'),
        0
      ],
      row * GPU_TENSOR_STREET_BASIS_STRIDE
    );
  }
  return destination;
}

function getMaximumInverseRowNorm(affine: Float32Array): number {
  return Math.max(
    Math.hypot(affine[5] / affine[6], affine[3] / affine[6]),
    Math.hypot(affine[4] / affine[6], affine[2] / affine[6])
  );
}

function getStreetTracingAffineExtent(
  affine: Float32Array,
  grid: GPURasterMetadata
): [number, number] {
  const [originX, originY, columnX, rowX, columnY, rowY] = affine;
  return [
    Math.abs(originX) + grid.width * Math.abs(columnX) + grid.height * Math.abs(rowX),
    Math.abs(originY) + grid.width * Math.abs(columnY) + grid.height * Math.abs(rowY)
  ];
}

/** Checks the affine in the same precision used for tracing. @internal */
export function getStreetTracingAffineValues(
  id: string,
  grid: GPURasterMetadata,
  localOrigin?: readonly [number, number]
): Float32Array {
  const {parameterValues} = resolveGPURasterContext(id, {
    grid,
    localOrigin,
    cellSizeMode: 'uniform'
  });
  const [, , columnX, rowX, columnY, rowY, determinant] = parameterValues;
  const maximumAxis = Math.max(Math.hypot(columnX, columnY), Math.hypot(rowX, rowY));
  validateRequirement(
    id,
    Math.abs(determinant) >= STREET_TRACING_MINIMUM_DETERMINANT &&
      maximumAxis * getMaximumInverseRowNorm(parameterValues) <= STREET_TRACING_MAXIMUM_CONDITION,
    `grid.affine must have absolute float32 determinant >= ${STREET_TRACING_MINIMUM_DETERMINANT} and maximum axis norm times inverse row norm <= ${STREET_TRACING_MAXIMUM_CONDITION}`
  );
  const extent = Math.max(...getStreetTracingAffineExtent(parameterValues, grid));
  validateMaximumCount(
    id,
    'grid.affine local coordinate bound',
    extent,
    Math.fround(STREET_TRACING_MAXIMUM_COORDINATE)
  );
  return parameterValues;
}
