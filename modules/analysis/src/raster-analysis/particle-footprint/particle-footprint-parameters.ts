// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_STEP_COUNT} from '../lagrangian-diagnostics/gpu-lagrangian-flow-map';
import type {AnalysisValidationIdentity} from '../../analysis-core/kernels/analysis-validation-error';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  getCoreBindingElementLimit,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** @internal */
export const PARTICLE_FOOTPRINT_OPERATION = 'GPUParticleFootprint';

/** The same per-particle midpoint integration budget as the Lagrangian flow map. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS = GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_STEP_COUNT;

/** Bounds row-major indexing and keeps clamped displacements exact at integral pixel offsets. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS = 2 ** 20;

/** All slices' packed float32x2 samples must fit in one core WebGPU storage binding. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_VELOCITY_ROWS = getCoreBindingElementLimit(8);

/** Bounds the number of field preparation nodes and the time-axis index. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES = 64;

/** Maximum total particle visits, even if every particle visits the same cell every step. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS = 0xffffffff;

/** Bounds the raster cell intervals walked along a single RK2 chord. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_CELLS_PER_STEP = 256;

/** @internal Binary fractional time quanta in one integration step. */
export const PARTICLE_FOOTPRINT_TIME_QUANTA = 65536;

/** Number of float32 rows written by the parameter packer. */
export const GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH = 7;

/** Direct parameter words followed by the maximum position error in pixels. */
export const GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH =
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH + 1;

/** Bounds the combined float32x2 short maps and per-particle scratch to a core storage binding. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_COMPOSITION_ROWS = getCoreBindingElementLimit(8);

/** @internal Four float32x2 rows hold position, Jacobian columns, error and validity. */
export const PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE = 4;

/** @internal Index in the shared counter buffer of the number of resolved direct fallbacks. */
export const PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER = 5;

// Require a normal half-step and leave headroom for all releases' dwell in one cell.
const MINIMUM_TIME_STEP = 2 ** -125;
const MAXIMUM_TIME_STEP = 2 ** 127 / (GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS + 1);
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPUParticleFootprintParameterSettings = {
  /** Positive duration of one backward step in the declared temporal unit. */
  timeStep: number;
  /** Release time in ticks relative to the oldest slice; defaults to zero. */
  releaseTime?: number;
  /** Authoritative affine for this encoding. Supply the declared grid affine on initial upload. */
  affine: GPURasterMetadata['affine'];
  /** Fixed interval between consecutive velocity slices in ticks. */
  sliceSpacing: number;
};

export type GPUParticleFootprintCompositionParameterSettings =
  GPUParticleFootprintParameterSettings & {
    /** Maximum trajectory discrepancy from direct RK2, measured in the raster pixel max norm. */
    maximumError: number;
  };

/**
 * Packs `[timeStep, releaseTime, sliceSpacing, inverseColumnX, inverseColumnY,
 * inverseRowX, inverseRowY]`. The accepted float32 time step is [2^-125, 2^95].
 * Supply the grid affine and the temporal interval for this encoding.
 */
export function getGPUParticleFootprintParameterValues(
  settings: GPUParticleFootprintParameterSettings,
  destination = new Float32Array(GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH)
): Float32Array {
  const operation = PARTICLE_FOOTPRINT_OPERATION;
  validateRequirement(
    operation,
    destination.length >= GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH,
    `parameters destination must hold at least ${GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH} float32 rows`
  );
  const timeStep = Math.fround(settings.timeStep);
  validateRequirement(
    operation,
    timeStep >= MINIMUM_TIME_STEP && timeStep <= MAXIMUM_TIME_STEP,
    `timeStep must be in [${MINIMUM_TIME_STEP}, ${MAXIMUM_TIME_STEP}] after float32 rounding`
  );
  const releaseTime = settings.releaseTime ?? 0;
  validateFiniteNumber(operation, 'releaseTime', releaseTime);
  const sliceSpacing = validateParticleFootprintSliceSpacing(
    operation,
    'sliceSpacing',
    settings.sliceSpacing
  );
  const inverse = getParticleFootprintInverseAxes(operation, settings.affine);
  destination.set([timeStep, releaseTime, sliceSpacing, ...inverse]);
  return destination;
}

/** Packs the seven direct-route words followed by the float32 composition error budget. */
export function getGPUParticleFootprintCompositionParameterValues(
  settings: GPUParticleFootprintCompositionParameterSettings,
  destination = new Float32Array(GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH)
): Float32Array {
  const operation = PARTICLE_FOOTPRINT_OPERATION;
  validateRequirement(
    operation,
    destination.length >= GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH,
    `composition parameters destination must hold at least ${GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH} float32 rows`
  );
  const maximumError = settings.maximumError;
  const packedMaximumError = Math.fround(maximumError);
  validateRequirement(
    operation,
    maximumError >= 0 &&
      (maximumError === 0 || packedMaximumError >= MINIMUM_NORMAL_FLOAT32) &&
      packedMaximumError <= GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS,
    `maximumError must be zero or in [${MINIMUM_NORMAL_FLOAT32}, ${GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS}] after float32 rounding`
  );
  getGPUParticleFootprintParameterValues(settings, destination);
  destination[GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH] = packedMaximumError;
  return destination;
}

/** @internal */
export function validateParticleFootprintSliceSpacing(
  identity: AnalysisValidationIdentity,
  path: string,
  spacing: number,
  sliceCount = 1
): number {
  const packed = Math.fround(spacing);
  validateRequirement(
    identity,
    packed >= MINIMUM_NORMAL_FLOAT32 &&
      Number.isFinite(Math.fround(packed * Math.max(1, sliceCount - 1))),
    `${path} must remain positive and normal and the slice span finite in float32`
  );
  return packed;
}

/** @internal */
export function getParticleFootprintParameterValidationWGSL(): string {
  return /* wgsl */ `
${UINT64_WGSL}

fn inverseAxisFactor(value: u32) -> vec3<u32> {
  let exponent = (value >> 23u) & 255u;
  let significand = (value & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return vec3<u32>(0u); }
  let trailing = countTrailingZeros(significand);
  let oddSignificand = significand >> trailing;
  let signBit = value >> 31u;
  return vec3<u32>(oddSignificand, max(exponent, 1u) + trailing, signBit);
}

fn inverseAxesAreNonsingular(column: vec2<f32>, row: vec2<f32>) -> bool {
  // Compare exact dyadic cross products. Float products can overflow, underflow or round equal.
  let columnX = inverseAxisFactor(bitcast<u32>(column.x));
  let columnY = inverseAxisFactor(bitcast<u32>(column.y));
  let rowX = inverseAxisFactor(bitcast<u32>(row.x));
  let rowY = inverseAxisFactor(bitcast<u32>(row.y));
  let diagonalZero = columnX.x == 0u || rowY.x == 0u;
  let offDiagonalZero = columnY.x == 0u || rowX.x == 0u;
  if (diagonalZero || offDiagonalZero) { return diagonalZero != offDiagonalZero; }
  // Odd significands make distinct product exponents unambiguous.
  if ((columnX.z ^ rowY.z) != (columnY.z ^ rowX.z) ||
      columnX.y + rowY.y != columnY.y + rowX.y) {
    return true;
  }
  return any(multiplyUint32Wide(columnX.x, rowY.x) != multiplyUint32Wide(columnY.x, rowX.x));
}

fn parametersAreValid() -> bool {
  let timeStep = parameters[parametersOffset];
  let releaseTime = parameters[parametersOffset + 1u];
  let spacing = parameters[parametersOffset + 2u];
  let column = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 4u]);
  let row = vec2<f32>(parameters[parametersOffset + 5u], parameters[parametersOffset + 6u]);
  return isFiniteValue(timeStep) && isFiniteValue(releaseTime) &&
    timeStep >= ${MINIMUM_TIME_STEP} && timeStep <= ${MAXIMUM_TIME_STEP} &&
    spacing >= ${MINIMUM_NORMAL_FLOAT32} && isFiniteValue(spacing * f32(max(1u, SLICE_COUNT - 1u))) &&
    isFiniteValue(column.x) && isFiniteValue(column.y) &&
    isFiniteValue(row.x) && isFiniteValue(row.y) && inverseAxesAreNonsingular(column, row);
}
`;
}

/** @internal Convert world velocities to continuous column and row velocities. */
export function getParticleFootprintInverseAxes(
  identity: AnalysisValidationIdentity,
  affine: GPURasterMetadata['affine']
): Float32Array {
  validateRequirement(
    identity,
    Array.isArray(affine) && affine.length === 6 && affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const [columnX, rowX, , columnY, rowY] = affine;
  const scale = Math.max(Math.abs(columnX), Math.abs(rowX), Math.abs(columnY), Math.abs(rowY));
  const scaledColumnX = columnX / scale;
  const scaledRowX = rowX / scale;
  const scaledColumnY = columnY / scale;
  const scaledRowY = rowY / scale;
  const determinant = scaledColumnX * scaledRowY - scaledRowX * scaledColumnY;
  const inverse = Float32Array.of(
    scaledRowY / determinant / scale,
    -scaledRowX / determinant / scale,
    -scaledColumnY / determinant / scale,
    scaledColumnX / determinant / scale
  );
  validateRequirement(
    identity,
    inverse.every(
      value => Number.isFinite(value) && (value === 0 || Math.abs(value) >= MINIMUM_NORMAL_FLOAT32)
    ) && inverse[0] * inverse[3] !== inverse[1] * inverse[2],
    'grid.affine must have a finite, nonsingular float32 inverse with normal nonzero axes'
  );
  return inverse;
}
