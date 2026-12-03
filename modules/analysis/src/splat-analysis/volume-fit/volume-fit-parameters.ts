// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const VOLUME_SPLAT_FIT_ID = 'volume-splat-fit';

/** One invocation evaluates at most this many Gaussians for one voxel. */
export const GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS = 64;
/** Bounds each volume allocation and the work of the final reconstruction. */
export const GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS = 2 ** 20;
/** Bounds the number of rows summed in one invocation of the gated batch reduction. */
export const GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE = 256;
/** Bounds the unrolled graph and the number of voxel–splat evaluations. */
export const GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS = 128;
/** Bounds peak times the summed normalized model to a finite float32. */
export const GPU_VOLUME_SPLAT_FIT_MAXIMUM_DENSITY = Math.fround(1e30);
/** Fixed edge length, in voxels, of a 3D error tile. */
export const GPU_VOLUME_SPLAT_FIT_TILE_SIZE = 4;
/** Unit peak has mass 2^40. At most 2^20 voxels keep the inclusive sum at or below 2^60. */
export const VOLUME_SPLAT_FIT_IMPORTANCE_SCALE = 2 ** 40;

export const VOLUME_SPLAT_FIT_MINIMUM_SIGMA = 0.25;
export const VOLUME_SPLAT_FIT_MAXIMUM_SIGMA = 8192;
export const VOLUME_SPLAT_FIT_MINIMUM_CELL_SIZE = Math.fround(1e-20);
export const VOLUME_SPLAT_FIT_MAXIMUM_CELL_SIZE = Math.fround(1e20);
export const VOLUME_SPLAT_FIT_MAXIMUM_ORIGIN_IN_CELLS = 65536;
export const VOLUME_SPLAT_FIT_MINIMUM_LEARNING_RATE = Math.fround(1e-8);
export const VOLUME_SPLAT_FIT_MAXIMUM_LEARNING_RATE = 1;

/** Reserved counter word 2 values within the shared fittingMinibatchOrder Philox purpose. */
export const VOLUME_SPLAT_FIT_INITIALIZATION_PHASE = 3;
export const VOLUME_SPLAT_FIT_MINIBATCH_PHASE = 4;

/** origin.xyz, cellSize, initialSigma, learningRate, tolerance, seed low/high 16-bit halves. */
export const GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH = 9;

export type GPUVolumeSplatFitSettings = {
  /** Local Cartesian corner of voxel (0, 0, 0), default [0, 0, 0]. */
  origin?: readonly [number, number, number];
  /** Cubic voxel edge in scene units, default 1. */
  cellSize?: number;
  /** Initial one-sigma length in voxel units, default 1. */
  initialSigma?: number;
  /** Adam learning rate in the normalized parameterization, default 0.03. */
  learningRate?: number;
  /** Relative full-batch loss-plateau tolerance in [0, 1], default 0 (disabled). */
  tolerance?: number;
  /** Unsigned 32-bit seed for initialization and minibatches, default 0. */
  seed?: number;
};

/** Packs live settings for a float32 GPUParameterBuffer. */
export function getGPUVolumeSplatFitParameterValues(
  settings: GPUVolumeSplatFitSettings = {}
): Float32Array {
  const {
    origin = [0, 0, 0],
    cellSize = 1,
    initialSigma = 1,
    learningRate = 0.03,
    tolerance = 0,
    seed = 0
  } = settings;
  const id = VOLUME_SPLAT_FIT_ID;
  validateFiniteNumber(
    id,
    'cellSize',
    cellSize,
    VOLUME_SPLAT_FIT_MINIMUM_CELL_SIZE,
    VOLUME_SPLAT_FIT_MAXIMUM_CELL_SIZE
  );
  validateRequirement(
    id,
    Array.isArray(origin) && origin.length === 3,
    'origin must have exactly 3 coordinates'
  );
  const originLimit = Math.fround(Math.fround(cellSize) * VOLUME_SPLAT_FIT_MAXIMUM_ORIGIN_IN_CELLS);
  for (const [axis, value] of origin.entries()) {
    validateFiniteNumber(id, `origin[${axis}]`, value, -originLimit, originLimit);
  }
  validateFiniteNumber(
    id,
    'initialSigma',
    initialSigma,
    VOLUME_SPLAT_FIT_MINIMUM_SIGMA,
    VOLUME_SPLAT_FIT_MAXIMUM_SIGMA
  );
  validateFiniteNumber(
    id,
    'learningRate',
    learningRate,
    VOLUME_SPLAT_FIT_MINIMUM_LEARNING_RATE,
    VOLUME_SPLAT_FIT_MAXIMUM_LEARNING_RATE
  );
  validateFiniteNumber(id, 'tolerance', tolerance, 0, 1);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  return new Float32Array([
    ...origin,
    cellSize,
    initialSigma,
    learningRate,
    tolerance,
    seed & 0xffff,
    seed >>> 16
  ]);
}
