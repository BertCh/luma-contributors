// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {VariogramModelType} from './variogram-model';

/** Fixed basic semivariogram; structurally accepted by local kriging's covariance input. */
export type CoregionalizationStructure = {
  model: VariogramModelType;
  range: number;
  sill: number;
  nugget?: number;
};

/** @internal Model codes shared with the variogram shape and local kriging parameter layout. */
export const COREGIONALIZATION_MODEL_FAMILIES: readonly VariogramModelType[] = [
  'spherical',
  'exponential',
  'gaussian',
  'matern-3/2',
  'matern-5/2'
];

/** Default variable limit matches the local co-kriging layout. */
export const GPU_COREGIONALIZATION_MAXIMUM_VARIABLE_COUNT = 4;
/** Default structure limit matches the local co-kriging layout. */
export const GPU_COREGIONALIZATION_MAXIMUM_STRUCTURE_COUNT = 4;
/** Bounds the order of the reference-tier Jacobi eigensolve and its local matrix arrays. */
const GPU_COREGIONALIZATION_EXTENDED_MAXIMUM_VARIABLE_COUNT = 8;
/** Bounds the number of sequential PSD projections per sweep in the extended fit. */
const GPU_COREGIONALIZATION_EXTENDED_MAXIMUM_STRUCTURE_COUNT = 8;
/** Bounds cubic CPU Jacobi work and the order of its float64 matrices. */
const CPU_COREGIONALIZATION_EXTENDED_MAXIMUM_VARIABLE_COUNT = 32;
/** Bounds CPU Gram and coefficient arrays to 4,096 and 65,536 elements respectively. */
const CPU_COREGIONALIZATION_EXTENDED_MAXIMUM_STRUCTURE_COUNT = 64;
/** @internal Bounds the CPU lag-shape cache to 8 MiB of float64 coefficients. */
export const CPU_COREGIONALIZATION_EXTENDED_MAXIMUM_SHAPE_COUNT = 1_048_576;
const COREGIONALIZATION_FIT_LAYOUTS = ['standard', 'extended'] as const;
/** Reference-tier initialization walks at most this many empirical lag matrices. */
export const GPU_COREGIONALIZATION_MAXIMUM_BIN_COUNT = 256;
/** Bounds graph compilation: two command nodes per sweep. */
export const GPU_COREGIONALIZATION_MAXIMUM_ITERATIONS = 1024;
/** Default relative coefficient-change tolerance, above float32 eigensolver noise. */
export const COREGIONALIZATION_DEFAULT_TOLERANCE = 1e-5;

/** Fixed shape and sweep budget of the LMC fit. */
export type CoregionalizationFitOptions = {
  /** 'standard' fits up to four of each. 'extended' fits eight of each on GPU and up to 32 variables and 64 structures on CPU. */
  layout?: 'standard' | 'extended';
  variableCount: number;
  structureCount: number;
  maximumIterations?: number;
};

function getMaximumStructureCount(
  layout: (typeof COREGIONALIZATION_FIT_LAYOUTS)[number],
  onGPU: boolean
): number {
  if (layout === 'standard') return GPU_COREGIONALIZATION_MAXIMUM_STRUCTURE_COUNT;
  return onGPU
    ? GPU_COREGIONALIZATION_EXTENDED_MAXIMUM_STRUCTURE_COUNT
    : CPU_COREGIONALIZATION_EXTENDED_MAXIMUM_STRUCTURE_COUNT;
}

/** @internal Shared construction checks with separate GPU and CPU extended bounds. */
export function validateCoregionalizationFitOptions(
  id: string,
  options: CoregionalizationFitOptions,
  onGPU: boolean
): void {
  const {layout = 'standard'} = options;
  validateOption(id, 'layout', layout, COREGIONALIZATION_FIT_LAYOUTS);
  const extendedMaximumVariableCount = onGPU
    ? GPU_COREGIONALIZATION_EXTENDED_MAXIMUM_VARIABLE_COUNT
    : CPU_COREGIONALIZATION_EXTENDED_MAXIMUM_VARIABLE_COUNT;
  validateCapacity(
    id,
    'variableCount',
    options.variableCount,
    2,
    layout === 'extended'
      ? extendedMaximumVariableCount
      : GPU_COREGIONALIZATION_MAXIMUM_VARIABLE_COUNT
  );
  validateCapacity(
    id,
    'structureCount',
    options.structureCount,
    1,
    getMaximumStructureCount(layout, onGPU)
  );
  validateCapacity(
    id,
    'maximumIterations',
    options.maximumIterations ?? 128,
    0,
    onGPU ? GPU_COREGIONALIZATION_MAXIMUM_ITERATIONS : Number.MAX_SAFE_INTEGER
  );
}

/**
 * Per-frame parameters: `[relativeTolerance, modelCode, nugget, sill, range, ...]`.
 * Each supplied covariance defines the basic semivariogram `nugget + sill * shape(h/range)`
 * for positive lags. Use sill 1 and nugget 0 for a unit-sill structure, or sill 0 and nugget 1
 * for a pure nugget. Model codes and effective ranges match local kriging. Use layout 'extended'
 * to pack five to eight structures with the same layout as the fit.
 * A supplied target is updated only after every structure has been validated.
 */
export function getGPUCoregionalizationFitParameterValues(
  structures: readonly CoregionalizationStructure[],
  tolerance: number = COREGIONALIZATION_DEFAULT_TOLERANCE,
  target?: Float32Array,
  layout: CoregionalizationFitOptions['layout'] = 'standard'
): Float32Array {
  return packCoregionalizationFitParameters(structures, tolerance, target, layout, true);
}

/** Packs the same float32 parameters as the GPU packer, with up to 64 structures on extended CPU fits. */
export function getCPUCoregionalizationFitParameterValues(
  structures: readonly CoregionalizationStructure[],
  tolerance: number = COREGIONALIZATION_DEFAULT_TOLERANCE,
  target?: Float32Array,
  layout: CoregionalizationFitOptions['layout'] = 'standard'
): Float32Array {
  return packCoregionalizationFitParameters(structures, tolerance, target, layout, false);
}

/** @internal Both packed and raw float32 parameters require a representable positive total sill. */
export function isCoregionalizationTotalSillValid(nugget: number, sill: number): boolean {
  const totalSill = Math.fround(nugget + sill);
  return Number.isFinite(totalSill) && totalSill > 0;
}

function packCoregionalizationFitParameters(
  structures: readonly CoregionalizationStructure[],
  tolerance: number,
  target: Float32Array | undefined,
  layout: CoregionalizationFitOptions['layout'],
  onGPU: boolean
): Float32Array {
  const id = 'coregionalization-fit';
  validateOption(id, 'layout', layout, COREGIONALIZATION_FIT_LAYOUTS);
  const structureCount = structures.length;
  validateCapacity(
    id,
    'structures.length',
    structureCount,
    1,
    getMaximumStructureCount(layout, onGPU)
  );
  validateFiniteNumber(id, 'tolerance', tolerance, 0, 1);
  validateRequirement(id, Math.fround(tolerance) > 0, 'tolerance must be positive in float32');
  const length = 1 + 4 * structureCount;
  validateRequirement(
    id,
    target === undefined || target.length >= length,
    `target must hold at least ${length} elements`
  );
  const parameters = new Float32Array(length);
  parameters[0] = tolerance;
  for (let index = 0; index < structureCount; index++) {
    const structure = structures[index];
    const path = `structures[${index}]`;
    validateRequirement(id, structure != null, `${path} must be a variogram structure`);
    const modelCode = COREGIONALIZATION_MODEL_FAMILIES.indexOf(structure.model);
    validateRequirement(
      id,
      modelCode !== -1,
      `${path}.model must name a supported variogram family`
    );
    const values = [structure.nugget ?? 0, structure.sill, structure.range].map(Math.fround);
    validateRequirement(
      id,
      values.every(value => Number.isFinite(Math.fround(value))) &&
        values[0] >= 0 &&
        values[1] >= 0 &&
        isCoregionalizationTotalSillValid(values[0], values[1]) &&
        Math.fround(values[2]) > 0,
      `${path} nugget and sill must be nonnegative with positive float32-finite total; range must be positive and float32 finite`
    );
    parameters.set([modelCode, ...values], 1 + 4 * index);
  }
  if (target === undefined) return parameters;
  target.set(parameters);
  return target;
}
