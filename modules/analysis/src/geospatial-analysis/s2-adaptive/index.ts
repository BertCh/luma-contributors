// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUAdaptiveS2PredicateFilter} from './gpu-adaptive-s2-predicate-filter';
export type {GPUAdaptiveS2PredicateFilterProps} from './gpu-adaptive-s2-predicate-filter';
export {createAdaptiveS2PredicateOperations} from './adaptive-s2-predicate-operations';
export type {AdaptiveS2PredicateOperationProps} from './adaptive-s2-predicate-operations';
export {CPUAdaptiveS2PredicateOperation} from './cpu-adaptive-s2-predicate-operation';
export type {CPUAdaptiveS2PredicateOperationProps} from './cpu-adaptive-s2-predicate-operation';
export {computeAdaptiveS2PredicatesOnCPU} from './cpu-s2-predicate';
export type {AdaptiveS2PredicateInput, AdaptiveS2PredicateResult} from './cpu-s2-predicate';
export {MAXIMUM_S2_PREDICATE_ROWS} from './s2-predicate-parameters';
export type {AdaptiveS2PredicateKind, AdaptiveS2SignConvention} from './s2-predicate-parameters';
export {
  CPUS2CoveringMinimizationOperation,
  computeS2CoveringMinimizationOnCPU,
  MAXIMUM_S2_COVERING_MINIMIZATION_CELLS
} from './cpu-s2-covering-minimization-operation';
export type {
  CPUS2CoveringMinimizationOperationProps,
  S2CoveringMinimizationInput,
  S2CoveringMinimizationOptions,
  S2CoveringMinimizationResult
} from './cpu-s2-covering-minimization-operation';
export {GPUS2CoveringMinimization} from './gpu-s2-covering-minimization';
export type {
  GPUS2CoveringMinimizationOutput,
  GPUS2CoveringMinimizationProps,
  GPUS2CoveringMinimizationStatus
} from './gpu-s2-covering-minimization';
export {GPUS2CoveringMinimizationOperation} from './gpu-s2-covering-minimization-operation';
export type {GPUS2CoveringMinimizationOperationProps} from './gpu-s2-covering-minimization-operation';
export {MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY} from './s2-covering-minimization-parameters';
