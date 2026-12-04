// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {addLandscapeMetricsRecipe} from './landscape-metrics';
export type {GPULandscapeMetricsOutput, GPULandscapeMetricsProps} from './landscape-metrics';
export {addPatchProximityRecipe} from './patch-proximity';
export type {GPUPatchProximityOutput, GPUPatchProximityProps} from './patch-proximity';
export {addResistanceConnectivityRecipe} from './resistance-connectivity';
export type {
  GPUResistanceConnectivityOutput,
  GPUResistanceConnectivityProps
} from './resistance-connectivity';
export {
  CPUPairwiseResistanceOperation,
  CPUResistanceConnectivityOperation,
  computePairwiseResistanceOnCPU,
  computeResistanceConnectivityOnCPU,
  computeResistanceCellCurrentsOnCPU,
  PAIRWISE_RESISTANCE_MAXIMUM_FOCAL_COUNT,
  PAIRWISE_RESISTANCE_MAXIMUM_ITERATION_WORK
} from './resistance-solves/index';
export type {
  CPUPairwiseResistanceInput,
  CPUPairwiseResistanceResult,
  CPUResistanceConnectivityInput,
  CPUResistanceConnectivityRecipeResult,
  CPUResistanceConnectivityResult,
  PairwiseResistanceOperationProps,
  ResistanceConnectivityOperationProps
} from './resistance-solves/index';
export {addSparseResistanceConnectivityRecipe} from './sparse-resistance-connectivity';
export type {
  GPUSparseResistanceConnectivityOutput,
  GPUSparseResistanceConnectivityProps
} from './sparse-resistance-connectivity';
export {addSegregationDecompositionRecipe} from './segregation-decomposition';
export type {
  GPUSegregationDecompositionOutput,
  GPUSegregationDecompositionProps
} from './segregation-decomposition';
export {
  addSegregationCounterfactualRecipe,
  addPopulationSupportAlignmentRecipe
} from './segregation-counterfactual';
export type {
  GPUPopulationSupportAlignmentOutput,
  GPUPopulationSupportAlignmentProps,
  GPUPopulationSupportAlignmentRecipeProps,
  GPUSegregationCounterfactualOutput,
  GPUSegregationCounterfactualProps
} from './segregation-counterfactual';
export {
  CPUSegregationCounterfactualOperation,
  computeSegregationCounterfactualOnCPU,
  GPUSegregationCounterfactualOperation,
  GPUSegregationCounterfactualTables,
  GPUTwoGroupSegregationChangeOperation,
  SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT
} from './segregation-counterfactual-stages/index';
export type {
  CPUSegregationCounterfactualInput,
  CPUSegregationCounterfactualResult,
  GPUSegregationCounterfactualTablesOutput,
  GPUSegregationCounterfactualTablesProps,
  SegregationCounterfactualMethod,
  SegregationCounterfactualOperationProps,
  TwoGroupSegregationChangeOperationProps,
  TwoGroupSegregationChangeScale
} from './segregation-counterfactual-stages/index';
export {
  addRasterResistanceConnectivityRecipe,
  getRasterResistanceConnectivityParameterValues,
  GPU_RASTER_RESISTANCE_CONNECTIVITY_PARAMETER_LENGTH,
  RASTER_RESISTANCE_CONNECTIVITY_MAXIMUM_CELL_COUNT,
  RASTER_RESISTANCE_CONNECTIVITY_MAXIMUM_EDGE_SLOT_COUNT
} from './raster-resistance-connectivity';
export type {
  GPURasterResistanceConnectivityOutput,
  GPURasterResistanceConnectivityProps,
  GPURasterResistanceConnectivityRecipeResult
} from './raster-resistance-connectivity';
export {
  GPUPopulationSupportAlignment,
  POPULATION_SUPPORT_ALIGNMENT_CODES,
  decodePopulationSupportAlignmentCode
} from './gpu-population-support-alignment';
export {GPUPopulationSupportAlignmentOperation} from './gpu-population-support-alignment-operation';
export type {PopulationSupportAlignmentOperationProps} from './gpu-population-support-alignment-operation';
export {
  CPUPopulationSupportAlignmentOperation,
  computePopulationSupportAlignmentOnCPU
} from './cpu-population-support-alignment-operation';
export type {
  CPUPopulationSupportAlignmentInput,
  CPUPopulationSupportAlignmentResult
} from './cpu-population-support-alignment-operation';
export type {
  GPUPatchProximityBoundaryProps,
  GPUPatchProximityBoundaryOutput
} from './patch-proximity-boundary';
