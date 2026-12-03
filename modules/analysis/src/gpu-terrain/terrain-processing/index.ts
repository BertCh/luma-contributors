// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  GPUTerrainBreach,
  TERRAIN_BREACH_MAXIMUM_SCRATCH_WORDS
} from './gpu-terrain-breach';
export type {GPUTerrainBreachProps} from './gpu-terrain-breach';
export {
  GPUTerrainBranchingFlow,
  TERRAIN_BRANCHING_MAXIMUM_WALK_LENGTH
} from './gpu-terrain-branching-flow';
export type {GPUTerrainBranchingFlowProps} from './gpu-terrain-branching-flow';
export {
  TERRAIN_BRANCHING_MAXIMUM_PERIMETER_COUNT,
  TERRAIN_BRANCHING_MAXIMUM_TILE_SIZE,
  TerrainPagedBranchingFlow
} from './branching-flow-paging/index';
export type {
  TerrainBranchingFlowTileInput,
  TerrainBranchingFlowTileOutput,
  TerrainPagedBranchingFlowOutput,
  TerrainPagedBranchingFlowProps,
  TerrainPagedBranchingFlowStatus
} from './branching-flow-paging/index';
export {GPUTerrainDepressionHierarchy} from './gpu-terrain-depression-hierarchy';
export type {
  GPUTerrainDepressionHierarchyOutput,
  GPUTerrainDepressionHierarchyProps
} from './gpu-terrain-depression-hierarchy';
export {GPUTerrainCatchmentSummary} from './gpu-terrain-catchment-summary';
export type {GPUTerrainCatchmentSummaryProps} from './gpu-terrain-catchment-summary';
export {GPUTerrainDEMCoregistration} from './gpu-terrain-dem-coregistration';
export type {
  GPUTerrainDEMCoregistrationOutput,
  GPUTerrainDEMCoregistrationProps
} from './gpu-terrain-dem-coregistration';
export {getGPUTerrainDEMRegistrationParameterValues} from './dem-registration/index';
export type {
  GPUTerrainDEMRegistrationModel,
  GPUTerrainDEMRegistrationOptions,
  GPUTerrainDEMRegistrationStatus
} from './dem-registration/index';
export {
  GPUTerrainTiledFlow,
  TERRAIN_TILED_MAXIMUM_CELL_COUNT,
  TERRAIN_TILED_MAXIMUM_DOMAIN_CELL_COUNT,
  TERRAIN_TILED_MAXIMUM_FOREST_CELL_COUNT,
  TERRAIN_TILED_MAXIMUM_GRID_EXTENT,
  getTerrainTiledFlowExecutionPlan
} from './gpu-terrain-tiled-flow';
export type {
  GPUTerrainFlowTile,
  GPUTerrainTiledFlowProps
} from './gpu-terrain-tiled-flow';
export {GPUTerrainFlowFractions} from './gpu-terrain-flow-fractions';
export type {GPUTerrainFlowFractionsProps} from './gpu-terrain-flow-fractions';
export type {CPURasterOperationBand} from '../../raster-analysis/raster-grid/raster-operation-band';

// GPUGraph operation forms and CPU twins (dev-docs/contributor-contract.md, section 14).
export {
  computeTerrainBranchingFlowOnCPU,
  CPUTerrainBranchingFlowOperation
} from './cpu-terrain-branching-flow-operation';
export type {
  CPUTerrainBranchingFlowInput,
  CPUTerrainBranchingFlowOptions,
  CPUTerrainBranchingFlowResult
} from './cpu-terrain-branching-flow-operation';
export {computeTerrainBreachOnCPU, CPUTerrainBreachOperation} from './cpu-terrain-breach-operation';
export type {
  CPUTerrainBreachInput,
  CPUTerrainBreachOptions,
  CPUTerrainBreachResult
} from './cpu-terrain-breach-operation';
export {
  computeTerrainCatchmentSummaryOnCPU,
  CPUTerrainCatchmentSummaryOperation
} from './cpu-terrain-catchment-summary-operation';
export type {
  CPUTerrainCatchmentSummaryInput,
  CPUTerrainCatchmentSummaryOptions,
  CPUTerrainCatchmentSummaryOperationProps,
  CPUTerrainCatchmentSummaryResult
} from './cpu-terrain-catchment-summary-operation';
export {
  computeTerrainDepressionHierarchyOnCPU,
  CPUTerrainDepressionHierarchyOperation
} from './cpu-terrain-depression-hierarchy-operation';
export type {
  CPUTerrainDepressionHierarchyInput,
  CPUTerrainDepressionHierarchyOptions,
  CPUTerrainDepressionHierarchyResult
} from './cpu-terrain-depression-hierarchy-operation';
export {GPUTerrainBranchingFlowOperation} from './gpu-terrain-branching-flow-operation';
export type {TerrainBranchingFlowOperationProps} from './gpu-terrain-branching-flow-operation';
export {GPUTerrainBreachOperation} from './gpu-terrain-breach-operation';
export type {TerrainBreachOperationProps} from './gpu-terrain-breach-operation';
export {GPUTerrainCatchmentSummaryOperation} from './gpu-terrain-catchment-summary-operation';
export type {TerrainCatchmentSummaryOperationProps} from './gpu-terrain-catchment-summary-operation';
export {GPUTerrainDepressionHierarchyOperation} from './gpu-terrain-depression-hierarchy-operation';
export type {TerrainDepressionHierarchyOperationProps} from './gpu-terrain-depression-hierarchy-operation';
