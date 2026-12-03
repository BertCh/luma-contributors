// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  GPURasterConservativeRemapping,
  MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS
} from './gpu-raster-conservative-remapping';
export type {
  GPURasterConservativeRemappingProps,
  GPURasterRectilinearGrid
} from './gpu-raster-conservative-remapping';
export {
  GPURasterCurvilinearConservativeRemapping,
  GPU_RASTER_CURVILINEAR_REMAP_STATUS,
  MAXIMUM_CURVILINEAR_CORNER_COORDINATE,
  getGPURasterCurvilinearConservativeRemappingParameterValues
} from './curvilinear-remapping/index';
export type {
  GPURasterCurvilinearConservativeRemappingOutput,
  GPURasterCurvilinearConservativeRemappingProps,
  GPURasterCurvilinearGrid,
  GPURasterCurvilinearPreparedWeights
} from './curvilinear-remapping/index';
export {
  GPURasterTexture,
  MAXIMUM_TEXTURE_LEVELS,
  MAXIMUM_TEXTURE_RADIUS
} from './gpu-raster-texture';
export type {GPURasterTextureProps} from './gpu-raster-texture';
export {
  GPURasterTemporal,
  MAXIMUM_TEMPORAL_SLICE_COUNT
} from './gpu-raster-temporal';
export type {GPURasterTemporalProps} from './gpu-raster-temporal';
export {
  GPURasterRegistration,
  MAXIMUM_MASKED_REGISTRATION_DIMENSION,
  MAXIMUM_PERIODIC_REGISTRATION_DIMENSION,
  MAXIMUM_REGISTRATION_UPSAMPLE_FACTOR
} from './gpu-raster-registration';
export type {GPURasterRegistrationProps} from './gpu-raster-registration';
export {
  GPURasterRegionGraph,
  MAXIMUM_BORUVKA_REGION_GRAPH_REGION_COUNT,
  MAXIMUM_REGION_GRAPH_CELL_COUNT,
  MAXIMUM_REGION_GRAPH_ITERATIONS,
  MAXIMUM_REGION_GRAPH_REGION_COUNT,
  getRasterRegionGraphExecutionPlan
} from './gpu-raster-region-graph';
export type {
  GPURasterRegionGraphExecutionPlan,
  GPURasterRegionGraphOutput,
  GPURasterRegionGraphProps
} from './gpu-raster-region-graph';
export {
  GPURasterSpectralUnmixing,
  MAXIMUM_UNMIXING_BAND_COUNT,
  MAXIMUM_UNMIXING_ENDMEMBER_COUNT,
  MAXIMUM_UNMIXING_ITERATIONS,
  UNMIXING_WORKING_MEMORY_FLOAT_COUNT
} from './gpu-raster-spectral-unmixing';
export type {GPURasterSpectralUnmixingProps} from './gpu-raster-spectral-unmixing';
export {
  getGPUSpectralUnmixingParameterValues,
  GPURasterEndmemberDiscovery,
  GPURasterSpectralISRA,
  GPURasterSpectralNMF,
  GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH,
  MAXIMUM_SPECTRAL_DISCOVERY_BAND_COUNT,
  MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT,
  MAXIMUM_SPECTRAL_DISCOVERY_ENDMEMBER_COUNT,
  MAXIMUM_SPECTRAL_DISCOVERY_ITERATIONS,
  MAXIMUM_SPECTRAL_ISRA_ITERATIONS,
  MAXIMUM_SPECTRAL_NMF_BAND_COUNT,
  MAXIMUM_SPECTRAL_NMF_CELL_COUNT,
  MAXIMUM_SPECTRAL_NMF_ENDMEMBER_COUNT,
  MAXIMUM_SPECTRAL_NMF_ITERATIONS
} from './spectral-unmixing/index';
export type {
  GPURasterEndmemberDiscoveryOutput,
  GPURasterEndmemberDiscoveryProps,
  GPURasterEndmemberDiscoveryStatus,
  GPURasterSpectralFitStatus,
  GPURasterSpectralISRAOutput,
  GPURasterSpectralISRAProps,
  GPURasterSpectralNMFOutput,
  GPURasterSpectralNMFProps,
  GPUSpectralUnmixingSettings
} from './spectral-unmixing/index';
export {
  GPURasterSeasonalBreak,
  MAXIMUM_SEASONAL_BREAK_SLICE_COUNT
} from './gpu-raster-seasonal-break';
export type {GPURasterSeasonalBreakProps} from './gpu-raster-seasonal-break';
export {addRasterRegionGraphTiles} from './raster-region-tiles';
export type {
  GPURasterRegionGraphTilesProps,
  GPURasterRegionTile
} from './raster-region-tiles';

// GPUGraph operation forms and CPU twins (dev-docs/contributor-contract.md, section 14).
export {
  computeRasterRegionGraphOnCPU,
  CPURasterRegionGraphOperation
} from './cpu-raster-region-graph-operation';
export type {
  CPURasterRegionGraphOptions,
  CPURasterRegionGraphResult
} from './cpu-raster-region-graph-operation';
export {GPURasterRegionGraphOperation} from './gpu-raster-region-graph-operation';
export type {RasterRegionGraphOperationProps} from './gpu-raster-region-graph-operation';
