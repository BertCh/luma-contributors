// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export * from './command-definitions/index';
export * from './terrain-processing/index';

export {
  getGPUTerrainDEMDifferenceParameterValues,
  GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH,
  GPUTerrainDEMDifference
} from './dem-difference/index';
export type {
  GPUTerrainDEMDifferenceOutput,
  GPUTerrainDEMDifferenceParameterOptions,
  GPUTerrainDEMDifferenceProps,
  GPUTerrainDEMDifferenceStatus
} from './dem-difference/index';

// Re-export public APIs through their subdirectory barrels.

export {
  addViewshedCoverageMasksRecipe,
  getGPUViewshedCoveragePlacementParameterValues,
  GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_CANDIDATE_COUNT,
  GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_SAMPLES_PER_CANDIDATE,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_COST,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_WEIGHT,
  GPU_VIEWSHED_COVERAGE_MINIMUM_POSITIVE_WEIGHT,
  GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH,
  GPUViewshedCoveragePlacement
} from './sensor-placement/index';
export type {
  GPUViewshedCoverageMasksRecipeProps,
  GPUViewshedCoverageMasksRecipeResult,
  GPUViewshedCoveragePlacementOutput,
  GPUViewshedCoveragePlacementProps,
  GPUViewshedCoveragePlacementStatus
} from './sensor-placement/index';

export {
  getGPUVirtualDepthCameraParameterValues,
  GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH,
  GPUVirtualDepthCamera
} from './virtual-depth-camera/index';
export type {
  GPUVirtualDepthCameraOutput,
  GPUVirtualDepthCameraProps,
  GPUVirtualDepthCameraSettings,
  GPUVirtualDepthCameraStatus
} from './virtual-depth-camera/index';

export {
  getGPUTerrainCameraRangeImageParameterValues,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH,
  GPUTerrainCameraRangeImage
} from './camera-range-image/index';
export type {
  GPUTerrainCameraRangeImageOutput,
  GPUTerrainCameraRangeImageProps,
  GPUTerrainCameraRangeImageSettings,
  GPUTerrainCameraRangeImageStatus
} from './camera-range-image/index';
export {
  getGPUForcingScheduleParameterValues,
  GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT,
  GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT,
  GPU_FORCING_SCHEDULE_PARAMETER_LENGTH,
  GPUForcingSchedule
} from './forcing-schedule/index';
export type {
  GPUForcingScheduleOutput,
  GPUForcingScheduleProps,
  GPUForcingScheduleSettings,
  GPUForcingScheduleStatus
} from './forcing-schedule/index';
export * from './geomorphons/index';
export {
  getGPUTerrainHydraulicErosionParameterValues,
  GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  GPUTerrainHydraulicErosion
} from './hydraulic-erosion/index';
export type {
  GPUTerrainHydraulicErosionBoundary,
  GPUTerrainHydraulicErosionMassBalance,
  GPUTerrainHydraulicErosionOutput,
  GPUTerrainHydraulicErosionProps,
  GPUTerrainHydraulicErosionSettings,
  GPUTerrainHydraulicErosionStatus
} from './hydraulic-erosion/index';
export * from './hydrology/index';
export {
  addTerrainStaticInundationRecipe,
  getGPUTerrainStaticInundationParameterValues,
  GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH
} from './static-inundation/index';
export type {
  GPUTerrainStaticInundationMode,
  GPUTerrainStaticInundationOutput,
  GPUTerrainStaticInundationProps,
  GPUTerrainStaticInundationResult,
  GPUTerrainStaticInundationStatus
} from './static-inundation/index';
export {
  getGPURasterInfiltrationParameterValues,
  GPU_RASTER_INFILTRATION_DEFAULT_INITIAL_ABSTRACTION_RATIO,
  GPU_RASTER_INFILTRATION_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
  GPURasterInfiltration
} from './infiltration/index';
export type {
  GPURasterInfiltrationModel,
  GPURasterInfiltrationOutput,
  GPURasterInfiltrationProps,
  GPURasterInfiltrationSettings,
  GPURasterInfiltrationState,
  GPURasterInfiltrationStatus
} from './infiltration/index';
export {
  getGPURasterInundationRecordParameterValues,
  GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INUNDATION_RECORD_MAXIMUM_STEP_INDEX,
  GPU_RASTER_INUNDATION_RECORD_MINIMUM_TIME_STEP_SECONDS,
  GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH,
  GPU_RASTER_INUNDATION_RECORD_VALIDITY,
  GPURasterInundationRecord
} from './inundation-record/index';
export type {
  GPURasterInundationRecordOutput,
  GPURasterInundationRecordOutputViews,
  GPURasterInundationRecordProps,
  GPURasterInundationRecordSettings
} from './inundation-record/index';
export {
  addMeanRadiantTemperatureRecipe,
  getGPUMeanRadiantTemperatureParameterValues,
  getGPUMeanRadiantTemperatureRecipeParameterValues,
  GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH,
  GPUMeanRadiantTemperature
} from './mean-radiant-temperature/index';
export type {
  GPUMeanRadiantTemperatureOutput,
  GPUMeanRadiantTemperatureProps,
  GPUMeanRadiantTemperatureRecipeParameterOptions,
  GPUMeanRadiantTemperatureRecipeParameterValues,
  GPUMeanRadiantTemperatureRecipeProps,
  GPUMeanRadiantTemperatureRecipeResult,
  GPUMeanRadiantTemperatureSettings,
  GPUMeanRadiantTemperatureSolarSource
} from './mean-radiant-temperature/index';
export {
  addRoofStatisticsRecipe,
  getGPURoofStatisticsParameterValues
} from './roof-statistics/index';
export type {
  GPURoofStatisticsOutput,
  GPURoofStatisticsRecipeProps,
  GPURoofStatisticsRecipeResult
} from './roof-statistics/index';
export {addUrbanSurfaceRecipe} from './urban-surface/index';
export type {
  GPUUrbanSurfaceFootprints,
  GPUUrbanSurfaceOutput,
  GPUUrbanSurfaceRecipeProps,
  GPUUrbanSurfaceRecipeResult
} from './urban-surface/index';
export {
  getGPUTerrainNoisePropagationParameterValues,
  GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT,
  GPU_TERRAIN_NOISE_MAXIMUM_PROFILE_SAMPLES,
  GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT,
  GPU_TERRAIN_NOISE_OCTAVE_BANDS,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  GPUTerrainNoisePropagation
} from './noise-propagation/index';
export type {
  GPUTerrainNoisePropagationOutput,
  GPUTerrainNoisePropagationProps,
  GPUTerrainNoisePropagationSettings
} from './noise-propagation/index';
export {
  TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE,
  TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT,
  TERRAIN_DEPRESSION_MAXIMUM_SPILL_EDGE_COUNT,
  TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE,
  TerrainPagedDepressionFill
} from './paged-depression-fill/index';
export type {
  TerrainDepressionTile,
  TerrainDepressionTileInput,
  TerrainDepressionTileOutput,
  TerrainPagedDepressionFillOutput,
  TerrainPagedDepressionFillProps,
  TerrainPagedDepressionFillStatus
} from './paged-depression-fill/index';
export {TerrainPagedD8Accumulation} from './paged-depression-fill/index';
export type {
  TerrainD8AccumulationTileInput,
  TerrainD8AccumulationTileOutput,
  TerrainPagedD8AccumulationOutput,
  TerrainPagedD8AccumulationProps,
  TerrainPagedD8AccumulationStatus
} from './paged-depression-fill/index';
export {
  getGPUPhotoTerrainDrapeParameterValues,
  GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH,
  GPUPhotoTerrainDrape
} from './photo-terrain-drape/index';
export type {
  GPUPhotoTerrainDrapeOutput,
  GPUPhotoTerrainDrapePhoto,
  GPUPhotoTerrainDrapeProps,
  GPUPhotoTerrainDrapeSettings,
  GPUPhotoTerrainDrapeStatus
} from './photo-terrain-drape/index';
export * from './point-horizon/index';
export {
  getGPUSkylineCameraPoseParameterValues,
  GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH,
  GPUSkylineCameraPose,
  polishSkylineCameraPose
} from './skyline-camera-pose/index';
export type {
  GPUSkylineCameraPoseGrid,
  GPUSkylineCameraPoseOutput,
  GPUSkylineCameraPoseProps,
  GPUSkylineCameraPoseSettings,
  SkylineCameraPose,
  SkylineCameraPoseAxis,
  SkylineCameraPoseConfidence,
  SkylineCameraPosePolishInput,
  SkylineCameraPosePolishResult
} from './skyline-camera-pose/index';
export {
  getGPUTerrainRadioCoverageParameterValues,
  GPU_TERRAIN_RADIO_MAXIMUM_DISTANCE_METERS,
  GPU_TERRAIN_RADIO_MAXIMUM_FREQUENCY_HZ,
  GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT,
  GPU_TERRAIN_RADIO_MAXIMUM_PROFILE_SAMPLES,
  GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT,
  GPU_TERRAIN_RADIO_MINIMUM_DISTANCE_METERS,
  GPU_TERRAIN_RADIO_MINIMUM_FREQUENCY_HZ,
  GPU_TERRAIN_RADIO_PARAMETER_LENGTH,
  GPUTerrainRadioCoverage
} from './radio-coverage/index';
export type {
  GPUTerrainRadioCoverageOutput,
  GPUTerrainRadioCoverageProps,
  GPUTerrainRadioCoverageSettings
} from './radio-coverage/index';
export * from './relief-visualization/index';
export {
  getGPUTerrainSedimentTransportParameterValues,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  GPUTerrainSedimentTransport
} from './sediment-transport/index';
export type {
  GPUTerrainSedimentTransportFlow,
  GPUTerrainSedimentTransportMassBalance,
  GPUTerrainSedimentTransportOutput,
  GPUTerrainSedimentTransportProps,
  GPUTerrainSedimentTransportSettings,
  GPUTerrainSedimentTransportStatus,
  GPUTerrainSedimentTransportWaterSources
} from './sediment-transport/index';
export {
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_REALIZATION_COUNT,
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS,
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_VISITATION_BYTES,
  GPUTerrainRockfallEnsemble
} from './rockfall-ensemble/index';
export type {
  GPUTerrainRockfallEnsembleOutput,
  GPUTerrainRockfallEnsembleProps,
  GPUTerrainRockfallEnsembleReleaseZone,
  GPUTerrainRockfallEnsembleSettings,
  GPUTerrainRockfallEnsembleStatus
} from './rockfall-ensemble/index';
export {
  getGPUSkyVisibilityDilutionParameterValues,
  GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS,
  GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES,
  GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH,
  GPUSkyVisibilityDilution
} from './sky-visibility/index';
export type {
  GPUSkyVisibilityDilutionOutput,
  GPUSkyVisibilityDilutionProps,
  GPUSkyVisibilityDilutionSettings,
  GPUSkyVisibilityDilutionTerrain
} from './sky-visibility/index';
export {
  getGPUTerrainSlopeStabilityParameterValues,
  GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE,
  GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH,
  GPUTerrainSlopeStability
} from './slope-stability/index';
export type {
  GPUTerrainSlopeStabilityOutput,
  GPUTerrainSlopeStabilityProps,
  GPUTerrainSlopeStabilityScenarioBatch,
  GPUTerrainSlopeStabilitySettings
} from './slope-stability/index';
export {
  getGPUTerrainStreamPowerErosionParameterValues,
  GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  GPUTerrainStreamPowerErosion
} from './stream-power-erosion/index';
export type {
  GPUTerrainStreamPowerErosionOutput,
  GPUTerrainStreamPowerErosionProps,
  GPUTerrainStreamPowerErosionSettings,
  GPUTerrainStreamPowerErosionStatus
} from './stream-power-erosion/index';
export * from './surface-runoff/index';
export {
  getGPUTerrainAdaptiveMeshParameterValues,
  GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE,
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
  GPUTerrainAdaptiveMesh
} from './terrain-adaptive-mesh/index';
export type {
  GPUTerrainAdaptiveMeshOutput,
  GPUTerrainAdaptiveMeshProps,
  GPUTerrainAdaptiveMeshStatus
} from './terrain-adaptive-mesh/index';
export * from './terrain-analysis/index';
export * from './terrain-curvature/index';
export * from './terrain-decode/index';
export * from './terrain-features/index';
export * from './terrain-flow-field/index';
export * from './terrain-illumination/index';
export {
  GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH,
  GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS,
  GPUIncrementalTerrainCastShadow
} from './incremental-terrain-cast-shadow/index';
export type {
  GPUIncrementalTerrainCastShadowOutput,
  GPUIncrementalTerrainCastShadowProps,
  GPUIncrementalTerrainCastShadowStatus
} from './incremental-terrain-cast-shadow/index';
export * from './topographic-position/index';
export {
  getGPURasterTracerTransportParameterValues,
  GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT,
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT,
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  GPURasterTracerTransport
} from './tracer-transport/index';
export type {
  GPURasterTracerTransportBoundary,
  GPURasterTracerTransportCarrier,
  GPURasterTracerTransportMassBalance,
  GPURasterTracerTransportOutput,
  GPURasterTracerTransportProps,
  GPURasterTracerTransportScheme,
  GPURasterTracerTransportSettings,
  GPURasterTracerTransportStatus
} from './tracer-transport/index';

export {
  getGPUTerrainTraversabilityCostParameterValues,
  GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH,
  GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS,
  GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT,
  GPU_TERRAIN_TRAVERSABILITY_PROFILES,
  GPUTerrainTraversabilityCost
} from './traversability-cost/index';
export type {
  GPUTerrainTraversabilityCostOutput,
  GPUTerrainTraversabilityCostProps,
  GPUTerrainTraversabilityCostSettings,
  GPUTerrainTraversabilityProfile,
  GPUTerrainTraversabilityProfileName,
  GPUTerrainTraversabilityWindow
} from './traversability-cost/index';
export {
  getGPUVegetationStandModelParameterValues,
  getGPUVegetationStandSpeciesParameterValues,
  GPU_VEGETATION_STAND_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT,
  GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS,
  GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT,
  GPU_VEGETATION_STAND_PARAMETER_LENGTH,
  GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH,
  GPUVegetationStandModel
} from './vegetation-stand/index';
export type {
  GPUVegetationStandModelOutput,
  GPUVegetationStandModelProps,
  GPUVegetationStandModelSettings,
  GPUVegetationStandModelStatus,
  GPUVegetationStandNiche,
  GPUVegetationStandSpeciesOutput,
  GPUVegetationStandSpeciesSettings
} from './vegetation-stand/index';

// Top-level files. The contributor contract is exported from
// '@luma-contributors/analysis/analysis-core', not from this entry point.
export type {
  GPURasterCellSizeMode,
  GPURasterRowDirection
} from '../analysis-core/contracts/raster-grid';

export {
  addPointCloudTreeCrownsRecipe,
  getGPUPointCloudTreeCrownsParameterValues,
  GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT,
  GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH
} from './tree-crowns/index';
export type {
  GPUPointCloudTreeCrownsOutput,
  GPUPointCloudTreeCrownsRecipeProps,
  GPUPointCloudTreeCrownsRecipeResult,
  GPUPointCloudTreeCrownsSettings
} from './tree-crowns/index';

export {
  addUrbanSunJourneyRecipe,
  createUrbanSunPlan,
  summarizeTerrainExposureAlongLine
} from './urban-sun-exposure/index';
export type {
  TerrainExposureRaster,
  UrbanSunJourneyGraphProps,
  UrbanSunJourneyGraphResult,
  UrbanSunJourneyRasterOutput,
  UrbanSunStep
} from './urban-sun-exposure/index';
