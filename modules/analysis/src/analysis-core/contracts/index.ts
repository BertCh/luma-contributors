// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPU_SPATIAL_ANALYSIS_CONTRACT_NAMES} from './contract-names';
export type {GPUSpatialAnalysisContractName} from './contract-names';

export type {
  GPUApproximationStatusPort,
  GPUBoundedResultStatusPort,
  GPUCandidateStatusPort,
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUGeneratedGeometryStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPULonLatPolygonStatusPort,
  GPUOverflowStatusPort,
  GPURecipeStageStatusPort,
  GPURecipeStatusPort,
  GPURingCountStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort,
  GPUVertexCountStatusPort
} from './status';
export {validateGPURecipeStatusPort, validateGPUStatusPort} from './status';

export type {
  GPUCellTablePort,
  GPUClassifiedValuesPort,
  GPUCompactOutput,
  GPUCompactPairPort,
  GPUFeatureGeometryPort,
  GPUGeneratedGeometryPort,
  GPULineGeometryFields,
  GPULineGeometryPort,
  GPUMultipartGeometryPort,
  GPUMultipartLineGeometryPort,
  GPUMultipartPointGeometryPort,
  GPUPackedGeometryPort,
  GPUPointGeometryPort,
  GPUPolygonGeometryFields,
  GPUPolygonGeometryPort,
  GPUSampledSurfacePort,
  GPUSpatialWeightsPort,
  GPUTrajectoryGeometryFields,
  GPUTrajectoryGeometryPort,
  GPUTrajectoryTimestampFormat,
  GPUUint32Rows
} from './ports';
export {
  createGPUMultipartRowOwnersNode,
  GPU_MULTIPART_NO_FEATURE_ROW,
  validateGPUCompactPairPort,
  validateGPUFeatureGeometryPort,
  validateGPUMultipartGeometryPort
} from './ports';

export type {
  GPUSpatialContext,
  GPUSpatialContextCompatibility,
  GPUSpatialContextCompatibilityOptions,
  GPUSpatialContextSupport,
  GPUSpatialCoordinateSpace,
  GPUSpatialEdgeModel,
  GPUSpatialEllipsoid,
  GPUSpatialMetric,
  GPUSpatialUnit,
  GPUSpatialFrame,
  GPUSpatialFrameKind,
  GPUAreaModel,
  GPUAreaUnit,
  GPULengthModel,
  GPUMeasureDescription,
  GPUSpatialMeasure
} from './spatial-context';
export {
  assertCompatibleGPUSpatialContexts,
  getGPUSpatialContextCompatibility,
  GPU_LINEAR_EDGE_MODELS,
  getGPUEdgeModel,
  getGPUDatumKey,
  getGPULongitudeLatitudeQuantum,
  GPU_SHORT_LONGITUDE_LATITUDE_DISTANCE_FACTOR,
  isGPUShortLongitudeLatitudeDistance,
  warnGPUShortLongitudeLatitudeDistance,
  GPU_PLANAR_SPATIAL_CONTEXT,
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  resolveGPUSecondarySpatialContext,
  validateGPUSpatialContext,
  getGPUAreaUnit,
  getGPUSphereRadius,
  getGPUAuthalicSphereRadius,
  getGPUEllipsoid,
  getGPULengthUnits,
  GPU_WGS84_ELLIPSOID,
  getGPUGreatCircleRadius,
  GPU_GREAT_CIRCLE_SPATIAL_CONTEXT,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  GPU_PLANAR_OR_GREAT_CIRCLE_METERS_SPATIAL_CONTEXT_SUPPORT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
} from './spatial-context';

export type {
  GPUTemporalAxis,
  GPUTemporalCalendarStep,
  GPUTemporalCalendarUnit,
  GPUTemporalContext,
  GPUTemporalContextCompatibility,
  GPUTemporalContextSupport,
  GPUTemporalEncoding,
  GPUTemporalEpoch
} from './temporal-context';
export {
  assertCompatibleGPUTemporalContexts,
  getGPUTemporalContextCompatibility,
  GPU_IRREGULAR_TEMPORAL_AXIS,
  resolveGPUTemporalContext,
  validateGPUTemporalContext
} from './temporal-context';

export {
  GPU_EARTH_AUTHALIC_RADIUS_METERS,
  GPU_EARTH_MEAN_RADIUS_METERS,
  GPU_SINUSOIDAL_KILOMETERS_PER_DEGREE,
  GPU_WGS84_FLATTENING,
  GPU_WGS84_INVERSE_FLATTENING,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS
} from './earth';

export type {GPULocalFrame, GPULocalFrameKind, GPULocalFrameProps} from './local-frame';

export {createGPULocalFrame} from './local-frame';
export type {
  GPULocalSpatialFrameProps,
  GPUSpatialFrameAnchor,
  GPUSpatialFrameMetadata,
  GPUSpatialFramePrecision,
  GPUSpatialFrameUnit
} from './spatial-frame';
export type {GPUSpatialFrameFromCRSOptions} from './spatial-frame-crs';
export {
  GPU_LOCAL_FRAME_KINDS,
  createGPULocalSpatialFrame,
  createGPUSpatialFrameFromIdentifier,
  getGPUSpatialFrameContextUnits,
  getGPUSpatialFrameKind,
  getKnownGPUSpatialFrameUnit
} from './spatial-frame';
export {createGPUSpatialFrameFromCRS} from './spatial-frame-crs';

export type {GPUVerticalDatumMetadata, GPUTerrainHeightReference} from './vertical-datum';
export {
  GPU_ELLIPSOIDAL_VERTICAL_DATUM,
  assertCompatibleGPUVerticalDatums,
  resolveGPUElevationVerticalDatum
} from './vertical-datum';

export type {
  GPURectangleStudyWindow,
  GPUPolygonStudyWindowViews,
  GPUPolygonStudyWindow,
  GPUStudyWindow
} from './study-window';
export {
  GPU_STUDY_WINDOW_SUMMARY_LENGTH,
  GPU_STUDY_WINDOW_SUMMARY,
  GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN,
  GPU_STUDY_WINDOW_FLAG_EMPTY,
  resolveGPUStudyWindow
} from './study-window';

export type {
  GPUSpatialParameterArray,
  GPUSpatialParameterField,
  GPUSpatialParameterFormat,
  GPUSpatialParameterSchema,
  GPUSpatialParameterValues
} from './parameter-schema';
export {
  defineGPUSpatialParameterSchema,
  packGPUSpatialParameterValues,
  validateGPUSpatialParameterSchema
} from './parameter-schema';

// The other planners in capacity-planning.ts are internal: no contributor grow loop uses them.
export type {GPUCapacityPlan, GPUContributorCapacityPlan} from './capacity-planning';

export type {
  GPUPartitionDescriptor,
  GPUPartitionMemoryPlan,
  GPUPartitionRange,
  GPUSeamOwnership,
  GPUTilePartition,
  GPUTilePartitionDescriptor
} from './partitioning';
export {
  getGPUPartitionMemoryPlan,
  validateGPUTilePartitionDescriptor,
  validateGPUPartitionDescriptor
} from './partitioning';

export type {
  GPUNetworkTopology,
  GPUNetworkAdjacency,
  GPUNodedNetworkTopologyPort
} from './network-topology';

export type {
  GPUAnalyticAlternative,
  GPUCircularStatisticsContract,
  GPUInferenceAlternative,
  GPUInferenceMetadata,
  GPUInferenceResultPort,
  GPUMultipleTestingMethod,
  GPUPermutationMetadata,
  GPUPermutationStatisticAdapter,
  GPUQuantileLISAAlternative,
  GPUSolverStatusPort
} from './inference';
export {GPU_DEFAULT_INFERENCE_ALTERNATIVE} from './inference';

export {
  createGPURegressionModelResult,
  getGPURegressionPredictorNames,
  GPU_REGRESSION_PRECISION_CONDITION_LIMIT
} from './model-result';

export type {
  GPURegressionModelResult,
  GPURegressionModelResultInput,
  GPURegressionModelKind,
  GPURegressionCoefficient,
  GPURegressionCoefficientRole,
  GPURegressionStatisticKind,
  GPUSigmaSquaredConvention,
  GPURegressionConditioning,
  GPURegressionTest,
  GPURegressionModelStatus,
  GPURegressionRegularization
} from './model-result';

export {
  GPU_BACKGROUND_LABEL,
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION,
  composePoseRecords,
  getGPUCameraRecordLoadWGSL,
  invertPoseRecord,
  packGPUBrownConradyRecord,
  packGPUCameraAvailability,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  packGPUQuaternionPoseRecord,
  pixelCentreToEdge,
  pixelEdgeToCentre,
  projectPinhole,
  quaternionToRotation,
  rotationToQuaternion,
  transformPosePoint,
  unprojectPinhole,
  validateGPUBrownConradyRecord,
  validateGPUFrameGap,
  validateGPUPinholeRecord,
  validateGPUPoseRecord,
  validateGPUQuaternionPoseRecord
} from './camera-geometry';
export type {
  GPUBrownConradyDistortion,
  GPUCameraFrameStamp,
  GPUCameraPixel,
  GPUCameraPoint,
  GPUCameraQuaternion,
  GPUPinholeIntrinsics
} from './camera-geometry';
export {
  GPUPoseRecordConvert,
  GPU_POSE_RECORD_CONVERT_ROW_STATUS,
  MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT
} from './gpu-pose-record-convert';
export type {
  GPUPoseRecordConvertMode,
  GPUPoseRecordConvertOutput,
  GPUPoseRecordConvertProps
} from './gpu-pose-record-convert';
