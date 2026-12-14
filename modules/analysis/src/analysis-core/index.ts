// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Public helpers shared by the sibling packages.
export {
  MAXIMUM_ARROW_ANALYTICS_CATEGORY_COUNT,
  MAXIMUM_ARROW_ANALYTICS_DICTIONARY_BYTE_LENGTH,
  MAXIMUM_ARROW_ANALYTICS_SCALAR_ROW_COUNT,
  convertWideNumericValue,
  convertWideNumericVector,
  getGPUTemporalContextFromPreparedArrowColumn,
  isWideNumericType,
  makeGPUTimeSpanVectorFromPreparedArrowColumn,
  makeGPUTimeVectorFromPreparedArrowColumn,
  prepareArrowBatchesForGPUAnalytics,
  prepareArrowKeyPairForGPUAnalytics,
  prepareArrowMeasureColumnsForGPUAnalytics,
  prepareArrowTableForGPUAnalytics
} from './graph-support/index';
export type {
  ArrowAnalyticsColumnConversion,
  ArrowAnalyticsFloat64Policy,
  ArrowAnalyticsTimeUnit,
  GPUTimeSpanVectorFromPreparedArrowColumn,
  GPUTimeVectorFromPreparedArrowColumn,
  GPUTimeVectorWithTemporalContext,
  PrepareArrowTableForGPUAnalyticsOptions,
  PreparedArrowAnalyticsKeyColumn,
  PreparedArrowAnalyticsKeyPair,
  PreparedArrowAnalyticsMeasureColumn,
  PreparedArrowAnalyticsTable,
  PreparedArrowAnalyticsTimeColumn,
  PreparedArrowAnalyticsTimeSpanColumn
} from './graph-support/index';
export {createWGSLKernelNode} from './kernels/wgsl-kernel-nodes';
export type {
  WGSLKernelBinding,
  WGSLKernelProps,
  PublishNodeProps,
  WGSLDispatchGate
} from './kernels/wgsl-kernel-nodes';
// Kernel facts for computation records (opt-in per graph; see computation-record).
export {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from './kernels/wgsl-kernel-nodes';
export type {
  WGSLKernelNodeRecord,
  WGSLKernelTextureBinding,
  WGSLKernelTextureSampleType
} from './kernels/wgsl-kernel-nodes';
export {getGraphViewChunks} from './kernels/gpu-contributor-utils';
export {isPlainRecordPrototype, isRootObjectPrototype} from './kernels/construction-snapshot';

// The contributor contract (dev-docs/contributor-contract.md): contracts, construction-time
// validators and kernel helpers a contributor needs. This is the only entry point that exports
// them; domain entry points export contributors.
export {
  GPU_DEFAULT_INFERENCE_ALTERNATIVE,
  GPU_EARTH_AUTHALIC_RADIUS_METERS,
  GPU_EARTH_MEAN_RADIUS_METERS,
  GPU_ELLIPSOIDAL_VERTICAL_DATUM,
  GPU_GREAT_CIRCLE_SPATIAL_CONTEXT,
  GPU_IRREGULAR_TEMPORAL_AXIS,
  GPU_LINEAR_EDGE_MODELS,
  GPU_LOCAL_FRAME_KINDS,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  GPU_MULTIPART_NO_FEATURE_ROW,
  GPU_PLANAR_OR_GREAT_CIRCLE_METERS_SPATIAL_CONTEXT_SUPPORT,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  GPU_PLANAR_SPATIAL_CONTEXT,
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  GPU_REGRESSION_PRECISION_CONDITION_LIMIT,
  GPU_SHORT_LONGITUDE_LATITUDE_DISTANCE_FACTOR,
  GPU_SINUSOIDAL_KILOMETERS_PER_DEGREE,
  GPU_SPATIAL_ANALYSIS_CONTRACT_NAMES,
  GPU_STUDY_WINDOW_FLAG_EMPTY,
  GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN,
  GPU_STUDY_WINDOW_SUMMARY,
  GPU_STUDY_WINDOW_SUMMARY_LENGTH,
  GPU_WGS84_ELLIPSOID,
  GPU_WGS84_FLATTENING,
  GPU_WGS84_INVERSE_FLATTENING,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS,
  assertCompatibleGPUSpatialContexts,
  assertCompatibleGPUTemporalContexts,
  assertCompatibleGPUVerticalDatums,
  createGPULocalFrame,
  createGPULocalSpatialFrame,
  createGPUMultipartRowOwnersNode,
  createGPURegressionModelResult,
  createGPUSpatialFrameFromCRS,
  createGPUSpatialFrameFromIdentifier,
  defineGPUSpatialParameterSchema,
  getGPUAreaUnit,
  getGPUAuthalicSphereRadius,
  getGPUDatumKey,
  getGPUEdgeModel,
  getGPUEllipsoid,
  getGPUGreatCircleRadius,
  getGPULengthUnits,
  getGPULongitudeLatitudeQuantum,
  getGPUPartitionMemoryPlan,
  getGPURegressionPredictorNames,
  getGPUSpatialContextCompatibility,
  getGPUSpatialFrameContextUnits,
  getGPUSpatialFrameKind,
  getGPUSphereRadius,
  getGPUTemporalContextCompatibility,
  getKnownGPUSpatialFrameUnit,
  isGPUShortLongitudeLatitudeDistance,
  packGPUSpatialParameterValues,
  resolveGPUElevationVerticalDatum,
  resolveGPUSecondarySpatialContext,
  resolveGPUSpatialContext,
  resolveGPUStudyWindow,
  resolveGPUTemporalContext,
  validateGPUCompactPairPort,
  validateGPUFeatureGeometryPort,
  validateGPUMultipartGeometryPort,
  validateGPUPartitionDescriptor,
  validateGPURecipeStatusPort,
  validateGPUSpatialContext,
  validateGPUSpatialParameterSchema,
  validateGPUStatusPort,
  validateGPUTemporalContext,
  validateGPUTilePartitionDescriptor,
  warnGPUShortLongitudeLatitudeDistance
} from './contracts/index';
export type {
  GPUAnalyticAlternative,
  GPUApproximationStatusPort,
  GPUAreaModel,
  GPUAreaUnit,
  GPUBoundedResultStatusPort,
  GPUCandidateStatusPort,
  GPUCapacityPlan,
  GPUCardinalityPort,
  GPUCellTablePort,
  GPUCircularStatisticsContract,
  GPUClassifiedValuesPort,
  GPUCompactOutput,
  GPUCompactPairPort,
  GPUCompletenessStatusPort,
  GPUContributorCapacityPlan,
  GPUFeatureGeometryPort,
  GPUGeneratedGeometryPort,
  GPUGeneratedGeometryStatusPort,
  GPUInferenceAlternative,
  GPUInferenceMetadata,
  GPUInferenceResultPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPULengthModel,
  GPULineGeometryFields,
  GPULineGeometryPort,
  GPULocalFrame,
  GPULocalFrameKind,
  GPULocalFrameProps,
  GPULocalSpatialFrameProps,
  GPULonLatPolygonStatusPort,
  GPUMeasureDescription,
  GPUMultipartGeometryPort,
  GPUMultipartLineGeometryPort,
  GPUMultipartPointGeometryPort,
  GPUMultipleTestingMethod,
  GPUNetworkAdjacency,
  GPUNetworkTopology,
  GPUNodedNetworkTopologyPort,
  GPUOverflowStatusPort,
  GPUPackedGeometryPort,
  GPUPartitionDescriptor,
  GPUPartitionMemoryPlan,
  GPUPartitionRange,
  GPUPermutationMetadata,
  GPUPermutationStatisticAdapter,
  GPUPointGeometryPort,
  GPUPolygonGeometryFields,
  GPUPolygonGeometryPort,
  GPUPolygonStudyWindow,
  GPUPolygonStudyWindowViews,
  GPUQuantileLISAAlternative,
  GPURecipeStageStatusPort,
  GPURecipeStatusPort,
  GPURectangleStudyWindow,
  GPURegressionCoefficient,
  GPURegressionCoefficientRole,
  GPURegressionConditioning,
  GPURegressionModelKind,
  GPURegressionModelResult,
  GPURegressionModelResultInput,
  GPURegressionModelStatus,
  GPURegressionRegularization,
  GPURegressionStatisticKind,
  GPURegressionTest,
  GPURingCountStatusPort,
  GPUSampledSurfacePort,
  GPUSeamOwnership,
  GPUSigmaSquaredConvention,
  GPUSolverStatusPort,
  GPUSpatialAnalysisContractName,
  GPUSpatialContext,
  GPUSpatialContextCompatibility,
  GPUSpatialContextCompatibilityOptions,
  GPUSpatialContextSupport,
  GPUSpatialCoordinateSpace,
  GPUSpatialEdgeModel,
  GPUSpatialEllipsoid,
  GPUSpatialFrame,
  GPUSpatialFrameAnchor,
  GPUSpatialFrameFromCRSOptions,
  GPUSpatialFrameKind,
  GPUSpatialFrameMetadata,
  GPUSpatialFramePrecision,
  GPUSpatialFrameUnit,
  GPUSpatialMeasure,
  GPUSpatialMetric,
  GPUSpatialParameterArray,
  GPUSpatialParameterField,
  GPUSpatialParameterFormat,
  GPUSpatialParameterSchema,
  GPUSpatialParameterValues,
  GPUSpatialUnit,
  GPUSpatialWeightsPort,
  GPUStatusScalar,
  GPUStudyWindow,
  GPUTemporalAxis,
  GPUTemporalCalendarStep,
  GPUTemporalCalendarUnit,
  GPUTemporalContext,
  GPUTemporalContextCompatibility,
  GPUTemporalContextSupport,
  GPUTemporalEncoding,
  GPUTemporalEpoch,
  GPUTerrainHeightReference,
  GPUTilePartition,
  GPUTilePartitionDescriptor,
  GPUTrajectoryGeometryFields,
  GPUTrajectoryGeometryPort,
  GPUTrajectoryTimestampFormat,
  GPUUint32Rows,
  GPUUncertaintyStatusPort,
  GPUVertexCountStatusPort,
  GPUVerticalDatumMetadata
} from './contracts/index';
export {
  GPUPoseRecordConvert,
  GPU_BACKGROUND_LABEL,
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_CONVERT_ROW_STATUS,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION,
  MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT,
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
} from './contracts/index';
export type {
  GPUBrownConradyDistortion,
  GPUCameraFrameStamp,
  GPUCameraPixel,
  GPUCameraPoint,
  GPUCameraQuaternion,
  GPUPinholeIntrinsics,
  GPUPoseRecordConvertMode,
  GPUPoseRecordConvertOutput,
  GPUPoseRecordConvertProps
} from './contracts/index';

export type {
  GPUParameterBufferProps,
  GPUParameterFormat,
  GPUParameterValues,
  GPUPackedReadbackValues,
  GPUPackedReadbackFormat,
  GPUGraphPortDescriptor,
  AnalysisValidationCode,
  AnalysisValidationIdentity,
  AnalysisValidationDetails
} from './kernels/gpu-contributor-utils';
export {
  AnalysisValidationError,
  GPUParameterBuffer,
  getPackedUint32Values,
  getPackedFloat32Values,
  readPackedBuffer,
  isGraphDataView,
  isGraphVectorView,
  validateGraphPorts,
  validateOption,
  validateNonZeroFiniteNumber,
  GPU_MAXIMUM_COMMAND_NODE_COUNT,
  getStorageBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateExtent,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from './kernels/gpu-contributor-utils';
export {
  createFillNode,
  createPublishNode,
  createWGSLDispatchGate,
  getWGSLKernelBinding
} from './kernels/wgsl-kernel-nodes';

// Contributors as GPUGraph operations and helpers for CPU twins (contract section 14).
export {
  GPUContributorOperation,
  getCPUOperationFloat32Rows,
  getCPUOperationInt32Rows,
  getCPUOperationUint32Rows,
  validateOperationGraphNames
} from './operations/index';
export type {
  CPUOperationInputs,
  GPUContributorOperationOutput,
  GPUContributorOperationProps,
  GPUContributorOperationViewGetter
} from './operations/index';

// Shared, bounded model-fitting kernels (LRN-02).
export {GPUFittingGradientSums} from './kernels/gpu-fitting-gradient-sums';
export type {
  GPUFittingGradientSumsOutput,
  GPUFittingGradientSumsProps
} from './kernels/gpu-fitting-gradient-sums';
export {
  GPUAdamStep,
  GPU_ADAM_STEP_MAXIMUM_ITERATIONS
} from './kernels/gpu-adam-step';
export type {
  GPUAdamStepOutput,
  GPUAdamStepProps
} from './kernels/gpu-adam-step';
export {
  GPU_ADAM_STEP_PARAMETER_LENGTH,
  getGPUAdamStepParameterValues
} from './kernels/adam-step-parameters';
export type {GPUAdamStepSettings} from './kernels/adam-step-parameters';
export {
  GPUFittingMinibatchOrder,
  getGPUFittingMinibatchOrderParameterValues
} from './kernels/gpu-fitting-minibatch-order';
export type {
  GPUFittingMinibatchOrderOutput,
  GPUFittingMinibatchOrderProps
} from './kernels/gpu-fitting-minibatch-order';
export {
  GPUFittingCoordinateEncoder,
  GPU_FITTING_MAXIMUM_COORDINATE_DIMENSIONS,
  GPU_FITTING_MAXIMUM_FOURIER_PHASE,
  GPU_FITTING_MAXIMUM_FREQUENCY_COUNT,
  GPU_FITTING_MAXIMUM_HARMONIC_DEGREE
} from './kernels/gpu-fitting-coordinate-encoder';
export type {
  GPUFittingCoordinateEncoderOutput,
  GPUFittingCoordinateEncoderProps
} from './kernels/gpu-fitting-coordinate-encoder';
export {
  GPU_FITTING_MAXIMUM_BINDING_BYTES,
  GPU_FITTING_MAXIMUM_PARAMETER_COUNT,
  GPU_FITTING_MAXIMUM_ROW_COUNT,
  GPU_FITTING_MAXIMUM_WORK
} from './kernels/fitting-utils';
export {
  DENSE_NETWORK_LAYER_WGSL,
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPUDenseNetwork,
  initializeGPUDenseNetworkParameters
} from './dense-network/index';
export type {
  GPUDenseNetworkControlSettings,
  GPUDenseNetworkLayer,
  GPUDenseNetworkLayout,
  GPUDenseNetworkOutput,
  GPUDenseNetworkProps
} from './dense-network/index';

export {
  CPUEnsembleCMAESBatchOperation,
  GPUEnsembleCMAES,
  GPUEnsembleCMAESBatch,
  GPUEnsembleCMAESBatchOperation,
  computeEnsembleCMAESBatchOnCPU,
  computeEnsembleCMAESOnCPU
} from './cma-es/index';
export type {
  CPUEnsembleCMAESBatchModel,
  CPUEnsembleCMAESModel,
  CPUEnsembleCMAESModelContext,
  EnsembleCMAESBatchOperationProps,
  GPUEnsembleCMAESBatchBuffers,
  GPUEnsembleCMAESBatchProps,
  GPUEnsembleCMAESModel,
  GPUEnsembleCMAESModelContext,
  GPUEnsembleCMAESOptions,
  GPUEnsembleCMAESOutput,
  GPUEnsembleCMAESProps,
  GPUEnsembleCMAESStatus
} from './cma-es/index';

export {
  CPUPoseLeastSquaresOperation,
  GPUPoseLeastSquares,
  GPUPoseLeastSquaresOperation,
  POSE_LEAST_SQUARES_FLAGS,
  POSE_LEAST_SQUARES_MAXIMUM_BATCH_COUNT,
  POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS,
  computePoseLeastSquaresOnCPU,
  getGPUPoseLeastSquaresParameterValues
} from './kernels/pose-least-squares/index';
export type {
  CPUPoseLeastSquaresInput,
  CPUPoseLeastSquaresResult,
  GPUPoseLeastSquaresOutput,
  GPUPoseLeastSquaresProps,
  PoseLeastSquaresOperationProps,
  PoseLeastSquaresParameters,
  PoseLeastSquaresShape
} from './kernels/pose-least-squares/index';

export {
  BYTE_PAIR_TOKENIZER_LIMITS,
  BytePairTokenizer,
  GPUNeuralActivation,
  GPUNeuralConvolution,
  GPUNeuralDecodeAttention,
  GPUNeuralDeformableConvolution,
  GPUNeuralDepthwiseConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralKernelSet,
  GPUNeuralKeyValueCache,
  GPUNeuralMatMul,
  GPUNeuralMatVec,
  GPUNeuralRMSNorm,
  GPUNeuralResidualLayerNorm,
  GPUNeuralRotaryEmbedding,
  GPUNeuralSwiGLU,
  GPUNeuralTokenSampling,
  buildFlorence2Prompt,
  buildSmolVLMPrompt,
  getFlorence2BaseAddedTokens,
  getGPUNeuralAttentionParameterValues,
  getGPUNeuralLayerNormParameterValues,
  getGPUNeuralRMSNormParameterValues,
  getGPUNeuralRotaryParameterValues,
  getGPUNeuralTokenSamplingParameterValues,
  getNeuralConvolutionOutputShape,
  getNeuralSafetensorsFloat32,
  getNeuralSafetensorsQuantizedWeight,
  packNeuralQuantizedWeights,
  parseFlorence2Locations,
  parseNeuralSafetensors
} from './neural-kernels/index';
export type {
  BytePairAddedToken,
  BytePairDecodeOptions,
  BytePairEncodeOptions,
  BytePairEncodeResult,
  Florence2LocationResult,
  Florence2PixelBox,
  Florence2PixelPoint,
  Florence2Task,
  GPUNeuralActivationKind,
  GPUNeuralActivationProps,
  GPUNeuralAttentionMask,
  GPUNeuralConvolutionProps,
  GPUNeuralDecodeAttentionProps,
  GPUNeuralDeformableConvolutionProps,
  GPUNeuralDepthwiseConvolutionProps,
  GPUNeuralFlashAttentionProps,
  GPUNeuralKernelOutput,
  GPUNeuralKernelSetProps,
  GPUNeuralKeyValueCacheOutput,
  GPUNeuralKeyValueCacheProps,
  GPUNeuralKeyValueCacheState,
  GPUNeuralMatMulProps,
  GPUNeuralMatVecProps,
  GPUNeuralRMSNormProps,
  GPUNeuralResidualLayerNormOutput,
  GPUNeuralResidualLayerNormProps,
  GPUNeuralRotaryEmbeddingProps,
  GPUNeuralRotaryTable,
  GPUNeuralSwiGLUProps,
  GPUNeuralTokenSamplingOutput,
  GPUNeuralTokenSamplingParameters,
  GPUNeuralTokenSamplingProps,
  GPUNeuralWeights,
  NeuralConvolutionShape,
  NeuralQuantizedWeightLayout,
  NeuralSafetensors,
  NeuralSafetensorsDtype,
  NeuralSafetensorsTensor,
  SmolVLMChatMessage,
  SmolVLMChatPart,
  SmolVLMPromptOptions
} from './neural-kernels/index';

export {
  COUNTER_RANDOM_STREAM_WGSL,
  GPUCounterRandomStream,
  MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT,
  MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE,
  getCounterRandomSample,
  getGPUCounterRandomStreamParameterValues
} from './counter-random-stream/index';
export type {
  CounterRandomKey,
  CounterRandomSample,
  GPUCounterRandomStreamOutput,
  GPUCounterRandomStreamProps
} from './counter-random-stream/index';

export {
  GPUDirtyRegionInvalidation,
  GPU_DIRTY_REGION_TILE_SIZE,
  getGPUDirtyRegionInvalidationParameterValues
} from './dirty-region/index';
export type {
  GPUDirtyRasterBinding,
  GPUDirtyRasterStage,
  GPUDirtyRegionInvalidationOutput,
  GPUDirtyRegionInvalidationProps,
  GPUDirtyRegionStageOutput
} from './dirty-region/index';

export {
  getGPUMultilevelMonteCarloParameterValues,
  GPUMultilevelMonteCarlo,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT
} from './multilevel-monte-carlo/index';
export type {
  GPUMultilevelMonteCarloMethod,
  GPUMultilevelMonteCarloOutput,
  GPUMultilevelMonteCarloParameterOptions,
  GPUMultilevelMonteCarloProps
} from './multilevel-monte-carlo/index';

export {
  GPUEnsembleKalmanFilter,
  getGPUEnsembleKalmanFilterParameterValues,
  MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS,
  MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT
} from './ensemble-kalman/index';
export type {
  GPUEnsembleKalmanFilterMethod,
  GPUEnsembleKalmanFilterObservations,
  GPUEnsembleKalmanFilterOutput,
  GPUEnsembleKalmanFilterParameters,
  GPUEnsembleKalmanFilterProps,
  GPUEnsembleKalmanFilterStatus
} from './ensemble-kalman/index';

export {
  GPUParticleFilterLocalization,
  getGPUParticleFilterLocalizationParameterValues,
  getGPUParticleFilterLocalizationRandomKeyValues,
  getGPUParticleFilterLocalizationRangeValues,
  MAXIMUM_PARTICLE_LOCALIZATION_COUNT,
  MAXIMUM_PARTICLE_LOCALIZATION_GRID_CELL_COUNT,
  MAXIMUM_PARTICLE_LOCALIZATION_LENGTH,
  MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION
} from './ensemble-kalman/index';
export type {
  GPUParticleFilterLocalizationObservation,
  GPUParticleFilterLocalizationOutput,
  GPUParticleFilterLocalizationParameters,
  GPUParticleFilterLocalizationProps,
  GPUParticleFilterLocalizationRandomKey,
  GPUParticleFilterLocalizationRange,
  GPUParticleFilterLocalizationStatus
} from './ensemble-kalman/index';

export {
  getGPUAdaptiveTimeStepParameterValues,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  GPUAdaptiveTimeStep
} from './adaptive-time-step/index';
export type {
  GPUAdaptiveTimeStepOutput,
  GPUAdaptiveTimeStepProps,
  GPUAdaptiveTimeStepSettings,
  GPUAdaptiveTimeStepStatus
} from './adaptive-time-step/index';

export {
  createGPUActiveSetIterations,
  GPUActiveSet,
  GPUActiveSetPropagation,
  MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS,
  MAXIMUM_ACTIVE_SET_ROW_COUNT,
  UNREACHED_ACTIVE_SET_ITERATION
} from './active-set/index';
export type {
  GPUActiveSetDispatch,
  GPUActiveSetDispatchMode,
  GPUActiveSetIterationOutput,
  GPUActiveSetIterationsProps,
  GPUActiveSetIterationStatus,
  GPUActiveSetOutput,
  GPUActiveSetPropagationDispatchMode,
  GPUActiveSetPropagationOutput,
  GPUActiveSetPropagationProps,
  GPUActiveSetPropagationStatus,
  GPUActiveSetProps
} from './active-set/index';

export {GPUScenarioEnsemble, SCENARIO_ENSEMBLE_RANDOM_WGSL} from './scenario-ensemble/index';
export type {
  GPUScenarioEnsembleBatch,
  GPUScenarioEnsembleFold,
  GPUScenarioEnsembleLayout,
  GPUScenarioEnsembleModel,
  GPUScenarioEnsembleModelContext,
  GPUScenarioEnsembleOutput,
  GPUScenarioEnsembleProps,
  GPUScenarioEnsembleSummary
} from './scenario-ensemble/index';
export {
  CERTIFIED_DECISION_UNCERTAIN,
  CERTIFIED_DECISION_WGSL,
  getCertifiedIncircleDecisionOnCPU,
  getCertifiedOrientationDecisionOnCPU,
  getCertifiedThresholdDecisionOnCPU,
  getGPUCertifiedDecisionParameterValues,
  GPUCertifiedDecision,
  MAXIMUM_CERTIFIED_DECISION_ROW_COUNT,
  recheckCertifiedDecisionsOnCPU
} from './certified-decision/index';
export type {
  CertifiedDecision,
  CertifiedDecisionRecheckResult,
  GPUCertifiedDecisionKind,
  GPUCertifiedDecisionOutput,
  GPUCertifiedDecisionProps
} from './certified-decision/index';

export {resolveGPURasterContext} from './contracts/raster-grid';
export type {
  RasterGridAffine,
  GPURasterContextOptions,
  GPUResolvedRasterContext,
  GPURasterCellSizeMode
} from './contracts/raster-grid';
export {validateGPURepresentationDescriptor} from './representation-contract/index';
export {
  GPURepresentationHandoff,
  validateGPURepresentationFrameCompatibility
} from './representation-contract/index';
export type {
  GPURepresentationDescriptor,
  GPURepresentationEmpty,
  GPURepresentationField,
  GPURepresentationFrame,
  GPURepresentationVolumeGrid
} from './representation-contract/index';
export {GPUIndexedMesh} from './representation-contract/index';
export type {
  GPUIndexedMeshDescriptor,
  GPUIndexedMeshLiveViews,
  GPUIndexedMeshPort,
  GPUIndexedMeshStatus,
  GPUIndexedMeshStatusValues
} from './representation-contract/index';
export {
  ANALYSIS_DEFAULT_BUFFER_SIZE,
  ANALYSIS_DEFAULT_COMPUTE_INVOCATIONS_PER_WORKGROUP,
  ANALYSIS_DEFAULT_COMPUTE_WORKGROUP_STORAGE_SIZE,
  ANALYSIS_DEFAULT_STORAGE_BUFFERS_PER_SHADER_STAGE,
  ANALYSIS_DEFAULT_STORAGE_BUFFER_BINDING_SIZE,
  ANALYSIS_TARGET_STORAGE_BUFFERS_PER_SHADER_STAGE,
  getAnalysisMaximumRowCount,
  getAnalysisRequiredLimits
} from './graph-support/device-limits';
export type {
  AnalysisDeviceLimits,
  AnalysisRequiredLimitsOptions
} from './graph-support/device-limits';
export {createGraphChunkGather} from './kernels/graph-chunk-gather';
export {
  GRAPH_CHUNK_MAXIMUM_ROW_COUNT,
  GRAPH_CHUNK_PARAMETER_WORD_COUNT,
  createGraphChunkDispatchParameters,
  planGraphChunkDispatch,
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges,
  validateGraphChunkDispatchBindings
} from './kernels/graph-chunk-dispatch';
export type {
  GraphChunkDispatch,
  GraphChunkDispatchPlan,
  GraphChunkDispatchViews
} from './kernels/graph-chunk-dispatch';
export {
  GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET,
  GRAPH_CHUNK_GROUP_MAXIMUM_STORAGE_BINDING_COUNT,
  GRAPH_CHUNK_GROUP_PARAMETER_WORD_COUNT,
  createGraphChunkGroupKernelNode,
  planGraphChunkGroups,
  sliceGraphChunkGroupView,
  validateGraphChunkGroupKernelSupport
} from './kernels/graph-chunk-groups';
export type {
  GraphChunkGroupField,
  GraphChunkGroupKernelProps
} from './kernels/graph-chunk-groups';

export type {
  GPUAnalysisPackage,
  GPUAnalysisOperatorIdentity,
  GPUAnalysisRoute,
  GPUAnalysisExecutionPlanner
} from './contracts/analysis-execution-planning';

export {declarePreparedAnalysisStages} from './graph-support/prepared-recipe';

export {
  PerceptionScheduler,
  PerceptionGraphRunner,
  PERCEPTION_SCHEDULER_MAXIMUM_RESOLUTIONS,
  PERCEPTION_SCHEDULER_MAXIMUM_STAGES
} from './perception-scheduler/index';
export type {
  PerceptionCachedOutput,
  PerceptionClockStatus,
  PerceptionFrame,
  PerceptionFrameResult,
  PerceptionGraphCompletion,
  PerceptionGraphFrameResult,
  PerceptionGraphRunnerProps,
  PerceptionGraphStage,
  PerceptionResolution,
  PerceptionSchedulerProps,
  PerceptionStage,
  PerceptionStageDependency,
  PerceptionStageRun,
  PerceptionStageStatus,
  PerceptionStageSubmission,
  PerceptionTiming,
  PerceptionTimestampMicroseconds
} from './perception-scheduler/index';
export {CPUAnalysisOperation} from './operations/cpu-analysis-operation';
export {getCoreDefaultBuffer} from './graph-support/buffer-identity';
export {analysisViewsOverlap, createAnalysisScratchVector} from './kernels/gpu-contributor-utils';
export {
  planAnalysisDispatch,
  getAnalysisIndexWGSL,
  type AnalysisDispatch
} from './kernels/analysis-dispatch';
export {ANALYSIS_GRID_COORDINATE_WGSL} from './kernels/analysis-grid';
export type {AnalysisGroupAggregationOperation} from './kernels/analysis-port-types';
export {createSortedEdgeOffsets} from './kernels/sorted-edge-offsets';
