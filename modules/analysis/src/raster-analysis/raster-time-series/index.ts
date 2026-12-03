// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  GPU_RASTER_SECONDS_PER_YEAR,
  getGPURasterCentredFractionalYears,
  getGPURasterTicksPerYear
} from './raster-irregular-date-axis';
export type {GPURasterIrregularDateAxis} from './raster-irregular-date-axis';
export type {GPURasterDateSlots} from './raster-date-slots';
export {
  DEFAULT_MAXIMUM_RASTER_STREAM_SLICE_COUNT,
  GPURasterStreamingAccumulator,
  GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH,
  MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT,
  MAXIMUM_RASTER_STREAM_OBSERVATION_COUNT,
  MAXIMUM_RASTER_STREAM_SLOT_COUNT,
  createGPURasterStreamingAccumulatorEncodingPlan,
  decodeGPURasterStreamingAccumulatorStatus,
  getGPURasterFixedPointUnitExponent,
  getGPURasterFixedPointValues,
  getGPURasterStreamingAccumulatorParameterValues
} from './gpu-raster-streaming-accumulator';
export type {
  GPURasterStreamFrameSettings,
  GPURasterStreamingAccumulatorEncodingPlan,
  GPURasterStreamingAccumulatorProps,
  GPURasterStreamingAccumulatorSettings,
  GPURasterStreamingState
} from './gpu-raster-streaming-accumulator';
export {
  GPURasterRollingMean,
  GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH,
  MAXIMUM_ROLLING_WINDOW_LENGTH,
  getGPURasterRollingMeanDateParameterValues
} from './gpu-raster-rolling-mean';
export type {GPURasterRollingMeanProps} from './gpu-raster-rolling-mean';
export {
  GPURasterWhittakerSmoother,
  GPU_RASTER_WHITTAKER_SMOOTHER_PARAMETER_LENGTH,
  MAXIMUM_WHITTAKER_REWEIGHT_PASS_COUNT,
  MAXIMUM_WHITTAKER_SLICE_COUNT,
  MAXIMUM_WHITTAKER_SMOOTHING_PARAMETER,
  getGPURasterWhittakerSmootherParameterValues
} from './gpu-raster-whittaker-smoother';
export type {
  GPURasterWhittakerReweightFunction,
  GPURasterWhittakerSmootherProps,
  GPURasterWhittakerSmootherSettings
} from './gpu-raster-whittaker-smoother';
export {
  GPURasterHANTS,
  GPU_RASTER_HANTS_PARAMETER_LENGTH,
  MAXIMUM_HANTS_REJECTION_PASS_COUNT,
  MAXIMUM_HANTS_SLICE_COUNT,
  getGPURasterHANTSParameterValues
} from './gpu-raster-hants';
export type {
  GPURasterHANTSProps,
  GPURasterHANTSSettings
} from './gpu-raster-hants';
export {
  GPURasterTemporalResample,
  GPU_RASTER_TEMPORAL_RESAMPLE_PARAMETER_LENGTH,
  MAXIMUM_RESAMPLE_GRID_COUNT,
  MAXIMUM_RESAMPLE_SLICE_COUNT,
  getGPURasterTemporalResampleParameterValues
} from './gpu-raster-temporal-resample';
export type {
  GPURasterTemporalResampleProps,
  GPURasterTemporalResampleSettings
} from './gpu-raster-temporal-resample';
export {
  GPURasterStandardizedIndexCalibration,
  GPU_RASTER_STANDARDIZED_CALIBRATION_PARAMETER_LENGTH,
  createGPURasterStandardizedIndexCalibrationEncodingPlan,
  getGPURasterStandardizedIndexCalibrationParameterValues,
  resolveGPURasterStandardizedIndexZeroAtom
} from './gpu-raster-standardized-index-calibration';
export type {
  GPURasterStandardizedIndexCalibrationEncodingPlan,
  GPURasterStandardizedIndexCalibrationProps,
  GPURasterStandardizedIndexCalibrationSettings,
  GPURasterStandardizedIndexDistribution
} from './gpu-raster-standardized-index-calibration';
export {
  GPURasterStandardizedIndex,
  GPU_RASTER_STANDARDIZED_INDEX_LIMIT,
  GPU_RASTER_STANDARDIZED_INDEX_PARAMETER_LENGTH,
  MAXIMUM_STANDARDIZED_INDEX_CHUNK_SLICE_COUNT,
  decodeGPURasterStandardizedIndexStatus,
  getGPURasterStandardizedIndexParameterValues
} from './gpu-raster-standardized-index';
export type {
  GPURasterStandardizedIndexOutput,
  GPURasterStandardizedIndexProps
} from './gpu-raster-standardized-index';
export {
  GPURasterClimateRunAccumulator,
  GPU_RASTER_CLIMATE_RUN_ACCUMULATOR_PARAMETER_LENGTH,
  createGPURasterClimateRunAccumulatorEncodingPlan,
  getGPURasterClimateRunAccumulatorParameterValues
} from './gpu-raster-climate-run-accumulator';
export type {
  GPURasterClimateCondition,
  GPURasterClimateRunAccumulatorEncodingPlan,
  GPURasterClimateRunAccumulatorProps,
  GPURasterClimateRunAccumulatorSettings
} from './gpu-raster-climate-run-accumulator';
export {GPURasterClimateAnomaly} from './gpu-raster-climate-anomaly';
export type {GPURasterClimateAnomalyProps} from './gpu-raster-climate-anomaly';
export {
  GPURasterMedoidComposite,
  GPU_RASTER_MEDOID_NO_SLICE,
  MAXIMUM_MEDOID_COMPOSITE_BAND_COUNT,
  MAXIMUM_MEDOID_COMPOSITE_SLICE_COUNT,
  prepareRasterStackInput
} from './gpu-raster-medoid-composite';
export type {
  GPURasterMedoidCompositeProps,
  PrepareRasterStackInputProps,
  PreparedRasterStackInput,
  RasterStackSourceLayout
} from './gpu-raster-medoid-composite';
export {
  GPURasterGeometricMedianComposite,
  GPU_RASTER_GEOMETRIC_MEDIAN_COMPOSITE_PARAMETER_LENGTH,
  MAXIMUM_GEOMETRIC_MEDIAN_BAND_COUNT,
  MAXIMUM_GEOMETRIC_MEDIAN_ITERATION_COUNT,
  MAXIMUM_GEOMETRIC_MEDIAN_SLICE_COUNT,
  getGPURasterGeometricMedianCompositeParameterValues
} from './gpu-raster-geometric-median-composite';
export type {
  GPURasterGeometricMedianCompositeProps,
  GPURasterGeometricMedianCompositeSettings
} from './gpu-raster-geometric-median-composite';
export {getGPURasterGeometricMedianCompositeOutputLayout} from './raster-geometric-median-output-layout';
export type {
  GPURasterGeometricMedianCompositeOutputLayoutOptions,
  GPURasterGeometricMedianCompositeOutputLayout
} from './raster-geometric-median-output-layout';
export {
  GPURasterBestAvailablePixel,
  GPU_RASTER_BEST_AVAILABLE_PIXEL_NO_SLICE,
  GPU_RASTER_BEST_AVAILABLE_PIXEL_PARAMETER_LENGTH,
  MAXIMUM_BEST_AVAILABLE_PIXEL_BAND_COUNT,
  MAXIMUM_BEST_AVAILABLE_PIXEL_SLICE_COUNT,
  getGPURasterBestAvailablePixelParameterValues
} from './gpu-raster-best-available-pixel';
export type {
  GPURasterBestAvailablePixelProps,
  GPURasterBestAvailablePixelSettings
} from './gpu-raster-best-available-pixel';
export {
  GPURasterPhenologyMetrics,
  GPU_RASTER_PHENOLOGY_FLAG,
  GPU_RASTER_PHENOLOGY_METRIC,
  GPU_RASTER_PHENOLOGY_METRICS_PARAMETER_LENGTH,
  GPU_RASTER_PHENOLOGY_METRIC_COUNT,
  MAXIMUM_PHENOLOGY_SEASON_COUNT,
  MAXIMUM_PHENOLOGY_SLICE_COUNT,
  getGPURasterPhenologyMetricsParameterValues
} from './gpu-raster-phenology-metrics';
export type {
  GPURasterPhenologyMetricsProps,
  GPURasterPhenologyMetricsSettings
} from './gpu-raster-phenology-metrics';
export {
  GPURasterHarmonicRegression,
  GPU_RASTER_HARMONIC_REGRESSION_PARAMETER_LENGTH,
  MAXIMUM_HARMONIC_REGRESSION_SLICE_COUNT,
  MAXIMUM_STORAGE_HARMONIC_REGRESSION_SLICE_COUNT,
  getGPURasterHarmonicRegressionParameterValues
} from './gpu-raster-harmonic-regression';
export type {
  GPURasterHarmonicRegressionProps,
  GPURasterHarmonicRegressionSettings
} from './gpu-raster-harmonic-regression';
export {
  GPURasterCOLDMonitor,
  GPU_RASTER_COLD_MONITOR_BASE_PARAMETER_LENGTH,
  GPU_RASTER_COLD_MONITOR_COEFFICIENT_COLUMN_COUNT,
  GPU_RASTER_COLD_MONITOR_NO_BREAK,
  GPU_RASTER_COLD_MONITOR_SEGMENT_WORD_COUNT,
  MAXIMUM_COLD_MONITOR_BAND_COUNT,
  MAXIMUM_COLD_MONITOR_CONSECUTIVE_COUNT,
  MAXIMUM_COLD_MONITOR_SEGMENT_COUNT,
  MAXIMUM_COLD_MONITOR_SLICE_COUNT,
  getGPURasterCOLDMonitorParameterValues
} from './gpu-raster-cold-monitor';
export type {
  GPURasterCOLDMonitorProps,
  GPURasterCOLDMonitorSettings
} from './gpu-raster-cold-monitor';
export {
  GPURasterBFASTMonitor,
  GPU_RASTER_BFAST_MONITOR_NO_BREAK,
  GPU_RASTER_BFAST_MONITOR_PARAMETER_LENGTH,
  MAXIMUM_BFAST_MONITOR_SLICE_COUNT,
  getGPURasterBFASTMonitorParameterValues
} from './gpu-raster-bfast-monitor';
export type {
  GPURasterBFASTMonitorProps,
  GPURasterBFASTMonitorSettings
} from './gpu-raster-bfast-monitor';
export {
  GPURasterSnapshotCovariance,
  GPU_RASTER_SNAPSHOT_COVARIANCE_PARAMETER_LENGTH,
  MAXIMUM_RASTER_SNAPSHOT_COVARIANCE_VALUE_MAGNITUDE,
  MAXIMUM_SNAPSHOT_COVARIANCE_SLICE_COUNT,
  getGPURasterSnapshotCovarianceParameterValues
} from './gpu-raster-snapshot-covariance';
export type {
  GPURasterSnapshotCovarianceProps,
  GPURasterSnapshotCovarianceSettings
} from './gpu-raster-snapshot-covariance';
export {
  getGPURasterSnapshotCovarianceMatrix,
  getGPURasterSnapshotEOFDecomposition
} from './raster-snapshot-eof-decomposition';
export type {GPURasterSnapshotEOFDecomposition} from './raster-snapshot-eof-decomposition';
export {
  GPURasterEOFProjection,
  MAXIMUM_EOF_PROJECTION_MODE_COUNT
} from './gpu-raster-eof-projection';
export type {GPURasterEOFProjectionProps} from './gpu-raster-eof-projection';
export {
  GPURasterLaggedCorrelation,
  GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH,
  MAXIMUM_LAGGED_CORRELATION_LAG_COUNT,
  MAXIMUM_LAGGED_CORRELATION_SLICE_COUNT,
  getGPURasterLaggedCorrelationDateLagValues,
  getGPURasterLaggedCorrelationParameterValues
} from './gpu-raster-lagged-correlation';
export type {
  GPURasterLaggedCorrelationProps,
  GPURasterLaggedCorrelationSettings
} from './gpu-raster-lagged-correlation';

// GPUGraph operation forms and CPU twins (dev-docs/contributor-contract.md, section 14).
export {
  computeRasterGeometricMedianCompositeOnCPU,
  CPURasterGeometricMedianCompositeOperation
} from './cpu-raster-geometric-median-composite-operation';
export type {
  CPURasterGeometricMedianCompositeOptions,
  CPURasterGeometricMedianCompositeResult
} from './cpu-raster-geometric-median-composite-operation';
export {
  computeRasterMedoidCompositeOnCPU,
  CPURasterMedoidCompositeOperation
} from './cpu-raster-medoid-composite-operation';
export type {CPURasterMedoidCompositeResult} from './cpu-raster-medoid-composite-operation';
export type {CPUCompositeDimensions} from './cpu-composite-observations';
export {GPURasterGeometricMedianCompositeOperation} from './gpu-raster-geometric-median-composite-operation';
export type {RasterGeometricMedianCompositeOperationProps} from './gpu-raster-geometric-median-composite-operation';
export {GPURasterMedoidCompositeOperation} from './gpu-raster-medoid-composite-operation';
export type {RasterMedoidCompositeOperationProps} from './gpu-raster-medoid-composite-operation';
