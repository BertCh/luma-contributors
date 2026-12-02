// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export * from './analysis/index';
export * from './aggregation/index';
export {
  buildKeplerClusterIndex,
  computeKeplerClusterAppearance,
  computeKeplerClusterSummaryAppearance,
  listKeplerClusterMembers,
  queryKeplerClusterRanges,
  queryKeplerClusters
} from './cluster/kepler-cluster';
export type {
  KeplerCluster,
  KeplerClusterAppearance,
  KeplerClusterAppearanceSettings,
  KeplerClusterIndex,
  KeplerClusterRanges,
  KeplerClusterSettings,
  KeplerClusterSource,
  KeplerClusterSummary,
  KeplerClusterView
} from './cluster/kepler-cluster';
export {
  createKeplerClusterMessageEngine,
  createKeplerInlineClusterEngine,
  getKeplerClusterResponseTransferables,
  handleKeplerClusterMessage
} from './cluster/kepler-cluster-engine';
export type {
  KeplerClusterEngine,
  KeplerClusterRequest,
  KeplerClusterResponse,
  KeplerClusterWorkerState
} from './cluster/kepler-cluster-engine';
export {KEPLER_CLUSTER_BUDGET_MESSAGE} from './cluster/kepler-compact-cluster';
export * from './execution/index';
export * from './recipes/index';
export {
  KeplerAllocationError,
  KeplerDatasetRegistry,
  isKeplerAllocationError
} from './runtime/dataset-registry';
export type {
  KeplerDatasetAccessOptions,
  KeplerDatasetBatch,
  KeplerDatasetDescriptor,
  KeplerDatasetLease,
  KeplerDatasetPopulation,
  KeplerDatasetRequest,
  KeplerDatasetResource,
  KeplerDatasetSnapshot,
  KeplerDatasetSource,
  KeplerMemoryCategory,
  KeplerMemoryKind,
  KeplerMemoryReservation,
  KeplerMemoryReserver,
  KeplerRecoverySource,
  KeplerResourceCleanupError,
  KeplerSourceRow
} from './runtime/dataset-registry';
export {GPUResidentExplorer} from './exploration/gpu-resident-explorer';
export type {
  GPUResidentColumns,
  GPUResidentDimension,
  GPUResidentDomain,
  GPUResidentExplorerProps,
  GPUResidentHistogram,
  GPUResidentPage,
  GPUResidentScalarFormat,
  GPUResidentSummary
} from './exploration/gpu-resident-explorer';
export {
  GPUKeplerTableInspector,
  validateTablePageRequest
} from './exploration/gpu-table-inspector';
export type {
  KeplerTableDerivedSnapshot,
  KeplerTablePage,
  KeplerTablePageRequest
} from './exploration/gpu-table-inspector';
export {
  DEFAULT_GPU_COLUMN_STATISTICS_BINS,
  MAXIMUM_GPU_COLUMN_STATISTICS_ROWS,
  MAXIMUM_GPU_COLUMN_STATISTICS_STRIDED_ROWS,
  getGPUColumnStatisticsByteLength,
  planGPUColumnStatistics,
  readGPUColumnStatistics
} from './exploration/gpu-column-statistics';
export type {
  GPUColumnStatistics,
  GPUColumnStatisticsRoute
} from './exploration/gpu-column-statistics';
export * from './selection/index';
export {
  GPUKeplerScalarSelection,
  type GPUKeplerScalarFilter,
  type GPUKeplerScalarSelectionProps,
  type GPUKeplerScalarControl,
  type GPUKeplerScalarRevision
} from './selection/gpu-scalar-selection';
export {
  GPUKeplerSelectionScopes,
  type GPUKeplerBrushTargets,
  type GPUKeplerSelectionScopesProps,
  type GPUKeplerSelectionScopesStatus
} from './selection/gpu-selection-scopes';
export {
  planKeplerConsumerFilterIds,
  type KeplerConsumerSelectionScope,
  planKeplerSelectionScopes,
  type KeplerSelectionGeometry,
  type KeplerSelectionLayer,
  type KeplerScalarMaskFilter,
  type KeplerPolygonMaskFilter,
  type KeplerSelectionScopePlan
} from './selection/selection-scope-plan';
export {
  KeplerComputeSession,
  KeplerSessionExplorer,
  getPreparedArrowUploadByteLength,
  getRetainedArrowArrayBufferBytes
} from './session/compute-session';
export type {
  KeplerAdoptedArrowDatasetOptions,
  KeplerArrowDataset,
  KeplerArrowDatasetOptions,
  KeplerSessionExplorerOptions
} from './session/compute-session';
export {MeteredCommandGraph} from './session/metered-command-graph';
export {
  DEFAULT_KEPLER_RESIDENT_PAGE_ROWS,
  KeplerResidentRows,
  estimateKeplerResidentRowCacheByteLength,
  makeResidentAnalytics,
  makeResidentPreparedTable
} from './session/resident-dataset';
export type {
  KeplerResidentColumnSchema,
  KeplerResidentDatasetOptions,
  KeplerResidentFormat
} from './session/resident-dataset';
export {materializeKeplerSelection} from './session/selection-export';
export type {
  KeplerSelectionExport,
  KeplerSelectionExportOptions
} from './session/selection-export';
export {
  KeplerArrowStreamPublisher,
  KeplerStreamBackpressureError
} from './session/arrow-stream-publisher';
export type {
  KeplerArrowStreamOptions,
  KeplerArrowStreamState
} from './session/arrow-stream-publisher';
export * from './styles/index';

export {
  planKeplerTripAnimation,
  type KeplerTripAnimationPlan
} from './analysis/trip-animation';

export {
  KeplerDeviceOutOfMemoryError,
  runWithOutOfMemoryScope
} from './session/device-out-of-memory-scope';

export {classifyRateInvalidCauses} from './analysis/rate-invalid-diagnostics';
export type {
  RateInvalidCause,
  RateInvalidDiagnostics
} from './analysis/rate-invalid-diagnostics';

export * from './profile/index';
export * from './descriptors/index';
export * from './presentation/index';
export * from './curated/index';
export * from './workflows/index';
