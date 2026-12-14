// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  A5_MAXIMUM_RESOLUTION,
  computeA5PointToCellOnCPU,
  CPUA5PointToCellOperation,
  createA5DGGSJSON,
  createOGCHealpixDGGSJSON,
  getWGS84AuthalicLatitude,
  GPUA5CellAggregation,
  GPUA5CellAggregationOperation,
  GPUA5PointToCell,
  GPUA5PointToCellOperation
} from './a5-cells/index';
export type {
  A5DGGSJSONProps,
  A5PointToCellOptions,
  CPUA5PointToCellOperationProps,
  CPUA5PointToCellOutput,
  DGGSJSONCellReadback,
  DGGSJSONNumericProperty,
  DGGSJSONZoneData,
  GPUA5CellAggregationOperationProps,
  GPUA5CellAggregationOutput,
  GPUA5CellAggregationProps,
  GPUA5PointToCellOperationProps,
  GPUA5PointToCellOutput,
  GPUA5PointToCellProps,
  OGCHealpixDGGSJSONProps
} from './a5-cells/index';

export * from './datum-grid-transform/index';
export {
  materializeGeoArrowGeometryPort,
  materializeGPUGeoArrowGeometryPort,
  prepareGeoArrowGeometryPort,
  resolveGeoArrowCRS,
  uploadGeoArrowGeometryPort
} from './geoarrow-ports/index';
export type {
  GeoArrowGeometryReadback,
  GeoArrowHostGeometryPort,
  GeoArrowPortEncoding,
  GeoArrowPortFrame,
  GeoArrowPortPrecision,
  GeoArrowPortStatus,
  GeoArrowResidentGeometryPort,
  GeoArrowResidentGeometryResult,
  MaterializeGeoArrowGeometryPortOptions,
  MaterializeGPUGeoArrowGeometryPortOptions,
  MaterializedGeoArrowGeometryPort,
  PrepareGeoArrowGeometryPortOptions,
  PreparedGeoArrowGeometryPort,
  UploadedGeoArrowGeometryPort
} from './geoarrow-ports/index';
export {
  createGeoParquetPointGeometryView,
  frameGeoParquetFile,
  GPUGeoParquetTable,
  readGeoParquetGeometryMetadata,
  routeGeoParquetFileUpload,
  scanGeoParquetRowGroups
} from './geoparquet-table/index';
export type {
  GeoParquetScanOptions,
  GeoParquetFileFrame,
  GeoParquetFileOptions,
  GeoParquetFileRowGroup,
  GeoParquetGeometryMetadata,
  GeoParquetPageSource,
  GPUGeoParquetBoundedPointGeometry,
  GPUGeoParquetScalarAttributeOutput,
  GPUGeoParquetTableOutput,
  GPUGeoParquetTableProps
} from './geoparquet-table/index';
export {PartitionedTableScan} from './partitioned-table/index';
export type {
  GPUParquetDatasetChunk,
  PartitionedTableScanFormat,
  PartitionedTableScanOutput,
  PartitionedTableScanProps
} from './partitioned-table/index';
export {MeshArrowIngress, exportGPUIndexedMeshToOBJ} from './mesh-io/index';
export type {
  ExportGPUIndexedMeshToOBJOptions,
  MeshArrowPlacement,
  MeshArrowPrimitive,
  MeshBufferResolver
} from './mesh-io/index';
export type {GPUIndexedMeshPort} from '../analysis-core/representation-contract/index';
export * from './point-buffer/index';
export {TileFeatureMergePlan} from './tile-feature-merge/index';
export type {
  DecodedTileFeature,
  TileFeatureId,
  TileFeatureIdentity,
  TileFeatureMergeGroup,
  TileFeatureMergePlanProps,
  TileFeatureMergeTile,
  TileFeatureSource
} from './tile-feature-merge/index';
export * from './viewport-bounds/index';
export {exportGeoArrowResult, VECTOR_EXPORT_PROVENANCE_METADATA_KEY} from './vector-export/index';
export type {GeoArrowResultExportOptions, VectorExportProvenance} from './vector-export/index';
export {
  CPUAdaptiveS2PredicateOperation,
  CPUS2CoveringMinimizationOperation,
  GPUAdaptiveS2PredicateFilter,
  GPUS2CoveringMinimization,
  GPUS2CoveringMinimizationOperation,
  MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY,
  MAXIMUM_S2_COVERING_MINIMIZATION_CELLS,
  MAXIMUM_S2_PREDICATE_ROWS,
  computeAdaptiveS2PredicatesOnCPU,
  computeS2CoveringMinimizationOnCPU,
  createAdaptiveS2PredicateOperations
} from './s2-adaptive/index';
export type {
  AdaptiveS2PredicateInput,
  AdaptiveS2PredicateKind,
  AdaptiveS2PredicateOperationProps,
  AdaptiveS2PredicateResult,
  AdaptiveS2SignConvention,
  CPUAdaptiveS2PredicateOperationProps,
  CPUS2CoveringMinimizationOperationProps,
  GPUAdaptiveS2PredicateFilterProps,
  GPUS2CoveringMinimizationOperationProps,
  GPUS2CoveringMinimizationOutput,
  GPUS2CoveringMinimizationProps,
  GPUS2CoveringMinimizationStatus,
  S2CoveringMinimizationInput,
  S2CoveringMinimizationOptions,
  S2CoveringMinimizationResult
} from './s2-adaptive/index';
