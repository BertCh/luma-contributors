// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPUParquetEncodedPageBatchPlan} from '@luma.gl/graph/gpu-parse';
import type {
  GPUMultipartLineGeometryPort,
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/ports';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPURingCountStatusPort,
  GPUStatusScalar,
  GPUVertexCountStatusPort
} from '../../analysis-core/contracts/status';

type GeoParquetStatus = Required<GPUCompletenessStatusPort & GPUInvalidStatusPort> &
  Required<Pick<GPUVertexCountStatusPort, 'vertexCount'>> & {
    /** 1 when a row-group layout failure makes native feature ownership indeterminate. */
    layoutInvalid: GPUStatusScalar;
  };

export type GPUGeoParquetBoundedPointGeometry = {
  kind: 'points';
  /** Read only through the live prefix supplied by output.status.vertexCount. */
  positionCapacity: GraphDataView<'float32x2'>;
  featureOffsets: GraphDataView<'uint32'>;
};

export type GPUGeoParquetScalarAttributeOutput = {
  /** INT32 or FLOAT physical words in original row-group row order. Nulls have zero values. */
  values: GraphDataView<'sint32' | 'float32'>;
  validity: GraphDataView<'uint32'>;
  /** One word. 1 certifies row alignment for this column. 0 indicates an invalid page layout. */
  complete: GPUStatusScalar;
};

type GeoParquetRows = {
  /** Original row group row index, including null and empty geometry rows. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** 1 for a present, accepted geometry (including empty), 0 for null or invalid. */
  validity: GraphDataView<'uint32'>;
  /** Optional scalar columns to publish, keyed by top-level Parquet column name. */
  attributes?: Readonly<Record<string, GPUGeoParquetScalarAttributeOutput>>;
};

type GeoParquetGeometry<Port extends GPUMultipartLineGeometryPort | GPUPolygonGeometryPort> = Omit<
  GPUPackedGeometryPort<Port>,
  'sourceIds'
>;

export type GPUGeoParquetTableOutput = GeoParquetRows &
  (
    | {
        geometry: GPUGeoParquetBoundedPointGeometry;
        status: GeoParquetStatus;
      }
    | {
        geometry: GeoParquetGeometry<GPUMultipartLineGeometryPort>;
        status: GeoParquetStatus & {lineCount: GPUStatusScalar};
      }
    | {
        geometry: GeoParquetGeometry<GPUPolygonGeometryPort>;
        status: GeoParquetStatus &
          Required<Pick<GPURingCountStatusPort, 'ringCount'>> & {polygonCount: GPUStatusScalar};
      }
  );

export type GPUGeoParquetTableProps = {
  /** Prefix for analysis graph nodes and construction diagnostics. */
  id?: string;
  /**
   * Result of luma.gl's planGPUParquetEncodedPageBatch for one framed row group.
   * For direct native input, verify the original schema before construction. Only the root
   * may be optional. LIST nesting must be canonical and X and Y must be required DOUBLE leaves.
   * The native complete certificate assumes this check. Leaf paths and maximum levels alone
   * cannot distinguish a null outer geometry from null children of a required geometry.
   * frameGeoParquetFile performs the schema check for file input.
   */
  pageBatch: GPUParquetEncodedPageBatchPlan;
  /** Whether each native leaf has a Parquet offset index in this row group. Omit for unindexed leaves. */
  nativeOffsetIndex?: Readonly<{x: boolean; y: boolean}>;
  /** Caller-owned immutable upload from createGPUParquetEncodedPageBatchInputBuffer. */
  inputBuffer: Buffer;
  /** JSON string from the GeoParquet file footer's geo metadata key. */
  geo: string;
  /** Geometry column to materialize. Defaults to the metadata's primary column. */
  geometryColumn?: string;
  /** Number of source rows in the row group. */
  rowCount: number;
  /** Caller-owned packed destinations, with featureOffsets of length rowCount + 1. */
  output: GPUGeoParquetTableOutput;
};
