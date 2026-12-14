// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {LASHeader, LASMesh, LASMetadata} from '@loaders.gl/pointclouds/las';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getPointCloudLocalOrigin,
  makePointCloudLocalPositions
} from '../operations/pointcloud-local-origin';
import {getLASPointCloudColumns, type LASArrowColumns} from './las-point-cloud-columns';
import {
  defineLASPointCloudStorage,
  isFiniteLASTriple,
  resolveLASPointCloudSpatialContext,
  type LASCoordinateTriple,
  type LASPointCloudSpatialContext
} from './las-point-cloud-frame';

/** Native Arrow output from LASColumnLoader, or its packed compatibility mesh. */
export type LASPointCloudSource =
  | {
      readonly data: LASArrowColumns;
      readonly loaderData?: {
        readonly scale?: Readonly<LASHeader['scale']>;
        readonly offset?: Readonly<LASHeader['offset']>;
        readonly metadata?: Partial<
          Pick<LASMetadata, 'wkt' | 'geotiff' | 'globalEncoding' | 'timeOffset'>
        >;
      };
    }
  | LASMesh;

export type LASPointCloudOptions = {
  /** Prefix for validation errors. */
  id?: string;
  /** Required declaration of the source XYZ coordinate system and common linear unit. */
  spatialContext: LASPointCloudSpatialContext;
  /** Binary64 translation. XY must match a declared relative frame; Z defaults to its bounds midpoint. */
  origin?: LASCoordinateTriple;
  /** Index of the first source row, for contiguous batches of the same file. Defaults to zero. */
  sourceRowOffset?: number;
};

/** Translation-only storage frame in the source coordinate units. */
export type LASPointCloudFrame = Readonly<{
  origin: LASCoordinateTriple;
  spatialContext: GPUSpatialContext;
  metersPerUnit: number;
  /** Source CRS text from the LAS header, when present. */
  sourceWKT?: string;
}>;

export type LASPointCloudData = Readonly<{
  positions: Float32Array;
  sourceRows: Uint32Array;
  classifications?: Uint32Array;
  intensity?: Uint32Array;
  returnNumber?: Uint32Array;
  numberOfReturns?: Uint32Array;
  /** Interleaved low word then high word of each original IEEE 754 binary64 GPS time. */
  gpsTime?: Uint32Array;
}>;

const COLUMN_FORMATS = {
  positions: 'float32x3',
  sourceRows: 'uint32',
  classifications: 'uint32',
  intensity: 'uint32',
  returnNumber: 'uint32',
  numberOfReturns: 'uint32',
  gpsTime: 'uint32x2'
} as const satisfies Record<keyof LASPointCloudData, string>;
type ColumnName = keyof typeof COLUMN_FORMATS;
const COLUMN_NAMES = Object.keys(COLUMN_FORMATS) as ColumnName[];

/** Caller-declared packed views of distinct imported STORAGE | COPY_DST buffers. */
export type LASPointCloudViews = Readonly<{
  [Name in keyof LASPointCloudData]: GraphDataView<(typeof COLUMN_FORMATS)[Name]>;
}>;

const LAS_POINT_CLOUD_ID = 'las-point-cloud';
// The last uint32 word is reserved as the shared missing-row sentinel.
const MAXIMUM_SOURCE_ROW = 0xfffffffe;

/**
 * Prepare one contiguous batch of decoded LAS rows for Cartesian point-cloud analysis.
 * Construction snapshots the frame and packs the columns. addToGraph uploads those columns once
 * into caller-declared views. GPU consumers can reuse the views on replay.
 */
export class LASPointCloud {
  readonly id: string;
  readonly pointCount: number;
  readonly frame: LASPointCloudFrame;
  /** Prepared column storage. Treat the arrays as read-only. */
  readonly data: LASPointCloudData;
  /** LAS GPS-time convention fields, carried from the file without interpreting the epoch. */
  readonly gpsTimeEncoding?: Readonly<Pick<LASMetadata, 'globalEncoding' | 'timeOffset'>>;

  constructor(result: LASPointCloudSource, options?: LASPointCloudOptions) {
    const id = options?.id ?? LAS_POINT_CLOUD_ID;
    validateRequirement(
      LAS_POINT_CLOUD_ID,
      typeof id === 'string' && id.length > 0,
      'id must be a nonempty string'
    );
    this.id = id;
    const sourceRowOffset = options?.sourceRowOffset ?? 0;
    validateCapacity(id, 'sourceRowOffset', sourceRowOffset, 0, MAXIMUM_SOURCE_ROW);

    const {loaderData} = result;
    const metadata = loaderData?.metadata;
    const sourceWKT = metadata?.wkt;
    const context = resolveLASPointCloudSpatialContext(
      id,
      options?.spatialContext,
      sourceWKT,
      metadata?.geotiff
    );
    const columns = getLASPointCloudColumns(id, result);
    const pointCount = columns.positions.length / 3;
    validateMaximumCount(id, 'pointCount', pointCount, MAXIMUM_SOURCE_ROW + 1 - sourceRowOffset);
    this.pointCount = pointCount;

    const positions =
      columns.positions instanceof Int32Array
        ? scaleLASPositions(id, columns.positions, loaderData?.scale, loaderData?.offset)
        : columns.positions;
    validateRequirement(id, positions.every(Number.isFinite), 'POSITION must decode to finite XYZ');
    const suppliedOrigin = options?.origin;
    validateRequirement(
      id,
      suppliedOrigin === undefined || isFiniteLASTriple(suppliedOrigin),
      'origin must contain exactly three finite binary64 coordinates'
    );
    const storage = defineLASPointCloudStorage(
      id,
      context,
      suppliedOrigin ?? getPointCloudLocalOrigin(positions),
      suppliedOrigin
    );
    const localPositions = makePointCloudLocalPositions(positions, storage.origin);
    validateRequirement(
      id,
      localPositions.every(Number.isFinite),
      'POSITION relative to origin must be finite in float32'
    );
    this.frame = Object.freeze({...storage, sourceWKT});

    const gpsTime = columns.gpsTime && packGPSWords(id, columns.gpsTime);
    if (gpsTime && metadata?.globalEncoding !== undefined) {
      this.gpsTimeEncoding = Object.freeze({
        globalEncoding: metadata.globalEncoding,
        timeOffset: metadata.timeOffset
      });
    }

    this.data = Object.freeze({
      positions: localPositions,
      sourceRows: Uint32Array.from({length: pointCount}, (_, row) => sourceRowOffset + row),
      classifications: columns.classifications && new Uint32Array(columns.classifications),
      intensity: columns.intensity && new Uint32Array(columns.intensity),
      returnNumber: columns.returnNumber && new Uint32Array(columns.returnNumber),
      numberOfReturns: columns.numberOfReturns && new Uint32Array(columns.numberOfReturns),
      gpsTime
    });
  }

  /** Validate all declared views before uploading. This does not mutate the graph definition. */
  addToGraph<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    destinations: LASPointCloudViews
  ): LASPointCloudViews {
    const {id, pointCount} = this;
    const views = {...destinations};
    const usedBuffers = new Set<Buffer>();
    const writes: {buffer: Buffer; data: Float32Array | Uint32Array; byteOffset: number}[] = [];
    for (const name of COLUMN_NAMES) {
      const data = this.data[name];
      const view = views[name];
      const path = `views.${name}`;
      if (!data) {
        validateRequirement(id, view === undefined, `${path} must be absent for an omitted column`);
        continue;
      }
      validateRequirement(id, view != null, `${path} must be supplied for a decoded column`);
      validateSinglePackedView(view, [COLUMN_FORMATS[name]], `${id} ${path}`, id);
      validateRequirement(
        id,
        view.length === pointCount,
        `${path} row count must equal ${pointCount}`
      );
      const buffer = getGraphViewBufferIdentity(view);
      validateRequirement(id, 'write' in buffer, `${path} must have a caller-owned default buffer`);
      validateRequirement(
        id,
        buffer.device === graph.device && !buffer.destroyed,
        `${path} must be live and belong to the graph device`
      );
      validateRequirement(
        id,
        !usedBuffers.has(buffer),
        `${path} must be distinct from every other column buffer`
      );
      usedBuffers.add(buffer);
      const requiredUsage = Buffer.STORAGE | Buffer.COPY_DST;
      validateRequirement(
        id,
        (buffer.usage & requiredUsage) === requiredUsage,
        `${path} must have STORAGE and COPY_DST usage`
      );
      validateRequirement(
        id,
        view.byteOffset + Math.max(data.byteLength, view.rowByteLength) <= buffer.byteLength,
        `${path} byte range and minimum backing row must fit the caller buffer`
      );
      writes.push({buffer, data, byteOffset: view.byteOffset});
    }
    validateGraphChunkBindingRanges(graph, id, views);
    for (const {buffer, data, byteOffset} of writes) {
      if (data.byteLength) buffer.write(data, byteOffset);
    }
    return Object.freeze(views);
  }
}

function scaleLASPositions(
  id: string,
  rawPositions: Int32Array,
  scale?: LASCoordinateTriple,
  offset?: LASCoordinateTriple
): Float64Array {
  validateRequirement(
    id,
    isFiniteLASTriple(scale) && scale.every(value => value > 0),
    'loaderData.scale must contain exactly three finite positive values for raw POSITION'
  );
  validateRequirement(
    id,
    isFiniteLASTriple(offset),
    'loaderData.offset must contain exactly three finite values for raw POSITION'
  );
  return Float64Array.from(rawPositions, (value, component) => {
    const axis = component % 3;
    return value * scale[axis] + offset[axis];
  });
}

function packGPSWords(id: string, times: Float64Array): Uint32Array {
  const words = new Uint32Array(times.length * 2);
  const scratch = new DataView(new ArrayBuffer(8));
  for (let row = 0; row < times.length; row++) {
    validateRequirement(
      id,
      Number.isFinite(times[row]),
      'GPS_TIME must contain finite binary64 values'
    );
    scratch.setFloat64(0, times[row], true);
    words[row * 2] = scratch.getUint32(0, true);
    words[row * 2 + 1] = scratch.getUint32(4, true);
  }
  return words;
}
