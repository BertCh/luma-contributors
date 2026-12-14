// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {makeArrowFixedSizeListVector, makeGPUVectorFromArrow} from '@luma.gl/graph/arrow';
import type {
  GPUCommandGraph,
  GPUGraphBufferHandle as GraphBufferHandle,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUVector} from '@luma.gl/graph/api';
import {Float32, makeVector, type Vector} from 'apache-arrow';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import type {
  GPUPackedGeometryPort,
  GPUPointGeometryPort,
  GPUMultipartPointGeometryPort,
  GPULineGeometryPort,
  GPUMultipartLineGeometryPort,
  GPUPolygonGeometryPort,
  GPUUint32Rows
} from '../../analysis-core/contracts/ports';
import {
  validateGPUStatusPort,
  type GPUGeneratedGeometryStatusPort
} from '../../analysis-core/contracts/status';
import {
  getGraphViewChunks,
  readPackedBuffer,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_GEOARROW_OFFSET,
  captureGeoArrowStatus,
  getGeoArrowOffsetLevels,
  getGeoArrowOrigin,
  selectGeoArrowPortEncoding,
  validateGeoArrowOffsets,
  type GeoArrowHostGeometryPort,
  type GeoArrowOffsetName,
  type GeoArrowPortEncoding,
  type GeoArrowPortFrame,
  type GeoArrowPortPrecision
} from './geoarrow-port-layout';
import {resolveGeoArrowCRS} from './geoarrow-port-crs';
import {
  materializeGeoArrowGeometryPort,
  type GeoArrowPortStatus,
  type MaterializeGeoArrowGeometryPortOptions,
  type MaterializedGeoArrowGeometryPort
} from './materialize-geoarrow-geometry-port';
import type {PreparedGeoArrowGeometryPort} from './prepare-geoarrow-geometry-port';

const UPLOAD_ID = 'uploadGeoArrowGeometryPort';
const READ_ID = 'materializeGPUGeoArrowGeometryPort';
const READ_IDENTITY = {id: READ_ID, contributor: READ_ID};

export type GeoArrowResidentGeometryPort = GPUPackedGeometryPort<
  | GPUPointGeometryPort
  | GPUMultipartPointGeometryPort
  | GPULineGeometryPort
  | GPUMultipartLineGeometryPort
  | GPUPolygonGeometryPort
>;

export type UploadedGeoArrowGeometryPort = Pick<
  PreparedGeoArrowGeometryPort,
  'encoding' | 'frame' | 'precision' | 'producerStatus'
> & {
  geometry: GeoArrowResidentGeometryPort;
  validity: GraphDataView<'uint32'>;
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Backing buffers also installed as the graph's default imports. */
  buffers: ReadonlyMap<GraphBufferHandle, Buffer>;
  /** Releases the uploads. Destroy graph executions and finish outstanding GPU work first. */
  destroy(): void;
};

/** A geometry result whose optional count and provenance address logical features. */
export type GeoArrowResidentGeometryResult = {
  geometry: GeoArrowResidentGeometryPort;
  encoding?: GeoArrowPortEncoding;
  frame?: GeoArrowPortFrame;
  precision?: GeoArrowPortPrecision;
  status?: Partial<GPUGeneratedGeometryStatusPort>;
  /** Inherited evidence from the Arrow source when the resident geometry is unchanged. */
  producerStatus?: GeoArrowPortStatus;
  validity?: GPUUint32Rows;
  sourceFeatureRows?: GPUUint32Rows;
  sourceFeatureIds?: GPUUint32Rows;
  sourcePartRows?: GPUUint32Rows;
};

export type MaterializeGPUGeoArrowGeometryPortOptions = MaterializeGeoArrowGeometryPortOptions & {
  /** Supplies the actual caller-owned buffer used for each read, including frame overrides. */
  resolveBuffer: (handle: GraphBufferHandle) => Buffer | undefined;
};

/** Uploads prepared host geometry through the published Arrow adapter and imports packed views. */
export function uploadGeoArrowGeometryPort<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  prepared: PreparedGeoArrowGeometryPort,
  id = UPLOAD_ID
): UploadedGeoArrowGeometryPort {
  validateRequirement(UPLOAD_ID, id.length > 0, 'id must be a nonempty graph resource prefix');
  const {geometry, validity, sourceFeatureRows} = prepared;
  const encoding = selectGeoArrowPortEncoding(UPLOAD_ID, geometry, prepared.encoding);
  const frame = structuredClone(prepared.frame);
  const precision = {...prepared.precision};
  const producerStatus = captureGeoArrowStatus(prepared.producerStatus);
  getGeoArrowOrigin(UPLOAD_ID, frame.localOrigin, frame.spatialFrame);
  frame.metadata = resolveGeoArrowCRS(
    UPLOAD_ID,
    frame.metadata ?? {},
    undefined,
    frame.spatialFrame?.crs
  );
  const levels = getGeoArrowOffsetLevels<Uint32Array>(geometry);
  validateRequirement(
    UPLOAD_ID,
    geometry.positions.length % 2 === 0,
    'positions must contain whole XY rows'
  );
  const positionCount = geometry.positions.length / 2;
  const featureCount = levels.length ? levels[0][1].length - 1 : positionCount;
  validateCapacity(UPLOAD_ID, 'featureCount', featureCount, 0, MAXIMUM_GEOARROW_OFFSET);
  let parentCount = featureCount;
  for (let level = 0; level < levels.length; level++) {
    const [name, offsets] = levels[level];
    const childCount = levels[level + 1] ? levels[level + 1][1].length - 1 : positionCount;
    const terminal = validateGeoArrowOffsets(UPLOAD_ID, name, offsets, parentCount, childCount);
    validateRequirement(
      UPLOAD_ID,
      terminal === childCount,
      name + ' terminal must equal its packed child count'
    );
    parentCount = childCount;
  }
  for (const [name, values] of Object.entries({
    validity,
    sourceFeatureRows,
    sourceIds: geometry.sourceIds
  })) {
    validateRequirement(
      UPLOAD_ID,
      values === undefined ? name === 'sourceIds' : values.length === featureCount,
      name + ' length must equal the feature count'
    );
  }
  if (geometry.featureOffsets && !encoding.startsWith('geoarrow.multi')) {
    for (let feature = 0; feature < featureCount; feature++) {
      validateRequirement(
        UPLOAD_ID,
        validity[feature] === 0 ||
          geometry.featureOffsets[feature + 1] - geometry.featureOffsets[feature] <= 1,
        'encoding ' + encoding + ' requires at most one part per valid feature'
      );
    }
  }
  const wordColumns = [
    ...levels,
    ['validity', validity],
    ['sourceFeatureRows', sourceFeatureRows],
    ...(geometry.sourceIds ? [['sourceIds', geometry.sourceIds] as const] : [])
  ] as const;
  const device = graph.device;
  const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
  for (const [name, byteLength] of [
    ['positions', Math.max(geometry.positions.byteLength, 8)] as const,
    ...wordColumns.map(([column, values]) => [column, Math.max(values.byteLength, 4)] as const)
  ]) {
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      byteLength,
      'use a smaller GeoArrow table'
    );
    validateMaximumCount(id, name + ' byteLength', byteLength, device.limits.maxBufferSize);
  }

  const owned: GPUVector[] = [];
  const buffers = new Map<GraphBufferHandle, Buffer>();
  function allocate<Format extends 'float32x2' | 'uint32'>(
    name: string,
    vector: Vector,
    format: Format,
    count: number
  ) {
    const upload = makeGPUVectorFromArrow(device, vector, {
      name,
      format,
      usage,
      preserveDataChunks: false
    });
    owned.push(upload);
    return {name, upload, count};
  }
  function importVector<Format extends 'float32x2' | 'uint32'>(entry: {
    name: string;
    upload: GPUVector<Format>;
    count: number;
  }): GraphDataView<Format> {
    const chunk = entry.upload.data[0];
    const label = id + '-' + entry.name;
    const view = allocateScratchResource(label, resourceId =>
      graph.importGPUData(resourceId, chunk)
    );
    const buffer = chunk.buffer instanceof Buffer ? chunk.buffer : chunk.buffer.buffer;
    buffers.set(view.buffer, buffer);
    return entry.count === view.length
      ? view
      : graph.createDataView(view.buffer, {format: view.format, length: entry.count});
  }
  function destroy(): void {
    for (const upload of owned.splice(0)) upload.destroy();
    buffers.clear();
  }

  try {
    const positionsUpload = allocate(
      'positions',
      makeArrowFixedSizeListVector(
        new Float32(),
        2,
        geometry.positions.length ? geometry.positions : new Float32Array(2)
      ),
      'float32x2',
      geometry.positions.length / 2
    );
    const words = wordColumns.map(([name, values]) =>
      allocate(
        name,
        makeVector(values.length ? values : new Uint32Array(1)),
        'uint32',
        values.length
      )
    );
    const positions = importVector(positionsUpload);
    const views = new Map(words.map(entry => [entry.name, importVector(entry)]));
    const sourceIds = views.get('sourceIds');
    const featureOffsets = views.get('featureOffsets');
    let resident: GeoArrowResidentGeometryPort;
    if (geometry.kind === 'polygons') {
      resident = {
        kind: 'polygons',
        positions,
        sourceIds,
        featureOffsets: featureOffsets!,
        polygonOffsets: views.get('polygonOffsets')!,
        ringOffsets: views.get('ringOffsets')!
      };
    } else if (geometry.kind === 'lines') {
      const linePort = {
        kind: 'lines' as const,
        positions,
        sourceIds,
        lineOffsets: views.get('lineOffsets')!
      };
      resident = featureOffsets ? {...linePort, featureOffsets} : linePort;
    } else {
      const pointPort = {kind: 'points' as const, positions, sourceIds};
      resident = featureOffsets ? {...pointPort, featureOffsets} : pointPort;
    }
    return {
      geometry: resident,
      buffers,
      destroy,
      encoding,
      frame,
      precision,
      ...(Object.keys(producerStatus).length ? {producerStatus} : {}),
      sourceFeatureRows: views.get('sourceFeatureRows')!,
      validity: views.get('validity')!
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Reads a submitted result's named status and successively reads its live offset and vertex prefixes. */
export async function materializeGPUGeoArrowGeometryPort(
  result: GeoArrowResidentGeometryResult,
  options: MaterializeGPUGeoArrowGeometryPortOptions
): Promise<MaterializedGeoArrowGeometryPort> {
  const {geometry, encoding, precision: inputPrecision} = result;
  const {resolveBuffer, ...materializeOptions} = options;
  // Capture the frame before the asynchronous read boundary.
  const sourceFrame = materializeOptions.frame ?? result.frame;
  const frame = sourceFrame && structuredClone(sourceFrame);
  const precision = inputPrecision && {...inputPrecision};
  const levels = getGeoArrowOffsetLevels<GraphDataView<'uint32'>>(geometry);
  const {positions, sourceIds} = geometry;
  const {sourceFeatureRows, sourceFeatureIds, sourcePartRows, validity} = result;
  const statusViews = captureGeoArrowStatus(result.status);
  const producerStatus = captureGeoArrowStatus(result.producerStatus);
  validateGPUStatusPort(READ_ID, statusViews);
  validateSinglePackedView(positions, ['float32x2'], READ_IDENTITY, 'positions');
  for (const [name, view] of levels)
    validateSinglePackedView(view, ['uint32'], READ_IDENTITY, name);

  function readBuffer(view: GraphDataView, name: string): Buffer {
    const buffer = resolveBuffer(view.buffer);
    validateRequirement(
      READ_ID,
      buffer !== undefined,
      name + ' must resolve to a caller-owned readback buffer'
    );
    validateRequirement(
      READ_ID,
      (buffer.usage & (Buffer.COPY_SRC | Buffer.MAP_READ)) !== 0,
      name + ' buffer must allow COPY_SRC or MAP_READ'
    );
    return buffer;
  }

  function readWords(
    view: GraphDataView<'uint32'>,
    count: number,
    name: string
  ): Promise<Uint32Array> {
    if (count === 0) return Promise.resolve(new Uint32Array(0));
    return readPackedBuffer(readBuffer(view, name), view.byteOffset, 'uint32', count);
  }

  async function readRows(rows: GPUUint32Rows | undefined, count: number, name: string) {
    if (!rows) return undefined;
    validateRequirement(READ_ID, rows.length >= count, name + ' length must cover status.count');
    const chunks = getGraphViewChunks(rows);
    for (const chunk of chunks) validateSinglePackedView(chunk, ['uint32'], READ_IDENTITY, name);
    if (chunks.length === 1) return readWords(chunks[0], count, name);
    const values = new Uint32Array(count);
    let offset = 0;
    for (const chunk of chunks) {
      if (offset === count) break;
      const rowsToRead = Math.min(count - offset, chunk.length);
      values.set(await readWords(chunk, rowsToRead, name), offset);
      offset += rowsToRead;
    }
    validateRequirement(READ_ID, offset === count, name + ' chunks must cover status.count');
    return values;
  }

  // Read sequentially because different status views can share a backing buffer.
  const status: GeoArrowPortStatus = {};
  for (const key of Object.keys(statusViews) as (keyof GPUGeneratedGeometryStatusPort)[]) {
    const view = statusViews[key];
    if (view) {
      validateSinglePackedView(view, ['uint32'], READ_IDENTITY, 'status.' + key);
      status[key] = (await readWords(view, 1, 'status.' + key))[0];
    }
  }

  const featureCapacity = levels.length ? levels[0][1].length - 1 : positions.length;
  const count = status.count ?? featureCapacity;
  validateCapacity(
    READ_ID,
    'status.count',
    count,
    0,
    Math.min(featureCapacity, MAXIMUM_GEOARROW_OFFSET)
  );
  let childCount = count;
  const offsets = new Map<GeoArrowOffsetName, Uint32Array>();
  for (let level = 0; level < levels.length; level++) {
    const [name, view] = levels[level];
    const childCapacity = levels[level + 1] ? levels[level + 1][1].length - 1 : positions.length;
    const words = await readWords(view, childCount + 1, name);
    if (name === 'ringOffsets') {
      validateRequirement(
        READ_ID,
        status.ringCount === undefined || childCount === status.ringCount,
        'status.ringCount must equal the live ring count from the hierarchy'
      );
    }
    childCount = validateGeoArrowOffsets(READ_ID, name, words, childCount, childCapacity);
    offsets.set(name, words);
  }
  validateRequirement(
    READ_ID,
    status.vertexCount === undefined || childCount === status.vertexCount,
    'status.vertexCount must equal the live positions count from the hierarchy'
  );
  const common = {
    positions:
      childCount === 0
        ? new Float32Array(0)
        : await readPackedBuffer(
            readBuffer(positions, 'positions'),
            positions.byteOffset,
            'float32',
            2 * childCount
          ),
    sourceIds: await readRows(sourceIds, count, 'sourceIds')
  };
  const featureOffsets = offsets.get('featureOffsets');
  let host: GeoArrowHostGeometryPort;
  if (geometry.kind === 'polygons') {
    host = {
      kind: 'polygons',
      ...common,
      featureOffsets: featureOffsets!,
      polygonOffsets: offsets.get('polygonOffsets')!,
      ringOffsets: offsets.get('ringOffsets')!
    };
  } else if (geometry.kind === 'lines') {
    host = {kind: 'lines', ...common, featureOffsets, lineOffsets: offsets.get('lineOffsets')!};
  } else {
    host = {kind: 'points', ...common, featureOffsets};
  }
  return materializeGeoArrowGeometryPort(
    {
      geometry: host,
      encoding,
      precision,
      status,
      producerStatus,
      validity: await readRows(validity, count, 'validity'),
      sourceFeatureRows: await readRows(sourceFeatureRows, count, 'sourceFeatureRows'),
      sourceFeatureIds: await readRows(sourceFeatureIds, count, 'sourceFeatureIds'),
      sourcePartRows: await readRows(sourcePartRows, count, 'sourcePartRows')
    },
    {...materializeOptions, frame}
  );
}
