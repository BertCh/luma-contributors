// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  getGPULineSplitMaximumPieceBound,
  getGPUSegmentIntersectionMaximumVertexCount,
  GPUGeometryValidity,
  type GPUSpatialJoinGeometry
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineCommandPipeline, type CommandPipelineContext} from '../../../core/command-graph';
import type {MapFeature} from '../../../map/features';
import {getGeometryKind, type Coordinate} from '../../../map/projection';
import {bind, readScalars} from '../../../statistics/commands';
import type {MapDataset} from '../../session';
import type {ToolInput, ToolRun, ToolValues} from '../types';
import {hasCrossingEdges} from '../vector-topology';
import {
  checkStatusWord,
  packLineVertices,
  packPointPositions,
  packPolygonRings,
  readUint32Buffer
} from './pack';

type GeometryKind = ReturnType<typeof getGeometryKind>;
type GeometryBatch = {
  kind: GeometryKind;
  input: ToolInput & {rows: number[]};
  outputRows: number[];
  vertices: number;
  rings: number;
  parts: number;
};
type PackedPoints = {
  vertices: Float32Array;
  featureOffsets: Uint32Array;
};
type PackedGeometry =
  | {kind: 'points'; data: PackedPoints}
  | {kind: 'lines'; data: ReturnType<typeof packLineVertices>}
  | {kind: 'polygons'; data: ReturnType<typeof packPolygonRings>};

const MAXIMUM_ROWS = 100_000;
const MAXIMUM_POINT_POSITIONS = 100_000;
const MAXIMUM_LAYOUT_ROWS = 250_000;
export const SPATIAL_SELECTION_PAIR_LIMIT = 500_000;
const MAXIMUM_BYTES = 192 * 1024 ** 2;
const EMPTY_RESULT = 'No features remain. Check the layer extents and selection.';
const REPAIR_BYTES_PER_SEGMENT = 1024;
const REPAIR_BYTES_PER_CLOSED_VERTEX = 128;
const REPAIR_BINDING_BYTES_PER_SEGMENT = 64;
const PIECES_PER_INTERSECTION = 4;

export const POLYGON_VALIDITY_LIMITS =
  'Use CPU to detect nested holes, nested polygon parts, disconnected interiors, or a hole that leaves its shell through boundary vertices.';

export function requireTopologyDevice(input: ToolRun) {
  input.signal.throwIfAborted();
  const {device} = input;
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error('This operation requires a live shared WebGPU device.');
  return device;
}

export type TopologyAdmissionInput = ToolInput & {values: ToolValues} & Pick<
    ToolRun,
    'device' | 'engine'
  >;

export function supportsTopology(input: TopologyAdmissionInput, plan: () => unknown) {
  try {
    plan();
    return true;
  } catch (error) {
    if (!(error instanceof RangeError) || input.engine === 'WebGPU') throw error;
    return false;
  }
}

export function topologyResult(
  input: ToolRun,
  name: string,
  contributors: readonly string[],
  features: readonly MapFeature[],
  field = input.layer.style.field,
  operation = name
): MapDataset {
  if (!features.length) throw new Error(EMPTY_RESULT);
  return {
    name: name + ' · ' + input.layer.name,
    source: `${input.layer.name} · ${operation} · planar longitude/latitude · WebGPU (${contributors.join(', ')})`,
    features,
    style: {field}
  };
}

export function splitGeometryRows(input: ToolInput, rows: readonly number[] | 'all' = input.rows) {
  const rowCount = rows === 'all' ? input.layer.features.length : rows.length;
  if (rowCount > MAXIMUM_ROWS)
    throw new RangeError('WebGPU geometry row limit is 100,000 per layer. Filter or choose CPU.');
  const batches = new Map<GeometryKind, GeometryBatch>();
  let origin: Coordinate | undefined;
  let layoutRows = 0;
  for (let outputRow = 0; outputRow < rowCount; outputRow++) {
    const row = rows === 'all' ? outputRow : rows[outputRow];
    const feature = input.layer.features[row];
    if (!feature) throw new Error(`Unknown geometry row ${row + 1}.`);
    const kind = getGeometryKind(feature);
    let batch = batches.get(kind);
    if (!batch) {
      batch = {
        kind,
        input: {...input, kind, rows: []},
        outputRows: [],
        vertices: 0,
        rings: 0,
        parts: 0
      };
      batches.set(kind, batch);
    }
    batch.input.rows.push(row);
    batch.outputRows.push(outputRow);

    const {geometry} = feature;
    const count = (path: readonly number[][]) => {
      layoutRows += path.length;
      batch.vertices += path.length;
      if (!origin && path[0]) origin = [path[0][0], path[0][1]];
    };
    switch (geometry.type) {
      case 'Point':
      case 'MultiPoint':
        count(geometry.type === 'Point' ? [geometry.coordinates] : geometry.coordinates);
        break;
      case 'LineString':
      case 'MultiLineString': {
        const parts =
          geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
        batch.parts += parts.length;
        layoutRows += parts.length;
        for (const path of parts) count(path);
        break;
      }
      case 'Polygon':
      case 'MultiPolygon': {
        const parts = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
        batch.parts += parts.length;
        layoutRows += parts.length;
        for (const rings of parts) {
          batch.rings += rings.length;
          layoutRows += rings.length;
          for (const ring of rings) count(ring);
        }
        break;
      }
    }
    if (layoutRows > MAXIMUM_LAYOUT_ROWS)
      throw new RangeError(
        'WebGPU limit is 250,000 vertices, rings and parts combined per layer. Filter or choose CPU.'
      );
    if (hasCrossingEdges(geometry))
      throw new Error('Split edges that cross the date line before a planar operation.');
  }
  const pointBatch = batches.get('point');
  if (pointBatch)
    checkCapacity('WebGPU point positions', pointBatch.vertices, MAXIMUM_POINT_POSITIONS);
  return {batches: [...batches.values()], origin};
}

/** Keep the contributor's row domain independent of the workspace's source row IDs. */
export function packTopologyGeometry(
  batch: GeometryBatch,
  origin: Coordinate | undefined,
  originals?: Map<string, readonly number[]>
): PackedGeometry {
  const {input} = batch;
  try {
    if (batch.kind === 'polygon')
      return {kind: 'polygons', data: packPolygonRings(input, origin, originals)};
    if (batch.kind === 'line')
      return {kind: 'lines', data: packLineVertices(input, origin, originals)};
    const featureOffsets = new Uint32Array(input.rows.length + 1);
    for (const [index, row] of input.rows.entries()) {
      const {geometry} = input.layer.features[row];
      const count = geometry.type === 'MultiPoint' ? geometry.coordinates.length : 1;
      featureOffsets[index + 1] = featureOffsets[index] + count;
    }
    const {positions} = packPointPositions(input, origin, originals, {planar: true});
    return {kind: 'points', data: {vertices: positions, featureOffsets}};
  } catch (cause) {
    throw new Error(`${cause instanceof Error ? cause.message : String(cause)} Choose CPU.`, {
      cause
    });
  }
}

function checkCapacity(label: string, count: number, maximum: number) {
  if (count > maximum)
    throw new RangeError(
      `${label} exceeds its ${maximum.toLocaleString()} limit. Filter or choose CPU.`
    );
}

function storageLimit(device: Device | undefined) {
  return device
    ? Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
    : Infinity;
}

export function planValidity(device: Device | undefined, batch: GeometryBatch) {
  const intersectionCapacity = batch.kind === 'polygon' ? Math.max(1, batch.vertices * 2) : 0;
  if (batch.kind === 'polygon' && device) {
    checkCapacity(
      'GPUGeometryValidity vertices',
      batch.vertices,
      getGPUSegmentIntersectionMaximumVertexCount(device)
    );
  }
  if (!batch.vertices)
    throw new RangeError('WebGPU requires vertices in each geometry batch. Choose CPU.');
  const inputRows = batch.input.rows.length + batch.vertices + batch.rings + batch.parts;
  checkCapacity(
    'Geometry validity byte budget',
    256 * inputRows + 64 * intersectionCapacity,
    MAXIMUM_BYTES
  );
  checkCapacity(
    'Geometry validity storage binding bytes',
    Math.max(64 * batch.vertices, 16 * intersectionCapacity, 4 * (inputRows + 1)),
    storageLimit(device)
  );
  return intersectionCapacity;
}

export function planRepair(
  device: Device | undefined,
  vertices: number,
  rings: number,
  intersectionCapacity = Math.max(1, vertices * 2)
) {
  const closedVertices = vertices + rings;
  const pieceLimit = device ? getGPULineSplitMaximumPieceBound(device) : Infinity;
  const bindingLimit = storageLimit(device);
  const closureBytes = REPAIR_BYTES_PER_CLOSED_VERTEX * closedVertices;
  const segments = closedVertices + PIECES_PER_INTERSECTION * intersectionCapacity;
  const directedEdges = 2 * segments;
  const outputVertices = 2 * directedEdges;
  if (device)
    checkCapacity(
      'GPUMakeValid closed vertices',
      closedVertices,
      getGPUSegmentIntersectionMaximumVertexCount(device)
    );
  checkCapacity(
    'GPUMakeValid noding piece bound',
    rings + PIECES_PER_INTERSECTION * intersectionCapacity,
    pieceLimit
  );
  // Each directed edge can own one walk. Each walk can contribute one closing vertex.
  checkCapacity(
    'Polygon repair byte budget',
    REPAIR_BYTES_PER_SEGMENT * segments + closureBytes,
    MAXIMUM_BYTES
  );
  checkCapacity(
    'Polygon repair storage binding bytes',
    REPAIR_BINDING_BYTES_PER_SEGMENT * segments,
    bindingLimit
  );
  const segmentLimit = Math.min(
    Math.floor((MAXIMUM_BYTES - closureBytes) / REPAIR_BYTES_PER_SEGMENT),
    Math.floor(bindingLimit / REPAIR_BINDING_BYTES_PER_SEGMENT)
  );
  const maximumIntersectionCapacity = Math.floor(
    Math.min(pieceLimit - rings, segmentLimit - closedVertices) / PIECES_PER_INTERSECTION
  );
  return {
    intersectionCapacity,
    maximumIntersectionCapacity,
    segments,
    directedEdges,
    outputVertices
  };
}

export function planSelection(
  device: Device | undefined,
  left: GeometryBatch,
  right: GeometryBatch
) {
  // The anti output needs a row per left feature. Reserve candidates within a bounded page.
  const leftRows = left.input.rows.length;
  const rightRows = right.input.rows.length;
  const leafCount = 2 ** Math.ceil(Math.log2(rightRows));
  const layoutRows =
    left.vertices + left.rings + left.parts + right.vertices + right.rings + right.parts;
  const geometryBytes = 128 * (leftRows + leafCount) + 16 * layoutRows;
  const bufferLimit = storageLimit(device);
  checkCapacity(
    'Spatial selection geometry storage binding bytes',
    Math.max((2 * leafCount - 1) * 8, 8 * left.vertices, 8 * right.vertices),
    bufferLimit
  );
  checkCapacity('Spatial selection byte budget', geometryBytes + 64, MAXIMUM_BYTES);
  const candidateCapacity = Math.min(
    SPATIAL_SELECTION_PAIR_LIMIT,
    leftRows * rightRows,
    Math.floor((MAXIMUM_BYTES - geometryBytes) / 64)
  );
  const candidateTileCapacity = Math.min(candidateCapacity, Math.floor(bufferLimit / 32));
  if (candidateTileCapacity < 1)
    throw new RangeError(
      'Spatial selection storage binding cannot hold a candidate pair. Choose CPU.'
    );
  return {candidateCapacity, candidateTileCapacity};
}

function topologyStorage({device, graph, own}: CommandPipelineContext) {
  function upload<Format extends 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    return bind(
      graph,
      own(
        device.createBuffer({id, data, usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST})
      ),
      format
    );
  }

  function output<Format extends 'float32x2' | 'uint32'>(id: string, format: Format, length = 1) {
    const buffer = own(
      device.createBuffer({
        id,
        byteLength: length * (format === 'float32x2' ? 8 : 4),
        usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
      })
    );
    return {buffer, view: bind(graph, buffer, format)};
  }
  return {graph, upload, output};
}

type TopologyStorage = ReturnType<typeof topologyStorage>;

export function uploadTopologyGeometry(
  {upload}: TopologyStorage,
  name: string,
  geometry: Extract<PackedGeometry, {kind: 'polygons'}>
): Extract<GPUSpatialJoinGeometry, {kind: 'polygons'}>;
export function uploadTopologyGeometry(
  storage: TopologyStorage,
  name: string,
  geometry: PackedGeometry
): GPUSpatialJoinGeometry;
export function uploadTopologyGeometry(
  {upload}: TopologyStorage,
  name: string,
  geometry: PackedGeometry
): GPUSpatialJoinGeometry {
  const {data} = geometry;
  const positions = upload(name + '-vertices', 'float32x2', data.vertices);
  const featureOffsets = upload(name + '-features', 'uint32', data.featureOffsets);
  switch (geometry.kind) {
    case 'points':
      return {kind: 'points', positions, featureOffsets};
    case 'lines':
      return {
        kind: 'lines',
        positions,
        featureOffsets,
        lineOffsets: upload(name + '-lines', 'uint32', geometry.data.lineOffsets)
      };
    case 'polygons':
      return {
        kind: 'polygons',
        positions,
        featureOffsets,
        polygonOffsets: upload(name + '-polygons', 'uint32', geometry.data.polygonOffsets),
        ringOffsets: upload(name + '-rings', 'uint32', geometry.data.ringOffsets)
      };
  }
}

export async function runTopologyGraph<Outputs extends object, Result>(
  device: Device,
  signal: AbortSignal,
  id: string,
  build: (storage: TopologyStorage) => Outputs,
  read: (outputs: Outputs) => Promise<Result>
) {
  signal.throwIfAborted();
  const pipeline = defineCommandPipeline({
    id,
    build(context) {
      context.own(context.graph);
      return {outputs: build(topologyStorage(context)), bind: () => ({parameters: undefined})};
    }
  });
  const session = await pipeline.create(device, undefined);
  try {
    signal.throwIfAborted();
    const result = await read(session.run(undefined).outputs);
    signal.throwIfAborted();
    if (device.isLost) throw new Error('The WebGPU device was lost during the topology operation.');
    return result;
  } finally {
    session.destroy();
  }
}

export async function readTopologyStatus(device: Device, signal: AbortSignal, buffers: Buffer[]) {
  signal.throwIfAborted();
  const values = await readScalars(device, buffers, 0);
  signal.throwIfAborted();
  return values;
}

export function readGeometryIssues(
  device: Device,
  signal: AbortSignal,
  geometry: PackedGeometry,
  intersectionCapacity: number
) {
  return runTopologyGraph(
    device,
    signal,
    'atlas-geometry-validity',
    storage => {
      const port = uploadTopologyGeometry(storage, 'geometry', geometry);
      const rowCount = geometry.data.featureOffsets.length - 1;
      const issueCode = storage.output('issues', 'uint32', rowCount);
      const overflow = storage.output('intersection-overflow', 'uint32');
      const output = {issueCode: issueCode.view, status: {overflow: overflow.view}};
      storage.graph.add(
        new GPUGeometryValidity(
          port.kind === 'polygons'
            ? {
                polygons: port,
                output,
                intersectionCapacity,
                ringClosure: 'explicit',
                orientation: 'ignore'
              }
            : port.kind === 'lines'
              ? {lines: port, output}
              : {points: port, output}
        )
      );
      if (port.kind !== 'polygons' || geometry.kind !== 'polygons')
        return {issueCode, overflow, rowCount};

      // The polygon check counts vertex rows, including consecutive duplicates. With each ring
      // treated as one line part, the same contributor also flags rings with only one position.
      const {featureOffsets, polygonOffsets} = geometry.data;
      const ringFeatureOffsets = featureOffsets.map(polygon => polygonOffsets[polygon]);
      const ringIssues = storage.output('ring-issues', 'uint32', rowCount);
      storage.graph.add(
        new GPUGeometryValidity({
          id: 'geometry-ring-validity',
          lines: {
            kind: 'lines',
            positions: port.positions,
            lineOffsets: port.ringOffsets,
            featureOffsets: storage.upload('ring-features', 'uint32', ringFeatureOffsets)
          },
          output: {issueCode: ringIssues.view}
        })
      );
      return {issueCode, overflow, rowCount, ringIssues};
    },
    async ({issueCode, overflow, rowCount, ringIssues}) => {
      const status = await readUint32Buffer(overflow.buffer, signal, 1);
      checkStatusWord(
        status,
        `GPUGeometryValidity intersection capacity (${intersectionCapacity} pairs, filter or choose CPU)`
      );
      const codes = await readUint32Buffer(issueCode.buffer, signal, rowCount);
      if (ringIssues) {
        const ringCodes = await readUint32Buffer(ringIssues.buffer, signal, rowCount);
        for (let row = 0; row < rowCount; row++) codes[row] |= ringCodes[row];
      }
      return codes;
    }
  );
}
