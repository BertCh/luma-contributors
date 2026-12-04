// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GeoArrowBuilder, type GeoArrowBuilderBaseOptions} from '@loaders.gl/core/geoarrow';
import {
  Field,
  List,
  RecordBatch,
  Schema,
  Struct,
  Table,
  Uint32,
  makeData,
  type Data
} from 'apache-arrow';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GEOARROW_GEOMETRY_STATUS_METADATA,
  MAXIMUM_GEOARROW_OFFSET,
  captureGeoArrowStatus,
  getGeoArrowOffsetLevels,
  getGeoArrowOrigin,
  selectGeoArrowPortEncoding,
  validateGeoArrowOffsets,
  type GeoArrowHostGeometryPort,
  type GeoArrowPortEncoding,
  type GeoArrowPortFrame,
  type GeoArrowPortPrecision
} from './geoarrow-port-layout';
import {resolveGeoArrowCRS} from './geoarrow-port-crs';

const ID = 'materializeGeoArrowGeometryPort';

export type GeoArrowPortStatus = Partial<Record<keyof GPUGeneratedGeometryStatusPort, number>>;

export type GeoArrowGeometryReadback = {
  geometry: GeoArrowHostGeometryPort;
  encoding?: GeoArrowPortEncoding;
  frame?: GeoArrowPortFrame;
  /** Diagnostic for the input conversion, when supplied. */
  precision?: GeoArrowPortPrecision;
  /** When omitted, the outer port length defines the feature count. */
  status?: GeoArrowPortStatus;
  /** Inherited producer evidence for an unchanged Arrow round trip. Counts describe its original port. */
  producerStatus?: GeoArrowPortStatus;
  /** Feature-aligned validity and provenance, with optional spare capacity. */
  validity?: Uint32Array;
  sourceFeatureRows?: Uint32Array;
  sourceFeatureIds?: Uint32Array;
  sourcePartRows?: Uint32Array;
};

export type MaterializeGeoArrowGeometryPortOptions = {
  /** Defaults to geometry. */
  geometryColumn?: string;
  /** Selects a single geometry encoding for a port with at most one part per valid row. */
  encoding?: GeoArrowPortEncoding;
  /** Restores absolute XY and attaches source extension metadata. */
  frame?: GeoArrowPortFrame;
};

export type MaterializedGeoArrowGeometryPort = {
  table: Table;
  encoding: GeoArrowPortEncoding;
  /** The resident storage frame used to restore absolute XY. */
  frame?: GeoArrowPortFrame;
  precision?: GeoArrowPortPrecision;
  /** Live feature count with supplied evidence. Schema metadata includes only supplied producer evidence. */
  status: GeoArrowPortStatus & {count: number};
};

const PROVENANCE_COLUMNS = [
  'sourceIds',
  'sourceFeatureRows',
  'sourceFeatureIds',
  'sourcePartRows'
] as const;

function makeGeometryData(builder: GeoArrowBuilder): Data {
  const geometry = builder.getGeometryArray();
  const data = GeoArrowBuilder.makeGeometryData(geometry);
  // The loaders.gl 5.0.3 builder uses generic outer child labels for these two encodings.
  const childName =
    geometry.encoding === 'geoarrow.multipoint'
      ? 'points'
      : geometry.encoding === 'geoarrow.multilinestring'
        ? 'linestrings'
        : undefined;
  if (childName) {
    return data.clone(new List(new Field(childName, data.children[0].type, false)));
  }
  return data;
}

/** Materializes only the live hierarchy. Valid empty features and null features remain distinct. */
export function materializeGeoArrowGeometryPort(
  readback: GeoArrowGeometryReadback,
  options: MaterializeGeoArrowGeometryPortOptions = {}
): MaterializedGeoArrowGeometryPort {
  const {geometry, validity, sourceFeatureRows, sourceFeatureIds, sourcePartRows} = readback;
  const encoding = selectGeoArrowPortEncoding(ID, geometry, options.encoding ?? readback.encoding);
  const name = options.geometryColumn ?? 'geometry';
  validateRequirement(
    ID,
    name.length > 0 && !PROVENANCE_COLUMNS.some(column => column === name),
    'geometryColumn must be nonempty and distinct from the provenance columns'
  );
  const sourceFrame = options.frame ?? readback.frame;
  const frame = sourceFrame && structuredClone(sourceFrame);
  const extensionMetadata = resolveGeoArrowCRS(
    ID,
    frame?.metadata ?? {},
    undefined,
    frame?.spatialFrame?.crs
  );
  const precision = readback.precision && {...readback.precision};
  const [originX, originY] = getGeoArrowOrigin(ID, frame?.localOrigin, frame?.spatialFrame);
  const levels = getGeoArrowOffsetLevels<Uint32Array>(geometry);
  validateRequirement(
    ID,
    geometry.positions.length % 2 === 0,
    'positions must contain whole XY rows'
  );
  const positionCapacity = geometry.positions.length / 2;
  const featureCapacity = levels.length ? levels[0][1].length - 1 : positionCapacity;
  const capturedStatus = captureGeoArrowStatus(readback.status);
  const producerStatus = Object.keys(capturedStatus).length
    ? capturedStatus
    : captureGeoArrowStatus(readback.producerStatus);
  const count = capturedStatus.count ?? featureCapacity;
  validateCapacity(
    ID,
    'status.count',
    count,
    0,
    Math.min(featureCapacity, MAXIMUM_GEOARROW_OFFSET)
  );

  validateRequirement(
    ID,
    producerStatus.count === undefined || producerStatus.count === count,
    'producerStatus.count must equal the materialized feature count'
  );
  const status = {...producerStatus, count};
  for (const [key, value] of Object.entries(status)) {
    validateCapacity(ID, 'status.' + key, value, 0, 0xffffffff);
  }
  let childCount = count;
  let ringCount: number | undefined;
  for (let level = 0; level < levels.length; level++) {
    const [offsetName, offsets] = levels[level];
    if (offsetName === 'ringOffsets') ringCount = childCount;
    const childCapacity = levels[level + 1] ? levels[level + 1][1].length - 1 : positionCapacity;
    childCount = validateGeoArrowOffsets(ID, offsetName, offsets, childCount, childCapacity);
  }
  validateRequirement(
    ID,
    capturedStatus.vertexCount === undefined || capturedStatus.vertexCount === childCount,
    'status.vertexCount must equal the live positions count from the hierarchy'
  );
  validateRequirement(
    ID,
    capturedStatus.ringCount === undefined || capturedStatus.ringCount === ringCount,
    'status.ringCount must equal the live ring count from the hierarchy'
  );
  const columns = {
    sourceIds: geometry.sourceIds,
    sourceFeatureRows,
    sourceFeatureIds,
    sourcePartRows
  };
  for (const [column, values] of Object.entries({validity, ...columns})) {
    validateRequirement(
      ID,
      values === undefined || values.length >= count,
      column + ' length must cover status.count'
    );
  }

  const positions = geometry.positions;
  const samePosition = (first: number, second: number) =>
    positions[2 * first] === positions[2 * second] &&
    positions[2 * first + 1] === positions[2 * second + 1];

  function writePosition(builder: GeoArrowBuilder, row: number, allowEmpty: boolean): void {
    const localX = positions[2 * row];
    const localY = positions[2 * row + 1];
    const x = localX + originX;
    const y = localY + originY;
    validateRequirement(
      ID,
      (allowEmpty && Number.isNaN(localX) && Number.isNaN(localY)) ||
        (Number.isFinite(x) && Number.isFinite(y)),
      'positions plus localOrigin must be finite XY, or both NaN for an empty point'
    );
    builder.writeCoordinate(x, y);
  }

  function validateEdge(first: number, second: number): void {
    const sameAbsolute =
      positions[2 * first] + originX === positions[2 * second] + originX &&
      positions[2 * first + 1] + originY === positions[2 * second + 1] + originY;
    validateRequirement(
      ID,
      !sameAbsolute || samePosition(first, second),
      'localOrigin must preserve distinct edge endpoints in float64 absolute coordinates'
    );
  }

  function writePath(builder: GeoArrowBuilder, first: number, end: number): void {
    for (let row = first; row < end; row++) {
      if (row > first) validateEdge(row - 1, row);
      writePosition(builder, row, false);
    }
  }

  function writeRows(builder: GeoArrowBuilder): void {
    let writtenVertexCount = 0;
    for (let feature = 0; feature < count; feature++) {
      if (validity?.[feature] === 0) {
        builder.writeNullGeometry();
        if (encoding === 'geoarrow.point') writtenVertexCount++;
        continue;
      }
      const featureOffsets = geometry.featureOffsets;
      const firstPart = featureOffsets?.[feature] ?? feature;
      const endPart = featureOffsets?.[feature + 1] ?? feature + 1;
      if (geometry.kind === 'points') {
        if (encoding === 'geoarrow.multipoint') {
          builder.beginMultiPoint(endPart - firstPart);
        } else {
          validateRequirement(
            ID,
            endPart - firstPart <= 1,
            'encoding geoarrow.point requires at most one point part per feature'
          );
          builder.beginPoint();
          if (endPart === firstPart) builder.writeCoordinate(Number.NaN, Number.NaN);
        }
        for (let part = firstPart; part < endPart; part++) writePosition(builder, part, true);
        writtenVertexCount += endPart - firstPart;
      } else if (geometry.kind === 'lines') {
        if (encoding === 'geoarrow.multilinestring') {
          builder.beginMultiLineString(endPart - firstPart);
        } else {
          validateRequirement(
            ID,
            endPart - firstPart <= 1,
            'encoding geoarrow.linestring requires at most one line part per feature'
          );
          if (endPart === firstPart) builder.beginLineString(0);
        }
        for (let part = firstPart; part < endPart; part++) {
          const first = geometry.lineOffsets[part];
          const end = geometry.lineOffsets[part + 1];
          builder.beginLineString(end - first);
          writePath(builder, first, end);
          writtenVertexCount += end - first;
        }
      } else {
        // Clipping can retain a shell slot with no vertices. Its holes cannot form a polygon.
        const hasClippedShell = (part: number): boolean => {
          const shell = geometry.polygonOffsets[part];
          return (
            shell < geometry.polygonOffsets[part + 1] &&
            geometry.ringOffsets[shell] === geometry.ringOffsets[shell + 1]
          );
        };
        if (encoding === 'geoarrow.multipolygon') {
          let polygonCount = 0;
          for (let part = firstPart; part < endPart; part++) {
            if (!hasClippedShell(part)) polygonCount++;
          }
          builder.beginMultiPolygon(polygonCount);
        } else {
          validateRequirement(
            ID,
            endPart - firstPart <= 1,
            'encoding geoarrow.polygon requires at most one polygon part per feature'
          );
          if (endPart === firstPart) builder.beginPolygon(0);
        }
        for (let part = firstPart; part < endPart; part++) {
          if (hasClippedShell(part)) {
            if (encoding === 'geoarrow.polygon') builder.beginPolygon(0);
            continue;
          }
          const firstRing = geometry.polygonOffsets[part];
          const endRing = geometry.polygonOffsets[part + 1];
          let retainedRingCount = 0;
          for (let ring = firstRing; ring < endRing; ring++) {
            if (geometry.ringOffsets[ring] < geometry.ringOffsets[ring + 1]) retainedRingCount++;
          }
          builder.beginPolygon(retainedRingCount);
          for (let ring = firstRing; ring < endRing; ring++) {
            const first = geometry.ringOffsets[ring];
            const end = geometry.ringOffsets[ring + 1];
            if (first === end) continue;
            const closed = samePosition(first, end - 1);
            const length = end - first + Number(!closed);
            validateRequirement(
              ID,
              length >= 4,
              'ringOffsets must describe rings with at least four coordinates after closing'
            );
            validateMaximumCount(
              ID,
              'closed vertex count',
              writtenVertexCount + length,
              MAXIMUM_GEOARROW_OFFSET
            );
            builder.beginLinearRing(length);
            writePath(builder, first, end);
            if (!closed) {
              validateEdge(end - 1, first);
              writePosition(builder, first, false);
            }
            writtenVertexCount += length;
          }
        }
      }
    }
    builder.finishGeometry();
  }

  const builderOptions: GeoArrowBuilderBaseOptions = {
    encoding,
    dimension: 'xy',
    offsetType: 'int32'
  };
  const measure = new GeoArrowBuilder({...builderOptions, mode: 'measure'});
  writeRows(measure);
  const writer = new GeoArrowBuilder({
    ...builderOptions,
    mode: 'write',
    target: measure.getGeometryArray()
  });
  writeRows(writer);

  const data = makeGeometryData(writer);
  // These describe the input geometry or its file, and can be stale after an operation.
  for (const key of ['encoding', 'geometry_types', 'bbox', 'covering', 'orientation']) {
    delete extensionMetadata[key];
  }
  if (extensionMetadata['edges'] === 'planar') delete extensionMetadata['edges'];
  if (extensionMetadata['crs'] === null) delete extensionMetadata['crs'];
  const metadata = new Map<string, string>([['ARROW:extension:name', encoding]]);
  if (Object.keys(extensionMetadata).length > 0) {
    metadata.set('ARROW:extension:metadata', JSON.stringify(extensionMetadata));
  }
  const fields = [new Field(name, data.type, true, metadata)];
  const children = [data];
  for (const column of PROVENANCE_COLUMNS) {
    const values = columns[column];
    if (values) {
      const type = new Uint32();
      fields.push(new Field(column, type, false));
      children.push(makeData({type, data: values.slice(0, count)}));
    }
  }
  const schemaMetadata = new Map<string, string>();
  if (Object.keys(producerStatus).length) {
    schemaMetadata.set(GEOARROW_GEOMETRY_STATUS_METADATA, JSON.stringify(producerStatus));
  }
  const schema = new Schema(fields, schemaMetadata);
  const batch = new RecordBatch(
    schema,
    makeData({type: new Struct(fields), length: count, children})
  );
  return {table: new Table(schema, [batch]), encoding, frame, precision, status};
}
