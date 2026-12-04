// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convertGeoArrowVector, getGeoMetadata} from '@loaders.gl/core/geoarrow';
import {
  inferGeoArrowDimensionFromArrowType,
  makeGeoArrowColumnFromArrowVector
} from '@luma.gl/graph/arrow';
import {Vector, vectorFromArray, type Field, type Table} from 'apache-arrow';
import type {GPUSpatialFrame} from '../../analysis-core/contracts/spatial-context';
import {resolveGeoArrowCRS} from './geoarrow-port-crs';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GEOARROW_GEOMETRY_STATUS_METADATA,
  GEOARROW_PORT_ENCODINGS,
  MAXIMUM_GEOARROW_OFFSET,
  getGeoArrowOrigin,
  type GeoArrowHostGeometryPort,
  type GeoArrowPortEncoding,
  type GeoArrowPortFrame,
  type GeoArrowPortPrecision
} from './geoarrow-port-layout';
import type {GeoArrowPortStatus} from './materialize-geoarrow-geometry-port';

const ID = 'prepareGeoArrowGeometryPort';
const EXTENSION_NAME = 'ARROW:extension:name';
const EXTENSION_METADATA = 'ARROW:extension:metadata';
type NativeArray = ReturnType<typeof makeGeoArrowColumnFromArrowVector>['chunks'][number];

export type PrepareGeoArrowGeometryPortOptions = {
  /** Defaults to the GeoParquet primary column or the sole declared geometry column. */
  geometryColumn?: string;
  /** Native target required for a loader result declared as WKB or WKT. */
  encoding?: GeoArrowPortEncoding;
  localOrigin?: readonly [number, number];
  /** Optional existing descriptor for the stored coordinates, in the same source axes. */
  frame?: GPUSpatialFrame;
  /** Absolute source row of the table's first logical row. */
  sourceRowOffset?: number;
  /** Feature-aligned application IDs, including entries for null and empty rows. */
  sourceIds?: Uint32Array;
  /** Defaults to allow-loss. reject-loss refuses the first XY position rounded by float32 storage. */
  precision?: 'reject-loss' | 'allow-loss';
  /** Optional upper bound on absolute source ordinate error after storage and restoration. */
  maximumAbsoluteError?: number;
};

export type PreparedGeoArrowGeometryPort = {
  geometry: GeoArrowHostGeometryPort;
  encoding: GeoArrowPortEncoding;
  frame: GeoArrowPortFrame;
  precision: GeoArrowPortPrecision;
  /** Original Arrow producer evidence, when declared in the input schema. */
  producerStatus?: GeoArrowPortStatus;
  sourceFeatureRows: Uint32Array;
  /** One uint32 per feature. Empty geometries are valid and Arrow nulls are invalid. */
  validity: Uint32Array;
};

const SERIALIZED_ENCODINGS = new Set(['wkb', 'wkt', 'geoarrow.wkb', 'geoarrow.wkt']);
const NATIVE_ENCODINGS: ReadonlySet<string> = new Set(GEOARROW_PORT_ENCODINGS);
const NATIVE_LIST_DEPTH = {
  'geoarrow.point': 0,
  'geoarrow.multipoint': 1,
  'geoarrow.linestring': 1,
  'geoarrow.multilinestring': 2,
  'geoarrow.polygon': 2,
  'geoarrow.multipolygon': 3
} satisfies Record<GeoArrowPortEncoding, number>;

function readExtensionMetadata(field: Field): Record<string, unknown> {
  const serialized = field.metadata.get(EXTENSION_METADATA);
  let metadata: unknown = {};
  try {
    if (serialized !== undefined) metadata = JSON.parse(serialized);
  } catch {
    validateRequirement(ID, false, 'geometryColumn extension metadata must be a JSON object');
  }
  validateRequirement(
    ID,
    metadata !== null && typeof metadata === 'object' && !Array.isArray(metadata),
    'geometryColumn extension metadata must be a JSON object'
  );
  return metadata as Record<string, unknown>;
}

function readProducerStatus(table: Table): GeoArrowPortStatus | undefined {
  const serialized = table.schema.metadata.get(GEOARROW_GEOMETRY_STATUS_METADATA);
  if (serialized === undefined) return undefined;
  const requirement = 'geometry-status metadata must be a JSON object of uint32 status words';
  let status: unknown;
  try {
    status = JSON.parse(serialized);
  } catch {
    validateRequirement(ID, false, requirement);
  }
  validateRequirement(
    ID,
    status !== null && typeof status === 'object' && !Array.isArray(status),
    requirement
  );
  for (const [name, value] of Object.entries(status)) {
    validateRequirement(ID, typeof value === 'number', requirement);
    validateCapacity(ID, 'geometry-status.' + name, value, 0, 0xffffffff);
  }
  const evidence = status as GeoArrowPortStatus;
  validateRequirement(
    ID,
    evidence.count === undefined || evidence.count === table.numRows,
    'geometry-status.count must equal the Arrow row count'
  );
  return evidence;
}

function isValidRow(array: NativeArray, row: number): boolean {
  const validity = array.validity;
  if (!validity) return true;
  const bit = (validity.bitOffset ?? 0) + row;
  return Boolean(validity.values[Math.floor(bit / 8)] & (1 << (bit % 8)));
}

function readOrdinate(array: NativeArray | undefined, row: number): number {
  const value =
    array?.kind === 'primitive' && row < array.length && isValidRow(array, row)
      ? array.values[(array.offset ?? 0) + row * (array.stride ?? 1)]
      : undefined;
  validateRequirement(
    ID,
    typeof value === 'number',
    'geometryColumn coordinates must have two nonnull XY ordinates'
  );
  return value;
}

function isNativeEncoding(encoding: string | null): encoding is GeoArrowPortEncoding {
  return encoding !== null && NATIVE_ENCODINGS.has(encoding);
}

function borrowNativeChunks(
  column: Vector,
  encoding: GeoArrowPortEncoding,
  schemaOnly: boolean
): NativeArray[] {
  const getFloatPrecision = (array: NativeArray | undefined) => {
    if (array?.kind !== 'primitive') return undefined;
    if (array.values instanceof Float32Array) return 32;
    return array.values instanceof Float64Array ? 64 : undefined;
  };
  return column.data.map((data, chunkIndex) => {
    const requirement =
      'geometryColumn must have native XY float32 or float64 list/coordinate storage at physical chunk ' +
      chunkIndex;
    let chunk: NativeArray | undefined;
    try {
      // A schema-only table can have a placeholder without child Data.
      const vector = schemaOnly ? vectorFromArray([], data.type) : new Vector([data]);
      if (inferGeoArrowDimensionFromArrowType(vector.type) === 'xy') {
        chunk = makeGeoArrowColumnFromArrowVector(vector, {encoding, dimension: 'xy'}).chunks[0];
      }
    } catch (error) {
      validateRequirement(
        ID,
        false,
        requirement + ': ' + (error instanceof Error ? error.message : String(error))
      );
    }
    validateRequirement(ID, chunk !== undefined, requirement);
    // The Arrow type describes the intended nesting. Check the borrowed physical children too.
    let coordinates = chunk;
    for (let level = 0; level < NATIVE_LIST_DEPTH[encoding]; level++) {
      validateRequirement(ID, coordinates.kind === 'list', requirement);
      coordinates = coordinates.child;
    }
    const xPrecision =
      coordinates.kind === 'struct' ? getFloatPrecision(coordinates.children['x']) : undefined;
    validateRequirement(
      ID,
      (coordinates.kind === 'fixed-size-list' &&
        coordinates.size === 2 &&
        getFloatPrecision(coordinates.child) !== undefined) ||
        (coordinates.kind === 'struct' &&
          Object.keys(coordinates.children).length === 2 &&
          xPrecision !== undefined &&
          xPrecision === getFloatPrecision(coordinates.children['y'])),
      requirement
    );
    return chunk;
  });
}

/** Maps a loaders.gl Apache Arrow result to packed ports without mutating the input buffers. */
export function prepareGeoArrowGeometryPort(
  table: Table,
  options: PrepareGeoArrowGeometryPortOptions = {}
): PreparedGeoArrowGeometryPort {
  const {
    geometryColumn,
    encoding: requestedEncoding,
    sourceRowOffset = 0,
    sourceIds,
    precision: precisionPolicy = 'allow-loss',
    maximumAbsoluteError
  } = options;
  const spatialFrame = options.frame && structuredClone(options.frame);
  const localOrigin = getGeoArrowOrigin(ID, options.localOrigin, spatialFrame);
  const [originX, originY] = localOrigin;
  validateCapacity(ID, 'rowCount', table.numRows, 0, MAXIMUM_GEOARROW_OFFSET);
  const producerStatus = readProducerStatus(table);
  validateCapacity(ID, 'sourceRowOffset', sourceRowOffset, 0, 0xffffffff - table.numRows);
  validateRequirement(
    ID,
    sourceIds === undefined || sourceIds.length === table.numRows,
    'sourceIds length must equal rowCount'
  );
  validateRequirement(
    ID,
    precisionPolicy === 'reject-loss' || precisionPolicy === 'allow-loss',
    'precision must be reject-loss or allow-loss'
  );
  validateRequirement(
    ID,
    maximumAbsoluteError === undefined ||
      (Number.isFinite(maximumAbsoluteError) && maximumAbsoluteError >= 0),
    'maximumAbsoluteError must be finite and nonnegative'
  );
  validateRequirement(
    ID,
    requestedEncoding === undefined || isNativeEncoding(requestedEncoding),
    'encoding must be one of the six native point, line or polygon GeoArrow encodings'
  );

  const footer = getGeoMetadata(table.schema.metadata);
  const candidates = table.schema.fields.filter(field => {
    const encoding = field.metadata.get(EXTENSION_NAME)?.toLowerCase();
    return (
      encoding !== undefined && (isNativeEncoding(encoding) || SERIALIZED_ENCODINGS.has(encoding))
    );
  });
  const name =
    geometryColumn ??
    footer?.primary_column ??
    (candidates.length === 1 ? candidates[0].name : undefined);
  const matches = table.schema.fields.filter(field => field.name === name);
  validateRequirement(
    ID,
    matches.length === 1,
    'geometryColumn must select one declared GeoArrow field'
  );
  const inputField = matches[0];

  const extensionMetadata = readExtensionMetadata(inputField);
  const footerColumn = footer?.columns?.[inputField.name];
  // Carry frame metadata from the file footer when it was not already lifted to the field.
  const {crs, edges, epoch} = footerColumn ?? {};
  const footerCRS = footerColumn && crs === undefined ? 'OGC:CRS84' : crs;
  const metadata = resolveGeoArrowCRS(
    ID,
    {
      ...(edges !== undefined ? {edges} : {}),
      ...(epoch !== undefined ? {epoch} : {}),
      ...extensionMetadata
    },
    footerCRS,
    spatialFrame?.crs
  );
  validateRequirement(
    ID,
    edges === undefined ||
      extensionMetadata['edges'] === undefined ||
      extensionMetadata['edges'] === edges,
    'geometryColumn edges declarations in the field and file metadata must agree'
  );
  validateRequirement(
    ID,
    metadata['edges'] === undefined || metadata['edges'] === 'planar',
    'geometryColumn edges must be planar or undeclared; reproject nonplanar geometry before packing'
  );

  const declaredEncoding = (
    inputField.metadata.get(EXTENSION_NAME) ?? footerColumn?.encoding
  )?.toLowerCase();
  const inputEncoding = declaredEncoding?.startsWith('geoarrow.')
    ? declaredEncoding
    : declaredEncoding && 'geoarrow.' + declaredEncoding;
  let column = table.getChild(inputField.name);
  validateRequirement(ID, column !== null, 'geometryColumn must be present in the Arrow table');
  let encoding = inputEncoding ?? null;
  if (encoding === 'geoarrow.wkb' || encoding === 'geoarrow.wkt') {
    validateRequirement(
      ID,
      requestedEncoding !== undefined,
      'encoding must select a native XY target for WKB or WKT'
    );
    const originalColumn = column;
    try {
      column = convertGeoArrowVector(column, encoding, requestedEncoding);
    } catch (error) {
      validateRequirement(
        ID,
        false,
        'geometryColumn must convert to one native XY geometry family: ' +
          (error instanceof Error ? error.message : String(error))
      );
    }
    validateRequirement(
      ID,
      column.length === originalColumn.length,
      'geometryColumn conversion must preserve rowCount'
    );
    for (let row = 0; row < originalColumn.length; row++) {
      validateRequirement(
        ID,
        column.isValid(row) === originalColumn.isValid(row),
        'geometryColumn conversion must preserve Arrow validity at source row ' +
          (sourceRowOffset + row)
      );
    }
    encoding = requestedEncoding;
  }
  validateRequirement(
    ID,
    isNativeEncoding(encoding) &&
      (requestedEncoding === undefined || requestedEncoding === encoding),
    'geometryColumn must have one native point, line or polygon encoding matching encoding if supplied'
  );
  validateRequirement(
    ID,
    column.length === table.numRows,
    'geometryColumn length must equal rowCount'
  );
  const nativeChunks = borrowNativeChunks(column, encoding, table.batches.length === 0);

  const positions: number[] = [];
  const featureOffsets = [0];
  const lineOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  const validity = new Uint32Array(column.length);
  const precision: GeoArrowPortPrecision = {
    roundedCoordinateCount: 0,
    collapsedPositionCount: 0,
    maximumLocalError: 0,
    maximumAbsoluteError: 0
  };
  const represented = new Map<string, string | Set<string>>();
  const point = encoding === 'geoarrow.point';
  const multipoint = encoding === 'geoarrow.multipoint';
  const line = encoding === 'geoarrow.linestring';
  const multiline = encoding === 'geoarrow.multilinestring';
  const polygon = encoding === 'geoarrow.polygon';

  function appendPosition(array: NativeArray, row: number): void {
    validateRequirement(
      ID,
      row < array.length && isValidRow(array, row),
      'geometryColumn nested coordinates must be nonnull and in range'
    );
    const coordinateRow =
      array.kind === 'struct' || array.kind === 'fixed-size-list' ? (array.offset ?? 0) + row : row;
    let x: number, y: number;
    if (array.kind === 'fixed-size-list') {
      x = readOrdinate(array.child, coordinateRow * 2);
      y = readOrdinate(array.child, coordinateRow * 2 + 1);
    } else if (array.kind === 'struct') {
      x = readOrdinate(array.children['x'], coordinateRow);
      y = readOrdinate(array.children['y'], coordinateRow);
    } else {
      validateRequirement(
        ID,
        false,
        'geometryColumn must have interleaved or separated XY coordinates'
      );
      return;
    }
    validateMaximumCount(ID, 'vertexCount', positions.length / 2 + 1, MAXIMUM_GEOARROW_OFFSET);
    if ((point || multipoint) && Number.isNaN(x) && Number.isNaN(y)) {
      positions.push(x, y);
      return;
    }
    const localX = x - originX;
    const localY = y - originY;
    const storedX = Math.fround(localX);
    const storedY = Math.fround(localY);
    const absoluteX = storedX + originX;
    const absoluteY = storedY + originY;
    validateRequirement(
      ID,
      [storedX, storedY, absoluteX, absoluteY].every(Number.isFinite),
      'geometryColumn positions must be finite after localOrigin subtraction, float32 storage and restoration'
    );
    const roundedCoordinateCount = Number(storedX !== localX) + Number(storedY !== localY);
    if (precisionPolicy === 'reject-loss' && roundedCoordinateCount !== 0) {
      validateRequirement(
        ID,
        false,
        `positions lose float64 precision at (${x}, ${y}); supply local float32 coordinates`
      );
    }
    precision.roundedCoordinateCount += roundedCoordinateCount;
    precision.maximumLocalError = Math.max(
      precision.maximumLocalError,
      Math.abs(localX - storedX),
      Math.abs(localY - storedY)
    );
    precision.maximumAbsoluteError = Math.max(
      precision.maximumAbsoluteError,
      Math.abs(x - absoluteX),
      Math.abs(y - absoluteY)
    );
    const storedKey = `${storedX},${storedY}`;
    const sourceKey = `${x},${y}`;
    const previous = represented.get(storedKey);
    if (previous === undefined) {
      represented.set(storedKey, sourceKey);
    } else if (typeof previous === 'string' && previous !== sourceKey) {
      represented.set(storedKey, new Set([previous, sourceKey]));
      precision.collapsedPositionCount++;
    } else if (previous instanceof Set && !previous.has(sourceKey)) {
      previous.add(sourceKey);
      precision.collapsedPositionCount++;
    }
    positions.push(storedX, storedY);
  }

  type OffsetLevel = {offsets: number[]; childOffsets?: number[]};
  const featureLevel = {offsets: featureOffsets};
  const lineLevel = {offsets: lineOffsets};
  const polygonLevel = {offsets: polygonOffsets, childOffsets: ringOffsets};
  const ringLevel = {offsets: ringOffsets};
  const levels: OffsetLevel[] = point
    ? []
    : multipoint
      ? [featureLevel]
      : line
        ? [lineLevel]
        : multiline
          ? [{offsets: featureOffsets, childOffsets: lineOffsets}, lineLevel]
          : polygon
            ? [polygonLevel, ringLevel]
            : [{offsets: featureOffsets, childOffsets: polygonOffsets}, polygonLevel, ringLevel];

  function appendList(array: NativeArray, row: number, depth: number, valid: boolean): void {
    const {offsets, childOffsets} = levels[depth];
    if (valid) {
      validateRequirement(
        ID,
        array.kind === 'list',
        'geometryColumn nesting must match the declared GeoArrow encoding'
      );
      const index = (array.offset ?? 0) + row;
      const base = Number(array.offsetBase ?? 0);
      const first = Number(array.offsets[index]) - base;
      const end = Number(array.offsets[index + 1]) - base;
      validateRequirement(
        ID,
        Number.isSafeInteger(first) &&
          Number.isSafeInteger(end) &&
          first >= 0 &&
          end >= first &&
          end <= array.child.length,
        'geometryColumn list offsets must be nondecreasing within child capacity'
      );
      for (let child = first; child < end; child++) {
        if (depth === levels.length - 1) {
          appendPosition(array.child, child);
        } else {
          validateRequirement(
            ID,
            isValidRow(array.child, child),
            'geometryColumn nested parts and rings must be nonnull'
          );
          appendList(array.child, child, depth + 1, true);
        }
      }
    }
    validateMaximumCount(ID, 'geometryColumn list count', offsets.length, MAXIMUM_GEOARROW_OFFSET);
    offsets.push(childOffsets ? childOffsets.length - 1 : positions.length / 2);
  }

  let feature = 0;
  for (const chunk of nativeChunks) {
    for (let row = 0; row < chunk.length; row++, feature++) {
      const valid = isValidRow(chunk, row);
      validity[feature] = Number(valid);
      if (point) {
        if (valid) appendPosition(chunk, row);
        else positions.push(Number.NaN, Number.NaN);
      } else if (polygon) {
        if (valid) appendList(chunk, row, 0, true);
        featureOffsets.push(polygonOffsets.length - 1);
      } else {
        appendList(chunk, row, 0, valid);
      }
    }
  }
  if (maximumAbsoluteError !== undefined) {
    validateMaximumCount(
      ID,
      'positions absolute error',
      precision.maximumAbsoluteError,
      maximumAbsoluteError
    );
  }

  const common = {
    positions: Float32Array.from(positions),
    ...(sourceIds === undefined ? {} : {sourceIds: sourceIds.slice()})
  };
  const geometry: GeoArrowHostGeometryPort =
    point || multipoint
      ? {
          kind: 'points',
          ...common,
          ...(multipoint ? {featureOffsets: Uint32Array.from(featureOffsets)} : {})
        }
      : line || multiline
        ? {
            kind: 'lines',
            ...common,
            lineOffsets: Uint32Array.from(lineOffsets),
            ...(multiline ? {featureOffsets: Uint32Array.from(featureOffsets)} : {})
          }
        : {
            kind: 'polygons',
            ...common,
            featureOffsets: Uint32Array.from(featureOffsets),
            polygonOffsets: Uint32Array.from(polygonOffsets),
            ringOffsets: Uint32Array.from(ringOffsets)
          };
  return {
    geometry,
    encoding,
    frame: {localOrigin, spatialFrame, metadata},
    precision,
    ...(producerStatus ? {producerStatus} : {}),
    sourceFeatureRows: Uint32Array.from(validity, (_, row) => sourceRowOffset + row),
    validity
  };
}
