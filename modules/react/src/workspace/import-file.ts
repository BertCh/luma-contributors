// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DataType,
  Dictionary,
  Int64,
  makeVector,
  TimeUnit,
  type Table,
  type Vector
} from 'apache-arrow';
import type {PROJJSONCRSByType} from '@math.gl/geospatial/crs';
import {CSVLoader} from '@loaders.gl/tables/csv/bundled';
import {readNumericAttribute, validateDelimitedText} from '../map/features';
import {
  collectImportColumns,
  MAXIMUM_IMPORT_ROWS,
  previewImport,
  validateImportDimensions,
  type ImportPreview
} from './import-preview';

const MAXIMUM_IMPORT_BYTES = 128 * 1024 * 1024;

export type ImportMapping = {
  delimiter?: string;
  longitude?: string;
  latitude?: string;
  epsg?: string;
};
export type ImportProgress = (fraction: number, message: string) => void;
export type ImportRequest = {file: File; mapping: ImportMapping};
export type ImportResponse =
  | {preview: ImportPreview}
  | {error: string}
  | {fraction: number; message: string};

async function projectTable(preview: ImportPreview, mapping: ImportMapping) {
  const {table} = preview;
  if (!table || !mapping.epsg || mapping.epsg === '4326') return preview;
  const east = table.columns.indexOf(table.longitude);
  const north = table.columns.indexOf(table.latitude);
  if (east === -1 || north === -1 || east === north) return preview;
  try {
    const crs = 'EPSG:' + mapping.epsg;
    const {projectionEngine} = await import('@math.gl/geospatial/projection');
    const projection = projectionEngine.createProjection({from: crs, to: 'EPSG:4326'});
    const data = table.data.map((row, index) => {
      if (!index || row.length !== table.columns.length) return row;
      const projected = [...row];
      const coordinates = [readNumericAttribute(row[east]), readNumericAttribute(row[north])];
      if (!coordinates.every(Number.isFinite)) return row;
      try {
        const [longitude, latitude] = projection.projectSync(coordinates);
        projected[east] = String(longitude);
        projected[north] = String(latitude);
      } catch {
        projected[east] = 'NaN';
      }
      return projected;
    });
    const result = previewImport({...table, data}, preview.delimiter);
    return {
      ...result,
      table,
      details: [preview.details, crs + ' → EPSG:4326'].filter(Boolean).join(' · ')
    };
  } catch (error) {
    return {
      ...preview,
      features: [],
      error:
        'Check the source EPSG code. ' + (error instanceof Error ? error.message : String(error))
    };
  }
}

function previewColumns(
  columns: string[],
  data: string[][],
  mapping: ImportMapping,
  details: string
): Promise<ImportPreview> {
  if (columns.some(name => !name.trim()) || new Set(columns).size !== columns.length)
    throw new Error('The column names must be unique and nonempty.');
  function guess(pattern: RegExp) {
    const names = columns.filter(name => pattern.test(name));
    return names.length === 1 ? names[0] : '';
  }
  return projectTable(
    {
      ...previewImport({
        columns,
        data,
        longitude: mapping.longitude ?? guess(/^(x|lon|lng|longitude)$/i),
        latitude: mapping.latitude ?? guess(/^(y|lat|latitude)$/i)
      }),
      details
    },
    mapping
  );
}

function previewXYZ(text: string, mapping: ImportMapping) {
  const comma = text.includes(',');
  const source = comma ? text : text.replace(/[ \t]+/g, ' ').replace(/^ +| +$/gm, '');
  const delimiter = comma ? ',' : ' ';
  validateDelimitedText(source, delimiter);
  const {data} = CSVLoader.parseTextSync(source, {
    csv: {
      shape: 'array-row-table',
      header: false,
      dynamicTyping: false,
      skipEmptyLines: true,
      delimitersToGuess: [delimiter]
    }
  }) as {data: string[][]};
  const first = data[0];
  if (!first || first.length < 3)
    throw new Error('Use longitude, latitude and elevation in each XYZ row.');
  const header =
    /^(x|lon|lng|longitude)$/i.test(first[0].trim()) && /^(y|lat|latitude)$/i.test(first[1].trim());
  const columns = first.map(
    (value, index) =>
      ['Longitude', 'Latitude', 'Elevation'][index] ??
      (header ? value.trim() : 'Field ' + (index + 1))
  );
  if (header) data[0] = columns;
  else data.unshift(columns);
  return previewColumns(columns, data, mapping, 'XYZ · elevation in source units');
}

function previewFeatures(features: unknown[], details: string): ImportPreview {
  validateImportDimensions(features.length, 0);
  return {...previewImport(features), details};
}

type GeographicCrs = string | PROJJSONCRSByType<'GeographicCRS'>;

function hasGeographicDegrees(crs: GeographicCrs | null): crs is GeographicCrs {
  if (crs === 'OGC:CRS84' || crs === 'EPSG:4326') return true;
  if (typeof crs !== 'object' || crs?.type !== 'GeographicCRS') return false;
  const axes = crs.coordinate_system?.axis;
  if (!Array.isArray(axes) || axes.length < 2) return false;
  const horizontal = axes.slice(0, 2);
  return (
    horizontal.some(axis => axis?.direction === 'east') &&
    horizontal.some(axis => axis?.direction === 'north') &&
    horizontal.every(({unit}) =>
      typeof unit === 'object' && unit !== null
        ? unit.type === 'AngularUnit' &&
          Math.abs((unit.conversion_factor ?? NaN) - Math.PI / 180) <= Number.EPSILON
        : unit === 'degree'
    )
  );
}

function getGeographicCrsIdentifier(crs: GeographicCrs) {
  let identifier: string | undefined;
  if (typeof crs === 'string') identifier = crs;
  else {
    const id = crs.id as {authority?: string; code?: number | string} | undefined;
    if (id?.authority && id.code != null) identifier = `${id.authority}:${id.code}`;
  }
  return identifier === 'OGC:CRS84' ? 'EPSG:4326' : identifier;
}

function haveCompatibleGeographicCrs(schema: GeographicCrs, extension: GeographicCrs) {
  // Both supported authority strings describe WGS84 in the geometry's x/y convention.
  const schemaIdentifier = getGeographicCrsIdentifier(schema);
  const extensionIdentifier = getGeographicCrsIdentifier(extension);
  if (typeof schema === 'string' || typeof extension === 'string')
    return schemaIdentifier === extensionIdentifier;
  if (schemaIdentifier && extensionIdentifier && schemaIdentifier !== extensionIdentifier)
    return false;

  function describeReference(crs: Exclude<GeographicCrs, string>) {
    return JSON.stringify(
      [crs.datum, crs.datum_ensemble, crs.deformation_models, crs.coordinate_system?.axis.slice(2)],
      (_key, value: unknown) =>
        typeof value === 'object' && value !== null && !Array.isArray(value)
          ? Object.fromEntries(
              Object.keys(value)
                .sort()
                .map(key => [key, (value as Record<string, unknown>)[key]])
            )
          : value
    );
  }
  return describeReference(schema) === describeReference(extension);
}

function validateGeometryCrs(
  schema: GeographicCrs | null | undefined,
  extension: GeographicCrs | null | undefined
) {
  if (
    (schema !== undefined && !hasGeographicDegrees(schema)) ||
    (extension !== undefined && !hasGeographicDegrees(extension))
  )
    throw new Error(
      'Convert geometry to geographic longitude and latitude in degrees before importing.'
    );
  if (
    schema !== undefined &&
    extension !== undefined &&
    !haveCompatibleGeographicCrs(schema, extension)
  )
    throw new Error(
      'Conflicting geometry CRS declarations. Specify one geographic CRS before importing.'
    );
}

function viewTimestampStorage(vector: Vector): Vector<Int64> | Vector<Dictionary<Int64>> {
  const integer = new Int64();
  const {type} = vector;
  if (!DataType.isDictionary(type))
    return makeVector(vector.data.map(chunk => chunk.clone(integer)));
  const dictionaryType = new Dictionary(integer, type.indices, type.id, type.isOrdered);
  return makeVector(
    vector.data.map(chunk => {
      const storage = chunk.clone(dictionaryType);
      if (chunk.dictionary) storage.dictionary = viewTimestampStorage(chunk.dictionary);
      return storage;
    })
  );
}

function formatArrowTimestamp(value: unknown): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
}

function createArrowCalendarReader(vector: Vector) {
  const {type} = vector;
  const valueType = DataType.isDictionary(type) ? type.dictionary : type;
  if (DataType.isDate(valueType)) return (row: number) => formatArrowTimestamp(vector.get(row));
  if (!DataType.isTimestamp(valueType)) return undefined;
  const {unit} = valueType;
  if (unit !== TimeUnit.MICROSECOND && unit !== TimeUnit.NANOSECOND)
    return (row: number) => formatArrowTimestamp(vector.get(row));
  // Arrow's numeric getter can round a fractional millisecond up before Date sees it.
  const storage = viewTimestampStorage(vector);
  const unitsPerMillisecond = unit === TimeUnit.MICROSECOND ? 1_000n : 1_000_000n;
  return (row: number) => {
    const ticks = storage.get(row);
    if (ticks == null) return null;
    const milliseconds = ticks / unitsPerMillisecond - (ticks % unitsPerMillisecond < 0n ? 1n : 0n);
    return formatArrowTimestamp(Number(milliseconds));
  };
}

async function previewArrow(table: Table, mapping: ImportMapping, format: string) {
  validateImportDimensions(table.numRows, table.numCols);
  const columns = table.schema.fields.map(field => field.name);
  const vectors = columns.map(column => table.getChild(column)!);
  const calendarReaders = vectors.map(createArrowCalendarReader);
  const metadata = table.schema.metadata.get('geo');
  const geographic = metadata ? JSON.parse(metadata) : undefined;
  const geometry = geographic
    ? table.schema.fields.find(field => field.name === geographic.primary_column)
    : table.schema.fields.find(field =>
        /^(geoarrow\.|wkb$|wkt$)/i.test(field.metadata.get('ARROW:extension:name') ?? '')
      );
  if (geographic && !geometry) throw new Error('Missing primary geometry column.');
  if (geometry) {
    const {convertGeoArrowTableToGeoJSON} = await import(
      '@loaders.gl/core/arrow-geometry/geojson-table'
    );
    const extension = geometry.metadata.get('ARROW:extension:metadata');
    validateGeometryCrs(
      geographic?.columns?.[geometry.name]?.crs,
      extension ? JSON.parse(extension)?.crs : undefined
    );
    const collection = convertGeoArrowTableToGeoJSON(table);
    for (const [column, readCalendar] of calendarReaders.entries()) {
      if (!readCalendar) continue;
      const field = columns[column];
      for (const [row, {properties}] of collection.features.entries()) {
        if (properties && Object.hasOwn(properties, field)) properties[field] = readCalendar(row);
      }
    }
    return previewFeatures(
      collection.features,
      format + ' · ' + geometry.name + ' · geographic coordinates'
    );
  }
  const data = [columns];
  for (let index = 0; index < table.numRows; index++) {
    data.push(
      vectors.map((vector, column) => {
        const readCalendar = calendarReaders[column];
        if (readCalendar) return readCalendar(index) ?? '';
        const value = vector.get(index);
        if (value == null) return '';
        if (typeof value === 'object')
          return JSON.stringify(value, (_, item) =>
            typeof item === 'bigint' ? item.toString() : item
          );
        return String(value);
      })
    );
  }
  return previewColumns(columns, data, mapping, format + ' · coordinates from columns');
}

async function previewCloud(buffer: ArrayBuffer, extension: string): Promise<ImportPreview> {
  const mesh =
    extension === 'pcd'
      ? await (await import('@loaders.gl/pointclouds/pcd/parser')).PCDLoaderWithParser.parse(
          buffer,
          {pcd: {shape: 'mesh'}}
        )
      : extension === 'ply'
        ? await (await import('@loaders.gl/pointclouds/ply/parser')).PLYLoaderWithParser.parse(
            buffer,
            {ply: {shape: 'mesh', pointCloud: true}}
          )
        : await (await import('@loaders.gl/pointclouds/las/parser')).LASLoaderWithParser.parse(
            buffer,
            {las: {shape: 'mesh', fp64: true}}
          );
  if (!('attributes' in mesh)) throw new Error('Expected point cloud coordinates.');
  const position = mesh.attributes['POSITION'];
  if (!position || position.size !== 3) throw new Error('Expected three-dimensional points.');
  const count = position.value.length / 3;
  if (count > MAXIMUM_IMPORT_ROWS)
    throw new Error('Clip the cloud to 250,000 points or fewer before import.');
  const fields = Object.entries(mesh.attributes).filter(([, attribute]) => attribute.size === 1);
  validateImportDimensions(count, fields.length + 1);
  const metadata = mesh.loader === 'las' ? mesh.loaderData.metadata : undefined;
  const keys = metadata?.geotiff?.keyDirectory?.entries;
  const code =
    keys?.find(key => key.keyId === 3072)?.value ?? keys?.find(key => key.keyId === 2048)?.value;
  let crs = typeof code === 'number' && code !== 32767 ? 'EPSG:' + code : metadata?.wkt;
  // Preserve the LAS height in its original units. Only the horizontal CRS is transformed.
  if (crs && /^\s*(COMPD_CS|COMPOUNDCRS)\s*[[(]/i.test(crs)) {
    const {parseWKTCRS, encodeWKTCRS} = await import('@math.gl/geospatial/crs');
    const description = parseWKTCRS(crs);
    const horizontal = description.root.values.find(
      value =>
        value.type === 'node' && /^(PROJCS|PROJCRS|GEOGCS|GEOGCRS|GEODCRS)$/i.test(value.keyword)
    );
    if (horizontal?.type !== 'node')
      throw new Error('No horizontal reference system in the LAS metadata.');
    crs = encodeWKTCRS({...description, root: horizontal});
  }
  if (code !== undefined && !crs)
    throw new Error('Unknown LAS projection. Convert to EPSG:4326 before importing.');
  const projection =
    crs && crs !== 'EPSG:4326'
      ? (await import('@math.gl/geospatial/projection')).projectionEngine.createProjection({
          from: crs,
          to: 'EPSG:4326'
        })
      : undefined;
  const preview: ImportPreview = {
    features: [],
    rejected: 0,
    issues: [],
    details: [
      extension.toUpperCase() + ' vertices',
      projection ? 'Reprojected to EPSG:4326' : (crs ?? 'Assuming longitude / latitude'),
      'Elevation in source units'
    ].join(' · ')
  };
  for (let index = 0; index < count; index++) {
    const coordinates = [Number(position.value[index * 3]), Number(position.value[index * 3 + 1])];
    const elevation = Number(position.value[index * 3 + 2]);
    const [longitude, latitude] = projection ? projection.projectSync(coordinates) : coordinates;
    if (!(Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90 && Number.isFinite(elevation))) {
      preview.rejected++;
      if (preview.issues.length < 4)
        preview.issues.push('Invalid point ' + (index + 1) + '. Check coordinates and elevation.');
      continue;
    }
    const properties = Object.fromEntries(
      fields.map(([key, attribute]) => {
        const value = attribute.value[index];
        return [
          key === 'classification' ? 'Classification' : key,
          typeof value === 'bigint' ? String(value) : Number.isFinite(value) ? value : null
        ];
      })
    );
    preview.features.push({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [longitude, latitude]},
      properties: {...properties, Elevation: elevation}
    });
  }
  if (!preview.features.length)
    preview.error = 'No valid points. Use longitude and latitude in decimal degrees.';
  return preview;
}

export async function readImport(
  {file, mapping}: ImportRequest,
  progress: ImportProgress
): Promise<ImportPreview> {
  if (file.size > MAXIMUM_IMPORT_BYTES)
    throw new Error('Import file exceeds 128 MiB. Split or clip the file before importing.');
  const extension = file.name.split('.').at(-1)?.toLowerCase() ?? '';
  progress(0.08, 'Reading file');
  const buffer = await file.arrayBuffer();
  progress(0.34, 'Decoding ' + (extension.toUpperCase() || 'data'));
  if (/^(tif|tiff|geotif|geotiff)$/.test(extension)) {
    return (await import('./import-raster')).importRaster(buffer);
  }
  if (/^(las|laz|pcd|ply)$/.test(extension)) return previewCloud(buffer, extension);
  if (/^(arrow|geoarrow|feather|ipc|parquet|geoparquet)$/.test(extension)) {
    const parquet = extension.endsWith('parquet');
    const table: Table = parquet
      ? await (await import('@loaders.gl/tables/parquet/bundled')).ParquetLoader.parse(buffer, {
          parquet: {shape: 'arrow', preserveBinary: true}
        })
      : ((await (
          await import('@loaders.gl/tables/arrow/parser')
        ).ArrowLoaderWithParser.parse(buffer, {arrow: {shape: 'arrow'}})) as Table);
    progress(0.68, 'Mapping columns');
    return previewArrow(table, mapping, parquet ? 'Parquet' : 'Arrow');
  }
  const text = new TextDecoder().decode(buffer);
  progress(0.58, 'Checking coordinates');
  if (/^(ndjson|geojsonl|jsonl)$/.test(extension)) {
    const {NDJSONLoaderWithParser} = await import('@loaders.gl/tables/json/ndjson-parser');
    const rows = NDJSONLoaderWithParser.parseTextSync(text, {ndjson: {shape: 'object-row-table'}});
    if (!('shape' in rows) || rows.shape !== 'object-row-table')
      throw new Error('Expected one object per line.');
    if (rows.data.some(row => row['type'] === 'Feature'))
      return previewFeatures(rows.data, 'GeoJSON Lines');
    validateImportDimensions(rows.data.length, 0);
    const columns = collectImportColumns(rows.data);
    validateImportDimensions(rows.data.length, columns.length);
    const records = rows.data.map(row =>
      columns.map(key => {
        const value = Object.hasOwn(row, key) ? row[key] : null;
        return value == null
          ? ''
          : typeof value === 'object'
            ? JSON.stringify(value)
            : String(value);
      })
    );
    return previewColumns(
      columns,
      [columns, ...records],
      mapping,
      'JSON Lines · coordinates from columns'
    );
  }
  if (extension === 'xyz') return previewXYZ(text, mapping);
  if (extension === 'wkt') {
    const {convertWKTToGeometry} = await import('@loaders.gl/core/wkt');
    const geometry = convertWKTToGeometry(text.trim(), {wkt: {crs: true}}) as
      | (NonNullable<ReturnType<typeof convertWKTToGeometry>> & {
          crs?: {properties: {name: string}};
        })
      | null;
    if (geometry?.crs) {
      if (geometry.crs.properties.name !== 'urn:ogc:def:crs:EPSG::4326')
        throw new Error('Convert WKT geometry to EPSG:4326 before importing.');
      delete geometry.crs;
    }
    return previewFeatures([{type: 'Feature', geometry, properties: {}}], 'WKT');
  }
  const preview = previewImport(text, mapping.delimiter);
  if (preview.table && mapping.longitude !== undefined && mapping.latitude !== undefined)
    return projectTable(
      previewImport(
        {...preview.table, longitude: mapping.longitude, latitude: mapping.latitude},
        preview.delimiter
      ),
      mapping
    );
  return projectTable(preview, mapping);
}
