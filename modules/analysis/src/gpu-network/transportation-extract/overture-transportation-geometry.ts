// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convertGeoArrowVectorCellToGeoJSON, getGeoMetadata} from '@loaders.gl/core/geoarrow';
import {parseJSONStringMetadata} from '@loaders.gl/core/schema';
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import type {Table} from 'apache-arrow';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {prepareGeoArrowGeometryPort} from '../../geospatial-analysis/geoarrow-ports/index';
import {EXTRACT_ID} from './overture-transportation-rules';

type Position = readonly [number, number];
type Encoding = 'geoarrow.point' | 'geoarrow.linestring';
type ReadGeometryOptions = {
  localOrigin: Position;
  maximumAbsoluteError?: number;
};

function getGeographicAuthority(crs: unknown): string | undefined {
  if (typeof crs === 'string') {
    if (crs.trimStart().startsWith('{'))
      return getGeographicAuthority(parseJSONStringMetadata(crs));
    if (!crs.includes('[') && !crs.includes('(')) return normalizeCRSIdentifier(crs);
    try {
      const root = parseWKTCRS(crs).root;
      if (!/^(GEOGCS|GEOGCRS|GEODCRS|GEOGRAPHICCRS|GEODETICCRS)$/i.test(root.keyword))
        return undefined;
      const identifier = root.values.find(
        value => value.type === 'node' && /^(ID|AUTHORITY)$/i.test(value.keyword)
      );
      if (identifier?.type === 'node') {
        const [authority, code] = identifier.values;
        if (authority?.type === 'string' && (code?.type === 'number' || code?.type === 'string')) {
          return normalizeCRSIdentifier(authority.value + ':' + code.value);
        }
      }
    } catch {
      return undefined;
    }
  } else if (
    typeof crs === 'object' &&
    crs !== null &&
    'id' in crs &&
    (!('type' in crs) || crs.type === 'GeographicCRS' || crs.type === 'GeodeticCRS')
  ) {
    const identifier = crs.id;
    if (
      typeof identifier === 'object' &&
      identifier !== null &&
      'authority' in identifier &&
      typeof identifier.authority === 'string' &&
      'code' in identifier &&
      (typeof identifier.code === 'string' || typeof identifier.code === 'number')
    ) {
      return normalizeCRSIdentifier(identifier.authority + ':' + identifier.code);
    }
  }
  return undefined;
}

function validateWGS84(column: string, crs: unknown, declaration = ''): void {
  const identifier = getGeographicAuthority(crs);
  validateRequirement(
    EXTRACT_ID,
    identifier === 'OGC:CRS84' || identifier === 'EPSG:4326',
    column + ' CRS must be known WGS84 longitude/latitude (OGC:CRS84 or EPSG:4326)' + declaration
  );
}

function validatePosition(coordinates: readonly number[], path: string): Position {
  const [longitude, latitude] = coordinates;
  validateRequirement(
    EXTRACT_ID,
    coordinates.length === 2 &&
      Number.isFinite(longitude) &&
      Number.isFinite(latitude) &&
      Math.abs(longitude) <= 180 &&
      Math.abs(latitude) <= 90,
    path + ' must contain finite longitude/latitude in [-180, 180] × [-90, 90]'
  );
  return [longitude, latitude];
}

/** Keep the packed resident layout and read the same source Arrow rows at their original precision. */
export function readTransportationGeometry(
  table: Table,
  label: 'segments' | 'connectors',
  encoding: Encoding,
  {localOrigin, maximumAbsoluteError}: ReadGeometryOptions
) {
  const footer = getGeoMetadata(table.schema.metadata)?.columns?.['geometry'];
  const field = table.schema.fields.find(candidate => candidate.name === 'geometry');
  const geometryName = label + '.geometry';
  const extension = field?.metadata.get('ARROW:extension:metadata');
  // Check both declarations independently so one authority cannot hide an incompatible CRS.
  const fieldCRS =
    extension === undefined ? undefined : parseJSONStringMetadata(extension)?.['crs'];
  if (fieldCRS !== undefined) validateWGS84(geometryName, fieldCRS, ' in the GeoArrow field');
  if (footer) {
    validateWGS84(
      geometryName,
      footer.crs === undefined ? 'OGC:CRS84' : footer.crs,
      ' in the GeoParquet footer'
    );
  }
  let port: ReturnType<typeof prepareGeoArrowGeometryPort> | undefined;
  let failure: unknown;
  try {
    // Resolve the source declarations before attaching an output frame.
    port = prepareGeoArrowGeometryPort(table, {
      geometryColumn: 'geometry',
      encoding,
      localOrigin,
      maximumAbsoluteError
    });
  } catch (error) {
    failure = error;
  }
  validateRequirement(
    EXTRACT_ID,
    port !== undefined,
    label +
      '.geometry must be compatible WGS84 GeoArrow ' +
      encoding +
      ': ' +
      (failure instanceof Error ? failure.message : String(failure))
  );
  if (fieldCRS === undefined && !footer) validateWGS84(geometryName, port.frame.metadata?.['crs']);
  const column = table.getChild('geometry');
  validateRequirement(EXTRACT_ID, column !== null, label + '.geometry must be present');
  const declaredEncoding = (
    field?.metadata.get('ARROW:extension:name') ?? footer?.encoding
  )?.toLowerCase();
  const sourceEncoding =
    declaredEncoding === 'wkb' || declaredEncoding === 'geoarrow.wkb'
      ? 'geoarrow.wkb'
      : declaredEncoding === 'wkt' || declaredEncoding === 'geoarrow.wkt'
        ? 'geoarrow.wkt'
        : encoding;

  function readSourceGeometry(row: number) {
    return convertGeoArrowVectorCellToGeoJSON(column!, row, sourceEncoding);
  }

  return {
    ...port,
    frame: {
      ...port.frame,
      spatialFrame: {
        id: 'overture-transportation-crs84',
        kind: 'crs' as const,
        crs: 'OGC:CRS84',
        anchor: 'relative-origin' as const,
        origin: [localOrigin[0], localOrigin[1]] as [number, number]
      }
    },
    readPoint(row: number): Position {
      const path = label + '[' + row + '].geometry';
      const point = readSourceGeometry(row);
      validateRequirement(EXTRACT_ID, point?.type === 'Point', path + ' must be a nonnull Point');
      return validatePosition(point.coordinates, path);
    },
    readLine(row: number): Position[] {
      const path = label + '[' + row + '].geometry';
      const line = readSourceGeometry(row);
      validateRequirement(
        EXTRACT_ID,
        line?.type === 'LineString' && line.coordinates.length >= 2,
        path + ' must be a nonnull LineString with at least two vertices'
      );
      return line.coordinates.map(coordinates => validatePosition(coordinates, path));
    }
  };
}
