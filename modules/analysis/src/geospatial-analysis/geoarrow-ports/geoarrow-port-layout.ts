// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GeoArrowBuilderEncoding} from '@loaders.gl/core/geoarrow';
import type {GPUSpatialFrame} from '../../analysis-core/contracts/spatial-context';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type GeoArrowPortEncoding = Exclude<GeoArrowBuilderEncoding, 'geoarrow.box'>;

/** Canonical geometry port fields as packed CPU arrays before upload or after readback. */
export type GeoArrowHostGeometryPort = {
  positions: Float32Array;
  sourceIds?: Uint32Array;
} & (
  | {kind: 'points'; featureOffsets?: Uint32Array}
  | {kind: 'lines'; lineOffsets: Uint32Array; featureOffsets?: Uint32Array}
  | {
      kind: 'polygons';
      featureOffsets: Uint32Array;
      polygonOffsets: Uint32Array;
      ringOffsets: Uint32Array;
    }
);

/** Stored XY is source XY minus localOrigin, in the same axes and units. */
export type GeoArrowPortFrame = {
  localOrigin: readonly [number, number];
  spatialFrame?: GPUSpatialFrame;
  /** Geometry extension metadata in the absolute source frame. */
  metadata?: Readonly<Record<string, unknown>>;
};

/** Precision of the boundary conversion, in input coordinate units. */
export type GeoArrowPortPrecision = {
  /** Number of finite ordinate occurrences changed by float32 rounding of the relative value. */
  roundedCoordinateCount: number;
  /** Distinct original XY tuples beyond the first per stored XY tuple. */
  collapsedPositionCount: number;
  maximumLocalError: number;
  /** Maximum ordinate error after adding the origin to a stored coordinate in binary64. */
  maximumAbsoluteError: number;
};

export const GEOARROW_PORT_ENCODINGS = [
  'geoarrow.point',
  'geoarrow.multipoint',
  'geoarrow.linestring',
  'geoarrow.multilinestring',
  'geoarrow.polygon',
  'geoarrow.multipolygon'
] as const satisfies readonly GeoArrowPortEncoding[];

// Native GeoArrow output uses signed 32-bit List offsets.
export const MAXIMUM_GEOARROW_OFFSET = 0x7fffffff;
export const GEOARROW_GEOMETRY_STATUS_METADATA = 'luma-contributors:geometry-status';

export type GeoArrowOffsetName =
  | 'featureOffsets'
  | 'lineOffsets'
  | 'polygonOffsets'
  | 'ringOffsets';

type GeometryStatusName = keyof GPUGeneratedGeometryStatusPort;

const GEOMETRY_STATUS_NAMES = Object.keys({
  count: true,
  requiredCount: true,
  complete: true,
  overflow: true,
  candidateOverflow: true,
  uncertainCount: true,
  unresolvedCount: true,
  invalidCount: true,
  iterationCount: true,
  converged: true,
  iterationLimitReached: true,
  approximation: true,
  vertexCount: true,
  requiredVertexCount: true,
  ringCount: true,
  requiredRingCount: true
} satisfies Record<GeometryStatusName, true>) as GeometryStatusName[];

/** Captures supported prototype getters and any additional enumerable producer evidence. */
export function captureGeoArrowStatus<Value>(
  source: Partial<Record<GeometryStatusName, Value>> | undefined
): Partial<Record<GeometryStatusName, Value>> {
  const entries: [GeometryStatusName, Value][] = [];
  if (source) {
    const names = new Set([
      ...GEOMETRY_STATUS_NAMES,
      ...(Object.keys(source) as GeometryStatusName[])
    ]);
    for (const name of names) {
      const value = source[name];
      if (value !== undefined) entries.push([name, value]);
    }
  }
  return Object.fromEntries(entries);
}

export function selectGeoArrowPortEncoding(
  id: string,
  geometry: GeoArrowHostGeometryPort,
  requested: GeoArrowPortEncoding | undefined
): GeoArrowPortEncoding {
  const naturalEncoding =
    geometry.kind === 'points'
      ? geometry.featureOffsets
        ? 'geoarrow.multipoint'
        : 'geoarrow.point'
      : geometry.kind === 'lines'
        ? geometry.featureOffsets
          ? 'geoarrow.multilinestring'
          : 'geoarrow.linestring'
        : 'geoarrow.multipolygon';
  validateRequirement(
    id,
    requested === undefined ||
      requested === naturalEncoding ||
      (geometry.kind === 'points' && requested === 'geoarrow.point') ||
      (geometry.kind === 'lines' && requested === 'geoarrow.linestring') ||
      (geometry.kind === 'polygons' && requested === 'geoarrow.polygon'),
    'encoding must match the geometry port kind and its featureOffsets'
  );
  return requested ?? naturalEncoding;
}

type GeometryTopology<Offsets> =
  | {kind: 'points'; featureOffsets?: Offsets}
  | {kind: 'lines'; featureOffsets?: Offsets; lineOffsets: Offsets}
  | {kind: 'polygons'; featureOffsets: Offsets; polygonOffsets: Offsets; ringOffsets: Offsets};

export function getGeoArrowOffsetLevels<Offsets>(
  geometry: GeometryTopology<Offsets>
): readonly (readonly [GeoArrowOffsetName, Offsets])[] {
  if (geometry.kind === 'polygons') {
    return [
      ['featureOffsets', geometry.featureOffsets],
      ['polygonOffsets', geometry.polygonOffsets],
      ['ringOffsets', geometry.ringOffsets]
    ];
  }
  const feature = geometry.featureOffsets;
  if (geometry.kind === 'lines') {
    return feature === undefined
      ? [['lineOffsets', geometry.lineOffsets]]
      : [
          ['featureOffsets', feature],
          ['lineOffsets', geometry.lineOffsets]
        ];
  }
  return feature === undefined ? [] : [['featureOffsets', feature]];
}

export function getGeoArrowOrigin(
  id: string,
  localOrigin: readonly [number, number] | undefined,
  spatialFrame: GPUSpatialFrame | undefined
): [number, number] {
  const isRelative =
    spatialFrame?.anchor === 'relative-origin' ||
    (spatialFrame?.anchor === undefined && spatialFrame?.precision === 'float32-origin-relative');
  const frameOrigin = isRelative ? (spatialFrame?.origin ?? [0, 0]) : undefined;
  const origin = localOrigin ?? frameOrigin ?? [0, 0];
  validateRequirement(
    id,
    origin.length === 2 && Number.isFinite(origin[0]) && Number.isFinite(origin[1]),
    'localOrigin must contain two finite XY coordinates'
  );
  if (spatialFrame) {
    validateRequirement(
      id,
      isRelative
        ? frameOrigin !== undefined && frameOrigin[0] === origin[0] && frameOrigin[1] === origin[1]
        : origin[0] === 0 && origin[1] === 0,
      'frame must declare the same relative-origin as localOrigin when translating XY'
    );
  }
  return [origin[0], origin[1]];
}

export function validateGeoArrowOffsets(
  id: string,
  name: GeoArrowOffsetName,
  offsets: Uint32Array,
  count: number,
  childCapacity: number
): number {
  validateCapacity(id, name + ' live parent count', count, 0, offsets.length - 1);
  validateRequirement(id, offsets[0] === 0, name + ' must start at zero');
  const terminal = offsets[count];
  validateCapacity(
    id,
    name + ' terminal',
    terminal,
    0,
    Math.min(childCapacity, MAXIMUM_GEOARROW_OFFSET)
  );
  for (let row = 1; row <= count; row++) {
    validateRequirement(
      id,
      offsets[row] >= offsets[row - 1] && offsets[row] <= terminal,
      name + ' must be nondecreasing within its live child prefix'
    );
  }
  return terminal;
}
