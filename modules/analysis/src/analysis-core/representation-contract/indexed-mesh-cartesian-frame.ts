// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {linearUnits, parseWKTCRS, type WKTCRSNode} from '@math.gl/geospatial/crs';
import type {GPUSpatialContext} from '../contracts/spatial-context';
import {createGPUSpatialFrameFromCRS} from '../contracts/spatial-frame-crs';
import type {GPUSpatialFrameUnit} from '../contracts/spatial-frame';
import {validateRequirement} from '../kernels/gpu-contributor-utils';
import {resolveRepresentationCRS} from './representation-crs';
import type {GPURepresentationFrame} from './representation-descriptor';
import {getWKTLinearUnitFactors, WKT_ANGULAR_UNIT_NAMES} from './wkt-linear-units';

const GEOGRAPHIC_AXES = /^(?:lon|long|longitude|lng|lat|latitude)(?:$|[\s_-])/i;
// These geographic authorities also occur without unit metadata in caller frames.
const GEOGRAPHIC_AUTHORITIES = ['EPSG:4258', 'EPSG:4267', 'EPSG:4269', 'EPSG:4979'];
const WKT_HORIZONTAL_CRS = [
  'PROJCRS',
  'PROJCS',
  'PROJECTEDCRS',
  'LOCAL_CS',
  'ENGCRS',
  'ENGINEERINGCRS'
];
const JSON_HORIZONTAL_CRS = [
  'ProjectedCRS',
  'EngineeringCRS',
  'DerivedProjectedCRS',
  'DerivedEngineeringCRS'
];
const LINEAR_SCALE_REQUIRED =
  'frame.units must share one linear scale across all three axes for a static mesh consumer';

/** Checks the stored coordinates before a mesh consumer applies a Euclidean metric. */
export function validateIndexedMeshCartesianFrame(
  id: string,
  frame: GPURepresentationFrame,
  context: GPUSpatialContext
): void {
  const {authority, wellKnownText} = resolveRepresentationCRS(id, frame, 'frame');
  const spatialUnit = context.frame?.unit;
  const authorityUnit =
    authority === undefined ? undefined : createGPUSpatialFrameFromCRS(authority).unit;
  const projectionJson = frame.coordinateReferenceSystem?.projectionJson;
  const hasProjectionDefinition =
    projectionJson !== undefined &&
    (projectionJson['type'] !== undefined || projectionJson['coordinate_system'] !== undefined);
  const wktScales =
    wellKnownText === undefined ? undefined : getCartesianWKTScales(id, wellKnownText);
  const jsonScales =
    projectionJson && hasProjectionDefinition
      ? getCartesianProjectionJSONScales(id, projectionJson)
      : undefined;
  validateRequirement(
    id,
    frame.axes.every(axis => !GEOGRAPHIC_AXES.test(axis.trim())),
    'frame.axes must describe Cartesian coordinates for a static mesh consumer'
  );
  validateRequirement(
    id,
    authorityUnit?.degreesPerUnit === undefined &&
      spatialUnit?.degreesPerUnit === undefined &&
      !GEOGRAPHIC_AUTHORITIES.includes(authority ?? '') &&
      (wellKnownText === undefined || wktScales !== undefined) &&
      (!hasProjectionDefinition || jsonScales !== undefined) &&
      (authority === undefined ||
        authorityUnit?.metersPerUnit !== undefined ||
        isLinearScale(spatialUnit?.metersPerUnit) ||
        wktScales !== undefined ||
        jsonScales !== undefined),
    'frame.coordinateReferenceSystem must identify Cartesian coordinates with linear units'
  );

  const contextScale =
    context.units === 'meters' ? 1 : context.units === 'kilometers' ? 1000 : undefined;
  // Every supplied axis must agree. Storage permutations have no bearing on scale equality.
  const declaredScales = [
    authorityUnit?.metersPerUnit,
    spatialUnit?.metersPerUnit,
    contextScale,
    ...(wktScales ?? []),
    ...(jsonScales ?? [])
  ];
  const declaredScale = declaredScales.find(scale => scale !== undefined);
  const scales = frame.units.map(unit => getAxisScale(unit, spatialUnit, declaredScale));
  const [firstScale] = scales;
  validateRequirement(
    id,
    firstScale !== undefined &&
      scales.every(scale => sameAxisScale(scale, firstScale)) &&
      declaredScales.every(scale => scale === undefined || sameAxisScale(scale, firstScale)),
    LINEAR_SCALE_REQUIRED
  );
}

function getAxisScale(
  unit: string,
  spatialUnit: GPUSpatialFrameUnit | undefined,
  declaredScale: number | undefined
): number | 'native' | 'sample-index' | undefined {
  const name = unit.trim().toLowerCase();
  if (WKT_ANGULAR_UNIT_NAMES.test(name)) return undefined;
  if (name === 'native') return declaredScale ?? 'native';
  if (name === 'sample-index') return 'sample-index';
  const recognized = getNamedLinearScale(name);
  if (recognized !== undefined) return recognized;
  return typeof spatialUnit?.name === 'string' &&
    spatialUnit.name.trim().toLowerCase() === name &&
    isLinearScale(spatialUnit.metersPerUnit)
    ? spatialUnit.metersPerUnit
    : undefined;
}

function getNamedLinearScale(unit: string): number | undefined {
  const name = unit
    .trim()
    .toLowerCase()
    .replace(/metre(s)?$/, 'meter$1')
    .replace(/meter$/, 'meters')
    .replace(/\bfoot$/, 'feet')
    .replace(/\s+/g, '-');
  if (Object.hasOwn(linearUnits, name)) return linearUnits[name].metersPerUnit;
  return Object.values(linearUnits).find(known => known.name === name)?.metersPerUnit;
}

function isLinearScale(scale: unknown): scale is number {
  return typeof scale === 'number' && Number.isFinite(scale) && scale > 0;
}

function sameAxisScale(first: unknown, second: unknown): boolean {
  if (isLinearScale(first) && isLinearScale(second)) {
    // Equivalent authority and WKT decimal factors can differ by a few float64 roundoff bits.
    return Math.abs(first - second) <= 4 * Number.EPSILON * Math.max(first, second);
  }
  return (first === 'native' || first === 'sample-index') && first === second;
}

function getCartesianWKTScales(id: string, wellKnownText: string): number[] | undefined {
  const {root} = parseWKTCRS(wellKnownText);
  const keyword = root.keyword.toUpperCase();
  if (keyword === 'COMPOUNDCRS' || keyword === 'COMPD_CS') {
    const [, horizontal, vertical, ...metadata] = root.values;
    if (
      horizontal?.type !== 'node' ||
      vertical?.type !== 'node' ||
      !WKT_HORIZONTAL_CRS.includes(horizontal.keyword.toUpperCase()) ||
      !['VERTCRS', 'VERTICALCRS', 'VERT_CS'].includes(vertical.keyword.toUpperCase()) ||
      metadata.some(value => value.type === 'node' && /(?:CRS|_CS)$/i.test(value.keyword))
    ) {
      return undefined;
    }
    const horizontalScales = getWKTAxisScales(id, horizontal, 'cartesian', [2]);
    const verticalScales = getWKTAxisScales(id, vertical, 'vertical', [1]);
    return horizontalScales && verticalScales && [...horizontalScales, ...verticalScales];
  }
  if (WKT_HORIZONTAL_CRS.includes(keyword) || keyword === 'GEOCCS') {
    return getWKTAxisScales(id, root, 'cartesian', [2, 3]);
  }
  if (['GEODCRS', 'GEODETICCRS'].includes(keyword) && getWKTNodes(root, 'CS').length === 1) {
    return getWKTAxisScales(id, root, 'cartesian', [3]);
  }
  return undefined;
}

function getWKTNodes(root: WKTCRSNode, keyword: string): WKTCRSNode[] {
  return root.values.filter(
    (value): value is WKTCRSNode => value.type === 'node' && value.keyword.toUpperCase() === keyword
  );
}

function getWKTAxisScales(
  id: string,
  root: WKTCRSNode,
  expectedSubtype: string,
  allowedDimensions: readonly number[]
): number[] | undefined {
  const [coordinateSystem] = getWKTNodes(root, 'CS');
  const axes = getWKTNodes(root, 'AXIS');
  if (coordinateSystem) {
    const [subtype, dimensions] = coordinateSystem.values;
    if (
      (subtype?.type !== 'string' && subtype?.type !== 'enumeration') ||
      subtype.value.toLowerCase() !== expectedSubtype ||
      dimensions?.type !== 'number' ||
      !allowedDimensions.includes(dimensions.value) ||
      (axes.length > 0 && axes.length !== dimensions.value)
    ) {
      return undefined;
    }
  } else if (axes.length > 0 && !allowedDimensions.includes(axes.length)) {
    return undefined;
  }
  // The base CRS, datum and conversion can have angular or other units. They describe a
  // transformation or reference model, so only inspect the stored CRS and its direct axes.
  return getWKTLinearUnitFactors(
    id,
    root,
    'frame.coordinateReferenceSystem.wellKnownText axis units must have finite positive linear factors'
  );
}

function getCartesianProjectionJSONScales(
  id: string,
  projectionJson: Readonly<Record<string, unknown>>
): number[] | undefined {
  const {type, components} = projectionJson;
  if (type === 'CompoundCRS') {
    if (!Array.isArray(components) || components.length !== 2) return undefined;
    const [horizontal, vertical]: unknown[] = components;
    if (
      !isRecord(horizontal) ||
      typeof horizontal['type'] !== 'string' ||
      !JSON_HORIZONTAL_CRS.includes(horizontal['type']) ||
      !isRecord(vertical) ||
      (vertical['type'] !== 'VerticalCRS' && vertical['type'] !== 'DerivedVerticalCRS')
    ) {
      return undefined;
    }
    const horizontalScales = getProjectionJSONAxisScales(id, horizontal, 'cartesian', [2]);
    const verticalScales = getProjectionJSONAxisScales(id, vertical, 'vertical', [1]);
    return horizontalScales && verticalScales && [...horizontalScales, ...verticalScales];
  }
  if (
    typeof type === 'string' &&
    (JSON_HORIZONTAL_CRS.includes(type) || type === 'GeocentricCRS')
  ) {
    return getProjectionJSONAxisScales(id, projectionJson, 'cartesian', [2, 3]);
  }
  const coordinateSystem = projectionJson['coordinate_system'];
  if (
    type === 'GeodeticCRS' &&
    isRecord(coordinateSystem) &&
    coordinateSystem['subtype'] === 'Cartesian'
  ) {
    return getProjectionJSONAxisScales(id, projectionJson, 'cartesian', [3]);
  }
  return undefined;
}

function getProjectionJSONAxisScales(
  id: string,
  projectionJson: Readonly<Record<string, unknown>>,
  expectedSubtype: string,
  allowedDimensions: readonly number[]
): number[] | undefined {
  const {coordinate_system: coordinateSystem} = projectionJson;
  if (coordinateSystem === undefined) return [];
  if (!isRecord(coordinateSystem)) return undefined;
  const {axis, subtype} = coordinateSystem;
  if (
    subtype !== undefined &&
    (typeof subtype !== 'string' || subtype.toLowerCase() !== expectedSubtype)
  ) {
    return undefined;
  }
  if (axis === undefined) return [];
  if (!Array.isArray(axis) || !allowedDimensions.includes(axis.length) || !axis.every(isRecord)) {
    return undefined;
  }
  return axis.flatMap(({unit}) => {
    if (unit === undefined) return [];
    const scale = getProjectionJSONUnitScale(unit);
    validateRequirement(
      id,
      isLinearScale(scale),
      'frame.coordinateReferenceSystem.projectionJson axis units must have finite positive linear factors'
    );
    return [scale];
  });
}

function getProjectionJSONUnitScale(unit: unknown): unknown {
  if (typeof unit === 'string') return getNamedLinearScale(unit);
  if (!isRecord(unit)) return undefined;
  const {type, name, conversion_factor: factor} = unit;
  if (type !== 'LinearUnit' || typeof name !== 'string' || WKT_ANGULAR_UNIT_NAMES.test(name.trim()))
    return undefined;
  return factor === undefined ? getNamedLinearScale(name) : factor;
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
