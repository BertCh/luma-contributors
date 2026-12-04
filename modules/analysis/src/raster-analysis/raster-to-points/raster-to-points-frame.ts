// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS, type WKTCRSNode} from '@math.gl/geospatial/crs';
import {
  getGPUDatumKey,
  GPU_PLANAR_SPATIAL_CONTEXT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {createGPUSpatialFrameFromIdentifier} from '../../analysis-core/contracts/spatial-frame';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveRepresentationCRS} from '../../analysis-core/representation-contract/representation-crs';

// These degree-based geographic CRSs identify the datums used by the spatial context contract.
const GEOGRAPHIC_DATUMS = new Map([
  ['EPSG:4326', 'EPSG:4326'],
  ['OGC:CRS84', 'EPSG:4326'],
  ['EPSG:4269', 'EPSG:4269'],
  ['OGC:CRS83', 'EPSG:4269'],
  ['EPSG:4267', 'EPSG:4267'],
  ['OGC:CRS27', 'EPSG:4267'],
  ['EPSG:4258', 'EPSG:4258']
]);
const RADIANS_PER_DEGREE = Math.PI / 180;
// WKT and PROJJSON decimal unit factors are rounded when serialized.
const ANGULAR_UNIT_RELATIVE_TOLERANCE = 1e-12;

function isDegreeFactor(value: unknown): boolean {
  return (
    typeof value === 'number' &&
    Math.abs(value / RADIANS_PER_DEGREE - 1) <= ANGULAR_UNIT_RELATIVE_TOLERANCE
  );
}

function getDatumKey(datum: string): string {
  const normalized = getGPUDatumKey(normalizeCRSIdentifier(datum));
  return GEOGRAPHIC_DATUMS.get(normalized) ?? normalized;
}

function readGridCRS(id: string, metadata: GPURasterMetadata['coordinateReferenceSystem']) {
  const {
    authority: identifier,
    wellKnownText,
    projectionJson: canonicalJSON
  } = resolveRepresentationCRS(
    id,
    {
      id: 'grid',
      axes: ['x', 'y'],
      units: ['native', 'native'],
      coordinateReferenceSystem: metadata
    },
    'grid'
  );
  // The representation resolver already checked WKT syntax, root IDs and JSON identity.
  const root = wellKnownText === undefined ? undefined : parseWKTCRS(wellKnownText).root;
  const definition = wellKnownText?.trim() ?? canonicalJSON;
  const frameIdentity = identifier ?? definition;
  const frame = frameIdentity ? createGPUSpatialFrameFromIdentifier(frameIdentity) : undefined;
  const datum = identifier === undefined ? undefined : GEOGRAPHIC_DATUMS.get(identifier);
  const wktKind = root?.keyword.toUpperCase();
  const wktSystem = root?.values.find(
    value => value.type === 'node' && value.keyword.toUpperCase() === 'CS'
  );
  const wktSystemType = wktSystem?.type === 'node' ? wktSystem.values[0] : undefined;
  const ellipsoidal =
    wktSystemType?.type === 'enumeration' && wktSystemType.value.toLowerCase() === 'ellipsoidal';
  const jsonKind = metadata?.projectionJson?.['type'];
  const jsonSystem = metadata?.projectionJson?.['coordinate_system'];
  const jsonEllipsoidal =
    jsonSystem !== null &&
    typeof jsonSystem === 'object' &&
    'subtype' in jsonSystem &&
    jsonSystem.subtype === 'ellipsoidal';
  const geographic =
    datum !== undefined ||
    ellipsoidal ||
    jsonEllipsoidal ||
    jsonKind === 'GeographicCRS' ||
    ['GEOGCS', 'GEOGCRS', 'GEOGRAPHICCRS'].includes(wktKind ?? '');
  const planar =
    Boolean(frame?.unit?.metersPerUnit) ||
    jsonKind === 'ProjectedCRS' ||
    jsonKind === 'EngineeringCRS' ||
    ['PROJCS', 'PROJCRS', 'PROJECTEDCRS', 'LOCAL_CS', 'ENGCRS', 'ENGINEERINGCRS'].includes(
      wktKind ?? ''
    );
  validateRequirement(
    id,
    !(geographic && planar),
    'grid.coordinateReferenceSystem declarations must agree on coordinate space'
  );
  return {definition, frame, datum, geographic, planar, root, jsonSystem};
}

function getWktDegreeAxes(root: WKTCRSNode | undefined) {
  const isUnit = (value: WKTCRSNode['values'][number]): value is WKTCRSNode =>
    value.type === 'node' &&
    ['ANGLEUNIT', 'UNIT', 'LENGTHUNIT'].includes(value.keyword.toUpperCase());
  const commonUnit = root?.values.find(isUnit);
  const axes = root?.values.filter(
    value => value.type === 'node' && value.keyword.toUpperCase() === 'AXIS'
  );
  return [0, 1].map(index => {
    const axis = axes?.[index];
    const unit = (axis?.type === 'node' ? axis.values.find(isUnit) : undefined) ?? commonUnit;
    if (!unit) return undefined;
    const factor = unit.values[1];
    return (
      unit.keyword.toUpperCase() !== 'LENGTHUNIT' &&
      factor?.type === 'number' &&
      isDegreeFactor(factor.value)
    );
  });
}

function getJsonDegreeAxes(system: unknown) {
  const axes: readonly unknown[] =
    system !== null && typeof system === 'object' && 'axis' in system && Array.isArray(system.axis)
      ? system.axis
      : [];
  return [0, 1].map(index => {
    const axis = axes[index];
    if (!axis || typeof axis !== 'object' || !('unit' in axis)) return undefined;
    const {unit} = axis;
    if (typeof unit === 'string') return ['degree', 'degrees'].includes(unit.trim().toLowerCase());
    return (
      unit !== null &&
      typeof unit === 'object' &&
      'type' in unit &&
      unit.type === 'AngularUnit' &&
      'conversion_factor' in unit &&
      isDegreeFactor(unit.conversion_factor)
    );
  });
}

/** Resolves placement without letting a vector context relabel the grid's coordinates. @internal */
export function resolveRasterToPointsFrame(
  id: string,
  grid: GPURasterMetadata,
  context: GPUSpatialContext | undefined
) {
  const crs = readGridCRS(id, grid.coordinateReferenceSystem);
  const defaults: GPUSpatialContext = crs.geographic
    ? {coordinateSpace: 'longitude-latitude', metric: 'none', datum: crs.datum}
    : crs.frame
      ? {coordinateSpace: 'planar', metric: 'native', frame: crs.frame}
      : GPU_PLANAR_SPATIAL_CONTEXT;
  const declared = resolveGPUSpatialContext(`${id} spatialContext`, context ?? defaults, {
    coordinateSpaces: ['planar', 'longitude-latitude']
  });
  validateRequirement(
    id,
    (!crs.geographic || declared.coordinateSpace === 'longitude-latitude') &&
      (!crs.planar || declared.coordinateSpace === 'planar'),
    'spatialContext.coordinateSpace must match grid.coordinateReferenceSystem'
  );
  if (declared.coordinateSpace === 'longitude-latitude' && (crs.geographic || crs.definition)) {
    const wktDegreeAxes = getWktDegreeAxes(crs.root);
    const jsonDegreeAxes = getJsonDegreeAxes(crs.jsonSystem);
    validateRequirement(
      id,
      wktDegreeAxes.every(
        (degree, index) =>
          degree !== false &&
          jsonDegreeAxes[index] !== false &&
          (crs.datum !== undefined || degree === true || jsonDegreeAxes[index] === true)
      ),
      'grid.coordinateReferenceSystem horizontal angular units must be degrees on both axes'
    );
  }
  validateRequirement(
    id,
    crs.datum === undefined ||
      declared.datum === undefined ||
      getDatumKey(declared.datum) === crs.datum,
    `spatialContext.datum must match the grid datum (${crs.datum})`
  );
  const declaredFrame = declared.frame;
  let frame = declaredFrame;
  if (declared.coordinateSpace === 'planar' && crs.frame) {
    validateRequirement(
      id,
      !declaredFrame ||
        (declaredFrame.kind === 'crs' && declaredFrame.anchor !== 'projection-center'),
      'spatialContext.frame must describe the grid CRS with an optional relative storage origin'
    );
    const declaredCRS = declaredFrame?.crs;
    validateRequirement(
      id,
      declaredCRS === undefined ||
        normalizeCRSIdentifier(declaredCRS) === crs.frame.crs ||
        declaredCRS.trim() === crs.definition,
      `spatialContext.frame.crs (${declaredCRS}) must match grid.coordinateReferenceSystem (${crs.frame.crs})`
    );
    const gridUnit = crs.frame.unit;
    const declaredUnit = declaredFrame?.unit;
    validateRequirement(
      id,
      !gridUnit ||
        !declaredUnit ||
        (gridUnit.metersPerUnit === declaredUnit.metersPerUnit &&
          gridUnit.degreesPerUnit === declaredUnit.degreesPerUnit),
      'spatialContext.frame.unit must match the grid CRS unit scale'
    );
    frame = {...crs.frame, ...declaredFrame, crs: crs.frame.crs, unit: declaredUnit ?? gridUnit};
  }
  validateRequirement(
    id,
    frame?.precision !== 'float64-split',
    'spatialContext.frame.precision must describe float32 positions'
  );
  const relative =
    frame?.anchor === 'relative-origin' ||
    (frame?.precision === 'float32-origin-relative' && frame.anchor !== 'projection-center');
  const origin = (relative ? frame?.origin : undefined) ?? [0, 0];
  validateRequirement(
    id,
    origin.length === 2 && origin.every(Number.isFinite),
    'spatialContext.frame.origin must contain two finite storage coordinates'
  );
  const [originX, originY] = origin;
  const spatialContext =
    frame !== declaredFrame || (crs.datum !== undefined && declared.datum === undefined)
      ? resolveGPUSpatialContext(
          `${id} spatialContext`,
          {
            ...declared,
            ...(frame && {frame}),
            ...(crs.datum !== undefined && declared.datum === undefined && {datum: crs.datum})
          },
          {coordinateSpaces: ['planar', 'longitude-latitude']}
        )
      : declared;
  return {spatialContext, localOrigin: Object.freeze([originX, originY] as const)};
}
