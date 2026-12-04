// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  linearUnits,
  normalizeCRSIdentifier,
  parseWKTCRS,
  type WKTCRSNode
} from '@math.gl/geospatial/crs';
import type {LASMetadata} from '@loaders.gl/pointclouds/las';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {snapshotConstructionSpatialContext} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getWKTLinearUnitFactors} from '../../analysis-core/representation-contract/wkt-linear-units';

export type LASCoordinateTriple = readonly [number, number, number];

/** Caller declares the linear units of all three stored axes, including elevation. */
export type LASPointCloudSpatialContext = GPUSpatialContext & {
  axisMetersPerUnit: LASCoordinateTriple;
};

// GeoTIFF 1.1 configuration, projected CRS and vertical unit keys.
const MODEL_TYPE_KEY = 1024;
const PROJECTED_CRS_KEY = 3072;
const PROJECTED_LINEAR_UNITS_KEY = 3076;
const PROJECTED_LINEAR_UNIT_SIZE_KEY = 3077;
const VERTICAL_UNITS_KEY = 4099;
const GEOTIFF_USER_DEFINED = 32767;
const GEOTIFF_LINEAR_UNITS = new Map([
  [9001, linearUnits['m']],
  [9002, linearUnits['ft']],
  [9003, linearUnits['us-ft']]
]);

// A frameless source without a registry identity gets an identity scoped to its prepared context.
let nextAnonymousFrame = 0;

export function isFiniteLASTriple(values: unknown): values is LASCoordinateTriple {
  return (
    Array.isArray(values) &&
    values.length === 3 &&
    [values[0], values[1], values[2]].every(Number.isFinite)
  );
}

/** Check the caller's Cartesian declaration against any coordinate units declared by the file. */
export function resolveLASPointCloudSpatialContext(
  id: string,
  declaration: LASPointCloudSpatialContext | undefined,
  sourceWKT: string | undefined,
  geotiff?: LASMetadata['geotiff']
): Readonly<{spatialContext: GPUSpatialContext; metersPerUnit: number}> {
  validateRequirement(
    id,
    declaration != null,
    'spatialContext must declare Cartesian XYZ with one common linear unit'
  );
  validateRequirement(
    id,
    declaration.coordinateSpace === 'planar',
    'spatialContext.coordinateSpace must be planar Cartesian XYZ'
  );
  const spatialContext = resolveGPUSpatialContext(id, declaration, {
    coordinateSpaces: ['planar'],
    metrics: ['native']
  });
  const axes = declaration.axisMetersPerUnit;
  validateRequirement(
    id,
    isFiniteLASTriple(axes) && axes[0] > 0 && axes[0] === axes[1] && axes[0] === axes[2],
    'spatialContext.axisMetersPerUnit must contain three equal, finite positive linear factors'
  );
  const metersPerUnit = axes[0];
  const frame = spatialContext.frame;
  const declaredIdentifier = frame?.crs && getAuthorityIdentifier(frame.crs);
  const identifiers = [
    ...(sourceWKT === undefined ? [] : validateLASWKT(id, sourceWKT, metersPerUnit)),
    validateLASGeoKeys(id, geotiff, metersPerUnit)
  ].filter(identifier => identifier !== undefined);
  const [sourceIdentifier] = identifiers;
  validateRequirement(
    id,
    identifiers.every(identifier => identifier === sourceIdentifier) &&
      (!sourceIdentifier || !declaredIdentifier || sourceIdentifier === declaredIdentifier),
    'loaderData.metadata horizontal CRS identifiers must agree with spatialContext.frame.crs'
  );
  const registryIdentifier = declaredIdentifier || sourceIdentifier;
  const registryUnit = registryIdentifier
    ? getKnownGPUSpatialFrameUnit(registryIdentifier)
    : undefined;
  validateRequirement(
    id,
    (spatialContext.units !== 'meters' || metersPerUnit === 1) &&
      [frame?.unit, registryUnit].every(
        unit =>
          unit?.degreesPerUnit === undefined &&
          (unit?.metersPerUnit === undefined || sameUnit(unit.metersPerUnit, metersPerUnit))
      ),
    'spatialContext.axisMetersPerUnit must agree with its declared frame and result units'
  );
  return {
    spatialContext:
      !frame && sourceIdentifier
        ? snapshotConstructionSpatialContext({
            ...spatialContext,
            frame: {id: sourceIdentifier, kind: 'crs', crs: sourceIdentifier}
          })
        : spatialContext,
    metersPerUnit
  };
}

/** Resolve the origin of stored XYZ and publish the exact same XY translation in its context. */
export function defineLASPointCloudStorage(
  id: string,
  context: Readonly<{spatialContext: GPUSpatialContext; metersPerUnit: number}>,
  defaultOrigin: LASCoordinateTriple,
  suppliedOrigin?: LASCoordinateTriple
) {
  const {spatialContext, metersPerUnit} = context;
  const frame = spatialContext.frame;
  const relative =
    frame?.anchor === 'relative-origin' ||
    (frame?.precision === 'float32-origin-relative' && frame.anchor !== 'projection-center');
  // Local projections use their single origin slot for the projection center, not translation.
  const retainsProjectionCenter =
    frame && (frame.kind !== 'crs' || frame.anchor === 'projection-center');
  const fixedXY = relative
    ? (frame?.origin ?? [0, 0])
    : retainsProjectionCenter
      ? [0, 0]
      : undefined;
  validateRequirement(
    id,
    !fixedXY || (fixedXY.length === 2 && fixedXY.every(Number.isFinite)),
    'spatialContext.frame.origin must contain finite XY coordinates'
  );
  validateRequirement(
    id,
    !fixedXY ||
      !suppliedOrigin ||
      (fixedXY[0] === suppliedOrigin[0] && fixedXY[1] === suppliedOrigin[1]),
    'origin XY must match the storage origin required by spatialContext.frame'
  );
  const [originX, originY] = fixedXY ?? suppliedOrigin ?? defaultOrigin;
  const origin = Object.freeze([
    originX,
    originY,
    suppliedOrigin?.[2] ?? defaultOrigin[2]
  ] as const);
  if (!relative && retainsProjectionCenter) return {origin, ...context};

  return {
    origin,
    metersPerUnit,
    spatialContext: snapshotConstructionSpatialContext({
      ...spatialContext,
      frame: {
        id: frame?.id ?? `las-cartesian:${++nextAnonymousFrame}`,
        kind: 'crs',
        unit: {name: metersPerUnit === 1 ? 'meters' : 'native', metersPerUnit},
        ...frame,
        origin: [originX, originY],
        anchor: 'relative-origin',
        precision: 'float32-origin-relative'
      }
    })
  };
}

function validateLASWKT(id: string, sourceWKT: string, metersPerUnit: number): string[] {
  let root: WKTCRSNode | undefined;
  try {
    root = parseWKTCRS(sourceWKT).root;
  } catch {
    // Report the invalid metadata at the adapter boundary.
  }
  validateRequirement(id, root !== undefined, 'loaderData.metadata.wkt must be valid CRS WKT');
  const compound = ['COMPD_CS', 'COMPOUNDCRS'].includes(root.keyword.toUpperCase());
  const horizontal = compound ? root.values[1] : root;
  const vertical = compound ? root.values[2] : undefined;
  validateRequirement(
    id,
    horizontal?.type === 'node' &&
      ['PROJCS', 'PROJCRS', 'PROJECTEDCRS', 'LOCAL_CS', 'ENGCRS', 'ENGINEERINGCRS'].includes(
        horizontal.keyword.toUpperCase()
      ) &&
      (!compound ||
        (vertical?.type === 'node' &&
          ['VERT_CS', 'VERTCRS', 'VERTICALCRS'].includes(vertical.keyword.toUpperCase()))),
    'loaderData.metadata.wkt must describe projected or local Cartesian XYZ with optional vertical CRS'
  );
  const horizontalSystem = horizontal.values.find(
    (value): value is WKTCRSNode => value.type === 'node' && value.keyword.toUpperCase() === 'CS'
  );
  const systemType = horizontalSystem?.values[0];
  validateRequirement(
    id,
    !horizontalSystem ||
      (systemType?.type === 'enumeration' && systemType.value.toLowerCase() === 'cartesian'),
    'loaderData.metadata.wkt must declare a Cartesian horizontal coordinate system'
  );
  validateWKTUnits(id, horizontal, metersPerUnit);
  if (vertical?.type === 'node') validateWKTUnits(id, vertical, metersPerUnit);
  return horizontal.values.flatMap(value => {
    if (value.type !== 'node' || !['AUTHORITY', 'ID'].includes(value.keyword.toUpperCase())) {
      return [];
    }
    const [authority, code] = value.values;
    if (authority?.type !== 'string' || (code?.type !== 'number' && code?.type !== 'string')) {
      return [];
    }
    const identifier = getAuthorityIdentifier(`${authority.value}:${code.value}`);
    return identifier ? [identifier] : [];
  });
}

function getAuthorityIdentifier(text: string): string | undefined {
  const identifier = normalizeCRSIdentifier(text);
  return /^[A-Za-z][A-Za-z0-9_-]*:[A-Za-z0-9_.-]+$/.test(identifier) ? identifier : undefined;
}

function validateLASGeoKeys(
  id: string,
  geotiff: LASMetadata['geotiff'],
  metersPerUnit: number
): string | undefined {
  const entries = geotiff?.keyDirectory?.entries;
  if (!entries) return undefined;
  const modelType = entries.find(entry => entry.keyId === MODEL_TYPE_KEY)?.value;
  validateRequirement(
    id,
    modelType === undefined ||
      modelType === 0 ||
      modelType === 1 ||
      modelType === GEOTIFF_USER_DEFINED,
    'loaderData.metadata.geotiff model type must describe projected Cartesian coordinates'
  );
  const projectedUnitSize = entries.find(
    entry => entry.keyId === PROJECTED_LINEAR_UNIT_SIZE_KEY
  )?.value;
  for (const {keyId, value} of entries) {
    if (keyId === PROJECTED_LINEAR_UNIT_SIZE_KEY && value !== undefined) {
      validateRequirement(
        id,
        typeof value === 'number' && sameUnit(value, metersPerUnit),
        'loaderData.metadata.geotiff projected unit size must agree with spatialContext.axisMetersPerUnit'
      );
    }
    if (
      (keyId === PROJECTED_LINEAR_UNITS_KEY || keyId === VERTICAL_UNITS_KEY) &&
      value !== undefined &&
      value !== 0
    ) {
      const factor =
        typeof value === 'number' ? GEOTIFF_LINEAR_UNITS.get(value)?.metersPerUnit : undefined;
      validateRequirement(
        id,
        (factor !== undefined && sameUnit(factor, metersPerUnit)) ||
          (keyId === PROJECTED_LINEAR_UNITS_KEY &&
            value === GEOTIFF_USER_DEFINED &&
            typeof projectedUnitSize === 'number' &&
            sameUnit(projectedUnitSize, metersPerUnit)),
        'loaderData.metadata.geotiff linear units must be supported and agree with spatialContext.axisMetersPerUnit'
      );
    }
  }
  const code = entries.find(entry => entry.keyId === PROJECTED_CRS_KEY)?.value;
  // EPSG codes occupy the standard GeoTIFF range; the user-defined and private ranges have no EPSG identity.
  return typeof code === 'number' &&
    Number.isInteger(code) &&
    code >= 1024 &&
    code < GEOTIFF_USER_DEFINED
    ? `EPSG:${code}`
    : undefined;
}

function validateWKTUnits(id: string, system: WKTCRSNode, metersPerUnit: number): void {
  const message =
    'loaderData.metadata.wkt axis units must agree with spatialContext.axisMetersPerUnit';
  const factors = getWKTLinearUnitFactors(id, system, message);
  validateRequirement(
    id,
    factors.every(factor => sameUnit(factor, metersPerUnit)),
    message
  );
}

function sameUnit(first: number, second: number): boolean {
  return (
    Number.isFinite(first) &&
    first > 0 &&
    Math.abs(first - second) <= 4 * Number.EPSILON * Math.max(first, second)
  );
}
