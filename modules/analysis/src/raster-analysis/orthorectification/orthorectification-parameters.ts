// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {parseWKTCRS} from '@math.gl/geospatial/crs';
import {resolveRepresentationCRS} from '../../analysis-core/representation-contract/representation-crs';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../raster-band-utils';
import {
  GPU_RPC00B_PARAMETER_LENGTH,
  type RPC00BForwardOptions,
  type RPC00BModel
} from '../rpc-model/index';
import {
  packRPC00BLocalParameterValues,
  snapshotRPC00BModel,
  snapshotRPC00BOptions
} from '../rpc-model/rpc-model-parameters';

export const ORTHORECTIFICATION_ID = 'raster-orthorectification';

export type GPURasterOrthorectificationParameterOptions = Pick<
  RPC00BForwardOptions,
  'imageOrigin' | 'denominatorTolerance' | 'pixelInterpretation'
> & {
  model: RPC00BModel;
  elevationGrid: GPURasterMetadata;
  destinationGrid: GPURasterMetadata;
};

// Indices following the RPC block. Two-by-three affines use column step, row step, translation.
export const ORTHORECTIFICATION_PARAMETER_OFFSET = {
  elevationColumn: GPU_RPC00B_PARAMETER_LENGTH,
  elevationRow: GPU_RPC00B_PARAMETER_LENGTH + 3,
  longitudeDelta: GPU_RPC00B_PARAMETER_LENGTH + 6,
  latitudeNormalized: GPU_RPC00B_PARAMETER_LENGTH + 9,
  inverseLongitudeScale: GPU_RPC00B_PARAMETER_LENGTH + 12,
  inverseHeightScale: GPU_RPC00B_PARAMETER_LENGTH + 13,
  heightOffset: GPU_RPC00B_PARAMETER_LENGTH + 14,
  heightOffsetLow: GPU_RPC00B_PARAMETER_LENGTH + 15,
  groundOrigin: GPU_RPC00B_PARAMETER_LENGTH + 16,
  groundOriginLow: GPU_RPC00B_PARAMETER_LENGTH + 18,
  groundColumnStep: GPU_RPC00B_PARAMETER_LENGTH + 20,
  groundRowStep: GPU_RPC00B_PARAMETER_LENGTH + 22,
  groundColumnStepLow: GPU_RPC00B_PARAMETER_LENGTH + 24,
  groundRowStepLow: GPU_RPC00B_PARAMETER_LENGTH + 26
} as const;

/** Scalar float32 word count for RPC coefficients, composed affines and ground normalization. */
export const GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH = GPU_RPC00B_PARAMETER_LENGTH + 28;

function isDegreeScale(scale: unknown): boolean {
  const radiansPerDegree = Math.PI / 180;
  return (
    typeof scale === 'number' && Math.abs(scale - radiansPerDegree) <= 1e-12 * radiansPerDegree
  );
}

function resolveOrthorectificationGridCRS(
  id: string,
  name: string,
  coordinateReferenceSystem: GPURasterMetadata['coordinateReferenceSystem']
): 'WGS84' | undefined {
  if (coordinateReferenceSystem === undefined) return undefined;
  const {authority} = resolveRepresentationCRS(
    id,
    {
      id: name,
      axes: ['longitude', 'latitude'],
      units: ['degrees', 'degrees'],
      coordinateReferenceSystem
    },
    name
  );
  validateRequirement(
    id,
    authority === 'EPSG:4326' || authority === 'OGC:CRS84',
    `${name}.coordinateReferenceSystem must identify WGS84 geographic degrees (EPSG:4326 or OGC:CRS84)`
  );
  const {wellKnownText, projectionJson} = coordinateReferenceSystem;
  if (wellKnownText !== undefined) {
    const root = parseWKTCRS(wellKnownText).root;
    const nodes = root.values.filter(value => value.type === 'node');
    const coordinateSystem = nodes.find(node => node.keyword === 'CS');
    const [coordinateType, axisCount] = coordinateSystem?.values ?? [];
    const ellipsoidal =
      coordinateType?.type === 'enumeration' &&
      coordinateType.value.toLowerCase() === 'ellipsoidal' &&
      axisCount?.type === 'number' &&
      axisCount.value === 2;
    const geographicRoot = ['GEOGCS', 'GEOGCRS', 'GEOGRAPHICCRS'].includes(root.keyword);
    const geodeticRoot = ['GEODCRS', 'GEODETICCRS'].includes(root.keyword);
    validateRequirement(
      id,
      (geographicRoot && !coordinateSystem) || ((geographicRoot || geodeticRoot) && ellipsoidal),
      `${name}.coordinateReferenceSystem.wellKnownText must describe a geographic CRS with two ellipsoidal axes`
    );
    const unitNodes = nodes.flatMap(node =>
      node.keyword === 'AXIS' ? node.values.filter(value => value.type === 'node') : [node]
    );
    for (const unit of unitNodes) {
      if (unit.keyword !== 'UNIT' && unit.keyword !== 'ANGLEUNIT') continue;
      const scale = unit.values[1];
      validateRequirement(
        id,
        scale?.type === 'number' && isDegreeScale(scale.value),
        `${name}.coordinateReferenceSystem.wellKnownText must use degrees`
      );
    }
  }
  validateRequirement(
    id,
    projectionJson === undefined || projectionJson['type'] === 'GeographicCRS',
    `${name}.coordinateReferenceSystem.projectionJson must describe a geographic CRS`
  );
  const system = projectionJson?.['coordinate_system'];
  if (system !== undefined) {
    validateRequirement(
      id,
      system !== null &&
        typeof system === 'object' &&
        'subtype' in system &&
        system.subtype === 'ellipsoidal' &&
        'axis' in system &&
        Array.isArray(system.axis) &&
        system.axis.length === 2,
      `${name}.coordinateReferenceSystem.projectionJson must describe two ellipsoidal axes`
    );
    for (const axis of system.axis as unknown[]) {
      const unit =
        axis !== null && typeof axis === 'object' && 'unit' in axis ? axis.unit : undefined;
      validateRequirement(
        id,
        unit === 'degree' ||
          (unit !== null &&
            typeof unit === 'object' &&
            'type' in unit &&
            unit.type === 'AngularUnit' &&
            'conversion_factor' in unit &&
            isDegreeScale(unit.conversion_factor)),
        `${name}.coordinateReferenceSystem.projectionJson must use degrees`
      );
    }
  }
  // Both supported registry entries describe WGS84 under this operator's fixed lon/lat convention.
  return 'WGS84';
}

/** Resolve the declared ground frames in affine storage order before comparing them. @internal */
export function validateOrthorectificationGroundCRS(
  id: string,
  elevationGrid: GPURasterMetadata,
  destinationGrid: GPURasterMetadata
): void {
  const elevationCRS = resolveOrthorectificationGridCRS(
    id,
    'elevationGrid',
    elevationGrid.coordinateReferenceSystem
  );
  const destinationCRS = resolveOrthorectificationGridCRS(
    id,
    'destinationGrid',
    destinationGrid.coordinateReferenceSystem
  );
  validateRequirement(
    id,
    elevationCRS === destinationCRS,
    'elevationGrid and destinationGrid must share a coordinate reference system (both declare WGS84 geographic degrees or both omit the declaration)'
  );
}

export function validateOrthorectificationGroundGrid(id: string, grid: GPURasterMetadata): number {
  const cellCount = validateRasterGrid(id, grid);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'pixelInterpretation must be area or point'
  );
  const [longitudeColumn, longitudeRow, , latitudeColumn, latitudeRow] = grid.affine;
  const determinant = longitudeColumn * latitudeRow - longitudeRow * latitudeColumn;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'affine determinant must be finite and nonzero'
  );
  return cellCount;
}

/**
 * Packs one camera, one affine DEM and one destination affine, using binary64 for all affine
 * composition before packing. Destination and DEM affines use the camera's longitude branch,
 * longitude/latitude in degrees. `imageOrigin` is the full-image tile origin in line/sample order.
 * Pixel interpretation follows RPC00B: point centers by default, or area corners. The sampler
 * maps either convention to the centers of the packed source band.
 * Repack the complete view to change the camera, image origin, pixel interpretation or affines.
 */
export function getGPURasterOrthorectificationParameterValues(
  options: GPURasterOrthorectificationParameterOptions
): Float32Array {
  const {
    model,
    elevationGrid,
    destinationGrid,
    imageOrigin,
    denominatorTolerance,
    pixelInterpretation
  } = options;
  const id = ORTHORECTIFICATION_ID;
  validateOrthorectificationGroundGrid(`${id} elevationGrid`, elevationGrid);
  validateOrthorectificationGroundGrid(`${id} destinationGrid`, destinationGrid);
  validateOrthorectificationGroundCRS(id, elevationGrid, destinationGrid);
  const [
    longitudeColumn,
    longitudeRow,
    longitudeOrigin,
    latitudeColumn,
    latitudeRow,
    latitudeOrigin
  ] = destinationGrid.affine;
  const [
    elevationLongitudeColumn,
    elevationLongitudeRow,
    elevationLongitudeOrigin,
    elevationLatitudeColumn,
    elevationLatitudeRow,
    elevationLatitudeOrigin
  ] = elevationGrid.affine;
  const destinationCenter = destinationGrid.pixelInterpretation === 'area' ? 0.5 : 0;
  const elevationCenter = elevationGrid.pixelInterpretation === 'area' ? 0.5 : 0;
  const determinant =
    elevationLongitudeColumn * elevationLatitudeRow -
    elevationLongitudeRow * elevationLatitudeColumn;
  const longitudeStep = destinationCenter * (longitudeColumn + longitudeRow);
  const latitudeStep = destinationCenter * (latitudeColumn + latitudeRow);
  const firstLongitude = longitudeOrigin + longitudeStep;
  const firstLatitude = latitudeOrigin + latitudeStep;
  const elevationLongitudeDelta = longitudeOrigin - elevationLongitudeOrigin;
  const elevationLatitudeDelta = latitudeOrigin - elevationLatitudeOrigin;

  const values = new Float32Array(GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH);
  let camera: ReturnType<typeof snapshotRPC00BModel>;
  try {
    camera = snapshotRPC00BModel(model);
    const rpcOptions = snapshotRPC00BOptions({
      imageOrigin,
      denominatorTolerance,
      pixelInterpretation
    });
    // The interpolator addresses sample centers. Rebase before forming the local numerator so
    // rounding a corner coordinate does not lose a fraction or move a boundary sample.
    values.set(packRPC00BLocalParameterValues(camera, rpcOptions, rpcOptions.pixelShift));
  } catch (error) {
    const reason =
      error instanceof Error ? error.message.replace(/^rpc00b-forward /, '') : String(error);
    throw new Error(`${id} ${reason}`, {cause: error});
  }
  const [longitudeOffset, latitudeOffset, heightOffset] = camera.groundOffset;
  const [longitudeScale, latitudeScale, heightScale] = camera.groundScale;
  const heightHigh = Math.fround(heightOffset);
  const elevationColumn = (longitude: number, latitude: number) =>
    (elevationLatitudeRow * longitude - elevationLongitudeRow * latitude) / determinant;
  const elevationRow = (longitude: number, latitude: number) =>
    (elevationLongitudeColumn * latitude - elevationLatitudeColumn * longitude) / determinant;

  const firstLongitudeDelta = longitudeOrigin - longitudeOffset + longitudeStep;
  const getLongitudeCorrection = (delta: number) => (delta < -270 ? 360 : delta > 270 ? -360 : 0);
  const longitudeCorrection = getLongitudeCorrection(firstLongitudeDelta);
  for (const column of [0, destinationGrid.width - 1]) {
    for (const row of [0, destinationGrid.height - 1]) {
      const latitude = firstLatitude + latitudeColumn * column + latitudeRow * row;
      validateRequirement(
        id,
        latitude >= -90 && latitude <= 90,
        'destinationGrid cell center latitudes must lie in [-90, 90] degrees'
      );
      const delta = firstLongitudeDelta + longitudeColumn * column + longitudeRow * row;
      validateRequirement(
        id,
        Number.isFinite(delta) && getLongitudeCorrection(delta) === longitudeCorrection,
        'destinationGrid cell center longitudes must be finite and stay on one RPC longitude branch'
      );
    }
  }
  const mapElevationAxis = (project: typeof elevationColumn) => {
    const column = project(longitudeColumn, latitudeColumn);
    const row = project(longitudeRow, latitudeRow);
    // Apply center shifts in DEM pixel coordinates. Identical maps give unit axes and exact zero.
    const centerShift = destinationCenter * (column + row) - elevationCenter;
    return [column, row, project(elevationLongitudeDelta, elevationLatitudeDelta) + centerShift];
  };
  const residual = (value: number) => value - Math.fround(value);
  const extra = {
    elevationColumn: mapElevationAxis(elevationColumn),
    elevationRow: mapElevationAxis(elevationRow),
    longitudeDelta: [longitudeColumn, longitudeRow, firstLongitudeDelta + longitudeCorrection],
    latitudeNormalized: [
      latitudeColumn / latitudeScale,
      latitudeRow / latitudeScale,
      (latitudeOrigin - latitudeOffset + latitudeStep) / latitudeScale
    ],
    inverseLongitudeScale: [1 / longitudeScale],
    inverseHeightScale: [1 / heightScale],
    heightOffset: [heightHigh],
    heightOffsetLow: [heightOffset - heightHigh],
    groundOrigin: [Math.fround(firstLongitude), Math.fround(firstLatitude)],
    groundOriginLow: [residual(firstLongitude), residual(firstLatitude)],
    groundColumnStep: [longitudeColumn, latitudeColumn],
    groundRowStep: [longitudeRow, latitudeRow],
    groundColumnStepLow: [residual(longitudeColumn), residual(latitudeColumn)],
    groundRowStepLow: [residual(longitudeRow), residual(latitudeRow)]
  };
  for (const field of Object.keys(extra) as (keyof typeof extra)[]) {
    extra[field].forEach((value, component) => {
      validateFiniteNumber(id, `parameters.${field}[${component}]`, value);
    });
    values.set(extra[field], ORTHORECTIFICATION_PARAMETER_OFFSET[field]);
  }
  for (const field of ['inverseLongitudeScale', 'inverseHeightScale'] as const) {
    validateRequirement(
      id,
      values[ORTHORECTIFICATION_PARAMETER_OFFSET[field]] > 0,
      `parameters.${field} must be positive in float32`
    );
  }
  return values;
}
