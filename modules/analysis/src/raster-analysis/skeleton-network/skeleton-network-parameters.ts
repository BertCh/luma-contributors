// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import {
  resolveGPURasterContext,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  getGPUDatumKey,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SKELETON_NETWORK_PARAMETER_LENGTH = 10;
export const SKELETON_NETWORK_MINIMUM_SPUR_LENGTH_SLOT = 8;
export const SKELETON_NETWORK_ABSOLUTE_NORTHING_SLOT = 9;

const FLOAT32_MINIMUM_NORMAL = 2 ** -126;
const FLOAT32_MAXIMUM_DIVISION_DIVISOR = 2 ** 126;
const FLOAT32_ROUNDING_BOUND = 8 * 2 ** -24;
// Independent endpoint rounding leaves at least half a cell of separation in lattice coordinates.
const MAXIMUM_LATTICE_ERROR = 1 / 4;

export type GPURasterSkeletonNetworkParameterOptions = {
  grid: GPURasterMetadata;
  cellSizeMode?: GPURasterCellSizeMode;
  spatialContext?: GPUSpatialContext;
  /** Additional float64 origin subtracted from the affine in its declared frame. Defaults to [0, 0]. */
  localOrigin?: readonly [number, number];
  /** Remove terminal branches shorter than this value. Zero disables pruning. */
  minimumSpurLength?: number;
};

/**
 * Packs affine and spur threshold for a caller-owned float32 GPUParameterBuffer.
 * Repack with the same shape, pixel interpretation, cell size mode, spatial context and localOrigin.
 * The conservative bound on a ground step component must be at most 2^126.
 */
export function getGPURasterSkeletonNetworkParameterValues(
  options: GPURasterSkeletonNetworkParameterOptions
): Float32Array {
  return packSkeletonNetworkParameters('raster-skeleton-network', options);
}

/** Packs the exact per-frame nodata sentinel. Zero selects every otherwise-valid nonzero cell. */
export function getGPURasterSkeletonNetworkUint32ParameterValues(noDataValue = 0): Uint32Array {
  validateCapacity('raster-skeleton-network', 'noDataValue', noDataValue, 0);
  return Uint32Array.of(noDataValue);
}

export function packSkeletonNetworkParameters(
  id: string,
  {
    grid,
    cellSizeMode = 'uniform',
    spatialContext,
    localOrigin,
    minimumSpurLength = 0
  }: GPURasterSkeletonNetworkParameterOptions
): Float32Array {
  const context = resolveGPURasterContext(id, {grid, cellSizeMode, localOrigin});
  const absoluteOriginY = getAbsoluteNorthing(id, grid, cellSizeMode, spatialContext);
  validateFiniteNumber(id, 'minimumSpurLength', minimumSpurLength, 0);
  const values = new Float32Array(SKELETON_NETWORK_PARAMETER_LENGTH);
  values.set(context.parameterValues);
  values[SKELETON_NETWORK_MINIMUM_SPUR_LENGTH_SLOT] = minimumSpurLength;
  values[SKELETON_NETWORK_ABSOLUTE_NORTHING_SLOT] = absoluteOriginY;

  const [originX, originY, columnX, rowX, columnY, rowY] = values;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const lastColumn = grid.width - 1 + shift;
  const lastRow = grid.height - 1 + shift;
  const maximumX = Math.abs(originX) + Math.abs(columnX) * lastColumn + Math.abs(rowX) * lastRow;
  const maximumY = Math.abs(originY) + Math.abs(columnY) * lastColumn + Math.abs(rowY) * lastRow;
  validateFiniteNumber(id, 'grid.affine maximum absolute x relative to localOrigin', maximumX);
  validateFiniteNumber(id, 'grid.affine maximum absolute y relative to localOrigin', maximumY);
  if (cellSizeMode === 'geographic') {
    const first = absoluteOriginY + grid.affine[4] * shift;
    const last = absoluteOriginY + grid.affine[4] * lastRow;
    validateRequirement(
      id,
      Math.max(Math.abs(first), Math.abs(last)) <= 90,
      'grid.affine must place geographic cell centres within latitude [-90, 90]'
    );
  }
  if (cellSizeMode !== 'uniform') {
    validateFiniteNumber(
      id,
      'grid.affine absolute northing bound',
      Math.abs(absoluteOriginY) + Math.abs(rowY) * lastRow
    );
  }
  // The WGS84 scales are below 112,000 m/degree and 2 m per EPSG:3857 metre.
  const maximumScale =
    cellSizeMode === 'geographic' ? 112000 : cellSizeMode === 'web-mercator' ? 2 : 1;
  validateFiniteNumber(
    id,
    'grid.affine upper bound on edge lengths',
    (Math.hypot(columnX, columnY) + Math.hypot(rowX, rowY)) * context.cellCount * maximumScale
  );
  // Bound the normalizing divisor of every in-grid step, including both diagonal directions.
  const maximumGroundStepComponent =
    maximumScale *
    Math.max(
      (grid.width > 1 ? Math.abs(columnX) : 0) + (grid.height > 1 ? Math.abs(rowX) : 0),
      (grid.width > 1 ? Math.abs(columnY) : 0) + (grid.height > 1 ? Math.abs(rowY) : 0)
    );
  validateRequirement(
    id,
    maximumGroundStepComponent <= FLOAT32_MAXIMUM_DIVISION_DIVISOR,
    'grid.affine maximum ground step component must be at most 2^126 for float32 division'
  );

  // Bound conversion and evaluation error in pixel units. Account for axis-coefficient
  // underflow separately, since a subnormal coefficient may flush before multiplication.
  const errorX = maximumX * FLOAT32_ROUNDING_BOUND + 8 * FLOAT32_MINIMUM_NORMAL;
  const errorY = maximumY * FLOAT32_ROUNDING_BOUND + 8 * FLOAT32_MINIMUM_NORMAL;
  const determinant = Math.abs(columnX * rowY - rowX * columnY);
  const columnError = (Math.abs(rowY) * errorX + Math.abs(rowX) * errorY) / determinant;
  const rowError = (Math.abs(columnY) * errorX + Math.abs(columnX) * errorY) / determinant;
  validateRequirement(
    id,
    [0, 1, 3, 4].every(
      index =>
        grid.affine[index] === 0 ||
        Math.abs(Math.fround(grid.affine[index])) >= FLOAT32_MINIMUM_NORMAL
    ) &&
      Number.isFinite(Math.fround(maximumX + errorX)) &&
      Number.isFinite(Math.fround(maximumY + errorY)) &&
      Math.max(columnError, rowError) < MAXIMUM_LATTICE_ERROR,
    'grid.affine relative to localOrigin must resolve cell centres within 1/4 cell in float32'
  );
  return values;
}

/** Reads a top-level CRS identity without confusing a nested base CRS or datum with the grid CRS. */
function getWktAuthority(wellKnownText: string): string | undefined {
  try {
    for (const value of parseWKTCRS(wellKnownText).root.values) {
      if (value.type !== 'node' || !['ID', 'AUTHORITY'].includes(value.keyword.toUpperCase()))
        continue;
      const [authority, code] = value.values;
      if (authority?.type === 'string' && (code?.type === 'string' || code?.type === 'number')) {
        return `${authority.value}:${code.value}`;
      }
    }
  } catch {
    return undefined;
  }
  return undefined;
}

function getProjectionJsonAuthority(json: Readonly<Record<string, unknown>>): string | undefined {
  const identity = json['id'];
  if (!identity || typeof identity !== 'object') return undefined;
  const {authority, code} = identity as {authority?: unknown; code?: unknown};
  return typeof authority === 'string' && (typeof code === 'string' || typeof code === 'number')
    ? `${authority}:${code}`
    : undefined;
}

function getAbsoluteNorthing(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode,
  spatialContext: GPUSpatialContext | undefined
): number {
  const geographic = cellSizeMode === 'geographic';
  const resolved = resolveGPUSpatialContext(
    id,
    spatialContext ??
      (geographic
        ? {coordinateSpace: 'longitude-latitude', metric: 'ellipsoidal', units: 'meters'}
        : undefined),
    geographic
      ? {
          coordinateSpaces: ['longitude-latitude'],
          metrics: ['ellipsoidal'],
          units: ['meters'],
          edgeModels: ['linear']
        }
      : {coordinateSpaces: ['planar'], metrics: ['native'], measure: 'distance'}
  );
  validateRequirement(
    id,
    !resolved.ellipsoid,
    'spatialContext.ellipsoid must be omitted; raster ground scaling uses WGS84'
  );
  if (cellSizeMode === 'uniform') return 0;

  const accepted = geographic ? ['EPSG:4326', 'OGC:CRS84'] : ['EPSG:3857'];
  const reference = grid.coordinateReferenceSystem;
  const declarations = {
    'grid.coordinateReferenceSystem.authority': reference?.authority,
    'grid.coordinateReferenceSystem.wellKnownText':
      reference?.wellKnownText === undefined
        ? undefined
        : (getWktAuthority(reference.wellKnownText) ?? ''),
    'grid.coordinateReferenceSystem.projectionJson':
      reference?.projectionJson === undefined
        ? undefined
        : (getProjectionJsonAuthority(reference.projectionJson) ?? ''),
    'spatialContext.frame.crs': resolved.frame?.crs
  };
  for (const [path, identifier] of Object.entries(declarations)) {
    validateRequirement(
      id,
      identifier === undefined || accepted.includes(normalizeCRSIdentifier(identifier)),
      `${path} must identify ${accepted.join(' or ')} for cellSizeMode ${cellSizeMode}`
    );
  }
  validateRequirement(
    id,
    resolved.datum === undefined || getGPUDatumKey(resolved.datum) === 'EPSG:4326',
    `spatialContext.datum must identify WGS84 for cellSizeMode ${cellSizeMode}`
  );
  const frame = resolved.frame;
  validateRequirement(
    id,
    !frame ||
      (frame.kind === 'crs' &&
        frame.crs !== undefined &&
        frame.anchor !== 'projection-center' &&
        (frame.unit === undefined || frame.unit.metersPerUnit === 1) &&
        (frame.axisOrder === undefined || /^enu?$/i.test(frame.axisOrder))),
    'spatialContext.frame must identify an east/north EPSG:3857 metre frame with an optional relative storage origin'
  );
  const relative =
    frame?.anchor === 'relative-origin' || frame?.precision === 'float32-origin-relative';
  return grid.affine[5] + (relative ? (frame?.origin?.[1] ?? 0) : 0);
}
