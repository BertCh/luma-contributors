// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier} from '@math.gl/geospatial/crs';
import {normalizeCRS, TypeScriptCRSError} from '@math.gl/geospatial/projection';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  validateFiniteNumber,
  validateOption,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export type GPUTerrainDEMRegistrationModel = 'horizontal' | 'nuth-kaab' | 'tilt';

export type GPUTerrainDEMRegistrationOptions = {
  model: GPUTerrainDEMRegistrationModel;
  /**
   * Optional packed scalar. Horizontal search spacing defaults to 0.5 pixels. Nuth–Kääb
   * convergence tolerance defaults to 0.001 pixels. The tilt model takes no parameter view.
   */
  parameters?: GraphDataView<'float32'>;
  /** Nuth–Kääb updates only. Default 10. Zero publishes the initial alignment. */
  maximumIterations?: number;
};

export type GPUTerrainDEMRegistrationStatus = {
  /** A usable correction and at least one valid destination-domain difference. */
  validity?: GPUStatusScalar;
} & Pick<GPUIterationStatusPort, 'converged' | 'iterationCount' | 'iterationLimitReached'> &
  Pick<GPUCompletenessStatusPort, 'complete'> &
  Pick<GPUApproximationStatusPort, 'approximation'>;

/** Limits search sampling to a 5 x 5 grid within eight pixels of the origin on either axis. */
export const DEM_REGISTRATION_HORIZONTAL_SPACING = {
  minimum: 0.03125,
  maximum: 4,
  defaultValue: 0.5
} as const;

/** Float32 pixel tolerance with a positive lower bound for a meaningful stopping criterion. */
export const DEM_REGISTRATION_NUTH_KAAB_TOLERANCE = {
  minimum: Math.fround(0.000001),
  maximum: 1,
  defaultValue: 0.001
} as const;

/** Bounds bitonic sort cost and the precision of float32 normalized pixel coordinates. */
export const DEM_REGISTRATION_MAXIMUM_CELL_COUNT = 65536;
/** Bounds the graph compiled for subpixel refinement. */
export const DEM_REGISTRATION_MAXIMUM_ITERATIONS = 32;
export const DEM_REGISTRATION_DEFAULT_ITERATIONS = 10;
export const DEM_REGISTRATION_HORIZONTAL_RADIUS_STEPS = 2;
export const DEM_REGISTRATION_STATUS_FIELDS = [
  'validity',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;

function isNonPlanarCRS(definition: string | undefined): boolean {
  if (!definition) return false;
  const identifier = normalizeCRSIdentifier(definition);
  if (['EPSG:4326', 'OGC:CRS84', 'OGC:CRS84h', 'OGC:CRS83', 'OGC:CRS27'].includes(identifier)) {
    return true;
  }
  try {
    const {kind} = normalizeCRS(definition);
    return kind === 'geographic' || kind === 'geocentric';
  } catch (error) {
    if (!(error instanceof TypeScriptCRSError)) throw error;
    return false; // Unknown authority or an opaque local definition.
  }
}

/** Reject explicit angular and geocentric grid metadata without assuming a CRS for local grids. */
export function validateNuthKaabGridCRS(
  id: string,
  crs: GPURasterMetadata['coordinateReferenceSystem']
): void {
  if (!crs) return;
  const {authority, wellKnownText, projectionJson} = crs;
  const jsonType = projectionJson?.['type'];
  const coordinateSystem = projectionJson?.['coordinate_system'];
  const hasEllipsoidalAxes =
    coordinateSystem &&
    typeof coordinateSystem === 'object' &&
    'subtype' in coordinateSystem &&
    coordinateSystem.subtype === 'ellipsoidal';
  const jsonIdentifier = projectionJson?.['id'];
  const jsonAuthority =
    jsonIdentifier &&
    typeof jsonIdentifier === 'object' &&
    'authority' in jsonIdentifier &&
    typeof jsonIdentifier.authority === 'string' &&
    'code' in jsonIdentifier &&
    (typeof jsonIdentifier.code === 'string' || typeof jsonIdentifier.code === 'number')
      ? `${jsonIdentifier.authority}:${jsonIdentifier.code}`
      : undefined;
  validateRequirement(
    id,
    !isNonPlanarCRS(authority) &&
      !isNonPlanarCRS(jsonAuthority) &&
      jsonType !== 'GeographicCRS' &&
      jsonType !== 'DerivedGeographicCRS' &&
      jsonType !== 'GeodeticCRS' &&
      !hasEllipsoidalAxes &&
      !/^\s*(?:GEOGCS|GEOGCRS|GEODCRS|GEOGRAPHICCRS|GEODETICCRS|GEOCCS)\s*[[(]/i.test(
        wellKnownText ?? ''
      ) &&
      !isNonPlanarCRS(wellKnownText),
    'grid.coordinateReferenceSystem with nuth-kaab must use a projected planar grid'
  );
}

/** Pack one float32 row for GPUParameterBuffer. The unit is pixels in both modes. */
export function getGPUTerrainDEMRegistrationParameterValues(
  options: {model: 'horizontal'; searchSpacing?: number} | {model: 'nuth-kaab'; tolerance?: number}
): Float32Array {
  const id = 'terrain-dem-coregistration';
  validateOption(id, 'model', options.model, ['horizontal', 'nuth-kaab']);
  const horizontal = options.model === 'horizontal';
  const limits = horizontal
    ? DEM_REGISTRATION_HORIZONTAL_SPACING
    : DEM_REGISTRATION_NUTH_KAAB_TOLERANCE;
  const value = (horizontal ? options.searchSpacing : options.tolerance) ?? limits.defaultValue;
  validateFiniteNumber(
    id,
    horizontal ? 'searchSpacing' : 'tolerance',
    value,
    limits.minimum,
    limits.maximum
  );
  return Float32Array.of(value);
}
