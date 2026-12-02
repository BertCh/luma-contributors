// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS, type WKTCRSNode} from '@math.gl/geospatial/crs';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** One float32 word, alpha. */
export const GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH = 1;
/** The smallest positive alpha uses a normal float32 even on devices that flush subnormals. */
export const MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA = 2 ** -126;
/** Leaves room for both axis terms and a normal reciprocal of the resulting denominator. */
export const MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA = 2 ** 124;

export type GPURasterSpectralPoissonSettings = {
  /** Screen strength in inverse squared affine units. Zero (default) selects Poisson. */
  alpha?: number;
};

/** Pack alpha for a float32 GPUParameterBuffer. The buffer can be changed between submissions. */
export function getGPURasterSpectralPoissonParameterValues(
  settings: GPURasterSpectralPoissonSettings = {},
  target = new Float32Array(GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterSpectralPoissonParameterValues';
  validateParameterTarget(id, target, GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH);
  const alpha = settings.alpha ?? 0;
  if (alpha !== 0) {
    validateFiniteNumber(
      id,
      'alpha',
      alpha,
      MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA,
      MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA
    );
  }
  target[0] = alpha;
  return target;
}

/** Reject recognized angular metadata while allowing caller-defined local planar coordinates. */
export function validateSpectralPoissonPlanarCRS(
  id: string,
  metadata: GPURasterMetadata['coordinateReferenceSystem']
): void {
  if (!metadata) return;
  const path = 'grid.coordinateReferenceSystem';
  const {authority, wellKnownText, projectionJson} = metadata;
  let angularWkt = false;
  if (wellKnownText !== undefined) {
    try {
      angularWkt = hasAngularWKTCoordinates(parseWKTCRS(wellKnownText).root);
    } catch {
      validateRequirement(id, false, `${path}.wellKnownText must contain valid CRS syntax`);
    }
  }
  validateRequirement(
    id,
    !isAngularCRSIdentifier(authority) && !hasAngularJSONCoordinates(projectionJson) && !angularWkt,
    `${path} must identify planar linear coordinates; project geographic rasters first`
  );
}

function isAngularCRSIdentifier(identifier: string | undefined): boolean {
  if (identifier === undefined) return false;
  const normalized = normalizeCRSIdentifier(identifier);
  return (
    getKnownGPUSpatialFrameUnit(normalized)?.degreesPerUnit !== undefined ||
    ['EPSG:4258', 'EPSG:4269', 'EPSG:4979'].includes(normalized)
  );
}

function hasAngularJSONCoordinates(value: unknown): boolean {
  if (value === null || typeof value !== 'object') return false;
  const projectionJson = value as Record<string, unknown>;
  const type = projectionJson['type'];
  if (type === 'VerticalCRS' || type === 'TemporalCRS') return false;
  const jsonIdentifier = projectionJson['id'] as {authority?: unknown; code?: unknown} | undefined;
  const jsonAuthority =
    typeof jsonIdentifier?.authority === 'string' &&
    (typeof jsonIdentifier.code === 'string' || typeof jsonIdentifier.code === 'number')
      ? `${jsonIdentifier.authority}:${jsonIdentifier.code}`
      : undefined;
  if (type === 'GeographicCRS' || isAngularCRSIdentifier(jsonAuthority)) return true;
  if (type === 'BoundCRS') return hasAngularJSONCoordinates(projectionJson['source_crs']);
  if (type === 'CompoundCRS') {
    const components = projectionJson['components'];
    return Array.isArray(components) && components.some(hasAngularJSONCoordinates);
  }
  const system = projectionJson['coordinate_system'] as
    | {subtype?: unknown; axis?: readonly {unit?: unknown}[]}
    | undefined;
  return (
    system?.subtype === 'ellipsoidal' ||
    (Array.isArray(system?.axis) &&
      system.axis.some(axis => {
        const unit: unknown = axis?.unit;
        return typeof unit === 'string'
          ? /^(degree|radian|grad|gon)s?$/i.test(unit)
          : unit !== null &&
              typeof unit === 'object' &&
              'type' in unit &&
              unit.type === 'AngularUnit';
      }))
  );
}

function hasAngularWKTCoordinates(root: WKTCRSNode): boolean {
  if (['GEOGCS', 'GEOGCRS', 'GEOGRAPHICCRS'].includes(root.keyword)) return true;
  if (['VERT_CS', 'VERTCRS', 'VERTICALCRS', 'TIMECRS'].includes(root.keyword)) return false;
  if (['COMPD_CS', 'COMPOUNDCRS', 'SOURCECRS'].includes(root.keyword)) {
    return root.values.some(value => value.type === 'node' && hasAngularWKTCoordinates(value));
  }
  if (root.keyword === 'BOUNDCRS') {
    return root.values.some(
      value =>
        value.type === 'node' && value.keyword === 'SOURCECRS' && hasAngularWKTCoordinates(value)
    );
  }
  // Projected WKT may contain a geographic base CRS. Inspect its own coordinate system.
  return root.values.some(
    value =>
      value.type === 'node' &&
      (value.keyword === 'ANGLEUNIT' ||
        (value.keyword === 'CS' &&
          value.values[0]?.type === 'enumeration' &&
          value.values[0].value.toLowerCase() === 'ellipsoidal'))
  );
}
