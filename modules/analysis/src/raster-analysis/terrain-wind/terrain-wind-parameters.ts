// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, type ReadonlyCRSDefinition} from '@math.gl/geospatial/crs';
import {
  normalizeCRS,
  type NormalizedCRS,
  projJSONCRSParser,
  TypeScriptCRSError,
  wktCRSParser
} from '@math.gl/geospatial/projection';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';
import {validateSpectralPoissonPlanarCRS} from '../spectral-poisson/spectral-poisson-parameters';

/** Number of float32 words in the runtime parameter view. */
export const GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH = 1;

export type GPURasterTerrainWindSettings = {
  /** Constant upper surface in metres in the DEM's vertical datum. */
  upperSurfaceElevation: number;
};

/** Packs the upper surface into a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterTerrainWindParameterValues(
  settings: GPURasterTerrainWindSettings,
  target = new Float32Array(GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterTerrainWindParameterValues';
  validateParameterTarget(id, target, GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH);
  const upperSurfaceElevation = settings.upperSurfaceElevation;
  validateFiniteNumber(
    id,
    'upperSurfaceElevation',
    upperSurfaceElevation,
    -MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE,
    MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE
  );
  target[0] = upperSurfaceElevation;
  return target;
}

/** Bounds float32 calibration, dot products, initial flux and divergence before the FFT. */
export const MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE = 2 ** 30;
/** Keeps conversion of the bounded corrected flux to velocity within float32 range. */
export const MINIMUM_TERRAIN_WIND_DEPTH = 2 ** -30;
/** Bounds gradients, velocity and discharge before differencing the returned float32 potential. */
export const MAXIMUM_TERRAIN_WIND_POTENTIAL_MAGNITUDE = 2 ** 70;
/** Absolute floor in m/s for the net discharge per unit ground area. */
export const TERRAIN_WIND_ABSOLUTE_DIVERGENCE_TOLERANCE = 1e-6;
/** Relative allowance on the local sum of magnitudes of face contributions. */
export const TERRAIN_WIND_RELATIVE_DIVERGENCE_TOLERANCE = 2 ** -16;

// Keeps both axis spacing and inverse-square Poisson coefficients well within normal float32,
// including the smallest nonconstant eigenvalue at the published maximum transform size.
const MINIMUM_TERRAIN_WIND_SPACING = 2 ** -20;
const MAXIMUM_TERRAIN_WIND_SPACING = 2 ** 20;

export const TERRAIN_WIND_GEOMETRY_SLOT = {
  columnSpacing: 0,
  rowSpacing: 1,
  columnDirection: 2,
  rowDirection: 4,
  elevationScale: 6,
  elevationOffset: 7,
  elevationNoData: 8,
  poissonAlpha: 9
} as const;

export function packTerrainWindGeometry(
  id: string,
  grid: GPURasterMetadata,
  elevation: {scale?: number; offset?: number; noDataValue?: number}
): Float32Array {
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const columnSpacing = Math.hypot(columnX, columnY);
  const rowSpacing = Math.hypot(rowX, rowY);
  for (const [axis, spacing] of [
    ['column', columnSpacing],
    ['row', rowSpacing]
  ] as const) {
    validateFiniteNumber(
      id,
      `grid.affine ${axis} spacing in metres`,
      spacing,
      MINIMUM_TERRAIN_WIND_SPACING,
      MAXIMUM_TERRAIN_WIND_SPACING
    );
  }
  const scale = elevation.scale ?? 1;
  const offset = elevation.offset ?? 0;
  const noData = elevation.noDataValue ?? NaN;
  validateFiniteNumber(
    id,
    'elevation.scale',
    scale,
    -MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE,
    MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    'elevation.offset',
    offset,
    -MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE,
    MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE
  );
  if (!Number.isNaN(noData)) validateFiniteNumber(id, 'elevation.noDataValue', noData);
  return Float32Array.of(
    columnSpacing,
    rowSpacing,
    columnX / columnSpacing,
    columnY / columnSpacing,
    rowX / rowSpacing,
    rowY / rowSpacing,
    scale,
    offset,
    noData,
    0 // Unscreened Poisson, independent of caller settings.
  );
}

/** Omitted metadata uses caller-declared metres. Unresolved authorities need a metric definition. */
export function validateTerrainWindMetricCRS(
  id: string,
  crs: GPURasterMetadata['coordinateReferenceSystem']
): void {
  validateSpectralPoissonPlanarCRS(id, crs);
  if (!crs) return;
  for (const [field, definition] of [
    ['authority', crs.authority],
    ['wellKnownText', crs.wellKnownText],
    ['projectionJson', crs.projectionJson]
  ] as const) {
    if (definition === undefined) continue;
    const path = `grid.coordinateReferenceSystem.${field}`;
    if (field === 'authority' && typeof definition === 'string') {
      const knownUnit = getKnownGPUSpatialFrameUnit(normalizeCRSIdentifier(definition));
      if (knownUnit) {
        validateRequirement(
          id,
          knownUnit.metersPerUnit === 1,
          `${path} must describe planar coordinates in metres`
        );
        continue;
      }
    }
    let normalized: NormalizedCRS;
    try {
      normalized = normalizeCRS(definition as ReadonlyCRSDefinition, {
        parsers: [wktCRSParser, projJSONCRSParser]
      });
    } catch (error) {
      if (
        field === 'authority' &&
        typeof definition === 'string' &&
        !definition.startsWith('+') &&
        error instanceof TypeScriptCRSError
      ) {
        validateRequirement(
          id,
          crs.wellKnownText !== undefined || crs.projectionJson !== undefined,
          `${path} must resolve to metres or supply a metric wellKnownText or projectionJson definition`
        );
        continue;
      }
      validateRequirement(id, false, `${path} must describe a supported metric CRS`);
    }
    validateRequirement(
      id,
      (normalized.kind === 'projected' || normalized.kind === 'identity') &&
        normalized.toMeter === 1,
      `${path} must describe planar coordinates in metres`
    );
  }
}
