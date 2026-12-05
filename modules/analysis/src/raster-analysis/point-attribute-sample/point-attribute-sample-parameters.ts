// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_ATTRIBUTE_SAMPLE_ID = 'point-attribute-sample';
// Supports common camera frame dimensions with exactly representable integer pixel centers.
export const MAXIMUM_POINT_ATTRIBUTE_AXIS = 4096;
// Each input XYZ/normal binding fits in 96 MiB plus the alignment prefix.
export const MAXIMUM_POINT_ATTRIBUTE_PIXELS = 8_388_608;
// Bounds dispatch work, including the worst case when every point searches its full neighborhood.
export const MAXIMUM_POINT_ATTRIBUTE_POINTS = 65_536;
// Bounds explicitly requested distances and their output size independently of point count.
export const MAXIMUM_POINT_ATTRIBUTE_PAIRS = 65_536;
// Caps each fallback invocation at a 17 × 17 neighborhood.
export const MAXIMUM_POINT_ATTRIBUTE_SEARCH_RADIUS = 8;
export const DEFAULT_POINT_ATTRIBUTE_SEARCH_RADIUS = 2;

export type PointAttributeSampleShape = {
  id?: string;
  /** Dimensions of the MoGe-2 pixel grid, in its native row order. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Optional planar pixel context with metric 'none' and no CRS or units. */
  spatialContext?: GPUSpatialContext;
  /** Integer pixel centers, with (0, 0) at the top-left center. Defaults to 'center'. */
  pixelOrigin?: 'center';
  /** Euclidean fallback radius in pixels, an integer from 0 to 8. Defaults to 2. */
  searchRadius?: number;
};

export function resolvePointAttributeSampleShape(props: PointAttributeSampleShape) {
  const {
    id = POINT_ATTRIBUTE_SAMPLE_ID,
    grid,
    spatialContext,
    pixelOrigin = 'center',
    searchRadius = DEFAULT_POINT_ATTRIBUTE_SEARCH_RADIUS
  } = captureConstructionFields(props, [
    'id',
    'grid',
    'spatialContext',
    'pixelOrigin',
    'searchRadius'
  ]);
  validateRequirement(
    id,
    typeof grid === 'object' && grid !== null,
    'grid must supply width and height'
  );
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_POINT_ATTRIBUTE_AXIS);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_POINT_ATTRIBUTE_AXIS);
  validateMaximumCount(id, 'grid pixel count', width * height, MAXIMUM_POINT_ATTRIBUTE_PIXELS);
  validateCapacity(id, 'searchRadius', searchRadius, 0, MAXIMUM_POINT_ATTRIBUTE_SEARCH_RADIUS);
  validateRequirement(
    id,
    pixelOrigin === 'center',
    'pixelOrigin must be center (integer pixel centers)'
  );
  const context = resolveGPUSpatialContext(
    `${id} spatialContext`,
    spatialContext ?? {coordinateSpace: 'planar', metric: 'none'},
    {coordinateSpaces: ['planar'], metrics: ['none']}
  );
  validateRequirement(
    id,
    context.frame === undefined && context.datum === undefined && context.units === undefined,
    'spatialContext must describe camera pixels without a frame, datum or units'
  );
  return {id, width, height, pixelOrigin, searchRadius};
}
