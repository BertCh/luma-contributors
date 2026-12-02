// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const CARTOGRAM_QUALITY_ID = 'cartogram-quality-report';
export const GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH = 1;
// Bounds keep squared lengths, cross products and centroid moments in float32 range.
export const MAXIMUM_CARTOGRAM_QUALITY_COORDINATE = 1e9;
export const MINIMUM_CARTOGRAM_QUALITY_AREA = 1e-16;
export const MINIMUM_CARTOGRAM_QUALITY_POSITION_SCALE = 2 ** -30;

// Bound the pair bitset to 8 MiB and the sum of all unordered pairs to less than 2^32.
export const MAXIMUM_CARTOGRAM_QUALITY_VERTEX_COUNT = 8192;
// Bound one feature's moment and point-in-polygon walks and its raster work.
export const MAXIMUM_CARTOGRAM_QUALITY_VERTICES_PER_REGION = 1024;
// Bound region-level reductions and raster plane slots.
export const MAXIMUM_CARTOGRAM_QUALITY_REGION_COUNT = 256;
// Bound uint32 packed Hamming counts, one digit per occupancy measure.
export const MAXIMUM_CARTOGRAM_QUALITY_SHAPE_GRID_SIZE = 128;
// Bound the total number of point-in-ring segment tests over both geometries.
export const MAXIMUM_CARTOGRAM_QUALITY_RASTER_EDGE_TESTS = 2 ** 24;
// Bound upstream grid index cell offsets and scan scratch.
export const MAXIMUM_CARTOGRAM_QUALITY_TOPOLOGY_GRID_SIZE = 128;
// Cap retained diagnostics. The reporter still counts every certified crossing.
export const MAXIMUM_CARTOGRAM_QUALITY_CROSSING_PAIRS = 65536;
// Bound optional gradient bindings and their reduction scratch.
export const MAXIMUM_CARTOGRAM_QUALITY_GRADIENT_COUNT = 65536;
// Bound the optional integer-grid translation search and its row-overlap scratch.
export const MAXIMUM_CARTOGRAM_QUALITY_SHAPE_SHIFT_CELLS = 32;
export const MAXIMUM_CARTOGRAM_QUALITY_TRANSLATION_SAMPLES = 2 ** 24;

/**
 * Packs the positive world-space distance used to normalize centroid displacement. Pass the result
 * in a float32 GPUParameterBuffer. Use the same scale across reports that will be compared.
 */
export function getGPUCartogramQualityReportParameterValues(
  positionScale: number,
  target = new Float32Array(GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUCartogramQualityReportParameterValues';
  validateFiniteNumber(
    id,
    'positionScale',
    positionScale,
    MINIMUM_CARTOGRAM_QUALITY_POSITION_SCALE,
    2 * MAXIMUM_CARTOGRAM_QUALITY_COORDINATE
  );
  validateRequirement(
    id,
    target.length === GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
    'target length must be 1'
  );
  target[0] = positionScale;
  return target;
}
