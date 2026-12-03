// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {
  getCoreBindingElementLimit,
  validateCapacity
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_ZONAL_DISTRIBUTION_ID = 'raster-zonal-distribution';
export const RASTER_ZONAL_DISTRIBUTION_NO_ZONE = 0xffffffff;

/** The uint32 parameter view stores one per-frame ignored zone ID. */
export const GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH = 1;

export function getGPURasterZonalDistributionParameterValues(
  ignoredZone = RASTER_ZONAL_DISTRIBUTION_NO_ZONE
): Uint32Array {
  validateCapacity(
    RASTER_ZONAL_DISTRIBUTION_ID,
    'ignoredZone',
    ignoredZone,
    0,
    RASTER_ZONAL_DISTRIBUTION_NO_ZONE
  );
  return Uint32Array.of(ignoredZone);
}

/** Whether the published raster path must materialize a calibrated float32 band. @internal */
export function needsRasterZonalDistributionConversion(values: GPURasterBand): boolean {
  return (
    values.storage.kind !== 'buffer' ||
    values.format !== 'float32' ||
    values.noDataValue !== undefined ||
    values.scale !== undefined ||
    values.offset !== undefined
  );
}

/** Both published conversion kernels use an 8×8 workgroup. */
export const RASTER_ZONAL_DISTRIBUTION_CONVERSION_WORKGROUP_SIDE = 8;

// Keep each packed scalar plane within the portable 128 MiB storage binding.
export const MAXIMUM_RASTER_ZONAL_DISTRIBUTION_CELLS = getCoreBindingElementLimit(4);
export const MAXIMUM_RASTER_ZONAL_DISTRIBUTION_ZONES = getCoreBindingElementLimit(4, 1);
export const MAXIMUM_RASTER_ZONAL_DISTRIBUTION_BINS = getCoreBindingElementLimit(4, 1);
export const MAXIMUM_RASTER_ZONAL_DISTRIBUTION_HISTOGRAM_LENGTH = getCoreBindingElementLimit(4);

// Each radix sort has up to eight digits, each with two local passes and a recursive scan.
// Keep the same upper bound per sort as GPURasterZonalStatistics.
export const RASTER_ZONAL_DISTRIBUTION_SORT_NODE_ALLOWANCE = 128;
// The packed one-column GPUGroupStatistics estimate uses 14 allowances of 512 plus 54 nodes.
export const RASTER_ZONAL_DISTRIBUTION_GROUPED_NODE_ALLOWANCE = 8192;
export const RASTER_ZONAL_DISTRIBUTION_LOCAL_NODE_ALLOWANCE = 24;
