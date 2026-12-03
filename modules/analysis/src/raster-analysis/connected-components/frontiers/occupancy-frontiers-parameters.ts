// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  COMPONENT_CLASS_NO_DATA,
  COMPONENT_HAS_CLASS_NO_DATA,
  COMPONENT_PARAMETER_FLAGS
} from '../../../analysis-core/kernels/raster-component-forest';

/** An observed occupancy word with this value denotes free space. */
export const GPU_RASTER_OCCUPANCY_FREE = 0;

/** This uint32 occupancy word always denotes unknown space. */
export const GPU_RASTER_OCCUPANCY_UNKNOWN = 0xffffffff;

/** Number of uint32 words in the frontier settings view: [flags, native nodata]. */
export const GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH = 2;

/** Packs native nodata. Omit the word to disable the native nodata comparison. */
export function getGPURasterOccupancyFrontiersParameterValues(noDataValue?: number): Uint32Array {
  const words = new Uint32Array(GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH);
  if (noDataValue !== undefined) {
    validateCapacity(
      'getGPURasterOccupancyFrontiersParameterValues',
      'noDataValue',
      noDataValue,
      0,
      GPU_RASTER_OCCUPANCY_UNKNOWN
    );
    words[COMPONENT_PARAMETER_FLAGS] = COMPONENT_HAS_CLASS_NO_DATA;
    words[COMPONENT_CLASS_NO_DATA] = noDataValue;
  }
  return words;
}
