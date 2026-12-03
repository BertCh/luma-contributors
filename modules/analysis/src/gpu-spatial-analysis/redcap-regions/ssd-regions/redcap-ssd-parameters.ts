// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Limits the exhaustive cut search to 2^15 masks and the serial tree builder to a small matrix. */
export const GPU_REDCAP_SSD_MAXIMUM_ROWS = 16;
/** One uint32 word for the requested count and one for the row floor. */
export const GPU_REDCAP_SSD_PARAMETER_LENGTH = 2;
export const REDCAP_SSD_ID = 'GPURedcapSSDRegions';

export type GPURedcapSSDLinkage = 'single' | 'average' | 'complete' | 'ward';
export type GPURedcapSSDConstraint = 'first-order' | 'full-order';

export type GPURedcapSSDSettings = {
  /** Exact requested count, including all the components of a disconnected input. */
  regionCount: number;
  /** Every final region, including an island or an uncut component, must meet this row floor. */
  minimumRegionSize?: number;
};

/** Packs the replayable region count and minimum region size in that order. */
export function getGPURedcapSSDParameterValues(settings: GPURedcapSSDSettings): Uint32Array {
  const {regionCount, minimumRegionSize = 1} = settings;
  validateCapacity(REDCAP_SSD_ID, 'regionCount', regionCount, 1, GPU_REDCAP_SSD_MAXIMUM_ROWS);
  validateCapacity(
    REDCAP_SSD_ID,
    'minimumRegionSize',
    minimumRegionSize,
    1,
    GPU_REDCAP_SSD_MAXIMUM_ROWS
  );
  return Uint32Array.of(regionCount, minimumRegionSize);
}
