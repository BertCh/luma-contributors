// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_REDCAP_SSD_PARAMETER_LENGTH} from '../ssd-regions/redcap-ssd-parameters';

export const REDCAP_SSD_FOREST_CUT_ID = 'GPURedcapSSDForestCut';

/** Keeps a complete 32-column attribute binding at or below 128 MiB and row counts exact in f32. */
export const GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS = 2 ** 20;

/** Caps the exhaustive pair dispatch and its two-word score scratch at 8 MiB. */
export const GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_PAIRS = 2 ** 20;

/** The two replayable uint32 parameters use the reference contributor's word layout. */
export const GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH = GPU_REDCAP_SSD_PARAMETER_LENGTH;

export type GPURedcapSSDForestCutSettings = {
  /** Exact desired region count, equal to the original component count plus zero, one or two. */
  regionCount: number;
  /** Minimum row count for every output region. Defaults to 1. */
  minimumRegionSize?: number;
};

/** Packs [regionCount, minimumRegionSize] for the supplied-forest route. */
export function getGPURedcapSSDForestCutParameterValues(
  settings: GPURedcapSSDForestCutSettings
): Uint32Array {
  const {regionCount, minimumRegionSize = 1} = settings;
  validateCapacity(
    REDCAP_SSD_FOREST_CUT_ID,
    'regionCount',
    regionCount,
    1,
    GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS
  );
  validateCapacity(
    REDCAP_SSD_FOREST_CUT_ID,
    'minimumRegionSize',
    minimumRegionSize,
    1,
    GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS
  );
  return Uint32Array.of(regionCount, minimumRegionSize);
}
