// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type GPUTerrainStaticInundationMode = 'connected-stage' | 'hand';

export const GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH = 1;

export const STATIC_INUNDATION_ID = 'terrain-static-inundation';

// The published raster component labeler supports at most 64 gated rounds.
export const MAXIMUM_CONNECTED_STAGE_ITERATIONS = 64;

/** Packs one finite float32 stage. HAND stage is a nonnegative height above drainage. */
export function getGPUTerrainStaticInundationParameterValues(
  settings: {mode: GPUTerrainStaticInundationMode; stage: number},
  id = STATIC_INUNDATION_ID
): Float32Array {
  const {mode, stage} = settings;
  validateRequirement(
    id,
    mode === 'connected-stage' || mode === 'hand',
    "mode must be 'connected-stage' or 'hand'"
  );
  validateFiniteNumber(id, 'stage', stage, mode === 'hand' ? 0 : -Infinity);
  return new Float32Array([stage]);
}
