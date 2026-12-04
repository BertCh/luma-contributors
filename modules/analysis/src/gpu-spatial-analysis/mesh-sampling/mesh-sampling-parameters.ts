// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const MESH_SAMPLING_ID = 'mesh-sampling';
export const MESH_SAMPLING_OPERATION = 'GPUMeshSampling';
export const GPU_MESH_SAMPLING_PARAMETER_LENGTH = 3;

/** The all-ones word is reserved for missing sample IDs. */
export const MESH_SAMPLING_MAXIMUM_SAMPLE_ID = 0xfffffffe;

/** Even a packed XYZ view at this limit fits in a 128 MiB storage binding before padding. */
export const GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT = 2 ** 23;

/** Leaves exponent headroom for edge subtraction, cross products and their scaled norm. */
export const GPU_MESH_SAMPLING_MAXIMUM_COORDINATE = 2 ** 60;

/** A single quantized weight fits in uint32 and 2^23 such weights fit in 54 bits. */
export const MESH_SAMPLING_AREA_WEIGHT_SCALE = 2 ** 30;

/** Three four-node reductions and two five-node scans plus one carry pass, with headroom. */
export const MESH_SAMPLING_PRIMITIVE_NODE_ALLOWANCE = 28;

/** Packs seed, scenario and the absolute starting sample ID for a caller-owned GPUParameterBuffer. */
export function getGPUMeshSamplingParameterValues(
  seed: number,
  scenario = 0,
  sampleIdOffset = 0
): Uint32Array {
  validateCapacity(MESH_SAMPLING_ID, 'seed', seed, 0, 0xffffffff);
  validateCapacity(MESH_SAMPLING_ID, 'scenario', scenario, 0, 0xffffffff);
  validateCapacity(
    MESH_SAMPLING_ID,
    'sampleIdOffset',
    sampleIdOffset,
    0,
    MESH_SAMPLING_MAXIMUM_SAMPLE_ID
  );
  return new Uint32Array([seed, scenario, sampleIdOffset]);
}
