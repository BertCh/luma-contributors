// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const OBJECT_LINEAGE_CHANGE_ID = 'GPUObjectLineageChange';

// One float32 word per combined-change threshold.
export const CHANGE_EPOCH_PARAMETER_LENGTH = 2;

export type GPUObjectLineageChangeSettings = {
  /** First eligible epoch at or above this combined-change probability. */
  onsetThreshold: number;
  /** First later eligible epoch at or below this combined-change probability. */
  reversalThreshold: number;
};

/**
 * Packs [onsetThreshold, reversalThreshold] for a float32 GPUParameterBuffer.
 * The encoded values must satisfy 0 <= reversalThreshold < onsetThreshold <= 1.
 */
export function getGPUObjectLineageChangeParameterValues(
  settings: GPUObjectLineageChangeSettings
): Float32Array {
  const {onsetThreshold, reversalThreshold} = settings;
  validateFiniteNumber(OBJECT_LINEAGE_CHANGE_ID, 'onsetThreshold', onsetThreshold, 0, 1);
  validateFiniteNumber(OBJECT_LINEAGE_CHANGE_ID, 'reversalThreshold', reversalThreshold, 0, 1);
  const values = Float32Array.of(onsetThreshold, reversalThreshold);
  validateRequirement(
    OBJECT_LINEAGE_CHANGE_ID,
    values[1] < values[0],
    'reversalThreshold must be less than onsetThreshold after float32 rounding'
  );
  return values;
}

/** Per-slot observation state, independent of whether the posterior is defined. */
export const GPU_OBJECT_LINEAGE_OBSERVATION = Object.freeze({
  invalid: 0,
  beforeBirth: 1,
  occluded: 2,
  missed: 3,
  observed: 4
} as const);

export const OBJECT_HISTORY_STATUS_FIELDS = [
  'invalidCount',
  'complete',
  'approximation',
  'inputIncomplete'
] as const;

// The empty pass binds one input certificate and every output status view.
export const EMPTY_HISTORY_STORAGE_BINDING_COUNT = 1 + OBJECT_HISTORY_STATUS_FIELDS.length;
// The delegated Bayesian posterior pass has the widest binding layout.
export const MAXIMUM_HISTORY_STORAGE_BINDING_COUNT = 8;

// A positive product that rounds below the normal range can flush to zero on the GPU.
export const MINIMUM_NORMAL_LIKELIHOOD_BITS = 0x00800000; // float32 2^-126

// One command per packed gather, one each for keys, lookup, likelihoods and status.
export const HISTORY_COMMAND_NODE_ALLOWANCE = 6;
// Four segmented scans with up to five nodes each, up to four reduction nodes and three kernels.
export const BAYESIAN_COMMAND_NODE_ALLOWANCE = 27;
