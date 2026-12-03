// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const OBJECT_LINEAGE_CHANGE_ID = 'GPUObjectLineageChange';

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
