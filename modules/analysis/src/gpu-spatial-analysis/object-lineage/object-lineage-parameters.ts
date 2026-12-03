// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const OBJECT_LINEAGE_ID = 'GPUObjectLineage';

// Bound the sequential dispatch chain across observation boundaries.
export const MAXIMUM_EPOCH_COUNT = 64;
// Bound the per-observation scratch buffers and the sort size.
export const MAXIMUM_OBSERVATION_COUNT = 262144;
// Matches the maximum candidate-pair storage of one GPUFeatureConflation result.
export const MAXIMUM_TRANSITION_PAIR_CAPACITY = 262144;
// Bound the compact-event scratch and total candidate work over the sequence.
export const MAXIMUM_EVENT_SLOT_COUNT = 1048576;
// Each slot emits at most two events.
export const MAXIMUM_EVENT_CAPACITY = 2 * MAXIMUM_EVENT_SLOT_COUNT;

// Largest transition declares every feature, pair and identity pass.
export const TRANSITION_NODE_COUNT_ALLOWANCE = 10;
// Global publication kernels plus allowances for published stable sort and inclusive scan.
export const GLOBAL_NODE_COUNT_ALLOWANCE = 160;
// Candidate selection and event publication are the widest lineage kernels.
export const MAXIMUM_STORAGE_BINDINGS_PER_PASS = 8;
// Published luma.gl scan and sort use 256-thread workgroups.
export const PRIMITIVE_WORKGROUP_SIZE = 256;

export const OBJECT_LINEAGE_STATUS_KEYS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'invalidCount',
  'approximation',
  'inputIncomplete'
] as const;

export const CONFLATION_INPUT_STATUS_KEYS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'approximation'
] as const;
export const CONFLATION_FEATURE_KEYS = [
  'matchRows',
  'componentRows',
  'changeClasses',
  'validity'
] as const;
export const HISTORY_KEYS = [
  'objectIds',
  'observationRows',
  'epochs',
  'geometryMetrics',
  'validity'
] as const;
export const EVENT_KEYS = [
  'epochs',
  'eventTypes',
  'sourceObservationRows',
  'destinationObservationRows',
  'confidence'
] as const;
