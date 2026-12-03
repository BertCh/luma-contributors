// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const STREET_PARCEL_ID = 'street-parcel-extraction';
export const STREET_PARCEL_OPERATION = 'GPUStreetParcelExtraction';

/** Reference-tier bound on the serial leaf queue and on the length of a single face walk. */
export const STREET_PARCEL_MAXIMUM_POSITION_COUNT = 4096;
/** Noding can reserve two endpoint nodes per street edge. */
export const STREET_PARCEL_MAXIMUM_NODE_COUNT = 2 * STREET_PARCEL_MAXIMUM_POSITION_COUNT;
/** Small enough to make endpoint matching exact throughout the supported coordinate range. */
export const STREET_PARCEL_MATCH_TOLERANCE = 2 ** -126;
/** Keeps the exact orientation predicate within its supported exponent span, including side probes. */
export const STREET_PARCEL_MINIMUM_NONZERO_COORDINATE = 2 ** -40;
/** Local-coordinate bound of the tensor street tracer. */
export const STREET_PARCEL_MAXIMUM_COORDINATE = Math.fround(1e12);
/** Upper bound for shared walks, pruning, ring decomposition, shell indexing and publication. */
export const STREET_PARCEL_COMMAND_NODE_ALLOWANCE = 4096;

export const STREET_PARCEL_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'inputIncomplete',
  'candidateOverflow',
  'invalidCount',
  'unresolvedCount',
  'complete'
] as const;
