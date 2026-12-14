// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

/** Largest retained list per query, bounded by private and workgroup storage. */
export const GPU_NEIGHBORHOOD_MAXIMUM_CAPACITY = 64;
/** The query is invalid, out of range or outside the grid. */
export const GPU_NEIGHBORHOOD_STATUS_INVALID_QUERY = 1;
/** More neighbors were found within the radius than the list can retain. */
export const GPU_NEIGHBORHOOD_STATUS_TRUNCATED = 2;
/** The search sphere extends beyond certified spatial support. */
export const GPU_NEIGHBORHOOD_STATUS_UNSUPPORTED = 4;
export const GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT =
  GPU_NEIGHBORHOOD_STATUS_INVALID_QUERY | GPU_NEIGHBORHOOD_STATUS_UNSUPPORTED;

/** Radius word in a neighborhood producer's runtime parameter view. */
export const GPU_NEIGHBORHOOD_RADIUS_PARAMETER_WORD = 0;

/** Packed, query-major nearest-neighbor lists in the source row domain. */
export type GPUFixedStrideNeighbors = {
  /** Source rows, nearest first and excluding the query itself. Each query starts at
   * `query * capacity` and has `min(counts[query], capacity)` readable slots. Unused slots
   * contain 0xffffffff. */
  indices: GraphDataView<'uint32'>;
  /** Actual radius support for each query, including neighbors omitted by capacity. */
  counts: GraphDataView<'uint32'>;
  /** Squared Euclidean distances in the same layout as indices. */
  squaredDistances?: GraphDataView<'float32'>;
  /** One status word per query: 1 for an invalid query, 2 for truncation, 4 for incomplete support. */
  status?: GraphDataView<'uint32'>;
  /** Fixed list stride and maximum retained count per query. */
  capacity: number;
};

export type GPUNeighborhoodQueryOrder =
  | Readonly<{kind: 'identity'}>
  | Readonly<{kind: 'explicit'; queryRows: GraphDataView<'uint32'>}>;

/** Readable neighborhood result with the metadata needed to interpret the borrowed views. */
export type GPUNeighborhoodResult = Readonly<
  GPUFixedStrideNeighbors & {
    squaredDistances: GraphDataView<'float32'>;
    /** Status written for each query, including invalid queries with empty lists. */
    status: GraphDataView<'uint32'>;
    /** Source positions whose rows appear in indices. */
    positions: GraphDataView<'float32x3'>;
    /** Search radius in source units, or a runtime view with radius at word zero. */
    radius: number | GraphDataView<'float32'>;
    /** Identity order means query row i is source row i. */
    queryOrder: GPUNeighborhoodQueryOrder;
  }
>;
