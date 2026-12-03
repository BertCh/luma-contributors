// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_WEIGHT,
  GPU_GRAPH_SIGNAL_FILTER_MINIMUM_WEIGHT
} from './graph-signal-filter-parameters';

/** Packed CSR shape and row-span checks, shared by directed and undirected graph signals. */
export const GRAPH_SIGNAL_CSR_ROW_WGSL = /* wgsl */ `
override VERTEX_COUNT: u32;
override EDGE_COUNT: u32;
const MAXIMUM_ROW_LENGTH: u32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH}u;

fn isCSRSpanInRange(first: u32, last: u32) -> bool {
  return first <= last && last <= EDGE_COUNT && last - first <= MAXIMUM_ROW_LENGTH;
}

fn isCSRRowAdmitted(vertex: u32, first: u32, last: u32) -> bool {
  return isCSRSpanInRange(first, last) &&
    (vertex != 0u || first == 0u) && (vertex + 1u != VERTEX_COUNT || last == EDGE_COUNT);
}
`;

/** Per-edge checks. Include GRAPH_SIGNAL_CSR_ROW_WGSL and IS_FINITE_VALUE_WGSL in the module. */
export const GRAPH_SIGNAL_CSR_EDGE_WGSL = /* wgsl */ `
const MINIMUM_WEIGHT: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MINIMUM_WEIGHT};
const MAXIMUM_WEIGHT: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_WEIGHT}.0;

fn isCSREdgeAdmitted(slot: u32, neighbor: u32, previousNeighbor: u32, weight: f32) -> bool {
  return neighbor < VERTEX_COUNT && (slot == 0u || neighbor > previousNeighbor) &&
    isFiniteValue(weight) && weight >= MINIMUM_WEIGHT && weight <= MAXIMUM_WEIGHT;
}
`;
