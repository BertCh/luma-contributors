// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Keep each four-word node and edge scratch table at or below 16 MiB. */
export const GPU_NETWORK_AUDIT_MAXIMUM_NODE_COUNT = 2 ** 20;
export const GPU_NETWORK_AUDIT_MAXIMUM_EDGE_COUNT = 2 ** 20;
/** Each weak-component round adds three upstream commands and one gate update. */
export const GPU_NETWORK_AUDIT_MAXIMUM_ITERATIONS = 256;
export const GPU_NETWORK_AUDIT_DEFAULT_ITERATIONS = 32;

/** Four-bit radix digits each use a histogram, a hierarchical scan, and a scatter. */
export const NETWORK_AUDIT_SORT_NODE_ALLOWANCE = 128;
/** Covers two component reductions, two edge diagnostic reductions and the final scan. */
export const NETWORK_AUDIT_SCAN_REDUCTION_NODE_ALLOWANCE = 32;
/** Includes fixed setup, sort-key preparation, classification and publication passes. */
export const NETWORK_AUDIT_FIXED_NODE_ALLOWANCE = 32;

export const NETWORK_AUDIT_OPERATION = 'GPUNetworkAudit';
export const GPU_NETWORK_AUDIT_NONE = 0xffffffff;

/** Issue bits also identify the source domain of each row. */
export const GPU_NETWORK_AUDIT_ISSUE = Object.freeze({
  /** Edge: exactly zero supplied geometric length. Inspect the source geometry. */
  zeroLengthEdge: 1,
  /** Edge: another source row represents the same directed link. Review merging records. */
  duplicateEdge: 2,
  /** Edge: shares endpoints with a link distinguished by its direction or known equivalence key. */
  parallelEdge: 4,
  /** Edge: live source row rejected for an endpoint, length or direction value. */
  invalidEdge: 8,
  /** Node: exactly one incident physical link. Review the termination. */
  dangle: 16,
  /** Node: degree-two continuation. Review eligibility for chain contraction. */
  pseudoNode: 32,
  /** Node: has an arrival from another node and no departure to another. Check directions. */
  oneWayDeadEnd: 64,
  /** Node: has a departure to another node and no arrival from another. Check directions. */
  oneWaySource: 128,
  /** Node: in a detached weak component or isolated. Review the connection. */
  island: 256,
  /** Node: caller-approved degree-one terminus. Informational. */
  legalTerminus: 512,
  /** Edge: endpoint matches need geometry, attribute or ring-orientation evidence. */
  unresolvedEdgeMatch: 1024
});
