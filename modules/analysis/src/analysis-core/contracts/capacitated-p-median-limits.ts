// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  NETWORK_FLOW_MAXIMUM_UNIT_COST,
  NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT
} from './network-flow-limits';

/** Shape, arithmetic and work limits for the reference route. */
export const GPU_CAPACITATED_P_MEDIAN_LIMITS = {
  // Facilities use a bit mask. Each invocation solves at most one 64-row fractional knapsack.
  maximumFacilityCount: 16,
  maximumDemandCount: 64,
  maximumTransportEdgeCount: NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT,
  // At most 16 * 32767 units can appear in a relaxed row, and the step is at most 8192.
  maximumTotalDemand: 32767,
  maximumUnitCost: NETWORK_FLOW_MAXIMUM_UNIT_COST,
  // Each round has one bounded serial reference transportation solve.
  maximumIterations: 32,
  maximumTransportIterations: 256
} as const;
