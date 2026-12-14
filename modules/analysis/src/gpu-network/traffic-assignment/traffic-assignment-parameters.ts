// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {FIXED_POINT_WORD_COUNT} from '../../analysis-core/kernels/fixed-point-accumulator';

/** Required one-row uint32 destinations. */
export type GPUTrafficAssignmentStatus = Required<
  GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'> &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
> & {
  /** One when at least one demand sum or edge volume rounds to float32 infinity. */
  numericalOverflow: GPUStatusScalar;
};

export type GPUTrafficAssignmentOutput = {
  /** One volume per directed CSR edge slot, including unused slots and distinct parallel arcs. */
  edgeVolumes: GraphDataView<'float32'>;
  /** One row. Demand of routed OD rows, including valid self trips, counted once per trip. */
  totalLoadedDemand: GraphDataView<'float32'>;
  /** One row. Demand with no finite path after its origin search converged. */
  unreachableDemand: GraphDataView<'float32'>;
  /** One row. Valid demand withheld because its route could not be certified within the given bounds. */
  unresolvedDemand: GraphDataView<'float32'>;
  /**
   * complete certifies the edge volumes and demand accounting, including any proven unreachable
   * demand. It requires no invalid or unresolved rows and no float32 sum overflow. converged means
   * every valid positive-demand row was routed or proved unreachable. iterationLimitReached marks
   * a needed search or walk exhausting its budget. invalidCount and unresolvedCount count OD rows.
   * numericalOverflow marks an infinite published demand sum or edge volume.
   */
  status: GPUTrafficAssignmentStatus;
};

/** Caller-owned graph views for one fixed-size assignment. */
export type GPUTrafficAssignmentProps = {
  id?: string;
  /**
   * Directed CSR with monotone offsets from zero through neighbors.length. Negative and nonfinite
   * travel costs are closed; out-of-range heads are skipped, as in GPUNetworkReachability.
   */
  topology: GPUNetworkTopology;
  /** One network node per origin slot. Multiple slots may name the same node. */
  originNodes: GraphDataView<'uint32'>;
  /** Origin slot per demand row, indexing originNodes. */
  origins: GraphDataView<'uint32'>;
  /** Network node per demand row. */
  destinations: GraphDataView<'uint32'>;
  /** Finite nonnegative demand per row. Duplicate OD rows add independently. */
  flows: GraphDataView<'float32'>;
  /** Cost relaxation rounds per origin, 1–1024, default 64. */
  maximumIterations?: number;
  /** Equal-cost predecessor rounds per origin, 1–1024, default 4. */
  maximumTieIterations?: number;
  /** Hops chained in a reachability round, 1–64, default 32. */
  localIterations?: number;
  /** Maximum edges on an OD path, 0–1024, default 256. */
  maximumPathLength?: number;
  output: GPUTrafficAssignmentOutput;
};

export const TRAFFIC_ASSIGNMENT_ID = 'traffic-assignment';
export const TRAFFIC_ASSIGNMENT_DEFAULT_LOCAL_ITERATIONS = 32;
/** Bounds the per-OD predecessor walks in the measurement and loading kernels. */
export const TRAFFIC_ASSIGNMENT_MAXIMUM_PATH_LENGTH = 1024;
/** The loaded, unreachable and unresolved demand cells follow the edge cells. */
export const TRAFFIC_ASSIGNMENT_DEMAND_CELL_COUNT = 3;
export const TRAFFIC_ASSIGNMENT_STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'unresolvedCount',
  'numericalOverflow'
] as const satisfies readonly (keyof GPUTrafficAssignmentStatus)[];

/** Four words per OD row, indexed by uint32 offsets. */
export const TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT = 4;
/** Ignored, loaded, unreachable, invalid, limited and unresolved demand rows. */
export const TRAFFIC_ASSIGNMENT_ROW_KIND_COUNT = 6;
/** The packed sum buffer uses uint32 indices, including the three demand cells at the end. */
export const TRAFFIC_ASSIGNMENT_MAXIMUM_EDGE_COUNT =
  Math.floor(0xffffffff / FIXED_POINT_WORD_COUNT) - TRAFFIC_ASSIGNMENT_DEMAND_CELL_COUNT;
