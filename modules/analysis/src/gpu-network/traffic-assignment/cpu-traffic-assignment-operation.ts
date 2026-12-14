// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkRoutingArrays} from '../../analysis-core/operations/cpu-network-routing';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {computeNetworkReachabilityOnCPU} from '../network-reachability/cpu-network-reachability-operation';
import {GPU_NETWORK_REACHABILITY_NONE} from '../network-reachability/index';
import {
  getTrafficAssignmentOperationPorts,
  type TrafficAssignmentOperationProps
} from './gpu-traffic-assignment-operation';
import {
  TRAFFIC_ASSIGNMENT_DEFAULT_LOCAL_ITERATIONS,
  type GPUTrafficAssignmentStatus
} from './traffic-assignment-parameters';

const LOADED = 1;
const UNREACHABLE = 2;
const UNRESOLVED = 3;

export type CPUTrafficAssignmentInput = {
  topology: {offsets: Uint32Array; neighbors: Uint32Array; weights: Float32Array};
  originNodes: Uint32Array;
  origins: Uint32Array;
  destinations: Uint32Array;
  flows: Float32Array;
};

export type CPUTrafficAssignmentResult = {
  edgeVolumes: Float32Array;
  totalLoadedDemand: Float32Array;
  unreachableDemand: Float32Array;
  unresolvedDemand: Float32Array;
  status: Record<keyof GPUTrafficAssignmentStatus, Uint32Array>;
};

export type CPUTrafficAssignmentOptions = Pick<
  TrafficAssignmentOperationProps,
  'maximumIterations' | 'maximumTieIterations' | 'localIterations' | 'maximumPathLength'
>;

/**
 * Fixed-cost all-or-nothing assignment for resident CPU columns.
 *
 * What differs from the GPU contributor
 *
 * - Travel cost and demand arithmetic use float64 until publication. Near ties or sums outside
 *   float32 range can therefore route different trips. Ordinary exact ties use the same policy.
 *   Demand totals accumulate in OD row order. Edge sums accumulate one source at a time,
 *   ordered by the first row that requires its search, with OD row order within each source.
 * - Searches run to completion unless a round budget is supplied. The deterministic CPU frontier
 *   and GPU workgroup scheduling can exhaust different round budgets on the same network.
 *   A CPU budget covering as many hops as nodes uses the unbounded search.
 * - The default walk bound is nodeCount − 1. An explicit maximumPathLength still withholds a whole
 *   trip when exceeded. GPU binding and command limits do not apply.
 */
export function computeTrafficAssignmentOnCPU(
  input: CPUTrafficAssignmentInput,
  options: CPUTrafficAssignmentOptions = {}
): CPUTrafficAssignmentResult {
  const id = 'computeTrafficAssignmentOnCPU';
  const {topology, originNodes, origins, destinations, flows} = input;
  const nodeCount = validateNetworkRoutingArrays(topology, id);
  validateCapacity(id, 'topology.offsets.length', topology.offsets.length, 2);
  const edgeCount = topology.neighbors.length;
  validateViewLength(id, 'origins', origins, flows.length, 'flows.length');
  validateViewLength(id, 'destinations', destinations, flows.length, 'flows.length');
  validateCapacity(id, 'originNodes.length', originNodes.length, flows.length > 0 ? 1 : 0);
  const maximumPathLength = options.maximumPathLength ?? nodeCount - 1;
  validateCapacity(id, 'maximumPathLength', maximumPathLength, 0);
  for (const name of ['maximumIterations', 'maximumTieIterations', 'localIterations'] as const) {
    const value = options[name];
    if (value !== undefined) validateCapacity(id, name, value, 1);
  }
  validateRequirement(id, topology.offsets[0] === 0, 'topology.offsets must start at 0');
  for (let node = 1; node <= nodeCount; node++) {
    validateRequirement(
      id,
      topology.offsets[node] >= topology.offsets[node - 1] && topology.offsets[node] <= edgeCount,
      `topology.offsets must be nondecreasing and at most ${edgeCount}; row ${node} is invalid`
    );
  }
  validateRequirement(
    id,
    topology.offsets[nodeCount] === edgeCount,
    `topology.offsets must end at edge count ${edgeCount}`
  );

  const localIterations = options.localIterations ?? TRAFFIC_ASSIGNMENT_DEFAULT_LOCAL_ITERATIONS;
  // A simple shortest path has at most nodeCount - 1 hops. One more frontier pass proves it final.
  // Compare the rounds before multiplying so a loose budget cannot exceed the helper's uint32 limit.
  const fullSearchRounds = Math.ceil(nodeCount / localIterations);
  const searchOptions = {
    maximumIterations:
      (options.maximumIterations ?? Infinity) < fullSearchRounds
        ? options.maximumIterations
        : undefined,
    maximumTieIterations:
      (options.maximumTieIterations ?? Infinity) < fullSearchRounds
        ? options.maximumTieIterations
        : undefined,
    localIterations
  };
  const rowsBySource = new Map<number, number[]>();
  const rowKinds = new Uint8Array(flows.length);
  let invalidCount = 0;
  for (let row = 0; row < flows.length; row++) {
    const origin = origins[row];
    const destination = destinations[row];
    const demand = flows[row];
    const source = originNodes[origin];
    if (
      origin >= originNodes.length ||
      source >= nodeCount ||
      destination >= nodeCount ||
      !Number.isFinite(demand) ||
      demand < 0
    ) {
      invalidCount++;
      continue;
    }
    if (demand === 0) continue;
    if (source === destination) {
      rowKinds[row] = LOADED;
    } else if (edgeCount === 0) {
      rowKinds[row] = UNREACHABLE;
    } else {
      const sourceRows = rowsBySource.get(source);
      if (sourceRows) sourceRows.push(row);
      else rowsBySource.set(source, [row]);
    }
  }

  const edgeSums = new Float64Array(edgeCount);
  const path = new Uint32Array(Math.min(maximumPathLength, nodeCount - 1));
  let iterationLimitReached = 0;
  for (const [source, sourceRows] of rowsBySource) {
    const search = computeNetworkReachabilityOnCPU(
      {topology, startNodes: Uint32Array.of(source)},
      searchOptions
    );
    if (search.converged[0] === 0) {
      for (const row of sourceRows) rowKinds[row] = UNRESOLVED;
      iterationLimitReached = 1;
      continue;
    }
    for (const row of sourceRows) {
      const destination = destinations[row];
      if (search.predecessors[destination] === GPU_NETWORK_REACHABILITY_NONE) {
        rowKinds[row] = UNREACHABLE;
        continue;
      }
      let node = destination;
      let hopCount = 0;
      while (node !== source && hopCount < path.length) {
        const edge = search.predecessorEdges[node];
        const parent = search.predecessors[node];
        if (edge >= edgeCount || parent >= nodeCount) break;
        path[hopCount++] = edge;
        node = parent;
      }
      if (node !== source) {
        rowKinds[row] = UNRESOLVED;
        if (hopCount === path.length) iterationLimitReached = 1;
        continue;
      }
      rowKinds[row] = LOADED;
      const demand = flows[row];
      for (let hop = 0; hop < hopCount; hop++) edgeSums[path[hop]] += demand;
    }
  }

  let loaded = 0;
  let unreachable = 0;
  let unresolved = 0;
  let unresolvedCount = 0;
  for (let row = 0; row < flows.length; row++) {
    switch (rowKinds[row]) {
      case LOADED:
        loaded += flows[row];
        break;
      case UNREACHABLE:
        unreachable += flows[row];
        break;
      case UNRESOLVED:
        unresolved += flows[row];
        unresolvedCount++;
        break;
    }
  }
  const edgeVolumes = Float32Array.from(edgeSums);
  const totalLoadedDemand = Float32Array.of(loaded);
  const unreachableDemand = Float32Array.of(unreachable);
  const unresolvedDemand = Float32Array.of(unresolved);
  const numericalOverflow = Number(
    !Number.isFinite(totalLoadedDemand[0]) ||
      !Number.isFinite(unreachableDemand[0]) ||
      !Number.isFinite(unresolvedDemand[0]) ||
      edgeVolumes.some(value => !Number.isFinite(value))
  );
  return {
    edgeVolumes,
    totalLoadedDemand,
    unreachableDemand,
    unresolvedDemand,
    status: {
      complete: Uint32Array.of(
        Number(invalidCount === 0 && unresolvedCount === 0 && numericalOverflow === 0)
      ),
      converged: Uint32Array.of(Number(unresolvedCount === 0)),
      iterationLimitReached: Uint32Array.of(iterationLimitReached),
      invalidCount: Uint32Array.of(invalidCount),
      unresolvedCount: Uint32Array.of(unresolvedCount),
      numericalOverflow: Uint32Array.of(numericalOverflow)
    }
  };
}

/** CPU operation using the same logical graph names as GPUTrafficAssignmentOperation. */
export class CPUTrafficAssignmentOperation extends CPUAnalysisOperation {
  constructor(originalProps: TrafficAssignmentOperationProps) {
    const {id, props, inputs, outputs} = getTrafficAssignmentOperationPorts(originalProps, false);
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: values}) {
        const topology = {
          offsets: getCPUOperationUint32Rows(id, values, 'offsets'),
          neighbors: getCPUOperationUint32Rows(id, values, 'neighbors'),
          weights: getCPUOperationFloat32Rows(id, values, 'weights')
        };
        validateViewLength(
          id,
          'topology.offsets',
          topology.offsets,
          props.nodeCount + 1,
          'nodeCount + 1'
        );
        validateViewLength(
          id,
          'topology.neighbors',
          topology.neighbors,
          props.edgeCount,
          'edgeCount'
        );
        const result = computeTrafficAssignmentOnCPU(
          {
            topology,
            originNodes: getCPUOperationUint32Rows(id, values, 'originNodes'),
            origins: getCPUOperationUint32Rows(id, values, 'origins'),
            destinations: getCPUOperationUint32Rows(id, values, 'destinations'),
            flows: getCPUOperationFloat32Rows(id, values, 'flows')
          },
          props
        );
        const ports = {
          edgeVolumes: result.edgeVolumes,
          totalLoadedDemand: result.totalLoadedDemand,
          unreachableDemand: result.unreachableDemand,
          unresolvedDemand: result.unresolvedDemand,
          ...result.status
        };
        return Object.fromEntries(
          Object.entries(ports).map(([name, rows]) => [outputs[name].value, rows])
        );
      }
    });
  }
}
