// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../../analysis-core/operations/contributor-output-declarations';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationInt32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {
  getNetworkCirculationOperationPorts,
  type NetworkCirculationOperationProps
} from './gpu-network-circulation-operation';
import {
  NETWORK_CIRCULATION_DEFAULT_ITERATIONS,
  NETWORK_CIRCULATION_ID,
  NETWORK_CIRCULATION_MAXIMUM_TOTAL_CAPACITY,
  NETWORK_CIRCULATION_MAXIMUM_UNIT_COST,
  validateNetworkCirculationShape,
  type GPUNetworkCirculationStatus
} from './network-circulation-parameters';

export type NetworkCirculationCPUInputs = {
  edges: Uint32Array;
  capacities: Uint32Array;
  costs: Int32Array;
  lowerBounds?: Uint32Array;
};
export type NetworkCirculationCPUResult = {
  flow: Uint32Array;
  exactCost: Uint32Array;
  validity: Uint32Array;
  status: Record<keyof GPUNetworkCirculationStatus, Uint32Array>;
};
export type NetworkCirculationCPUOptions = Pick<
  NetworkCirculationOperationProps,
  'id' | 'nodeCount' | 'maximumIterations'
>;

/**
 * Computes the same integral circulation for packed CPU rows. Prefer the CPU operation
 * or this function when the rows are already on the CPU.
 *
 * What differs from the GPU contributor:
 * - CPU shape errors throw directly. Invalid edge contents return the same flags and zero rows.
 * - GPU-only reference size and iteration caps do not apply. The total capacity, unit-cost
 *   bounds and default budget are shared. CPU distances and the objective fit exactly in
 *   Float64 on the supported integer domain, with the objective packed to two uint32 words.
 * - Search order, tie handling and all status meanings are shared.
 */
export function computeNetworkCirculationOnCPU(
  inputs: NetworkCirculationCPUInputs,
  {
    id = NETWORK_CIRCULATION_ID,
    nodeCount,
    maximumIterations = NETWORK_CIRCULATION_DEFAULT_ITERATIONS
  }: NetworkCirculationCPUOptions
): NetworkCirculationCPUResult {
  const {edges, capacities, costs, lowerBounds} = inputs;
  const edgeCount = capacities.length;
  validateNetworkCirculationShape(
    id,
    nodeCount,
    edgeCount,
    maximumIterations,
    'capacities rows',
    false
  );
  validateRequirement(id, edges.length === 2 * edgeCount, 'edges must hold two endpoints per edge');
  validateRequirement(id, costs.length === edgeCount, 'costs must hold one row per edge');
  validateRequirement(
    id,
    lowerBounds === undefined || lowerBounds.length === edgeCount,
    'lowerBounds must hold one row per edge'
  );

  const flow = new Uint32Array(edgeCount);
  if (edgeCount === 0) return createResult(flow, 0, true, true, true, 0);
  let totalCapacity = 0;
  for (let edge = 0; edge < edgeCount; edge++) {
    totalCapacity += capacities[edge];
    if (
      edges[2 * edge] >= nodeCount ||
      edges[2 * edge + 1] >= nodeCount ||
      (lowerBounds?.[edge] ?? 0) > capacities[edge] ||
      totalCapacity > NETWORK_CIRCULATION_MAXIMUM_TOTAL_CAPACITY ||
      Math.abs(costs[edge]) > NETWORK_CIRCULATION_MAXIMUM_UNIT_COST
    ) {
      return createResult(flow, 0, false, false, false, 0);
    }
  }

  // Isolated vertices cannot contribute to feasibility or negative cycles. Compact incident
  // vertices in ascending ID order to retain the GPU's BFS root order, and leave arc rows intact.
  const incidentVertices = [...new Set(edges)].sort((left, right) => left - right);
  const incidentVertexCount = incidentVertices.length;
  const vertexRows = new Map<number, number>(incidentVertices.map((vertex, row) => [vertex, row]));
  const arcTails = Uint32Array.from(edges, vertex => vertexRows.get(vertex)!);
  const balance = new Int32Array(incidentVertexCount);
  const outgoing: number[][] = Array.from({length: incidentVertexCount}, () => []);
  for (let edge = 0; edge < edgeCount; edge++) {
    const tail = arcTails[2 * edge];
    const head = arcTails[2 * edge + 1];
    const lower = lowerBounds?.[edge] ?? 0;
    flow[edge] = lower;
    balance[tail] -= lower;
    balance[head] += lower;
    outgoing[tail].push(2 * edge);
    outgoing[head].push(2 * edge + 1);
  }
  let remaining = 0;
  for (const amount of balance) remaining += Math.max(0, amount);

  const arcHead = (arc: number) => arcTails[arc % 2 === 0 ? arc + 1 : arc - 1];
  const arcCapacity = (arc: number) => {
    const edge = Math.floor(arc / 2);
    return arc % 2 === 0 ? capacities[edge] - flow[edge] : flow[edge] - (lowerBounds?.[edge] ?? 0);
  };

  const predecessors = new Float64Array(incidentVertexCount);
  const queue = new Uint32Array(incidentVertexCount);
  const distances = new Float64Array(incidentVertexCount);
  const nextDistances = new Float64Array(incidentVertexCount);
  let complete = false;
  let iterationCount = 0;
  for (;;) {
    predecessors.fill(-1);
    const needsFeasibility = remaining !== 0;
    let endpoint = -1;
    if (needsFeasibility) {
      let queueLength = 0;
      for (let vertex = 0; vertex < incidentVertexCount; vertex++) {
        if (balance[vertex] <= 0) continue;
        predecessors[vertex] = -2;
        queue[queueLength++] = vertex;
      }
      for (let queueIndex = 0; queueIndex < queueLength; queueIndex++) {
        const vertex = queue[queueIndex];
        if (balance[vertex] < 0) {
          endpoint = vertex;
          break;
        }
        for (const arc of outgoing[vertex]) {
          const neighbor = arcHead(arc);
          if (predecessors[neighbor] !== -1 || arcCapacity(arc) === 0) continue;
          predecessors[neighbor] = arc;
          queue[queueLength++] = neighbor;
        }
      }
    } else {
      distances.fill(0);
      nextDistances.fill(0);
      for (let sweep = 0; sweep < incidentVertexCount; sweep++) {
        endpoint = -1;
        for (let arc = 0; arc < arcTails.length; arc++) {
          if (arcCapacity(arc) === 0) continue;
          const neighbor = arcHead(arc);
          const unitCost = costs[Math.floor(arc / 2)];
          const candidate = distances[arcTails[arc]] + (arc % 2 === 0 ? unitCost : -unitCost);
          if (candidate >= nextDistances[neighbor]) continue;
          nextDistances[neighbor] = candidate;
          predecessors[neighbor] = arc;
          endpoint = neighbor;
        }
        if (endpoint === -1) break;
        distances.set(nextDistances);
      }
      if (endpoint !== -1) {
        for (let hop = 0; hop < incidentVertexCount; hop++) {
          const arc = predecessors[endpoint];
          if (arc < 0) return createResult(flow.fill(0), 0, false, false, false, iterationCount);
          endpoint = arcTails[arc];
        }
      }
    }
    if (endpoint === -1) {
      complete = true;
      break;
    }
    if (iterationCount === maximumIterations) break;

    let cursor = endpoint;
    let increment = NETWORK_CIRCULATION_MAXIMUM_TOTAL_CAPACITY;
    let arcCount = 0;
    while (needsFeasibility ? predecessors[cursor] !== -2 : arcCount === 0 || cursor !== endpoint) {
      const arc = predecessors[cursor];
      if (arc < 0 || arcCount >= incidentVertexCount) {
        return createResult(flow.fill(0), 0, false, false, false, iterationCount);
      }
      increment = Math.min(increment, arcCapacity(arc));
      cursor = arcTails[arc];
      arcCount++;
    }
    if (needsFeasibility) {
      increment = Math.min(increment, balance[cursor], -balance[endpoint]);
      balance[cursor] -= increment;
      balance[endpoint] += increment;
      remaining -= increment;
    }
    cursor = endpoint;
    for (let hop = 0; hop < arcCount; hop++) {
      const arc = predecessors[cursor];
      flow[Math.floor(arc / 2)] += arc % 2 === 0 ? increment : -increment;
      cursor = arcTails[arc];
    }
    iterationCount++;
  }
  let objective = 0;
  for (let edge = 0; edge < edgeCount; edge++) objective += flow[edge] * costs[edge];
  return createResult(flow, objective, true, remaining === 0, complete, iterationCount);
}

function createResult(
  flow: Uint32Array,
  objective: number,
  validInput: boolean,
  feasible: boolean,
  complete: boolean,
  iterationCount: number
): NetworkCirculationCPUResult {
  const packedObjective = BigInt.asUintN(64, BigInt(objective));
  return {
    flow,
    exactCost: Uint32Array.of(
      Number(packedObjective & 0xffffffffn),
      Number(packedObjective >> 32n)
    ),
    validity: Uint32Array.of(Number(feasible)),
    status: {
      complete: Uint32Array.of(Number(complete)),
      converged: Uint32Array.of(Number(complete)),
      invalidCount: Uint32Array.of(Number(!validInput)),
      iterationCount: Uint32Array.of(iterationCount),
      iterationLimitReached: Uint32Array.of(Number(validInput && !complete))
    }
  };
}

/** CPU-resident twin of GPUNetworkCirculationOperation. */
export class CPUNetworkCirculationOperation extends CPUAnalysisOperation {
  constructor(props: NetworkCirculationOperationProps) {
    const {id, nodeCount, edgeCount, maximumIterations, inputs, outputs} =
      getNetworkCirculationOperationPorts(props, false);
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: inputRows}) {
        const capacities = getCPUOperationUint32Rows(id, inputRows, 'capacities');
        validateRequirement(
          id,
          capacities.length === edgeCount,
          'capacities must hold edgeCount rows'
        );
        const result = computeNetworkCirculationOnCPU(
          {
            edges: getCPUOperationUint32Rows(id, inputRows, 'edges', 'uint32x2'),
            capacities,
            costs: getCPUOperationInt32Rows(id, inputRows, 'costs'),
            lowerBounds:
              inputs['lowerBounds'] === undefined
                ? undefined
                : getCPUOperationUint32Rows(id, inputRows, 'lowerBounds')
          },
          {id, nodeCount, maximumIterations}
        );
        const rows: Record<string, Uint32Array> = {
          flow: result.flow,
          exactCost: result.exactCost,
          validity: result.validity,
          ...result.status
        };
        return Object.fromEntries(
          Object.entries(outputs).map(([port, output]) => [output.value, rows[port]])
        );
      }
    });
  }
}
