// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import type {GPUNetworkStopTourStatus} from './gpu-network-stop-tour';
import {
  getStopTourOperationPorts,
  type NetworkStopTourOperationProps
} from './gpu-network-stop-tour-operation';
import {
  resolveCPUStopTourOptions,
  STOP_TOUR_NONE,
  type GPUNetworkStopTourMethod
} from './stop-tour-parameters';

/** Compact matrix arrays and optional caller identities and search evidence. */
export type CPUNetworkStopTourInput = {
  costs: Float32Array;
  startNodes: Uint32Array;
  targetNodes: Uint32Array;
  matrixConverged?: Uint32Array;
  /** One-row matrix search budget flag. Any nonzero value suppresses scoring. */
  matrixIterationLimitReached?: Uint32Array;
  sourceComplete?: Uint32Array;
  stopIds?: Uint32Array;
  initialOrder?: Uint32Array;
};

export type CPUNetworkStopTourOptions = {
  direction?: NetworkStopTourOperationProps['direction'];
  method?: GPUNetworkStopTourMethod;
  maximumIterations?: number;
};

export type CPUNetworkStopTourResult = {
  stopRows: Uint32Array;
  stopNodes: Uint32Array;
  sourceStopIds: Uint32Array;
  cost: Float32Array;
  validity: Uint32Array;
  status: Record<keyof GPUNetworkStopTourStatus, Uint32Array>;
};

type ArcCost = (firstStop: number, lastStop: number) => bigint | undefined;

function computeExactOrder(stopCount: number, getArcCost: ArcCost) {
  const endStop = stopCount - 1;
  const fullSet = (1 << (stopCount - 2)) - 1;
  type Suffix = {cost: bigint; nextStop: number};
  const memo = new Map<number, Suffix | null>();
  function solve(currentStop: number, remaining: number): Suffix | null {
    if (remaining === 0) {
      const cost = getArcCost(currentStop, endStop);
      return cost === undefined ? null : {cost, nextStop: endStop};
    }
    const key = remaining * endStop + currentStop;
    const previous = memo.get(key);
    if (previous !== undefined) return previous;
    let best: Suffix | null = null;
    for (let nextStop = 1; nextStop < endStop; nextStop++) {
      const stopBit = 1 << (nextStop - 1);
      if ((remaining & stopBit) === 0) continue;
      const arc = getArcCost(currentStop, nextStop);
      if (arc === undefined) continue;
      const suffix = solve(nextStop, remaining ^ stopBit);
      if (suffix === null) continue;
      const cost = arc + suffix.cost;
      if (best === null || cost < best.cost) best = {cost, nextStop};
    }
    memo.set(key, best);
    return best;
  }

  const root = solve(0, fullSet);
  if (root === null) return {cost: undefined, order: []};
  const order = [0];
  let remaining = fullSet;
  while (remaining !== 0) {
    const nextStop = solve(order[order.length - 1], remaining)!.nextStop;
    order.push(nextStop);
    remaining ^= 1 << (nextStop - 1);
  }
  order.push(endStop);
  return {cost: root.cost, order};
}

function getRouteCost(order: readonly number[], getArcCost: ArcCost): bigint | undefined {
  let cost = 0n;
  for (let position = 1; position < order.length; position++) {
    const arc = getArcCost(order[position - 1], order[position]);
    if (arc === undefined) return undefined;
    cost += arc;
  }
  return cost;
}

function computeTwoOptOrder(seed: number[], getArcCost: ArcCost, maximumIterations: number) {
  let order = seed;
  let cost = getRouteCost(order, getArcCost);
  let iterationCount = 0;
  let converged = false;
  while (iterationCount < maximumIterations) {
    iterationCount++;
    let bestCost = cost;
    let bestOrder = order;
    for (let firstPosition = 1; firstPosition < order.length - 2; firstPosition++) {
      for (let lastPosition = firstPosition + 1; lastPosition < order.length - 1; lastPosition++) {
        const candidate = [
          ...order.slice(0, firstPosition),
          ...order.slice(firstPosition, lastPosition + 1).reverse(),
          ...order.slice(lastPosition + 1)
        ];
        const candidateCost = getRouteCost(candidate, getArcCost);
        if (candidateCost !== undefined && (bestCost === undefined || candidateCost < bestCost)) {
          bestCost = candidateCost;
          bestOrder = candidate;
        }
      }
    }
    if (bestOrder === order) {
      converged = true;
      break;
    }
    order = bestOrder;
    cost = bestCost;
  }
  return {order, cost, iterationCount, converged};
}

function getExactCostBits(cost: bigint | undefined): number {
  if (cost === undefined) return 0x7f800000;
  if (cost < 0x1000000n) return Number(cost);
  const shift = cost.toString(2).length - 24;
  if (shift > 253) return 0x7f800000;
  const scale = 1n << BigInt(shift);
  let significand = cost / scale;
  const doubledRemainder = (cost % scale) * 2n;
  if (doubledRemainder > scale || (doubledRemainder === scale && (significand & 1n) !== 0n)) {
    significand++;
  }
  // The significand includes its leading bit, which contributes the exponent bias of one.
  return shift * 0x800000 + Number(significand);
}

/**
 * CPU twin for packed matrices already on the host. Prefer it for small host-resident inputs.
 *
 * What differs from the GPU contributor:
 * - The CPU memoizes only reached suffixes and uses bigint for exact comparisons. Both forms
 *   round once to binary32.
 * - CPU exact mode allows up to 16 stops to bound subset memoization. CPU 2-opt is limited
 *   by host matrix indexing and its uint32 iteration counter. GPU grid and graph limits
 *   do not apply.
 */
export function computeNetworkStopTourOnCPU(
  input: CPUNetworkStopTourInput,
  options: CPUNetworkStopTourOptions = {}
): CPUNetworkStopTourResult {
  const id = 'computeNetworkStopTourOnCPU';
  const stopCount = input.startNodes.length;
  const {method, maximumIterations} = resolveCPUStopTourOptions(
    id,
    stopCount,
    options.method,
    options.maximumIterations,
    input.initialOrder !== undefined
  );
  const direction = options.direction ?? 'start-to-target';
  validateRequirement(
    id,
    direction === 'start-to-target' || direction === 'target-to-start',
    "direction must be 'start-to-target' or 'target-to-start'"
  );
  validateViewLength(id, 'costs', input.costs, stopCount * stopCount);
  validateViewLength(id, 'targetNodes', input.targetNodes, stopCount);
  if (input.stopIds) validateViewLength(id, 'stopIds', input.stopIds, stopCount);
  if (input.initialOrder) validateViewLength(id, 'initialOrder', input.initialOrder, stopCount);
  if (input.matrixConverged) validateViewLength(id, 'matrixConverged', input.matrixConverged, 1);
  if (input.matrixIterationLimitReached) {
    validateViewLength(id, 'matrixIterationLimitReached', input.matrixIterationLimitReached, 1);
  }
  if (input.sourceComplete) validateViewLength(id, 'sourceComplete', input.sourceComplete, 1);

  const seed = Array.from(input.initialOrder ?? input.startNodes.keys());
  const ready =
    (input.matrixConverged?.[0] ?? 1) === 1 &&
    (input.matrixIterationLimitReached?.[0] ?? 0) === 0 &&
    (input.sourceComplete?.[0] ?? 1) === 1 &&
    input.startNodes.every(
      (node, row) => node !== STOP_TOUR_NONE && node === input.targetNodes[row]
    ) &&
    seed[0] === 0 &&
    seed[stopCount - 1] === stopCount - 1 &&
    seed.every(row => row < stopCount) &&
    new Set(seed).size === stopCount;
  let order: readonly number[] = [];
  let cost: bigint | undefined;
  let converged = false;
  let iterationCount = 0;
  if (ready) {
    const words = new Uint32Array(input.costs.buffer, input.costs.byteOffset, input.costs.length);
    const arcCosts = Array.from(words, word => {
      if ((word & 0x7fffffff) === 0) return 0n;
      if (word >= 0x7f800000) return undefined;
      const exponent = (word >>> 23) & 0xff;
      const significand = (word & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
      return BigInt(significand) << BigInt(Math.max(0, exponent - 1));
    });
    const getArcCost: ArcCost = (firstStop, lastStop) =>
      arcCosts[
        direction === 'start-to-target'
          ? firstStop * stopCount + lastStop
          : lastStop * stopCount + firstStop
      ];
    if (method === 'exact') {
      ({cost, order} = computeExactOrder(stopCount, getArcCost));
      converged = true;
    } else {
      ({order, cost, iterationCount, converged} = computeTwoOptOrder(
        seed,
        getArcCost,
        maximumIterations
      ));
    }
  }
  const stopRows = new Uint32Array(stopCount).fill(STOP_TOUR_NONE);
  const stopNodes = new Uint32Array(stopRows);
  const sourceStopIds = new Uint32Array(stopRows);
  if (cost !== undefined) {
    const stopIds = input.stopIds ?? input.startNodes;
    for (let position = 0; position < stopCount; position++) {
      const row = order[position];
      stopRows[position] = row;
      stopNodes[position] = input.startNodes[row];
      sourceStopIds[position] = stopIds[row];
    }
  }
  return {
    stopRows,
    stopNodes,
    sourceStopIds,
    cost: new Float32Array(Uint32Array.of(getExactCostBits(cost)).buffer),
    validity: Uint32Array.of(Number(cost !== undefined)),
    status: {
      complete: Uint32Array.of(Number(ready && method === 'exact')),
      converged: Uint32Array.of(Number(converged)),
      iterationCount: Uint32Array.of(iterationCount),
      iterationLimitReached: Uint32Array.of(Number(ready && method === 'two-opt' && !converged)),
      approximation: Uint32Array.of(Number(method === 'two-opt'))
    }
  };
}

/** CPU graph operation with the same names and destinations as the GPU form and host-side bounds. */
export class CPUNetworkStopTourOperation extends CPUAnalysisOperation {
  constructor(originalProps: NetworkStopTourOperationProps) {
    const {props, id, inputs: inputPorts, outputs} = getStopTourOperationPorts(originalProps);
    resolveCPUStopTourOptions(
      id,
      props.stopCount,
      props.method,
      props.maximumIterations,
      props.initialOrder !== undefined
    );
    super({
      id,
      inputs: inputPorts,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs}) {
        const getUintRows = (port: string) => getCPUOperationUint32Rows(id, inputs, port);
        const startNodes = getUintRows('startNodes');
        validateViewLength(id, 'startNodes', startNodes, props.stopCount);
        const result = computeNetworkStopTourOnCPU(
          {
            startNodes,
            targetNodes: getUintRows('targetNodes'),
            costs: getCPUOperationFloat32Rows(id, inputs, 'costs'),
            matrixConverged:
              props.matrixConverged === undefined ? undefined : getUintRows('matrixConverged'),
            matrixIterationLimitReached:
              props.matrixIterationLimitReached === undefined
                ? undefined
                : getUintRows('matrixIterationLimitReached'),
            sourceComplete:
              props.sourceComplete === undefined ? undefined : getUintRows('sourceComplete'),
            stopIds: props.stopIds === undefined ? undefined : getUintRows('stopIds'),
            initialOrder: props.initialOrder === undefined ? undefined : getUintRows('initialOrder')
          },
          props
        );
        const {status, ...destinations} = result;
        const rows = {...destinations, ...status};
        return Object.fromEntries(
          Object.entries(outputs).map(([port, output]) => [
            output.value,
            rows[port as keyof typeof rows]
          ])
        );
      }
    });
  }
}
