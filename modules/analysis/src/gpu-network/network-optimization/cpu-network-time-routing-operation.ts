// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {type GPUCPUResult} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import type {
  NetworkScheduledRoutingOperationProps,
  NetworkTimeRoutingOperationProps
} from './gpu-network-time-routing-operation';
import {getNetworkTimeRoutingOperationPorts} from './network-time-routing-operation-ports';

import {
  getNetworkOptimizationCPUStatus,
  type NetworkOptimizationCPUStatus
} from './network-optimization-status';

import {
  getNetworkTimeRoutingCostRowsPerTransition,
  getNetworkTimeRoutingScheduleCostRequirement,
  validateNetworkTimeRoutingBudget,
  validateNetworkTimeRoutingOptions,
  type NetworkTimeRoutingSchedule
} from './network-time-routing-parameters';
import {
  getNetworkTimeRoutingScheduledArrival,
  isNetworkTimeRoutingScheduledCostValid
} from './time-routing-schedule/network-time-routing-schedule-cpu';

const NONE = 0xffffffff;

/** Packed routing inputs and cost layout, matching GPUNetworkTimeRouting. */
export type CPUNetworkTimeRoutingInput = Pick<
  NetworkTimeRoutingOperationProps,
  'costModel' | 'samplesPerTransition' | 'waitingPolicy' | 'maximumRelaxations'
> & {
  stateVertices: Uint32Array;
  transitions: Uint32Array;
  costs: Float32Array;
  endpoints: Uint32Array;
  departure: Float32Array;
};

/** Packed routing inputs for closed windows or timetable legs. */
export type CPUNetworkScheduledRoutingInput = Omit<
  CPUNetworkTimeRoutingInput,
  'costModel' | 'samplesPerTransition' | 'waitingPolicy' | 'maximumRelaxations'
> & {schedule: NetworkTimeRoutingSchedule};

type NetworkTimeRoutingCPUInput = CPUNetworkTimeRoutingInput & {
  schedule?: NetworkTimeRoutingSchedule;
};

/** Retained float64 labels for consumers that must round only their final output. @internal */
export type NetworkTimeRoutingFloat64Result = {
  arrivals: Float64Array;
  elapsedTimes: Float64Array;
  predecessorTransitions: Uint32Array;
  valid: number;
  converged: number;
  targetState: number;
  arrivalTime: number;
  iterationCount: number;
};

/** Validates compile-time routing shape/model props without GPU-only caps. @internal */
export function validateNetworkTimeRoutingOperationProps(
  id: string,
  props: Pick<
    NetworkTimeRoutingOperationProps,
    | 'stateCount'
    | 'transitionCount'
    | 'costModel'
    | 'samplesPerTransition'
    | 'waitingPolicy'
    | 'maximumRelaxations'
  > & {schedule?: NetworkTimeRoutingSchedule}
): void {
  validateCapacity(id, 'stateCount', props.stateCount);
  validateCapacity(id, 'transitionCount', props.transitionCount, 0);
  validateNetworkTimeRoutingOptions(id, props);
  if (props.costModel === 'piecewise-arrival')
    validateCapacity(id, 'samplesPerTransition', props.samplesPerTransition as number, 2);
  if (props.maximumRelaxations !== undefined)
    validateCapacity(id, 'maximumRelaxations', props.maximumRelaxations, 0);
  if (props.schedule?.maximumIterations !== undefined)
    validateCapacity(id, 'schedule.maximumIterations', props.schedule.maximumIterations, 0);
}

/**
 * Budgeted label correction with float64 labels. Scan order and strict improvements preserve the
 * GPU's predecessor tie rule. Used by the percentile twin without an intermediate float32 cast.
 * departureTime overrides the one-row departure for a float64 departure window. @internal
 */
export function computeNetworkTimeRoutingFloat64(
  input: NetworkTimeRoutingCPUInput,
  departureTime: number = input.departure[0]
): NetworkTimeRoutingFloat64Result {
  const id = 'network-time-routing';
  validateNetworkTimeRoutingOptions(id, input);
  const stateCount = input.stateVertices.length;
  validateNetworkTimeRoutingBudget(id, input, stateCount, 0xffffffff);
  const sampleCount = getNetworkTimeRoutingCostRowsPerTransition(input);
  validateRequirement(
    id,
    input.costModel !== 'piecewise-arrival' || (Number.isInteger(sampleCount) && sampleCount >= 2),
    'samplesPerTransition must be at least two for piecewise costs'
  );
  const maximumIterations =
    input.schedule?.maximumIterations ?? input.maximumRelaxations ?? stateCount;
  return prepareNetworkTimeRoutingFloat64(id, input, sampleCount, maximumIterations)(departureTime);
}

/** Validate resolved row counts once for a batch with a validated model and budget. @internal */
export function prepareNetworkTimeRoutingFloat64(
  id: string,
  input: NetworkTimeRoutingCPUInput,
  sampleCount: number,
  maximumIterations: number
): (departureTime?: number) => NetworkTimeRoutingFloat64Result {
  const {transitions, costs, endpoints, departure, schedule} = input;
  validateRequirement(
    id,
    transitions.length % 2 === 0,
    'transitions must hold two components per row'
  );
  const transitionCount = transitions.length / 2;
  validateRequirement(
    id,
    costs.length === transitionCount * sampleCount * 2,
    schedule
      ? getNetworkTimeRoutingScheduleCostRequirement(schedule.kind)
      : 'costs length must match transitions and samplesPerTransition'
  );
  validateRequirement(
    id,
    endpoints.length === 2,
    'endpoints must hold initial state and destination vertex'
  );
  validateRequirement(id, departure.length === 1, 'departure must hold one row');
  return (departureTime = departure[0]) =>
    solveNetworkTimeRoutingFloat64(
      input,
      sampleCount,
      maximumIterations,
      transitionCount,
      departureTime
    );
}

/** Live row contents are checked for each solve. */
function solveNetworkTimeRoutingFloat64(
  input: NetworkTimeRoutingCPUInput,
  sampleCount: number,
  maximumIterations: number,
  transitionCount: number,
  departureTime: number
): NetworkTimeRoutingFloat64Result {
  const {stateVertices, transitions, costs, endpoints, schedule} = input;
  const stateCount = stateVertices.length;
  const arrivals = new Float64Array(stateCount).fill(Infinity);
  const elapsedTimes = new Float64Array(stateCount).fill(Infinity);
  const predecessorTransitions = new Uint32Array(stateCount).fill(NONE);
  const result: NetworkTimeRoutingFloat64Result = {
    arrivals,
    elapsedTimes,
    predecessorTransitions,
    valid: 0,
    converged: 0,
    targetState: NONE,
    arrivalTime: Infinity,
    iterationCount: 0
  };
  const initial = endpoints[0];
  if (initial >= stateCount || !Number.isFinite(departureTime) || departureTime < 0) return result;
  // Contents that the shader declares invalid produce its initialized missing labels/status.
  for (let edge = 0; edge < transitionCount; edge++) {
    if (transitions[edge * 2] >= stateCount || transitions[edge * 2 + 1] >= stateCount)
      return result;
    if (schedule) {
      if (!isNetworkTimeRoutingScheduledCostValid(schedule.kind, costs, edge)) return result;
    } else if (input.costModel === 'piecewise-arrival') {
      let previousDeparture = -1;
      let previousArrival = -1;
      for (let sample = 0; sample < sampleCount; sample++) {
        const offset = (edge * sampleCount + sample) * 2;
        const sampleDeparture = costs[offset];
        const sampleArrival = costs[offset + 1];
        if (
          !Number.isFinite(sampleDeparture) ||
          !Number.isFinite(sampleArrival) ||
          sampleDeparture < 0 ||
          sampleDeparture <= previousDeparture ||
          sampleArrival < sampleDeparture ||
          sampleArrival < previousArrival
        )
          return result;
        previousDeparture = sampleDeparture;
        previousArrival = sampleArrival;
      }
    } else {
      const base = costs[edge * 2];
      const slope = costs[edge * 2 + 1];
      if (!Number.isFinite(base) || !Number.isFinite(slope) || base < 0 || slope < 0) return result;
    }
  }
  result.valid = 1;
  arrivals[initial] = departureTime;
  elapsedTimes[initial] = 0;
  for (let round = 0; round < maximumIterations; round++) {
    result.iterationCount++;
    let changed = false;
    for (let edge = 0; edge < transitionCount; edge++) {
      const source = transitions[edge * 2];
      const destination = transitions[edge * 2 + 1];
      const time = schedule ? arrivals[source] : elapsedTimes[source];
      if (!Number.isFinite(time)) continue;
      let candidate: number;
      if (schedule) {
        candidate = getNetworkTimeRoutingScheduledArrival(schedule.kind, costs, edge, time);
        if (candidate === Infinity) continue;
      } else if (input.costModel === 'piecewise-arrival') {
        const base = edge * sampleCount * 2;
        if (time <= costs[base] - departureTime) candidate = costs[base + 1] - departureTime;
        else {
          const last = base + (sampleCount - 1) * 2;
          candidate = time + Math.max(0, costs[last + 1] - costs[last]);
          for (let sample = 1; sample < sampleCount; sample++) {
            const right = base + sample * 2;
            if (time <= costs[right] - departureTime) {
              const fraction =
                (time - (costs[right - 2] - departureTime)) / (costs[right] - costs[right - 2]);
              candidate = Math.max(
                time,
                time +
                  (costs[right - 1] - costs[right - 2]) +
                  (costs[right + 1] - costs[right] - (costs[right - 1] - costs[right - 2])) *
                    fraction
              );
              break;
            }
          }
        }
      } else
        candidate =
          time + costs[edge * 2] + costs[edge * 2 + 1] * departureTime + costs[edge * 2 + 1] * time;
      if (!Number.isFinite(candidate)) {
        result.valid = 0;
        return result;
      }
      if (candidate < (schedule ? arrivals[destination] : elapsedTimes[destination])) {
        elapsedTimes[destination] = schedule ? candidate - departureTime : candidate;
        arrivals[destination] = schedule ? candidate : departureTime + candidate;
        predecessorTransitions[destination] = edge;
        changed = true;
      }
    }
    if (!changed) {
      result.converged = 1;
      break;
    }
  }
  let bestLabel = Infinity;
  for (let state = 0; state < stateCount; state++) {
    const label = schedule ? arrivals[state] : elapsedTimes[state];
    if (stateVertices[state] === endpoints[1] && label < bestLabel) {
      bestLabel = label;
      result.targetState = state;
      result.arrivalTime = arrivals[state];
    }
  }
  return result;
}

/** CPU routing payload and row-scoped float32 representability evidence. */
export type CPUNetworkTimeRoutingResult = {
  arrivals: Float32Array;
  /** Relative seconds since departure, one per expanded state. */
  elapsedTimes?: Float32Array;
  predecessorTransitions: Uint32Array;
  summary: Uint32Array;
  status: NetworkOptimizationCPUStatus;
  /** One per state: finite float64 arrival rounded to a nonfinite float32 value. */
  unrepresentable: Uint32Array;
};

/**
 * Computes earliest arrivals and predecessor transitions in float64, then rounds once.
 * Summary is [valid, converged, targetState, float32 arrival bits]; missing keys are 0xffffffff.
 *
 * What differs from the GPU contributor:
 * - GPU state, transition and sample caps are dropped. The selected budget bounds transition
 *   sweeps (default state count), including the final unchanged sweep that proves convergence.
 * - Float64 arithmetic can distinguish routes tied in float32 and accept arrivals that overflow
 *   shader arithmetic. Float32 output overflow becomes Infinity without clearing valid.
 * - Boarding uses each backend's stored absolute arrival label (float64 on CPU, float32 on GPU).
 *   If a window's exact interpolated arrival rounds to the connecting departure, a mathematically
 *   late traveler can board. Convergence certifies the result at the backend's working precision.
 * - Both backends use strict improvement in transition scan order and lowest-state target ties.
 *
 * @throws If transitions, costs, endpoints or departure have inconsistent array lengths.
 */
export function computeNetworkTimeRoutingOnCPU(
  input: CPUNetworkTimeRoutingInput & {schedule?: NetworkTimeRoutingSchedule}
): CPUNetworkTimeRoutingResult {
  return publishNetworkTimeRoutingCPUResult(computeNetworkTimeRoutingFloat64(input));
}

function publishNetworkTimeRoutingCPUResult(
  result: NetworkTimeRoutingFloat64Result
): CPUNetworkTimeRoutingResult {
  const arrivalBits = new Uint32Array(new Float32Array([result.arrivalTime]).buffer)[0];
  const summary = new Uint32Array([
    result.valid,
    result.converged,
    result.targetState,
    arrivalBits
  ]);
  return {
    arrivals: Float32Array.from(result.arrivals),
    elapsedTimes: Float32Array.from(result.elapsedTimes),
    unrepresentable: Uint32Array.from(result.arrivals, value =>
      Number.isFinite(value) && !Number.isFinite(Math.fround(value)) ? 1 : 0
    ),
    predecessorTransitions: result.predecessorTransitions,
    summary,
    status: getNetworkOptimizationCPUStatus(summary, result.iterationCount)
  };
}

/** CPU twin with float64 labels. GPU shape caps are dropped; budgets bind. */
export class CPUNetworkTimeRoutingOperation extends CPUAnalysisOperation {
  constructor(
    inputProps: NetworkTimeRoutingOperationProps | NetworkScheduledRoutingOperationProps
  ) {
    const plan = getNetworkTimeRoutingOperationPorts(inputProps);
    const {props} = plan;
    const id = props.id ?? 'network-time-routing';
    validateNetworkTimeRoutingOperationProps(id, props);
    const sampleCount = getNetworkTimeRoutingCostRowsPerTransition(props);
    const maximumIterations =
      props.schedule?.maximumIterations ?? props.maximumRelaxations ?? props.stateCount;
    super({
      id,
      inputs: plan.inputs,
      outputs: getContributorOutputDeclarations(plan.outputs),
      execute({inputs}) {
        const stateVertices = getCPUOperationUint32Rows(id, inputs, 'stateVertices');
        const transitions = getCPUOperationUint32Rows(id, inputs, 'transitions', 'uint32x2');
        if (stateVertices.length !== props.stateCount)
          throw new Error(`${id} stateVertices length must equal stateCount`);
        if (transitions.length !== props.transitionCount * 2)
          throw new Error(`${id} transitions length must equal transitionCount * 2`);
        const input: NetworkTimeRoutingCPUInput = {
          stateVertices,
          transitions,
          costs: getCPUOperationFloat32Rows(id, inputs, 'costs', 'float32x2'),
          endpoints: getCPUOperationUint32Rows(id, inputs, 'endpoints'),
          departure: getCPUOperationFloat32Rows(id, inputs, 'departure'),
          costModel: props.costModel,
          schedule: props.schedule
        };
        const result = publishNetworkTimeRoutingCPUResult(
          prepareNetworkTimeRoutingFloat64(id, input, sampleCount, maximumIterations)()
        );
        const {status, ...primaryRows} = result;
        const outputRows = {...primaryRows, ...status};
        return Object.fromEntries<GPUCPUResult>(
          Object.entries(plan.outputs).map(([port, output]) => {
            const rows = outputRows[port as keyof typeof outputRows];
            if (rows === undefined) {
              throw new Error(`${id} output.${port} has no CPU result`);
            }
            return [output.value, rows] as const;
          })
        );
      }
    });
  }
}
