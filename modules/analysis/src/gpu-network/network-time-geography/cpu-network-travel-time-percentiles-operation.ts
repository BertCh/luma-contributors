// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  prepareNetworkTimeRoutingFloat64,
  validateNetworkTimeRoutingOperationProps,
  type CPUNetworkTimeRoutingInput
} from '../network-optimization/cpu-network-time-routing-operation';
import {
  getNetworkTimeRoutingCostRowsPerTransition,
  validateNetworkTimeRoutingBudget,
  validateNetworkTimeRoutingOptions,
  type NetworkTimeRoutingSchedule
} from '../network-optimization/network-time-routing-parameters';
import type {NetworkTravelTimePercentilesOperationProps} from './gpu-network-travel-time-percentiles-operation';
import {getNetworkTravelTimePercentilesOperationPorts} from './network-travel-time-percentiles-operation-ports';
import {getNetworkTravelTimePercentileRank} from './network-travel-time-percentile-rank';

/** Packed inputs for regular-window travel-time percentiles. */
export type CPUNetworkTravelTimePercentilesInput = Omit<
  CPUNetworkTimeRoutingInput,
  'endpoints' | 'departure'
> & {
  /** Closed departure windows or timetable legs on the same clock as `window`. */
  schedule?: NetworkTimeRoutingSchedule;
  vertexCount: number;
  departureCount: number;
  /** Percentages in (0, 100], not fractions: probability .95 is percentile 95. */
  percentiles: readonly number[];
  initialState: Uint32Array;
  /** First relative departure and signed step. Individual negative departures are invalid. */
  window: Float32Array;
};

function validatePercentileOptions(
  id: string,
  props: Pick<
    CPUNetworkTravelTimePercentilesInput,
    'vertexCount' | 'departureCount' | 'percentiles'
  >
): void {
  validateCapacity(id, 'vertexCount', props.vertexCount);
  validateCapacity(id, 'departureCount', props.departureCount);
  validateCapacity(id, 'percentiles.length', props.percentiles.length);
  validateRequirement(
    id,
    Array.from(props.percentiles).every(
      (percentile, index, percentiles) =>
        Number.isFinite(percentile) &&
        percentile > 0 &&
        percentile <= 100 &&
        (index === 0 || percentile >= percentiles[index - 1])
    ),
    'percentiles must be ascending numbers in (0, 100]'
  );
}

/** CPU percentile payload and representability evidence in the travelTimes row domain. */
export type CPUNetworkTravelTimePercentilesResult = {
  travelTimes: Float32Array;
  reachedCounts: Uint32Array;
  status: Uint32Array;
  /** One per selected percentile: finite float64 result that overflows float32. */
  unrepresentable: Uint32Array;
};

/**
 * Routes every window departure within its budget, then selects vertex-major nearest-rank travel
 * times. Unreachable or invalid departures count as Infinity. Optional graph outputs have the
 * same layouts as these always-returned reachedCounts and per-departure [valid, converged] rows.
 * Ranks are ceil(percentile * departureCount / 100), evaluated exactly for the percentile's
 * shortest round-trip decimal (String(percentile)) without an epsilon, so 99.9% of 1,000
 * departures is rank 999; the same host helper serves the GPU contributor.
 *
 * What differs from the GPU contributor:
 * - Routing state, transition, sample and round caps are dropped, as are the 60-departure and
 *   16-percentile caps. `maximumRelaxations` or `schedule.maximumIterations` still bounds each
 *   departure's sweeps.
 * - FIFO departures and all CPU routing labels use float64 until final float32 output.
 *   Scheduled departures round the step product and then the sum to nearest-even float32,
 *   matching the GPU window generation.
 *   The CPU boards using float64 absolute arrival labels and the GPU uses stored float32
 *   labels, so an interpolated arrival near a transfer boundary can change reachability.
 * - Float32 output overflow does not clear valid. A budget exit reports [1, 0]; invalid input
 *   contents retain the GPU's [0, 0] routing status.
 *
 * @throws If initialState, window, transitions or costs have inconsistent array lengths.
 */
export function computeNetworkTravelTimePercentilesOnCPU(
  input: CPUNetworkTravelTimePercentilesInput
): CPUNetworkTravelTimePercentilesResult {
  const id = 'network-travel-time-percentiles';
  validatePercentileOptions(id, input);
  validateNetworkTimeRoutingOptions(id, input);
  validateNetworkTimeRoutingBudget(id, input, input.stateVertices.length, 0xffffffff);
  const sampleCount = getNetworkTimeRoutingCostRowsPerTransition(input);
  validateRequirement(
    id,
    input.costModel !== 'piecewise-arrival' || (Number.isInteger(sampleCount) && sampleCount >= 2),
    'samplesPerTransition must be at least two for piecewise costs'
  );
  const maximumIterations =
    input.schedule?.maximumIterations ?? input.maximumRelaxations ?? input.stateVertices.length;
  return solveNetworkTravelTimePercentiles(id, input, sampleCount, maximumIterations);
}

function solveNetworkTravelTimePercentiles(
  id: string,
  input: CPUNetworkTravelTimePercentilesInput,
  sampleCount: number,
  maximumIterations: number
): CPUNetworkTravelTimePercentilesResult {
  validateRequirement(id, input.initialState.length === 1, 'initialState must hold one row');
  validateRequirement(id, input.window.length === 2, 'window must hold first departure and step');
  const {vertexCount, departureCount, percentiles, window} = input;
  const solveDeparture = prepareNetworkTimeRoutingFloat64(
    id,
    {
      stateVertices: input.stateVertices,
      transitions: input.transitions,
      costs: input.costs,
      costModel: input.costModel,
      schedule: input.schedule,
      endpoints: Uint32Array.of(input.initialState[0], 0),
      departure: window.subarray(0, 1)
    },
    sampleCount,
    maximumIterations
  );
  const ranks = percentiles.map(percentile =>
    getNetworkTravelTimePercentileRank(percentile, departureCount)
  );
  const values = Array.from({length: vertexCount}, () =>
    new Float64Array(departureCount).fill(Infinity)
  );
  const status = new Uint32Array(departureCount * 2);
  for (let departure = 0; departure < departureCount; departure++) {
    const time = input.schedule
      ? Math.fround(window[0] + Math.fround(departure * window[1]))
      : window[0] + departure * window[1];
    const result = solveDeparture(time);
    status[departure * 2] = result.valid;
    status[departure * 2 + 1] = result.converged;
    if (result.valid)
      for (let state = 0; state < input.stateVertices.length; state++) {
        const vertex = input.stateVertices[state];
        if (vertex < vertexCount)
          values[vertex][departure] = Math.min(
            values[vertex][departure],
            result.elapsedTimes[state]
          );
      }
  }
  const travelTimes = new Float32Array(vertexCount * percentiles.length);
  const unrepresentable = new Uint32Array(travelTimes.length);
  const reachedCounts = new Uint32Array(vertexCount);
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    values[vertex].sort();
    reachedCounts[vertex] = values[vertex].reduce(
      (count, value) => count + (value < Infinity ? 1 : 0),
      0
    );
    for (let column = 0; column < percentiles.length; column++) {
      const value = values[vertex][ranks[column] - 1];
      const row = vertex * percentiles.length + column;
      travelTimes[row] = value;
      unrepresentable[row] = Number.isFinite(value) && !Number.isFinite(travelTimes[row]) ? 1 : 0;
    }
  }
  return {travelTimes, reachedCounts, status, unrepresentable};
}

/**
 * CPU reference twin with no GPU routing, window or percentile caps. Requested status retains
 * incumbents; without status any invalid/unconverged departure suppresses travelTimes with NaN
 * and clears reachedCounts. The pure function always returns its certificate and incumbents.
 */
export class CPUNetworkTravelTimePercentilesOperation extends CPUAnalysisOperation {
  constructor(inputProps: NetworkTravelTimePercentilesOperationProps) {
    const plan = getNetworkTravelTimePercentilesOperationPorts(inputProps);
    const {props} = plan;
    const id = props.id ?? 'network-travel-time-percentiles';
    validatePercentileOptions(id, props);
    validateNetworkTimeRoutingOperationProps(id, props);
    const sampleCount = getNetworkTimeRoutingCostRowsPerTransition(props);
    const maximumIterations =
      props.schedule?.maximumIterations ?? props.maximumRelaxations ?? props.stateCount;
    for (const [port, output] of Object.entries(plan.outputs))
      validateCapacity(id, `outputs.${port}.length`, output.length);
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
        const result = solveNetworkTravelTimePercentiles(
          id,
          {
            stateVertices,
            transitions,
            costs: getCPUOperationFloat32Rows(id, inputs, 'costs', 'float32x2'),
            initialState: getCPUOperationUint32Rows(id, inputs, 'initialState'),
            window: getCPUOperationFloat32Rows(id, inputs, 'window'),
            vertexCount: props.vertexCount,
            departureCount: props.departureCount,
            percentiles: props.percentiles,
            costModel: props.costModel,
            schedule: props.schedule
          },
          sampleCount,
          maximumIterations
        );
        if (props.output.status === undefined && result.status.some(word => word === 0)) {
          result.travelTimes.fill(NaN);
          result.reachedCounts.fill(0);
        }
        return Object.fromEntries(
          Object.entries(plan.outputs).map(([port, output]) => [
            output.value,
            result[port as keyof CPUNetworkTravelTimePercentilesResult]
          ])
        );
      }
    });
  }
}
