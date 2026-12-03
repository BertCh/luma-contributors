// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CPUNetworkTravelTimePercentilesInput} from '../../../src/gpu-network/network-time-geography/cpu-network-travel-time-percentiles-operation';
import type {NetworkTravelTimePercentilesOperationProps} from '../../../src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles-operation';
import type {CPUNetworkScheduledRoutingInput} from '../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  enumerateScheduledItineraryArrivals,
  SCHEDULE_CLOCK
} from '../network-optimization/time-routing-schedule/time-routing-schedule-oracle';

export type ScheduledPercentileInput = CPUNetworkTravelTimePercentilesInput &
  Pick<CPUNetworkScheduledRoutingInput, 'schedule'>;

export function makeTimetablePercentileInput(): ScheduledPercentileInput {
  return {
    schedule: {kind: 'transit-timetable', temporalContext: {...SCHEDULE_CLOCK}},
    stateVertices: Uint32Array.of(0, 1, 2, 2, 3, 4),
    // The connection is ordered before its feeder. Two states share vertex 2.
    transitions: Uint32Array.of(1, 2, 0, 1, 0, 1, 0, 1, 0, 3, 2, 4),
    // The express beats the local (4 -> 12), and wins ties with the following service (7 -> 10).
    costs: Float32Array.of(10, 16, 4, 12, 6, 10, 7, 10, 3, 14, 16, 17),
    initialState: Uint32Array.of(0),
    window: Float32Array.of(2, 2),
    vertexCount: 6,
    departureCount: 4,
    percentiles: [25, 50, 75, 100]
  };
}

export function makeRoundedWindowPercentileInput(): ScheduledPercentileInput {
  const origin = 2 ** 24;
  return {
    schedule: {kind: 'time-windows', temporalContext: {...SCHEDULE_CLOCK}},
    stateVertices: Uint32Array.of(0, 1, 2),
    transitions: Uint32Array.of(0, 1, 1, 2),
    costs: Float32Array.of(
      origin,
      origin + 4,
      origin + 8,
      origin + 8,
      origin + 4,
      origin + 10,
      origin + 4,
      origin + 10
    ),
    initialState: Uint32Array.of(0),
    window: Float32Array.of(origin + 2, 2),
    vertexCount: 3,
    departureCount: 2,
    percentiles: [50, 100]
  };
}

export function makeStridedTimetablePercentileInput(): ScheduledPercentileInput {
  return {
    schedule: {kind: 'transit-timetable', temporalContext: {...SCHEDULE_CLOCK}},
    stateVertices: Uint32Array.from({length: 65}, (_, state) => state),
    transitions: Uint32Array.of(0, 64),
    costs: Float32Array.of(3, 7),
    initialState: Uint32Array.of(0),
    window: Float32Array.of(2, 2),
    vertexCount: 65,
    departureCount: 2,
    percentiles: [50, 100]
  };
}

export function makeMidnightTimetablePercentileInput(
  departureCount: number
): ScheduledPercentileInput {
  return {
    schedule: {kind: 'transit-timetable', temporalContext: {...SCHEDULE_CLOCK}},
    stateVertices: Uint32Array.of(0, 1),
    transitions: Uint32Array.of(0, 1),
    costs: Float32Array.of(0, 1),
    initialState: Uint32Array.of(0),
    window: Float32Array.of(1, -0.1),
    vertexCount: 2,
    departureCount,
    percentiles: [1, 100]
  };
}

export function getScheduledDepartureInput(
  input: ScheduledPercentileInput,
  departureIndex: number,
  destination = 0
): CPUNetworkScheduledRoutingInput {
  const offset = Float32Array.of(departureIndex * input.window[1]);
  return {
    schedule: input.schedule,
    stateVertices: input.stateVertices,
    transitions: input.transitions,
    costs: input.costs,
    endpoints: Uint32Array.of(input.initialState[0], destination),
    departure: Float32Array.of(input.window[0] + offset[0])
  };
}

/** Solve each timetable departure independently by enumerating feasible itineraries. */
export function rankScheduledDepartures(input: ScheduledPercentileInput) {
  const elapsedByDeparture = Array.from({length: input.departureCount}, (_, departureIndex) => {
    const routing = getScheduledDepartureInput(input, departureIndex);
    if (!Number.isFinite(routing.departure[0]) || routing.departure[0] < 0) {
      return new Float32Array(input.stateVertices.length).fill(Infinity);
    }
    return enumerateScheduledItineraryArrivals(routing).map(
      arrival => arrival - routing.departure[0]
    );
  });
  return rankDepartureElapsedTimes(input, elapsedByDeparture);
}

/** Numerically sort per-departure minima. Test levels are integers with exact rank numerators. */
export function rankDepartureElapsedTimes(
  input: ScheduledPercentileInput,
  elapsedByDeparture: readonly Float32Array[]
) {
  const {stateVertices, vertexCount, percentiles} = input;
  const byVertex = Array.from({length: vertexCount}, (): number[] => []);
  for (const elapsed of elapsedByDeparture) {
    const stateTimes = Array.from(elapsed);
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const matching = stateTimes.filter((_, state) => stateVertices[state] === vertex);
      byVertex[vertex].push(Math.min(...matching));
    }
  }
  const travelTimes: number[] = [];
  const reachedCounts: number[] = [];
  for (const samples of byVertex) {
    samples.sort((first, second) => first - second);
    reachedCounts.push(samples.filter(Number.isFinite).length);
    for (const percentage of percentiles) {
      travelTimes.push(samples[Math.ceil((percentage * samples.length) / 100) - 1]);
    }
  }
  return {
    travelTimes: Float32Array.from(travelTimes),
    reachedCounts: Uint32Array.from(reachedCounts)
  };
}

export function getPercentileOperationProps(
  input: CPUNetworkTravelTimePercentilesInput
): NetworkTravelTimePercentilesOperationProps {
  return {
    stateCount: input.stateVertices.length,
    transitionCount: input.transitions.length / 2,
    stateVertices: 'vertices',
    transitions: 'transitions',
    costs: 'costs',
    initialState: 'initial',
    window: 'window',
    vertexCount: input.vertexCount,
    departureCount: input.departureCount,
    percentiles: input.percentiles,
    schedule: input.schedule,
    costModel: input.costModel,
    samplesPerTransition: input.samplesPerTransition,
    output: {travelTimes: 'times', reachedCounts: 'reached', status: 'status'}
  };
}
