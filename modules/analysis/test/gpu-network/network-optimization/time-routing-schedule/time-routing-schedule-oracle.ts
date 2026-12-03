// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CPUNetworkScheduledRoutingInput} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/index';

export const MISSING_TRANSITION = 0xffffffff;
export const SCHEDULE_CLOCK = {
  unit: 'second',
  encoding: 'float32-relative',
  epoch: 0n,
  axis: {kind: 'irregular'}
} as const;

/** The timetable express overtakes the earlier local; the boundary transfer takes zero time. */
export function makeTimetableInput(): CPUNetworkScheduledRoutingInput {
  return {
    schedule: {kind: 'transit-timetable', temporalContext: SCHEDULE_CLOCK},
    stateVertices: Uint32Array.of(0, 1, 2, 2, 4, 5, 6),
    transitions: Uint32Array.of(1, 2, 0, 1, 0, 1, 0, 1, 0, 3, 2, 4, 1, 5, 0, 1, 0, 6),
    costs: Float32Array.of(7, 9, 3, 12, 5, 7, 2, 3, 4, 9, 9, 9, 6, 8, 6, 7, 2, 20),
    endpoints: Uint32Array.of(0, 2),
    departure: Float32Array.of(3)
  };
}

/** Reversed-order connection, decreasing window, interpolation, exact close, wait and missed leg. */
export function makeTimeWindowsInput(): CPUNetworkScheduledRoutingInput {
  return {
    schedule: {kind: 'time-windows', temporalContext: SCHEDULE_CLOCK},
    stateVertices: Uint32Array.of(40, 41, 42, 42, 43, 44, 45, 46),
    transitions: Uint32Array.of(1, 2, 0, 1, 0, 2, 0, 3, 0, 4, 2, 5, 0, 6, 4, 1, 0, 7),
    costs: Float32Array.of(
      8,
      10,
      12,
      14,
      4,
      20,
      7,
      9,
      0,
      1,
      2,
      3,
      5,
      11,
      5,
      11,
      0,
      0,
      3,
      4,
      10,
      10,
      11,
      11,
      4,
      10,
      6,
      12,
      4,
      9,
      4,
      9,
      0,
      0,
      2,
      2
    ),
    endpoints: Uint32Array.of(0, 42),
    departure: Float32Array.of(3)
  };
}

/** A trip misses a connection one float32 tick earlier, even when elapsed rounding loses that tick. */
export function makeSeparatedClockInput(): CPUNetworkScheduledRoutingInput {
  const earlierDeparture = 2 ** 25;
  const actualArrival = earlierDeparture + 4;
  return {
    schedule: {kind: 'transit-timetable', temporalContext: SCHEDULE_CLOCK},
    stateVertices: Uint32Array.of(0, 1, 2, 3),
    transitions: Uint32Array.of(0, 1, 1, 2, 1, 3),
    costs: Float32Array.of(
      2,
      actualArrival,
      earlierDeparture,
      actualArrival,
      actualArrival,
      actualArrival
    ),
    endpoints: Uint32Array.of(0, 1),
    departure: Float32Array.of(2)
  };
}

/** A two-leg path crosses the workgroup's state and transition strides. */
export function makeStridedTimetableInput(): CPUNetworkScheduledRoutingInput {
  const transitions = new Uint32Array(66 * 2);
  const costs = new Float32Array(66 * 2);
  transitions.set([65, 64, 0, 65], 64 * 2);
  costs.set([4, 5, 2, 4], 64 * 2);
  return {
    schedule: {kind: 'transit-timetable', temporalContext: SCHEDULE_CLOCK},
    stateVertices: Uint32Array.from({length: 66}, (_, state) => state),
    transitions,
    costs,
    endpoints: Uint32Array.of(0, 64),
    departure: Float32Array.of(1)
  };
}

export function makeWindowTransferInput(
  departure: number,
  window: readonly [number, number, number, number],
  transfer: readonly [number, number]
): CPUNetworkScheduledRoutingInput {
  return {
    schedule: {kind: 'time-windows', temporalContext: SCHEDULE_CLOCK},
    stateVertices: Uint32Array.of(0, 1, 2),
    transitions: Uint32Array.of(0, 1, 1, 2),
    costs: Float32Array.of(...window, ...transfer, ...transfer),
    endpoints: Uint32Array.of(0, 2),
    departure: Float32Array.of(departure)
  };
}

export const WINDOW_TRANSFER_CASES = [
  {
    name: 'zero duration with a 25-tick window',
    input: makeWindowTransferInput(7, [0, 0, 25, 25], [7, 9]),
    arrivals: [7, 7, 9]
  },
  {
    name: 'zero duration with a 13-tick window',
    input: makeWindowTransferInput(7, [0, 0, 13, 13], [7, 9]),
    arrivals: [7, 7, 9]
  },
  {
    name: 'unequal endpoint durations',
    input: makeWindowTransferInput(4, [0, 4, 8, 16], [9, 12]),
    arrivals: [4, 10, Infinity]
  },
  {
    name: 'one float32 spacing after departure',
    input: makeWindowTransferInput(7 + 2 ** -21, [0, 0, 25, 25], [7, 9]),
    arrivals: [7 + 2 ** -21, 7 + 2 ** -21, Infinity]
  }
] as const;

// All finite float32 values are exact integer multiples of the smallest positive float32.
const FLOAT32_TICKS_PER_UNIT = 2 ** 149;
type ExactTime = {numerator: bigint; denominator: bigint};

function roundExactTimeToFloat32(time: ExactTime): number {
  const {numerator, denominator} = time;
  const wholeTicks = numerator / denominator;
  // Normal float32 has 24 significant bits. Subnormals keep a spacing of one tick.
  const spacing = 1n << BigInt(Math.max(0, wholeTicks.toString(2).length - 24));
  const divisor = denominator * spacing;
  const units = numerator / divisor;
  const twiceRemainder = 2n * (numerator % divisor);
  const roundUp = twiceRemainder > divisor || (twiceRemainder === divisor && units % 2n !== 0n);
  return Number((units + (roundUp ? 1n : 0n)) * spacing) / FLOAT32_TICKS_PER_UNIT;
}

/** Exhaustively walks simple itineraries on tiny, valid inputs. Each visit branches into its
 * feasible waiting/departure events. Rational clock labels stay exact through every boarding
 * comparison. Only the final projection to the public float32 arrival column is rounded. */
export function enumerateScheduledItineraryArrivals(input: CPUNetworkScheduledRoutingInput) {
  const costs = Array.from(input.costs, value => BigInt(value * FLOAT32_TICKS_PER_UNIT));
  const arrivals = new Array<ExactTime | undefined>(input.stateVertices.length).fill(undefined);
  const visited = new Set<number>();
  const visit = (state: number, numerator: bigint, denominator = 1n): void => {
    const previous = arrivals[state];
    if (!previous || numerator * previous.denominator < previous.numerator * denominator)
      arrivals[state] = {numerator, denominator};
    visited.add(state);
    for (let edge = 0; edge < input.transitions.length / 2; edge++) {
      const source = input.transitions[2 * edge];
      const destination = input.transitions[2 * edge + 1];
      if (source !== state || visited.has(destination)) continue;
      if (input.schedule.kind === 'transit-timetable') {
        if (numerator <= costs[2 * edge] * denominator) visit(destination, costs[2 * edge + 1]);
        continue;
      }
      const offset = 4 * edge;
      const opening = costs[offset];
      const openingArrival = costs[offset + 1];
      const closing = costs[offset + 2];
      const closingArrival = costs[offset + 3];
      const untilClosing = closing * denominator - numerator;
      if (untilClosing < 0n) continue;
      visit(destination, closingArrival);
      if (untilClosing === 0n || opening === closing) continue;
      const sinceOpening = numerator - opening * denominator;
      if (sinceOpening <= 0n) visit(destination, openingArrival);
      else
        visit(
          destination,
          untilClosing * openingArrival + sinceOpening * closingArrival,
          (closing - opening) * denominator
        );
    }
    visited.delete(state);
  };
  visit(input.endpoints[0], BigInt(input.departure[0] * FLOAT32_TICKS_PER_UNIT));
  return Float32Array.from(arrivals.map(time => (time ? roundExactTimeToFloat32(time) : Infinity)));
}
