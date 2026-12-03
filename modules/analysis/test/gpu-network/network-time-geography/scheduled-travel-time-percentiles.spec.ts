// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  CPUNetworkTravelTimePercentilesOperation,
  type CPUNetworkTravelTimePercentilesInput
} from '../../../src/gpu-network/network-time-geography/cpu-network-travel-time-percentiles-operation';
import {GPUNetworkTravelTimePercentilesOperation} from '../../../src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles-operation';
import {GPUNetworkTravelTimePercentiles} from '../../../src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles';
import {GPUNetworkTimeRoutingOperation} from '../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';
import {MISSING_TRANSITION} from '../network-optimization/time-routing-schedule/time-routing-schedule-oracle';
import {
  getPercentileOperationProps,
  getScheduledDepartureInput,
  makeMidnightTimetablePercentileInput,
  makeRoundedWindowPercentileInput,
  makeStridedTimetablePercentileInput,
  makeTimetablePercentileInput,
  rankDepartureElapsedTimes,
  rankScheduledDepartures,
  type ScheduledPercentileInput
} from './scheduled-travel-time-percentiles-oracle';

const OUTPUT_NAMES = ['times', 'reached', 'status'];

function getOperationInputs(
  input: CPUNetworkTravelTimePercentilesInput
): Record<string, OperationGraphInput> {
  return {
    vertices: {format: 'uint32', values: input.stateVertices},
    transitions: {format: 'uint32x2', values: input.transitions},
    costs: {format: 'float32x2', values: input.costs},
    initial: {format: 'uint32', values: input.initialState},
    window: {format: 'float32', values: input.window}
  };
}

function runScheduledRoute(
  device: Device,
  input: ScheduledPercentileInput,
  departureIndex: number,
  destination = 0
) {
  const routing = getScheduledDepartureInput(input, departureIndex, destination);
  const route = new GPUNetworkTimeRoutingOperation({
    stateCount: routing.stateVertices.length,
    transitionCount: routing.transitions.length / 2,
    schedule: routing.schedule,
    stateVertices: 'vertices',
    transitions: 'transitions',
    costs: 'costs',
    endpoints: 'endpoints',
    departure: 'departure',
    output: {
      arrivals: 'arrivals',
      elapsedTimes: 'elapsed',
      predecessorTransitions: 'parents',
      summary: 'summary'
    }
  });
  return runOperationGraph(device, {
    inputs: {
      vertices: {format: 'uint32', values: routing.stateVertices},
      transitions: {format: 'uint32x2', values: routing.transitions},
      costs: {format: 'float32x2', values: routing.costs},
      endpoints: {format: 'uint32', values: routing.endpoints},
      departure: {format: 'float32', values: routing.departure}
    },
    operations: [route],
    outputs: ['arrivals', 'elapsed', 'parents', 'summary']
  });
}

it('matches independently enumerated timetable departures and retains the routing tie rule', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTimetablePercentileInput();
  const expected = rankScheduledDepartures(input);
  const inputs = getOperationInputs(input);
  const props = getPercentileOperationProps(input);
  for (const Operation of [
    GPUNetworkTravelTimePercentilesOperation,
    CPUNetworkTravelTimePercentilesOperation
  ]) {
    const actual = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: OUTPUT_NAMES
    });
    expect(actual['times']).toEqual(expected.travelTimes);
    expect(actual['reached']).toEqual(expected.reachedCounts);
    expect(actual['status']).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1));
  }

  const actualRoute = await runScheduledRoute(device, input, 0, 2);
  expect(actualRoute['arrivals']).toEqual(Float32Array.of(2, 10, 16, 14, 17, Infinity));
  expect(actualRoute['elapsed']).toEqual(Float32Array.of(0, 8, 14, 12, 15, Infinity));
  expect(actualRoute['parents']).toEqual(
    Uint32Array.of(MISSING_TRANSITION, 2, 0, 4, 5, MISSING_TRANSITION)
  );
  expect(actualRoute['summary']).toEqual(Uint32Array.of(1, 1, 3, 0x41600000));
});

it('ranks the same rounded window results as standalone routing on this device', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeRoundedWindowPercentileInput();
  const elapsedByDeparture: Float32Array[] = [];
  const status: number[] = [];
  // The first interpolation lands at a float32 midpoint. Use the device's accepted labels.
  for (let departure = 0; departure < input.departureCount; departure++) {
    const route = await runScheduledRoute(device, input, departure, 2);
    expect(route['summary'].subarray(0, 2)).toEqual(Uint32Array.of(1, 1));
    elapsedByDeparture.push(Float32Array.from(route['elapsed']));
    status.push(...route['summary'].subarray(0, 2));
  }
  const expected = rankDepartureElapsedTimes(input, elapsedByDeparture);
  const actual = await runOperationGraph(device, {
    inputs: getOperationInputs(input),
    operations: [new GPUNetworkTravelTimePercentilesOperation(getPercentileOperationProps(input))],
    outputs: OUTPUT_NAMES
  });
  expect(actual['times']).toEqual(expected.travelTimes);
  expect(actual['reached']).toEqual(expected.reachedCounts);
  expect(actual['status']).toEqual(Uint32Array.from(status));
});

it('reads state 64 with a 128-word label stride and a 64-word departure stride', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeStridedTimetablePercentileInput();
  const expected = rankScheduledDepartures(input);
  const actual = await runOperationGraph(device, {
    inputs: getOperationInputs(input),
    operations: [new GPUNetworkTravelTimePercentilesOperation(getPercentileOperationProps(input))],
    outputs: OUTPUT_NAMES
  });
  // The second departure misses the leg. Reading word 128 as its state-64 label would read
  // the second departure's origin label at state 0 and report a spurious zero travel time.
  expect(expected.travelTimes.slice(128)).toEqual(Float32Array.of(5, Infinity));
  expect(expected.reachedCounts[64]).toBe(1);
  expect(actual['times']).toEqual(expected.travelTimes);
  expect(actual['reached']).toEqual(expected.reachedCounts);
  expect(actual['status']).toEqual(Uint32Array.of(1, 1, 1, 1));
});

it.each([
  {departureCount: 11, hasInvalidDeparture: false},
  {departureCount: 12, hasInvalidDeparture: true}
])('boards at midnight with and without status for $departureCount departures', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {departureCount, hasInvalidDeparture} = fixture;
  const input = makeMidnightTimetablePercentileInput(departureCount);
  const props = getPercentileOperationProps(input);
  // Departures 0–9 are positive and miss the leg. Departure 10 is exactly zero and boards.
  // Departure 11, when requested, is negative and invalid.
  const expectedStatus = new Uint32Array(departureCount * 2);
  expectedStatus.fill(1, 0, 22);
  const expectedCounts = Uint32Array.of(11, 1);
  const expectedTimes = Float32Array.of(0, hasInvalidDeparture ? Infinity : 0, 1, Infinity);
  for (const Operation of [
    GPUNetworkTravelTimePercentilesOperation,
    CPUNetworkTravelTimePercentilesOperation
  ]) {
    const actual = await runOperationGraph(device, {
      inputs: getOperationInputs(input),
      operations: [new Operation(props)],
      outputs: OUTPUT_NAMES
    });
    expect(actual['status']).toEqual(expectedStatus);
    expect(actual['reached']).toEqual(expectedCounts);
    expect(actual['times']).toEqual(expectedTimes);

    const withoutStatus = await runOperationGraph(device, {
      inputs: getOperationInputs(input),
      operations: [new Operation({...props, output: {...props.output, status: undefined}})],
      outputs: ['times', 'reached']
    });
    expect(withoutStatus['reached']).toEqual(
      hasInvalidDeparture ? new Uint32Array(2) : expectedCounts
    );
    expect(withoutStatus['times']).toEqual(
      hasInvalidDeparture ? new Float32Array(4).fill(NaN) : expectedTimes
    );
  }
});

it.each([
  {first: 1, reaches: 2},
  {first: 1 + 2 ** -23, reaches: 1}
])('rounds midpoint departures to an even significand from $first', async ({first, reaches}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...makeMidnightTimetablePercentileInput(2),
    window: Float32Array.of(first, 2 ** -24),
    costs: Float32Array.of(first, first)
  };
  const actual = await runOperationGraph(device, {
    inputs: getOperationInputs(input),
    operations: [new GPUNetworkTravelTimePercentilesOperation(getPercentileOperationProps(input))],
    outputs: OUTPUT_NAMES
  });
  // The step is half an ulp. An even start repeats and an odd start rounds past the only leg.
  expect(actual['reached']).toEqual(Uint32Array.of(2, reaches));
  expect(actual['times']).toEqual(Float32Array.of(0, 0, 0, reaches === 2 ? 0 : Infinity));
  expect(actual['status']).toEqual(Uint32Array.of(1, 1, 1, 1));
});

it('preserves the existing prepared piecewise elapsed labels at a large clock origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const origin = 2 ** 24;
  const input: CPUNetworkTravelTimePercentilesInput = {
    stateVertices: Uint32Array.of(0, 1),
    transitions: Uint32Array.of(0, 1),
    costs: Float32Array.of(origin, origin + 2, origin + 4, origin + 8),
    costModel: 'piecewise-arrival',
    samplesPerTransition: 2,
    initialState: Uint32Array.of(0),
    window: Float32Array.of(origin, 2),
    vertexCount: 2,
    departureCount: 3,
    percentiles: [25, 50, 100]
  };
  const actual = await runOperationGraph(device, {
    inputs: getOperationInputs(input),
    operations: [new GPUNetworkTravelTimePercentilesOperation(getPercentileOperationProps(input))],
    outputs: OUTPUT_NAMES
  });
  // The middle duration is 3. Reconstructing it from the rounded absolute arrival would give 2.
  expect(actual['times']).toEqual(Float32Array.of(0, 0, 0, 2, 3, 4));
  expect(actual['reached']).toEqual(Uint32Array.of(3, 3));
  expect(actual['status']).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 1));
});

it('publishes bounded schedule incumbents only with the departure status output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeRoundedWindowPercentileInput();
  input.schedule.maximumIterations = 0;
  const props = getPercentileOperationProps(input);
  for (const Operation of [
    GPUNetworkTravelTimePercentilesOperation,
    CPUNetworkTravelTimePercentilesOperation
  ]) {
    const actual = await runOperationGraph(device, {
      inputs: getOperationInputs(input),
      operations: [new Operation(props)],
      outputs: OUTPUT_NAMES
    });
    expect(actual['times']).toEqual(Float32Array.of(0, 0, Infinity, Infinity, Infinity, Infinity));
    expect(actual['reached']).toEqual(Uint32Array.of(2, 0, 0));
    expect(actual['status']).toEqual(Uint32Array.of(1, 0, 1, 0));

    const suppressed = await runOperationGraph(device, {
      inputs: getOperationInputs(input),
      operations: [new Operation({...props, output: {...props.output, status: undefined}})],
      outputs: ['times', 'reached']
    });
    expect(suppressed['times']).toEqual(new Float32Array(6).fill(NaN));
    expect(suppressed['reached']).toEqual(new Uint32Array(3));
  }
});

it('rewrites scheduled percentiles and certificates on invalid and repaired submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const fixture = makeTimetablePercentileInput();
    const {schedule, vertexCount, departureCount, percentiles} = fixture;
    const expected = rankScheduledDepartures(fixture);
    const costs = input('costs', 'float32x2', Array.from(fixture.costs));
    const window = input('window', 'float32', Array.from(fixture.window));
    const travelTimeCount = vertexCount * percentiles.length;
    const travelTimes = output('times', 'float32', travelTimeCount);
    const reachedCounts = output('reached', 'uint32', vertexCount);
    const status = output('status', 'uint32', departureCount * 2);
    const suppressedTimes = output('suppressed-times', 'float32', travelTimeCount);
    const suppressedCounts = output('suppressed-counts', 'uint32', vertexCount);
    const shared = {
      schedule,
      vertexCount,
      departureCount,
      percentiles,
      window,
      costs,
      stateVertices: input('vertices', 'uint32', Array.from(fixture.stateVertices)),
      transitions: input('transitions', 'uint32x2', Array.from(fixture.transitions)),
      initialState: input('initial', 'uint32', Array.from(fixture.initialState))
    };
    graph.add(
      new GPUNetworkTravelTimePercentiles({
        ...shared,
        id: 'with-certificate',
        output: {travelTimes, reachedCounts, status}
      })
    );
    graph.add(
      new GPUNetworkTravelTimePercentiles({
        ...shared,
        id: 'without-certificate',
        output: {travelTimes: suppressedTimes, reachedCounts: suppressedCounts}
      })
    );

    context.run();
    expect(await read(travelTimes)).toEqual(Array.from(expected.travelTimes));
    expect(await read(suppressedCounts)).toEqual(Array.from(expected.reachedCounts));

    // The descending window contains three valid departures and one negative departure.
    write(window, [4, -2]);
    context.run();
    expect(await read(status)).toEqual([1, 1, 1, 1, 1, 1, 0, 0]);
    expect(await read(reachedCounts)).toEqual([3, 3, 3, 3, 0, 0]);
    expect((await read(travelTimes)).slice(0, 8)).toEqual([
      0, 0, 0, Infinity, 6, 8, 10, Infinity
    ]);
    expect(await read(suppressedTimes)).toEqual(Array(travelTimeCount).fill(NaN));
    expect(await read(suppressedCounts)).toEqual(Array(vertexCount).fill(0));

    write(window, Array.from(fixture.window));
    const malformedCosts = fixture.costs.slice();
    malformedCosts[malformedCosts.length - 1] = 15; // The leg would arrive before departure.
    write(costs, Array.from(malformedCosts));
    context.run();
    expect(await read(status)).toEqual(Array(2 * departureCount).fill(0));
    expect(await read(travelTimes)).toEqual(Array(travelTimeCount).fill(Infinity));
    expect(await read(reachedCounts)).toEqual(Array(vertexCount).fill(0));

    write(costs, Array.from(fixture.costs));
    context.run();
    expect(await read(status)).toEqual(Array(2 * departureCount).fill(1));
    expect(await read(travelTimes)).toEqual(Array.from(expected.travelTimes));
    expect(await read(suppressedTimes)).toEqual(Array.from(expected.travelTimes));
    expect(await read(suppressedCounts)).toEqual(Array.from(expected.reachedCounts));
  } finally {
    context.destroy();
  }
});
