// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {CPUNetworkTimeRoutingOperation} from '../../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {GPUNetworkTimeRouting} from '../../../../src/gpu-network/network-optimization/gpu-network-time-routing';
import {GPUNetworkTimeRoutingOperation} from '../../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import type {
  CPUNetworkScheduledRoutingInput,
  NetworkScheduledRoutingOperationProps
} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/index';
import {
  runOperationGraph,
  type OperationGraphInput
} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createOracleContext} from '../../adjacency-matrix/network-output-oracle-test-utils';
import {
  enumerateScheduledItineraryArrivals,
  makeSeparatedClockInput,
  makeStridedTimetableInput,
  makeTimeWindowsInput,
  makeTimetableInput,
  MISSING_TRANSITION,
  WINDOW_TRANSFER_CASES
} from './time-routing-schedule-oracle';

function makeScheduledRoutingOperationProps(
  input: CPUNetworkScheduledRoutingInput
): NetworkScheduledRoutingOperationProps {
  return {
    schedule: input.schedule,
    stateCount: input.stateVertices.length,
    transitionCount: input.transitions.length / 2,
    stateVertices: 'vertices',
    transitions: 'transitions',
    costs: 'costs',
    endpoints: 'endpoints',
    departure: 'departure',
    output: {
      arrivals: 'arrivals',
      elapsedTimes: 'elapsed',
      predecessorTransitions: 'predecessors',
      summary: 'summary',
      status: {
        invalidCount: 'invalidCount',
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached'
      }
    }
  };
}

async function compareScheduledRoutingOperations(
  device: Device,
  input: CPUNetworkScheduledRoutingInput
) {
  const props = makeScheduledRoutingOperationProps(input);
  const inputs: Record<string, OperationGraphInput> = {
    vertices: {format: 'uint32', values: input.stateVertices},
    transitions: {format: 'uint32x2', values: input.transitions},
    costs: {format: 'float32x2', values: input.costs},
    endpoints: {format: 'uint32', values: input.endpoints},
    departure: {format: 'float32', values: input.departure}
  };
  const outputs = [
    'arrivals',
    'elapsed',
    'predecessors',
    'summary',
    'invalidCount',
    'iterationCount',
    'converged',
    'iterationLimitReached'
  ];
  const expected = await runOperationGraph(device, {
    inputs,
    operations: [new CPUNetworkTimeRoutingOperation(props)],
    outputs
  });
  const actual = await runOperationGraph(device, {
    inputs,
    operations: [new GPUNetworkTimeRoutingOperation(props)],
    outputs
  });
  // These fixtures have exactly representable labels and flags. Tolerance is zero.
  for (const name of outputs) expect(actual[name]).toEqual(expected[name]);
  return actual;
}

for (const {name, input, arrivals} of WINDOW_TRANSFER_CASES) {
  it(`matches hand-derived GPU arrivals for ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const actual = await compareScheduledRoutingOperations(device, input);
    expect(Array.from(actual['arrivals'])).toEqual(arrivals);
    expect(actual['converged']).toEqual(Uint32Array.of(1));
  });
}

for (const scenario of [
  'windows',
  'timetable',
  'separated-clock',
  'strided',
  'limited',
  'zero-budget',
  'invalid',
  'empty'
] as const) {
  it(`compares scheduled GPU and CPU graph operations for ${scenario}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture =
      scenario === 'timetable'
        ? makeTimetableInput()
        : scenario === 'separated-clock'
          ? makeSeparatedClockInput()
          : scenario === 'strided'
            ? makeStridedTimetableInput()
            : makeTimeWindowsInput();
    const input =
      scenario === 'empty'
        ? {...fixture, transitions: new Uint32Array(), costs: new Float32Array()}
        : fixture;
    if (scenario === 'invalid') input.costs[input.costs.length - 1] = NaN;
    if (scenario === 'limited') input.schedule.maximumIterations = 1;
    if (scenario === 'zero-budget') input.schedule.maximumIterations = 0;
    const actual = await compareScheduledRoutingOperations(device, input);
    if (scenario === 'limited') {
      expect(Array.from(actual['arrivals'])).toEqual([
        3,
        9,
        Infinity,
        11,
        4,
        Infinity,
        10,
        Infinity
      ]);
      expect(actual['iterationLimitReached']).toEqual(Uint32Array.of(1));
      expect(actual['summary']).toEqual(Uint32Array.of(1, 0, 3, 0x41300000));
    } else if (scenario === 'zero-budget') {
      expect(actual['iterationCount']).toEqual(Uint32Array.of(0));
      expect(actual['iterationLimitReached']).toEqual(Uint32Array.of(1));
      expect(actual['summary']).toEqual(Uint32Array.of(1, 0, MISSING_TRANSITION, 0x7f800000));
    } else if (scenario === 'invalid') {
      expect(actual['invalidCount']).toEqual(Uint32Array.of(1));
      expect(actual['summary']).toEqual(Uint32Array.of(0, 0, MISSING_TRANSITION, 0x7f800000));
      expect(actual['arrivals']).toEqual(
        new Float32Array(input.stateVertices.length).fill(Infinity)
      );
    } else {
      expect(actual['converged']).toEqual(Uint32Array.of(1));
      expect(actual['arrivals']).toEqual(enumerateScheduledItineraryArrivals(input));
    }
  });
}

it('reuses the graph across valid, malformed and repaired timetable contents', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const fixture = makeTimetableInput();
    const costs = input('costs', 'float32x2', Array.from(fixture.costs));
    const arrivals = output('arrivals', 'float32', fixture.stateVertices.length);
    const parents = output('parents', 'uint32', fixture.stateVertices.length);
    const summary = output('summary', 'uint32', 4);
    const invalidCount = output('invalid-count', 'uint32');
    const iterationLimitReached = output('iteration-limit-reached', 'uint32');
    graph.add(
      new GPUNetworkTimeRouting({
        schedule: fixture.schedule,
        stateVertices: input('vertices', 'uint32', Array.from(fixture.stateVertices)),
        transitions: input('transitions', 'uint32x2', Array.from(fixture.transitions)),
        costs,
        endpoints: input('endpoints', 'uint32', Array.from(fixture.endpoints)),
        departure: input('departure', 'float32', Array.from(fixture.departure)),
        output: {
          arrivals,
          predecessorTransitions: parents,
          summary,
          status: {invalidCount, iterationLimitReached}
        }
      })
    );

    context.run();
    expect(await read(arrivals)).toEqual(Array.from(enumerateScheduledItineraryArrivals(fixture)));
    expect(await read(summary)).toEqual([1, 1, 2, 0x41100000]);

    const changed = fixture.costs.slice();
    changed[changed.length - 1] = 1; // Ill-formed in a leg the query already missed.
    write(costs, Array.from(changed));
    context.run();
    expect(await read(arrivals)).toEqual(
      Array<number>(fixture.stateVertices.length).fill(Infinity)
    );
    expect(await read(parents)).toEqual(
      Array<number>(fixture.stateVertices.length).fill(MISSING_TRANSITION)
    );
    expect(await read(invalidCount)).toEqual([1]);
    expect(await read(iterationLimitReached)).toEqual([0]);
    expect(await read(summary)).toEqual([0, 0, MISSING_TRANSITION, 0x7f800000]);

    changed[changed.length - 1] = 20;
    changed[5] = 8;
    changed[15] = 8; // Both formerly early services now miss the transfer at 7.
    write(costs, Array.from(changed));
    context.run();
    expect(await read(arrivals)).toEqual(
      Array.from(enumerateScheduledItineraryArrivals({...fixture, costs: changed}))
    );
    expect(await read(summary)).toEqual([1, 1, 3, 0x41100000]);
    expect(await read(invalidCount)).toEqual([0]);
  } finally {
    context.destroy();
  }
});
