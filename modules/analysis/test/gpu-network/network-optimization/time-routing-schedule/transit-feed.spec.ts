// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {computeNetworkTimeRoutingOnCPU} from '../../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  GPUNetworkTimeRoutingOperation,
  type NetworkScheduledRoutingOperationProps
} from '../../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import {
  prepareGPUNetworkTransitFeed,
  type NetworkTransitFeedResult
} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/feed/index';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  makeExpectedTransitFeedSummary,
  makeHandTimetable,
  makeTransitFeed,
  MISSING_TRANSITION,
  TRANSIT_FEED_QUERIES
} from './transit-feed-oracle';

async function runTimetable(
  device: Device,
  timetable: NetworkTransitFeedResult,
  endpoints: Uint32Array,
  departure: Float32Array
) {
  const operation: NetworkScheduledRoutingOperationProps = {
    schedule: timetable.schedule,
    stateCount: timetable.stateCount,
    transitionCount: timetable.transitionCount,
    stateVertices: 'stateVertices',
    transitions: 'transitions',
    costs: 'costs',
    endpoints: 'endpoints',
    departure: 'departure',
    output: {
      arrivals: 'arrivals',
      elapsedTimes: 'elapsedTimes',
      predecessorTransitions: 'predecessorTransitions',
      summary: 'summary',
      status: {
        invalidCount: 'invalidCount',
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached'
      }
    }
  };
  return await runOperationGraph(device, {
    inputs: {
      stateVertices: {format: timetable.formats.stateVertices, values: timetable.stateVertices},
      transitions: {format: timetable.formats.transitions, values: timetable.transitions},
      costs: {format: timetable.formats.costs, values: timetable.costs},
      endpoints: {format: 'uint32', values: endpoints},
      departure: {format: 'float32', values: departure}
    },
    operations: [new GPUNetworkTimeRoutingOperation(operation)],
    outputs: [
      'arrivals',
      'elapsedTimes',
      'predecessorTransitions',
      'summary',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached'
    ]
  });
}

for (const query of TRANSIT_FEED_QUERIES) {
  it(`routes the prepared feed on the GPU for ${query.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const prepared = prepareGPUNetworkTransitFeed(makeTransitFeed());
    const handTimetable = makeHandTimetable();
    const endpoints = Uint32Array.of(query.source, 3);
    const departure = Float32Array.of(query.departure);
    const actual = await runTimetable(device, prepared, endpoints, departure);
    const explicit = await runTimetable(device, handTimetable, endpoints, departure);
    const cpu = computeNetworkTimeRoutingOnCPU({...handTimetable, endpoints, departure});
    // All arrival and elapsed labels are whole seconds exactly representable in float32.
    expect(actual).toEqual(explicit);
    expect(actual).toEqual({
      arrivals: cpu.arrivals,
      elapsedTimes: cpu.elapsedTimes,
      predecessorTransitions: cpu.predecessorTransitions,
      summary: cpu.summary,
      ...cpu.status
    });
    expect(actual['arrivals']).toEqual(Float32Array.from(query.arrivals));
    expect(actual['predecessorTransitions']).toEqual(Uint32Array.from(query.predecessors));
    expect(actual['summary']).toEqual(makeExpectedTransitFeedSummary(query.arrivals[3]));
    expect(actual['invalidCount']).toEqual(Uint32Array.of(0));
    expect(actual['iterationLimitReached']).toEqual(Uint32Array.of(0));
    expect(actual['iterationCount']).toEqual(Uint32Array.of(query.iterationCount));
  });
}

it('routes isolated stops when no trip is active on the requested service date', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const feed = makeTransitFeed();
  const prepared = prepareGPUNetworkTransitFeed({
    ...feed,
    serviceDays: feed.serviceDays.filter(day => day.date === '20260309')
  });
  expect(prepared.transitionCount).toBe(0);
  const endpoints = Uint32Array.of(0, 3);
  const departure = Float32Array.of(25);
  const cpu = computeNetworkTimeRoutingOnCPU({...prepared, endpoints, departure});
  const actual = await runTimetable(device, prepared, endpoints, departure);
  expect(actual).toEqual({
    arrivals: cpu.arrivals,
    elapsedTimes: cpu.elapsedTimes,
    predecessorTransitions: cpu.predecessorTransitions,
    summary: cpu.summary,
    ...cpu.status
  });
  expect(actual['arrivals']).toEqual(Float32Array.of(25, Infinity, Infinity, Infinity, Infinity));
  expect(actual['predecessorTransitions']).toEqual(new Uint32Array(5).fill(MISSING_TRANSITION));
  expect(actual['summary']).toEqual(Uint32Array.of(1, 1, MISSING_TRANSITION, 0x7f800000));
});
