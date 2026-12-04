// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {computeNetworkTimeRoutingOnCPU} from '../../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {GPUNetworkTimeRoutingOperation} from '../../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import {prepareGPUNetworkTransitFeedFromText} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/feed/gtfs-text/index';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {makeExpectedTimetable, TEXT_FEED, TEXT_FEED_QUERIES} from './transit-feed-text-oracle';

for (const query of TEXT_FEED_QUERIES) {
  it(`routes the GTFS text timetable for ${query.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const timetable = await prepareGPUNetworkTransitFeedFromText(TEXT_FEED);
    const endpoints = Uint32Array.of(query.source, 3);
    const departure = Float32Array.of(query.departure);
    const operation = new GPUNetworkTimeRoutingOperation({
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
          converged: 'converged',
          iterationLimitReached: 'iterationLimitReached'
        }
      }
    });
    const actual = await runOperationGraph(device, {
      inputs: {
        stateVertices: {format: timetable.formats.stateVertices, values: timetable.stateVertices},
        transitions: {format: timetable.formats.transitions, values: timetable.transitions},
        costs: {format: timetable.formats.costs, values: timetable.costs},
        endpoints: {format: 'uint32', values: endpoints},
        departure: {format: 'float32', values: departure}
      },
      operations: [operation],
      outputs: [
        'arrivals',
        'elapsedTimes',
        'predecessorTransitions',
        'summary',
        'invalidCount',
        'converged',
        'iterationLimitReached'
      ]
    });
    const reference = computeNetworkTimeRoutingOnCPU({
      ...makeExpectedTimetable(),
      endpoints,
      departure
    });
    // All finite labels and elapsed times here are exactly representable in float32.
    expect(actual).toEqual({
      arrivals: reference.arrivals,
      elapsedTimes: reference.elapsedTimes,
      predecessorTransitions: reference.predecessorTransitions,
      summary: reference.summary,
      invalidCount: reference.status.invalidCount,
      converged: reference.status.converged,
      iterationLimitReached: reference.status.iterationLimitReached
    });
    expect(actual['arrivals']).toEqual(query.arrivals);
    expect(actual['elapsedTimes']).toEqual(query.elapsedTimes);
    expect(actual['predecessorTransitions']).toEqual(query.predecessors);
    const arrivalWord = new Uint32Array(Float32Array.of(query.arrivals[3]).buffer)[0];
    expect(actual['summary']).toEqual(Uint32Array.of(1, 1, 3, arrivalWord));
    expect(actual['invalidCount']).toEqual(Uint32Array.of(0));
    expect(actual['converged']).toEqual(Uint32Array.of(1));
    expect(actual['iterationLimitReached']).toEqual(Uint32Array.of(0));
  });
}
