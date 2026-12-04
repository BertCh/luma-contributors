// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import type {CPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {
  prepareGPUNetworkMultimodalTransfer,
  readGPUNetworkMultimodalJourney,
  uploadGPUNetworkMultimodalTransfer,
  type NetworkMultimodalTransferResult
} from '../../../src/gpu-network/multimodal-transfer/index';
import {GPUNetworkTravelTimePercentilesOperation} from '../../../src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles-operation';
import {GPUNetworkTimeRoutingOperation} from '../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import {
  getCPUVectorRows,
  makeCPUVector,
  runOperationGraph
} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  enumerateMultimodalJourneys,
  getJourneyLegs,
  JOURNEY_CASES,
  makeDirectWalkTieFixture,
  makeEmptyMultimodalFixture,
  makeMultimodalFixture,
  makeThroughRideFixture
} from './multimodal-transfer-oracle';

function getRoutingInputs(prepared: NetworkMultimodalTransferResult) {
  const {formats, stateVertices, transitions, costs} = prepared;
  return {
    stateVertices: {format: formats.stateVertices, values: stateVertices},
    transitions: {format: formats.transitions, values: transitions},
    costs: {format: formats.costs, values: costs}
  };
}

async function runJourney(
  device: Device,
  prepared: NetworkMultimodalTransferResult,
  departure: number
) {
  const uploaded = uploadGPUNetworkMultimodalTransfer(device, prepared);
  try {
    expect(uploaded.transitions.length).toBe(prepared.transitionCount);
    expect(uploaded.costs.length).toBe(2 * prepared.transitionCount);
    for (const column of [uploaded.transitions, uploaded.costs]) {
      expect(column.data).toHaveLength(1);
      expect(column.data[0].length).toBe(column.length);
      expect(column.data[0].buffer.byteLength).toBeGreaterThanOrEqual(8);
    }
    const graph = new GPUGraph();
    graph.addInput('stateVertices', gpuGraph.vector('uint32', {length: prepared.stateCount}));
    graph.addInput('transitions', gpuGraph.vector('uint32x2', {length: prepared.transitionCount}));
    graph.addInput('costs', gpuGraph.vector('float32x2', {length: 2 * prepared.transitionCount}));
    graph.addInput('endpoints', gpuGraph.vector('uint32', {length: 2}));
    graph.addInput('departure', gpuGraph.vector('float32', {length: 1}));
    const operation = new GPUNetworkTimeRoutingOperation({
      stateCount: prepared.stateCount,
      transitionCount: prepared.transitionCount,
      schedule: prepared.schedule,
      stateVertices: 'stateVertices',
      transitions: 'transitions',
      costs: 'costs',
      endpoints: 'endpoints',
      departure: 'departure',
      output: {arrivals: 'arrivals', predecessorTransitions: 'parents', summary: 'summary'}
    });
    graph.add(operation);
    const compiled = graph.compile<Record<string, CPUVector>>(device, {
      outputs: ['arrivals', 'parents', 'summary'],
      outputLocations: {arrivals: 'cpu', parents: 'cpu', summary: 'cpu'}
    });
    try {
      const results = await compiled.run({
        inputs: {
          stateVertices: uploaded.stateVertices,
          transitions: uploaded.transitions,
          costs: uploaded.costs,
          endpoints: uploaded.endpoints,
          departure: makeCPUVector('float32', Float32Array.of(departure))
        }
      });
      const arrivals = getCPUVectorRows(results['arrivals']);
      const predecessors = getCPUVectorRows(results['parents']);
      const summary = getCPUVectorRows(results['summary']);
      expect(arrivals).toBeInstanceOf(Float32Array);
      expect(predecessors).toBeInstanceOf(Uint32Array);
      expect(summary).toBeInstanceOf(Uint32Array);
      const readback = {
        arrivals: arrivals as Float32Array,
        predecessorTransitions: predecessors as Uint32Array,
        summary: summary as Uint32Array
      };
      return {journey: readGPUNetworkMultimodalJourney(prepared, readback), ...readback};
    } finally {
      compiled.destroy();
      operation.destroy();
    }
  } finally {
    uploaded.destroy();
  }
}

it.each(JOURNEY_CASES)('routes on the GPU and $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = makeMultimodalFixture(fixture.walking);
  const oracle = enumerateMultimodalJourneys(props, fixture.departure);
  const prepared = prepareGPUNetworkMultimodalTransfer(props);
  const {journey, summary, arrivals, predecessorTransitions} = await runJourney(
    device,
    prepared,
    fixture.departure
  );
  // All labels and durations are exact whole-second float32 values. Tolerance is zero.
  const destinationState = prepared.endpoints[1];
  const reached = Number.isFinite(oracle.arrivalTime);
  const arrivalBits = new Uint32Array(Float32Array.of(oracle.arrivalTime).buffer)[0];
  expect(oracle.arrivalTime).toBe(fixture.arrival);
  expect(summary).toEqual(
    Uint32Array.of(1, 1, reached ? destinationState : 0xffffffff, arrivalBits)
  );
  expect(arrivals[destinationState]).toBe(oracle.arrivalTime);
  if (!reached) expect(predecessorTransitions[destinationState]).toBe(0xffffffff);
  expect(journey.arrivalTime).toBe(oracle.arrivalTime);
  expect(journey.status).toEqual({complete: 1, invalidCount: 0, iterationLimitReached: 0});
  if (!reached) expect(journey.legs).toEqual([]);
  else expect(oracle.optimalJourneys).toContainEqual(getJourneyLegs(journey));
  if (fixture.timetableRows) {
    expect(
      journey.legs.flatMap(({transition}) =>
        transition.kind === 'transit' ? [transition.timetableRow] : []
      )
    ).toEqual(fixture.timetableRows);
  }
});

it('publishes a complete unreachable journey with uploaded empty cost and transition views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareGPUNetworkMultimodalTransfer(makeEmptyMultimodalFixture());
  expect(prepared.transitionCount).toBe(0);
  const {journey, arrivals, summary, predecessorTransitions} = await runJourney(
    device,
    prepared,
    5
  );
  expect(summary).toEqual(Uint32Array.of(1, 1, 0xffffffff, 0x7f800000));
  expect(arrivals).toEqual(Float32Array.of(5, Infinity, Infinity, Infinity));
  expect(predecessorTransitions).toEqual(new Uint32Array(4).fill(0xffffffff));
  expect(journey).toEqual({
    arrivalTime: Infinity,
    legs: [],
    status: {complete: 1, invalidCount: 0, iterationLimitReached: 0}
  });
});

it('keeps a direct walk tied with transit that arrives in the first sweep', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareGPUNetworkMultimodalTransfer(makeDirectWalkTieFixture());
  const {journey} = await runJourney(device, prepared, 5);
  expect(journey.arrivalTime).toBe(23);
  expect(journey.legs.map(leg => leg.transition.kind)).toEqual(['direct-walk']);
});

it('routes one through leg past a stop closed to boarding and alighting', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeThroughRideFixture();
  const prepared = prepareGPUNetworkMultimodalTransfer(fixture.props);
  const {journey} = await runJourney(device, prepared, fixture.departure);
  expect(journey.arrivalTime).toBe(25);
  expect(journey.arrivalTime).toBe(fixture.arrival);
  expect(journey.status.complete).toBe(1);
  expect(getJourneyLegs(journey)).toEqual(fixture.legs);
});

it('distinguishes an invalid departure from an exhausted search', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareGPUNetworkMultimodalTransfer({
    ...makeMultimodalFixture(),
    maximumIterations: 1
  });
  const invalid = await runJourney(device, prepared, -1);
  expect(invalid.summary).toEqual(Uint32Array.of(0, 0, 0xffffffff, 0x7f800000));
  expect(invalid.journey).toEqual({
    arrivalTime: Infinity,
    legs: [],
    status: {complete: 0, invalidCount: 1, iterationLimitReached: 0}
  });
  const incumbent = await runJourney(device, prepared, 5);
  expect(incumbent.summary.slice(0, 2)).toEqual(Uint32Array.of(1, 0));
  expect(incumbent.journey).toEqual({
    arrivalTime: 40,
    legs: [],
    status: {complete: 0, invalidCount: 0, iterationLimitReached: 1}
  });
});

it('includes the last walk departure with arrival exactly at the clock cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareGPUNetworkMultimodalTransfer(
    makeMultimodalFixture({
      access: [],
      egress: [],
      transfers: [],
      directWalkSeconds: 1
    })
  );
  const exact = await runJourney(device, prepared, 16_777_215);
  expect(exact.journey.arrivalTime).toBe(16_777_216);
  expect(exact.journey.status.complete).toBe(1);
  const tooLate = await runJourney(device, prepared, 16_777_216);
  expect(tooLate.journey.arrivalTime).toBe(Infinity);
  expect(tooLate.journey.status.complete).toBe(1);
});

it('uses the same combined graph in the scheduled travel-time percentile operator', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = makeMultimodalFixture({directWalkSeconds: undefined});
  const prepared = prepareGPUNetworkMultimodalTransfer(props);
  const departures = [5, 6, 7, 8];
  const percentiles = [25, 50, 75, 100];
  const expectedElapsed = departures.map(
    departure => enumerateMultimodalJourneys(props, departure).arrivalTime - departure
  );
  expect(expectedElapsed).toEqual([28, 37, 36, Infinity]);
  const sorted = [...expectedElapsed].sort((left, right) => left - right);
  const actual = await runOperationGraph(device, {
    inputs: {
      ...getRoutingInputs(prepared),
      initialState: {format: 'uint32', values: prepared.endpoints.slice(0, 1)},
      window: {format: 'float32', values: Float32Array.of(departures[0], 1)}
    },
    operations: [
      new GPUNetworkTravelTimePercentilesOperation({
        stateCount: prepared.stateCount,
        transitionCount: prepared.transitionCount,
        vertexCount: prepared.stateCount,
        departureCount: departures.length,
        percentiles,
        schedule: prepared.schedule,
        stateVertices: 'stateVertices',
        transitions: 'transitions',
        costs: 'costs',
        initialState: 'initialState',
        window: 'window',
        output: {travelTimes: 'travelTimes', reachedCounts: 'reachedCounts', status: 'status'}
      })
    ],
    outputs: ['travelTimes', 'reachedCounts', 'status']
  });
  const destinationOffset = prepared.endpoints[1] * percentiles.length;
  expect(
    actual['travelTimes'].slice(destinationOffset, destinationOffset + percentiles.length)
  ).toEqual(Float32Array.from(sorted));
  expect(actual['reachedCounts'][prepared.endpoints[1]]).toBe(3);
  expect(actual['status']).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1));
});
