// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {prepareTraceFlowJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/trace-flow-journey/trace-flow-data';
import {
  compactTraceFlowObservations,
  deriveTraceFlowTrips,
  joinTraceFlowEdgeVolumes,
  prepareTraceFlowModel
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/trace-flow-journey/trace-flow-handoffs';
import {
  EXPECTED_COSTS,
  EXPECTED_EDGE_IDS,
  EXPECTED_OBSERVED_TRIPS,
  MOVINGPANDAS_RETAINED_SOURCE_ROWS,
  OBSERVED_TRIPS_WITH_ZERO,
  routeTraceFlowOnCPU,
  solveGravityOddsRatio
} from './trace-flow-journey-oracle';

it('retains the MovingPandas source rows, order and walk boundaries when compacting flags', () => {
  const {sourceFixes, observations} = prepareTraceFlowJourney();
  expect(observations.status.invalidCount).toBe(0);
  expect([...observations.trackOffsets]).toEqual([0, 5, 9, 13, 17, 21, 25, 29, 30]);
  expect([...observations.sourceRows]).toEqual(Array.from({length: 30}, (_, row) => 29 - row));
  expect(sourceFixes[27]).toMatchObject({walkId: 'a-west-east', seconds: 30});
  const flags = new Uint32Array(30);
  flags[2] = 1;
  const cleaned = compactTraceFlowObservations(observations, flags);
  expect([...cleaned.sourceRows]).toEqual(MOVINGPANDAS_RETAINED_SOURCE_ROWS);
  expect([...cleaned.trackOffsets]).toEqual([0, 4, 8, 12, 16, 20, 24, 28, 29]);
  expect([...cleaned.positions.subarray(4, 6)]).toEqual([...observations.positions.subarray(6, 8)]);
  expect(() => compactTraceFlowObservations(observations, new Uint32Array(29))).toThrow(
    'trace-flow-journey outlierFlags must contain one word per prepared observation'
  );
});

it('excludes interrupted walks and maps accepted CSR endpoints to original network nodes', () => {
  const journey = prepareTraceFlowJourney();
  // One continuous walk, a break between valid fixes, an unmatched singleton and a missing midpoint.
  const offsets = Uint32Array.of(0, 2, 4, 5, 8);
  const matched = Uint32Array.of(5, 7, 2, 3, 0xffffffff, 5, 0xffffffff, 0);
  const breaks = Uint32Array.of(0, 0, 0, 1, 0, 0, 0, 0);
  expect(() => deriveTraceFlowTrips(journey, offsets, matched, breaks.subarray(0, 4))).toThrow(
    'trace-flow-journey matchedEdges and breaks must contain one word per cleaned observation'
  );
  const trips = deriveTraceFlowTrips(journey, offsets, matched, breaks);
  expect(trips).toMatchObject({count: 1, excludedCount: 3});
  expect([...trips.originZoneIds]).toEqual([3, 0xffffffff, 0xffffffff, 0xffffffff]);
  expect([...trips.destinationZoneIds]).toEqual([4, 0xffffffff, 0xffffffff, 0xffffffff]);
  expect([...trips.mask]).toEqual([1, 0, 0, 0]);
});

it('assembles explicit trips for the fit from ranked pair IDs and maps both volume columns by original edge', () => {
  const journey = prepareTraceFlowJourney();
  expect([...journey.edgeSourceRows]).toEqual([6, 7, 1, 2, 4, 3, 5, 0]);
  const pairs = Uint32Array.of(26, 11, 25, 12);
  const counts = Uint32Array.of(3, 2, 1, 1);
  const model = prepareTraceFlowModel(journey, pairs, counts, 7);
  expect([...model.originNodes]).toEqual([3, 1]);
  expect([...model.origins]).toEqual([0, 0, 1, 1]);
  expect([...model.destinations]).toEqual([0, 1, 0, 1]);
  expect([...model.destinationNodes]).toEqual([4, 5, 4, 5]);
  expect([...model.flows]).toEqual(EXPECTED_OBSERVED_TRIPS);
  expect([...model.covariate]).toEqual(EXPECTED_COSTS);
  const zeroCell = prepareTraceFlowModel(journey, pairs.subarray(0, 3), counts.subarray(0, 3), 6);
  expect([...zeroCell.flows]).toEqual(OBSERVED_TRIPS_WITH_ZERO);
  expect(() => prepareTraceFlowModel(journey, pairs, counts, 6)).toThrow(
    'trace-flow-journey OD support must account for every accepted walk'
  );
  const joined = joinTraceFlowEdgeVolumes(
    journey,
    Uint32Array.of(10, 11, 12, 13, 14, 15, 16, 17),
    Float32Array.of(0, 1, 2, 3, 4, 5, 6, 7)
  );
  expect([...joined.edgeIds]).toEqual(EXPECTED_EDGE_IDS);
  expect([...joined.observedVolume]).toEqual([17, 12, 13, 15, 14, 16, 10, 11]);
  expect([...joined.assignedVolume]).toEqual([7, 2, 3, 5, 4, 6, 0, 1]);
});

it('retains reachable OD costs when one unused detour street closes', () => {
  const journey = prepareTraceFlowJourney();
  const pairs = Uint32Array.of(25, 26, 11, 12);
  const counts = Uint32Array.of(...EXPECTED_OBSERVED_TRIPS);
  const detourSlot = journey.edgeSourceRows.findIndex(row => journey.originalEdges[row].id === 901);
  expect(detourSlot).toBeGreaterThanOrEqual(0);
  journey.topology.weights[detourSlot] = -20;
  expect(journey.topology.weights.reduce((sum, weight) => sum + weight, 0)).toBeLessThan(0);

  const model = prepareTraceFlowModel(journey, pairs, counts, 7);
  expect([...model.covariate]).toEqual(EXPECTED_COSTS);
  expect([...model.flows]).toEqual(EXPECTED_OBSERVED_TRIPS);
  // Closing every departure from West really does disconnect its OD support.
  journey.topology.weights.fill(-1, journey.topology.offsets[3], journey.topology.offsets[4]);
  expect(() => prepareTraceFlowModel(journey, pairs, counts, 7)).toThrow(
    'trace-flow-journey OD support must contain a finite route from node 3 to node 4'
  );
});

it('derives the interior grid optimum, its margins and the distinct minimum-cost routes', () => {
  const saturated = solveGravityOddsRatio(Math.log(1 / 6));
  for (const [row, expected] of EXPECTED_OBSERVED_TRIPS.entries()) {
    expect(saturated.fitted[row]).toBeCloseTo(expected, 12);
  }
  const fitted = solveGravityOddsRatio(-1.75);
  expect(fitted.deviance).toBeLessThan(solveGravityOddsRatio(-3).deviance);
  expect(fitted.deviance).toBeLessThan(solveGravityOddsRatio(0).deviance);
  expect(fitted.fitted[0]).toBeGreaterThan(1.005);
  const assignment = routeTraceFlowOnCPU(prepareTraceFlowJourney().originalEdges, fitted.fitted);
  expect(assignment.paths).toEqual([
    {cost: 4, path: [29, 880]},
    {cost: 5, path: [12, 502]},
    {cost: 6, path: [76, 880]},
    {cost: 8, path: [76, 460]}
  ]);
  expect(assignment.volumes.get(901)).toBe(0);
  expect(assignment.volumes.get(880)).toBeCloseTo(3, 12);
  expect(assignment.volumes.get(76)).toBeCloseTo(3, 12);
});

it('scores an observed-zero cell by its finite Poisson deviance limit', () => {
  const {fitted, deviance} = solveGravityOddsRatio(-3, OBSERVED_TRIPS_WITH_ZERO);
  expect(fitted[3]).toBeGreaterThan(0);
  const positiveCountDeviance =
    2 *
    OBSERVED_TRIPS_WITH_ZERO.slice(0, 3).reduce<number>(
      (sum, observed, row) =>
        sum + observed * Math.log(observed / fitted[row]) - observed + fitted[row],
      0
    );
  expect(deviance - positiveCountDeviance).toBeCloseTo(2 * fitted[3], 12);
});
