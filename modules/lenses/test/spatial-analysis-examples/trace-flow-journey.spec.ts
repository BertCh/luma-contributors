// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {runTraceFlowJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/trace-flow-journey/trace-flow-journey.compute';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  EXPECTED_COSTS,
  EXPECTED_EDGE_IDS,
  EXPECTED_MATCHED_EDGE_IDS,
  EXPECTED_OBSERVED_TRIPS,
  EXPECTED_OBSERVED_VOLUMES,
  MOVINGPANDAS_RETAINED_SOURCE_ROWS,
  OBSERVED_TRIPS_WITH_ZERO,
  routeTraceFlowOnCPU,
  solveGravityOddsRatio
} from './trace-flow-journey-oracle';

it('keeps trace volumes distinct from the fitted demand loaded onto original edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runTraceFlowJourney(device);

  expect(result.journey.observations.status.invalidCount).toBe(0);
  expect([...result.cleaning.flags.entries()].filter(([, flag]) => flag)).toEqual([[2, 1]]);
  expect([...result.cleaning.sourceRows]).toEqual(MOVINGPANDAS_RETAINED_SOURCE_ROWS);
  expect([...result.cleaning.trackOffsets]).toEqual([0, 4, 8, 12, 16, 20, 24, 28, 29]);
  expect([...result.matching.edgeIds]).toEqual(EXPECTED_MATCHED_EDGE_IDS);
  expect([...result.matching.breaks]).toEqual(new Array(29).fill(0));
  expect(result.matching.candidateOverflow).toBe(0);
  expect(result.trips).toMatchObject({count: 7, excludedCount: 1});
  expect([...result.trips.mask]).toEqual([1, 1, 1, 1, 1, 1, 1, 0]);
  expect(result.od).toMatchObject({pairCount: 4, requiredCount: 4, overflow: 0, pairOverflow: 0});
  expect([...result.od.flows]).toEqual(EXPECTED_OBSERVED_TRIPS);
  expect([...result.od.covariate]).toEqual(EXPECTED_COSTS);
  expect([...result.od.originNodes]).toEqual([3, 1]);
  expect([...result.od.origins]).toEqual([0, 0, 1, 1]);

  // Only the West → East walk uses the middle detour street, between fixes on two other streets.
  const [walkStart, walkEnd] = result.cleaning.trackOffsets;
  expect([...result.matching.edgeIds.subarray(walkStart, walkEnd)]).toEqual([12, 12, 901, 901]);
  expect([...result.matching.edgeIds]).not.toContain(617);
  const middleStreet = result.edges.edgeIds.indexOf(617);
  expect(result.edges.observedVolume[middleStreet]).toBe(1);
  expect(result.trips.mask[0]).toBe(1);
  expect(result.trips.originZoneIds[0]).toBe(3);
  expect(result.trips.destinationZoneIds[0]).toBe(4);
  expect(result.od.flows[0]).toBe(1);

  // Separate float32 balancing and assignment from the float64 references by absolute tolerances.
  const flowTolerance = 2e-5;
  const candidates = [-3, -1.75, 0].map(coefficient => solveGravityOddsRatio(coefficient));
  const best = candidates[1];
  expect(result.fit.status).toBe(0);
  expect(result.fit.summary[0]).toBe(best.coefficient);
  expect(Math.abs(result.fit.summary[1] - best.deviance)).toBeLessThan(flowTolerance);
  expect(result.fit.summary[2]).toBeLessThanOrEqual(1e-6);
  for (const [index, candidate] of candidates.entries()) {
    expect(result.fit.candidates[index * 4 + 3]).toBe(0);
    expect(Math.abs(result.fit.candidates[index * 4] - candidate.deviance)).toBeLessThan(
      flowTolerance
    );
  }
  const fitted = [...result.od.fitted];
  for (const [row, expected] of best.fitted.entries()) {
    expect(Math.abs(fitted[row] - expected)).toBeLessThan(flowTolerance);
  }
  expect(Math.abs(fitted[0] + fitted[1] - 4)).toBeLessThan(flowTolerance);
  expect(Math.abs(fitted[2] + fitted[3] - 3)).toBeLessThan(flowTolerance);
  expect(Math.abs(fitted[0] + fitted[2] - 3)).toBeLessThan(flowTolerance);
  expect(Math.abs(fitted[1] + fitted[3] - 4)).toBeLessThan(flowTolerance);

  const reference = routeTraceFlowOnCPU(result.journey.originalEdges, best.fitted);
  expect([...result.edges.edgeIds]).toEqual(EXPECTED_EDGE_IDS);
  expect([...result.edges.observedVolume]).toEqual(EXPECTED_OBSERVED_VOLUMES);
  for (const [row, edgeId] of EXPECTED_EDGE_IDS.entries()) {
    expect(
      Math.abs(result.edges.assignedVolume[row] - reference.volumes.get(edgeId)!)
    ).toBeLessThan(flowTolerance);
  }
  expect(result.edges.observedVolume[0]).toBe(1);
  expect(result.edges.assignedVolume[0]).toBe(0);
  expect(result.edges.observedVolume[5]).toBe(0);
  expect(result.edges.assignedVolume[5]).toBeGreaterThan(1.005);
  expect(result.assignment).toMatchObject({
    unreachableDemand: 0,
    unresolvedDemand: 0,
    status: {
      complete: 1,
      converged: 1,
      iterationLimitReached: 0,
      invalidCount: 0,
      unresolvedCount: 0,
      numericalOverflow: 0
    }
  });
  expect(Math.abs(result.assignment.totalLoadedDemand - 7)).toBeLessThan(flowTolerance);
  expect(
    Math.abs(result.edges.assignedVolume.reduce((sum, volume) => sum + volume, 0) - 14)
  ).toBeLessThan(flowTolerance);
}, 120_000);

it('fits positive demand for a reachable OD cell with zero observed trips', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runTraceFlowJourney(device, undefined, 'no-south-north-walk');
  expect(result.trips.count).toBe(6);
  expect(result.od.pairCount).toBe(3);
  expect([...result.od.flows]).toEqual(OBSERVED_TRIPS_WITH_ZERO);
  expect([...result.od.covariate]).toEqual(EXPECTED_COSTS);

  const tolerance = 2e-5;
  const candidates = [-3, -1.75, 0].map(coefficient =>
    solveGravityOddsRatio(coefficient, OBSERVED_TRIPS_WITH_ZERO)
  );
  const best = candidates[0];
  expect(best.deviance).toBeLessThan(candidates[1].deviance);
  expect(best.deviance).toBeLessThan(candidates[2].deviance);
  expect(result.fit.summary[0]).toBe(best.coefficient);
  for (const [index, candidate] of candidates.entries()) {
    expect(result.fit.candidates[index * 4 + 3]).toBe(0);
    expect(Math.abs(result.fit.candidates[index * 4] - candidate.deviance)).toBeLessThan(tolerance);
  }

  const fitted = [...result.od.fitted];
  expect(fitted[3]).toBeGreaterThan(0);
  for (const [row, expected] of best.fitted.entries()) {
    expect(Math.abs(fitted[row] - expected)).toBeLessThan(tolerance);
  }
  expect(Math.abs(fitted[0] + fitted[1] - 4)).toBeLessThan(tolerance);
  expect(Math.abs(fitted[2] + fitted[3] - 2)).toBeLessThan(tolerance);
  expect(Math.abs(fitted[0] + fitted[2] - 3)).toBeLessThan(tolerance);
  expect(Math.abs(fitted[1] + fitted[3] - 3)).toBeLessThan(tolerance);
  const southNorthStreet = result.edges.edgeIds.indexOf(460);
  expect(result.edges.observedVolume[southNorthStreet]).toBe(0);
  expect(Math.abs(result.edges.assignedVolume[southNorthStreet] - best.fitted[3])).toBeLessThan(
    tolerance
  );
  expect(Math.abs(result.assignment.totalLoadedDemand - 6)).toBeLessThan(tolerance);
}, 120_000);
