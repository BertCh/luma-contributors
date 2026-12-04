// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/resources';
import {
  createFloodJourneyInputs,
  FLOOD_CELL_COUNT,
  FLOOD_GRID
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey-data';
import {
  runFloodJourney,
  runFloodJourneyImpact
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey.compute';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  referenceAccessibility,
  referenceBuildingExposure,
  referenceHand,
  referenceRainfall,
  referenceRoadCells,
  referenceRoadClosures
} from './flood-journey-oracle';

function captureForNetworkX(result: Awaited<ReturnType<typeof runFloodJourneyImpact>>) {
  if (import.meta.env['VITE_FLOOD_JOURNEY_ORACLE_CAPTURE'] !== '1') return;
  const packScenario = (scenario: typeof result.routing.runoff) => ({
    ...scenario,
    costs: Array.from(scenario.costs, cost => (Number.isFinite(cost) ? cost : null))
  });
  // biome-ignore lint/suspicious/noConsole: The optional NetworkX oracle consumes this record.
  console.info(
    `FLOOD_JOURNEY_ORACLE ${JSON.stringify({
      closedEdges: result.closedEdges,
      baseline: packScenario(result.routing.baseline),
      runoff: packScenario(result.routing.runoff),
      hand: packScenario(result.routing.hand)
    })}`
  );
}

it('joins runoff and matched static HAND exposure and reroutes the exact closed CSR slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runFloodJourney(device);
  const rain = referenceRainfall();
  const hand = referenceHand();

  expect(result.runoff.acceptedSteps).toHaveLength(4);
  for (const [step, ledger] of result.runoff.acceptedSteps.entries()) {
    const rainIn = step < 3 ? rain.rainPerStep : 0;
    const infiltrationLoss = step < 3 ? 0 : rain.drawdownLoss;
    const initialStorage = rain.rainPerStep * step;
    expect(ledger.timeStepSeconds).toBe(0.25);
    expect(ledger.elapsedSeconds).toBe(0.25);
    expect(ledger.rainIn).toBeCloseTo(rainIn, 4);
    expect(ledger.initialStorage).toBeCloseTo(initialStorage, 4);
    expect(ledger.stored).toBeCloseTo(initialStorage + rainIn - infiltrationLoss, 4);
    expect(ledger.infiltrationLoss).toBeCloseTo(infiltrationLoss, 4);
    expect(ledger.outflow).toBe(0);
    expect(ledger.residual).toBeCloseTo(0, 4);
  }
  for (const [cell, expected] of rain.depth.entries()) {
    expect(result.runoff.validity[cell]).toBe(31);
    expect(result.runoff.depth[cell]).toBeCloseTo(expected, 6);
    expect(result.runoff.maximumDepth[cell]).toBeCloseTo(rain.maximumDepth[cell], 6);
    expect(result.runoff.speed[cell]).toBeCloseTo(0, 6);
    expect(result.runoff.durationSeconds[cell]).toBe(rain.durationSteps[cell] * 0.25);
  }
  expect([...result.runoff.firstArrivalStep]).toEqual(rain.firstArrivalStep);
  expect([...result.runoff.durationSteps]).toEqual(rain.durationSteps);
  expect(result.hand.status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
  expect([...result.hand.depth]).toEqual(hand.depth);
  expect([...result.hand.validity]).toEqual(hand.validity);

  for (const [scenario, expected] of [
    ['runoff', rain],
    ['hand', hand]
  ] as const) {
    const extent = result[scenario];
    expect([...extent.wetExtent]).toEqual(expected.wetExtent);
    expect(extent.geometry.status).toMatchObject({complete: 1, overflow: 0});
    expect(extent.geometry.area.reduce((sum, area) => sum + area, 0)).toBe(
      expected.wetExtent.reduce((sum, wet) => sum + wet * 100, 0)
    );
    expect([...new Set(extent.buildingPairs.map(pair => pair.sourceRow))]).toEqual(
      referenceBuildingExposure(expected.wetExtent)
    );
    expect(result.closedEdges[scenario]).toEqual(
      referenceRoadClosures(expected.wetExtent, expected.validity)
    );
    const routed = result.routing[scenario];
    expect({...routed, costs: [...routed.costs]}).toEqual({
      ...referenceAccessibility(result.closedEdges[scenario]),
      complete: 1
    });
  }
  expect(result.runoff.geometry.status.count).toBe(1);
  expect(result.hand.geometry.status.count).toBe(2);
  expect(result.runoff.buildingPairs).toEqual([
    {sourceRow: 0, polygonRow: 0},
    {sourceRow: 1, polygonRow: 0}
  ]);
  expect(result.hand.buildingPairs).toEqual([
    {sourceRow: 0, polygonRow: 0},
    {sourceRow: 1, polygonRow: 0},
    {sourceRow: 3, polygonRow: 1}
  ]);
  // The spur's AABB overlaps the ditch, but it crosses x=60 at y=39, south of the wet cell.
  expect(result.hand.roadPairs).toEqual([{sourceRow: 0, polygonRow: 0}]);
  expect(result.runoff.roadPairs).toEqual([{sourceRow: 0, polygonRow: 0}]);
  for (const roadRow of [1, 3, 4]) {
    for (const cell of referenceRoadCells(roadRow)) {
      expect(result.hand.validity[cell]).toBe(1);
      expect(result.hand.wetExtent[cell]).toBe(0);
      expect(result.runoff.wetExtent[cell]).toBe(0);
    }
  }
  expect({...result.routing.baseline, costs: [...result.routing.baseline.costs]}).toEqual({
    ...referenceAccessibility([]),
    complete: 1
  });
  captureForNetworkX(result);
}, 120_000);

it('carries a nonzero road row from wet polygon zero into a distinct closure scenario', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new SpatialAnalysisResources(device, 'flood-journey-distinct-closures');
  try {
    const runoffWetExtent = new Uint32Array(FLOOD_CELL_COUNT);
    const handWetExtent = new Uint32Array(FLOOD_CELL_COUNT);
    const cellRowStart = (FLOOD_GRID.height - 2) * FLOOD_GRID.width; // y in [10, 20].
    runoffWetExtent[cellRowStart + 1] = 1; // Only the channel crossing touches x in [10, 20].
    handWetExtent[cellRowStart + 4] = 1; // Only the shelter-to-clinic road touches x in [40, 50].
    const statistics = new Float32Array(6 * FLOOD_CELL_COUNT);
    statistics.set(Float32Array.from(runoffWetExtent));
    const assessment = new Uint32Array(FLOOD_CELL_COUNT).fill(1);
    const result = await runFloodJourneyImpact(resources, createFloodJourneyInputs().topology, {
      runoff: {
        kind: 'runoff',
        statistics: resources.createBuffer('runoff-statistics', statistics),
        validity: resources.createBuffer(
          'runoff-validity',
          new Uint32Array(FLOOD_CELL_COUNT).fill(31)
        )
      },
      hand: {
        kind: 'hand',
        wetExtent: resources.createBuffer('hand-wet-extent', handWetExtent),
        validity: resources.createBuffer('hand-validity', assessment),
        cellValidity: assessment
      }
    });
    expect(result.runoff.roadPairs).toEqual([{sourceRow: 0, polygonRow: 0}]);
    expect(result.hand.roadPairs).toEqual([{sourceRow: 2, polygonRow: 0}]);
    expect(result.closedEdges).toEqual({runoff: [0], hand: [2]});
    for (const [scenario, wetExtent] of [
      ['runoff', runoffWetExtent],
      ['hand', handWetExtent]
    ] as const) {
      const closure = referenceRoadClosures([...wetExtent], [...assessment]);
      expect(result.closedEdges[scenario]).toEqual(closure);
      const routed = result.routing[scenario];
      expect({...routed, costs: [...routed.costs]}).toEqual({
        ...referenceAccessibility(closure),
        complete: 1
      });
    }
    expect([...result.routing.hand.costs]).toEqual([3, 11, Infinity]);
    expect(result.routing.hand.newlyDisconnectedPairs).toBe(0);
    captureForNetworkX(result);
  } finally {
    resources.destroy();
  }
}, 120_000);
