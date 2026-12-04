// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {ScatterplotLayer} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/showcase-deck-test-adapter';
import {
  runAccessJourney,
  type AccessJourneyResult
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey.compute';
import {ACCESS_COVERAGE_SECONDS} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey-data';
import {createAccessJourneyDisplay} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey.display';
import accessJourney from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey.scene';
import {ACCESS_COLORS} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey-style';
import {renderStepBody} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/story-readouts';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  enumerateAccessPairs,
  NORTH_SPUR_SECONDS,
  referenceAccessRaster,
  referenceEdgeSeconds,
  referenceEligibleNodes,
  referenceRoadTimes,
  serializeAccessOracleReadback
} from './access-journey-reference';

function captureOracleReadback(result: AccessJourneyResult): void {
  if (import.meta.env['VITE_ACCESS_JOURNEY_ORACLE_CAPTURE'] !== '1') return;
  // biome-ignore lint/suspicious/noConsole: The opt-in oracle consumes this JSON record.
  console.info(`ACCESS_JOURNEY_ORACLE ${serializeAccessOracleReadback(result)}`);
}

function expectSeconds(actual: number, expected: number) {
  if (expected === Infinity) {
    expect(actual).toBe(Infinity);
  } else {
    // All finite costs are below 2,000 seconds. Allow f32 sampling, exp and route accumulation.
    expect(Math.abs(actual - expected)).toBeLessThan(0.002);
  }
}

function expectLiveCutoff(result: AccessJourneyResult): void {
  const SiteRingLayer = ScatterplotLayer<AccessJourneyResult['sites'][number]>;
  const readouts = new Map<string, string | number | null>();
  let layerRequests = 0;
  const display = createAccessJourneyDisplay(
    {
      options: {surface: 'suitability', serviceCutoff: 'short'},
      setReadout: (id, value) => {
        readouts.set(id, value);
      },
      requestLayers: () => {
        layerRequests++;
      }
    },
    result
  );
  const {setOption} = display;
  if (!setOption) throw new Error('Expected an access-journey cutoff control');
  const story = accessJourney.story.at(-1);
  if (!story) throw new Error('Expected an access-journey coverage story');
  const expectSelection = (names: string, demand: string, selected: number[]) => {
    expect(readouts.get('selectedSites')).toBe(names);
    expect(readouts.get('reachableDemand')).toBe(demand);
    const storyText = renderStepBody(story.body, id => String(readouts.get(id)));
    expect(storyText).toContain(names);
    expect(storyText).toContain(demand);

    const layer = display.getLayers().find(candidate => candidate.id === 'access-sites');
    if (!(layer instanceof SiteRingLayer)) throw new Error('Expected a site ring layer');
    const {data, getRadius, getLineColor, getLineWidth, filled, stroked} = layer.props;
    if (
      !Array.isArray(data) ||
      typeof getRadius !== 'function' ||
      typeof getLineColor !== 'function' ||
      typeof getLineWidth !== 'function'
    ) {
      throw new Error('Expected one ring style per site');
    }
    expect(filled).toBe(false);
    expect(stroked).toBe(true);
    const selectedRings = data.flatMap((site: AccessJourneyResult['sites'][number], index) => {
      const info = {data, index, target: []};
      const lineColor = getLineColor(site, info);
      const hasSelectedColor = Array.from(lineColor).join() === ACCESS_COLORS.selected.join();
      expect(getLineWidth(site, info)).toBe(hasSelectedColor ? 4 : 2);
      expect(getRadius(site, info)).toBe(hasSelectedColor ? 15 : 12);
      return hasSelectedColor ? [site.node] : [];
    });
    expect(selectedRings).toEqual(selected);
  };
  try {
    expectSelection('Central and East', '28 of 41 demand units', [2, 4]);
    setOption('serviceCutoff', 'long', {surface: 'suitability', serviceCutoff: 'long'});
    expectSelection('West and Central', '33 of 41 demand units', [0, 2]);
    setOption('serviceCutoff', 'short', {surface: 'suitability', serviceCutoff: 'short'});
    expectSelection('Central and East', '28 of 41 demand units', [2, 4]);
    expect(layerRequests).toBe(2);
  } finally {
    display.destroy();
  }
}

it('matches GPU approach costs, one-way routes and facility choices and updates the cutoff display', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runAccessJourney(device);
  captureOracleReadback(result);
  const expectedRaster = referenceAccessRaster();
  const expectedNodes = referenceEligibleNodes(expectedRaster);
  const expectedRoutes = referenceRoadTimes();

  expect(result.raster.converged).toBe(1);
  expect(result.terrain.complete).toBe(1);
  expect(result.matrix.converged).toBe(1);
  expect(result.eligibleNodes).toEqual(expectedNodes);
  expect(result.eligibleNodes).toEqual([0, 2, 4]);
  expect(result.sites.map(site => site.eligible)).toEqual([true, true, false, true, false]);

  for (const [cell, score] of expectedRaster.scores.entries()) {
    expect(result.raster.validity[cell]).toBe(Number.isFinite(score) ? 1 : 0);
    if (Number.isNaN(score)) {
      expect(result.raster.scores[cell]).toBeNaN();
    } else {
      expect(Math.abs(result.raster.scores[cell] - score)).toBeLessThan(1e-6);
    }
    expectSeconds(result.raster.approachSeconds[cell], expectedRaster.costs[cell]);
  }

  // Every forward edge weight feeds the same CSR slot. Reverse diagnostics cannot create a road.
  for (const [edge, {from, to}] of result.inputs.edges.entries()) {
    expectSeconds(result.terrain.forwardCosts[edge], referenceEdgeSeconds(from, to));
    expectSeconds(result.terrain.reverseCosts[edge], referenceEdgeSeconds(to, from));
  }
  // Slot five is the one-way 160 m spur, with four 40 m legs and equal endpoint heights.
  expect(result.inputs.edges[5]).toEqual({from: 2, to: 6});
  expectSeconds(result.terrain.forwardCosts[5], NORTH_SPUR_SECONDS);
  expectSeconds(result.terrain.reverseCosts[5], NORTH_SPUR_SECONDS);

  const demandCount = result.inputs.demand.length;
  for (const [facility, node] of expectedNodes.entries()) {
    for (const [demand, place] of result.inputs.demand.entries()) {
      expectSeconds(
        result.matrix.costs[facility * demandCount + demand],
        expectedRoutes[node][place.node]
      );
    }
  }
  expect(result.inputs.oneWayProbe).toEqual({from: 6, to: 2});
  expect(result.matrix.oneWayProbeSeconds).toBe(Infinity);
  const centralRow = result.eligibleNodes.indexOf(2);
  const spurColumn = result.inputs.demand.findIndex(place => place.node === 6);
  expectSeconds(result.matrix.costs[centralRow * demandCount + spurColumn], NORTH_SPUR_SECONDS);

  for (const cutoff of ['short', 'long'] as const) {
    const cutoffSeconds = ACCESS_COVERAGE_SECONDS[cutoff];
    const [best, next] = enumerateAccessPairs(expectedNodes, expectedRoutes, cutoffSeconds);
    const actual = result.plans[cutoff];
    expect(best.weight).toBeGreaterThan(next.weight);
    expect(actual.selectedNodes).toEqual(best.nodes);
    expect(actual.objective).toBeCloseTo(best.weight, 4);
    expect(actual.reachableDemand).toBeCloseTo(best.weight, 4);
    expect(actual.reachableDemandCount).toBe(best.covered.filter(Boolean).length);
    expect(actual.serviceAreaConverged).toBe(1);
    expect(actual.allocationStatus).toMatchObject({
      complete: 1,
      selectedFacilityCount: 2,
      uncoveredDemandCount: demandCount - best.covered.filter(Boolean).length,
      invalidCount: 0,
      converged: 1,
      iterationLimitReached: 0
    });

    for (const [row, expected] of best.times.entries()) {
      expectSeconds(actual.demandTimes[row], expected);
      expectSeconds(actual.assignedCosts[row], expected);
      expect(actual.demandBands[row]).toBe(best.covered[row] ? 0 : 0xffffffff);
      const node = result.inputs.demand[row].node;
      const closest = best.nodes.find(site => expectedRoutes[site][node] === expected);
      expect(actual.assignedFacilities[row]).toBe(
        expected === Infinity || closest === undefined ? 0xffffffff : expectedNodes.indexOf(closest)
      );
    }
  }

  expectLiveCutoff(result);
}, 120_000);
