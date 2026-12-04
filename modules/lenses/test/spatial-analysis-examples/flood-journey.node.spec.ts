// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/resources';
import {
  createFloodJourneyInputs,
  FLOOD_CELL_COUNT,
  validateFloodAssetCoverage
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey-data';
import {
  readFloodExposurePairs,
  validateFloodHandCoverage
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey-exposure';
import {runFloodRouting} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey-routing';
import {submitFloodRecordSample} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey-water';
import {
  referenceAccessibility,
  referenceBuildingExposure,
  referenceHand,
  referenceRainfall,
  referenceRoadCells,
  referenceRoadClosures
} from './flood-journey-oracle';

it('hand-calculates stationary rain storage and a distinct north-up HAND envelope', () => {
  const runoff = referenceRainfall();
  const hand = referenceHand();
  expect(runoff.depth.slice(0, 7)).toEqual([0, 0, 0, 0, 0, 0, 0]);
  expect(runoff.depth.slice(7, 14)).toEqual([0, 0.1875, 0.1875, 0, 0, 0, 0]);
  expect(runoff.maximumDepth.slice(7, 14)).toEqual([0, 0.375, 0.375, 0, 0, 0, 0]);
  expect(runoff.rainPerStep).toBe(125);
  expect(runoff.drawdownLoss).toBe(187.5);
  expect(runoff.firstArrivalStep.slice(7, 10)).toEqual([0xffffffff, 1, 1]);
  expect(runoff.durationSteps.slice(7, 10)).toEqual([0, 2, 2]);
  expect(hand.depth.slice(0, 7)).toEqual([0, 0, 0, 0, 0, 0, 0]);
  expect(hand.depth.slice(7, 14)).toEqual([0, 0.375, 0.375, 0, 0, 0, 0.375]);
  expect(hand.depth[20]).toBe(0);
  expect(referenceBuildingExposure(runoff.wetExtent)).toEqual([0, 1]);
  expect(referenceBuildingExposure(hand.wetExtent)).toEqual([0, 1, 3]);
  expect(referenceRoadClosures(runoff.wetExtent, runoff.validity)).toEqual([0]);
  expect(referenceRoadClosures(hand.wetExtent, hand.validity)).toEqual([0]);
});

it('requires assessed coverage and keeps the northern detour dry in both extents', () => {
  const runoff = referenceRainfall();
  const hand = referenceHand();
  expect(() =>
    validateFloodAssetCoverage([
      [5, 55],
      [55, 55]
    ])
  ).not.toThrow();
  expect(() => validateFloodAssetCoverage([[5, 61]])).toThrow(
    'flood-journey asset positions must lie within the assessed grid [0, 70] × [0, 60] meters'
  );
  for (const roadRow of [1, 3, 4]) {
    const cells = referenceRoadCells(roadRow);
    expect(cells.length).toBeGreaterThan(0);
    expect(
      cells.every(
        cell =>
          hand.validity[cell] === 1 && hand.wetExtent[cell] === 0 && runoff.wetExtent[cell] === 0
      )
    ).toBe(true);
  }
  expect(referenceRoadCells(5)).not.toContain(13);
  const incomplete = Uint32Array.from(hand.validity);
  incomplete[3] = 0; // The high bypass crosses the levee in the northern row.
  expect(() => validateFloodHandCoverage(incomplete)).toThrow(
    'flood-journey HAND validity must certify all cells of the assessed grid before exposure joins'
  );
  expect(() => referenceRoadClosures(hand.wetExtent, [...incomplete])).toThrow(
    'Road 3 crosses an unassessed cell'
  );
});

it('counts a newly disconnected destination separately from the already unreachable one', () => {
  expect(referenceAccessibility([])).toEqual({
    costs: [3, 5, Infinity],
    reachableDemand: 18,
    reachableDemandDelta: 0,
    finiteCostDelta: 0,
    newlyDisconnectedPairs: 0
  });
  expect(referenceAccessibility([0])).toEqual({
    costs: [Infinity, 11, Infinity],
    reachableDemand: 11,
    reachableDemandDelta: -7,
    finiteCostDelta: 6,
    newlyDisconnectedPairs: 1
  });
  expect(referenceAccessibility([2])).toEqual({
    costs: [3, 11, Infinity],
    reachableDemand: 18,
    reachableDemandDelta: 0,
    finiteCostDelta: 6,
    newlyDisconnectedPairs: 0
  });
  // Masking the two clinic approaches leaves the shelter reachable and disconnects the clinic.
  expect(referenceAccessibility([2, 4]).costs).toEqual([3, Infinity, Infinity]);
  const {topology} = createFloodJourneyInputs();
  expect([...topology.offsets]).toEqual([0, 2, 3, 3, 4, 5, 5, 6]);
  expect([...topology.neighbors]).toEqual([1, 3, 2, 4, 2, 5]);
});

it('rejects an invalid peak sample before valid drawdown can overwrite its validity', async () => {
  const valid = new Uint32Array(FLOOD_CELL_COUNT).fill(31);
  const invalidPeak = valid.slice();
  invalidPeak[8] = 0;
  const submitted: number[] = [];
  async function recordHistory() {
    for (const [stepIndex, validity] of [valid, valid, invalidPeak, valid].entries()) {
      await submitFloodRecordSample(
        () => {
          submitted.push(stepIndex);
        },
        async () => validity,
        stepIndex
      );
    }
  }
  await expect(recordHistory()).rejects.toThrow(
    'flood-journey record sample 2 validity must certify all 5 measurements in every cell'
  );
  expect(submitted).toEqual([0, 1, 2]);
});

it('keeps the peer join reader alive until it finishes after a failure', async () => {
  const failure = new Error('building join failed');
  let finishRoadRead = () => {};
  const roadStatus = new Promise<void>(resolve => {
    finishRoadRead = () => resolve();
  });
  let failed = false;
  const outcome = readFloodExposurePairs(
    async () => {
      throw failure;
    },
    async () => {
      await roadStatus;
      return [{sourceRow: 0, polygonRow: 0}];
    }
  ).catch(error => {
    failed = true;
    throw error;
  });
  const rejection = expect(outcome).rejects.toBe(failure);
  await new Promise<void>(resolve => setTimeout(resolve, 0));
  const failedBeforeRoadFinished = failed;
  finishRoadRead();
  await rejection;
  expect(failedBeforeRoadFinished).toBe(false);
});

it.each([
  'runoff',
  'HAND'
] as const)('refuses a %s extent with multiple simultaneous road closures', async mode => {
  // Validation precedes graph construction and never needs a GPU.
  const resources = new SpatialAnalysisResources({} as Device, 'flood-journey-test');
  try {
    const rows = [0, 1];
    const {topology} = createFloodJourneyInputs();
    await expect(
      runFloodRouting(
        resources,
        topology,
        mode === 'runoff' ? rows : [],
        mode === 'HAND' ? rows : []
      )
    ).rejects.toThrow(
      `flood-journey ${mode} road closure count must be at most 1 for this directed-crossing fixture`
    );
  } finally {
    resources.destroy();
  }
});
