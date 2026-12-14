// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {SpatialAnalysisResources} from '../../engine/resources';
import {FLOOD_JOURNEY_ID, createFloodJourneyInputs} from './flood-journey-data';
import {runFloodExposure, type FloodMaskSource} from './flood-journey-exposure';
import {runFloodRouting} from './flood-journey-routing';
import {runFloodStaticStage, runFloodWater} from './flood-journey-water';

/** Carry the matched source rows, which are directed CSR slots, into each closure scenario. */
export async function runFloodJourneyImpact(
  resources: SpatialAnalysisResources,
  topology: ReturnType<typeof createFloodJourneyInputs>['topology'],
  sources: {
    runoff: Extract<FloodMaskSource, {kind: 'runoff'}>;
    hand: Extract<FloodMaskSource, {kind: 'hand'}>;
  },
  signal?: AbortSignal
) {
  const runoff = await runFloodExposure(resources, sources.runoff, signal);
  const hand = await runFloodExposure(resources, sources.hand, signal);
  const closedRows = (exposure: typeof runoff) => [
    ...new Set(exposure.roadPairs.map(pair => pair.sourceRow))
  ];
  const closedEdges = {runoff: closedRows(runoff), hand: closedRows(hand)};
  const routing = await runFloodRouting(
    resources,
    topology,
    closedEdges.runoff,
    closedEdges.hand,
    signal
  );
  return {runoff, hand, closedEdges, routing};
}

/** Runs the fixed flood example on WebGPU and returns owned readback for display or comparison. */
export async function runFloodJourney(device: Device, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const resources = new SpatialAnalysisResources(device, FLOOD_JOURNEY_ID);
  try {
    const inputs = createFloodJourneyInputs();
    const runoff = await runFloodWater(resources, inputs, signal);
    const hand = await runFloodStaticStage(resources, inputs, signal);
    const impact = await runFloodJourneyImpact(
      resources,
      inputs.topology,
      {runoff: {kind: 'runoff', ...runoff}, hand: {kind: 'hand', ...hand}},
      signal
    );
    return {
      runoff: {...runoff.result, ...impact.runoff},
      hand: {...hand.result, ...impact.hand},
      closedEdges: impact.closedEdges,
      routing: impact.routing
    };
  } finally {
    resources.destroy();
  }
}

export type FloodJourneyResult = Awaited<ReturnType<typeof runFloodJourney>>;
