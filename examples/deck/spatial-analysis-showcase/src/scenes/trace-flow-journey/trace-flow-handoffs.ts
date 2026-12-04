// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  computeNetworkCostTableOnCPU,
  getGPUFlowPairKey,
  GPU_FLOW_AGGREGATION_NO_ZONE,
  GPU_MAP_MATCHING_NONE
} from '@luma-contributors/analysis/gpu-network';
import {
  TRACE_FLOW_DESTINATIONS,
  TRACE_FLOW_JOURNEY_ID,
  TRACE_FLOW_ORIGINS,
  type prepareTraceFlowJourney
} from './trace-flow-data';

type PreparedJourney = ReturnType<typeof prepareTraceFlowJourney>;

/** Compact the one-shot cleaned rows without losing the Arrow source row or a track boundary. */
export function compactTraceFlowObservations(
  observations: PreparedJourney['observations'],
  outlierFlags: Uint32Array
) {
  const {positions, sourceRows, trackOffsets} = observations;
  validateRequirement(
    TRACE_FLOW_JOURNEY_ID,
    outlierFlags.length === sourceRows.length,
    'outlierFlags must contain one word per prepared observation'
  );
  const retainedPositions: number[] = [];
  const retainedSourceRows: number[] = [];
  const retainedOffsets = new Uint32Array(trackOffsets.length);
  for (let track = 0; track + 1 < trackOffsets.length; track++) {
    for (let row = trackOffsets[track]; row < trackOffsets[track + 1]; row++) {
      if (outlierFlags[row] !== 0) continue;
      retainedPositions.push(positions[2 * row], positions[2 * row + 1]);
      retainedSourceRows.push(sourceRows[row]);
    }
    retainedOffsets[track + 1] = retainedSourceRows.length;
  }
  return {
    positions: Float32Array.from(retainedPositions),
    sourceRows: Uint32Array.from(retainedSourceRows),
    trackOffsets: retainedOffsets
  };
}

/** Emit a single trip from the endpoint edges of a continuous, fully matched walk. */
export function deriveTraceFlowTrips(
  journey: PreparedJourney,
  trackOffsets: Uint32Array,
  matchedEdges: Uint32Array,
  breaks: Uint32Array
) {
  validateRequirement(
    TRACE_FLOW_JOURNEY_ID,
    matchedEdges.length === trackOffsets[trackOffsets.length - 1] &&
      breaks.length === matchedEdges.length,
    'matchedEdges and breaks must contain one word per cleaned observation'
  );
  const trackCount = trackOffsets.length - 1;
  const originZoneIds = new Uint32Array(trackCount).fill(GPU_FLOW_AGGREGATION_NO_ZONE);
  const destinationZoneIds = new Uint32Array(trackCount).fill(GPU_FLOW_AGGREGATION_NO_ZONE);
  const mask = new Uint32Array(trackCount);
  const sourceEdge = (slot: number) => journey.originalEdges[journey.edgeSourceRows[slot]];
  let count = 0;
  for (let track = 0; track < trackCount; track++) {
    const start = trackOffsets[track];
    const end = trackOffsets[track + 1];
    if (end - start < 2) continue;
    let continuous = true;
    for (let row = start; row < end; row++) {
      if (breaks[row] !== 0 || matchedEdges[row] >= journey.edgeSourceRows.length) {
        continuous = false;
        break;
      }
    }
    if (!continuous) continue;
    originZoneIds[track] = sourceEdge(matchedEdges[start]).from;
    destinationZoneIds[track] = sourceEdge(matchedEdges[end - 1]).to;
    mask[track] = 1;
    count++;
  }
  return {originZoneIds, destinationZoneIds, mask, count, excludedCount: trackCount - count};
}

/** Make the fixed four-cell support explicit, including a possible observed zero. */
export function prepareTraceFlowModel(
  journey: PreparedJourney,
  pairIds: Uint32Array,
  flowCounts: Uint32Array,
  tripCount: number
) {
  const nodeCount = journey.nodeCoordinates.length;
  const costTable = computeNetworkCostTableOnCPU(
    // NaN disables the cutoff. Negative edge costs still close those edges.
    {topology: journey.topology, costLimit: Float32Array.of(Number.NaN)},
    {capacity: nodeCount * nodeCount}
  );
  validateRequirement(
    TRACE_FLOW_JOURNEY_ID,
    costTable.complete[0] === 1,
    'OD cost table must be complete'
  );
  const aggregateCounts = new Map<number, number>();
  for (const [row, pairId] of pairIds.entries()) aggregateCounts.set(pairId, flowCounts[row]);
  const origins: number[] = [];
  const destinations: number[] = [];
  const destinationNodes: number[] = [];
  const flows: number[] = [];
  const covariate: number[] = [];
  for (const [originSlot, origin] of TRACE_FLOW_ORIGINS.entries()) {
    const start = costTable.offsets[origin];
    const end = costTable.offsets[origin + 1];
    const reachable = costTable.targets.subarray(start, end);
    for (const [destinationSlot, destination] of TRACE_FLOW_DESTINATIONS.entries()) {
      const localCostRow = reachable.indexOf(destination);
      validateRequirement(
        TRACE_FLOW_JOURNEY_ID,
        localCostRow >= 0,
        `OD support must contain a finite route from node ${origin} to node ${destination}`
      );
      const pairId = getGPUFlowPairKey(origin, destination, nodeCount);
      origins.push(originSlot);
      destinations.push(destinationSlot);
      destinationNodes.push(destination);
      flows.push(aggregateCounts.get(pairId) ?? 0);
      covariate.push(costTable.costs[start + localCostRow]);
    }
  }
  validateRequirement(
    TRACE_FLOW_JOURNEY_ID,
    flows.reduce((sum, flow) => sum + flow, 0) === tripCount,
    'OD support must account for every accepted walk'
  );
  return {
    originNodes: Uint32Array.from(TRACE_FLOW_ORIGINS),
    origins: Uint32Array.from(origins),
    destinations: Uint32Array.from(destinations),
    destinationNodes: Uint32Array.from(destinationNodes),
    flows: Float32Array.from(flows),
    covariate: Float32Array.from(covariate)
  };
}

/** Keep one durable row per original edge ID, including edges with a zero in either column. */
export function joinTraceFlowEdgeVolumes(
  journey: PreparedJourney,
  observed: Uint32Array,
  assigned: Float32Array
) {
  const edgeCount = journey.originalEdges.length;
  const observedVolume = new Uint32Array(edgeCount);
  const assignedVolume = new Float32Array(edgeCount);
  for (const [slot, row] of journey.edgeSourceRows.entries()) {
    observedVolume[row] = observed[slot];
    assignedVolume[row] = assigned[slot];
  }
  return {
    edgeIds: Uint32Array.from(journey.originalEdges, edge => edge.id),
    observedVolume,
    assignedVolume
  };
}

export function getTraceFlowMatchedEdgeIds(journey: PreparedJourney, matchedEdges: Uint32Array) {
  return Uint32Array.from(matchedEdges, slot =>
    slot === GPU_MAP_MATCHING_NONE
      ? GPU_MAP_MATCHING_NONE
      : journey.originalEdges[journey.edgeSourceRows[slot]].id
  );
}
