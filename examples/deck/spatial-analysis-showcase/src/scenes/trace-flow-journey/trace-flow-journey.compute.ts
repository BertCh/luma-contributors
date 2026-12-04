// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUMapMatchingParameterValues,
  GPUFlowAggregation,
  GPUMapMatchedEdgeVolumes,
  GPUMapMatching,
  GPUTrafficAssignment
} from '@luma-contributors/analysis/gpu-network';
import {
  getGPUTrajectoryOutlierFlagsParameterValues,
  GPUSpatialInteraction,
  GPUTrajectoryOutlierFlags
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  prepareTraceFlowJourney,
  TRACE_FLOW_COEFFICIENTS,
  TRACE_FLOW_DESTINATIONS,
  TRACE_FLOW_JOURNEY_ID,
  TRACE_FLOW_MAXIMUM_SPEED,
  type TraceFlowFixture
} from './trace-flow-data';
import {
  compactTraceFlowObservations,
  deriveTraceFlowTrips,
  getTraceFlowMatchedEdgeIds,
  joinTraceFlowEdgeVolumes,
  prepareTraceFlowModel
} from './trace-flow-handoffs';

// Each fixed walk uses at most three edges. Leave room for disjoint runs and their separator.
const TRAVERSED_EDGE_CAPACITY = 8;
// Four potential OD cells at a maximum load of one half in the hash table.
const PAIR_CAPACITY = 8;
const FIT_TOLERANCE = 1e-6;

function makeTraceFlowStage(
  device: Device,
  resources: SpatialAnalysisResources,
  name: string,
  signal: AbortSignal | undefined
) {
  const graph = new GPUCommandGraph<undefined>(device, {id: `${TRACE_FLOW_JOURNEY_ID}-${name}`});
  const borrow = createGraphBufferImporter(graph);
  const column = <Format extends 'uint32' | 'float32'>(
    label: string,
    format: Format,
    length = 1
  ) => {
    const buffer = resources.createBuffer(`${name}-${label}`, length * 4);
    return {
      buffer,
      view: borrow(buffer, format, length),
      read: () => readPackedBuffer(buffer, 0, format, length)
    };
  };
  const submit = async () => {
    signal?.throwIfAborted();
    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    submitGraph(device, compiled);
  };
  return {graph, borrow, column, submit};
}

/** Run the original walks once and return owned host columns with input edge and fix identities. */
export async function runTraceFlowJourney(
  device: Device,
  signal?: AbortSignal,
  scenario: TraceFlowFixture = 'all-walks'
) {
  signal?.throwIfAborted();
  const journey = prepareTraceFlowJourney(scenario);
  const resources = new SpatialAnalysisResources(device, TRACE_FLOW_JOURNEY_ID);
  try {
    const observations = journey.observations;
    const trackCount = observations.trackIds.length;
    const edgeCount = journey.edgeSourceRows.length;
    const nodeCount = journey.nodeCoordinates.length;
    const trackOffsets = resources.createBuffer('track-offsets', observations.trackOffsets);
    const networkOffsets = resources.createBuffer('network-offsets', journey.topology.offsets);
    const neighbors = resources.createBuffer('neighbors', journey.topology.neighbors);

    const cleaning = makeTraceFlowStage(device, resources, 'cleaning', signal);
    const outlierFlags = cleaning.column('outlier-flags', 'uint32', observations.sourceRows.length);
    cleaning.graph.add(
      new GPUTrajectoryOutlierFlags({
        positions: cleaning.borrow(
          resources.createBuffer('positions', observations.positions),
          'float32x2'
        ),
        timestamps: cleaning.borrow(
          resources.createBuffer('timestamps', observations.timeWords),
          'uint32x2'
        ),
        trackOffsets: cleaning.borrow(trackOffsets, 'uint32'),
        temporalContext: observations.timeWordsTemporalContext,
        spatialContext: observations.spatialContext,
        parameters: cleaning.borrow(
          resources.createBuffer(
            'cleaning-parameters',
            getGPUTrajectoryOutlierFlagsParameterValues({maximumSpeed: TRACE_FLOW_MAXIMUM_SPEED})
          ),
          'float32'
        ),
        output: {flags: outlierFlags.view}
      })
    );
    await cleaning.submit();
    const flags = await outlierFlags.read();
    const cleaned = compactTraceFlowObservations(observations, flags);

    const matching = makeTraceFlowStage(device, resources, 'matching', signal);
    const matchedEdges = matching.column('matched-edges', 'uint32', cleaned.sourceRows.length);
    const breaks = matching.column('breaks', 'uint32', cleaned.sourceRows.length);
    const traversedEdges = matching.column(
      'traversed-edges',
      'uint32',
      trackCount * TRAVERSED_EDGE_CAPACITY
    );
    const traversalCounts = matching.column('traversal-counts', 'uint32', trackCount);
    const traversalOverflow = matching.column('traversal-overflow', 'uint32');
    const traversalCandidateOverflow = matching.column('traversal-candidate-overflow', 'uint32');
    const observed = matching.column('observed-volume', 'uint32', edgeCount);
    const observedCandidateOverflow = matching.column('observed-candidate-overflow', 'uint32');
    const traversals = {
      edges: traversedEdges.view,
      counts: traversalCounts.view,
      status: {overflow: traversalOverflow.view, candidateOverflow: traversalCandidateOverflow.view}
    };
    matching.graph.add(
      new GPUMapMatching({
        positions: matching.borrow(
          resources.createBuffer('cleaned-positions', cleaned.positions),
          'float32x2'
        ),
        trackOffsets: matching.borrow(
          resources.createBuffer('cleaned-offsets', cleaned.trackOffsets),
          'uint32'
        ),
        spatialContext: observations.spatialContext,
        topology: {
          offsets: matching.borrow(networkOffsets, 'uint32'),
          neighbors: matching.borrow(neighbors, 'uint32'),
          nodePositions: matching.borrow(
            resources.createBuffer('node-positions', journey.nodePositions),
            'float32x2'
          )
        },
        parameters: matching.borrow(
          resources.createBuffer(
            'matching-parameters',
            getGPUMapMatchingParameterValues({sigma: 2, beta: 8, searchRadius: 6})
          ),
          'float32'
        ),
        bounds: {minimum: [-20, -100], maximum: [230, 205]},
        cellSize: 20,
        routeNodeBudget: 8,
        traversedEdgeCapacity: TRAVERSED_EDGE_CAPACITY,
        output: {matchedEdges: matchedEdges.view, breaks: breaks.view, traversedEdges: traversals}
      })
    );
    matching.graph.add(
      new GPUMapMatchedEdgeVolumes({
        traversedEdges: traversals,
        trackCount,
        traversedEdgeCapacity: TRAVERSED_EDGE_CAPACITY,
        edgeCount,
        output: {
          edgeVolumes: observed.view,
          status: {candidateOverflow: observedCandidateOverflow.view}
        }
      })
    );
    await matching.submit();
    const [edgeSlots, breakFlags, observedVolumes, [candidateOverflow]] = await Promise.all([
      matchedEdges.read(),
      breaks.read(),
      observed.read(),
      observedCandidateOverflow.read()
    ]);
    validateRequirement(
      TRACE_FLOW_JOURNEY_ID,
      candidateOverflow === 0,
      'matching and observed edge volume status must report zero candidateOverflow'
    );
    const trips = deriveTraceFlowTrips(journey, cleaned.trackOffsets, edgeSlots, breakFlags);

    const aggregation = makeTraceFlowStage(device, resources, 'aggregation', signal);
    const pairIds = aggregation.column('pair-ids', 'uint32', PAIR_CAPACITY);
    const flowCounts = aggregation.column('flow-counts', 'uint32', PAIR_CAPACITY);
    const count = aggregation.column('count', 'uint32');
    const requiredCount = aggregation.column('required-count', 'uint32');
    const overflow = aggregation.column('overflow', 'uint32');
    const pairOverflow = aggregation.column('pair-overflow', 'uint32');
    aggregation.graph.add(
      new GPUFlowAggregation({
        zones: {kind: 'ids', zoneCount: nodeCount},
        originZoneIds: aggregation.borrow(
          resources.createBuffer('trip-origins', trips.originZoneIds),
          'uint32'
        ),
        destinationZoneIds: aggregation.borrow(
          resources.createBuffer('trip-destinations', trips.destinationZoneIds),
          'uint32'
        ),
        mask: aggregation.borrow(resources.createBuffer('trip-mask', trips.mask), 'uint32'),
        pairCapacity: PAIR_CAPACITY,
        output: {
          ids: pairIds.view,
          flowCounts: flowCounts.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            pairOverflow: pairOverflow.view
          }
        }
      })
    );
    await aggregation.submit();
    const [
      ids,
      aggregatedCounts,
      [pairCount],
      [requiredPairCount],
      [outputOverflow],
      [hashOverflow]
    ] = await Promise.all([
      pairIds.read(),
      flowCounts.read(),
      count.read(),
      requiredCount.read(),
      overflow.read(),
      pairOverflow.read()
    ]);
    validateRequirement(
      TRACE_FLOW_JOURNEY_ID,
      pairCount <= PAIR_CAPACITY &&
        pairCount === requiredPairCount &&
        outputOverflow === 0 &&
        hashOverflow === 0,
      'OD aggregation must retain every pair within pairCapacity'
    );
    const model = prepareTraceFlowModel(
      journey,
      ids.subarray(0, pairCount),
      aggregatedCounts.subarray(0, pairCount),
      trips.count
    );

    const fitting = makeTraceFlowStage(device, resources, 'fitting', signal);
    const originSlots = resources.createBuffer('origin-slots', model.origins);
    const predictions = fitting.column('predictions', 'float32', model.flows.length);
    const summary = fitting.column('summary', 'float32', 4);
    const fitStatus = fitting.column('status', 'uint32');
    const candidates = fitting.column('candidates', 'float32', TRACE_FLOW_COEFFICIENTS.length * 4);
    fitting.graph.add(
      new GPUSpatialInteraction({
        origins: fitting.borrow(originSlots, 'uint32'),
        destinations: fitting.borrow(
          resources.createBuffer('destination-slots', model.destinations),
          'uint32'
        ),
        originCount: model.originNodes.length,
        destinationCount: TRACE_FLOW_DESTINATIONS.length,
        flows: fitting.borrow(resources.createBuffer('observed-demand', model.flows), 'float32'),
        covariate: fitting.borrow(
          resources.createBuffer('shortest-path-costs', model.covariate),
          'float32'
        ),
        constraint: 'doubly',
        coefficients: TRACE_FLOW_COEFFICIENTS,
        maximumIterations: 128,
        tolerance: FIT_TOLERANCE,
        output: {
          predictions: predictions.view,
          summary: summary.view,
          status: fitStatus.view,
          candidates: candidates.view
        }
      })
    );
    await fitting.submit();
    const [fitCode] = await fitStatus.read();
    validateRequirement(
      TRACE_FLOW_JOURNEY_ID,
      fitCode === 0,
      `spatial interaction fit status must be 0 before assignment; received ${fitCode}`
    );

    const assignment = makeTraceFlowStage(device, resources, 'assignment', signal);
    const assigned = assignment.column('assigned-volume', 'float32', edgeCount);
    const loaded = assignment.column('loaded-demand', 'float32');
    const unreachable = assignment.column('unreachable-demand', 'float32');
    const unresolved = assignment.column('unresolved-demand', 'float32');
    const complete = assignment.column('complete', 'uint32');
    const converged = assignment.column('converged', 'uint32');
    const iterationLimitReached = assignment.column('iteration-limit-reached', 'uint32');
    const invalidCount = assignment.column('invalid-count', 'uint32');
    const unresolvedCount = assignment.column('unresolved-count', 'uint32');
    const numericalOverflow = assignment.column('numerical-overflow', 'uint32');
    assignment.graph.add(
      new GPUTrafficAssignment({
        topology: {
          offsets: assignment.borrow(networkOffsets, 'uint32'),
          neighbors: assignment.borrow(neighbors, 'uint32'),
          weights: assignment.borrow(
            resources.createBuffer('travel-costs', journey.topology.weights),
            'float32'
          )
        },
        originNodes: assignment.borrow(
          resources.createBuffer('origin-nodes', model.originNodes),
          'uint32'
        ),
        origins: assignment.borrow(originSlots, 'uint32'),
        destinations: assignment.borrow(
          resources.createBuffer('destination-nodes', model.destinationNodes),
          'uint32'
        ),
        flows: assignment.borrow(predictions.buffer, 'float32', model.flows.length),
        maximumIterations: 16,
        maximumPathLength: nodeCount - 1,
        output: {
          edgeVolumes: assigned.view,
          totalLoadedDemand: loaded.view,
          unreachableDemand: unreachable.view,
          unresolvedDemand: unresolved.view,
          status: {
            complete: complete.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            invalidCount: invalidCount.view,
            unresolvedCount: unresolvedCount.view,
            numericalOverflow: numericalOverflow.view
          }
        }
      })
    );
    await assignment.submit();
    const [
      assignedVolumes,
      fitted,
      fitSummary,
      candidateSummary,
      [loadedDemand],
      [unreachableDemand],
      [unresolvedDemand],
      [completeFlag],
      [convergedFlag],
      [limitFlag],
      [invalidRows],
      [unresolvedRows],
      [overflowFlag]
    ] = await Promise.all([
      assigned.read(),
      predictions.read(),
      summary.read(),
      candidates.read(),
      loaded.read(),
      unreachable.read(),
      unresolved.read(),
      complete.read(),
      converged.read(),
      iterationLimitReached.read(),
      invalidCount.read(),
      unresolvedCount.read(),
      numericalOverflow.read()
    ]);
    signal?.throwIfAborted();
    validateRequirement(
      TRACE_FLOW_JOURNEY_ID,
      completeFlag === 1 && unreachableDemand === 0,
      'assignment must report complete with zero unreachableDemand'
    );

    return {
      journey,
      cleaning: {flags, sourceRows: cleaned.sourceRows, trackOffsets: cleaned.trackOffsets},
      matching: {
        edgeIds: getTraceFlowMatchedEdgeIds(journey, edgeSlots),
        breaks: breakFlags,
        candidateOverflow
      },
      trips,
      od: {
        ...model,
        fitted,
        pairCount,
        requiredCount: requiredPairCount,
        overflow: outputOverflow,
        pairOverflow: hashOverflow
      },
      fit: {status: fitCode, summary: fitSummary, candidates: candidateSummary},
      assignment: {
        totalLoadedDemand: loadedDemand,
        unreachableDemand,
        unresolvedDemand,
        status: {
          complete: completeFlag,
          converged: convergedFlag,
          iterationLimitReached: limitFlag,
          invalidCount: invalidRows,
          unresolvedCount: unresolvedRows,
          numericalOverflow: overflowFlag
        }
      },
      edges: joinTraceFlowEdgeVolumes(journey, observedVolumes, assignedVolumes)
    };
  } finally {
    resources.destroy();
  }
}
