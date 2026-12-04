// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  GPULinkClosureCriticality,
  GPUNetworkCostMatrix
} from '@luma-contributors/analysis/gpu-network';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import type {SpatialAnalysisResources} from '../../engine/resources';
import {FLOOD_FIXTURE, FLOOD_JOURNEY_ID, type createFloodJourneyInputs} from './flood-journey-data';
import {createFloodJourneyGraph} from './flood-journey-graph';

const MAXIMUM_ROUTING_ITERATIONS = 16;

type RoutingScenario = {
  costs: Float32Array;
  reachableDemandDelta: number;
  finiteCostDelta: number;
  newlyDisconnectedPairs: number;
  complete: number;
};

function getReachableDemand(costs: Float32Array) {
  return FLOOD_FIXTURE.destinations.reduce(
    (sum, destination, row) => sum + (Number.isFinite(costs[row]) ? destination.demand : 0),
    0
  );
}

export async function runFloodRouting(
  resources: SpatialAnalysisResources,
  topology: ReturnType<typeof createFloodJourneyInputs>['topology'],
  runoffClosures: readonly number[],
  handClosures: readonly number[],
  signal?: AbortSignal
) {
  // Each fixture extent can close one directed crossing. Separate candidates compare each
  // extent against the dry baseline. Never treat multiple simultaneous closures as additive.
  for (const [name, rows] of [
    ['runoff', runoffClosures],
    ['HAND', handClosures]
  ] as const) {
    validateRequirement(
      FLOOD_JOURNEY_ID,
      rows.length <= 1,
      `${name} road closure count must be at most 1 for this directed-crossing fixture`
    );
  }
  const candidateRows = [...new Set([...runoffClosures, ...handClosures])];
  const stage = createFloodJourneyGraph(resources, 'baseline', signal);
  const targetCount = FLOOD_FIXTURE.destinations.length;
  const baselineCosts = stage.output('costs', 'float32', targetCount);
  const baselineComplete = stage.output('complete', 'uint32');
  const origins = stage.createBuffer('origins', Uint32Array.of(FLOOD_FIXTURE.origin));
  const destinations = stage.createBuffer(
    'destinations',
    Uint32Array.from(FLOOD_FIXTURE.destinations, row => row.node)
  );
  const network = {
    nodeCount: FLOOD_FIXTURE.nodes.length,
    edgeCount: FLOOD_FIXTURE.roads.length,
    offsets: stage.createBuffer('offsets', topology.offsets),
    neighbors: stage.createBuffer('neighbors', topology.neighbors),
    weights: stage.createBuffer('weights', topology.weights)
  };
  stage.graph.add(
    new GPUNetworkCostMatrix({
      id: 'flood-dry-baseline',
      topology: {
        offsets: stage.borrow(network.offsets, 'uint32'),
        neighbors: stage.borrow(network.neighbors, 'uint32'),
        weights: stage.borrow(network.weights, 'float32')
      },
      startNodes: stage.borrow(origins, 'uint32'),
      targetNodes: stage.borrow(destinations, 'uint32'),
      direction: 'start-to-target',
      laneCount: 1,
      maximumIterations: MAXIMUM_ROUTING_ITERATIONS,
      localIterations: 1,
      output: {costs: baselineCosts.view, status: {converged: baselineComplete.view}}
    })
  );
  const submitBaseline = await stage.compile();
  submitBaseline();
  const [baseline, complete] = await Promise.all([baselineCosts.read(), baselineComplete.read()]);
  signal?.throwIfAborted();
  validateRequirement(
    FLOOD_JOURNEY_ID,
    complete[0] === 1,
    `baseline routes must converge within ${MAXIMUM_ROUTING_ITERATIONS} iterations`
  );

  const withoutClosures: RoutingScenario = {
    costs: baseline,
    reachableDemandDelta: 0,
    finiteCostDelta: 0,
    newlyDisconnectedPairs: 0,
    complete: complete[0]
  };
  const scenarios = new Map<number, RoutingScenario>();
  if (candidateRows.length > 0) {
    const allocate = (name: string, length = 1) =>
      resources.createBuffer(`closure-${name}`, length * 4);
    const allocateCandidate = (edgeRow: number) => {
      const output = (name: string, length = 1) => allocate(`${edgeRow}-${name}`, length);
      return {
        edgeRow: resources.createBuffer(`closure-edge-${edgeRow}`, Uint32Array.of(edgeRow)),
        output: {
          costs: output('costs', targetCount),
          reachableDemandDelta: output('demand-delta'),
          finiteCostDelta: output('time-delta'),
          newlyDisconnectedPairs: output('newly-disconnected'),
          status: {
            complete: output('complete'),
            inputIncomplete: output('input-incomplete'),
            converged: output('converged'),
            iterationLimitReached: output('iteration-limit'),
            invalidCount: output('invalid-count')
          }
        }
      };
    };
    const candidates = candidateRows.map(allocateCandidate);
    const configuration = {
      cellCount: 1,
      maximumIterations: candidates.length,
      binCount: 8,
      thresholdCount: 0
    };
    const lengths = getGPUEnsembleFoldStateLengths(configuration);
    const closure = resources.track(
      new GPULinkClosureCriticality({
        device: resources.device,
        seed: resources.createBuffer('closure-seed', Uint32Array.of(0)),
        topology: network,
        originCount: 1,
        targetCount,
        origins,
        destinations,
        demand: resources.createBuffer(
          'closure-demand',
          Float32Array.from(FLOOD_FIXTURE.destinations, row => row.demand)
        ),
        baseline: {costs: baselineCosts.buffer, complete: baselineComplete.buffer},
        candidates,
        maximumIterations: MAXIMUM_ROUTING_ITERATIONS,
        localIterations: 1,
        fold: {
          binCount: configuration.binCount,
          thresholdCount: configuration.thresholdCount,
          parameters: resources.createBuffer(
            'closure-fold-settings',
            getGPUEnsembleFoldParameterValues(configuration, {
              histogramRange: [-16, 32],
              momentUnitExponent: 0
            })
          ),
          state: {
            moments: allocate('fold-moments', lengths.moments),
            histogram: allocate('fold-histogram', lengths.histogram),
            control: allocate('fold-control', lengths.control),
            parameters: allocate('fold-parameters', lengths.parameters)
          }
        },
        summary: {
          validCount: allocate('valid-count'),
          validity: allocate('validity'),
          minimum: allocate('minimum'),
          maximum: allocate('maximum'),
          mean: allocate('mean'),
          variance: allocate('variance'),
          standardDeviation: allocate('standard-deviation'),
          status: {
            iterationCount: allocate('iteration-count'),
            iterationLimitReached: allocate('iteration-limit'),
            complete: allocate('complete'),
            approximation: allocate('approximation')
          }
        }
      })
    );
    signal?.throwIfAborted();
    closure.submit();
    for (const [index, {output}] of candidates.entries()) {
      const [costs, demandDelta, costDelta, disconnected, certified] = await Promise.all([
        readPackedBuffer(output.costs, 0, 'float32', targetCount),
        readPackedBuffer(output.reachableDemandDelta, 0, 'float32', 1),
        readPackedBuffer(output.finiteCostDelta, 0, 'float32', 1),
        readPackedBuffer(output.newlyDisconnectedPairs, 0, 'uint32', 1),
        readPackedBuffer(output.status.complete, 0, 'uint32', 1)
      ]);
      signal?.throwIfAborted();
      const edgeRow = candidateRows[index];
      validateRequirement(
        FLOOD_JOURNEY_ID,
        certified[0] === 1,
        `closure of directed slot ${edgeRow} must produce complete routes and accessibility metrics`
      );
      scenarios.set(edgeRow, {
        costs,
        reachableDemandDelta: demandDelta[0],
        finiteCostDelta: costDelta[0],
        newlyDisconnectedPairs: disconnected[0],
        complete: certified[0]
      });
    }
  }
  const getScenario = (closedRows: readonly number[]) => {
    const scenario = closedRows.length ? scenarios.get(closedRows[0])! : withoutClosures;
    return {...scenario, reachableDemand: getReachableDemand(scenario.costs)};
  };
  return {
    baseline: {...withoutClosures, reachableDemand: getReachableDemand(baseline)},
    runoff: getScenario(runoffClosures),
    hand: getScenario(handClosures)
  };
}
