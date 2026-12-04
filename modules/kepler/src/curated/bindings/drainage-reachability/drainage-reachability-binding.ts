// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGallopingSearch} from '@luma.gl/graph/gpu-core';
import {createWGSLKernelNode, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  GPUNetworkReachability,
  GPURiverReaches,
  GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
  GPU_NETWORK_REACHABILITY_NONE
} from '@luma-contributors/analysis/gpu-network';
import type {CatalogOperationBinding} from '../../../analysis/catalog-binding-types';
import {withCatalogGpuSession} from '../../../analysis/catalog-gpu-session';
import {MAXIMUM_DRAINAGE_CELLS} from '../curated-drainage-network-binding';
import {
  DEFAULT_REACHABILITY_ITERATIONS,
  DRAINAGE_REACHABILITY_ID,
  prepareDrainageReachability,
  publishDrainageReachability
} from './drainage-reachability-data';

const CONTRIBUTORS = ['GPURiverReaches', 'GPUNetworkReachability'] as const;

export const CURATED_DRAINAGE_REACHABILITY_BINDING: CatalogOperationBinding = {
  id: DRAINAGE_REACHABILITY_ID,
  title: 'Trace downstream stream reaches',
  domain: 'network',
  summary: 'Find directed downstream reaches from a headwater, junction or outlet raster cell.',
  capabilityIds: ['gpu-network', 'terrain-hydrology'],
  contributorNames: CONTRIBUTORS,
  gpuContributorNames: CONTRIBUTORS,
  engine: 'gpu',
  inputs: [
    {
      name: 'reaches',
      label: 'Drainage reach topology',
      dataKind: 'table',
      accepts: [],
      maximumFeatures: MAXIMUM_DRAINAGE_CELLS + 1,
      maximumVertices: 0
    }
  ],
  parameters: [
    {
      name: 'startCell',
      label: 'Starting raster cell index',
      kind: 'integer',
      minimum: 0,
      maximum: MAXIMUM_DRAINAGE_CELLS - 1
    },
    {
      name: 'nodeCapacity',
      label: 'CSR node capacity (0 uses the input bound)',
      kind: 'integer',
      minimum: 0,
      maximum: MAXIMUM_DRAINAGE_CELLS,
      defaultValue: 0
    },
    {
      name: 'edgeCapacity',
      label: 'CSR edge capacity (0 uses the input row count)',
      kind: 'integer',
      minimum: 0,
      maximum: MAXIMUM_DRAINAGE_CELLS,
      defaultValue: 0
    },
    {
      name: 'maximumIterations',
      label: 'Maximum reachability iterations',
      kind: 'integer',
      minimum: 1,
      maximum: GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
      defaultValue: DEFAULT_REACHABILITY_ITERATIONS
    }
  ],
  outputs: [
    {
      tableId: 'reachable-reaches',
      label: 'Downstream reachable reaches',
      geometry: 'none',
      identityColumns: ['source_reach_id'],
      maximumRows: MAXIMUM_DRAINAGE_CELLS
    },
    {
      tableId: 'reachability-status',
      label: 'Downstream reachability status',
      geometry: 'none',
      identityColumns: ['start_cell'],
      maximumRows: 1
    }
  ],
  cleanup:
    'One catalog GPU session owns the CSR, traversal and readbacks through completion. Workflow outputs are plain tables.',
  declaredBehavior: [
    'Connect the reach-topology output of Extract drainage reach topology. Its header retains extraction evidence for an empty topology.',
    'The original reach count and content identity must verify before the search can certify a drainage result.',
    'Start cells use row-major indices from the drainage grid. Each downstream edge retains its original source reach ID.',
    'Capacity loss, a missing start or an unconverged search publishes a status row and withholds reach rows.'
  ],
  limitation:
    'One complete planar D8 grid and one starting reach endpoint. A start at an outlet can have zero outgoing reaches.',
  async runDataGpu({device, signal}, inputs, parameters) {
    signal?.throwIfAborted();
    const prepared = prepareDrainageReachability(inputs, parameters);
    if (!prepared.sourceComplete || prepared.sourceReachIds.length === 0) {
      return {...publishDrainageReachability(prepared), dispatchedContributors: []};
    }
    const {cellCount, startCell, sourceCells, targetCells, lengths, nodeCapacity, edgeCapacity} =
      prepared;
    return withCatalogGpuSession(device, DRAINAGE_REACHABILITY_ID, async session => {
      const {graph} = session;
      const scalar = (name: string) => session.output(name, 'uint32', 1);
      // The producer publishes only after all drainage stages pass. Preparation verifies the
      // supplied certificate and the entire accepted reach snapshot before creating the graph.
      const noSourceLoss = session.input('no-source-loss', Uint32Array.of(0), 'uint32');
      const sourceComplete = session.input(
        'source-complete',
        Uint32Array.of(Number(prepared.sourceComplete)),
        'uint32'
      );
      const offsets = session.output('offsets', 'uint32', nodeCapacity + 1);
      const neighbors = session.output('neighbors', 'uint32', edgeCapacity);
      const weights = session.output('weights', 'float32', edgeCapacity);
      const reachIds = session.output('reach-ids', 'uint32', edgeCapacity);
      const cellIds = session.output('cell-ids', 'uint32', nodeCapacity);
      const nodeCount = scalar('node-count');
      const requiredNodeCount = scalar('required-node-count');
      const nodeOverflow = scalar('node-overflow');
      const edgeCount = scalar('edge-count');
      const requiredEdgeCount = scalar('required-edge-count');
      const overflow = scalar('overflow');
      const candidateOverflow = scalar('candidate-overflow');
      const unresolvedCount = scalar('unresolved-count');
      const invalidCount = scalar('invalid-count');
      const complete = scalar('topology-complete');
      const topology = {offsets: offsets.view, neighbors: neighbors.view, weights: weights.view};
      graph.add(
        new GPURiverReaches({
          cellCount,
          reaches: {
            sourceCells: session.input('source-cells', sourceCells, 'uint32'),
            targetCells: session.input('target-cells', targetCells, 'uint32'),
            lengths: session.input('lengths', lengths, 'float32'),
            reachCount: session.input(
              'source-reach-count',
              Uint32Array.of(prepared.originalReachCount),
              'uint32'
            ),
            status: {overflow: noSourceLoss, complete: sourceComplete},
            unresolvedCount: noSourceLoss
          },
          output: {
            topology,
            reachIds: reachIds.view,
            nodes: {
              cellIds: cellIds.view,
              status: {
                count: nodeCount.view,
                requiredCount: requiredNodeCount.view,
                overflow: nodeOverflow.view
              }
            },
            status: {
              count: edgeCount.view,
              requiredCount: requiredEdgeCount.view,
              overflow: overflow.view,
              candidateOverflow: candidateOverflow.view,
              unresolvedCount: unresolvedCount.view,
              invalidCount: invalidCount.view,
              complete: complete.view
            }
          }
        })
      );
      const startNode = scalar('start-node');
      const startCellView = session.input('start-cell', Uint32Array.of(startCell), 'uint32');
      const searchSegment = session.output('start-search-segment', 'uint32', 4);
      const searchPosition = scalar('start-search-position');
      const searchErrors = scalar('start-search-errors');
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'describe-drainage-start-search',
          operation: DRAINAGE_REACHABILITY_ID,
          invocationCount: 1,
          bindings: [
            {name: 'nodeCount', view: nodeCount.view, type: 'u32', access: 'read'},
            {name: 'segment', view: searchSegment.view, type: 'u32', access: 'read_write'}
          ],
          // One [value offset, value count, query offset, query count] record.
          body: `
segment[segmentOffset] = 0u;
segment[segmentOffset + 1u] = nodeCount[nodeCountOffset];
segment[segmentOffset + 2u] = 0u;
segment[segmentOffset + 3u] = 1u;`
        })
      );
      graph.add(
        new GPUGallopingSearch({
          id: 'find-drainage-start',
          values: cellIds.view,
          queries: startCellView,
          segments: searchSegment.view,
          maximumQueryCount: 1,
          queriesPerTile: 1,
          output: searchPosition.view,
          validationErrors: searchErrors.view
        })
      );
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'resolve-drainage-start',
          operation: DRAINAGE_REACHABILITY_ID,
          invocationCount: 1,
          bindings: [
            {name: 'cellIds', view: cellIds.view, type: 'u32', access: 'read'},
            {name: 'nodeCount', view: nodeCount.view, type: 'u32', access: 'read'},
            {name: 'startCell', view: startCellView, type: 'u32', access: 'read'},
            {name: 'position', view: searchPosition.view, type: 'u32', access: 'read'},
            {name: 'searchErrors', view: searchErrors.view, type: 'u32', access: 'read'},
            {name: 'startNode', view: startNode.view, type: 'u32', access: 'read_write'}
          ],
          body: `
let row = position[positionOffset];
var found = ${GPU_NETWORK_REACHABILITY_NONE}u;
if (searchErrors[searchErrorsOffset] == 0u && row < nodeCount[nodeCountOffset]) {
  if (cellIds[cellIdsOffset + row] == startCell[startCellOffset]) { found = row; }
}
startNode[startNodeOffset] = found;`
        })
      );
      const costs = session.output('costs', 'float32', nodeCapacity);
      const inputIncomplete = scalar('input-incomplete');
      const converged = scalar('converged');
      const iterationCount = scalar('iteration-count');
      const iterationLimitReached = scalar('iteration-limit-reached');
      graph.add(
        new GPUNetworkReachability({
          topology: {...topology, status: {complete: complete.view}},
          startNodes: startNode.view,
          maximumIterations: prepared.maximumIterations,
          output: {
            costs: costs.view,
            status: {
              inputIncomplete: inputIncomplete.view,
              converged: converged.view,
              iterationCount: iterationCount.view,
              iterationLimitReached: iterationLimitReached.view
            }
          }
        })
      );

      await session.compile(signal);
      session.run(signal);
      const readbacks = [
        session.readUint32(offsets),
        session.readUint32(reachIds),
        session.readFloat32(costs),
        session.readScalar(startNode),
        session.readScalar(nodeCount),
        session.readScalar(requiredNodeCount),
        session.readScalar(nodeOverflow),
        session.readScalar(edgeCount),
        session.readScalar(requiredEdgeCount),
        session.readScalar(overflow),
        session.readScalar(candidateOverflow),
        session.readScalar(unresolvedCount),
        session.readScalar(invalidCount),
        session.readScalar(complete),
        session.readScalar(inputIncomplete),
        session.readScalar(converged),
        session.readScalar(iterationCount),
        session.readScalar(iterationLimitReached),
        session.readScalar(searchErrors)
      ] as const;
      try {
        const [
          offsetValues,
          reachIdValues,
          costValues,
          startNodeValue,
          nodeCountValue,
          requiredNodeCountValue,
          nodeOverflowValue,
          edgeCountValue,
          requiredEdgeCountValue,
          overflowValue,
          candidateOverflowValue,
          unresolvedCountValue,
          invalidCountValue,
          completeValue,
          inputIncompleteValue,
          convergedValue,
          iterationCountValue,
          iterationLimitReachedValue,
          searchErrorValue
        ] = await Promise.all(readbacks);
        signal?.throwIfAborted();
        validateRequirement(
          DRAINAGE_REACHABILITY_ID,
          searchErrorValue === 0,
          'startCell lookup requires valid GPU segment ranges and queries'
        );
        return publishDrainageReachability(prepared, {
          offsets: offsetValues,
          reachIds: reachIdValues,
          costs: costValues,
          startNode: startNodeValue,
          nodeStatus: {
            count: nodeCountValue,
            requiredCount: requiredNodeCountValue,
            overflow: nodeOverflowValue
          },
          topologyStatus: {
            count: edgeCountValue,
            requiredCount: requiredEdgeCountValue,
            overflow: overflowValue,
            candidateOverflow: candidateOverflowValue,
            unresolvedCount: unresolvedCountValue,
            invalidCount: invalidCountValue,
            complete: completeValue
          },
          searchStatus: {
            inputIncomplete: inputIncompleteValue,
            converged: convergedValue,
            iterationCount: iterationCountValue,
            iterationLimitReached: iterationLimitReachedValue
          }
        });
      } finally {
        // A rejected readback must not retire buffers that pending reads are still using.
        await Promise.allSettled(readbacks);
      }
    });
  }
};
