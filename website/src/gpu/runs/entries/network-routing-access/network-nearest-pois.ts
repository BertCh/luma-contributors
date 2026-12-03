// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPUNetworkNearestPOIs} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './network-nearest-pois.parameters';

// Directed branching fixture with a zero-cost arc and two entrances for POI 700.
const OFFSETS = Uint32Array.of(0, 3, 4, 5, 6, 7, 7);
const NEIGHBORS = Uint32Array.of(1, 2, 4, 3, 3, 4, 5);
const COSTS = Float32Array.of(2, 2, 7, 0, 1, 1, 0);
const EDGE_PAIRS = Uint32Array.of(0, 1, 0, 2, 0, 4, 1, 3, 2, 3, 3, 4, 4, 5);
const POI_NODES = Uint32Array.of(1, 3, 2, 4, 5);
const POI_IDS = Uint32Array.of(40, 700, 700, 81, 95);

export default defineOperationRun({
  parameters,
  caption: 'Straight connectors pair the query with its ranked entrances on the directed network.',
  createInputs({world}) {
    const nodes = Float32Array.of(
      0.14 * world.width,
      0.54,
      0.31 * world.width,
      0.83,
      0.33 * world.width,
      0.25,
      0.52 * world.width,
      0.59,
      0.69 * world.width,
      0.38,
      0.85 * world.width,
      0.72
    );
    return {
      nodes,
      entrancePositions: Float32Array.from(
        {length: POI_NODES.length * 2},
        (_, index) => nodes[2 * POI_NODES[index >> 1] + (index % 2)]
      ),
      index: createPointIndex(nodes),
      query: 0
    };
  },
  build(builder, inputs, {neighborCount}) {
    const query = builder.allocate('query-nodes', 'uint32', 1);
    const activeIterations = builder.allocate('active-iterations', 'uint32', 1);
    const rows = builder.allocate('ranked-rows', 'uint32', neighborCount);
    const ids = builder.allocate('ranked-ids', 'uint32', neighborCount);
    const costs = builder.allocate('ranked-costs', 'float32', neighborCount);
    const validity = builder.allocate('rank-validity', 'uint32', neighborCount);
    const converged = builder.allocate('converged', 'uint32', 1);
    builder.graph.add(
      new GPUNetworkNearestPOIs({
        topology: {
          offsets: builder.upload('offsets', 'uint32', OFFSETS).view,
          neighbors: builder.upload('neighbors', 'uint32', NEIGHBORS).view,
          weights: builder.upload('travel-costs', 'float32', COSTS).view
        },
        queryNodes: query.view,
        poiNodes: builder.upload('poi-nodes', 'uint32', POI_NODES).view,
        poiIds: builder.upload('poi-ids', 'uint32', POI_IDS).view,
        neighborCount,
        activeIterations: activeIterations.view,
        maximumIterations: 5,
        localIterations: 1,
        output: {
          poiRows: rows.view,
          poiIds: ids.view,
          costs: costs.view,
          validity: validity.view,
          status: {
            converged: converged.view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    const nodes = builder.upload('nodes', 'float32x2', inputs.nodes);
    const entrances = builder.upload('entrances', 'float32x2', inputs.entrancePositions);
    const rankedPositions = builder.allocate('ranked-positions', 'float32x2', 2 * neighborCount);
    // The first half holds ranked entrances and the second holds their paired query positions.
    // Both endpoints stay offscreen for unfilled ranks.
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'nearest-poi-rank-markers',
          operation: 'NetworkNearestPOIsRunDisplay',
          invocationCount: neighborCount,
          bindings: [
            {name: 'rows', view: rows.view, type: 'u32', access: 'read'},
            {name: 'validity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'query', view: query.view, type: 'u32', access: 'read'},
            {name: 'nodes', view: nodes.view, type: 'f32', access: 'read'},
            {name: 'entrances', view: entrances.view, type: 'f32', access: 'read'},
            {name: 'positions', view: rankedPositions.view, type: 'f32', access: 'read_write'}
          ],
          body: `var entrance = vec2f(-10.0);
var origin = vec2f(-10.0);
if (validity[validityOffset + index] != 0u) {
  let row = entrancesOffset + 2u * rows[rowsOffset + index];
  entrance = vec2f(entrances[row], entrances[row + 1u]);
  let queryRow = nodesOffset + 2u * query[queryOffset];
  origin = vec2f(nodes[queryRow], nodes[queryRow + 1u]);
}
let destination = positionsOffset + 2u * index;
let source = destination + ${2 * neighborCount}u;
positions[destination] = entrance.x;
positions[destination + 1u] = entrance.y;
positions[source] = origin.x;
positions[source + 1u] = origin.y;`
        })
      ]
    });
    return {
      outputs: {
        nodes,
        edges: builder.upload('edges', 'uint32x2', EDGE_PAIRS),
        entrances,
        rankedPositions,
        connectors: builder.upload(
          'rank-connectors',
          'uint32x2',
          Uint32Array.from(
            {length: 2 * neighborCount},
            (_, index) => Math.floor(index / 2) + (index % 2) * neighborCount
          )
        ),
        ranks: builder.upload(
          'ranks',
          'uint32',
          Uint32Array.from({length: 2 * neighborCount}, (_, index) => index % neighborCount)
        ),
        costs,
        ids,
        converged
      },
      update: values => {
        query.write(Uint32Array.of(inputs.query));
        activeIterations.write(Uint32Array.of(values.activeIterations));
      }
    };
  },
  rebuildOn: ['neighborCount'],
  interaction: {
    kind: 'place',
    hint: 'pick an intersection',
    rest: ({inputs, toUnit}) => toUnit([inputs.nodes[0], inputs.nodes[1]]),
    resolve(pointer, {inputs, outputs, peek}) {
      const query = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.query);
      const changed = query !== inputs.query;
      inputs.query = query;
      const costs = peek(outputs.costs);
      const ids = peek(outputs.ids);
      const converged = peek(outputs.converged)?.[0];
      const ranks =
        costs && ids
          ? Array.from(costs, (cost, index) =>
              Number.isFinite(cost) ? `#${index + 1} POI ${ids[index]} · cost ${cost}` : ''
            ).filter(Boolean)
          : [];
      const result = ranks.length ? ranks.join(' · ') : 'no ranked POIs';
      return {
        rerun: changed,
        glyphs: [{shape: 'crosshair', at: [inputs.nodes[query * 2], inputs.nodes[query * 2 + 1]]}],
        readout:
          changed || converged === undefined
            ? `Intersection ${query + 1} · computing`
            : `${converged ? '' : 'Provisional · '}${result}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.nodes, edges: outputs.edges, radius: 1.6},
    {layer: 'dots', context: true, positions: outputs.nodes, radius: 2.5},
    {layer: 'dots', context: true, positions: outputs.entrances, radius: 5},
    {
      layer: 'segments',
      nodes: outputs.rankedPositions,
      edges: outputs.connectors,
      values: outputs.ranks,
      radius: 6,
      alpha: 0.85
    },
    {
      layer: 'dots',
      positions: outputs.rankedPositions,
      values: outputs.ranks,
      count: outputs.rankedPositions.length / 2,
      radius: 14
    }
  ]
});
