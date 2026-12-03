// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPUGraphCoarsening} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './graph-coarsening.parameters';

// The headless hierarchy fixture, with positions for display only.
const NODE_POSITIONS = [
  0.23, 0.74, 0.16, 0.37, 0.43, 0.59, 0.46, 0.24, 0.67, 0.76, 0.72, 0.35, 0.87, 0.56
];
const NODE_COUNT = NODE_POSITIONS.length / 2;
const LINKS = [
  [0, 1, 9],
  [2, 3, 8],
  [4, 5, 7],
  [0, 2, 2],
  [1, 3, 4],
  [1, 2, 3],
  [2, 4, 5],
  [3, 5, 2],
  [0, 5, 1]
];

export default defineOperationRun({
  parameters,
  caption: 'Color shows the final GPU groups. Thick links join nodes within the same group.',
  createInputs({world}) {
    const rows: [neighbor: number, weight: number][][] = Array.from({length: NODE_COUNT}, () => []);
    for (const [source, destination, weight] of [...LINKS, [1, 2, 1], [0, 0, 99]]) {
      rows[source].push([destination, weight]);
      if (source !== destination) rows[destination].push([source, weight]);
    }
    const offsets = new Uint32Array(NODE_COUNT + 1);
    for (const [node, row] of rows.entries()) offsets[node + 1] = offsets[node] + row.length;
    const slots = rows.flat();
    return {
      offsets,
      neighbors: Uint32Array.from(slots, ([neighbor]) => neighbor),
      weights: Float32Array.from(slots, ([, weight]) => weight),
      positions: Float32Array.from(NODE_POSITIONS, (coordinate, index) =>
        index % 2 === 0 ? coordinate * world.width : coordinate
      )
    };
  },
  build(builder, inputs, values) {
    const slotCapacity = inputs.neighbors.length;
    const maximumIterations = values.maximumIterations;
    const targetNodeCount = builder.allocate('target-node-count', 'uint32', 1);
    const levelCount = builder.allocate('level-count', 'uint32', 1);
    const levels = Array.from({length: maximumIterations}, (_, level) => {
      const allocate = <Format extends 'uint32' | 'float32'>(
        name: string,
        format: Format,
        length: number
      ) => builder.allocate(`level-${level}-${name}`, format, length).view;
      return {
        topology: {
          offsets: allocate('offsets', 'uint32', NODE_COUNT + 1),
          neighbors: allocate('neighbors', 'uint32', slotCapacity),
          weights: allocate('weights', 'float32', slotCapacity)
        },
        nodeMask: allocate('node-mask', 'uint32', NODE_COUNT),
        fineToCoarse: allocate('fine-to-coarse', 'uint32', NODE_COUNT),
        nodeWeights: allocate('node-weights', 'float32', NODE_COUNT),
        edgeMinimum: allocate('edge-minimum', 'float32', slotCapacity),
        edgeMaximum: allocate('edge-maximum', 'float32', slotCapacity),
        diameterUpperBound: allocate('diameter-upper-bound', 'float32', NODE_COUNT),
        nodeCount: allocate('node-count', 'uint32', 1),
        edgeCount: allocate('edge-count', 'uint32', 1)
      };
    });
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUGraphCoarsening({
        topology: {
          offsets: builder.upload('offsets', 'uint32', inputs.offsets).view,
          neighbors: builder.upload('neighbors', 'uint32', inputs.neighbors).view,
          weights: builder.upload('weights', 'float32', inputs.weights).view
        },
        nodeWeights: builder.upload('node-weights', 'float32', Float32Array.of(1, 2, 3, 4, 5, 6, 7))
          .view,
        targetNodeCount: targetNodeCount.view,
        maximumIterations,
        maximumMatchingIterations: 1,
        output: {
          levels,
          status: {
            count: levelCount.view,
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            candidateOverflow: scalar('candidate-overflow'),
            invalidCount: scalar('invalid-count'),
            complete: scalar('complete')
          }
        }
      })
    );
    const membership = builder.allocate('membership', 'uint32', NODE_COUNT);
    // Compose the published GPU maps to color the original nodes at the final resolution.
    builder.graph.add(
      createWGSLKernelNode(builder.graph, {
        id: 'compose-coarsening-display-maps',
        operation: 'display-graph-coarsening',
        invocationCount: NODE_COUNT,
        bindings: [
          {name: 'levelCount', view: levelCount.view, type: 'u32', access: 'read'},
          ...levels.map(
            ({fineToCoarse}, level) =>
              ({name: `levelMap${level}`, view: fineToCoarse, type: 'u32', access: 'read'}) as const
          ),
          {name: 'membership', view: membership.view, type: 'u32', access: 'read_write'}
        ],
        body: `
  var groupId = index;
  let published = levelCount[levelCountOffset];
  ${levels.map((_, level) => `if (published > ${level}u) { groupId = levelMap${level}[levelMap${level}Offset + groupId]; }`).join('\n  ')}
  membership[membershipOffset + index] = groupId;`
      })
    );
    const edges = builder.upload(
      'edges',
      'uint32x2',
      Uint32Array.from(LINKS.flatMap(([source, destination]) => [source, destination]))
    );
    const groupEdges = builder.allocate('group-edges', 'uint32x2', edges.length);
    builder.graph.add(
      createWGSLKernelNode(builder.graph, {
        id: 'highlight-within-group-edges',
        operation: 'display-graph-coarsening',
        invocationCount: edges.length,
        bindings: [
          {name: 'edges', view: edges.view, type: 'u32', access: 'read'},
          {name: 'membership', view: membership.view, type: 'u32', access: 'read'},
          {name: 'groupEdges', view: groupEdges.view, type: 'u32', access: 'read_write'}
        ],
        body: `
  let source = edges[edgesOffset + 2u * index];
  let destination = edges[edgesOffset + 2u * index + 1u];
  let sameGroup = membership[membershipOffset + source] == membership[membershipOffset + destination];
  groupEdges[groupEdgesOffset + 2u * index] = source;
  // A zero-length segment leaves the original between-group edge visible underneath.
  groupEdges[groupEdgesOffset + 2u * index + 1u] = select(source, destination, sameGroup);`
      })
    );
    return {
      outputs: {
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        edges,
        groupEdges,
        membership
      },
      update: current => targetNodeCount.write(Uint32Array.of(current.targetNodeCount))
    };
  },
  rebuildOn: ['maximumIterations'],
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'choose node count',
    x: 'targetNodeCount',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges, radius: 2},
    {layer: 'dots', context: true, positions: outputs.positions, radius: 8},
    {
      layer: 'segments',
      nodes: outputs.positions,
      edges: outputs.groupEdges,
      values: outputs.membership,
      radius: 6
    },
    {layer: 'dots', positions: outputs.positions, values: outputs.membership, radius: 14}
  ]
});
