// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUNetworkCirculation} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {findNearestSegment} from '../../pick';
import {parameters} from './network-circulation.parameters';
import {addSlotValues} from './shared/display';

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption:
    'Brighter arcs carry more flow. The lower bound sets the minimum on the bottom-left arc.',
  createInputs: ({world}) => {
    // The reverse-cost reroute fixture on the left and a disconnected negative cycle on the right.
    const arcs = Uint32Array.of(0, 1, 1, 0, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3);
    const edgeCount = arcs.length / 2;
    const edges = Uint32Array.from(
      arcs,
      (_, index) => Math.floor(index / 2) + (index % 2) * edgeCount
    );
    const segments = Float32Array.from(
      [
        [0.1, 0.27, 0.46, 0.27],
        [0.46, 0.37, 0.1, 0.37],
        [0.46, 0.37, 0.28, 0.78],
        [0.28, 0.78, 0.1, 0.37],
        [0.57, 0.27, 0.92, 0.27],
        [0.92, 0.27, 0.745, 0.78],
        [0.745, 0.78, 0.57, 0.27]
      ].flat(),
      (coordinate, index) => coordinate * (index % 2 === 0 ? world.width : 1)
    );
    const positions = new Float32Array(segments.length);
    for (let edge = 0; edge < edgeCount; edge++) {
      positions.set(segments.subarray(edge * 4, edge * 4 + 2), edge * 2);
      positions.set(segments.subarray(edge * 4 + 2, edge * 4 + 4), (edgeCount + edge) * 2);
    }
    return {arcs, edges, positions, segments, costs: Int32Array.of(5, 7, -3, 4, -4, 1, 1)};
  },
  build(builder, inputs, values) {
    const edgeCount = inputs.costs.length;
    const lowerBoundValues = new Uint32Array(edgeCount);
    const lowerBounds = builder.allocate('lower-bounds', 'uint32', edgeCount);
    const flow = builder.allocate('flow', 'uint32', edgeCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    const validity = builder.allocate('validity', 'uint32', 1);
    builder.graph.add(
      new GPUNetworkCirculation({
        nodeCount: 6,
        edges: builder.upload('arcs', 'uint32x2', inputs.arcs).view,
        capacities: builder.upload('capacities', 'uint32', Uint32Array.of(6, 6, 6, 6, 5, 5, 5))
          .view,
        costs: builder.upload('costs', 'sint32', inputs.costs).view,
        lowerBounds: lowerBounds.view,
        maximumIterations: values.maximumIterations,
        output: {
          flow: flow.view,
          exactCost: builder.allocate('exact-cost', 'uint32x2', 1).view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    return {
      outputs: {
        nodes: builder.upload('arc-ends', 'float32x2', inputs.positions),
        edges: builder.upload('display-edges', 'uint32x2', inputs.edges),
        amounts: addSlotValues(builder, {id: 'circulation-flow', source: flow, count: edgeCount}),
        flow,
        complete,
        validity
      },
      update: current => {
        lowerBoundValues[0] = current.lowerBounds;
        lowerBounds.write(lowerBoundValues);
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect arc flow',
    rest: [0.28, 0.73],
    resolve(pointer, {inputs, outputs, peek}) {
      const hit = findNearestSegment(inputs.segments, pointer.x, pointer.y);
      if (!hit) return {};
      const offset = hit.index * 4;
      const flow = peek(outputs.flow)?.[hit.index];
      const complete = peek(outputs.complete)?.[0];
      const validity = peek(outputs.validity)?.[0];
      const state = validity
        ? complete
          ? 'optimal'
          : 'feasible'
        : complete
          ? 'infeasible'
          : 'imbalanced';
      return {
        glyphs: [
          {
            shape: 'arrow',
            from: [inputs.segments[offset], inputs.segments[offset + 1]],
            to: [inputs.segments[offset + 2], inputs.segments[offset + 3]]
          }
        ],
        spotlight: null,
        readout:
          flow === undefined
            ? 'Reading flow'
            : `flow ${flow} · unit cost ${inputs.costs[hit.index]} · ${state}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'segments', nodes: outputs.nodes, edges: outputs.edges, context: true, radius: 2},
    {
      layer: 'segments',
      nodes: outputs.nodes,
      edges: outputs.edges,
      values: outputs.amounts,
      ramp: 'sequential',
      range: [0, 6],
      fade: true,
      radius: 5
    }
  ]
});
