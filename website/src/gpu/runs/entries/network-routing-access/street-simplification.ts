// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUStreetSimplification} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {findNearestEdge} from '../../pick';
import {parameters} from './street-simplification.parameters';

// A junction with two bends and a coincident segment, adapted from the directed-chain fixture.
const EDGE_NODES = Uint32Array.of(0, 1, 2, 1, 2, 3, 3, 4, 4, 5, 3, 6);
const EDGE_IDS = Uint32Array.of(91, 92, 90, 93, 94, 95);
const EDGE_COSTS = Float32Array.of(2, 13, 11, 3, 0, 7, 5, 6, 6, 16, 7, 17);
const EDGE_COUNT = EDGE_IDS.length;

export default defineOperationRun({
  parameters,
  caption:
    'Original links in gray, contracted endpoint chords in color. Probe a chord to see its source edges.',
  createInputs({world}) {
    return Float32Array.of(
      0.1,
      0.42,
      0.29,
      0.24,
      0.5,
      0.51,
      0.5,
      0.51,
      0.68,
      0.28,
      0.9,
      0.42,
      0.57,
      0.84
    ).map((component, index) => (index % 2 === 0 ? component * world.width : component));
  },
  build(builder, positions) {
    const nodePositions = builder.upload('node-positions', 'float32x2', positions);
    const edgeNodes = builder.upload('edge-nodes', 'uint32x2', EDGE_NODES);
    const weights = builder.allocate('edge-costs', 'float32x2', EDGE_COUNT);
    const preservedNodes = builder.allocate('preserved-nodes', 'uint32', nodePositions.length);
    const chainNodes = builder.allocate('chain-nodes', 'uint32x2', EDGE_COUNT);
    const chainOffsets = builder.allocate('chain-offsets', 'uint32', EDGE_COUNT + 1);
    const sourceEdgeIds = builder.allocate('source-edge-ids', 'uint32', EDGE_COUNT);
    const count = builder.allocate('count', 'uint32', 1);
    builder.graph.add(
      new GPUStreetSimplification({
        edgeNodes: edgeNodes.view,
        edgeIds: builder.upload('edge-ids', 'uint32', EDGE_IDS).view,
        weights: weights.view,
        nodePositions: nodePositions.view,
        preservedNodes: preservedNodes.view,
        output: {
          ids: builder.allocate('chain-ids', 'uint32', EDGE_COUNT).view,
          chainNodes: chainNodes.view,
          chainCosts: builder.allocate('chain-costs', 'float32x2', EDGE_COUNT).view,
          endpointBearings: builder.allocate('endpoint-bearings', 'float32x4', EDGE_COUNT).view,
          chainOffsets: chainOffsets.view,
          sourceEdgeIds: sourceEdgeIds.view,
          sourceEdgeRows: builder.allocate('source-edge-rows', 'uint32', EDGE_COUNT).view,
          sourceEdgeDirections: builder.allocate('source-edge-directions', 'uint32', EDGE_COUNT)
            .view,
          status: {
            count: count.view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {nodePositions, edgeNodes, chainNodes, chainOffsets, sourceEdgeIds, count},
      update: values => {
        const costs = EDGE_COSTS.slice();
        if (values.weights === 1) costs[7] = Infinity;
        weights.write(costs);
        const flags = new Uint32Array(nodePositions.length);
        flags[1] = values.preservedNodes;
        preservedNodes.write(flags);
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [countBytes, nodeBytes] = await Promise.all([
      read(outputs.count),
      read(outputs.chainNodes)
    ]);
    const count = new DataView(countBytes.buffer, countBytes.byteOffset).getUint32(0, true);
    const nodes = new Uint32Array(nodeBytes.buffer, nodeBytes.byteOffset, count * 2);
    const chords = new Float32Array(count * 4);
    for (let endpoint = 0; endpoint < nodes.length; endpoint++) {
      const position = nodes[endpoint] * 2;
      chords[endpoint * 2] = inputs[position];
      chords[endpoint * 2 + 1] = inputs[position + 1];
    }
    return count ? upload('chain-chords', 'float32x4', chords) : undefined;
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a chain',
    rest: [0.25, 0.53],
    resolve(pointer, {inputs, outputs, peek}) {
      const count = peek(outputs.count)?.[0];
      const nodes = peek(outputs.chainNodes);
      const offsets = peek(outputs.chainOffsets);
      const ids = peek(outputs.sourceEdgeIds);
      if (!count || !nodes || !offsets || !ids) return {readout: 'Reading chain provenance'};
      const hit = findNearestEdge(inputs, nodes, pointer.x, pointer.y, count);
      if (!hit) return {};
      const first = nodes[hit.index * 2] * 2;
      const last = nodes[hit.index * 2 + 1] * 2;
      const sources = ids.slice(offsets[hit.index], offsets[hit.index + 1]);
      return {
        glyphs: [
          {
            shape: 'line',
            from: [inputs[first], inputs[first + 1]],
            to: [inputs[last], inputs[last + 1]]
          }
        ],
        readout: `Source edges ${sources.join(' → ')}`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'segments', nodes: outputs.nodePositions, edges: outputs.edgeNodes, context: true},
    ...(extra ? [{layer: 'lines' as const, segments: extra, radius: 2}] : []),
    {layer: 'dots', positions: outputs.nodePositions, radius: 2, context: true}
  ]
});
