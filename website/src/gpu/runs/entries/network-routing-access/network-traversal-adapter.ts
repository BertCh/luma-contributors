// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUNetworkTraversalAdapter} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './network-traversal-adapter.parameters';

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic directed graph. Rows are sources, columns are destinations, and color is edge cost.',
  createInputs: () => ({}),
  build(builder, _inputs, values) {
    const nodeCount = values.nodeCount;
    const slotCount = nodeCount * nodeCount;
    const matrix = new Float32Array(slotCount).fill(Infinity);
    // Start with the headless fixture's two routes from 0 to 2 and its self-loop at 3.
    matrix[1] = 4;
    matrix[2] = 9;
    matrix[nodeCount + 2] = 0;
    matrix[2 * nodeCount + 3] = 2;
    matrix[3 * nodeCount + 3] = 3;
    for (let node = 4; node < nodeCount; node++) {
      matrix[(node - 1) * nodeCount + node] = node;
      matrix[node * nodeCount + 1] = 2;
    }
    const presence = Uint32Array.from(matrix, cost => (Number.isFinite(cost) ? 1 : 0));
    const adjacency =
      values.adjacency === 0
        ? builder.upload('adjacency', 'float32', matrix)
        : builder.upload('adjacency', 'uint32', presence);
    const offsets = builder.allocate('offsets', 'uint32', nodeCount + 1);
    const neighbors = builder.allocate('neighbors', 'uint32', slotCount);
    const weights = builder.allocate('weights', 'float32', slotCount);
    builder.graph.add(
      new GPUNetworkTraversalAdapter({
        kind: 'dense',
        nodeCount,
        adjacency: adjacency.view,
        output: {offsets: offsets.view, neighbors: neighbors.view, weights: weights.view}
      })
    );
    return {outputs: {nodeCount, neighbors, weights}};
  },
  rebuildOn: ['nodeCount', 'adjacency'],
  interaction: {
    kind: 'probe',
    hint: 'inspect an edge',
    rest: [0.625, 0.125],
    resolve(pointer, {outputs, world, peek}) {
      const {nodeCount} = outputs;
      const bounds = [0, 0, world.width, world.height] as const;
      const {row, column, index} = getRasterCell(
        nodeCount,
        nodeCount,
        bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(nodeCount, nodeCount, bounds, column, row);
      const neighbors = peek(outputs.neighbors);
      const weights = peek(outputs.weights);
      const edge = `${row}→${column} · slot ${index}`;
      return {
        glyphs: [{shape: 'crosshair', at}],
        spotlight: {at, radius: Math.min(world.width, world.height) / nodeCount},
        readout:
          neighbors && weights
            ? `${edge} · ${neighbors[index] === 0xffffffff ? 'absent' : `cost ${weights[index]}`}`
            : edge
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.weights,
      rows: outputs.nodeCount,
      columns: outputs.nodeCount,
      range: [0, 9]
    }
  ]
});
