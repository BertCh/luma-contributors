// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUGroupGeometry} from '../../../src/gpu-spatial-analysis/group-geometry/gpu-group-geometry';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

function getBinding(node: GPUCommandNode, name: string): GraphDataView {
  const resource = node.resources?.find(
    candidate =>
      'buffer' in candidate &&
      candidate.buffer instanceof GraphDataView &&
      candidate.buffer.buffer.id === name
  );
  if (!resource || !('buffer' in resource) || !(resource.buffer instanceof GraphDataView)) {
    throw new Error(`Missing view ${name} on ${node.id}`);
  }
  return resource.buffer;
}

it('selects the middle row at extreme scale and preserves ordinary medoid cost words and ties', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  // A large group and an ordinary group share one graph; each gets its own scale.
  const positions = createTransientView(graph, 'positions', 'float32x2', 5);
  const medoidIndices = createTransientView(graph, 'medoids', 'uint32', 2);
  const memory = createCPUGraphMemory();
  try {
    const geometry = new GPUGroupGeometry({
      id: 'group',
      positions,
      labels: createTransientView(graph, 'labels', 'uint32', 5),
      groupCount: 2,
      parameters: createTransientView(graph, 'parameters', 'float32', 8),
      output: {medoidIndices}
    });
    const nodes = geometry.getCommandNodes(graph);
    const findNode = (suffix: string) => {
      const node = nodes.find(candidate => candidate.id === `group-${suffix}`);
      if (!node) throw new Error(`Missing medoid stage ${suffix}`);
      return node;
    };
    const gather = findNode('gather');
    const magnitude = findNode('medoid-magnitude');
    const cost = findNode('medoid-cost');
    const select = findNode('medoid-select');
    const indices = getBinding(gather, 'group-sorted-indices');
    const offsets = getBinding(cost, 'group-segment-offsets');
    const groupMagnitudes = getBinding(cost, 'group-medoid-group-magnitudes');
    const magnitudes = getBinding(magnitude, 'group-sorted-magnitudes');
    const costs = getBinding(cost, 'group-medoid-costs');
    // The segment reduction binds its own view of the scratch; the storage is what is shared.
    const reducedMagnitudes = getBinding(magnitude, 'group-medoid-group-magnitudes');
    expect(reducedMagnitudes.buffer).toBe(groupMagnitudes.buffer);
    expect(reducedMagnitudes).toStrictEqual(groupMagnitudes);
    // Feed stable sort and segment-offset results. The max tree cannot run in the barrier-free
    // interpreter, so compute its exact maximum from the production gather output.
    memory.write(indices, Uint32Array.of(0, 1, 2, 3, 4));
    memory.write(offsets, Uint32Array.of(0, 3, 5));
    const sortedKeys = getBinding(cost, 'group-sorted-keys');
    memory.write(sortedKeys, Uint32Array.of(0, 0, 0, 1, 1));
    const run = (points: Float32Array) => {
      memory.write(positions, points);
      executeCommandNodesOnCPU([gather], memory);
      const rowMagnitudes = memory.readFloat32(magnitudes);
      memory.write(
        groupMagnitudes,
        Float32Array.of(Math.max(...rowMagnitudes.slice(0, 3)), Math.max(...rowMagnitudes.slice(3)))
      );
      executeCommandNodesOnCPU([cost, select], memory);
    };

    run(Float32Array.of(0, 0, 2 ** 70, 0, 2 ** 71, 0, 1, 1, 2, 1));
    expect(memory.readUint32(medoidIndices)).toEqual(Uint32Array.of(1, 3));
    expect(memory.readFloat32(costs).slice(3)).toEqual(Float32Array.of(1, 1));

    // The unique middle row must survive even when unscaled squares all round to zero.
    const tiny = 2 ** -80;
    run(Float32Array.of(0, 0, tiny, 0, 2 * tiny, 0, 1, 1, 2, 1));
    expect(memory.readUint32(medoidIndices)).toEqual(Uint32Array.of(1, 3));
    // Upscale the differences, so a large common origin on the other axis cancels first.
    run(Float32Array.of(2 ** 127, 0, 2 ** 127, tiny, 2 ** 127, 2 * tiny, 1, 1, 2, 1));
    expect(memory.readUint32(medoidIndices)).toEqual(Uint32Array.of(1, 3));

    // Both subtraction and unscaled total costs would overflow for the endpoints.
    const extreme = 2 ** 127;
    run(Float32Array.of(-extreme, 0, 0, 0, extreme, 0, 1, 1, 2, 1));
    expect(memory.readUint32(medoidIndices)).toEqual(Uint32Array.of(1, 3));
    expect([...memory.readFloat32(costs)].every(Number.isFinite)).toBe(true);

    // A common large x coordinate must not squash ordinary differences along y.
    run(Float32Array.of(extreme, 0, extreme, 0.01, extreme, 0.02, 1, 1, 2, 1));
    expect(memory.readUint32(medoidIndices)).toEqual(Uint32Array.of(1, 3));

    const round = Math.fround;
    for (let sample = -8; sample <= 8; sample++) {
      const spacing = 2 ** sample;
      const points = Float32Array.of(
        -1.37 * spacing,
        2.1 * spacing,
        0.8 * spacing,
        -0.35 * spacing,
        6.3 * spacing,
        2 * spacing,
        1.2 * spacing,
        -3.7 * spacing,
        1.6 * spacing,
        -9.8 * spacing
      );
      run(points);
      const previous = Float32Array.from({length: 5}, (_, row) => {
        const [begin, end] = row < 3 ? [0, 3] : [3, 5];
        let total = 0;
        for (let other = begin; other < end; other++) {
          const deltaX = round(points[2 * other] - points[2 * row]);
          const deltaY = round(points[2 * other + 1] - points[2 * row + 1]);
          const square = round(round(deltaX * deltaX) + round(deltaY * deltaY));
          total = round(total + round(Math.sqrt(square)));
        }
        return total;
      });
      expect(memory.readUint32(costs)).toEqual(new Uint32Array(previous.buffer));
      expect(memory.readUint32(medoidIndices)[1]).toBe(3);
    }
  } finally {
    device.destroy();
  }
});
