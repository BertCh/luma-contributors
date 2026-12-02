// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUTerrainStreamNetwork} from '../../../src/gpu-terrain/hydrology/gpu-terrain-stream-network';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function createFixture(graph: GPUCommandGraph, width: number, height: number) {
  const words = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const cellCount = width * height;
  return {
    grid: {
      width,
      height,
      affine: [0.1, 0, 10, 0, 0.25, 20] as [number, number, number, number, number, number],
      pixelInterpretation: 'area' as const
    },
    localOrigin: [10, 20] as [number, number],
    flowDirections: words('directions', cellCount),
    streams: words('streams', cellCount),
    output: {
      sourceCells: words('sources', 3),
      targetCells: words('targets', 3),
      vertexOffsets: words('offsets', 4),
      positions: createTransientView(graph, 'positions', 'float32x2', cellCount + 3),
      lengths: createTransientView(graph, 'lengths', 'float32', 3),
      reachCount: words('reach-count', 1),
      vertexCount: words('vertex-count', 1),
      status: {overflow: words('overflow', 1)},
      unresolvedCount: words('unresolved-count', 1)
    }
  };
}

it('publishes the tree-summed length for each source and includes the edge into the junction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createFixture(graph, 11, 2);
    const network = new GPUTerrainStreamNetwork(props);
    const nodes = network.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(network.estimatedCommandNodeCount);
    const classifyIndex = nodes.findIndex(node => node.id === `${network.id}-reaches`);
    const geometry = nodes.find(node => node.id === `${network.id}-geometry`);
    if (classifyIndex < 0 || !geometry) throw new Error('Expected reach and geometry kernels');

    const memory = createCPUGraphMemory();
    const directions = new Uint32Array(22).fill(1, 0, 10);
    const streams = new Uint32Array(22).fill(1, 0, 11);
    // Cells 0..10 flow east, and cell 19 flows north into the junction at 8.
    directions[19] = 64;
    streams[19] = 1;
    memory.write(props.flowDirections, directions);
    memory.write(props.streams, streams);
    executeCommandNodesOnCPU(nodes.slice(0, classifyIndex + 1), memory);
    // Supply the compaction and scan results, which use workgroup primitives.
    memory.write(props.output.sourceCells, Uint32Array.of(0, 8, 19));
    memory.write(props.output.vertexOffsets, Uint32Array.of(0, 9, 12, 14));
    memory.write(props.output.reachCount, Uint32Array.of(3));
    executeCommandNodesOnCPU([geometry], memory);
    expect(memory.readUint32(props.output.targetCells)).toEqual(Uint32Array.of(8, 10, 8));

    const edge = Math.fround(0.1);
    let serialEight = 0;
    for (let count = 0; count < 8; count++) serialEight = Math.fround(serialEight + edge);
    const twoEdges = Math.fround(edge + edge);
    const fourEdges = Math.fround(twoEdges + twoEdges);
    const eightEdges = Math.fround(fourEdges + fourEdges);
    expect(serialEight).not.toBe(eightEdges);
    const expected = Float32Array.of(eightEdges, twoEdges, 0.25);
    expect(memory.readUint32(props.output.lengths)).toEqual(new Uint32Array(expected.buffer));
  } finally {
    device.destroy();
  }
});

it('captures inherited path settings, geometry and nested port maps at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createFixture(graph, 11, 2);
    const {grid, localOrigin, output, flowDirections, streams} = props;
    const {lengths, status} = output;
    const {overflow} = status;
    const inherited = {
      ...props,
      grid: Object.create(grid) as typeof grid,
      maximumSteps: 11,
      output: Object.create({...output, status: Object.create(status)}) as typeof output
    };
    const network = new GPUTerrainStreamNetwork(Object.create(inherited) as typeof inherited);

    inherited.maximumSteps = 1;
    grid.width = 1;
    grid.affine[0] = 100;
    localOrigin[0] = 100;
    inherited.flowDirections = streams;
    inherited.output.lengths = createTransientView(graph, 'other-lengths', 'float32', 1);
    status.overflow = output.reachCount;
    expect(network.props.grid.width).toBe(11);
    expect(network.props.grid.affine[0]).toBe(0.1);
    expect(network.localOrigin).toEqual([10, 20]);
    expect(network.props.flowDirections).toBe(flowDirections);
    expect(network.props.output.lengths).toBe(lengths);
    expect(network.props.output.status.overflow).toBe(overflow);
    const nodes = network.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.startsWith(`${network.id}-jump-round-`))).toHaveLength(4);
    expect(nodes.length).toBeLessThanOrEqual(network.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('checks the full pointer state against the binding limit before declaring scratch', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const network = new GPUTerrainStreamNetwork(createFixture(graph, 1024, 1));
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 23 * 1024});
    const createScratch = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => network.getCommandNodes(graph)).toThrow(
      /terrain-stream-network pointer state needs 24576 bytes in one binding \(limit 23552/
    );
    expect(createScratch).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('rejects an inherited completeness destination before narrowing the status map', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createFixture(graph, 11, 2);
    props.output.status = Object.create({
      overflow: props.output.status.overflow,
      complete: props.output.reachCount
    }) as typeof props.output.status;
    expect(() => new GPUTerrainStreamNetwork(props)).toThrow(
      /terrain-stream-network output\.status\.complete is unsupported/
    );
  } finally {
    device.destroy();
  }
});

it('requires exactly one row for overflow status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createFixture(graph, 11, 2);
    props.output.status.overflow = createTransientView(graph, 'two-overflow-rows', 'uint32', 2);
    expect(() => new GPUTerrainStreamNetwork(props)).toThrow(
      /terrain-stream-network output\.status\.overflow must have 1 rows/
    );
  } finally {
    device.destroy();
  }
});
