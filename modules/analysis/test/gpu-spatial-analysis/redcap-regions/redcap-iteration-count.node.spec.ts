// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUConstrainedSingleLinkageRegions} from '../../../src/gpu-spatial-analysis/redcap-regions/gpu-constrained-single-linkage-regions';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';

useCPUExecutorTestHooks();

it('publishes the executed component round count when requested alone', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    const iterationCount = createTransientView(graph, 'iteration-count', 'uint32', 1);
    memory.write(iterationCount, Uint32Array.of(99));
    const contributor = new GPUConstrainedSingleLinkageRegions({
      componentIterations: 3,
      values: createTransientView(graph, 'values', 'float32', 2),
      parameters: createTransientView(graph, 'parameters', 'uint32', 1),
      weights: {
        offsets: createTransientView(graph, 'offsets', 'uint32', 3),
        neighbors: createTransientView(graph, 'neighbors', 'uint32', 2),
        weights: createTransientView(graph, 'weights', 'float32', 2)
      },
      output: {labels: createTransientView(graph, 'labels', 'uint32', 2), status: {iterationCount}}
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    // The component loop has no dispatch gates: every scheduled round executes, even after
    // labels stabilize. Exercise its scalar publication without interpreting the upstream MST.
    executeCommandNodesOnCPU(
      nodes.filter(node => node.id.endsWith('-iteration-count')),
      memory
    );
    expect(Array.from(memory.readUint32(iterationCount))).toEqual([3]);
  } finally {
    device.destroy();
  }
});

it('preserves convergence padding and reports the executed rounds for edgeless weights', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    const packed = createTransientView(graph, 'districts-converged', 'uint32', 4);
    const labels = graph.createDataView(packed.buffer, {format: 'uint32', length: 2});
    const converged = graph.createDataView(packed.buffer, {
      format: 'uint32',
      byteOffset: 8,
      length: 2
    });
    const iterationCount = createTransientView(graph, 'iteration-count', 'uint32', 1);
    const offsets = createTransientView(graph, 'offsets', 'uint32', 3);
    memory.write(packed, Uint32Array.of(99, 99, 99, 99));
    memory.write(iterationCount, Uint32Array.of(99));
    memory.write(offsets, Uint32Array.of(0, 0, 0));
    const contributor = new GPUConstrainedSingleLinkageRegions({
      id: 'districts',
      componentIterations: 3,
      standardize: false,
      values: createTransientView(graph, 'values', 'float32', 2),
      parameters: createTransientView(graph, 'parameters', 'uint32', 1),
      weights: {
        offsets,
        neighbors: createTransientView(graph, 'neighbors', 'uint32', 1),
        weights: createTransientView(graph, 'weights', 'float32', 1)
      },
      output: {labels, status: {converged, iterationCount}}
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const labeling = nodes.filter(node => node.id.startsWith(`${contributor.id}-regions-`));
    expect(labeling[0]?.id).toBe(`${contributor.id}-regions-init`);
    expect(labeling).toHaveLength(2 + 2 * 3);
    executeCommandNodesOnCPU(nodes, memory);
    expect(Array.from(memory.readUint32(packed))).toEqual([0, 1, 1, 99]);
    expect(Array.from(memory.readUint32(iterationCount))).toEqual([3]);
  } finally {
    device.destroy();
  }
});

it('guards the spanning tree against a truncated CSR and recovers on replay', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    recordWGSLKernelNodes(graph);
    const offsets = createTransientView(graph, 'offsets', 'uint32', 3);
    const neighbors = createTransientView(graph, 'neighbors', 'uint32', 2);
    const values = createTransientView(graph, 'values', 'float32', 2);
    const parameters = createTransientView(graph, 'parameters', 'uint32', 1);
    const labels = createTransientView(graph, 'labels', 'uint32', 2);
    const regionCount = createTransientView(graph, 'region-count', 'uint32', 1);
    const converged = createTransientView(graph, 'districts-converged', 'uint32', 1);
    const iterationLimitReached = createTransientView(graph, 'exhausted', 'uint32', 1);
    memory.write(offsets, Uint32Array.of(0, 1, 3));
    memory.write(neighbors, Uint32Array.of(1, 0));
    memory.write(values, Float32Array.of(0, 1));
    memory.write(parameters, Uint32Array.of(1));
    const nodes = new GPUConstrainedSingleLinkageRegions({
      id: 'districts',
      componentIterations: 2,
      standardize: false,
      values,
      parameters,
      weights: {offsets, neighbors, weights: createTransientView(graph, 'weights', 'float32', 2)},
      output: {labels, regionCount, status: {converged, iterationLimitReached}}
    }).getCommandNodes(graph);

    const costIndex = nodes.findIndex(node => node.id === 'districts-tree-slot-costs');
    expect(costIndex).toBeGreaterThan(0);
    const treeOffsets = getWGSLKernelNodeRecord(graph, nodes[costIndex].id)?.bindings.find(
      binding => binding.name === 'offsets'
    )?.view;
    if (treeOffsets?.format !== 'uint32') throw new Error('Missing spanning-tree offsets');
    executeCommandNodesOnCPU(nodes.slice(0, costIndex), memory);
    // The spanning tree must see an empty CSR before it tries to read the truncated second row.
    expect(Array.from(memory.readUint32(treeOffsets))).toEqual([0, 0, 0]);
    executeCommandNodesOnCPU(nodes.slice(costIndex), memory);
    expect(Array.from(memory.readUint32(labels))).toEqual([0xffffffff, 0xffffffff]);
    expect(Array.from(memory.readUint32(regionCount))).toEqual([0]);
    expect(Array.from(memory.readUint32(converged))).toEqual([0]);
    expect(Array.from(memory.readUint32(iterationLimitReached))).toEqual([0]);

    memory.write(offsets, Uint32Array.of(0, 1, 2));
    executeCommandNodesOnCPU(nodes, memory);
    // Two mutually adjacent rows, no cuts, one component with representative zero.
    expect(Array.from(memory.readUint32(labels))).toEqual([0, 0]);
    expect(Array.from(memory.readUint32(regionCount))).toEqual([1]);
    expect(Array.from(memory.readUint32(converged))).toEqual([1]);
    expect(Array.from(memory.readUint32(iterationLimitReached))).toEqual([0]);
  } finally {
    device.destroy();
  }
});

it('preserves the local one-round result for a connected path', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    const offsets = createTransientView(graph, 'offsets', 'uint32', 7);
    const neighbors = createTransientView(graph, 'neighbors', 'uint32', 10);
    const values = createTransientView(graph, 'values', 'float32', 6);
    const parameters = createTransientView(graph, 'parameters', 'uint32', 1);
    const labels = createTransientView(graph, 'labels', 'uint32', 6);
    const regionCount = createTransientView(graph, 'region-count', 'uint32', 1);
    const converged = createTransientView(graph, 'converged', 'uint32', 1);
    // 0—5—2—4—3—1, with no cuts. Every row has minimum representative zero.
    memory.write(offsets, Uint32Array.of(0, 1, 2, 4, 6, 8, 10));
    memory.write(neighbors, Uint32Array.of(5, 3, 4, 5, 1, 4, 2, 3, 0, 2));
    memory.write(values, Float32Array.of(0, 1, 2, 3, 4, 5));
    memory.write(parameters, Uint32Array.of(1));
    const nodes = new GPUConstrainedSingleLinkageRegions({
      componentIterations: 1,
      standardize: false,
      values,
      parameters,
      weights: {offsets, neighbors, weights: createTransientView(graph, 'weights', 'float32', 10)},
      output: {labels, regionCount, status: {converged}}
    }).getCommandNodes(graph);
    executeCommandNodesOnCPU(nodes, memory);
    expect(Array.from(memory.readUint32(labels))).toEqual([0, 0, 0, 0, 0, 0]);
    expect(Array.from(memory.readUint32(regionCount))).toEqual([1]);
    // The first round changes labels, so it cannot certify that the next round is a no-op.
    expect(Array.from(memory.readUint32(converged))).toEqual([0]);
  } finally {
    device.destroy();
  }
});

it('consumes weights loss flags and suppresses incomplete region labels', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    recordWGSLKernelNodes(graph);
    const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
    const labels = createTransientView(graph, 'labels', 'uint32', 3);
    const offsets = createTransientView(graph, 'offsets', 'uint32', 4);
    memory.write(overflow, Uint32Array.of(1));
    memory.write(offsets, Uint32Array.of(0, 1, 2, 2));
    memory.write(labels, Uint32Array.of(0, 0, 2));
    const nodes = new GPUConstrainedSingleLinkageRegions({
      componentIterations: 3,
      values: createTransientView(graph, 'values', 'float32', 3),
      parameters: createTransientView(graph, 'parameters', 'uint32', 1),
      weights: {
        offsets,
        neighbors: createTransientView(graph, 'neighbors', 'uint32', 4),
        weights: createTransientView(graph, 'weights', 'float32', 4),
        status: {overflow}
      },
      output: {labels}
    }).getCommandNodes(graph);
    expect(
      nodes.some(node =>
        getWGSLKernelNodeRecord(graph, node.id)?.bindings.some(binding => binding.view === overflow)
      )
    ).toBe(true);
    expect(
      nodes.some(node => {
        const record = getWGSLKernelNodeRecord(graph, node.id);
        return (
          record?.operation === 'GPUSpatialWeightsMinimumSpanningTree' &&
          record.bindings.some(binding => binding.name === 'offsets' && binding.view !== offsets)
        );
      })
    ).toBe(true);
    // Interpret only the result guard. The headless companion executes the complete MST.
    const guards = nodes.filter(node => node.id.includes('-suppress-'));
    executeCommandNodesOnCPU(guards, memory);
    expect(Array.from(memory.readUint32(labels))).toEqual([0xffffffff, 0xffffffff, 0xffffffff]);
    memory.write(overflow, Uint32Array.of(0));
    memory.write(offsets, Uint32Array.of(0, 1, 3, 4));
    memory.write(labels, Uint32Array.of(0, 0, 0));
    executeCommandNodesOnCPU(guards, memory);
    expect(Array.from(memory.readUint32(labels))).toEqual([0, 0, 0]);
  } finally {
    device.destroy();
  }
});
