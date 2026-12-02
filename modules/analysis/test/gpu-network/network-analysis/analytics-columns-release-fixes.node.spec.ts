// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNetworkAnalyticsColumns,
  type GPUNetworkAnalyticsColumnsProps
} from '../../../src/gpu-network/network-analysis/gpu-network-analytics-columns';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('lowers analytics with the constructed CSR, columns, component budget and status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const otherGraph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const uintView = (name: string, length: number) =>
      createTransientView(graph, name, 'uint32', length);
    const offsets = uintView('offsets', 3);
    const neighbors = uintView('neighbors', 2);
    const reverseNeighbors = uintView('reverse-neighbors', 2);
    const raw = uintView('degree', 2);
    const labels = uintView('labels', 2);
    const converged = uintView('converged', 1);
    const topology = {offsets, neighbors};
    const reverseTopology = {offsets: uintView('reverse-offsets', 3), neighbors: reverseNeighbors};
    const degree = {output: raw};
    const status = Object.create({converged}) as {converged: typeof converged};
    const components = {output: labels, maximumIterations: 1, status};
    const contributor = new GPUNetworkAnalyticsColumns({
      topology,
      reverseTopology,
      degree,
      inDegree: {output: uintView('in-degree', 2)},
      components
    } satisfies GPUNetworkAnalyticsColumnsProps);
    const foreignColumn = createTransientView(otherGraph, 'foreign-column', 'uint32', 2);
    topology.neighbors = foreignColumn;
    reverseTopology.neighbors = foreignColumn;
    degree.output = foreignColumn;
    components.output = foreignColumn;
    components.maximumIterations = 0;
    status.converged = createTransientView(otherGraph, 'foreign-converged', 'uint32', 1);

    const nodes = contributor.getCommandNodes(graph);
    expect(
      nodes.filter(node => node.id.includes('-components-step-')).map(node => node.id)
    ).toEqual(['network-analytics-columns-components-step-0']);
    const getBinding = (suffix: string, name: string) =>
      getWGSLKernelNodeRecord(graph, `network-analytics-columns-${suffix}`)?.bindings.find(
        binding => binding.name === name
      )?.view;
    expect(getBinding('degree', 'neighbors')).toBe(neighbors);
    expect(getBinding('degree', 'degrees')).toBe(raw);
    expect(getBinding('in-degree', 'neighbors')).toBe(reverseNeighbors);
    expect(getBinding('components-step-0', 'labels')).toBe(labels);
    expect(getBinding('components-converged', 'converged')).toBe(converged);
  } finally {
    device.destroy();
  }
});

it('normalizes uint32 degree extrema in the generated kernel and preserves ordinary float32 words', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const nodeCount = 2;
    const uintView = (name: string, length: number) =>
      createTransientView(graph, name, 'uint32', length);
    const raw = uintView('raw', nodeCount);
    const extent = uintView('extent', 2);
    const normalized = createTransientView(graph, 'normalized', 'float32', nodeCount);
    const nodes = new GPUNetworkAnalyticsColumns({
      topology: {offsets: uintView('offsets', nodeCount + 1), neighbors: uintView('neighbors', 2)},
      degree: {output: raw, extent, normalized}
    }).getCommandNodes(graph);
    const normalization = nodes.filter(node => node.id.endsWith('-degree-normalize'));
    expect(normalization).toHaveLength(1);
    const memory = createCPUGraphMemory();
    const normalize = (values: number[], lowest: number, highest: number) => {
      memory.write(raw, Uint32Array.from(values));
      memory.write(extent, Uint32Array.of(lowest, highest));
      executeCommandNodesOnCPU(normalization, memory);
      return Array.from(memory.readUint32(normalized));
    };
    expect(normalize([16777216, 16777217], 16777216, 16777217)).toEqual([0, 0x3f800000]);
    expect(normalize([16777217, 16777217], 16777217, 16777217)).toEqual([0, 0]);
    expect(normalize([7, 7], 7, 7)).toEqual([0, 0]);

    for (const [values, lowest, highest] of [
      [[15, 22], 11, 30],
      [[16777214, 16777216], 1, 16777216]
    ] as const) {
      // Run the normalizer in isolation with synthetic raw words and a supplied extent.
      const range = Math.fround(Math.fround(highest) - Math.fround(lowest));
      const previous = Float32Array.from(values, value =>
        Math.fround(Math.fround(Math.fround(value) - Math.fround(lowest)) / range)
      );
      expect(normalize(Array.from(values), lowest, highest)).toEqual(
        Array.from(new Uint32Array(previous.buffer))
      );
    }
  } finally {
    device.destroy();
  }
});
