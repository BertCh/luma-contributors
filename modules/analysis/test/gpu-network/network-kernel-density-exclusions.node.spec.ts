// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkKernelDensity} from '../../src/gpu-network/network-point-process/gpu-network-kernel-density';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

it('marks only out-of-domain exclusion words as invalid-count contributions', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const view = <Format extends 'uint32' | 'float32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const distances = view('distances', 'float32', 3);
    const quadratureLengths = view('lengths', 'float32', 3);
    const excludedEventIds = view('exclusions', 'uint32', 3);
    const intensity = view('intensity', 'float32', 3);
    const validity = view('validity', 'uint32', 3);
    const nodes = new GPUNetworkKernelDensity({
      distances,
      quadratureLengths,
      excludedEventIds,
      eventCount: 1,
      bandwidth: 2,
      output: {
        intensity,
        validity,
        kernelMass: view('mass', 'float32', 1),
        status: {invalidCount: view('invalid-count', 'uint32', 1)}
      }
    }).getCommandNodes(graph);
    const markerId = 'network-kernel-density-mark-invalid-queries';
    const markerIndex = nodes.findIndex(node => node.id === markerId);
    const invalidQueries = getWGSLKernelNodeRecord(graph, markerId)?.bindings.find(
      binding => binding.name === 'invalidQueries'
    )?.view;
    expect(invalidQueries).toBeDefined();
    const memory = createCPUGraphMemory();
    memory.write(distances, Float32Array.of(0, 0, 0));
    memory.write(quadratureLengths, Float32Array.of(1, 1, 0));
    memory.write(excludedEventIds, Uint32Array.of(1, 0xffffffff, 0));

    // The GPU test runs the upstream reduction and checks the final scalar.
    executeCommandNodesOnCPU(nodes.slice(0, markerIndex + 1), memory);
    expect(Array.from(memory.readFloat32(intensity))).toEqual([NaN, 0.5, 0]);
    expect(Array.from(memory.readUint32(validity))).toEqual([0, 1, 1]);
    expect(Array.from(memory.readUint32(invalidQueries!))).toEqual([1, 0, 0]);
  } finally {
    device.destroy();
  }
});
