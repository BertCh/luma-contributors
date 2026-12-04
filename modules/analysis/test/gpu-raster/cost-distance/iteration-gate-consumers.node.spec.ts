// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUTerrainStreamOrder} from '../../../src/gpu-terrain/hydrology/gpu-terrain-stream-order';
import {
  createSpillLoopState,
  createSpillResetNode,
  getSpillGateUse
} from '../../../src/gpu-terrain/hydrology/terrain-flow-spill-utils';
import {GPURasterSkeleton} from '../../../src/raster-analysis/gpu-raster-skeleton';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';

it('spill gates use the workgroup width of each shape and retain separate indirect slots', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const testCase of [
      {shapes: [[257, 64]], statusLength: 4, record: [5, 1, 1]},
      {
        shapes: [
          [257, 256],
          [257, 64]
        ],
        statusLength: 8,
        record: [2, 1, 1, 5, 1, 1]
      }
    ] as const) {
      const graph = new GPUCommandGraph(device);
      const operation = 'GPUTerrainFlow';
      const state = createSpillLoopState(graph, {
        id: 'spill',
        operation,
        shapes: testCase.shapes,
        statusLength: testCase.statusLength
      });
      const reset = createSpillResetNode(graph, {
        id: 'spill-reset',
        operation,
        state,
        statusLength: testCase.statusLength,
        enabledBindings: [],
        enabledExpression: 'true'
      });
      const memory = createCPUGraphMemory();
      memory.write(state.status, new Uint32Array(testCase.statusLength).fill(9));
      executeCommandNodesOnCPU([reset], memory);
      expect(Array.from(memory.readUint32(state.dispatch))).toEqual(testCase.record);
      const expectedStatus = new Uint32Array(testCase.statusLength);
      expectedStatus[1] = 1;
      expect(memory.readUint32(state.status)).toEqual(expectedStatus);
      for (let slot = 0; slot < testCase.shapes.length; slot++) {
        const id = `spill-round-${slot}`;
        expect(getSpillGateUse(state.gate, slot, id).condition).toEqual({
          id: `${id}-gate`,
          source: 'gpu',
          mode: 'indirect',
          buffer: state.dispatch.buffer,
          byteOffset: 12 * slot
        });
      }
    }
  } finally {
    device.destroy();
  }
});

it('raster skeleton plans and lowers the original thinning budget after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      grid: makeGPURasterMetadata({width: 4, height: 4}),
      input: createTransientView(graph, 'input', 'uint32', 16),
      maximumIterations: 1,
      output: {
        skeleton: createTransientView(graph, 'skeleton', 'uint32', 16),
        status: {converged: createTransientView(graph, 'converged', 'uint32', 1)}
      }
    };
    const skeleton = new GPURasterSkeleton(props);
    props.maximumIterations = 2;
    const nodes = skeleton.getCommandNodes(graph);
    expect(skeleton.estimatedCommandNodeCount).toBe(10);
    expect(nodes).toHaveLength(skeleton.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.condition).map(node => node.id)).toEqual([
      'raster-skeleton-0-0',
      'raster-skeleton-0-1',
      'raster-skeleton-1-0',
      'raster-skeleton-1-1'
    ]);
  } finally {
    device.destroy();
  }
});

it('terrain stream order lowers the original pull budget after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    // One 1,024-byte cell plane and the 1,280-byte gate table fit. A 2,048-byte tour plane does not.
    Object.assign(device.limits, {maxStorageBufferBindingSize: 1536});
    const graph = new GPUCommandGraph(device);
    const props = {
      grid: makeGPURasterMetadata({width: 32, height: 8}),
      flowDirections: createTransientView(graph, 'directions', 'uint32', 256),
      streams: createTransientView(graph, 'streams', 'uint32', 256),
      maximumIterations: 1,
      output: {streamOrder: createTransientView(graph, 'order', 'uint32', 256)}
    };
    const streamOrder = new GPUTerrainStreamOrder(props);
    props.maximumIterations = 2;
    const nodes = streamOrder.getCommandNodes(graph);
    expect(nodes.filter(node => node.condition).map(node => node.id)).toEqual([
      'terrain-stream-order-order-round-0'
    ]);
    const [gate] = getParsedKernelSources(nodes).getConfigurations(
      'terrain-stream-order-order-gate-0'
    );
    expect(gate.source).toMatch(/iterationCount >= 1u/);
  } finally {
    device.destroy();
  }
});
