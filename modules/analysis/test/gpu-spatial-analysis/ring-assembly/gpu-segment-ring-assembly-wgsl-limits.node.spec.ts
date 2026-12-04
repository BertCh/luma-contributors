// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUSegmentRingAssembly} from '../../../src/analysis-core/ring-assembly/index';
import {getRingShellScratchPlan} from '../../../src/analysis-core/ring-assembly/ring-assembly-planning';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';

it('GPUSegmentRingAssembly kernels stay within 8 storage bindings', () => {
  for (const pairedOpposites of [false, true]) {
    const graph = new GPUCommandGraph(createNullWebGPUDevice(), {
      id: `ring-limits-${pairedOpposites}`
    });
    let serial = 0;
    const view = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
      format: Format,
      length: number
    ) => createTransientView(graph, `ring-limit-${serial++}`, format, length);
    const nodes = new GPUSegmentRingAssembly({
      endpoints: view('float32x4', 16),
      count: view('uint32', 1),
      groups: view('uint32', 16),
      pairedOpposites,
      cancelOpposingSegments: true,
      output: {
        ringOffsets: view('uint32', 5),
        positions: view('float32x2', 32),
        ringShells: view('uint32', 4),
        status: {
          count: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    }).getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    expect(sources.length).toBeGreaterThan(10);
    for (const {id, source} of sources) {
      expect(getStorageBindingCount(source), `${id} storage bindings`).toBeLessThanOrEqual(8);
    }
    expect(sources.some(({id}) => id.includes('quantize-extent'))).toBe(true);
  }
});

it('shell indexing accepts the maximum isoband ring capacity within 128 MiB bindings', () => {
  const bindingLimit = 128 * 1024 * 1024;
  const ringCapacity = bindingLimit / 16;
  const device = createNullWebGPUDevice();
  device.limits.maxStorageBufferBindingSize = bindingLimit;
  const graph = new GPUCommandGraph(device);
  recordWGSLKernelNodes(graph);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32x2' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `maximum-shell-${serial++}`, format, length);
  // Transient views record shapes without allocating the maximum-sized buffers on the CPU.
  const nodes = new GPUSegmentRingAssembly({
    id: 'maximum-shells',
    endpoints: view('float32x4', 16),
    output: {
      positions: view('float32x2', 32),
      ringOffsets: view('uint32', ringCapacity + 1),
      ringShells: view('uint32', ringCapacity),
      status: {count: view('uint32', 1), overflow: view('uint32', 1)}
    }
  }).getCommandNodes(graph);
  const traversal = getWGSLKernelNodeRecord(graph, 'maximum-shells-ring-shells')!;
  expect(traversal.bindings).toHaveLength(8);
  const records = traversal.bindings.find(binding => binding.name === 'records')!.view;
  const bounds = traversal.bindings.find(binding => binding.name === 'ringBounds')!.view;
  // Sixteen endpoint rows can supply at most five independent nonzero area keys.
  expect(records.length * 4).toBe(96 * 1024 * 1024 + 5 * 19 * 4);
  expect(bounds.length * 4).toBe(bindingLimit);
  for (const {id, source} of getGPUCommandNodeKernelSources(nodes)) {
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
  }
});

it('accepts a counted shape with 2^21 endpoints and 2^22 positions at 128 MiB', () => {
  const bindingLimit = 128 * 1024 * 1024;
  const ringCapacity = 2 ** 21;
  const device = createNullWebGPUDevice();
  try {
    device.limits.maxStorageBufferBindingSize = bindingLimit;
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const contributor = new GPUSegmentRingAssembly({
      id: 'large-counted-shells',
      endpoints: createTransientView(graph, 'endpoints', 'float32x4', 2 ** 21),
      count: createTransientView(graph, 'count', 'uint32', 1),
      output: {
        positions: createTransientView(graph, 'positions', 'float32x2', 2 ** 22),
        ringOffsets: createTransientView(graph, 'offsets', 'uint32', ringCapacity + 1),
        ringShells: createTransientView(graph, 'shells', 'uint32', ringCapacity),
        status: {
          count: createTransientView(graph, 'rings-count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1)
        }
      }
    });
    contributor.getCommandNodes(graph);
    const traversal = getWGSLKernelNodeRecord(graph, 'large-counted-shells-ring-shells')!;
    const records = traversal.bindings.find(binding => binding.name === 'records')!.view;
    expect(records.length * 4).toBe(24 * 1024 * 1024 + Math.floor(2 ** 21 / 3) * 19 * 4);
    expect(traversal.bindings).toHaveLength(8);
  } finally {
    device.destroy();
  }
});

it('partitions the key words at the full legacy endpoint, ring and position binding sizes', () => {
  const bindingLimit = 128 * 1024 * 1024;
  const device = createNullWebGPUDevice();
  try {
    device.limits.maxStorageBufferBindingSize = bindingLimit;
    const {partitions} = getRingShellScratchPlan(
      device,
      'full-shell-bindings',
      2 ** 23,
      2 ** 23,
      2 ** 24
    );
    expect(partitions.map(({binding}) => binding)).toEqual(['records', 'ringOffsets', 'leafIds']);
    expect(partitions.map(({firstWord}) => firstWord)).toEqual([0, 2 ** 23, 2 ** 25 - 1]);
    expect(partitions[2].endWord).toBe(19 * Math.floor(2 ** 23 / 3));
    for (const {wordCount} of partitions) {
      expect(wordCount * 4).toBeLessThanOrEqual(bindingLimit);
    }
  } finally {
    device.destroy();
  }
});
