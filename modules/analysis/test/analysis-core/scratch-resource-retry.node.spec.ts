// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {allocateScratchResource} from '../../src/analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../src/analysis-core/kernels/contributor-transient-view';
import {createWGSLDispatchGate} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkCirculation} from '../../src/gpu-network/network-optimization/network-circulation/gpu-network-circulation';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {SCRATCH_RESOURCE_RETRY_CASES} from './scratch-resource-retry-oracle';

it.each(SCRATCH_RESOURCE_RETRY_CASES)('allocates archived scratch as $expectedId', fixture => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const occupied = fixture.occupied.map(id =>
      graph.importBuffer({id, byteLength: 4, usage: Buffer.STORAGE})
    );
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const scratch = createContributorTransientView(graph, 'owner-internal-status', 'uint32', 2, {
      recordedId: 'owner-status',
      usage: Buffer.STORAGE | Buffer.COPY_DST
    });

    expect(allocate.mock.calls.map(([descriptor]) => descriptor.id)).toEqual([
      ...fixture.occupied,
      fixture.expectedId
    ]);
    expect(scratch.buffer.id).toBe(fixture.expectedId);
    expect(scratch.buffer.transient).toBe(true);
    expect(scratch.buffer.usage).toBe(Buffer.STORAGE | Buffer.COPY_DST);
    expect(scratch.length).toBe(2);
    for (const handle of occupied) {
      expect(graph.createDataView(handle, {format: 'uint32', length: 1}).buffer).toBe(handle);
    }
  } finally {
    device.destroy();
  }
});

it.each([
  {requestedId: 'scratch', occupied: ['scratch', 'scratch-1']},
  {requestedId: 'scratch-1', occupied: ['scratch-1', 'scratch']}
])('tries each candidate only once when requesting $requestedId', ({requestedId, occupied}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    for (const id of occupied) createTransientView(graph, id, 'uint32', 1);
    const create = vi.fn((resourceId: string) =>
      createTransientView(graph, resourceId, 'uint32', 1)
    );

    const scratch = allocateScratchResource(requestedId, create, 'scratch');

    expect(create.mock.calls.map(([resourceId]) => resourceId)).toEqual([...occupied, 'scratch-2']);
    expect(scratch.buffer.id).toBe('scratch-2');
  } finally {
    device.destroy();
  }
});

it.each([
  {
    kind: 'another resource',
    failure: new Error('GPUCommandGraph resource id "archive" is already in use')
  },
  {kind: 'command ID', failure: new Error('GPUCommandGraph node id "private" is already in use')},
  {
    kind: 'different message',
    failure: new Error('GPUCommandGraph resource id "private" is already in use (detail)')
  },
  {kind: 'descriptor', failure: new RangeError('buffer byteLength exceeds the device limit')},
  {
    kind: 'non-Error',
    failure: {message: 'GPUCommandGraph resource id "private" is already in use'}
  }
])('propagates an error for $kind from the fallback by identity', ({failure}) => {
  // An erroneous third attempt returns so the retry regression fails the assertions promptly.
  const allocate = vi
    .fn((resourceId: string) => resourceId)
    .mockImplementationOnce(() => {
      throw new Error('GPUCommandGraph resource id "archive" is already in use');
    })
    .mockImplementationOnce(() => {
      throw failure;
    });

  let thrown: unknown;
  try {
    allocateScratchResource('archive', allocate, 'private');
  } catch (error) {
    thrown = error;
  }
  expect(thrown).toBe(failure);
  expect(allocate.mock.calls).toEqual([['archive'], ['private']]);
});

it('uses numbered dispatch scratch in the shared gate', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    createTransientView(graph, 'gate', 'uint32', 1);
    createTransientView(graph, 'gate-1', 'uint32', 1);
    const props = {
      id: 'gate',
      operation: 'ScratchTest',
      shapes: [
        [1, 2],
        [2, 2]
      ]
    } as const;

    const gate = createWGSLDispatchGate(graph, props);
    expect(gate.view.buffer.id).toBe('gate-2');
    expect(gate.view.buffer.usage).toBe(Buffer.STORAGE | Buffer.INDIRECT);
    expect(gate.view.length).toBe(6);
    expect(gate.binding.view).toBe(gate.view);
    expect(gate.getGate(1).condition).toMatchObject({
      id: 'gate-2-1',
      buffer: gate.view.buffer,
      byteOffset: 12
    });
  } finally {
    device.destroy();
  }
});

it('keeps circulation command IDs when state and dispatch scratch collide', () => {
  const device = createNullWebGPUDevice();
  const build = (reserveIds: boolean) => {
    const graph = new GPUCommandGraph(device);
    const port = <Format extends 'uint32' | 'uint32x2' | 'sint32'>(id: string, format: Format) =>
      createTransientView(graph, id, format, 1);
    if (reserveIds) {
      graph.createTransientTexture({
        id: 'circulation-state',
        width: 1,
        height: 1,
        format: 'rgba8unorm',
        usage: Texture.COPY_SRC
      });
      port('circulation-dispatch', 'uint32');
      port('circulation-dispatch-1', 'uint32');
    }
    const contributor = new GPUNetworkCirculation({
      id: 'circulation',
      nodeCount: 1,
      edges: port('edges', 'uint32x2'),
      capacities: port('capacities', 'uint32'),
      costs: port('costs', 'sint32'),
      maximumIterations: 1,
      output: {
        flow: port('flow', 'uint32'),
        exactCost: port('exact-cost', 'uint32x2'),
        validity: port('validity', 'uint32'),
        status: {complete: port('complete', 'uint32')}
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    graph.add(nodes);
    return nodes;
  };

  try {
    const ordinary = build(false);
    const fallback = build(true);
    const expectedIds = [
      'circulation-initialize',
      'circulation-search-0',
      'circulation-gate-0',
      'circulation-search-1',
      'circulation-publish',
      'circulation-status'
    ];
    expect(ordinary.map(node => node.id)).toEqual(expectedIds);
    expect(fallback.map(node => node.id)).toEqual(expectedIds);
    expect(fallback.find(node => node.id === 'circulation-initialize')?.resources).toContainEqual(
      expect.objectContaining({
        buffer: expect.objectContaining({
          buffer: expect.objectContaining({id: 'circulation-state-1'})
        })
      })
    );
    expect(fallback.find(node => node.id === 'circulation-search-0')?.condition).toMatchObject({
      buffer: {id: 'circulation-dispatch-2'},
      byteOffset: 0
    });
  } finally {
    device.destroy();
  }
});
