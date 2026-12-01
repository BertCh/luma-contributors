// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUContributorOperation} from '../../../src/analysis-core/operations/gpu-contributor-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';

it.each(['values', '__proto__'])('uses ordinary graph compilation for value %s', async name => {
  const device = createNullWebGPUDevice();
  const compile = vi.spyOn(GPUGraph.prototype, 'compile');
  try {
    const output = await runOperationGraph(device, {
      inputs: {[name]: {format: 'uint32', values: Uint32Array.of(7)}},
      operations: [],
      outputs: [name]
    });
    expect(Object.hasOwn(output, name)).toBe(true);
    expect(output[name]).toEqual(Uint32Array.of(7));
    expect(compile).toHaveBeenCalledExactlyOnceWith(device, {
      outputs: [name],
      outputLocations: {[name]: 'cpu'}
    });
  } finally {
    compile.mockRestore();
    device.destroy();
  }
});

it('uses built-in compilation options for a graph with a contributor operation', async () => {
  const operation = new GPUContributorOperation({
    id: 'copy',
    inputs: {source: 'values'},
    outputs: {result: {value: 'copied', format: 'uint32', length: 1}},
    createContributor: () => ({getCommandNodes: () => []})
  });
  const device = createNullWebGPUDevice();
  const compileStopped = new Error('Stop before GPU execution');
  const compile = vi.spyOn(GPUGraph.prototype, 'compile').mockImplementationOnce(() => {
    throw compileStopped;
  });
  try {
    await expect(
      runOperationGraph(device, {
        inputs: {values: {format: 'uint32', values: Uint32Array.of(7)}},
        operations: [operation],
        outputs: ['copied']
      })
    ).rejects.toBe(compileStopped);
    expect(compile).toHaveBeenCalledOnce();
    expect(compile.mock.calls[0][1]).not.toHaveProperty('lowerings');
  } finally {
    compile.mockRestore();
    operation.destroy();
    device.destroy();
  }
});
