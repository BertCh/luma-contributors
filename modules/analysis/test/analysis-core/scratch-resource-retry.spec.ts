// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createContributorTransientView} from '../../src/analysis-core/kernels/contributor-transient-view';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createOutputBuffer, readUint32, submitGraph} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  SCRATCH_RESOURCE_RETRY_CASES,
  SCRATCH_RESOURCE_RETRY_OUTPUT,
  SCRATCH_RESOURCE_RETRY_SENTINELS
} from './scratch-resource-retry-oracle';

const dispatchCases = [
  ...SCRATCH_RESOURCE_RETRY_CASES.map(fixture => ({...fixture, armed: true})),
  {...SCRATCH_RESOURCE_RETRY_CASES[3], armed: false}
];

it.each(dispatchCases)('publishes through $expectedId with armed=$armed', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const port = (id: string, words: readonly number[]) => {
    const buffer = createOutputBuffer(device, words.length);
    buffers.push(buffer);
    buffer.write(new Uint32Array(words));
    return {buffer, view: importGraphBuffer(graph, id, buffer, 'uint32', words.length)};
  };
  const operation = 'ScratchRetryTest';

  try {
    const callers = [...fixture.occupied, 'dispatch', 'dispatch-1'].map((id, index) => {
      const words = [100 + index];
      return {words, ...port(id, words)};
    });
    const {buffer: outputBuffer, view: output} = port(
      'published',
      SCRATCH_RESOURCE_RETRY_SENTINELS
    );
    const scratch = createContributorTransientView(graph, 'owner-internal-status', 'uint32', 2, {
      recordedId: 'owner-status'
    });
    const gate = createWGSLDispatchGate(graph, {
      id: 'dispatch',
      operation,
      shapes: [[2, 2]]
    });
    expect(scratch.buffer.id).toBe(fixture.expectedId);
    expect(gate.view.buffer.id).toBe('dispatch-2');
    graph.add([
      createWGSLKernelNode(graph, {
        id: 'seed',
        operation,
        invocationCount: 1,
        bindings: [getWGSLKernelBinding('scratch', scratch, 'read_write'), gate.binding],
        body: `scratch[scratchOffset] = 7u;
scratch[scratchOffset + 1u] = 13u;
${gate.armWGSL}
${fixture.armed ? '' : gate.disarmWGSL}`
      }),
      createWGSLKernelNode(graph, {
        id: 'publish',
        operation,
        workgroupSize: 2,
        invocationCount: 2,
        bindings: [
          getWGSLKernelBinding('scratch', scratch),
          getWGSLKernelBinding('result', output, 'read_write')
        ],
        ...gate.getGate(0),
        body: 'result[resultOffset + index] = scratch[scratchOffset + index] + 2u + index;'
      })
    ]);
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder).toEqual(['seed', 'publish']);
      submitGraph(device, compiled);
      expect(await readUint32(outputBuffer)).toEqual(
        fixture.armed ? SCRATCH_RESOURCE_RETRY_OUTPUT : SCRATCH_RESOURCE_RETRY_SENTINELS
      );
      for (const {buffer, words} of callers) expect(await readUint32(buffer)).toEqual(words);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
