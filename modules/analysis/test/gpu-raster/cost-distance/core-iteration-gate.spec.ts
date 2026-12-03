// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createGatedLoopNodes,
  createIterationResetNode,
  createIterationState
} from '../../../src/analysis-core/kernels/iteration-gate/index';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeIterationGateReference} from './core-iteration-gate-reference';

const OPERATION = 'core-iteration-gate';
const MAXIMUM_ITERATIONS = 7;
const GROUP_SIZE = 4;
// Two workgroups make the gated record distinguishable from the single-thread control dispatch.
const INVOCATION_COUNT = 257;
const OBSERVATION_WORD_COUNT = 12; // first visits, four state words, both records, last visits

it('GPU iteration gates replay with the same records and stop work after the converged group', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const settingsBuffer = createInputBuffer(device, Uint32Array.of(0));
  const observationsBuffer = createOutputBuffer(device, OBSERVATION_WORD_COUNT);
  try {
    const settings = importGraphBuffer(graph, 'settings', settingsBuffer, 'uint32', 1);
    const observations = importGraphBuffer(
      graph,
      'observations',
      observationsBuffer,
      'uint32',
      OBSERVATION_WORD_COUNT
    );
    const state = createIterationState(graph, 'relax', OPERATION, INVOCATION_COUNT);
    graph.add([
      createIterationResetNode(graph, {id: 'relax-reset', operation: OPERATION, state}),
      createWGSLKernelNode(graph, {
        id: 'clear-visits',
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'observations', view: observations, type: 'u32', access: 'read_write'},
          {name: 'dispatch', view: state.dispatch, type: 'u32', access: 'read'}
        ],
        body: `observations[observationsOffset] = 0u;
  observations[observationsOffset + 8u] = dispatch[dispatchOffset];
  observations[observationsOffset + 9u] = dispatch[dispatchOffset + 1u];
  observations[observationsOffset + 10u] = dispatch[dispatchOffset + 2u];
  observations[observationsOffset + 11u] = 0u;`
      }),
      ...createGatedLoopNodes(graph, {
        id: 'relax',
        gateId: 'relax-gate',
        operation: OPERATION,
        state,
        maximumIterations: MAXIMUM_ITERATIONS,
        groupSize: GROUP_SIZE,
        createRound: ({nodeId, slotBinding, markChangedWGSL, condition, extraResources}) =>
          createWGSLKernelNode(graph, {
            id: nodeId,
            operation: OPERATION,
            invocationCount: INVOCATION_COUNT,
            workgroupSize: 256,
            bindings: [
              {name: 'settings', view: settings, type: 'u32', access: 'read'},
              {name: 'observations', view: observations, type: 'u32', access: 'read_write'},
              {name: 'status', view: state.status, type: 'atomic<u32>', access: 'read_write'},
              slotBinding
            ],
            body: `if (index == ${INVOCATION_COUNT - 1}u) {
    observations[observationsOffset + 11u] += 1u;
  }
  if (index != 0u) { return; }
  let visits = observations[observationsOffset];
  observations[observationsOffset] = visits + 1u;
  if (visits < settings[settingsOffset]) { ${markChangedWGSL} }`,
            condition,
            extraResources
          })
      }),
      createWGSLKernelNode(graph, {
        id: 'read-final-record',
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'observations', view: observations, type: 'u32', access: 'read_write'},
          {name: 'status', view: state.status, type: 'u32', access: 'read'},
          {name: 'dispatch', view: state.dispatch, type: 'u32', access: 'read'}
        ],
        body: `observations[observationsOffset + 1u] = status[statusOffset];
  observations[observationsOffset + 2u] = status[statusOffset + 1u];
  observations[observationsOffset + 3u] = status[statusOffset + 2u];
  observations[observationsOffset + 4u] = status[statusOffset + 3u];
  observations[observationsOffset + 5u] = dispatch[dispatchOffset];
  observations[observationsOffset + 6u] = dispatch[dispatchOffset + 1u];
  observations[observationsOffset + 7u] = dispatch[dispatchOffset + 2u];`
      })
    ]);
    const compiled = graph.compile();
    try {
      const rounds = compiled.preflight.nodes.filter(node => /^relax-\d+$/.test(node.id));
      expect(rounds).toHaveLength(MAXIMUM_ITERATIONS);
      expect(compiled.preflight.conditionalNodeCount).toBe(MAXIMUM_ITERATIONS);
      for (const node of rounds) {
        expect(node.condition).toEqual({
          id: `${node.id}-gate`,
          source: 'gpu',
          mode: 'indirect',
          bufferId: 'relax-dispatch',
          byteOffset: 0
        });
      }
      // Early convergence, exhaustion on replay, then convergence on the final budgeted round.
      for (const improvingRounds of [1, 7, 6]) {
        settingsBuffer.write(Uint32Array.of(improvingRounds));
        submitGraph(device, compiled);
        const expected = computeIterationGateReference(
          MAXIMUM_ITERATIONS,
          GROUP_SIZE,
          improvingRounds
        );
        const observed = await readUint32(observationsBuffer);
        expect(observed.slice(0, 5)).toEqual([expected.dispatchedRounds, ...expected.status]);
        expect(observed.slice(5, 8), 'closed indirect record').toEqual([0, 1, 1]);
        expect(observed.slice(8, 11), 'armed indirect record').toEqual([2, 1, 1]);
        expect(observed[11], 'visits by the last valid invocation').toBe(expected.dispatchedRounds);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    settingsBuffer.destroy();
    observationsBuffer.destroy();
  }
});
