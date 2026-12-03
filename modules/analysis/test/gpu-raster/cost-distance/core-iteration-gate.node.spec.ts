// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createGatedLoopNodes,
  createIterationGateNode,
  createIterationGateSlotTable,
  createIterationResetNode,
  createIterationState,
  getIterationCondition,
  validateIterationBudget
} from '../../../src/analysis-core/kernels/iteration-gate/index';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice, getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {computeIterationGateReference} from './core-iteration-gate-reference';

const OPERATION = 'core-iteration-gate';

it('counts logical rounds through the fixed point, with physical work through its group', () => {
  expect(computeIterationGateReference(7, 4, 1)).toEqual({
    dispatchedRounds: 4,
    status: [0, 0, 2, 1],
    iterationLimitReached: 0
  });
  expect(computeIterationGateReference(7, 4, 6)).toEqual({
    dispatchedRounds: 7,
    status: [0, 0, 7, 1],
    iterationLimitReached: 0
  });
  expect(computeIterationGateReference(7, 4, 7)).toEqual({
    dispatchedRounds: 7,
    status: [0, 0, 7, 0],
    iterationLimitReached: 1
  });
});

it('retains named iteration and slot-table limits and transient collision diagnostics', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const budget of [0, 1.5, NaN, 1025]) {
      expect(() => validateIterationBudget('solver', 'maximumIterations', budget)).toThrow(
        /^solver maximumIterations must be an integer in \[1, 1024\]$/
      );
    }
    expect(() => validateIterationBudget('solver', 'maximumIterations', 1)).not.toThrow();
    expect(() => validateIterationBudget('solver', 'maximumIterations', 1024)).not.toThrow();
    const graph = new GPUCommandGraph(device);
    for (const groupSize of [0, 1.5, 33]) {
      expect(() =>
        createIterationGateSlotTable(graph, {id: 'slot', operation: OPERATION, groupSize})
      ).toThrow(/^core-iteration-gate: gate group size must be an integer in \[1, 32\]$/);
    }
    const slots = createIterationGateSlotTable(graph, {
      id: 'slot',
      operation: OPERATION,
      contributorId: 'solver',
      groupSize: 32
    });
    expect(slots.getSlot(32).byteOffset - slots.getSlot(0).byteOffset).toBe(32 * 256);
    expect(() => slots.getSlot(33)).toThrow(
      /^core-iteration-gate gate slot must be an integer in \[0, 32\] \(the group size\)$/
    );
    expect(() =>
      createIterationGateSlotTable(graph, {
        id: 'slot',
        operation: OPERATION,
        contributorId: 'solver',
        groupSize: 1
      })
    ).toThrow(/^core-iteration-gate "solver": internal transient resource "slot-slots"/);
  } finally {
    device.destroy();
  }
});

it('keeps shared round conditions and group positions in the existing node order', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const state = createIterationState(graph, 'relax', OPERATION, 257);
    const nodes = createGatedLoopNodes(graph, {
      id: 'relax',
      gateId: 'relax-gate',
      operation: OPERATION,
      state,
      maximumIterations: 7,
      createRound: ({nodeId, slotBinding, markChangedWGSL, condition, extraResources}) =>
        createWGSLKernelNode(graph, {
          id: nodeId,
          operation: OPERATION,
          bindings: [
            {name: 'status', view: state.status, type: 'atomic<u32>', access: 'read_write'},
            slotBinding
          ],
          body: markChangedWGSL,
          invocationCount: 257,
          workgroupSize: 256,
          condition,
          extraResources
        })
    });
    expect(nodes.map(node => node.id)).toEqual([
      'relax-gate-slots-write',
      'relax-0',
      'relax-1',
      'relax-2',
      'relax-3',
      'relax-gate-0',
      'relax-4',
      'relax-5',
      'relax-6',
      'relax-gate-4'
    ]);
    const roundNodes = nodes.filter(node => /^relax-\d+$/.test(node.id));
    for (const node of roundNodes) {
      expect(node.condition).toEqual({
        id: `${node.id}-gate`,
        source: 'gpu',
        mode: 'indirect',
        buffer: state.dispatch.buffer,
        byteOffset: 0
      });
    }
    expect(nodes.filter(node => node.condition)).toEqual(roundNodes);
    const sources = getParsedKernelSources(nodes);
    const sourcesFor = (id: string) =>
      sources.getConfigurations(id).map(configuration => configuration.source);
    expect(sourcesFor('relax-0')).toEqual(sourcesFor('relax-6'));
    expect(sourcesFor('relax-0')[0]).toMatch(/1u << roundSlot\[roundSlotOffset\]/);
    expect(sourcesFor('relax-gate-0')).toEqual(sourcesFor('relax-gate-4'));
  } finally {
    device.destroy();
  }
});

it('a single-round gate stays armed up to the absolute continuation limit', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const status = createTransientView(graph, 'status', 'uint32', 5);
    const state = createIterationState(graph, 'loop', OPERATION, 257, 'solver', {
      status,
      limitWord: 4
    });
    const reset = createIterationResetNode(graph, {id: 'reset', operation: OPERATION, state});
    const gate = createIterationGateNode(graph, {
      id: 'gate',
      operation: OPERATION,
      state,
      maximumIterations: 3
    });
    const memory = createCPUGraphMemory();
    executeCommandNodesOnCPU([reset], memory);
    memory.write(status, Uint32Array.of(0, 1, 64, 0, 67));
    for (const count of [65, 66, 67]) {
      memory.write(status, Uint32Array.of(1));
      executeCommandNodesOnCPU([gate], memory);
      const enabled = count < 67 ? 1 : 0;
      expect(Array.from(memory.readUint32(status))).toEqual([0, enabled, count, 0, 67]);
      expect(Array.from(memory.readUint32(state.dispatch))).toEqual([2 * enabled, 1, 1]);
    }
  } finally {
    device.destroy();
  }
});

it('single-round gates stop subsequent work on convergence or exhaustion', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const state = createIterationState(graph, 'loop', OPERATION, 257);
    const reset = createIterationResetNode(graph, {id: 'reset', operation: OPERATION, state});
    const gate = createIterationGateNode(graph, {
      id: 'gate',
      operation: OPERATION,
      state,
      maximumIterations: 2
    });
    const laterRound = createWGSLKernelNode(graph, {
      id: 'later-round',
      operation: OPERATION,
      invocationCount: 257,
      workgroupSize: 256,
      bindings: [{name: 'status', view: state.status, type: 'atomic<u32>', access: 'read_write'}],
      body: 'atomicOr(&status[statusOffset], 1u);',
      ...getIterationCondition(state, 'later-round')
    });
    for (const improvingRounds of [0, 1, 2]) {
      const memory = createCPUGraphMemory();
      executeCommandNodesOnCPU([reset], memory);
      expect(Array.from(memory.readUint32(state.dispatch))).toEqual([2, 1, 1]);
      for (let round = 0; round < 2; round++) {
        if (round < improvingRounds) {
          executeCommandNodesOnCPU([laterRound], memory);
        }
        executeCommandNodesOnCPU([gate], memory);
      }
      const expected = computeIterationGateReference(2, 1, improvingRounds);
      expect(Array.from(memory.readUint32(state.status))).toEqual(expected.status);
      const previousWorkgroups = memory.workgroupCounts.get(laterRound.id) ?? 0;
      executeCommandNodesOnCPU([laterRound, gate], memory);
      expect(memory.workgroupCounts.get(laterRound.id) ?? 0).toBe(previousWorkgroups);
      expect(Array.from(memory.readUint32(state.status))).toEqual(expected.status);
      expect(Array.from(memory.readUint32(state.dispatch))).toEqual([0, 1, 1]);
    }
  } finally {
    device.destroy();
  }
});
