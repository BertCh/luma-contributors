// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPURankMarkov,
  type GPURankMarkovProps
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov';
import {computeRankMarkovOnCPU} from '../../../src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getRankDiagnosticsOracle,
  makeAveragePanel,
  makeOrdinalPanel,
  makePivotTilePanel
} from './rank-markov-diagnostics-oracle';

function makeProps(graph: GPUCommandGraph, stateCount: number): GPURankMarkovProps {
  return {
    values: createTransientView(graph, 'values', 'float32', stateCount * 2),
    periodCount: 2,
    output: {
      ranks: createTransientView(graph, 'ranks', 'uint32', stateCount * 2),
      counts: createTransientView(graph, 'counts', 'uint32', stateCount ** 2),
      steadyStates: createTransientView(graph, 'steady', 'float32', stateCount),
      stateSparsity: createTransientView(graph, 'sparsity', 'uint32', 2),
      status: {converged: createTransientView(graph, 'convergence', 'uint32', 1)}
    }
  };
}

it('matches CPU rank diagnostics to a constrained linear solve and hand-computed counts', () => {
  const averagePanel = makeAveragePanel('interpolated');
  const averageExpected = getRankDiagnosticsOracle(averagePanel);
  expect(averageExpected.converged).toBe(1);
  expect(averageExpected.stateSparsity).toEqual([2, 61]);
  expect(averageExpected.steadyStates[30]).toBeCloseTo(31 / 66, 12);
  expect(averageExpected.steadyStates[32]).toBeCloseTo(1 / 2, 12);
  expect(averageExpected.steadyStates[62]).toBeCloseTo(1 / 66, 12);
  expect(averageExpected.steadyStates[64]).toBeCloseTo(1 / 66, 12);
  expect(averageExpected.counts[32 * 65 + 30]).toBe(31);
  expect(averageExpected.counts[64 * 65 + 32]).toBe(1);

  for (const {panel, average, converged} of [
    {panel: makeOrdinalPanel(64, 'cycle'), average: false, converged: 1},
    {panel: makeOrdinalPanel(65, 'cycle'), average: false, converged: 1},
    {panel: makeOrdinalPanel(65, 'disconnected'), average: false, converged: 0},
    {panel: makeOrdinalPanel(65, 'missing'), average: false, converged: 1},
    {panel: makeOrdinalPanel(65, 'single'), average: false, converged: 1},
    {panel: makeAveragePanel('drains'), average: true, converged: 0},
    {panel: makeAveragePanel('entered-only'), average: true, converged: 0},
    {panel: averagePanel, average: true, converged: 1}
  ]) {
    const expected = getRankDiagnosticsOracle(panel);
    const actual = computeRankMarkovOnCPU(panel.values, {
      periodCount: panel.periodCount,
      tieOrder: average ? 'average' : 'row-id',
      missingPanel: 'interpolate'
    });
    expect(actual.ranks).toEqual(panel.ranks);
    expect(actual.counts).toEqual(expected.counts);
    expect(actual.rowTotals).toEqual(expected.rowTotals);
    expect([...actual.ignored]).toEqual([expected.ignored]);
    expect([...actual.stateSparsity]).toEqual(expected.stateSparsity);
    expect([...actual.converged]).toEqual([converged]);
    expect(expected.converged).toBe(converged);
    for (const [state, probability] of expected.steadyStates.entries()) {
      if (Number.isNaN(probability)) expect(actual.steadyStates[state]).toBeNaN();
      else expect(actual.steadyStates[state]).toBeCloseTo(probability, 7);
    }
  }
});

it('requires index 256 in both reductions for the largest pivot', () => {
  const panel = makePivotTilePanel();
  const expected = getRankDiagnosticsOracle(panel);
  const lastState = 257;
  const lowerStates = Array.from({length: lastState}, (_, state) => state);
  expect(
    lowerStates.filter(state => expected.counts[lastState * panel.stateCount + state])
  ).toEqual([256]);
  expect(
    lowerStates.filter(state => expected.counts[state * panel.stateCount + lastState])
  ).toEqual([256]);
  expect(expected.converged).toBe(1);
  expect(expected.steadyStates[lastState]).toBeCloseTo(1 / 258, 12);
});

it('refuses invalid tiled diagnostic ports and excessive steady-state command schedules', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {output, ...props} = makeProps(graph, 65);
    const paddedCounts = createTransientView(graph, 'padded-counts', 'uint32', 65 ** 2 + 2);
    const invalidOutputs: [GPURankMarkovProps['output'], RegExp][] = [
      [
        {...output, steadyStates: undefined},
        /^rank-markov output\.status\.converged needs output\.steadyStates/
      ],
      [
        {...output, steadyStates: createTransientView(graph, 'short-steady', 'float32', 64)},
        /^rank-markov output\.steadyStates must hold at least 65/
      ],
      [
        {...output, stateSparsity: createTransientView(graph, 'short-sparsity', 'uint32', 1)},
        /^rank-markov output\.stateSparsity must hold at least 2/
      ],
      [
        {...output, status: {converged: createTransientView(graph, 'long-status', 'uint32', 2)}},
        /^rank-markov output\.status\.converged length must equal 1/
      ],
      [
        {...output, steadyStates: createTransientView(graph, 'uint-steady', 'uint32', 65) as never},
        /^rank-markov-transitions output\.steadyStates.*float32/
      ],
      [
        {
          ...output,
          stateSparsity: createTransientView(graph, 'float-sparsity', 'float32', 2) as never
        },
        /^rank-markov-transitions output\.stateSparsity.*uint32/
      ],
      [
        {
          ...output,
          status: {converged: createTransientView(graph, 'float-status', 'float32', 1) as never}
        },
        /^rank-markov-transitions output\.status\.converged.*uint32/
      ],
      [
        {...output, homogeneity: createTransientView(graph, 'homogeneity', 'float32', 5)},
        /^rank-markov output\.homogeneity needs at least 2 conditions/
      ],
      [
        {
          ...output,
          counts: graph.createDataView(paddedCounts.buffer, {format: 'uint32', length: 65 ** 2}),
          stateSparsity: graph.createDataView(paddedCounts.buffer, {
            format: 'uint32',
            length: 2,
            byteOffset: 65 ** 2 * 4
          })
        },
        /^rank-markov-transitions output transition and diagnostic views must use separate buffers/
      ]
    ];
    for (const [badOutput, message] of invalidOutputs) {
      expect(() => new GPURankMarkov({...props, output: badOutput})).toThrow(message);
    }
    const excessive = makeProps(new GPUCommandGraph(device), 6500);
    expect(() => new GPURankMarkov(excessive)).toThrow(
      /^rank-markov estimated command node count.*32768/
    );
    expect(
      GPURankMarkov.getExecutionPlan({
        ...excessive,
        output: {...excessive.output, steadyStates: undefined, status: undefined}
      }).feasible
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('refuses tiled diagnostic outputs imported twice from one physical buffer', () => {
  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({byteLength: 516, usage: Buffer.STORAGE});
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 65);
    const descriptor = {byteLength: buffer.byteLength, usage: buffer.usage};
    const steadyHandle = graph.importBuffer({id: 'steady-import', ...descriptor}, buffer);
    const statusHandle = graph.importBuffer({id: 'status-import', ...descriptor}, buffer);
    expect(steadyHandle).not.toBe(statusHandle);
    const steadyStates = graph.createDataView(steadyHandle, {format: 'float32', length: 65});
    const converged = graph.createDataView(statusHandle, {
      format: 'uint32',
      byteOffset: 512,
      length: 1
    });
    expect(
      () =>
        new GPURankMarkov({...props, output: {...props.output, steadyStates, status: {converged}}})
    ).toThrow(
      /^rank-markov-transitions output transition and diagnostic views must use separate buffers/
    );
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('reports aligned dense bindings and rejects storage or allocation limits before declaring scratch', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 65);
    const countsStorage = createTransientView(graph, 'padded-counts', 'uint32', 65 ** 2 + 16);
    props.output.counts = graph.createDataView(countsStorage.buffer, {
      format: 'uint32',
      length: 65 ** 2,
      byteOffset: 64
    });
    const contributor = new GPURankMarkov(props);
    const requiredDenseBytes = 16900;
    const requiredAlignedBytes = requiredDenseBytes + 64;
    const plan = GPURankMarkov.getExecutionPlan(props, {
      maxBufferSize: requiredAlignedBytes,
      maxStorageBufferBindingSize: requiredDenseBytes - 1
    });
    expect(plan.bindings['diagnostic chainWork: states * states * 4']).toBe(requiredDenseBytes);
    expect(plan.bindings['output.counts']).toBe(requiredAlignedBytes);
    expect(
      plan.constraints.find(check => check.quantity.startsWith('diagnostic chainWork'))?.satisfied
    ).toBe(false);

    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    Object.assign(device.limits, {maxStorageBufferBindingSize: requiredDenseBytes - 1});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^rank-markov dense counts.*16900.*16899/
    );
    Object.assign(device.limits, {
      maxStorageBufferBindingSize: requiredAlignedBytes,
      maxBufferSize: requiredAlignedBytes - 1
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^rank-markov output\.counts.*16964.*16963/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('keeps the 64-state kernel and budgets the gated tiled schedule above it', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const stateCount of [64, 65]) {
      const graph = new GPUCommandGraph(device);
      const contributor = new GPURankMarkov(makeProps(graph, stateCount));
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      if (stateCount === 64) {
        expect(nodes.some(node => node.workload?.variant === 'steady-states')).toBe(true);
        continue;
      }
      for (const [variant, count] of [
        ['escape', 64],
        ['eliminate', 64],
        ['back-substitute', 64],
        ['normalize', 1]
      ] as const) {
        const gated = nodes.filter(
          node => node.workload?.variant === `tiled-diagnostic-${variant}`
        );
        expect(gated).toHaveLength(count);
        expect(gated.every(node => node.condition?.source === 'gpu')).toBe(true);
      }
      const publication = nodes.find(node => node.workload?.variant === 'tiled-diagnostic-publish');
      expect(publication).toBeDefined();
      expect(publication?.condition).toBeUndefined();
      for (const [phase, count] of [
        ['escape', 64],
        ['back-substitute', 64],
        ['normalize', 1]
      ] as const) {
        const prepare = nodes.filter(
          node => node.workload?.variant === `tiled-diagnostic-prepare-${phase}`
        );
        expect(prepare).toHaveLength(count);
        expect(prepare.every(node => node.condition === undefined)).toBe(true);
      }
      const kernels = getGPUCommandNodeKernelSources(nodes);
      const diagnosticKernels = kernels.filter(kernel =>
        kernel.id.includes('-transitions-diagnostics-')
      );
      const distinctKernels = new Map(
        diagnosticKernels.map(kernel => [kernel.configurationKey, kernel])
      );
      for (const kernel of distinctKernels.values()) {
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
      const backSubstitution = diagnosticKernels.find(kernel =>
        /-diagnostics-back-substitute-/.test(kernel.id)
      );
      expect(backSubstitution?.source).toMatch(
        /if \(isLogZero\(weightedIncoming\)\)\s*\{\s*control\[controlOffset \+ 1u\] = 1u;\s*return;\s*\}\s*let logWeight = weightedIncoming - log/
      );
      for (const phase of ['escape', 'back-substitute'] as const) {
        const prepare = diagnosticKernels.find(kernel => kernel.id.includes(`-prepare-${phase}-`));
        expect(prepare?.source).toMatch(
          /if \(control\[controlOffset \+ 1u\] != 0u \|\| pivot <= control\[controlOffset\][\s\S]*?dispatch\[dispatchOffset \+ 0u\] = 0u/
        );
      }
    }
  } finally {
    device.destroy();
  }
});
