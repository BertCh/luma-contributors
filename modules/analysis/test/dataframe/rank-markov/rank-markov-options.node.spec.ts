// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computeRankMarkovOnCPU,
  CPURankMarkovOperation
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation';
import {
  GPURankMarkov,
  type GPURankMarkovProps
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov';
import {
  GPURankMarkovOperation,
  type RankMarkovOperationProps
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov-operation';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  GEOGRAPHIC_INTERPOLATION,
  INTERPOLATED_TIES,
  MISSING_RANK,
  RANK_MARKOV_OPTION_FIXTURES
} from './rank-markov-options-oracle';

it.each(
  Object.entries(RANK_MARKOV_OPTION_FIXTURES)
)('matches the hand-traced ranks and transitions for %s', (_name, fixture) => {
  const before = fixture.values.slice();
  const result = computeRankMarkovOnCPU(
    fixture.values,
    {periodCount: fixture.periodCount, tieOrder: 'average', missingPanel: 'interpolate'},
    fixture.mask
  );
  expect(result).toMatchObject(fixture.expected);
  expect(fixture.values).toEqual(before);
});

it('ranks the common complete case panel by default', () => {
  const fixture = INTERPOLATED_TIES;
  const complete = computeRankMarkovOnCPU(
    fixture.values,
    {periodCount: fixture.periodCount},
    fixture.mask
  );
  expect(complete.counts.length).toBe(36);
  expect(complete.rowTotals).toEqual(Uint32Array.of(4, 0, 0, 0, 0, 0));
  expect(complete.ignored).toEqual(Uint32Array.of(20));
  expect(complete.mobility.every(Number.isNaN)).toBe(true);
  expect(complete.ranks.slice(0, 6)).toEqual(
    Uint32Array.of(MISSING_RANK, 0, MISSING_RANK, MISSING_RANK, MISSING_RANK, MISSING_RANK)
  );
  const average = computeRankMarkovOnCPU(
    fixture.values,
    {periodCount: fixture.periodCount, tieOrder: 'average'},
    fixture.mask
  );
  expect(average.counts.length).toBe(121);
  expect(average.mobility.every(Number.isNaN)).toBe(true);
});

it.each([
  'full-rank',
  'geographic-rank'
] as const)('distinguishes %s transitions after interpolation', mode => {
  const fixture = GEOGRAPHIC_INTERPOLATION;
  const result = computeRankMarkovOnCPU(fixture.values, {
    mode,
    missingPanel: 'interpolate',
    periodCount: 3
  });
  expect(result.ranks).toEqual(fixture.ranks);
  expect(result.counts).toEqual(fixture.counts[mode]);
  expect(result.ignored).toEqual(Uint32Array.of(0));
});

it('preserves the CPU distinction between a finite subnormal and zero outside the portable GPU range', () => {
  const subnormal = 2 ** -149;
  const result = computeRankMarkovOnCPU(Float32Array.of(subnormal, 0, subnormal, 0), {
    periodCount: 2,
    tieOrder: 'average'
  });
  expect(result.ranks).toEqual(Uint32Array.of(0, 2, 0, 2));
  expect(result.counts).toEqual(Uint32Array.of(1, 0, 0, 0, 0, 0, 0, 0, 1));
});

it.each([
  'inherited',
  'non-enumerable'
] as const)('captures a %s tie option and reads props.output once', async placement => {
  const values = Float32Array.of(1, 1, 1, 1);
  const input: GPUCPUVector = {
    format: 'float32',
    length: values.length,
    chunks: [{values, length: values.length}],
    pack: () => values
  };
  let outputReads = 0;
  let tieOrderReads = 0;
  const output = {ranks: 'ranks', counts: 'counts'};
  const props: RankMarkovOperationProps = {
    values: 'values',
    rowCount: 2,
    periodCount: 2,
    get output() {
      outputReads++;
      return outputReads === 1 ? output : {ranks: 'secondRead', counts: 'counts'};
    }
  };
  const tieOptionOwner = placement === 'inherited' ? Object.create(null) : props;
  Object.defineProperty(tieOptionOwner, 'tieOrder', {
    configurable: true,
    get() {
      tieOrderReads++;
      return tieOrderReads === 1 ? 'row-id' : 'giddy';
    }
  });
  if (placement === 'inherited') Object.setPrototypeOf(props, tieOptionOwner);
  const operation = new CPURankMarkovOperation(props);
  output.ranks = 'mutatedAfterConstruction';
  Object.defineProperty(tieOptionOwner, 'tieOrder', {value: 'giddy'});
  const result = await operation.execute({inputs: {values: input}});
  expect(outputReads).toBe(1);
  expect(tieOrderReads).toBe(1);
  expect(result['ranks']).toEqual(Uint32Array.of(0, 1, 0, 1));
  expect(result['secondRead']).toBeUndefined();
});

function createProps(graph: GPUCommandGraph, rowCount = 3, periodCount = 3): GPURankMarkovProps {
  const stateCount = 2 * rowCount - 1;
  return {
    id: 'rank-options-test',
    values: createTransientView(graph, 'values', 'float32', rowCount * periodCount),
    periodCount,
    tieOrder: 'average',
    missingPanel: 'interpolate',
    output: {
      ranks: createTransientView(graph, 'ranks', 'uint32', rowCount * periodCount),
      counts: createTransientView(graph, 'counts', 'uint32', stateCount ** 2)
    }
  };
}

it('uses the first policy and output reads for both planning and construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const firstOutput = {
      ...props.output,
      counts: createTransientView(graph, 'ordinal-counts', 'uint32', 9)
    };
    let tieOrderReads = 0;
    let outputReads = 0;
    const inputProps: GPURankMarkovProps = {
      ...props,
      get tieOrder() {
        return ++tieOrderReads === 1 ? 'average' : 'row-id';
      },
      get output() {
        return ++outputReads === 1 ? firstOutput : props.output;
      }
    };
    const plan = GPURankMarkov.getExecutionPlan(inputProps, device.limits);
    expect(plan.feasible).toBe(false);
    expect(
      plan.constraints.find(check => check.quantity === 'output.counts must hold at least 25')
        ?.satisfied
    ).toBe(false);
    expect(tieOrderReads).toBe(1);
    expect(outputReads).toBe(1);

    tieOrderReads = 0;
    outputReads = 0;
    expect(() => new GPURankMarkov(inputProps)).toThrow(/output.counts must hold at least 25/);
    expect(tieOrderReads).toBe(1);
    expect(outputReads).toBe(1);
  } finally {
    device.destroy();
  }
});

it.each([
  'inherited',
  'non-enumerable'
] as const)('checks the full device binding of a %s count view', placement => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const counts = createTransientView(graph, 'oversized-counts', 'uint32', 64);
    const output = {...props.output};
    let countsReads = 0;
    const countsGetter = {
      get() {
        countsReads++;
        return counts;
      }
    };
    if (placement === 'inherited') {
      const prototype = Object.defineProperty({}, 'counts', {...countsGetter, enumerable: true});
      Reflect.deleteProperty(output, 'counts');
      Object.setPrototypeOf(output, prototype);
    } else {
      Object.defineProperty(output, 'counts', {...countsGetter, enumerable: false});
    }
    const plan = GPURankMarkov.getExecutionPlan(
      {...props, output},
      {maxStorageBufferBindingSize: 128, maxBufferSize: 128}
    );
    expect(countsReads).toBe(1);
    expect(plan.bindings['output.counts']).toBe(256);
    expect(plan.feasible).toBe(false);
    expect(plan.constraints.filter(check => !check.satisfied).map(check => check.quantity)).toEqual(
      ['output.counts']
    );
  } finally {
    device.destroy();
  }
});

it('refuses fractional row and period counts before declaring GPU operation ports', () => {
  const props: RankMarkovOperationProps = {
    id: 'rank-options-operation',
    values: 'values',
    rowCount: 2,
    periodCount: 2,
    tieOrder: 'average',
    output: {ranks: 'ranks', counts: 'counts'}
  };
  expect(() => new GPURankMarkovOperation({...props, rowCount: 1.5})).toThrow(
    /^rank-options-operation.*rowCount.*integer/
  );
  expect(() => new GPURankMarkovOperation({...props, periodCount: 2.5})).toThrow(
    /^rank-options-operation.*periodCount.*integer/
  );
});

it('validates policies and half-rank destinations, including 65-state diagnostics', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    expect(() => new GPURankMarkov({...props, missingPanel: 'unknown' as 'interpolate'})).toThrow(
      /^rank-options-test.*missingPanel must be complete-case or interpolate/
    );
    expect(() => new GPURankMarkov({...props, tieOrder: 'unknown' as 'average'})).toThrow(
      /^rank-options-test.*tieOrder must be giddy, row-id or average/
    );
    expect(() => new GPURankMarkov({...props, mode: 'geographic-rank'})).toThrow(
      /^rank-options-test.*tieOrder: 'average' requires mode: 'full-rank'/
    );
    expect(
      () =>
        new GPURankMarkov({
          ...props,
          output: {
            ...props.output,
            counts: createTransientView(graph, 'ordinal-counts', 'uint32', 9)
          }
        })
    ).toThrow(/^rank-options-test.*output.counts must hold at least 25/);
    expect(
      () =>
        new GPURankMarkov({
          ...props,
          output: {
            ...props.output,
            rowTotals: createTransientView(graph, 'ordinal-totals', 'uint32', 3)
          }
        })
    ).toThrow(/^rank-options-test.*output.rowTotals must hold at least 5/);
    const largerGraph = new GPUCommandGraph(device);
    const larger = createProps(largerGraph, 33);
    expect(new GPURankMarkov(larger).rankingMethod).toBe('pairwise');
    expect(
      () =>
        new GPURankMarkov({
          ...larger,
          output: {
            ...larger.output,
            steadyStates: createTransientView(largerGraph, 'steady', 'float32', 65)
          }
        })
    ).not.toThrow();
    expect(
      () =>
        new GPURankMarkov({
          ...larger,
          output: {
            ...larger.output,
            steadyStates: createTransientView(largerGraph, 'short-steady', 'float32', 64)
          }
        })
    ).toThrow(/^rank-options-test.*output\.steadyStates must hold at least 65/);
    expect(
      () =>
        new GPURankMarkov({
          ...props,
          values: createTransientView(graph, 'over-limit-values', 'float32', 32769 * 3)
        })
    ).toThrow(/^rank-options-test.*rowCount.*32768/);
  } finally {
    device.destroy();
  }
});

it('preflights panel and matrix bindings and uses bounded search in the generated GPU kernels', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph, 3, 259), rankingMethod: 'sorted' as const};
    const plan = GPURankMarkov.getExecutionPlan(props, device.limits);
    expect(plan.feasible).toBe(true);
    expect(plan.bindings['observation prefixes']).toBe(3108);
    expect(plan.bindings['dense counts: states * states * 4']).toBe(100);
    const contributor = new GPURankMarkov(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const interpolation = kernels.find(kernel => kernel.id.endsWith('-interpolate-panel'));
    const interpolationMain = interpolation?.source.split(/\bfn main\s*\(/)[1];
    expect(interpolationMain).toMatch(/\blowerBoundPrefixes\s*\(/);
    expect(interpolationMain).toMatch(/\bupperBoundPrefixes\s*\(/);
    const scatter = kernels.find(kernel => kernel.id.endsWith('-rank-scatter'));
    const scatterMain = scatter?.source.split(/\bfn main\s*\(/)[1];
    expect(scatterMain).toMatch(/\blowerBoundValueKeys\s*\(/);
    expect(scatterMain).toMatch(/\bupperBoundValueKeys\s*\(/);
    for (const kernel of kernels) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});
