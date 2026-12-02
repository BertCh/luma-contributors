// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {ScalarData, WgslExec} from 'wgsl_reflect';
import {GPUSpaceTimeCrossCorrelation} from '../../../src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation';
import {
  recordWGSLKernelNodes,
  getWGSLKernelNodeRecord
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {SCALED_QUOTIENT_WGSL} from '../../../src/analysis-core/kernels/scaled-quotient-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

it('normalizes through bounded mantissas instead of a potentially flushed reciprocal', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    recordWGSLKernelNodes(graph);
    const first = createTransientView(graph, 'first', 'float32', 4);
    const second = createTransientView(graph, 'second', 'float32', 4);
    const correlations = createTransientView(graph, 'correlations', 'float32', 1);
    const pValues = createTransientView(graph, 'p-values', 'float32', 1);
    const nodes = new GPUSpaceTimeCrossCorrelation({
      first,
      second,
      cellCount: 1,
      periodCount: 4,
      lags: [0],
      layout: 'cell-major',
      output: {correlations, pValues}
    }).getCommandNodes(graph);
    const record = getWGSLKernelNodeRecord(graph, nodes[0].id)!;
    expect(record.body).not.toMatch(/\/ (?:firstScale|secondScale)\b/);
    expect(record.body).toContain(
      'getScaledQuotient(firstMinimum - firstOrigin, firstScale, 1.0, firstPower)'
    );
    expect(record.declarations).toContain(SCALED_QUOTIENT_WGSL);
    expect(record.body.match(/getScaledQuotient\(/g)).toHaveLength(6);
  } finally {
    device.destroy();
  }
});

function correlate(firstValues: number[], secondValues: number[]) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    const first = createTransientView(graph, 'first', 'float32', firstValues.length);
    const second = createTransientView(graph, 'second', 'float32', secondValues.length);
    const correlations = createTransientView(graph, 'correlations', 'float32', 1);
    const pValues = createTransientView(graph, 'p-values', 'float32', 1);
    const testedCount = createTransientView(graph, 'tested-count-output', 'uint32', 1);
    memory.write(first, Float32Array.from(firstValues));
    memory.write(second, Float32Array.from(secondValues));
    executeCommandNodesOnCPU(
      new GPUSpaceTimeCrossCorrelation({
        first,
        second,
        periodCount: firstValues.length,
        layout: 'cell-major',
        cellCount: 1,
        lags: [0],
        output: {correlations, pValues, testedCount}
      }).getCommandNodes(graph),
      memory
    );
    return {
      words: [memory.readUint32(correlations)[0], memory.readUint32(pValues)[0]],
      testedCount: memory.readUint32(testedCount)[0]
    };
  } finally {
    device.destroy();
  }
}

it.each([-12000000, 12000000])('preserves exact correlation after translation by %d', offset => {
  const ordinary = [0, 1, 2, 3];
  const translated = ordinary.map(value => value + offset);
  expect(correlate(translated, ordinary).words).toEqual([0x3f800000, 0]);
  expect(correlate(ordinary, translated).words).toEqual([0x3f800000, 0]);
});

it('retains ordinary correlation and Fisher p-value words', () => {
  expect(correlate([4, 1, 6, 2, 9, 7], [3, 8, 4, 5, 7, 12]).words).toEqual([
    1048557297, 1059625156
  ]);
});

it('keeps an exact correlation when a series with an odd range is translated', () => {
  const ordinary = [1, 2, 3, 4];
  const translated = ordinary.map(value => value + 12000000);
  expect(correlate(ordinary, ordinary).words).toEqual([0x3f800000, 0]);
  expect(correlate(translated, ordinary).words).toEqual([0x3f800000, 0]);
  expect(correlate(ordinary, translated).words).toEqual([0x3f800000, 0]);
});

it('retains ordinary words for a series whose spread exceeds the narrow gate', () => {
  // Reference words from the expression before the narrow-spread path (master bed78b077).
  expect(correlate([1, 1.0001, 1.0002, 1.0003], [3, 8, 4, 5]).words[0]).toBe(1039438873);
});

it.each([
  {mode: 'gradual underflow', flush: false},
  {mode: 'flush to zero', flush: true}
])('counts a narrow tiny series in either input with $mode', ({flush}) => {
  const evaluate = WgslExec.prototype._evalBinaryOp;
  const flushArithmetic = flush
    ? vi.spyOn(WgslExec.prototype, '_evalBinaryOp').mockImplementation(function (
        this: WgslExec,
        expression,
        context
      ) {
        const result = evaluate.call(this, expression, context);
        if (
          result instanceof ScalarData &&
          result.data instanceof Float32Array &&
          Math.abs(result.value) < 2 ** -126
        ) {
          result.data[0] = Math.sign(result.value) * 0;
        }
        return result;
      })
    : undefined;
  try {
    const ordinary = [0, 1, 2, 3];
    const tiny = ordinary.map(value => 2 ** -120 + value * 2 ** -143);
    const expected = {words: [0x3f800000, 0], testedCount: 1};
    expect(correlate(tiny, ordinary)).toEqual(expected);
    expect(correlate(ordinary, tiny)).toEqual(expected);
  } finally {
    flushArithmetic?.mockRestore();
  }
});
