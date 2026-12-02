// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUClassificationFit} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-classification-fit';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

function executeFit(
  observations: number[],
  assignments: number[],
  classCount: number,
  modelReciprocalDivision = false
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const rows = observations.length;
    const slots = classCount + 1;
    const values = createTransientView(graph, 'values', 'float32', rows);
    const classes = createTransientView(graph, 'classes', 'uint32', rows);
    const output = {
      counts: createTransientView(graph, 'counts', 'uint32', slots),
      medians: createTransientView(graph, 'medians', 'float32', slots),
      absoluteDeviations: createTransientView(graph, 'absolute', 'float32', slots),
      squaredDeviations: createTransientView(graph, 'squared', 'float32', slots),
      summary: createTransientView(graph, 'summary', 'float32', 5)
    };
    const nodes = new GPUClassificationFit({values, classes, classCount, output}).getCommandNodes(
      graph
    );
    const record = getWGSLKernelNodeRecord(graph, 'classification-fit-stats')!;
    const memory = createCPUGraphMemory();
    memory.write(values, Float32Array.from(observations));
    // Seed the two stable sorts. The CPU interpreter cannot synchronize workgroup barriers,
    // so execute the production statistics body with a single lane per slot.
    const rowsByValue = observations
      .map((_, row) => row)
      .sort((firstRow, secondRow) => observations[firstRow] - observations[secondRow]);
    const rowsByClass = [...rowsByValue].sort(
      (firstRow, secondRow) => assignments[firstRow] - assignments[secondRow]
    );
    for (const [name, data] of [
      ['rowsByValue', rowsByValue],
      ['rowsByClass', rowsByClass],
      ['sortedClassKeys', rowsByClass.map(row => assignments[row])]
    ] as const) {
      memory.write(
        record.bindings.find(binding => binding.name === name)!.view,
        Uint32Array.from(data)
      );
    }
    const stats = createWGSLKernelNode(graph, {
      id: 'serial-fit-stats',
      operation: 'ClassificationFitTest',
      invocationCount: slots,
      workgroupSize: 2,
      bindings: record.bindings,
      declarations: record
        .declarations!.replace('const LANES: u32 = 256u;', 'const LANES: u32 = 1u;')
        .replace('var<workgroup> scratch:', 'var<private> scratch:')
        .replaceAll('workgroupBarrier();', ''),
      body: record.body.replace('let lane = localInvocationIndex;', 'let lane = 0u;')
    });
    let summary = nodes.find(node => node.id === 'classification-fit-summary')!;
    if (modelReciprocalDivision) {
      const summaryRecord = getWGSLKernelNodeRecord(graph, summary.id)!;
      const declarations = summaryRecord.declarations!.replace(
        /1\.0 - ([\w.]+) \/ ([\w.]+)/g,
        'fma(-$1, 1.0 / $2, 1.0)'
      );
      expect(declarations).not.toBe(summaryRecord.declarations);
      summary = createWGSLKernelNode(graph, {
        id: 'reciprocal-fit-summary',
        operation: 'ClassificationFitTest',
        invocationCount: slots,
        bindings: summaryRecord.bindings,
        declarations,
        body: summaryRecord.body
      });
    }
    executeCommandNodesOnCPU([stats, summary], memory);
    const deviations = memory.readFloat32(
      record.bindings.find(binding => binding.name === 'deviations')!.view
    );
    return {
      medians: memory.readFloat32(output.medians),
      absolute: memory.readFloat32(output.absoluteDeviations),
      squared: memory.readFloat32(output.squaredDeviations),
      summary: memory.readFloat32(output.summary),
      exponents: Array.from(deviations.filter((_, index) => index % 3 === 2))
    };
  } finally {
    device.destroy();
  }
}

it('keeps extreme classification ratios independent of dimensional overflow and underflow', () => {
  const tiny = 2 ** -80;
  const large = 2 ** 127;
  const tinyFit = executeFit([0, tiny], [0, 0], 1);
  expect(Array.from(tinyFit.summary)).toEqual([0, tiny, tiny, 0, 0]);
  expect(Array.from(tinyFit.squared)).toEqual([0, 0]);
  const smallestNormal = 2 ** -126;
  const adjacentFit = executeFit([smallestNormal, smallestNormal + 2 ** -149], [0, 0], 1);
  expect(adjacentFit.summary[3]).toBe(0);
  const largeFit = executeFit([-large, large], [0, 0], 1);
  expect(largeFit.exponents).toEqual([127, 127]);
  expect(largeFit.summary[0]).toBe(0);
  expect(largeFit.summary[3]).toBe(0);
  const constantFit = executeFit([tiny, tiny], [0, 0], 1);
  expect(Array.from(constantFit.summary)).toEqual([1, 0, 0, 1, 0]);
});

it('publishes the unscaled middle observation when deviation scaling erases it', () => {
  const tiny = 2 ** -80;
  const large = 2 ** 127;
  const fit = executeFit([-large, tiny, large], [0, 0, 0], 1);
  expect(Array.from(fit.medians)).toEqual([tiny, tiny]);
  expect(fit.summary[0]).toBe(0);
});

it('computes an even median from the two central observations at extreme magnitudes', () => {
  const tiny = 2 ** -126;
  const large = 2 ** 127;
  const smallMidpoint = executeFit([-large, tiny, 2 * tiny, large], [0, 0, 0, 0], 1);
  expect(Array.from(smallMidpoint.medians)).toEqual([1.5 * tiny, 1.5 * tiny]);
  const largeMidpoint = executeFit([-large, large - 2 ** 103], [0, 0], 1);
  expect(Array.from(largeMidpoint.medians)).toEqual([-(2 ** 102), -(2 ** 102)]);
});

it('returns exactly zero for equal extreme deviations with rounded reciprocal division', () => {
  const round = Math.fround;
  const large = 2 ** 127;
  const observations = [-large, large / 2];
  const [lower, upper] = observations.map(value => round(value / large));
  const median = round(lower * 0.5 + upper * 0.5);
  const absolute = round(Math.abs(round(lower - median)) + Math.abs(round(upper - median)));
  expect(absolute).toBe(1.5);
  // The residual from a rounded reciprocal and one final rounding matches the Metal failure.
  expect(round(1 - absolute * round(1 / absolute))).toBe(-(2 ** -25));
  const fit = executeFit(observations, [0, 0], 1, true);
  expect(fit.summary[0]).toBe(0);
  expect(fit.summary[3]).toBe(0);

  // One class straddles the other. Both absolute sums are 1.515625 in the pooled scale.
  const mixedFit = executeFit([...observations, -large / 128, large / 128], [0, 0, 1, 1], 2, true);
  expect(mixedFit.exponents).toEqual([127, 120, 127]);
  expect(mixedFit.summary[0]).toBe(0);
});

it('keeps the ordinary float32 deviation and fit words across a magnitude sweep', () => {
  const words = (values: Float32Array) => new Uint32Array(values.buffer);
  for (let exponent = -32; exponent <= 56; exponent += 8) {
    const scale = 2 ** exponent;
    const values = [-7, -3, 2, 12].map(value => value * scale);
    const actual = executeFit(values, [0, 0, 1, 1], 2);
    expect(actual.exponents).toEqual([0, 0, 0]);
    const round = Math.fround;
    const add = (sum: number, term: number) => round(sum + term);
    const oldDeviations = [values.slice(0, 2), values.slice(2), values].map(slot => {
      const lower = slot[slot.length / 2 - 1];
      const upper = slot[slot.length / 2];
      const median =
        lower < 0 && upper >= 0
          ? round(lower * 0.5 + upper * 0.5)
          : round(lower + round(upper - lower) * 0.5);
      const offsets = slot.map(value => round(value - median));
      const mean = round(offsets.reduce(add, 0) / slot.length);
      return {
        median,
        absolute: offsets.map(Math.abs).reduce(add, 0),
        squared: offsets.map(offset => round(round(offset - mean) ** 2)).reduce(add, 0)
      };
    });
    const [first, second, overall] = oldDeviations;
    const withinAbsolute = add(first.absolute, second.absolute);
    const withinSquared = add(first.squared, second.squared);
    const oldSummary = Float32Array.of(
      1 - round(withinAbsolute / overall.absolute),
      withinAbsolute,
      overall.absolute,
      1 - round(withinSquared / overall.squared),
      withinSquared
    );
    expect(words(actual.absolute)).toEqual(
      words(Float32Array.from(oldDeviations, slot => slot.absolute))
    );
    expect(words(actual.squared)).toEqual(
      words(Float32Array.from(oldDeviations, slot => slot.squared))
    );
    expect(words(actual.summary)).toEqual(words(oldSummary));
    expect(words(actual.medians)).toEqual(
      words(Float32Array.from(oldDeviations, slot => slot.median))
    );
  }
});
