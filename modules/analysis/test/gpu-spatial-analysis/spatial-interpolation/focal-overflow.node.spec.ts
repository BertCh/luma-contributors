// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUFocalStatistics} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-focal-statistics';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {FOCAL_OVERFLOW_CASES, getExactFocalMoments} from './focal-overflow-oracle';

it.each(FOCAL_OVERFLOW_CASES)('matches the hand-derived float32 words for $label', fixture => {
  const values = Float32Array.from(fixture.values);
  expect(getExactFocalMoments(values)).toEqual({
    count: values.length,
    sumWord: fixture.sumWord,
    meanWord: fixture.meanWord
  });
});

it('sums represented inputs and rounds signed subnormal mean ties', () => {
  expect(getExactFocalMoments(Float32Array.of(1 + 2 ** -24, -1, NaN, Infinity))).toEqual({
    count: 2,
    sumWord: 0,
    meanWord: 0
  });
  expect(getExactFocalMoments(Float32Array.of(-3 * 2 ** -149, 0))).toEqual({
    count: 2,
    sumWord: 0x80000003,
    meanWord: 0x80000002
  });
  expect(getExactFocalMoments(Float32Array.of(-(2 ** -149), 0))).toEqual({
    count: 2,
    sumWord: 0x80000001,
    meanWord: 0x80000000
  });
});

it('keeps exact replay behind the existing focal radius and overflow conditions', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      id: 'focal-overflow',
      values: createTransientView(graph, 'raster', 'float32', 1),
      grid: makeGPURasterMetadata({width: 1, height: 1}),
      parameters: createTransientView(graph, 'parameters', 'float32', 4),
      output: {
        mean: createTransientView(graph, 'mean', 'float32', 1),
        sum: createTransientView(graph, 'sum', 'float32', 1),
        standardDeviation: createTransientView(graph, 'deviation', 'float32', 1),
        range: createTransientView(graph, 'range', 'float32', 1)
      }
    };
    for (const maximumRadius of [-1, 1.5, 65]) {
      expect(() => new GPUFocalStatistics({...props, maximumRadius})).toThrow(
        /^focal-overflow maximumRadius must be an integer in \[0, 64\]$/
      );
    }
    const contributor = new GPUFocalStatistics({...props, maximumRadius: 64});
    expect(contributor.requiredHalo).toBe(64);
    const [moments, extremes] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    expect(moments.source).toMatch(
      /count \+= 1u;\s*if \(!needsSumReplay\)\s*{\s*needsSumReplay = exceedsFocalSumRange\(sum, value\);\s*if \(!needsSumReplay\)\s*{\s*sum \+= value;/
    );
    expect(moments.source).toMatch(
      /if \(isDefined && needsSumReplay\)\s*{\s*var accumulator: FocalSumWords;/
    );
    expect(moments.source).toContain('var scaledDownDeviation = needsSumReplay;');
    expect(moments.source).toContain('accumulateFocalValue(&accumulator, value);');
    expect(moments.source).toContain('divideFocalSumMagnitude(&accumulator, count);');
    expect(moments.source).toMatch(/}\s*else {\s*mean = sum \/ divisor;/);
    expect(moments.source).toContain('sumOut: array<u32>;');
    expect(moments.source).toContain('meanOut: array<u32>;');
    expect(extremes.source).not.toContain('FocalSumWords');
  } finally {
    device.destroy();
  }
});
