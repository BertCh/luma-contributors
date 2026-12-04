// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The reference distribution of a permutation test as a histogram, with the observed statistic
// marked on it. The histogram is binned on the CPU from the GPU-written shuffled statistics, over a
// range that includes the observed value, and written into a render-only buffer.

import type {RunBuffer} from '../../../define-run';
import type {RunGlyph} from '../../../interaction';

export type ChartRectangle = readonly [number, number, number, number];

/** Padded value range used to place bars, markers and optional labels. */
export type ReferenceExtent = {
  minimum: number;
  maximum: number;
  mean: number;
  observed: number;
};

export type ReferenceSummary = {
  mean: number;
  /** Shuffled statistics at least as large as the observed one. */
  greaterCount: number;
  sampleCount: number;
};

/**
 * Bins `samples[start .. start + sampleCount)` into `histogram` (heights scaled so the tallest bin
 * is 1) and returns the baseline, shuffled mean, and observed marker in draw order.
 * If no finite samples or observed statistic are available, the buffer is left as written.
 * The padded endpoints must form a finite, positive span in JavaScript number arithmetic.
 * A window outside that limit also leaves the buffer as written and returns no chart.
 */
export function drawReferenceHistogram(options: {
  histogram: Pick<RunBuffer<'float32'>, 'format' | 'length' | 'write'>;
  samples: ArrayLike<number> | null;
  start?: number;
  sampleCount: number;
  observed: number;
  rectangle: ChartRectangle;
  world: {width: number; height: number};
}):
  | {glyphs: RunGlyph[]; summary: ReferenceSummary; extent: ReferenceExtent}
  | {glyphs: RunGlyph[]; summary: null; extent: null} {
  const {histogram, samples, observed, rectangle, world, sampleCount} = options;
  if (!samples || !Number.isFinite(observed)) return {glyphs: [], summary: null, extent: null};
  const start = options.start ?? 0;
  let minimum = observed;
  let maximum = observed;
  let total = 0;
  let finiteCount = 0;
  let greaterCount = 0;
  for (let index = 0; index < sampleCount; index++) {
    const sample = samples[start + index];
    if (!Number.isFinite(sample)) continue;
    minimum = Math.min(minimum, sample);
    maximum = Math.max(maximum, sample);
    total += sample;
    finiteCount++;
    if (sample >= observed) greaterCount++;
  }
  if (finiteCount === 0) return {glyphs: [], summary: null, extent: null};
  const padding = Math.max((maximum - minimum) * 0.05, 1e-9);
  minimum -= padding;
  maximum += padding;
  const span = maximum - minimum;
  if (!(span > 0 && Number.isFinite(span))) return {glyphs: [], summary: null, extent: null};
  const binCount = histogram.length;
  const counts = new Float32Array(binCount);
  for (let index = 0; index < sampleCount; index++) {
    const sample = samples[start + index];
    if (!Number.isFinite(sample)) continue;
    const bin = Math.min(binCount - 1, Math.floor(((sample - minimum) / span) * binCount));
    counts[bin]++;
  }
  const tallest = Math.max(...counts);
  histogram.write(counts.map(count => count / tallest));
  const [left, bottom, right, top] = rectangle;
  const getX = (value: number) =>
    (left + ((value - minimum) / span) * (right - left)) * world.width;
  const mean = total / finiteCount;
  const glyphs: RunGlyph[] = [
    {
      shape: 'line',
      from: [left * world.width, bottom * world.height],
      to: [right * world.width, bottom * world.height]
    },
    {
      shape: 'line',
      from: [getX(mean), bottom * world.height],
      to: [getX(mean), top * world.height],
      dashed: true
    },
    {
      shape: 'line',
      from: [getX(observed), bottom * world.height],
      to: [getX(observed), (top + 0.03) * world.height]
    }
  ];
  return {
    glyphs,
    summary: {mean, greaterCount, sampleCount: finiteCount},
    extent: {minimum, maximum, mean, observed}
  };
}
