// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunBuffer} from '../../../define-run';
import type {RunGlyph} from '../../../interaction';
import {
  drawReferenceHistogram as drawHistogram,
  type ChartRectangle,
  type ReferenceExtent,
  type ReferenceSummary
} from '../../_shared/run-helpers/permutation-chart';
import {
  formatTick,
  getChartRectangle,
  getNiceTicks,
  type RunLabel,
  type RunRule,
  type RunText
} from '../../../text';

export type {ChartRectangle, ReferenceSummary} from '../../_shared/run-helpers/permutation-chart';

/** Retains the latest successful extent for the labels drawn by these runs. */
const extents = new WeakMap<RunBuffer<'float32'>, ReferenceExtent & {pseudoP?: number}>();

/** Draws the reference bars and guide glyphs, recording the extent for the text layer. */
export function drawReferenceHistogram(
  options: Parameters<typeof drawHistogram>[0] & {
    histogram: RunBuffer<'float32'>;
    /** The pseudo p-value the operation wrote, shown beside the observed value. */
    pseudoP?: number;
  }
): {glyphs: RunGlyph[]; summary: ReferenceSummary | null} {
  const {glyphs, summary, extent} = drawHistogram(options);
  if (extent) extents.set(options.histogram, {...extent, pseudoP: options.pseudoP});
  return {glyphs, summary};
}

/**
 * Text for the reference histogram, for `draw` (call it with the same `histogram` and `rectangle`
 * as `drawReferenceHistogram`): a title naming the shuffled statistic, a few round values of the
 * statistic along the baseline, and the observed value with its pseudo p-value at the solid line.
 * Empty until the first binning.
 */
export function createReferenceHistogramText(options: {
  histogram: RunBuffer<'float32'>;
  rectangle: ChartRectangle;
  world: {width: number; height: number};
  /** For example `Knox count`: the title reads `shuffled <statistic>`. */
  statistic: string;
  decimals: number;
}): RunText {
  const extent = extents.get(options.histogram);
  if (!extent) return {};
  const {minimum, maximum, mean, observed, pseudoP} = extent;
  const [x0, y0, x1, y1] = getChartRectangle(options.world, options.rectangle);
  const getX = (value: number) => x0 + ((value - minimum) / (maximum - minimum)) * (x1 - x0);
  const labels: RunLabel[] = [];
  const rules: RunRule[] = [];
  const ticks = getNiceTicks(minimum, maximum, 3);
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 0;
  for (const value of ticks) {
    // The dashed mean line would run through the number.
    if (Math.abs(value - mean) < 0.05 * (maximum - minimum)) continue;
    labels.push({
      text: formatTick(value, step),
      at: [getX(value), y0],
      anchor: 'bottom',
      offset: [0, 1],
      role: 'tick',
      tone: 'ink',
      group: 'statistic-ticks'
    });
  }
  labels.push({
    text: `shuffled ${options.statistic}`,
    at: [x0, y1],
    anchor: 'bottom-left',
    offset: [0, 4],
    role: 'title',
    priority: 3
  });
  const text = `observed ${observed.toFixed(options.decimals)}`;
  labels.push({
    text: pseudoP === undefined ? text : `${text} · p ${pseudoP.toFixed(3)}`,
    at: [getX(observed), y1 + 0.03 * options.world.height],
    anchor: 'bottom',
    offset: [0, 2],
    role: 'value',
    priority: 4
  });
  return {labels, rules};
}
