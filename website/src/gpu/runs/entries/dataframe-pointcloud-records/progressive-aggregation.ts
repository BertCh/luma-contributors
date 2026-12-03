// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUProgressiveAggregationBatchParameterValues,
  getGPUProgressiveAggregationParameterValues,
  GPUProgressiveAggregation
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './progressive-aggregation.parameters';

const POPULATION_ROW_COUNT = 512;
const GROUP_COUNT = 2;
const VALUE_RANGE = [-4, 4] as const;
const CONFIDENCE = 0.95;
const PLOT = [0.15, 0.25, 0.94, 0.91] as const;
const COUNT_RANGE = [0, POPULATION_ROW_COUNT] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Bars estimate counts for two synthetic groups. The line shows the census. Probe the 95% bounds.',
  createInputs({random}) {
    // Like the GPU spec, form a bounded population before permuting it without replacement.
    const rows = Array.from({length: POPULATION_ROW_COUNT}, (_, index) => {
      const group = Number(index >= 320);
      const center = group === 0 ? -1.1 : 1.1;
      const value = Math.fround(center + 2.9 * ((random() + random() + random()) / 1.5 - 1));
      return {group, value};
    });
    const wordRange = 2 ** 32;
    for (let tail = rows.length - 1; tail > 0; tail--) {
      const choiceCount = tail + 1;
      const ceiling = wordRange - (wordRange % choiceCount);
      let word: number;
      do {
        word = Math.floor(random() * wordRange);
      } while (word >= ceiling);
      const selected = word % choiceCount;
      [rows[tail], rows[selected]] = [rows[selected], rows[tail]];
    }
    return rows;
  },
  build(builder, inputs, values) {
    // Scrubbing replays the selected prefix from zero state, so it also works backwards.
    const prefix = inputs.slice(0, values.keys);
    const binCount = 2 ** (values.binCount + 1);
    const histogramCount = GROUP_COUNT * binCount;
    const reference = new Float32Array(histogramCount);
    for (const {group, value} of inputs) {
      const fraction = (value - VALUE_RANGE[0]) / (VALUE_RANGE[1] - VALUE_RANGE[0]);
      const bin = Math.min(binCount - 1, Math.floor(fraction * binCount));
      reference[group * binCount + bin]++;
    }
    const state = {
      progress: builder.allocate('progress', 'uint32', 2).view,
      count: builder.allocate('observed-count', 'uint32', GROUP_COUNT).view,
      fixedPointSum: builder.allocate('fixed-point-sum', 'uint32', GROUP_COUNT * 8).view,
      histogram: builder.allocate('observed-histogram', 'uint32', histogramCount).view
    };
    const coverage = builder.allocate('coverage', 'float32', 1);
    const histogram = builder.allocate('histogram', 'float32', histogramCount);
    const histogramErrorBound = builder.allocate('histogram-bound', 'float32', histogramCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUProgressiveAggregation({
        populationRowCount: inputs.length,
        rowOrder: 'uniform-random',
        rowOffset: builder.upload(
          'row-offset',
          'uint32',
          getGPUProgressiveAggregationBatchParameterValues(0, prefix.length, inputs.length)
        ).view,
        groupCount: GROUP_COUNT,
        binCount,
        keys: builder.upload(
          'keys',
          'uint32',
          Uint32Array.from(prefix, row => row.group)
        ).view,
        values: builder.upload(
          'values',
          'float32',
          Float32Array.from(prefix, row => row.value)
        ).view,
        parameters: builder.upload(
          'settings',
          'uint32',
          getGPUProgressiveAggregationParameterValues({
            valueRange: VALUE_RANGE,
            confidence: CONFIDENCE,
            binCount
          })
        ).view,
        state,
        output: {
          rowCount: builder.allocate('row-count', 'uint32', 1).view,
          coverage: coverage.view,
          count: builder.allocate('count', 'float32', GROUP_COUNT).view,
          sum: builder.allocate('sum', 'float32', GROUP_COUNT).view,
          mean: builder.allocate('mean', 'float32', GROUP_COUNT).view,
          validity: builder.allocate('validity', 'uint32', GROUP_COUNT).view,
          countErrorBound: builder.allocate('count-bound', 'float32', GROUP_COUNT).view,
          sumErrorBound: builder.allocate('sum-bound', 'float32', GROUP_COUNT).view,
          meanErrorBound: builder.allocate('mean-bound', 'float32', GROUP_COUNT).view,
          histogram: histogram.view,
          histogramErrorBound: histogramErrorBound.view,
          status: {
            complete: complete.view,
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        coverage,
        histogram,
        histogramErrorBound,
        complete,
        census: builder.upload('census-reference', 'float32', reference)
      }
    };
  },
  rebuildOn: ['keys', 'binCount'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a bin',
    rest: [0.32, 0.52],
    resolve(pointer, {outputs, world, peek}) {
      const {u} = getChartPosition(PLOT, world, pointer.x, pointer.y);
      const bin = Math.min(outputs.histogram.length - 1, Math.floor(u * outputs.histogram.length));
      const x = getChartWorldX(PLOT, world, (bin + 0.5) / outputs.histogram.length);
      const estimate = peek(outputs.histogram)?.[bin];
      const radius = peek(outputs.histogramErrorBound)?.[bin];
      const coverage = peek(outputs.coverage)?.[0];
      const complete = peek(outputs.complete)?.[0];
      if (
        estimate === undefined ||
        radius === undefined ||
        coverage === undefined ||
        complete === undefined
      ) {
        return {readout: 'Reading bin counts…', spotlight: null};
      }
      const [left, bottom, right, top] = getChartRectangle(world, PLOT);
      const toY = (count: number) =>
        bottom + (top - bottom) * Math.min(1, Math.max(0, count / COUNT_RANGE[1]));
      const cap = (right - left) / (4 * outputs.histogram.length);
      const low = toY(estimate - radius);
      const high = toY(estimate + radius);
      const prefix = complete ? 'census' : `${Math.round(coverage * 100)}% read`;
      const group = bin < outputs.histogram.length / GROUP_COUNT ? 'A' : 'B';
      const roundedEstimate = Math.round(estimate);
      const roundedRadius = Math.ceil(radius + Math.abs(estimate - roundedEstimate));
      return {
        spotlight: null,
        glyphs: [
          {shape: 'line', from: [x, low], to: [x, high]},
          {shape: 'line', from: [x - cap, low], to: [x + cap, low]},
          {shape: 'line', from: [x - cap, high], to: [x + cap, high]},
          {shape: 'dot', at: [x, toY(estimate)]}
        ],
        readout: `${prefix} · ${group} · ${roundedEstimate} ± ${roundedRadius} rows`
      };
    }
  },
  draw: ({outputs, world}) => {
    const {grid, labels, rules} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: ['Group A', 'Group B']},
      y: {range: COUNT_RANGE, ticks: [0, POPULATION_ROW_COUNT / 2, POPULATION_ROW_COUNT]}
    });
    return [
      {layer: 'text', ...grid},
      {
        layer: 'chart',
        kind: 'line',
        rectangle: PLOT,
        context: true,
        values: outputs.census,
        range: COUNT_RANGE
      },
      {
        layer: 'chart',
        kind: 'bars',
        rectangle: PLOT,
        values: outputs.histogram,
        range: COUNT_RANGE,
        alpha: 0.74
      },
      {layer: 'text', labels, rules}
    ];
  }
});
