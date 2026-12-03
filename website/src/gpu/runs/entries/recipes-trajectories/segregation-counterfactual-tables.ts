// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegregationCounterfactualTables} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer, type RunLayer} from '../../define-run';
import {clamp} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './segregation-counterfactual-tables.parameters';

const METHODS = ['composition', 'dual-composition', 'share'] as const;
const TABLE_NAMES = ['Composition only', 'Spatial only'];
const PANELS = [
  [0.08, 0.24, 0.47, 0.84],
  [0.57, 0.24, 0.96, 0.84]
] as const;
const COUNT_RANGE = [0, 24] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Four synthetic units per table. Bars show focal then complement counts, and lines show the original counts.',
  createInputs: () => ({
    baseline: Float32Array.of(2, 6, 4, 12, 4, 4, 6, 2),
    final: Float32Array.of(0, 8, 4, 4, 8, 8, 8, 0)
  }),
  build(builder, inputs, values) {
    const baseline = builder.upload('baseline', 'float32', inputs.baseline);
    const final = builder.upload('final', 'float32', inputs.final);
    const compositionOnly = builder.allocate('composition-only', 'float32', baseline.length);
    const spatialOnly = builder.allocate('spatial-only', 'float32', baseline.length);
    const packed = ({view, length}: RunBuffer<'float32'>) =>
      builder.graph.createDataView(view.buffer, {
        format: 'float32x2',
        length: length / 2,
        byteOffset: view.byteOffset
      });
    builder.graph.add(
      new GPUSegregationCounterfactualTables({
        baseline: packed(baseline),
        final: packed(final),
        method: METHODS[values.method],
        output: {compositionOnly: packed(compositionOnly), spatialOnly: packed(spatialOnly)}
      })
    );
    return {
      outputs: {baseline, final, tables: [compositionOnly, spatialOnly] as const},
      update(current) {
        const counts = inputs.final.slice();
        counts[0] = current.final;
        counts[1] = 8 - counts[0];
        final.write(counts);
      }
    };
  },
  rebuildOn: ['method'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a unit',
    rest: [0.13, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const table = pointer.unitX < 0.52 ? 0 : 1;
      const [left, bottom, right, top] = getChartRectangle(world, PANELS[table]);
      const unitCount = outputs.tables[table].length / 2;
      const unitWidth = (right - left) / unitCount;
      const unit = clamp(Math.floor((pointer.x - left) / unitWidth), 0, unitCount - 1);
      const counts = peek(outputs.tables[table]);
      const title = `${TABLE_NAMES[table]} · unit ${unit + 1}`;
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: [left + unit * unitWidth, bottom],
            maximum: [left + (unit + 1) * unitWidth, top]
          }
        ],
        readout: counts
          ? `${title} · ${counts[2 * unit].toFixed(1)} / ${counts[2 * unit + 1].toFixed(1)}`
          : title
      };
    }
  },
  draw: ({outputs, world}) =>
    outputs.tables.flatMap((table, index): RunLayer[] => {
      const rectangle = PANELS[index];
      const axes = createChartAxes({
        rectangle: getChartRectangle(world, rectangle),
        x: {categories: [], title: TABLE_NAMES[index]},
        y: {range: COUNT_RANGE, ticks: [0, 8, 16, 24], title: 'count'}
      });
      return [
        {
          layer: 'chart',
          kind: 'line',
          context: true,
          values: index === 0 ? outputs.baseline : outputs.final,
          range: COUNT_RANGE,
          rectangle
        },
        {layer: 'text', ...axes.grid},
        {layer: 'chart', kind: 'bars', values: table, range: COUNT_RANGE, rectangle, alpha: 0.85},
        {layer: 'text', ...axes}
      ];
    })
});
