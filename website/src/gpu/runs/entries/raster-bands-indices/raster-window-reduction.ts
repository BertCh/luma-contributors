// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterWindowReduction,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './raster-window-reduction.parameters';

const GRID = makeGPURasterMetadata({width: 25, height: 15});
const CORE = [3, 2, 22, 13] as const;
const SOURCE_PANEL = [0.04, 0.17, 0.47, 0.88] as const;
const CHART_PANEL = [0.56, 0.21, 0.96, 0.88] as const;
const COUNT_RANGE = [0, 209] as const;
const NODATA = 0xffffffff;
const EDGE_GESTURE = bindAxes(parameters, {
  kind: 'pad',
  hint: 'move bin edges',
  x: 'histogramEdges.1',
  y: 'histogramEdges.2'
});

export default defineOperationRun({
  parameters,
  caption: 'Synthetic raster. The box encloses the owned core whose valid cells supply the bars.',
  createInputs() {
    const values = Uint32Array.from({length: GRID.width * GRID.height}, (_, cell) => {
      const column = cell % GRID.width;
      const row = Math.floor(cell / GRID.width);
      if ((column - 8) ** 2 + (row - 6) ** 2 < 5) return NODATA;
      return Math.round(16 + 10 * Math.sin(column * 0.34) + 6 * Math.cos(row * 0.5));
    });
    const validity = Uint32Array.from(values, (_, cell) => Number(cell % 23 !== 0));
    const context = Float32Array.from(values, (value, cell) =>
      validity[cell] && value !== NODATA ? value : NaN
    );
    return {values, validity, context};
  },
  build(builder, inputs) {
    const samples = builder.upload('samples', 'uint32', inputs.values);
    const validity = builder.upload('sample-validity', 'uint32', inputs.validity);
    const histogramEdges = builder.allocate('edges', 'uint32', 4);
    const histogram = builder.allocate('histogram', 'uint32', 3);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPURasterWindowReduction({
        band: makeGPURasterBand(samples.view, GRID, {validity: validity.view, noDataValue: NODATA}),
        availablePixelBounds: [0, 0, GRID.width, GRID.height],
        corePixelBounds: CORE,
        histogramEdges: histogramEdges.view,
        output: {
          sum: builder.allocate('sum', 'uint32', 4).view,
          extent: builder.allocate('extent', 'uint32', 2).view,
          histogram: histogram.view,
          validCount: builder.allocate('valid-count', 'uint32', 1).view,
          status: {complete: complete.view}
        }
      })
    );
    return {
      outputs: {histogram, context: builder.upload('source-display', 'float32', inputs.context)},
      update: values =>
        histogramEdges.write(
          Uint32Array.of(0, values['histogramEdges.1'], values['histogramEdges.2'], 32)
        )
    };
  },
  interaction: {
    ...EDGE_GESTURE,
    resolve(pointer, state) {
      const gesture = EDGE_GESTURE.resolve(pointer, state);
      const edges = {...state.values, ...gesture.values};
      const [left, bottom, right, top] = getChartRectangle(state.world, SOURCE_PANEL);
      const cellWidth = (right - left) / GRID.width;
      const cellHeight = (top - bottom) / GRID.height;
      return {
        ...gesture,
        glyphs: [
          {
            shape: 'box',
            minimum: [left + CORE[0] * cellWidth, top - CORE[3] * cellHeight],
            maximum: [left + CORE[2] * cellWidth, top - CORE[1] * cellHeight]
          }
        ],
        readout: `histogramEdges · 0 / ${edges['histogramEdges.1']} / ${edges['histogramEdges.2']} / 32`
      };
    }
  },
  draw: ({outputs, world}) => {
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, CHART_PANEL),
      x: {categories: ['Low', 'Middle', 'High'], title: 'Sample bins'},
      y: {range: COUNT_RANGE, ticks: [0, 50, 100, 150, 200], title: 'Cells'}
    });
    return [
      {
        layer: 'raster',
        context: true,
        values: outputs.context,
        columns: GRID.width,
        rows: GRID.height,
        range: [0, 32],
        panel: SOURCE_PANEL
      },
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.histogram,
        range: COUNT_RANGE,
        ramp: 'categorical',
        panel: CHART_PANEL
      },
      {layer: 'text', ...axes}
    ];
  }
});
