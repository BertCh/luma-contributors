// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCounterRandomStreamParameterValues,
  GPUCounterRandomStream
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './counter-random-stream.parameters';

const CELL_COUNT = 8;
const DRAW_COUNT = 48;
const PLOT = [0.15, 0.26, 0.95, 0.93] as const;
const UNIFORM_RANGE = [0, 1] as const;
const NORMAL_RANGE = [-6, 6] as const;

export default defineOperationRun({
  parameters,
  caption: 'Each point pairs a uniform and a normal draw from the same cell and draw address.',
  createInputs() {
    const keyRows = new Uint32Array(CELL_COUNT * DRAW_COUNT * 4);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      for (let draw = 0; draw < DRAW_COUNT; draw++) {
        const offset = (cell * DRAW_COUNT + draw) * 4;
        keyRows[offset + 1] = cell;
        keyRows[offset + 3] = draw;
      }
    }
    return {keyRows};
  },
  build(builder, {keyRows}) {
    const rowCount = keyRows.length / 4;
    const keys = builder.upload('keys', 'uint32x4', keyRows);
    const seedParameters = builder.allocate('seed', 'uint32', 1);
    const uint32 = builder.allocate('uint32', 'uint32', rowCount);
    const uniform = builder.allocate('uniform', 'float32', rowCount);
    const normal = builder.allocate('normal', 'float32', rowCount);
    const exponential = builder.allocate('exponential', 'float32', rowCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    builder.graph.add(
      new GPUCounterRandomStream({
        keys: keys.view,
        parameters: seedParameters.view,
        output: {
          uint32: uint32.view,
          uniform: uniform.view,
          normal: normal.view,
          exponential: exponential.view,
          status: {complete: complete.view, approximation: approximation.view}
        }
      })
    );
    return {
      outputs: {uniform, normal},
      update: ({seed, scenario}) => {
        seedParameters.write(getGPUCounterRandomStreamParameterValues(seed));
        for (let offset = 0; offset < keyRows.length; offset += 4) keyRows[offset] = scenario;
        keys.write(keyRows);
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'change the stream',
    x: 'seed',
    y: 'scenario',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {range: UNIFORM_RANGE, ticks: [0, 0.5, 1], title: 'Uniform'},
      y: {range: NORMAL_RANGE, ticks: [NORMAL_RANGE[0], 0, NORMAL_RANGE[1]], title: 'Normal'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.normal,
        xValues: outputs.uniform,
        xRange: UNIFORM_RANGE,
        range: NORMAL_RANGE,
        rectangle: PLOT,
        radius: 3
      },
      {layer: 'text', context: true, ...labels}
    ];
  }
});
