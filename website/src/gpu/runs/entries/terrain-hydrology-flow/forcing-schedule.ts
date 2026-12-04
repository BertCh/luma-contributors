// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUForcingScheduleParameterValues,
  GPU_FORCING_SCHEDULE_PARAMETER_LENGTH,
  GPUForcingSchedule
} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './forcing-schedule.parameters';

const COLUMNS = 54;
const ROWS = 30;
const CELL_COUNT = COLUMNS * ROWS;
const TIMESTAMPS = Float32Array.of(1, 3, 7);
const STORM_CENTERS = [
  [0.22, 0.68],
  [0.49, 0.34],
  [0.78, 0.56]
] as const;
const KNOT_PANELS = [
  [0.03, 0.69, 0.32, 0.98],
  [0.355, 0.69, 0.645, 0.98],
  [0.68, 0.69, 0.97, 0.98]
] as const;
const RAINFALL_RANGE = [0, 0.000035] as const;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic rainfall at 1, 3 and 7 s above the GPU sample at the selected time, in m/s.',
  createInputs: () =>
    Float32Array.from({length: CELL_COUNT * TIMESTAMPS.length}, (_, index) => {
      const cell = index % CELL_COUNT;
      const [centerColumn, centerRow] = STORM_CENTERS[Math.floor(index / CELL_COUNT)];
      const column = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const row = (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      const squaredDistance =
        ((column - centerColumn) / 0.18) ** 2 + ((row - centerRow) / 0.24) ** 2;
      return 0.000001 + 0.000032 * Math.exp(-squaredDistance);
    }),
  build(builder, rainfall, values) {
    const sample = builder.allocate('sample', 'float32', CELL_COUNT);
    const clock = builder.allocate('clock', 'float32', GPU_FORCING_SCHEDULE_PARAMETER_LENGTH);
    builder.graph.add(
      new GPUForcingSchedule({
        grid: {
          width: COLUMNS,
          height: ROWS,
          affine: [1, 0, 0, 0, -1, ROWS],
          pixelInterpretation: 'area'
        },
        temporalContext: {
          encoding: 'float32-relative',
          epoch: 0n,
          unit: 'second',
          axis: {kind: 'irregular'}
        },
        unit: 'm/s',
        layout: 'gridded',
        interpolation: values.interpolation === 0 ? 'hold' : 'linear',
        timestamps: builder.upload('timestamps', 'float32', TIMESTAMPS).view,
        values: builder.upload('rainfall-stack', 'float32', rainfall).view,
        parameters: clock.view,
        output: {
          values: sample.view,
          validity: builder.allocate('sample-validity', 'uint32', CELL_COUNT).view,
          elapsedTime: builder.allocate('sample-time', 'float32', 1).view,
          status: {
            complete: builder.allocate('sample-complete', 'uint32', 1).view,
            invalidCount: builder.allocate('sample-invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    const knots = KNOT_PANELS.map((_, index) =>
      builder.upload(
        `rainfall-knot-${index}`,
        'float32',
        rainfall.subarray(index * CELL_COUNT, (index + 1) * CELL_COUNT)
      )
    );
    return {
      outputs: {sample, knots},
      update: current =>
        clock.write(getGPUForcingScheduleParameterValues({elapsedTime: current.elapsedTime}))
    };
  },
  rebuildOn: ['interpolation'],
  draw: ({outputs}) => [
    ...outputs.knots.map((knot, index) => ({
      layer: 'raster' as const,
      context: true,
      values: knot,
      panel: KNOT_PANELS[index],
      columns: COLUMNS,
      rows: ROWS,
      range: RAINFALL_RANGE
    })),
    {
      layer: 'raster',
      values: outputs.sample,
      panel: [0.03, 0.03, 0.97, 0.61],
      columns: COLUMNS,
      rows: ROWS,
      range: RAINFALL_RANGE
    }
  ],
  interaction: bindAxes(parameters, {
    kind: 'time',
    hint: 'scrub sample time',
    x: 'elapsedTime',
    decorate: (_, pointer, {world}) => ({
      glyphs: [{shape: 'dot', at: [pointer.x, 0.65 * world.height]}]
    })
  })
});
