// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUAdaptiveS2PredicateFilter} from '@luma-contributors/analysis/geospatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createLegend} from '../../text/index';
import {addIntegerToFloat} from '../dataframe-pointcloud-records/_lib/convert';
import {parameters} from './adaptive-s2-predicate.parameters';
import {getUnitVector} from './support/polygons';

const COLUMNS = 96;
const ROWS = 64;
const ROW_COUNT = COLUMNS * ROWS;
// The categorical ramp uses swatch 0 for both -1 and 0.
const BAND_LABELS = [
  ['Negative', 'Positive', 'CPU recheck', 'Invalid direction'],
  ['Disjoint', 'Crosses', 'CPU recheck', 'Invalid direction']
];

function repeatDirection(direction: readonly number[]): Float32Array {
  const result = new Float32Array(3 * ROW_COUNT);
  for (let index = 0; index < ROW_COUNT; index++) result.set(direction, 3 * index);
  return result;
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic directions near the equator, with latitude magnified to show the recheck band.',
  createInputs: ({world}) => ({
    first: repeatDirection([1, 0, 0]),
    second: repeatDirection([0, 1, 0]),
    fourth: repeatDirection(getUnitVector(45, 0.004)),
    query: new Float32Array(3 * ROW_COUNT),
    bounds: [0, 0, world.width, world.height] as const
  }),
  build(builder, inputs, values) {
    const predicate = values.predicate === 0 ? 'orientation' : 'crossing';
    const third = builder.allocate('third', 'float32x3', ROW_COUNT);
    const band = builder.allocate('band', 'sint32', ROW_COUNT);
    const middle = inputs.bounds[3] / 2;
    const equator = builder.upload(
      'equator',
      'float32x4',
      Float32Array.of(0, middle, inputs.bounds[2], middle)
    );
    builder.graph.add(
      new GPUAdaptiveS2PredicateFilter({
        predicate,
        first: builder.upload('first', 'float32x3', inputs.first).view,
        second: builder.upload('second', 'float32x3', inputs.second).view,
        third: third.view,
        ...(predicate === 'crossing'
          ? {fourth: builder.upload('fourth', 'float32x3', inputs.fourth).view}
          : {}),
        output: band.view
      })
    );
    return {
      outputs: {band, equator, classes: addIntegerToFloat(builder, 'draw-band', band)},
      update: current => {
        for (let row = 0; row < ROWS; row++) {
          const latitude = (0.5 - (row + 0.5) / ROWS) * current.third * 1e-6;
          for (let column = 0; column < COLUMNS; column++) {
            const longitude = -45 + (180 * (column + 0.5)) / COLUMNS;
            inputs.query.set(getUnitVector(longitude, latitude), 3 * (row * COLUMNS + column));
          }
        }
        third.write(inputs.query);
      }
    };
  },
  rebuildOn: ['predicate'],
  interaction: {
    kind: 'probe',
    hint: 'probe a direction',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek, values}) {
      const {column, row, index} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const code = peek(outputs.band)?.[index];
      const latitude = Math.round((0.5 - (row + 0.5) / ROWS) * values.third);
      const relation =
        code === undefined ? 'Reading filter…' : BAND_LABELS[values.predicate][Math.max(0, code)];
      return {
        glyphs: [
          {shape: 'crosshair', at: getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row)}
        ],
        readout: `${relation} · ${latitude} µ°`
      };
    }
  },
  draw: ({outputs, values}) => [
    {layer: 'lines', context: true, segments: outputs.equator},
    {
      layer: 'raster',
      values: outputs.classes,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'categorical',
      range: [0, 2],
      alpha: 0.88
    },
    {
      layer: 'text',
      ...createLegend({
        entries: BAND_LABELS[values.predicate].slice(0, 3).map((label, swatch) => ({label, swatch}))
      })
    }
  ]
});
