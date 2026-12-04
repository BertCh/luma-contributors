// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURoadTilePreparation,
  getGPURoadExtractionThresholdValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './road-tile-preparation.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';

const CORE_COLUMNS = 16;
const COLUMNS = 2 * CORE_COLUMNS;
const ROWS = 20;
const MASK_COLOR = [0.16, 0.78, 0.64, 0.95] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['closingRadius'],
  buildCache: 3,
  caption: 'Synthetic road probabilities with a weak chain and a closing gap across the tile seam.',
  createInputs() {
    // Adapt the side-crossing fixture: one seed at the start of a long weak road,
    // plus a road with strong pixels on both sides of a two-cell seam gap.
    const probabilities = Float32Array.from({length: COLUMNS * ROWS}, (_, index) => {
      const column = index % COLUMNS;
      const row = Math.floor(index / COLUMNS);
      if (row >= 4 && row <= 6 && column >= 2 && column <= 29) {
        return column <= 4 ? 0.94 : 0.54 + 0.02 * (column % 5);
      }
      if (row >= 12 && row <= 14 && column >= 4 && column <= 27 && column !== 15 && column !== 16) {
        if (column === 5) return 0.82;
        if (column === 25) return 0.88;
        return 0.53 + 0.02 * (column % 4);
      }
      return 0.12 + 0.015 * ((7 * column + 3 * row) % 9);
    });
    return {columns: COLUMNS, rows: ROWS, probabilities};
  },
  build(builder, {probabilities}, values) {
    const source = builder.upload('probabilities', 'float32', probabilities);
    const thresholds = builder.allocate('thresholds', 'float32', 2);
    const cores = [0, CORE_COLUMNS].map(left => {
      const name = `core-${left}`;
      const length = CORE_COLUMNS * ROWS;
      const samples = Float32Array.from(
        {length},
        (_, index) =>
          probabilities[Math.floor(index / CORE_COLUMNS) * COLUMNS + left + (index % CORE_COLUMNS)]
      );
      const input = builder.upload(name, 'float32', samples);
      const hysteresis = builder.allocate(`${name}-hysteresis`, 'uint32', length);
      const closed = builder.allocate(`${name}-closed`, 'uint32', length);
      const validity = builder.allocate(`${name}-validity`, 'uint32', length);
      return {
        tile: {
          pixelBounds: [left, 0, left + CORE_COLUMNS, ROWS],
          input: {id: name, format: 'float32', storage: {kind: 'buffer', values: input.view}}
        } as const,
        hysteresis,
        closed,
        validity
      };
    });
    const word = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPURoadTilePreparation({
        grid: {width: COLUMNS, height: ROWS},
        tiles: cores.map(({tile}) => tile),
        thresholds: thresholds.view,
        closingRadius: values.closingRadius,
        maximumIterations: COLUMNS,
        output: {
          tiles: cores.map(({hysteresis, closed, validity}) => ({
            hysteresis: hysteresis.view,
            values: closed.view,
            validity: validity.view
          })),
          status: {
            complete: word('complete'),
            validity: word('threshold-validity'),
            converged: word('converged'),
            iterationCount: word('iteration-count'),
            iterationLimitReached: word('iteration-limit')
          }
        }
      })
    );
    return {
      outputs: {source, cores},
      update: ({lowThreshold, highThreshold}) =>
        thresholds.write(getGPURoadExtractionThresholdValues({lowThreshold, highThreshold}))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe the road mask',
    rest: [0.515, 0.675],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {column, row} = getCellAt(inputs, world, pointer);
      const core = outputs.cores[Math.floor(column / CORE_COLUMNS)];
      const index = row * CORE_COLUMNS + (column % CORE_COLUMNS);
      const closed = peek(core.closed)?.[index];
      const hysteresis = peek(core.hysteresis)?.[index];
      const readout =
        closed === undefined || hysteresis === undefined
          ? 'Preparing road mask'
          : closed
            ? hysteresis
              ? 'Reached by hysteresis'
              : 'Filled by closing'
            : 'Background';
      return {glyphs: [getCellBox(inputs, world, column, row)], readout};
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.source, {context: true, range: [0, 1]}),
    ...outputs.cores.map(({closed}, index) =>
      drawRaster({columns: CORE_COLUMNS, rows: ROWS}, closed, {
        panel: [index / 2, 0, (index + 1) / 2, 1],
        highlight: {mask: closed, color: MASK_COLOR}
      })
    )
  ]
});
