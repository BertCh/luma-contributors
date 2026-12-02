// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUScalarFieldPersistenceParameterValues,
  GPUScalarFieldPersistence,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './scalar-field-persistence.parameters';
import {drawRaster} from './support/bands';
import {toUint32Array} from './support/gestures';

const COLUMNS = 36;
const ROWS = 22;
const CELL_COUNT = COLUMNS * ROWS;
const EXTREMA = [
  [0.19, 0.27, -0.42],
  [0.46, 0.32, -0.23],
  [0.76, 0.23, -0.36],
  [0.33, 0.72, -0.33],
  [0.73, 0.73, -0.18],
  [0.2, 0.61, 0.24],
  [0.53, 0.57, 0.32],
  [0.87, 0.51, 0.26],
  [0.61, 0.13, 0.22],
  [0.56, 0.88, 0.18]
] as const;
// Birth cells of the fixed field at cutoff zero, in palette order for each filtration.
const SUBLEVEL_BIRTH_CELLS: readonly number[] = [186, 207, 268, 588, 602, 756];
const SUPERLEVEL_BIRTH_CELLS: readonly number[] = [1, 35, 93, 427, 451, 474, 704, 791];

export default defineOperationRun({
  parameters,
  rebuildOn: ['filtration'],
  buildCache: 2,
  caption: 'Each color traces cells back to a minimum or maximum that survives the cutoff.',
  createInputs({world}) {
    // Like the replay test's one-dimensional profile, the field has extrema of different
    // persistence separated by saddles. Two dimensions show the regions behind the pairs.
    const samples = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const x = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const y = (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      return EXTREMA.reduce(
        (height, [centerX, centerY, amplitude]) =>
          height + amplitude * Math.exp(-((x - centerX) ** 2 + (y - centerY) ** 2) / 0.014),
        0.48 + 0.025 * x
      );
    });
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: [world.width / COLUMNS, world.height / ROWS],
      origin: [0, world.height]
    });
    return {columns: COLUMNS, rows: ROWS, grid, samples};
  },
  build(builder, {grid, samples}, values) {
    const surface = builder.upload('samples', 'float32', samples);
    const cutoff = builder.allocate('cutoff', 'float32', 1);
    const labels = builder.allocate('labels', 'uint32', CELL_COUNT);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1);
    builder.graph.add(
      new GPUScalarFieldPersistence({
        grid,
        scalarField: makeGPURasterBand(surface.view, grid, {id: 'samples'}),
        filtration: values['filtration'] === 1 ? 'superlevel' : 'sublevel',
        parameters: cutoff.view,
        output: {
          labels: labels.view,
          pairs: {
            ids: builder.allocate('birth-cells', 'uint32', CELL_COUNT).view,
            deathCells: builder.allocate('death-cells', 'uint32', CELL_COUNT).view,
            values: builder.allocate('pair-values', 'float32x2', CELL_COUNT).view,
            status: {
              count: statusWord('count').view,
              requiredCount: statusWord('required-count').view,
              overflow: statusWord('overflow').view,
              complete: statusWord('complete').view
            }
          }
        }
      })
    );
    return {
      outputs: {surface, labels},
      update: current =>
        cutoff.write(getGPUScalarFieldPersistenceParameterValues(current['persistenceThreshold']))
    };
  },
  async afterRun({outputs, values, upload}) {
    const birthCells = values['filtration'] === 1 ? SUPERLEVEL_BIRTH_CELLS : SUBLEVEL_BIRTH_CELLS;
    const labels = toUint32Array(await outputs.labels.buffer.readAsync());
    // Zero is the background. Each known birth keeps its palette slot at every cutoff.
    const colors = Uint32Array.from(labels, label => birthCells.indexOf(label) + 1);
    return {regions: upload('regions', 'uint32', colors)};
  },
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'move the cutoff',
    x: 'persistenceThreshold',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'curtain', x: pointer.x}],
      readout: `persistenceThreshold ${values['persistenceThreshold'].toFixed(2)}`
    })
  }),
  draw: ({inputs, outputs, extra, theme}) => [
    drawRaster(inputs, outputs.surface, {context: true, range: [0, 0.85], smoothing: true}),
    ...(extra
      ? [
          drawRaster(inputs, extra.regions, {
            ramp: 'categorical',
            categories: [theme.muted, ...theme.categories],
            alpha: 0.7
          })
        ]
      : [])
  ]
});
