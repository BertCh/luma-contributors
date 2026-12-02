// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createGPUReactionDiffusionInitialState,
  getGPUReactionDiffusionParameterValues,
  GPU_REACTION_DIFFUSION_PARAMETER_LENGTH,
  GPUReactionDiffusion,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {addChannel} from '../density-interpolation-regions/support/channel';
import {parameters} from './reaction-diffusion.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 72;
const ROWS = 60;
const SEED_RADIUS = 5;
const COLUMN_OFFSET = 5;
const ROW_OFFSET = 1;
const DEFAULT_SEED = {column: 34, row: 30};

export default defineOperationRun({
  parameters,
  caption: 'Species V after 300 time steps on a periodic grid.',
  createInputs: () => ({columns: COLUMNS, rows: ROWS, seed: {...DEFAULT_SEED}}),
  build(builder, {columns, rows, seed}) {
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: 1});
    const cellCount = columns * rows;
    const state = builder.allocate('state', 'float32x2', cellCount);
    const initialSpeciesV = builder.allocate('initial-species-v', 'float32', cellCount);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_REACTION_DIFFUSION_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPUReactionDiffusion({
        grid,
        state: state.view,
        parameters: controls.view,
        maximumTimeStep: 1,
        maximumDiffusivity: 0.16,
        stepCount: 300,
        boundary: 'periodic',
        output: {
          alternate: builder.allocate('alternate', 'float32x2', cellCount).view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );
    const speciesV = addChannel(builder, state, 1, 'species-v', 2);
    return {
      outputs: {initialSpeciesV, speciesV},
      update: ({feed, kill}) => {
        const initial = createGPUReactionDiffusionInitialState(columns, rows, [
          {...seed, radius: SEED_RADIUS},
          {column: seed.column + COLUMN_OFFSET, row: seed.row + ROW_OFFSET, radius: SEED_RADIUS}
        ]);
        state.write(initial);
        initialSpeciesV.write(
          Float32Array.from({length: cellCount}, (_, index) => initial[2 * index + 1])
        );
        controls.write(
          getGPUReactionDiffusionParameterValues(
            {timeStep: 1, diffusionU: 0.16, diffusionV: 0.08, feed, kill},
            grid
          )
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move seed disks',
    rest: [(DEFAULT_SEED.column + 0.5) / COLUMNS, (DEFAULT_SEED.row + 0.5) / ROWS],
    resolve(pointer, {inputs: {columns, rows, seed}, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const cell = getRasterCell(columns, rows, bounds, pointer.x, pointer.y);
      const column = Math.min(
        columns - 1 - SEED_RADIUS - COLUMN_OFFSET,
        Math.max(SEED_RADIUS, cell.column)
      );
      const row = Math.min(rows - 1 - SEED_RADIUS - ROW_OFFSET, Math.max(SEED_RADIUS, cell.row));
      const rerun = column !== seed.column || row !== seed.row;
      Object.assign(seed, {column, row});
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: getRasterCellCenter(columns, rows, bounds, column, row)}],
        readout: `Seed cell ${column}, ${row}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.initialSpeciesV, {context: true, range: [0, 0.4]}),
    drawRaster(inputs, outputs.speciesV, {range: [0, 0.4], smoothing: true})
  ]
});
