// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterCellularAutomatonParameterValues,
  GPURasterCellularAutomaton,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-cellular-automaton.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 64;
const ROWS = 40;
const CELL_COUNT = COLUMNS * ROWS;
const DEFAULT_COLUMN = 30;
const DEFAULT_ROW = 19;
const STATE_COLORS = [
  [188 / 255, 178 / 255, 155 / 255],
  [38 / 255, 112 / 255, 82 / 255],
  [224 / 255, 93 / 255, 39 / 255]
] as const;
const FOREST_RULE = {
  stateCount: 3,
  countedState: 2,
  transitions: [
    Array.from({length: 9}, () => ({nextState: 1, probability: 0.075})),
    Array.from({length: 9}, (_, count) => ({nextState: count ? 2 : 1})),
    Array.from({length: 9}, () => ({nextState: 0}))
  ]
};

export default defineOperationRun({
  parameters,
  caption: 'Cells cycle through empty ground, trees and fire on a wrapping grid.',
  createInputs({random, world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(CELL_COUNT * 2);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), cell * 2);
    }
    return {
      columns: COLUMNS,
      rows: ROWS,
      forest: Uint32Array.from({length: CELL_COUNT}, () => Number(random() >= 0.2)),
      cellCenters: createPointIndex(centers),
      ignition: DEFAULT_ROW * COLUMNS + DEFAULT_COLUMN
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    const initial = builder.allocate('initial', 'uint32', CELL_COUNT);
    const state = builder.allocate('state', 'uint32', CELL_COUNT);
    const generation = builder.allocate('generation', 'uint32', 1);
    const controls = builder.upload(
      'parameters',
      'uint32',
      getGPURasterCellularAutomatonParameterValues({...FOREST_RULE, stepCount: 0})
    );
    const zeroGeneration = Uint32Array.of(0);
    const seededForest = new Uint32Array(CELL_COUNT);
    builder.graph.add(
      new GPURasterCellularAutomaton({
        grid,
        state: {id: 'state', format: 'uint32', storage: {kind: 'buffer', values: state.view}},
        scratch: builder.allocate('scratch', 'uint32', CELL_COUNT).view,
        generation: generation.view,
        parameters: controls.view,
        stateCount: FOREST_RULE.stateCount,
        boundaryMode: 'wrap',
        maximumSteps: 32,
        output: {
          changeCount: builder.allocate('change-count', 'uint32', 1).view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {initial, state},
      update: ({stepCount, seed}) => {
        seededForest.set(inputs.forest);
        seededForest[inputs.ignition] = 2;
        initial.write(seededForest);
        state.write(seededForest);
        generation.write(zeroGeneration);
        controls.write(
          getGPURasterCellularAutomatonParameterValues({...FOREST_RULE, stepCount, seed})
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move ignition',
    rest: [(DEFAULT_COLUMN + 0.5) / COLUMNS, (DEFAULT_ROW + 0.5) / ROWS],
    resolve(pointer, {inputs, world}) {
      const cell = chooseSticky(inputs.cellCenters, pointer.x, pointer.y, inputs.ignition);
      const rerun = cell !== inputs.ignition;
      inputs.ignition = cell;
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      const center = getRasterCellCenter(
        COLUMNS,
        ROWS,
        [0, 0, world.width, world.height],
        column,
        row
      );
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: center}],
        readout: `Ignition cell ${column}, ${row}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.initial, {context: true, ramp: 'sequential', range: [0, 2]}),
    drawRaster(inputs, outputs.state, {categories: STATE_COLORS, range: [0, 2]})
  ]
});
