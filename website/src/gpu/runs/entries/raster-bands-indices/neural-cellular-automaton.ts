// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUNeuralCellularAutomatonNetworkLayout,
  getGPUNeuralCellularAutomatonParameterValues,
  GPUNeuralCellularAutomaton,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './neural-cellular-automaton.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 64;
const ROWS = 40;
const CELL_COUNT = COLUMNS * ROWS;
const SEED_COLUMN = 31;
const SEED_ROW = 19;
const MAXIMUM_STEPS = 24;
const HIDDEN_WIDTH = 4;
const LAYOUT = getGPUNeuralCellularAutomatonNetworkLayout(['alpha'], HIDDEN_WIDTH);

export default defineOperationRun({
  parameters,
  caption: 'Alpha grows outward from one cell using seeded illustrative weights.',
  createInputs({random, seed, world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(CELL_COUNT * 2);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), cell * 2);
    }
    const model = Float32Array.from({length: LAYOUT.parameterCount}, () => (random() - 0.5) * 0.16);
    // A positive residual bias lets the one-cell seed spread into its neighborhood.
    model[LAYOUT.layers[1].biasOffset] = 0.18 + random() * 0.04;
    return {
      columns: COLUMNS,
      rows: ROWS,
      bounds,
      cellCenters: createPointIndex(centers),
      model,
      seed,
      seedCell: SEED_ROW * COLUMNS + SEED_COLUMN
    };
  },
  build(builder, inputs) {
    const state = builder.allocate('state', 'float32', CELL_COUNT);
    const generation = builder.allocate('generation', 'uint32', 1);
    const controls = builder.upload(
      'parameters',
      'uint32',
      getGPUNeuralCellularAutomatonParameterValues(LAYOUT, {stepCount: 0})
    );
    const initial = new Float32Array(CELL_COUNT);
    const zeroGeneration = Uint32Array.of(0);
    builder.graph.add(
      new GPUNeuralCellularAutomaton({
        grid: makeGPURasterMetadata({
          width: COLUMNS,
          height: ROWS,
          cellSize: [inputs.bounds[2] / COLUMNS, inputs.bounds[3] / ROWS],
          origin: [0, inputs.bounds[3]]
        }),
        state: state.view,
        generation: generation.view,
        channelCount: LAYOUT.channelNames.length,
        hiddenWidth: HIDDEN_WIDTH,
        maximumSteps: MAXIMUM_STEPS,
        modelParameters: builder.upload('model', 'float32', inputs.model).view,
        parameters: controls.view,
        output: {
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {state},
      update({stepCount, updateProbability}) {
        initial.fill(0);
        initial[inputs.seedCell] = 1;
        state.write(initial);
        generation.write(zeroGeneration);
        controls.write(
          getGPUNeuralCellularAutomatonParameterValues(LAYOUT, {
            stepCount,
            updateProbability,
            seed: inputs.seed
          })
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move seed cell',
    rest: [(SEED_COLUMN + 0.5) / COLUMNS, (SEED_ROW + 0.5) / ROWS],
    resolve(pointer, {inputs}) {
      const index = chooseSticky(inputs.cellCenters, pointer.x, pointer.y, inputs.seedCell);
      const rerun = index !== inputs.seedCell;
      inputs.seedCell = index;
      const column = index % COLUMNS;
      const row = Math.floor(index / COLUMNS);
      return {
        rerun,
        glyphs: [
          {shape: 'crosshair', at: getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row)}
        ],
        readout: `Seed cell ${column}, ${row}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.state, {ramp: 'sequential', range: [0, 2.5], smoothing: true})
  ]
});
