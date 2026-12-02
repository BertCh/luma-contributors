// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterTravelTimeParameterValues,
  GPURasterTravelTime,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-travel-time.parameters';

const COLUMNS = 41;
const ROWS = 37;
const SOURCE_COLUMN = 3;
const SOURCE_ROW = 2;
const MAXIMUM_DISPLAY_TIME = 90 / ROWS;

export default defineOperationRun({
  parameters,
  rebuildOn: ['mediumKind', 'maximumIterations'],
  caption: 'Move the seed to see arrival bands bend at the boundary.',
  createInputs: ({world}) => {
    // Use the refraction fixture's medium; calibrated slowness is 1 on the left and 1/3 on the right.
    const seeds = new Uint32Array(COLUMNS * ROWS);
    const medium = Float32Array.from(seeds, (_, cell) => (cell % COLUMNS < 19.5 ? 3 : 1));
    const bounds = [0, 0, world.width, world.height] as const;
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: [world.width / COLUMNS, world.height / ROWS],
      origin: [bounds[0], bounds[3]]
    });
    const centers = new Float32Array(seeds.length * 2);
    for (let cell = 0; cell < seeds.length; cell++) {
      centers.set(
        getRasterCellCenter(COLUMNS, ROWS, bounds, cell % COLUMNS, Math.floor(cell / COLUMNS)),
        cell * 2
      );
    }
    return {
      grid,
      seeds,
      medium,
      centers,
      cellIndex: createPointIndex(centers),
      source: SOURCE_ROW * COLUMNS + SOURCE_COLUMN
    };
  },
  build(builder, inputs, values) {
    const {grid} = inputs;
    const medium = builder.upload('medium', 'float32', inputs.medium);
    const seedMask = builder.allocate('seed-mask', 'uint32', inputs.seeds.length);
    const settings = builder.upload(
      'parameters',
      'float32',
      getGPURasterTravelTimeParameterValues({}, grid)
    );
    const travelTimes = builder.allocate('travel-times', 'float32', inputs.seeds.length);
    builder.graph.add(
      new GPURasterTravelTime({
        grid,
        medium: makeGPURasterBand(medium.view, grid, {id: 'medium', scale: 1 / 3}),
        mediumKind: values['mediumKind'] === 0 ? 'speed' : 'slowness',
        seedMask: seedMask.view,
        parameters: settings.view,
        maximumIterations: values['maximumIterations'],
        output: {
          travelTimes: travelTimes.view,
          validity: builder.allocate('validity', 'uint32', inputs.seeds.length).view,
          status: {
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {medium, travelTimes},
      update: () => {
        inputs.seeds.fill(0);
        inputs.seeds[inputs.source] = 1;
        seedMask.write(inputs.seeds);
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the seed',
    rest: [(SOURCE_COLUMN + 0.5) / COLUMNS, (SOURCE_ROW + 0.5) / ROWS],
    resolve(pointer, {inputs}) {
      const source = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.source);
      const rerun = source !== inputs.source;
      inputs.source = source;
      return {
        rerun,
        glyphs: [
          {shape: 'crosshair', at: [inputs.centers[source * 2], inputs.centers[source * 2 + 1]]}
        ],
        readout: `seed [${source % COLUMNS}, ${Math.floor(source / COLUMNS)}]`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.medium,
      columns: COLUMNS,
      rows: ROWS,
      range: [1, 3]
    },
    {
      layer: 'raster',
      values: outputs.travelTimes,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, MAXIMUM_DISPLAY_TIME],
      bands: 30,
      alpha: 0.95
    }
  ]
});
