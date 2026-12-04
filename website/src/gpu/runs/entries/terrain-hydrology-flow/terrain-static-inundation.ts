// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addTerrainStaticInundationRecipe,
  getGPUTerrainStaticInundationParameterValues,
  GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-static-inundation.parameters';

const COLUMNS = 7;
const ROWS = 5;
const CELL_COUNT = COLUMNS * ROWS;
const NO_DATA = -99;

export default defineOperationRun({
  parameters,
  rebuildOn: ['connectivity'],
  buildCache: 2,
  caption:
    'An original levee basin. Eight neighbors let water cross the diagonal at the missing cell.',
  createInputs() {
    // Adapt the queue-fill fixture, widening the lower pocket to show diagonal connectivity.
    const elevation = Float32Array.of(
      1,
      1,
      9,
      0,
      9,
      9,
      9,
      1,
      1,
      9,
      9,
      9,
      9,
      0,
      9,
      1,
      1,
      1,
      9,
      9,
      1,
      9,
      0,
      2,
      NO_DATA,
      NaN,
      9,
      3,
      9,
      0,
      0,
      9,
      9,
      9,
      1
    );
    const observed = new Uint32Array(CELL_COUNT).fill(1);
    observed[8] = 0;
    const sources = new Uint32Array(CELL_COUNT);
    sources[1] = 1;
    sources[13] = 1;
    const barriers = new Uint32Array(CELL_COUNT);
    barriers[16] = 1;
    return {elevation, observed, sources, barriers};
  },
  build(builder, inputs, values) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: [2, 3]});
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const observed = builder.upload('observed', 'uint32', inputs.observed);
    const sources = builder.upload('sources', 'uint32', inputs.sources);
    const barriers = builder.upload('barriers', 'uint32', inputs.barriers);
    const stage = builder.allocate(
      'stage',
      'float32',
      GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH
    );
    const wetExtent = builder.allocate('wet-extent', 'uint32', CELL_COUNT);
    const depth = builder.allocate('depth', 'float32', CELL_COUNT);
    addTerrainStaticInundationRecipe(builder.graph, {
      mode: 'connected-stage',
      grid,
      elevation: makeGPURasterBand(elevation.view, grid, {
        validity: observed.view,
        noDataValue: NO_DATA,
        scale: 0.5,
        offset: 2
      }),
      parameters: stage.view,
      barrierMask: barriers.view,
      sourceMask: sources.view,
      connectivity: values.connectivity === 1 ? 8 : 4,
      output: {
        wetExtent: wetExtent.view,
        depth: depth.view,
        validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
        status: {
          complete: builder.allocate('complete', 'uint32', 1).view,
          converged: builder.allocate('converged', 'uint32', 1).view,
          iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
          iterationLimitReached: builder.allocate('iteration-limit', 'uint32', 1).view
        }
      }
    });
    return {
      outputs: {elevation, wetExtent, depth},
      update: current =>
        stage.write(
          getGPUTerrainStaticInundationParameterValues({
            mode: 'connected-stage',
            stage: current.stage
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'raise the water',
    y: 'stage',
    decorate: (values, pointer, {world}) => ({
      glyphs: [{shape: 'line', from: [0, pointer.y], to: [world.width, pointer.y], dashed: true}],
      readout: `stage ${values.stage.toFixed(2)} m`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 9]
    },
    {
      layer: 'raster',
      values: outputs.wetExtent,
      columns: COLUMNS,
      rows: ROWS,
      categories: [
        [0, 0, 0, 0],
        [0.1, 0.48, 0.9, 0.65]
      ]
    },
    {
      layer: 'raster',
      values: outputs.depth,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'sequential',
      range: [0, 5],
      fade: true
    }
  ]
});
