// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterTerrainWindParameterValues,
  GPURasterTerrainWind,
  GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-terrain-wind.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Synthetic terrain on the left and projected eastward discharge (m³/s) on the right.',
  createInputs() {
    const columns = 32;
    const rows = 32;
    const cellCount = columns * rows;
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: [2, 3]});
    // Adapt the manufactured fixture's periodic modes and the variable-terrain fixture's
    // unequal spacing. Combine modes to show lateral variation in the projected face flux.
    const elevation = new Float32Array(cellCount);
    const ambientVelocity = new Float32Array(2 * cellCount);
    const eastPerturbation = new Float32Array(cellCount);
    for (let cell = 0; cell < cellCount; cell++) {
      const columnPhase = (2 * Math.PI * ((cell % columns) + 0.5)) / columns;
      const rowPhase = (2 * Math.PI * (Math.floor(cell / columns) + 0.5)) / rows;
      const ridge = Math.cos(columnPhase);
      const crossSlope = Math.sin(rowPhase);
      elevation[cell] = 6 + 2 * ridge + 2 * crossSlope + 1.5 * ridge * crossSlope;
      eastPerturbation[cell] = 0.75 * ridge + 1.25 * crossSlope;
      ambientVelocity[2 * cell + 1] = 0.75 * crossSlope;
    }
    return {grid, columns, rows, cellCount, elevation, ambientVelocity, eastPerturbation};
  },
  build(builder, {grid, columns, rows, cellCount, elevation, ambientVelocity, eastPerturbation}) {
    const terrain = builder.upload('terrain', 'float32', elevation);
    const wind = builder.allocate('ambient-velocity', 'float32x2', cellCount);
    const controls = builder.allocate(
      'upper-surface',
      'float32',
      GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH
    );
    const faceDischargeX = builder.allocate('eastward-discharge', 'float32', (columns + 1) * rows);
    builder.graph.add(
      new GPURasterTerrainWind({
        grid,
        elevation: makeGPURasterBand(terrain.view, grid, {id: 'terrain'}),
        velocity: wind.view,
        parameters: controls.view,
        output: {
          depth: builder.allocate('depth', 'float32', cellCount).view,
          velocity: builder.allocate('projected-velocity', 'float32x2', cellCount).view,
          faceDischargeX: faceDischargeX.view,
          faceDischargeY: builder.allocate('row-discharge', 'float32', columns * (rows + 1)).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {terrain, faceDischargeX},
      update({upperSurfaceElevation, eastWind}) {
        for (let cell = 0; cell < cellCount; cell++) {
          ambientVelocity[2 * cell] = eastWind + eastPerturbation[cell];
        }
        wind.write(ambientVelocity);
        controls.write(getGPURasterTerrainWindParameterValues({upperSurfaceElevation}));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'raise upper surface',
    x: 'upperSurfaceElevation',
    decorate: ({upperSurfaceElevation}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Upper surface ${upperSurfaceElevation} m`
    })
  }),
  draw: ({inputs: {columns, rows}, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.terrain,
      columns,
      rows,
      range: [2, 12],
      panel: [0, 0, 0.49, 1]
    },
    {
      layer: 'raster',
      values: outputs.faceDischargeX,
      columns: columns + 1,
      rows,
      ramp: 'diverging',
      range: [-250, 250],
      panel: [0.51, 0, 1, 1]
    }
  ]
});
