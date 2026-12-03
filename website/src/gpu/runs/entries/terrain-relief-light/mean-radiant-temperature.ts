// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addMeanRadiantTemperatureRecipe,
  getGPUMeanRadiantTemperatureRecipeParameterValues
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {aimAround} from '../../interaction';
import {parameters} from './mean-radiant-temperature.parameters';
import {drawGrid} from './support/terrain';

const COLUMNS = 72;
const ROWS = 48;
const CELL_COUNT = COLUMNS * ROWS;
const BUILDINGS = [
  [9, 7, 26, 17, 18],
  [34, 5, 48, 16, 14],
  [55, 8, 65, 26, 27],
  [13, 26, 29, 41, 25],
  [37, 29, 51, 42, 19]
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Mean radiant temperature (°C) at street level in a synthetic neighborhood.',
  createInputs() {
    const heights = new Float32Array(CELL_COUNT);
    const buildings = new Uint32Array(CELL_COUNT);
    for (const [left, top, right, bottom, height] of BUILDINGS) {
      for (let row = top; row < bottom; row++) {
        heights.fill(height, row * COLUMNS + left, row * COLUMNS + right);
        buildings.fill(1, row * COLUMNS + left, row * COLUMNS + right);
      }
    }
    return {columns: COLUMNS, rows: ROWS, heights, buildings};
  },
  build(builder, inputs, values) {
    const grid = makeGPURasterMetadata({
      width: inputs.columns,
      height: inputs.rows,
      cellSize: 2,
      rowDirection: 'south'
    });
    const pack = (current: typeof values) => {
      const packed = getGPUMeanRadiantTemperatureRecipeParameterValues(
        {
          azimuthDegrees: current.azimuthDegrees,
          altitudeDegrees: current.altitudeDegrees,
          wallTemperatureKelvin: current.wallTemperatureKelvin,
          directNormalIrradiance: 750,
          diffuseHorizontalIrradiance: 100,
          skyTemperatureKelvin: 275,
          groundTemperatureKelvin: 310
        },
        grid
      );
      if (packed.solar.source !== 'solar-irradiance') throw new Error('Expected solar irradiance');
      return {...packed, solar: packed.solar};
    };
    const initial = pack(values);
    const heights = builder.upload('surface-height', 'float32', inputs.heights);
    const buildings = builder.upload('building-mask', 'uint32', inputs.buildings);
    const weather = builder.upload('weather', 'float32', initial.parameters);
    const horizon = builder.upload('horizon-parameters', 'float32', initial.horizonParameters);
    const solar = builder.upload('solar-parameters', 'float32', initial.solar.parameters);
    const sunTable = builder.upload('sun-table', 'float32', initial.solar.sunTable);
    const temperature = builder.allocate('temperature', 'float32', CELL_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    addMeanRadiantTemperatureRecipe(builder.graph, {
      grid,
      elevation: makeGPURasterBand(heights.view, grid),
      buildingMask: {
        id: 'buildings',
        format: 'uint32',
        storage: {kind: 'buffer', values: buildings.view}
      },
      maximumRadius: 36,
      parameters: weather.view,
      horizonParameters: horizon.view,
      solar: {source: 'solar-irradiance', parameters: solar.view, sunTable: sunTable.view},
      output: {
        temperature: temperature.view,
        validity: validity.view,
        status: {approximation: approximation.view}
      }
    });
    return {
      outputs: {heights, temperature},
      update(current) {
        const next = pack(current);
        weather.write(next.parameters);
        horizon.write(next.horizonParameters);
        solar.write(next.solar.parameters);
        sunTable.write(next.solar.sunTable);
      }
    };
  },
  interaction: aimAround(parameters, {
    hint: 'aim the sun',
    angle: 'azimuthDegrees',
    distance: {parameter: 'altitudeDegrees', invert: true},
    readout: values => `Sun ${values.azimuthDegrees}° · ${values.altitudeDegrees}° up`
  }),
  draw: ({inputs, outputs}) => [
    drawGrid(inputs, outputs.heights, {context: true, range: [0, 27]}),
    drawGrid(inputs, outputs.temperature, {range: [20, 65]})
  ]
});
