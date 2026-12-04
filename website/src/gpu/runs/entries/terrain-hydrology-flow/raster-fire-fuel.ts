// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterFireFuelParameterValues,
  GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH,
  GPURasterFireFuel,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-fire-fuel.parameters';

const COLUMNS = 48;
const ROWS = 32;
const WIND_REST = [0.625, 0.5] as const;
const WIND_COMPONENT_SCALE = 6;
const SURFACE_AREA_TO_VOLUME_PER_METER = 1000 / 0.3048;

export default defineOperationRun({
  parameters,
  caption: 'Head-fire rate in m/s over a synthetic bed with moist patches and a bare strip.',
  createInputs() {
    const cellCount = COLUMNS * ROWS;
    const load = new Float32Array(cellCount);
    const moisture = new Float32Array(cellCount);
    const slope = new Float32Array(cellCount * 2);
    // Vary the headless fixture's fine dead fuel, moisture and opposing slopes across the grid.
    for (let cell = 0; cell < cellCount; cell++) {
      const column = (cell % COLUMNS) / (COLUMNS - 1);
      const row = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const bareStrip = 0.7 + 0.07 * Math.sin(2 * Math.PI * row);
      load[cell] = Math.abs(column - bareStrip) < 0.025 ? 0 : 1.8 + 0.35 * Math.cos(9 * row);
      moisture[cell] = 0.155 + 0.11 * Math.sin(8 * column + 2 * Math.cos(6 * row));
      slope[2 * cell] = 0.38 * Math.cos(2 * Math.PI * column);
      slope[2 * cell + 1] = 0.29 * Math.sin(2 * Math.PI * row);
    }
    return {
      load,
      moisture,
      slope,
      windColumn: (WIND_REST[0] - 0.5) * WIND_COMPONENT_SCALE,
      windRow: (WIND_REST[1] - 0.5) * WIND_COMPONENT_SCALE
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 10});
    const cellCount = inputs.load.length;
    const fuelLoad = builder.upload('fuel-load', 'float32', inputs.load);
    const fuelMoisture = builder.upload('fuel-moisture', 'float32', inputs.moisture);
    const slopeGradient = builder.upload('slope-gradient', 'float32x2', inputs.slope);
    const windVelocity = builder.allocate('wind-velocity', 'float32x2', cellCount);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH
    );
    const headRate = builder.allocate('head-rate', 'float32', cellCount);
    builder.graph.add(
      new GPURasterFireFuel({
        grid,
        fuelLoad: makeGPURasterBand(fuelLoad.view, grid, {id: 'fuel-load'}),
        fuelMoisture: makeGPURasterBand(fuelMoisture.view, grid, {id: 'fuel-moisture'}),
        slopeGradient: slopeGradient.view,
        windVelocity: windVelocity.view,
        parameters: settings.view,
        output: {
          headRate: headRate.view,
          lengthToBreadth: builder.allocate('length-to-breadth', 'float32', cellCount).view,
          headDirectionRadians: builder.allocate('head-direction', 'float32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {approximation: builder.allocate('approximation', 'uint32', 1).view}
        }
      })
    );
    const wind = new Float32Array(cellCount * 2);
    const packedSettings = new Float32Array(GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH);
    return {
      outputs: {fuelMoisture, headRate},
      update({fuelBedDepthMeters, moistureOfExtinction}) {
        for (let cell = 0; cell < cellCount; cell++) {
          wind[2 * cell] = inputs.windColumn;
          wind[2 * cell + 1] = inputs.windRow;
        }
        windVelocity.write(wind);
        settings.write(
          getGPURasterFireFuelParameterValues(
            {
              fuelBedDepthMeters,
              surfaceAreaToVolumePerMeter: SURFACE_AREA_TO_VOLUME_PER_METER,
              moistureOfExtinction
            },
            packedSettings
          )
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'aim the wind',
    rest: WIND_REST,
    resolve(pointer, {inputs, world}) {
      const windColumn = Math.round((pointer.unitX - 0.5) * WIND_COMPONENT_SCALE * 20) / 20;
      const windRow = Math.round((pointer.unitY - 0.5) * WIND_COMPONENT_SCALE * 20) / 20;
      const rerun = windColumn !== inputs.windColumn || windRow !== inputs.windRow;
      inputs.windColumn = windColumn;
      inputs.windRow = windRow;
      const center = [world.width / 2, world.height / 2] as const;
      return {
        rerun,
        glyphs: [{shape: 'arrow', from: center, to: [pointer.x, pointer.y]}],
        readout: `wind ${Math.hypot(windColumn, windRow).toFixed(2)} m/s`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.fuelMoisture,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 0.3]
    },
    {
      layer: 'raster',
      values: outputs.headRate,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 0.5],
      bands: 12
    }
  ]
});
