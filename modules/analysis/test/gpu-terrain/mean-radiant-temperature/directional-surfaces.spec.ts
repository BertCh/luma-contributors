// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUMeanRadiantTemperature} from '../../../src/gpu-terrain/mean-radiant-temperature/gpu-mean-radiant-temperature';
import {getGPUMeanRadiantTemperatureParameterValues} from '../../../src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-parameters';
import {
  addMeanRadiantTemperatureRecipe,
  getGPUMeanRadiantTemperatureRecipeParameterValues
} from '../../../src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-recipe';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeDirectionalTemperatureOracle,
  ENCLOSURE,
  MIXED_SURFACES,
  OPEN_SKY,
  packDirectionalSurfaceCells,
  WALLED_ENCLOSURE,
  WARM_EAST,
  type DirectionalSurfaceCell
} from './directional-surface-oracle';
import {BLACK_SURROUNDINGS_WEATHER} from './mean-radiant-temperature-oracle';

/** Absolute tolerance in °C for float32 irradiance sums and the fourth root. */
const TEMPERATURE_TOLERANCE = 0.002;

function createTestGraph(device: Device) {
  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
  };
  const output = <Format extends 'float32' | 'uint32'>(id: string, format: Format, count: number) => {
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, count)};
  };
  return {
    graph,
    input,
    output,
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it.each(['solar-irradiance', 'solar-shadow-mask', 'terrain-cast-shadow'] as const)(
  'composes directional surfaces with %s and replays the same packed binding',
  async source => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {graph, input, output, destroy} = createTestGraph(device);
    const width = 5;
    const grid = makeGPURasterMetadata({width, height: 5, cellSize: 10, rowDirection: 'north'});
    const cellCount = 25;
    const buildingReceiver = 0;
    const maskReceiver = 7;
    const exactlyFullReceiver = 8;
    const shadedReceiver = 2 * width + 2;
    const sunlitReceiver = 2 * width + 4;
    const walledReceiver = 24;
    const checkedReceivers = [
      buildingReceiver,
      1,
      2,
      3,
      4,
      5,
      6,
      maskReceiver,
      exactlyFullReceiver,
      shadedReceiver,
      sunlitReceiver,
      walledReceiver
    ];
    const night = {...BLACK_SURROUNDINGS_WEATHER, skyTemperatureKelvin: 240};
    const nonblackNight = {...night, wallEmissivity: 0.5};
    const day = {
      ...night,
      altitudeDegrees: 30,
      directNormalIrradiance: 600,
      diffuseHorizontalIrradiance: 100,
      skyEmissivity: 0.9,
      groundEmissivity: 0.75,
      wallEmissivity: 0.5,
      groundAlbedo: 0.25,
      wallAlbedo: 0.75
    };
    const nightCells = Array<DirectionalSurfaceCell>(cellCount).fill(OPEN_SKY);
    nightCells.splice(
      0,
      7,
      ENCLOSURE,
      OPEN_SKY,
      WARM_EAST,
      MIXED_SURFACES,
      // Both fractions are exact float32 values. The rounded float32 sum is still 0.5.
      {...OPEN_SKY, west: [0.375, 0.125 + 2 ** -26, 300, 300]},
      {...OPEN_SKY, up: [1, 0, 1001, Number.NaN]},
      {...OPEN_SKY, groundTemperatureKelvin: Number.POSITIVE_INFINITY}
    );
    nightCells[exactlyFullReceiver] = {...OPEN_SKY, west: [0.375, 0.125, 300, 300]};
    nightCells[walledReceiver] = WALLED_ENCLOSURE;
    const dayCells = [...nightCells];
    dayCells[2] = {...WARM_EAST, east: [0, 0.5, Number.NaN, 360]};
    dayCells[3] = {...MIXED_SURFACES, west: [Number.NaN, 0, 290, Number.NaN]};
    dayCells[4] = MIXED_SURFACES;
    dayCells[5] = OPEN_SKY;
    dayCells[6] = OPEN_SKY;
    dayCells[shadedReceiver] = MIXED_SURFACES;
    dayCells[sunlitReceiver] = MIXED_SURFACES;
    const nightInvalid = [4, 5, 6, maskReceiver];
    const frames = [
      {weather: night, cells: nightCells, invalid: nightInvalid},
      {weather: nonblackNight, cells: nightCells, invalid: nightInvalid},
      {weather: day, cells: dayCells, invalid: [buildingReceiver, 3]}
    ];
    const options = {solarSource: source, angularRadiusDegrees: 0};
    const initial = getGPUMeanRadiantTemperatureRecipeParameterValues(night, grid, options);
    const buildings = new Uint32Array(cellCount);
    const maskFlags = new Uint32Array(cellCount).fill(1);
    maskFlags[maskReceiver] = 0;
    const elevations = new Float32Array(cellCount);
    // A 10 m rise one 10 m cell north of the center gives a 45-degree horizon.
    // The 30-degree north sun is blocked there and clear at the receiver two columns east.
    elevations[shadedReceiver + width] = 10;
    try {
      const elevation = input('dsm', 'float32', elevations);
      const buildingMask = input('buildings', 'uint32', buildings);
      const maskValidity = input('mask-validity', 'uint32', maskFlags);
      const surfaceInput = input(
        'directional-surfaces',
        'float32x4',
        packDirectionalSurfaceCells(nightCells)
      );
      const directionalSurfaces = graph.createDataView(surfaceInput.view.buffer, {
        format: 'float32x4',
        length: cellCount * 6,
        byteOffset: 16
      });
      const parameters = input('weather-parameters', 'float32', initial.parameters);
      const horizonParameters = input('horizon-parameters', 'float32', initial.horizonParameters);
      const solarParameters = input('solar-parameters', 'float32', initial.solar.parameters);
      const solar =
        initial.solar.source === 'solar-irradiance'
          ? {
              source: initial.solar.source,
              parameters: solarParameters.view,
              sunTable: input('sun-table', 'float32', initial.solar.sunTable)
            }
          : {source: initial.solar.source, parameters: solarParameters.view};
      const temperature = output('temperature', 'float32', cellCount);
      const validity = output('validity', 'uint32', cellCount);
      const approximation = output('approximation', 'uint32', 1);
      const result = addMeanRadiantTemperatureRecipe(graph, {
        grid,
        elevation: {id: 'dsm', format: 'float32', storage: {kind: 'buffer', values: elevation.view}},
        buildingMask: {
          id: 'buildings',
          format: 'uint32',
          storage: {kind: 'buffer', values: buildingMask.view},
          validity: maskValidity.view
        },
        directionalSurfaces,
        directionCount: 4,
        maximumRadius: 1,
        parameters: parameters.view,
        horizonParameters: horizonParameters.view,
        solar: solar.source === 'solar-irradiance' ? {...solar, sunTable: solar.sunTable.view} : solar,
        output: {
          temperature: temperature.view,
          validity: validity.view,
          status: {approximation: approximation.view}
        }
      });
      expect(result.status.stages.map(stage => stage.stage)).toEqual([
        'terrain-horizon',
        source,
        'mean-radiant-temperature'
      ]);
      expect(result.status.stages[2].status.approximation).toBe(approximation.view);
      expect(Boolean(result.intermediates.horizontalIrradiance)).toBe(source === 'solar-irradiance');

      const compiled = graph.compile();
      try {
        for (const frame of frames) {
          const packed = getGPUMeanRadiantTemperatureRecipeParameterValues(
            frame.weather,
            grid,
            options
          );
          // The uniform ground and wall settings are unused by the directional kernel.
          packed.parameters[5] = Number.NaN;
          packed.parameters[6] = Number.NaN;
          parameters.buffer.write(packed.parameters);
          horizonParameters.buffer.write(packed.horizonParameters);
          solarParameters.buffer.write(packed.solar.parameters);
          if (solar.source === 'solar-irradiance' && packed.solar.source === 'solar-irradiance') {
            solar.sunTable.buffer.write(packed.solar.sunTable);
          }
          surfaceInput.buffer.write(packDirectionalSurfaceCells(frame.cells));
          if (frame.weather === day) {
            maskFlags[maskReceiver] = 1;
            maskValidity.buffer.write(maskFlags);
            buildings[buildingReceiver] = 1;
            buildingMask.buffer.write(buildings);
          }
          approximation.buffer.write(new Uint32Array([0]));
          submitGraph(device, compiled, undefined);

          const values = await readFloat32(temperature.buffer);
          const flags = await readUint32(validity.buffer);
          for (const cellIndex of checkedReceivers) {
            const label = `${source}, altitude ${frame.weather.altitudeDegrees}, wall emissivity ${frame.weather.wallEmissivity}, cell ${cellIndex}`;
            if (frame.invalid.includes(cellIndex)) {
              expect(flags[cellIndex], label).toBe(0);
              expect(values[cellIndex], label).toBeNaN();
            } else {
              const sunVisibility = frame.weather === day && cellIndex !== shadedReceiver ? 1 : 0;
              const expected =
                frame.weather === nonblackNight && cellIndex === walledReceiver
                  ? (0.75 * 300 ** 4 + 0.25 * 240 ** 4) ** 0.25 - 273.15
                  : computeDirectionalTemperatureOracle(
                      frame.weather,
                      frame.cells[cellIndex],
                      sunVisibility
                    );
              expect(flags[cellIndex], label).toBe(1);
              expect(Number.isFinite(values[cellIndex]), label).toBe(true);
              expect(Math.abs(values[cellIndex] - expected), label).toBeLessThan(TEMPERATURE_TOLERANCE);
            }
          }
          expect(await readUint32(approximation.buffer)).toEqual([1]);
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      destroy();
    }
  }
);

it('uses supplied horizontal irradiance in directional exchange and rejects it outside its range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, input, output, destroy} = createTestGraph(device);
  const grid = makeGPURasterMetadata({width: 1, height: 1});
  const weather = {
    ...BLACK_SURROUNDINGS_WEATHER,
    altitudeDegrees: 30,
    directNormalIrradiance: 600,
    diffuseHorizontalIrradiance: 100
  };
  try {
    const suppliedHorizontalIrradiance = 180;
    const horizontalIrradiance = input(
      'horizontal',
      'float32',
      new Float32Array([suppliedHorizontalIrradiance])
    );
    const temperature = output('temperature', 'float32', 1);
    const validity = output('validity', 'uint32', 1);
    const approximation = output('approximation', 'uint32', 1);
    const parameters = input('weather', 'float32', getGPUMeanRadiantTemperatureParameterValues(weather));
    graph.add(
      new GPUMeanRadiantTemperature({
        grid,
        buildingMask: {
          id: 'buildings',
          format: 'uint32',
          storage: {kind: 'buffer', values: input('buildings', 'uint32', new Uint32Array([0])).view}
        },
        directionalSurfaces: input(
          'directional-surfaces',
          'float32x4',
          packDirectionalSurfaceCells([OPEN_SKY]).slice(4)
        ).view,
        irradianceSkyViewFactor: input('sky', 'float32', new Float32Array([1])).view,
        sunVisibility: input('sun', 'float32', new Float32Array([0.5])).view,
        horizontalIrradiance: horizontalIrradiance.view,
        parameters: parameters.view,
        output: {
          temperature: temperature.view,
          validity: validity.view,
          status: {approximation: approximation.view}
        }
      })
    );
    const compiled = graph.compile();
    try {
      // The north panel receives the visible beam. The upward panel receives the supplied
      // irradiance. Each cardinal panel receives half the open-sky diffuse irradiance.
      const weightedShortwave =
        0.22 * 300 * Math.cos(Math.PI / 6) + 0.06 * suppliedHorizontalIrradiance + 0.44 * 100;
      const expectedKelvin =
        (300 ** 4 + (0.7 * weightedShortwave) / (0.97 * 5.670374419e-8)) ** 0.25;
      submitGraph(device, compiled, undefined);
      const [actual] = await readFloat32(temperature.buffer);
      expect(Number.isFinite(actual)).toBe(true);
      expect(Math.abs(actual - (expectedKelvin - 273.15))).toBeLessThan(TEMPERATURE_TOLERANCE);
      expect(await readUint32(validity.buffer)).toEqual([1]);

      // From weather and visibility the upward panel would still reconstruct 250 W/m².
      horizontalIrradiance.buffer.write(new Float32Array([20_001]));
      submitGraph(device, compiled, undefined);
      expect((await readFloat32(temperature.buffer))[0]).toBeNaN();
      expect(await readUint32(validity.buffer)).toEqual([0]);
      expect(await readUint32(approximation.buffer)).toEqual([1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});
