// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addMeanRadiantTemperatureRecipe,
  getGPUMeanRadiantTemperatureParameterValues,
  getGPUMeanRadiantTemperatureRecipeParameterValues,
  GPUMeanRadiantTemperature,
  type GPUMeanRadiantTemperatureSettings,
  type GPUMeanRadiantTemperatureSolarSource
} from '../../../src/gpu-terrain/mean-radiant-temperature/index';
import {GPUSolarIrradiance} from '../../../src/gpu-terrain/terrain-illumination/gpu-solar-irradiance';
import {GPUSolarShadowMask} from '../../../src/gpu-terrain/terrain-illumination/gpu-solar-shadow-mask';
import {GPUTerrainCastShadow} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-cast-shadow';
import {GPUTerrainHorizon} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-horizon';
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
  BLACK_SURROUNDINGS_WEATHER,
  computeRadiantTemperatureOracle
} from './mean-radiant-temperature-oracle';

/** Tests use an absolute temperature tolerance of 0.002 °C for float32 fourth roots. */
const TEMPERATURE_TOLERANCE = 0.002;

function expectTemperature(actual: number, expected: number, label: string) {
  if (Number.isNaN(expected)) {
    expect(actual, label).toBeNaN();
  } else {
    expect(Number.isFinite(actual), label).toBe(true);
    expect(Math.abs(actual - expected), label).toBeLessThan(TEMPERATURE_TOLERANCE);
  }
}

it('combines partial sunlight with diffuse, wall and ground radiation and clears no-data on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width: 5, height: 2});
  const cellCount = 10;
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, values.length)};
  };
  const temperature = createOutputBuffer(device, cellCount);
  const statusBuffer = createOutputBuffer(device, cellCount + 1);
  buffers.push(temperature, statusBuffer);
  const weather = {
    azimuthDegrees: 45,
    altitudeDegrees: 30,
    directNormalIrradiance: 600,
    diffuseHorizontalIrradiance: 120,
    skyTemperatureKelvin: 270,
    groundTemperatureKelvin: 315,
    wallTemperatureKelvin: 305,
    skyEmissivity: 0.85,
    groundEmissivity: 0.9,
    wallEmissivity: 0.8,
    groundAlbedo: 0.25,
    wallAlbedo: 0.4
  };
  const night = {...weather, altitudeDegrees: -30};
  const sky = new Float32Array([1, 0.5, 0, 0.25, 1, NaN, 1, 1.125, 1, 1]);
  const sun = new Float32Array([1, 0.5, 0, 1, 1, 1, NaN, 1, 1, 1]);
  const nightSun = sun.map(value => (Number.isNaN(value) ? value : 0));
  const buildings = new Uint32Array([0, 0, 0, 7, 0, 0, 0, 0, 0, 0]);
  const maskValidity = new Uint32Array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1]);
  // On open ground, 600 * sin(30°) + 120 = 420 W/m². Cell 1 receives half of both terms.
  const horizontal = new Float32Array([420, 210, 0, 0, 0, 0, 0, 0, NaN, 20_001]);
  try {
    const parameters = input(
      'parameters',
      'float32',
      getGPUMeanRadiantTemperatureParameterValues(weather)
    );
    const buildingValues = input('building-mask', 'uint32', buildings);
    const visibility = input('sun-visibility', 'float32', sun);
    const validity = importGraphBuffer(
      graph,
      'validity-and-approximation',
      statusBuffer,
      'uint32',
      cellCount
    );
    const approximation = graph.createDataView(validity.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: cellCount * Uint32Array.BYTES_PER_ELEMENT
    });
    graph.add(
      new GPUMeanRadiantTemperature({
        grid,
        buildingMask: {
          id: 'buildings',
          format: 'uint32',
          storage: {kind: 'buffer', values: buildingValues.view},
          validity: input('mask-validity', 'uint32', maskValidity).view
        },
        irradianceSkyViewFactor: input('sky-fractions', 'float32', sky).view,
        sunVisibility: visibility.view,
        horizontalIrradiance: input('horizontal-shortwave', 'float32', horizontal).view,
        parameters: parameters.view,
        output: {
          temperature: importGraphBuffer(graph, 'temperature', temperature, 'float32', cellCount),
          validity,
          status: {approximation}
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const frame of [weather, night]) {
        parameters.buffer.write(getGPUMeanRadiantTemperatureParameterValues(frame));
        const frameSun = frame === weather ? sun : nightSun;
        visibility.buffer.write(frameSun);
        submitGraph(device, compiled, undefined);
        const values = await readFloat32(temperature);
        const flags = await readUint32(statusBuffer);
        for (let cell = 0; cell < cellCount; cell++) {
          const expected =
            frame === weather && cell >= 8
              ? Number.NaN
              : computeRadiantTemperatureOracle(frame, {
                  skyFraction: sky[cell],
                  sunVisibility: frameSun[cell],
                  building: buildings[cell],
                  maskValid: maskValidity[cell] !== 0
                });
          const label = `altitude ${frame.altitudeDegrees}, cell ${cell}`;
          expectTemperature(values[cell], expected, label);
          expect(flags[cell], label).toBe(Number.isFinite(expected) ? 1 : 0);
        }
        expect(flags[cellCount]).toBe(1);
      }

      const corrupted = getGPUMeanRadiantTemperatureParameterValues(weather);
      corrupted[5] = Number.POSITIVE_INFINITY;
      parameters.buffer.write(corrupted);
      statusBuffer.write(new Uint32Array([0]), approximation.byteOffset);
      submitGraph(device, compiled, undefined);
      expect((await readFloat32(temperature)).every(value => Number.isNaN(value))).toBe(true);
      expect(await readUint32(statusBuffer)).toEqual([...new Array<number>(cellCount).fill(0), 1]);

      parameters.buffer.write(getGPUMeanRadiantTemperatureParameterValues(weather));
      visibility.buffer.write(sun);
      submitGraph(device, compiled, undefined);
      expectTemperature(
        (await readFloat32(temperature))[1],
        computeRadiantTemperatureOracle(weather, {skyFraction: 0.5, sunVisibility: 0.5}),
        'cell 1 before the mask changes'
      );
      expect((await readUint32(statusBuffer))[1]).toBe(1);

      buildings[1] = 1;
      buildingValues.buffer.write(buildings);
      submitGraph(device, compiled, undefined);
      const values = await readFloat32(temperature);
      expectTemperature(
        values[0],
        computeRadiantTemperatureOracle(weather, {skyFraction: 1, sunVisibility: 1}),
        'restored frame'
      );
      expect(values[1]).toBeNaN();
      expect(await readUint32(statusBuffer)).toEqual([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

function captureIntermediate(
  graph: GPUCommandGraph<undefined>,
  id: string,
  input: GraphDataView<'float32'>,
  output: GraphDataView<'float32'>
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: 'GPUMeanRadiantTemperatureTest',
      bindings: [
        {name: 'sourceValues', view: input, type: 'f32', access: 'read'},
        {name: 'outputValues', view: output, type: 'f32', access: 'read_write'}
      ],
      invocationCount: input.length,
      body: 'outputValues[outputValuesOffset + index] = sourceValues[sourceValuesOffset + index];'
    })
  );
}

async function runTerrainScene(
  device: Device,
  source: GPUMeanRadiantTemperatureSolarSource,
  rowDirection: 'north' | 'south',
  settings: readonly [GPUMeanRadiantTemperatureSettings, ...GPUMeanRadiantTemperatureSettings[]],
  options: {scene: 'building' | 'ridge' | 'flat'; angularRadiusDegrees?: number}
) {
  const width = 5;
  const cellCount = width * width;
  const grid = makeGPURasterMetadata({width, height: width, cellSize: 10, rowDirection});
  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, values.length)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  };
  const center = 2 * width + 2;
  const obstacle = center + (rowDirection === 'north' ? width : -width);
  const open = 2 * width + 4;
  const missingElevation = 0;
  const elevations = new Float32Array(cellCount);
  if (options.scene !== 'flat') elevations[obstacle] = 10;
  const elevationValidity = new Uint32Array(cellCount).fill(1);
  elevationValidity[missingElevation] = 0;
  const buildings = new Uint32Array(cellCount);
  if (options.scene === 'building') buildings[obstacle] = 1;
  const packingOptions = {
    solarSource: source,
    angularRadiusDegrees: options.angularRadiusDegrees
  };
  const initial = getGPUMeanRadiantTemperatureRecipeParameterValues(
    settings[0],
    grid,
    packingOptions
  );
  try {
    const temperature = output('temperature', 'float32', cellCount);
    const validity = output('validity', 'uint32', cellCount);
    const approximation = output('approximation', 'uint32', 1);
    const temperatureParameters = input('mrt-parameters', 'float32', initial.parameters);
    const horizonParameters = input('horizon-parameters', 'float32', initial.horizonParameters);
    const solarParameters = input('solar-parameters', 'float32', initial.solar.parameters);
    const sunTable =
      initial.solar.source === 'solar-irradiance'
        ? input('sun-table', 'float32', initial.solar.sunTable)
        : undefined;
    const result = addMeanRadiantTemperatureRecipe(graph, {
      grid,
      elevation: {
        id: 'dsm',
        format: 'float32',
        storage: {kind: 'buffer', values: input('elevations', 'float32', elevations).view},
        validity: input('elevation-validity', 'uint32', elevationValidity).view
      },
      buildingMask: {
        id: 'buildings',
        format: 'uint32',
        storage: {kind: 'buffer', values: input('buildings', 'uint32', buildings).view}
      },
      obstructionModel: options.scene === 'ridge' ? 'terrain-only' : 'urban',
      directionCount: 4,
      maximumRadius: 1,
      parameters: temperatureParameters.view,
      horizonParameters: horizonParameters.view,
      solar: sunTable
        ? {source: 'solar-irradiance', parameters: solarParameters.view, sunTable: sunTable.view}
        : {
            source:
              initial.solar.source === 'terrain-cast-shadow'
                ? 'terrain-cast-shadow'
                : 'solar-shadow-mask',
            parameters: solarParameters.view
          },
      output: {
        temperature: temperature.view,
        validity: validity.view,
        status: {approximation: approximation.view}
      }
    });
    expect(result.contributors).toHaveLength(3);
    expect(result.status.stages.map(stage => stage.stage)).toEqual([
      'terrain-horizon',
      source,
      'mean-radiant-temperature'
    ]);
    expect(result.status.stages[2].status.approximation).toBe(approximation.view);
    const [horizonStage, solarStage] = result.contributors;
    expect(horizonStage).toBeInstanceOf(GPUTerrainHorizon);
    if (horizonStage instanceof GPUTerrainHorizon) {
      expect(horizonStage.parameterLayout).toBe('standard');
      expect(horizonStage.getHaloStage()).toEqual({requiredHalo: 2});
    }
    const solarClass = {
      'solar-irradiance': GPUSolarIrradiance,
      'solar-shadow-mask': GPUSolarShadowMask,
      'terrain-cast-shadow': GPUTerrainCastShadow
    };
    expect(solarStage).toBeInstanceOf(solarClass[source]);
    if (solarStage instanceof GPUTerrainCastShadow) {
      expect(solarStage.parameterLayout).toBe('standard');
      expect(() => solarStage.getHaloStage()).toThrow(/shared source placement\/reference/);
    }

    const sky = output('sky-readback', 'float32', cellCount);
    const sun = output('sun-readback', 'float32', cellCount);
    captureIntermediate(
      graph,
      'capture-sky',
      result.intermediates.irradianceSkyViewFactor,
      sky.view
    );
    captureIntermediate(graph, 'capture-sun', result.intermediates.sunVisibility, sun.view);
    const horizontalIrradiance = result.intermediates.horizontalIrradiance;
    const horizontal =
      source === 'solar-irradiance'
        ? output('horizontal-readback', 'float32', cellCount)
        : undefined;
    if (horizontal) {
      if (!horizontalIrradiance) {
        throw new Error('The irradiance route must return horizontalIrradiance');
      }
      captureIntermediate(graph, 'capture-horizontal', horizontalIrradiance, horizontal.view);
    } else {
      expect(horizontalIrradiance).toBeUndefined();
    }

    const compiled = graph.compile();
    try {
      const frames = [];
      for (const weather of settings) {
        const next = getGPUMeanRadiantTemperatureRecipeParameterValues(
          weather,
          grid,
          packingOptions
        );
        temperatureParameters.buffer.write(next.parameters);
        horizonParameters.buffer.write(next.horizonParameters);
        solarParameters.buffer.write(next.solar.parameters);
        if (sunTable && next.solar.source === 'solar-irradiance') {
          sunTable.buffer.write(next.solar.sunTable);
        }
        submitGraph(device, compiled, undefined);
        frames.push({
          sky: await readFloat32(sky.buffer),
          sun: await readFloat32(sun.buffer),
          temperature: await readFloat32(temperature.buffer),
          validity: await readUint32(validity.buffer),
          horizontal: horizontal ? await readFloat32(horizontal.buffer) : undefined
        });
        expect(await readUint32(approximation.buffer)).toEqual([1]);
      }
      return {center, open, obstacle, missingElevation, frames};
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it.each([
  ['solar-irradiance', 'south'],
  ['solar-shadow-mask', 'north'],
  ['terrain-cast-shadow', 'north']
] as const)('composes %s from a DSM with rows advancing %s', async (source, rowDirection) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weather = {
    ...BLACK_SURROUNDINGS_WEATHER,
    altitudeDegrees: 30,
    directNormalIrradiance: 700,
    diffuseHorizontalIrradiance: 100,
    wallTemperatureKelvin: 315,
    skyTemperatureKelvin: 275
  };
  const {
    center,
    open,
    obstacle,
    missingElevation,
    frames: [frame]
  } = await runTerrainScene(device, source, rowDirection, [weather], {
    scene: 'building',
    angularRadiusDegrees: 0
  });
  // A rise of 10 m across the north 10 m cell gives 45°. Three other sectors contribute
  // one each, so the projected sky view is (3 + 0.5) / 4.
  expect(frame.sky[center]).toBeCloseTo(0.875, 5);
  expect(frame.sky[open]).toBeCloseTo(1, 5);
  expect(frame.sun[center]).toBe(0);
  expect(frame.sun[open]).toBe(1);
  if (source === 'solar-irradiance') {
    expect(frame.horizontal?.[center]).toBeCloseTo(87.5, 3);
    expect(frame.horizontal?.[open]).toBeCloseTo(450, 3);
  }
  expectTemperature(
    frame.temperature[center],
    computeRadiantTemperatureOracle(weather, {skyFraction: 0.875, sunVisibility: 0}),
    source + ' shadow'
  );
  expectTemperature(
    frame.temperature[open],
    computeRadiantTemperatureOracle(weather, {skyFraction: 1, sunVisibility: 1}),
    source + ' sun'
  );
  expect(frame.validity[center]).toBe(1);
  expect(frame.validity[open]).toBe(1);
  expect(frame.validity[obstacle]).toBe(0);
  expect(frame.validity[missingElevation]).toBe(0);
  expect(frame.temperature[obstacle]).toBeNaN();
  expect(frame.temperature[missingElevation]).toBeNaN();
});

it('uses ground properties for a bare ridge when wall temperature changes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const coldWalls = {
    ...BLACK_SURROUNDINGS_WEATHER,
    wallTemperatureKelvin: 280,
    skyTemperatureKelvin: 275,
    groundTemperatureKelvin: 305
  };
  const warmWalls = {...coldWalls, wallTemperatureKelvin: 330};
  const {center, obstacle, frames} = await runTerrainScene(
    device,
    'solar-irradiance',
    'south',
    [coldWalls, warmWalls],
    {scene: 'ridge'}
  );
  const expected = computeRadiantTemperatureOracle(
    coldWalls,
    {skyFraction: 0.875, sunVisibility: 0},
    'terrain-only'
  );
  for (const frame of frames) {
    expect(frame.sky[center]).toBeCloseTo(0.875, 5);
    expect(frame.validity[center]).toBe(1);
    expect(frame.validity[obstacle]).toBe(1);
    expectTemperature(frame.temperature[center], expected, 'bare ridge');
  }
  expect(frames[1].temperature[center]).toBe(frames[0].temperature[center]);
});

it.each([
  'solar-irradiance',
  'solar-shadow-mask',
  'terrain-cast-shadow'
] as const)('keeps cardinal heating during a partially risen solar disk on the %s route', async source => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sunrise = {...BLACK_SURROUNDINGS_WEATHER, altitudeDegrees: 0, directNormalIrradiance: 600};
  const before = {...sunrise, altitudeDegrees: -0.1333};
  const after = {...sunrise, altitudeDegrees: 0.1333};
  const {center, frames} = await runTerrainScene(
    device,
    source,
    'south',
    [before, sunrise, after],
    {scene: 'flat'}
  );
  // At half the default 0.2666° disk radius from its center, the segment area differs
  // from half the disk by arcsin(1/2) + sqrt(3)/4, in units of the radius squared.
  const areaDifference = 1 / 6 + Math.sqrt(3) / (4 * Math.PI);
  const visibleFractions = [0.5 - areaDifference, 0.5, 0.5 + areaDifference];
  for (const [frameIndex, weather] of [before, sunrise, after].entries()) {
    const frame = frames[frameIndex];
    const visible = visibleFractions[frameIndex];
    const altitude = (weather.altitudeDegrees * Math.PI) / 180;
    // Due north, only the north panel receives beam. At exactly zero altitude it
    // contributes 600 × 0.5 × 0.22 = 66 W/m² and the horizontal projection is zero.
    const weighted =
      600 * visible * (0.22 * Math.cos(altitude) + 0.06 * Math.max(0, Math.sin(altitude)));
    const expected = (300 ** 4 + (0.7 * weighted) / (0.97 * 5.670374419e-8)) ** 0.25 - 273.15;
    expect(frame.sky[center]).toBeCloseTo(1, 5);
    expect(frame.sun[center]).toBeCloseTo(visible, 5);
    expect(frame.validity[center]).toBe(1);
    expectTemperature(
      frame.temperature[center],
      expected,
      `sun center ${weather.altitudeDegrees}°`
    );
  }
});
