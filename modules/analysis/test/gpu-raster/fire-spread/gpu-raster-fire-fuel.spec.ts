// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterFireSpreadParameterValues,
  GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH
} from '../../../src/raster-analysis/fire-spread/fire-spread-parameters';
import {
  getGPURasterFireFuelParameterValues,
  GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH
} from '../../../src/raster-analysis/fire-spread/fuel-to-spread-rate/fire-fuel-parameters';
import {GPURasterFireFuel} from '../../../src/raster-analysis/fire-spread/fuel-to-spread-rate/gpu-raster-fire-fuel';
import {GPURasterFireSpread} from '../../../src/raster-analysis/fire-spread/gpu-raster-fire-spread';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  calculateReferenceFireFuel,
  ONE_MILE_PER_HOUR,
  REFERENCE_FUEL_BED
} from './fire-fuel-oracle';

// Convert the imperial oracle fixture to the adapter's SI port units at the test boundary.
const KILOGRAMS_PER_SQUARE_METER = 0.45359237 / (0.3048 * 0.3048);
const OPTIMUM_LOAD = REFERENCE_FUEL_BED.loadPoundsPerSquareFoot * KILOGRAMS_PER_SQUARE_METER;
const SETTINGS = {
  fuelBedDepthMeters: REFERENCE_FUEL_BED.depthFeet * 0.3048,
  surfaceAreaToVolumePerMeter: REFERENCE_FUEL_BED.surfaceAreaPerFoot / 0.3048,
  moistureOfExtinction: REFERENCE_FUEL_BED.extinctionMoisture
};

type FuelInputs = {
  load: Float32Array;
  moisture: Float32Array;
  wind: Float32Array;
  slope: Float32Array;
  loadValidity?: Uint32Array;
  moistureValidity?: Uint32Array;
  mask?: Uint32Array;
};

function createFixture(
  device: Device,
  grid: GPURasterMetadata,
  data: FuelInputs,
  settings = SETTINGS
) {
  const graph = new GPUCommandGraph(device);
  const cellCount = grid.width * grid.height;
  const owned: {destroy(): void}[] = [];
  function retain<Resource extends {destroy(): void}>(resource: Resource): Resource {
    owned.push(resource);
    return resource;
  }
  function destroy(): void {
    for (const resource of owned.splice(0).reverse()) resource.destroy();
  }
  function input<Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = retain(createInputBuffer(device, values));
    return importGraphBuffer(
      graph,
      name,
      buffer,
      format,
      values.length / (format === 'float32x2' ? 2 : 1)
    );
  }
  function output<Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length = cellCount
  ) {
    const buffer = retain(createOutputBuffer(device, length * (format === 'float32x2' ? 2 : 1)));
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }

  try {
    const parameters = retain(
      new GPUParameterBuffer(device, {
        id: 'fuel-parameters',
        format: 'float32',
        length: GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH,
        values: getGPURasterFireFuelParameterValues(settings)
      })
    );
    const fuelLoad = makeGPURasterBand(input('load', 'float32', data.load), grid, {
      id: 'fuel-load',
      validity: data.loadValidity && input('load-validity', 'uint32', data.loadValidity)
    });
    const fuelMoisture = makeGPURasterBand(input('moisture', 'float32', data.moisture), grid, {
      id: 'fuel-moisture',
      validity: data.moistureValidity && input('moisture-validity', 'uint32', data.moistureValidity)
    });
    const headRate = output('fuel-rate', 'float32');
    const lengthToBreadth = output('fuel-ratio', 'float32');
    const headDirectionRadians = output('fuel-angle', 'float32');
    const validity = output('fuel-validity', 'uint32');
    const approximation = output('fuel-approximation', 'uint32', 1);
    graph.add(
      new GPURasterFireFuel({
        grid,
        fuelLoad,
        fuelMoisture,
        windVelocity: input('wind', 'float32x2', data.wind),
        slopeGradient: input('slope', 'float32x2', data.slope),
        mask: data.mask && input('mask', 'uint32', data.mask),
        parameters: parameters.importToGraph(graph),
        output: {
          headRate: headRate.view,
          lengthToBreadth: lengthToBreadth.view,
          headDirectionRadians: headDirectionRadians.view,
          validity: validity.view,
          status: {approximation: approximation.view}
        }
      })
    );
    return {
      graph,
      parameters,
      headRate,
      lengthToBreadth,
      headDirectionRadians,
      validity,
      approximation,
      input,
      output,
      retain,
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

it('compares GPU fuel rates and directions with an independent imperial reference and rewrites replay outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 4, height: 4});
  const load = new Float32Array(16).fill(OPTIMUM_LOAD);
  load[5] = 0.004 * KILOGRAMS_PER_SQUARE_METER;
  load[8] = 0;
  load[12] = NaN;
  const moisture = new Float32Array(16);
  moisture[6] = 0.125;
  moisture[7] = 0.25;
  moisture[15] = 1.2;
  const mask = new Uint32Array(16).fill(3);
  mask[9] = 0;
  const loadValidity = new Uint32Array(16).fill(1);
  loadValidity[10] = 0;
  const moistureValidity = new Uint32Array(16).fill(1);
  moistureValidity[11] = 0;
  const wind = new Float32Array(32);
  wind.set([0, ONE_MILE_PER_HOUR, -0, -ONE_MILE_PER_HOUR, ONE_MILE_PER_HOUR, 0], 2);
  wind.set([20, 0], 10);
  wind.set([16, 16], 26);
  const slope = new Float32Array(32);
  slope.set([0, 0.25, -0.25, 0], 6);
  slope.set([0, -Infinity], 28);

  const fixture = createFixture(device, grid, {
    load,
    moisture,
    wind,
    slope,
    mask,
    loadValidity,
    moistureValidity
  });
  try {
    const compiled = fixture.retain(fixture.graph.compile());
    submitGraph(device, compiled, undefined);
    const [rates, ratios, directions, validity, status] = await Promise.all([
      readFloat32(fixture.headRate.buffer),
      readFloat32(fixture.lengthToBreadth.buffer),
      readFloat32(fixture.headDirectionRadians.buffer),
      readUint32(fixture.validity.buffer),
      readUint32(fixture.approximation.buffer)
    ]);
    const expected = [
      calculateReferenceFireFuel(),
      calculateReferenceFireFuel({windFeetPerMinute: [0, 88]}),
      calculateReferenceFireFuel({windFeetPerMinute: [0, -88]}),
      calculateReferenceFireFuel({windFeetPerMinute: [88, 0], slopeGradient: [0, 0.25]}),
      calculateReferenceFireFuel({slopeGradient: [-0.25, 0]}),
      calculateReferenceFireFuel({
        loadPoundsPerSquareFoot: 0.004,
        windFeetPerMinute: [20 / 0.00508, 0]
      }),
      calculateReferenceFireFuel({moisture: 0.125}),
      calculateReferenceFireFuel({moisture: 0.25}),
      calculateReferenceFireFuel({loadPoundsPerSquareFoot: 0})
    ];
    for (const [index, row] of expected.entries()) {
      const angle = directions[index];
      expect(Number.isFinite(rates[index])).toBe(true);
      expect(Math.abs(rates[index] - row.headRate)).toBeLessThanOrEqual(2e-5 * row.headRate + 1e-8);
      expect(ratios[index]).toBeCloseTo(row.lengthToBreadth, 4);
      expect(Math.abs(angle)).toBeLessThanOrEqual(Math.fround(Math.PI));
      expect(Math.sin(angle)).toBeCloseTo(Math.sin(row.headDirectionRadians), 5);
      expect(Math.cos(angle)).toBeCloseTo(Math.cos(row.headDirectionRadians), 5);
    }
    expect(rates[1]).toBe(rates[2]);
    expect(ratios[1]).toBe(ratios[2]);
    expect(validity).toEqual([...new Array<number>(9).fill(1), ...new Array<number>(7).fill(0)]);
    expect(rates.slice(7)).toEqual(new Array<number>(9).fill(0));
    expect(ratios.slice(7)).toEqual(new Array<number>(9).fill(1));
    expect(directions.slice(7)).toEqual(new Array<number>(9).fill(0));
    expect(status).toEqual([1]);

    // A raw replay parameter can bypass the packer. Every row must lose its previous result.
    fixture.parameters.write(new Float32Array([0]), 0);
    fixture.approximation.buffer.write(new Uint32Array([0]));
    submitGraph(device, compiled, undefined);
    const [invalidRates, invalidRatios, invalidDirections, invalidValidity, replayStatus] =
      await Promise.all([
        readUint32(fixture.headRate.buffer),
        readFloat32(fixture.lengthToBreadth.buffer),
        readUint32(fixture.headDirectionRadians.buffer),
        readUint32(fixture.validity.buffer),
        readUint32(fixture.approximation.buffer)
      ]);
    expect(invalidRates).toEqual(new Array<number>(16).fill(0));
    expect(invalidRatios).toEqual(new Array<number>(16).fill(1));
    expect(invalidDirections).toEqual(new Array<number>(16).fill(0));
    expect(invalidValidity).toEqual(new Array<number>(16).fill(0));
    expect(replayStatus).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('uses each replayed bed parameter and resolves the rate one float32 step below extinction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 2, height: 1});
  const extinction = 0.1875;
  const adjacentMoisture = extinction - 2 ** -26;
  const moisture = new Float32Array([0, adjacentMoisture]);
  const load = new Float32Array(2).fill(OPTIMUM_LOAD);
  const fixture = createFixture(device, grid, {
    load,
    moisture,
    wind: new Float32Array([0, ONE_MILE_PER_HOUR, 0, 0]),
    slope: new Float32Array(4)
  });
  const replaySettings = [
    SETTINGS,
    {...SETTINGS, fuelBedDepthMeters: 0.5},
    {...SETTINGS, surfaceAreaToVolumePerMeter: 2000},
    {...SETTINGS, moistureOfExtinction: extinction}
  ];
  try {
    const compiled = fixture.retain(fixture.graph.compile());
    for (const settings of replaySettings) {
      const values = getGPURasterFireFuelParameterValues(settings);
      fixture.parameters.write(values);
      submitGraph(device, compiled, undefined);
      const [rates, validity] = await Promise.all([
        readFloat32(fixture.headRate.buffer),
        readUint32(fixture.validity.buffer)
      ]);
      expect(validity).toEqual([1, 1]);
      for (const [index, waterFraction] of moisture.entries()) {
        const expected = calculateReferenceFireFuel(
          {
            loadPoundsPerSquareFoot: load[index] / KILOGRAMS_PER_SQUARE_METER,
            moisture: waterFraction,
            windFeetPerMinute: index === 0 ? [0, 88] : [0, 0]
          },
          {
            depthFeet: values[0] / 0.3048,
            surfaceAreaPerFoot: values[1] * 0.3048,
            extinctionMoisture: values[2]
          }
        ).headRate;
        expect(expected).toBeGreaterThan(0);
        expect(Number.isFinite(rates[index])).toBe(true);
        // The adjacent-float rate is near zero. An absolute tolerance could accept zero or the
        // 25% loss caused by rounding the moisture quotient before subtraction.
        expect(
          Math.abs(rates[index] / expected - 1),
          JSON.stringify({settings, index})
        ).toBeLessThan(2e-4);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('enforces wind and slope axis limits and reports winds below the float32 norm floor as invalid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const fixture = createFixture(
    device,
    grid,
    {
      load: new Float32Array(6).fill(3),
      moisture: new Float32Array(6),
      wind: new Float32Array([20, 0, 20, 2 ** -10, 0, 0, 0, 0, 0, 1e-24, 0, 2 ** -63]),
      slope: new Float32Array([0, 0, 0, 0, 1, 0, 1, 2 ** -14, 0, 0, 0, 0])
    },
    {...SETTINGS, fuelBedDepthMeters: 0.1, surfaceAreaToVolumePerMeter: 100}
  );
  try {
    const compiled = fixture.retain(fixture.graph.compile());
    submitGraph(device, compiled, undefined);
    const [validity, rates, ratios, directions] = await Promise.all([
      readUint32(fixture.validity.buffer),
      readFloat32(fixture.headRate.buffer),
      readFloat32(fixture.lengthToBreadth.buffer),
      readFloat32(fixture.headDirectionRadians.buffer)
    ]);
    expect(validity).toEqual([1, 0, 1, 0, 0, 1]);
    for (const index of [1, 3, 4]) {
      expect([rates[index], ratios[index], directions[index]]).toEqual([0, 1, 0]);
    }
    expect(directions[5]).toBeCloseTo(Math.PI / 2, 5);
  } finally {
    fixture.destroy();
  }
});

it('feeds a fire solve alongside direct fields whose input and arrival words stay exact', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 4, height: 1});
  const fixture = createFixture(device, grid, {
    load: new Float32Array([OPTIMUM_LOAD, OPTIMUM_LOAD, 0, OPTIMUM_LOAD]),
    moisture: new Float32Array(4),
    wind: new Float32Array([
      0,
      ONE_MILE_PER_HOUR,
      0,
      ONE_MILE_PER_HOUR,
      0,
      0,
      0,
      ONE_MILE_PER_HOUR
    ]),
    slope: new Float32Array(8)
  });
  try {
    const {graph, input, output, retain} = fixture;
    const parameters = retain(
      new GPUParameterBuffer(device, {
        id: 'spread-parameters',
        format: 'float32',
        length: GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
        values: getGPURasterFireSpreadParameterValues({}, grid)
      })
    ).importToGraph(graph);
    const ignitionMask = input('ignitions', 'uint32', new Uint32Array([1, 0, 0, 0]));
    const directRates = output('direct-rates', 'float32');
    const directRatios = output('direct-ratios', 'float32');
    const directAngles = output('direct-angles', 'float32');
    const directValidity = output('direct-validity', 'uint32');
    directRates.buffer.write(new Float32Array([2, 2, 4, 16]));
    directRatios.buffer.write(new Float32Array([2, 3, 4, 1.25]));
    directAngles.buffer.write(new Float32Array([0, -0, 0, Math.PI]));
    directValidity.buffer.write(new Uint32Array([1, 7, 1, 1]));

    function addSpread(
      id: string,
      rate: typeof directRates.view,
      validity: typeof directValidity.view,
      ratios: typeof directRatios.view,
      angles: typeof directAngles.view
    ) {
      const arrivalTime = output(`${id}-arrivals`, 'float32');
      graph.add(
        new GPURasterFireSpread({
          id,
          grid,
          parameters,
          ignitionMask,
          headRate: makeGPURasterBand(rate, grid, {id: `${id}-rate`, validity}),
          lengthToBreadth: ratios,
          headDirectionRadians: angles,
          stencil: 8,
          maximumIterations: 6,
          output: {
            arrivalTime: arrivalTime.view,
            spreadDirection: output(`${id}-direction`, 'float32x2').view,
            status: {
              converged: output(`${id}-converged`, 'uint32', 1).view,
              iterationCount: output(`${id}-iterations`, 'uint32', 1).view,
              iterationLimitReached: output(`${id}-limited`, 'uint32', 1).view
            }
          }
        })
      );
      return arrivalTime.buffer;
    }

    const adaptedArrival = addSpread(
      'adapted',
      fixture.headRate.view,
      fixture.validity.view,
      fixture.lengthToBreadth.view,
      fixture.headDirectionRadians.view
    );
    const directArrival = addSpread(
      'direct',
      directRates.view,
      directValidity.view,
      directRatios.view,
      directAngles.view
    );
    const compiled = retain(graph.compile());
    submitGraph(device, compiled, undefined);
    const adapted = await readFloat32(adaptedArrival);
    const crosswind = calculateReferenceFireFuel({windFeetPerMinute: [0, 88]});
    const eccentricity = Math.sqrt(1 - 1 / crosswind.lengthToBreadth ** 2);
    const expectedSeconds = 1 / (crosswind.headRate * (1 - eccentricity));
    expect(adapted[0]).toBe(0);
    expect(Math.abs(adapted[1] - expectedSeconds)).toBeLessThan(3e-5 * expectedSeconds);
    expect(adapted.slice(2)).toEqual([Infinity, Infinity]);

    // Pre-adapter rear-focus stencil. The last half-cell is a backing edge with ratio 5/4,
    // eccentricity 3/5, and backing speed 16 × (1 - 3/5) / (1 + 3/5) = 4 m/s.
    // The last edge adds 1/8 + 1/8 s to 7/8 s. A circle or zero heading would publish 33/32 s.
    expect(await readUint32(directArrival)).toEqual([0, 0x3f000000, 0x3f600000, 0x3f900000]);
    expect(await readUint32(directRates.buffer)).toEqual([
      0x40000000, 0x40000000, 0x40800000, 0x41800000
    ]);
    expect(await readUint32(directRatios.buffer)).toEqual([
      0x40000000, 0x40400000, 0x40800000, 0x3fa00000
    ]);
    expect(await readUint32(directAngles.buffer)).toEqual([0, 0x80000000, 0, 0x40490fdb]);
    expect(await readUint32(directValidity.buffer)).toEqual([1, 7, 1, 1]);
  } finally {
    fixture.destroy();
  }
});
