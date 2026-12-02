// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterInfiltration} from '../../../src/gpu-terrain/infiltration/gpu-raster-infiltration';
import {
  getGPURasterInfiltrationParameterValues,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
  type GPURasterInfiltrationSettings
} from '../../../src/gpu-terrain/infiltration/raster-infiltration-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CURVE_NUMBER_TABLE,
  DRY_EVENT,
  DRY_LOW_CONDUCTIVITY_INFILTRATION,
  GREEN_AMPT_SOIL,
  IMMEDIATE_PONDING_EXCESS_RATE,
  METERS_PER_INCH,
  NEAR_PONDING_EXCESS_RATE,
  stepInfiltrationOnCPU,
  SUBNORMAL_CONDUCTIVITY_TIME_INFILTRATED_FRACTION
} from './infiltration-oracle';

type BandValues = {values: readonly number[]; validity?: readonly number[]};
type ModelBands =
  | {
      method: 'green-ampt';
      conductivity?: BandValues;
      suction?: BandValues;
      deficit?: BandValues;
    }
  | {method: 'scs-curve-number'; curveNumber?: BandValues};

function createSimulation(
  device: Device,
  width: number,
  height: number,
  bands: ModelBands,
  maximumIterations?: number,
  rainfallCalibration?: {scale: number; offset: number; noDataValue: number}
) {
  const graph = new GPUCommandGraph(device, {id: 'infiltration-test'});
  const grid = {
    width,
    height,
    affine: [30, 1, 400, 0, -25, 700],
    pixelInterpretation: 'area'
  } as const;
  const cellCount = width * height;
  const buffers: Buffer[] = [];
  const createField = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const wordCount = format === 'float32x4' ? 4 * length : length;
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      write: (values: readonly number[]) => {
        buffer.write(format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values));
      },
      read: () =>
        format === 'uint32' ? readUint32(buffer, wordCount) : readFloat32(buffer, wordCount)
    };
  };
  const createBand = (name: string, input: BandValues | undefined) => {
    if (!input) return undefined;
    const values = createField(name, 'float32', cellCount);
    values.write(input.values);
    const validity = input.validity
      ? createField(`${name}-validity`, 'uint32', cellCount)
      : undefined;
    if (input.validity) validity?.write(input.validity);
    return {
      id: name,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: values.view},
      validity: validity?.view
    };
  };
  const rain = rainfallCalibration
    ? {format: 'uint32' as const, field: createField('rainfall', 'uint32', cellCount)}
    : {format: 'float32' as const, field: createField('rainfall', 'float32', cellCount)};
  const mask = createField('mask', 'uint32', cellCount);
  const eventDepths = createField('event-depths', 'float32x4', cellCount);
  const infiltrationRate = createField('infiltration-rate', 'float32', cellCount);
  const cumulativeInfiltration = createField('cumulative-infiltration', 'float32', cellCount);
  const rainfallExcessRate = createField('rainfall-excess-rate', 'float32', cellCount);
  const validity = createField('validity', 'uint32', cellCount);
  const iterationCount = createField('iteration-count', 'uint32', 1);
  const converged = createField('converged', 'uint32', 1);
  const iterationLimitReached = createField('iteration-limit-reached', 'uint32', 1);
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
    values: getGPURasterInfiltrationParameterValues({timeStep: 1})
  });
  const inputRaster = new GPURaster({
    metadata: grid,
    bands: [
      rain.format === 'uint32'
        ? {
            ...rainfallCalibration,
            id: 'rainfall',
            format: rain.format,
            storage: {kind: 'buffer', values: rain.field.view},
            validity: mask.view
          }
        : {
            id: 'rainfall',
            format: rain.format,
            storage: {kind: 'buffer', values: rain.field.view},
            validity: mask.view
          }
    ]
  });
  const producer = new GPURasterInfiltration({
    grid,
    rainfall: inputRaster.getBand('rainfall'),
    parameters: parameters.importToGraph(graph),
    maximumIterations,
    state: {eventDepths: eventDepths.view},
    model:
      bands.method === 'green-ampt'
        ? {
            method: 'green-ampt',
            hydraulicConductivity: createBand('conductivity', bands.conductivity),
            wettingFrontSuctionHead: createBand('suction', bands.suction),
            moistureDeficit: createBand('deficit', bands.deficit)
          }
        : {method: 'scs-curve-number', curveNumber: createBand('curve-number', bands.curveNumber)},
    output: {
      infiltrationRate: infiltrationRate.view,
      cumulativeInfiltration: cumulativeInfiltration.view,
      rainfallExcessRate: rainfallExcessRate.view,
      validity: validity.view,
      status: {
        iterationCount: iterationCount.view,
        converged: converged.view,
        iterationLimitReached: iterationLimitReached.view
      }
    }
  });
  const defaults = new Array<number>(cellCount).fill(1);
  eventDepths.write(new Array<number>(4 * cellCount).fill(0));
  graph.add(producer);
  const compiled = graph.compile();
  return {
    raster: producer.raster,
    writeState: eventDepths.write,
    async run(
      rainfall: readonly number[],
      settings: GPURasterInfiltrationSettings | Float32Array<ArrayBuffer>,
      rainfallValidity = defaults
    ) {
      rain.field.write(rainfall);
      mask.write(rainfallValidity);
      parameters.write(
        settings instanceof Float32Array
          ? settings
          : getGPURasterInfiltrationParameterValues(settings)
      );
      submitGraph(device, compiled, undefined);
      const [stateValues, infiltration, cumulative, excess, valid, counts, convergence, limit] =
        await Promise.all([
          eventDepths.read(),
          infiltrationRate.read(),
          cumulativeInfiltration.read(),
          rainfallExcessRate.read(),
          validity.read(),
          iterationCount.read(),
          converged.read(),
          iterationLimitReached.read()
        ]);
      return {
        stateValues,
        infiltration,
        cumulative,
        excess,
        valid,
        iterationCount: counts[0],
        converged: convergence[0],
        iterationLimitReached: limit[0]
      };
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function compareFinite(actual: number, expected: number, absoluteTolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(absoluteTolerance);
}

it('splits a Green-Ampt step at ponding and matches the Newton state over variable replay intervals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const conductivity = [2e-6, 2e-5, 0, 2e-6, 2e-6, 2e-6].map(Math.fround);
  const deficit = [0.25, 0.25, 0.25, 0, 0.25, 0.25];
  const simulation = createSimulation(device, 3, 2, {
    method: 'green-ampt',
    conductivity: {values: conductivity},
    deficit: {values: deficit, validity: [1, 1, 1, 1, 1, 0]}
  });
  try {
    expect(simulation.raster.metadata.affine).toEqual([30, 1, 400, 0, -25, 700]);
    const wet = Math.fround(1.2e-5);
    const suction = Math.fround(0.12);
    const references = Array.from({length: 6}, () => DRY_EVENT);
    for (const [timeStep, rainRate, mask] of [
      [200, wet, [1, 1, 1, 1, 0, 1]],
      [400, wet, [1, 1, 1, 1, 0, 1]],
      [1500, wet, [1, 1, 1, 1, 1, 1]],
      [60, 0, [1, 1, 1, 1, 1, 1]],
      [400, Math.fround(1e-6), [1, 1, 1, 1, 1, 1]],
      [3000, wet, [1, 1, 1, 1, 1, 1]]
    ] as const) {
      const result = await simulation.run(
        new Array<number>(6).fill(rainRate),
        {
          timeStep,
          wettingFrontSuctionHead: suction,
          hydraulicConductivity: 0.01,
          moistureDeficit: 1
        },
        [...mask]
      );
      expect([...result.valid]).toEqual([1, 1, 1, 1, mask[4], 0]);
      expect(result.converged).toBe(1);
      expect(result.iterationLimitReached).toBe(0);
      if (timeStep === 400 && rainRate === wet) expect(result.iterationCount).toBeGreaterThan(0);
      if (rainRate <= 1e-6 || timeStep === 200) expect(result.iterationCount).toBe(0);
      for (const [cell, previous] of references.entries()) {
        const start = 4 * cell;
        if (!result.valid[cell]) {
          expect(result.infiltration[cell]).toBeNaN();
          expect(result.cumulative[cell]).toBeNaN();
          expect(result.excess[cell]).toBeNaN();
          expect([...result.stateValues.slice(start, start + 4)]).toEqual([0, 0, 0, 0]);
          continue;
        }
        const expected = stepInfiltrationOnCPU(
          previous,
          {
            method: 'green-ampt',
            hydraulicConductivity: conductivity[cell],
            wettingFrontSuctionHead: suction,
            moistureDeficit: deficit[cell]
          },
          rainRate,
          timeStep
        );
        references[cell] = expected;
        compareFinite(result.infiltration[cell], expected.infiltrationRate, 5e-11);
        compareFinite(result.cumulative[cell], expected.infiltration, 8e-8);
        compareFinite(result.excess[cell], expected.rainfallExcessRate, 5e-11);
        compareFinite(result.infiltration[cell] + result.excess[cell], rainRate, 5e-12);
        compareFinite(
          result.stateValues[start] + result.stateValues[start + 1],
          expected.rainfall,
          1e-8
        );
      }
    }
  } finally {
    simulation.destroy();
  }
});

it('matches SCS event table depths, threshold crossing, impervious cells and explicit abstraction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const numbers = [...CURVE_NUMBER_TABLE.map(row => row.curveNumber), 100];
  const simulation = createSimulation(device, 3, 2, {
    method: 'scs-curve-number',
    curveNumber: {values: numbers}
  });
  try {
    const totalRain = [...CURVE_NUMBER_TABLE.map(row => row.rainfallInches), 2];
    const totals = totalRain.map(() => 0);
    const reference = totalRain.map(() => DRY_EVENT);
    for (const [fraction, timeStep] of [
      [0.1, 30],
      [0.2, 120],
      [0.7, 60]
    ]) {
      const rates = totalRain.map(value =>
        Math.fround((value * METERS_PER_INCH * fraction) / timeStep)
      );
      const result = await simulation.run(rates, {timeStep, curveNumber: 40});
      expect([...result.valid]).toEqual([1, 1, 1, 1, 1, 1]);
      expect(result.iterationCount).toBe(0);
      expect(result.iterationLimitReached).toBe(0);
      expect(result.converged).toBe(1);
      for (const [cell, curveNumber] of numbers.entries()) {
        const expected = stepInfiltrationOnCPU(
          reference[cell],
          {method: 'scs-curve-number', curveNumber},
          rates[cell],
          timeStep
        );
        reference[cell] = expected;
        totals[cell] += result.excess[cell] * timeStep;
        compareFinite(result.infiltration[cell], expected.infiltrationRate, 6e-10);
        compareFinite(result.cumulative[cell], expected.infiltration, 4e-8);
        compareFinite(result.excess[cell], expected.rainfallExcessRate, 6e-10);
        compareFinite(result.excess[cell] + result.infiltration[cell], rates[cell], 6e-10);
      }
    }
    for (const [cell, {excessInches}] of CURVE_NUMBER_TABLE.entries()) {
      compareFinite(totals[cell] / METERS_PER_INCH, excessInches, 0.005);
    }
    compareFinite(totals[5], 2 * METERS_PER_INCH, 4e-8);

    simulation.writeState(new Array<number>(24).fill(0));
    const rate = Math.fround(0.01 / 60);
    const result = await simulation.run(new Array<number>(6).fill(rate), {
      timeStep: 60,
      initialAbstractionRatio: 0
    });
    const expected = stepInfiltrationOnCPU(
      DRY_EVENT,
      {method: 'scs-curve-number', curveNumber: 75, initialAbstractionRatio: 0},
      rate,
      60
    );
    expect(result.excess[1]).toBeGreaterThan(0);
    compareFinite(result.excess[1], expected.rainfallExcessRate, 6e-10);
  } finally {
    simulation.destroy();
  }
});

it('accumulates sub-ulp events and gives nonzero excess even when float32 event totals coincide', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 1, 1, {method: 'scs-curve-number'});
  try {
    const rate = Math.fround(0.001 / 3600);
    expect(Math.fround(16 + rate)).toBe(16);
    const model = {method: 'scs-curve-number', curveNumber: 75} as const;
    simulation.writeState([16, 0, 0.1, 0]);
    let reference = {rainfall: 16, infiltration: Math.fround(0.1)};
    for (let iteration = 0; iteration < 5; iteration++) {
      const result = await simulation.run([rate], {timeStep: 1, curveNumber: 75});
      const expected = stepInfiltrationOnCPU(reference, model, rate, 1);
      reference = expected;
      expect(result.valid[0]).toBe(1);
      compareFinite(result.excess[0], expected.rainfallExcessRate, 1e-13);
      compareFinite(result.infiltration[0], expected.infiltrationRate, 1e-13);
      compareFinite(result.stateValues[0] + result.stateValues[1], expected.rainfall, 2e-13);
      expect(result.stateValues[1]).not.toBe(0);
      if (iteration === 0) expect(result.stateValues[0]).toBe(16);
      if (iteration === 4) expect(result.stateValues[0]).toBeGreaterThan(16);
    }
  } finally {
    simulation.destroy();
  }
});

it('publishes bounded output at a zero iteration cap and rewrites status and validity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 2, 1, {method: 'green-ampt'}, 0);
  try {
    const wet = Math.fround(1.2e-5);
    const settings = {timeStep: 600, ...GREEN_AMPT_SOIL};
    const result = await simulation.run([wet, -1], settings);
    expect([...result.valid]).toEqual([1, 0]);
    expect(result.iterationCount).toBe(0);
    expect(result.converged).toBe(0);
    expect(result.iterationLimitReached).toBe(1);
    compareFinite(result.cumulative[0], 0.0067, 3e-8);
    compareFinite(result.infiltration[0] + result.excess[0], wet, 5e-12);
    expect(result.cumulative[1]).toBeNaN();

    const invalidParameters = getGPURasterInfiltrationParameterValues(settings);
    invalidParameters[0] = NaN;
    const invalid = await simulation.run([wet, wet], invalidParameters);
    expect([...invalid.valid]).toEqual([0, 0]);
    expect([...invalid.stateValues]).toEqual([...result.stateValues]);
    expect(invalid.excess[0]).toBeNaN();
    expect(invalid.iterationLimitReached).toBe(0);

    const dry = await simulation.run([0, 0], settings);
    expect([...dry.valid]).toEqual([1, 1]);
    expect([...dry.excess]).toEqual([0, 0]);
    expect([...dry.stateValues]).toEqual([...result.stateValues]);
    expect(dry.iterationCount).toBe(0);
    expect(dry.converged).toBe(1);
    expect(dry.iterationLimitReached).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('resolves calibrated rainfall and a finite raw nodata sentinel through the raster accessor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 2, 1, {method: 'scs-curve-number'}, undefined, {
    scale: 0.0001,
    offset: 0.001,
    noDataValue: 65535
  });
  try {
    const result = await simulation.run([4, 65535], {timeStep: 8, curveNumber: 100});
    expect(result.valid).toEqual([1, 0]);
    compareFinite(result.excess[0], 0.0014, 3e-10);
    expect(result.infiltration[0]).toBe(0);
    expect(result.excess[1]).toBeNaN();
    expect(result.stateValues.slice(4)).toEqual([0, 0, 0, 0]);
  } finally {
    simulation.destroy();
  }
});

it('evaluates tiny ponding excess at its own scale and resolves very low conductivity from dry soil', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 2, 1, {method: 'green-ampt'});
  try {
    simulation.writeState([0.25, 0, 0.25, 0, 0, 0, 0, 0]);
    const nearPonding = await simulation.run([2 ** -25, 0], {
      timeStep: 1,
      hydraulicConductivity: 2 ** -26,
      wettingFrontSuctionHead: 0.25,
      moistureDeficit: 1
    });
    expect(nearPonding.valid).toEqual([1, 1]);
    expect(nearPonding.converged).toBe(1);
    compareFinite(nearPonding.excess[0] / NEAR_PONDING_EXCESS_RATE, 1, 2e-5);

    simulation.writeState([0.25, 0, 0.25, 0, 0, 0, 0, 0]);
    const immediatePonding = await simulation.run([2 ** -43, 0], {
      timeStep: 2 ** -19,
      hydraulicConductivity: 2 ** -44,
      wettingFrontSuctionHead: 0.25,
      moistureDeficit: 1
    });
    expect(immediatePonding.valid).toEqual([1, 1]);
    expect(immediatePonding.converged).toBe(1);
    compareFinite(immediatePonding.excess[0] / IMMEDIATE_PONDING_EXCESS_RATE, 1, 2e-5);

    const dry = await simulation.run([0, 2 ** -21], {
      timeStep: 2 ** -19,
      hydraulicConductivity: 2 ** -71,
      wettingFrontSuctionHead: 1,
      moistureDeficit: 1
    });
    expect(dry.valid).toEqual([1, 1]);
    expect(dry.converged).toBe(1);
    compareFinite(dry.cumulative[1] / DRY_LOW_CONDUCTIVITY_INFILTRATION, 1, 2e-5);
    compareFinite(dry.excess[1] / 2 ** -21, 1 - DRY_LOW_CONDUCTIVITY_INFILTRATION / 2 ** -40, 2e-6);

    // Start a new dry event for the reference below. The preceding steps left cell zero ponded.
    simulation.writeState([0, 0, 0, 0, 0, 0, 0, 0]);
    const rainRate = 2 ** -52;
    const tinyConductivity = await simulation.run([rainRate, 0], {
      timeStep: 2 ** -19,
      hydraulicConductivity: 2 ** -126,
      wettingFrontSuctionHead: 1,
      moistureDeficit: 1
    });
    expect(tinyConductivity.valid).toEqual([1, 1]);
    expect(tinyConductivity.converged).toBe(1);
    expect(tinyConductivity.iterationCount).toBeGreaterThan(0);
    const expected = SUBNORMAL_CONDUCTIVITY_TIME_INFILTRATED_FRACTION;
    compareFinite(tinyConductivity.infiltration[0] / rainRate / expected, 1, 2e-5);
    compareFinite(tinyConductivity.excess[0] / rainRate / (1 - expected), 1, 2e-5);
  } finally {
    simulation.destroy();
  }
});

it('preserves both state remainders as supply-limited rainfall crosses a float32 ulp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 1, 1, {method: 'green-ampt'});
  try {
    const rainRate = Math.fround(0.001 / 3600);
    simulation.writeState([16, 0, 16, 0]);
    for (let iteration = 1; iteration <= 5; iteration++) {
      const result = await simulation.run([rainRate], {timeStep: 1, ...GREEN_AMPT_SOIL});
      expect(result.valid).toEqual([1]);
      expect(result.excess).toEqual([0]);
      const [rainHigh, rainLow, infiltrationHigh, infiltrationLow] = result.stateValues;
      expect(infiltrationHigh).toBe(rainHigh);
      expect(infiltrationLow).toBe(rainLow);
      expect(infiltrationLow).not.toBe(0);
      compareFinite(infiltrationHigh + infiltrationLow, 16 + iteration * rainRate, 2e-13);
      if (iteration === 1) expect(infiltrationHigh).toBe(16);
      if (iteration === 5) expect(infiltrationHigh).toBeGreaterThan(16);
    }
  } finally {
    simulation.destroy();
  }
});

it('replays normal quarter-ulp rainfall increments below the rounding helper cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 1, 1, {method: 'green-ampt'});
  try {
    const initial = 2 ** -80;
    const increment = 2 ** -105;
    simulation.writeState([initial, 0, initial, 0]);
    for (let step = 1; step <= 4; step++) {
      const result = await simulation.run([increment], {timeStep: 1, ...GREEN_AMPT_SOIL});
      expect(result.valid).toEqual([1]);
      expect(result.excess).toEqual([0]);
      const total = initial + step * increment;
      const [rainHigh, rainLow, infiltrationHigh, infiltrationLow] = result.stateValues;
      expect(rainHigh + rainLow).toBe(total);
      expect(infiltrationHigh + infiltrationLow).toBe(total);
      expect(Math.abs(rainLow)).toBeLessThanOrEqual(2 * increment);
      expect(Math.abs(infiltrationLow)).toBeLessThanOrEqual(2 * increment);
      if (step === 4) {
        expect(rainHigh).toBe(total);
        expect(infiltrationHigh).toBe(total);
        expect(Math.abs(rainLow)).toBe(0);
        expect(Math.abs(infiltrationLow)).toBe(0);
      }
    }
  } finally {
    simulation.destroy();
  }
});

it('reduces the positive iteration count and exhaustion flag from the final workgroup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cellCount = 257;
  const simulation = createSimulation(device, cellCount, 1, {method: 'green-ampt'}, 1);
  try {
    const rain = new Array<number>(cellCount).fill(0);
    rain[cellCount - 1] = Math.fround(1.2e-5);
    const settings = {timeStep: 2100, ...GREEN_AMPT_SOIL};
    const limited = await simulation.run(rain, settings);
    expect(limited.valid).toEqual(new Array(cellCount).fill(1));
    expect([limited.iterationCount, limited.converged, limited.iterationLimitReached]).toEqual([
      1, 0, 1
    ]);
    expect(limited.excess[cellCount - 1]).toBeGreaterThan(0);

    const invalidSettings = getGPURasterInfiltrationParameterValues(settings);
    invalidSettings[0] = NaN;
    const invalid = await simulation.run(rain, invalidSettings);
    expect(invalid.valid).toEqual(new Array(cellCount).fill(0));
    expect([invalid.iterationCount, invalid.converged, invalid.iterationLimitReached]).toEqual([
      0, 1, 0
    ]);
    expect(invalid.stateValues).toEqual(limited.stateValues);
  } finally {
    simulation.destroy();
  }
});

it('preserves normal conductivity when dividing it by the rainfall rate would be subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, 2, 1, {
    method: 'green-ampt',
    suction: {values: [0, 1]}
  });
  try {
    simulation.writeState([0, 0, 0, 0, 1, 0, 1, 0]);
    const conductivity = 2 ** -125;
    const result = await simulation.run([64, 64], {
      timeStep: 1,
      hydraulicConductivity: conductivity,
      moistureDeficit: 1
    });
    expect(result.valid).toEqual([1, 1]);
    expect(result.converged).toBe(1);
    expect(result.infiltration[0]).toBe(conductivity);
    // In the ponded cell F = H = 1; F stays at 1 to float32 precision over this interval.
    compareFinite(result.infiltration[1] / conductivity, 2, 2e-6);
  } finally {
    simulation.destroy();
  }
});
