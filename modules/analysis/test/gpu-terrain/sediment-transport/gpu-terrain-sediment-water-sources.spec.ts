// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainSedimentTransportParameterValues,
  GPUTerrainSedimentTransport,
  type GPUTerrainSedimentTransportFlow
} from '../../../src/gpu-terrain/sediment-transport/index';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPUTerrainSurfaceRunoff,
  type GPUTerrainSurfaceRunoffProps
} from '../../../src/gpu-terrain/surface-runoff/index';
import {GPUTerrainShallowWaterRunoff} from '../../../src/gpu-terrain/surface-runoff/shock-flow/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BELOW_SEDIMENT_DRY_DEPTH,
  CLEAN_RAIN,
  FULL_INFILTRATION,
  INFILTRATION,
  LIMITED_REVERSE_TRANSFER,
  RAIN_AND_DEPOSITION,
  REMAINDER_FACE_TRANSFER,
  REMAINDER_INFILTRATION,
  ROUNDED_RAIN_INPUT,
  TWO_CELL_WATER_TRANSFER,
  WATER_SOURCE_TIME_STEP,
  computeSedimentWaterSourceReference,
  type SedimentWaterSourceCase
} from './terrain-sediment-water-sources-oracle';

function createSourcedSimulation(
  device: Device,
  input: SedimentWaterSourceCase,
  options: {
    upstreamSteps?: number;
    acceptedPrefix?: {depth: number; rainfall: number; concentration: number};
    dryDepth?: number;
    erosionRate?: number;
    sedimentCapacity?: number;
    shallowWater?: boolean;
  } = {}
) {
  const width = input.cells.length;
  const grid = makeGPURasterMetadata({width, height: 1, cellSize: input.cellSize ?? 2});
  const faceCount = getGPUTerrainSurfaceRunoffFaceCount(width, 1);
  const graph = new GPUCommandGraph(device, {id: 'sediment-sourced-runoff'});
  const owned: Buffer[] = [];
  function allocate<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    rows: number
  ) {
    const wordCount = rows * (format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, wordCount);
    owned.push(buffer);
    return {
      view: importGraphBuffer(graph, id, buffer, format, rows),
      write(values: ArrayLike<number>) {
        buffer.write(format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values));
      },
      read: () =>
        format === 'uint32' ? readUint32(buffer, wordCount) : readFloat32(buffer, wordCount)
    };
  }
  const raster = (id: string) => allocate(id, 'float32', width);
  const scalar = (id: string) => allocate(id, 'float32', 1);
  const statusWord = (id: string) => allocate(id, 'uint32', 1);
  const destroyBuffers = () => owned.forEach(buffer => buffer.destroy());
  try {
    const initialDepth = input.cells.map(cell => cell.depth);
    const initialRemainder = input.cells.map(cell => cell.depthRemainder ?? 0);
    const initialBed = input.cells.map(cell => cell.bed);
    const bed = raster('bed');
    const startDepth = raster('start-depth');
    const startRemainder = raster('start-depth-remainder');
    const rainfall = raster('rainfall');
    const infiltration = raster('infiltration');
    const rainConcentration = raster('rain-concentration');
    const initialSuspended = raster('initial-suspended');
    bed.write(initialBed);
    startDepth.write(initialDepth);
    startRemainder.write(initialRemainder);
    rainfall.write(input.cells.map(cell => cell.rainfall ?? 0));
    infiltration.write(input.cells.map(cell => cell.infiltration ?? 0));
    rainConcentration.write(input.cells.map(cell => cell.rainfallConcentration ?? 0));
    initialSuspended.write(input.cells.map(cell => cell.suspended));
    const makeBand = (id: string, field: ReturnType<typeof raster>) =>
      makeGPURasterBand(field.view, grid, {id});
    const elevation = makeBand('bed', bed);

    const runoffParameters = getGPUTerrainSurfaceRunoffParameterValues({manningRoughness: 0}, grid);
    const runoffSettings = allocate('runoff-settings', 'float32', runoffParameters.length);
    const runoffDepth = raster('runoff-depth');
    const runoffRemainder = raster('runoff-depth-remainder');
    const runoffMaximum = raster('runoff-maximum');
    const momentum = options.shallowWater
      ? allocate('runoff-momentum', 'float32x2', width)
      : undefined;
    const discharge = allocate('runoff-discharge', 'float32', faceCount);
    const runoffAccepted = statusWord('runoff-complete');
    const runoffCount = statusWord('runoff-count');
    const runoffTimeStep = scalar('runoff-time-step');
    const runoffInfiltrationLoss = scalar('runoff-infiltration-loss');
    const runoffProps: GPUTerrainSurfaceRunoffProps = {
      elevation,
      grid,
      rainfall: makeBand('rainfall', rainfall),
      infiltration: makeBand('infiltration', infiltration),
      boundary: 'closed',
      timeStepping: 'fixed',
      stepCount: options.upstreamSteps ?? 1,
      parameters: runoffSettings.view,
      state: {
        depth: runoffDepth.view,
        depthRemainder: runoffRemainder.view,
        maximumDepth: runoffMaximum.view,
        faceDischarge: discharge.view
      },
      output: {
        velocityMagnitude: raster('runoff-speed').view,
        validity: allocate('runoff-cell-validity', 'uint32', width).view,
        status: {
          complete: runoffAccepted.view,
          validity: statusWord('runoff-validity').view,
          approximation: statusWord('runoff-approximation').view,
          iterationCount: runoffCount.view,
          cflExceeded: statusWord('runoff-cfl').view,
          lastTimeStep: runoffTimeStep.view,
          simulatedTime: scalar('runoff-simulated-time').view,
          massBalance: {
            initialStorage: scalar('runoff-initial-storage').view,
            stored: scalar('runoff-stored').view,
            rainIn: scalar('runoff-rain-in').view,
            infiltrationLoss: runoffInfiltrationLoss.view,
            outflow: scalar('runoff-outflow').view,
            residual: scalar('runoff-residual').view
          }
        }
      }
    };
    if (momentum) {
      graph.add(
        new GPUTerrainShallowWaterRunoff({
          ...runoffProps,
          state: {...runoffProps.state, momentum: momentum.view},
          output: {
            ...runoffProps.output,
            status: {
              ...runoffProps.output.status,
              converged: statusWord('runoff-converged').view,
              iterationLimitReached: statusWord('runoff-iteration-limit').view,
              rejectionCount: statusWord('runoff-rejections').view,
              retryLimitReached: statusWord('runoff-retry-limit').view,
              minimumDurationReached: statusWord('runoff-minimum-duration').view
            }
          }
        })
      );
    } else {
      graph.add(new GPUTerrainSurfaceRunoff(runoffProps));
    }

    const sedimentParameters = getGPUTerrainSedimentTransportParameterValues(
      {
        dryDepth: options.dryDepth,
        erosionRate: options.erosionRate ?? 0,
        sedimentCapacity: options.sedimentCapacity,
        depositionRate: input.deposition ? 1 / WATER_SOURCE_TIME_STEP : 0,
        maximumBedChange: input.deposition ?? 1
      },
      grid
    );
    const sedimentSettings = allocate('sediment-settings', 'float32', sedimentParameters.length);
    sedimentSettings.write(sedimentParameters);
    const bedOutput = raster('bed-output');
    const sedimentOutput = raster('sediment-output');
    const validityOutput = allocate('cell-validity', 'uint32', width);
    const words = {
      complete: statusWord('complete'),
      validity: statusWord('validity'),
      approximation: statusWord('approximation'),
      stepCount: statusWord('step-count'),
      cflExceeded: statusWord('cfl-exceeded'),
      massBalanceExceeded: statusWord('mass-balance-exceeded')
    };
    const mass = {
      initialMaterial: scalar('initial-material'),
      storedMaterial: scalar('stored-material'),
      outflow: scalar('outflow'),
      residual: scalar('residual'),
      rainIn: scalar('rain-in'),
      infiltrationLoss: scalar('infiltration-loss'),
      bedExchange: scalar('bed-exchange')
    };
    const flowSteps: GPUTerrainSedimentTransportFlow[] = [];
    if (options.acceptedPrefix) {
      const prefix = options.acceptedPrefix;
      const prefixDepth = raster('prefix-start-depth');
      const rainRate = raster('prefix-rain-rate');
      const concentration = raster('prefix-rain-concentration');
      const timeStep = scalar('prefix-time-step');
      const prefixDischarge = allocate('prefix-discharge', 'float32', faceCount);
      const complete = statusWord('prefix-complete');
      const iterationCount = statusWord('prefix-count');
      prefixDepth.write(initialDepth.map(() => prefix.depth));
      rainRate.write(initialDepth.map(() => prefix.rainfall));
      concentration.write(initialDepth.map(() => prefix.concentration));
      timeStep.write([WATER_SOURCE_TIME_STEP]);
      prefixDischarge.write(new Float32Array(faceCount));
      complete.write([1]);
      iterationCount.write([1]);
      flowSteps.push({
        depth: makeBand('prefix-start-depth', prefixDepth),
        timeStep: timeStep.view,
        faceDischarge: prefixDischarge.view,
        waterSources: {
          rainfall: rainRate.view,
          rainfallConcentration: concentration.view,
          status: {complete: complete.view, iterationCount: iterationCount.view}
        }
      });
    }
    flowSteps.push({
      depth: makeBand('start-depth', startDepth),
      faceDischarge: discharge.view,
      timeStep: runoffTimeStep.view,
      waterSources: {
        sourceOrder: options.shallowWater ? 'after-advection' : undefined,
        rainfall: rainfall.view,
        infiltration: infiltration.view,
        rainfallConcentration: rainConcentration.view,
        depthRemainder: startRemainder.view,
        status: {complete: runoffAccepted.view, iterationCount: runoffCount.view}
      }
    });
    graph.add(
      new GPUTerrainSedimentTransport({
        grid,
        elevation,
        sediment: initialSuspended.view,
        parameters: sedimentSettings.view,
        flowSteps,
        output: {
          elevation: bedOutput.view,
          sediment: sedimentOutput.view,
          validity: validityOutput.view,
          status: {
            complete: words.complete.view,
            validity: words.validity.view,
            approximation: words.approximation.view,
            stepCount: words.stepCount.view,
            cflExceeded: words.cflExceeded.view,
            massBalanceExceeded: words.massBalanceExceeded.view,
            massBalance: {
              initialMaterial: mass.initialMaterial.view,
              storedMaterial: mass.storedMaterial.view,
              outflow: mass.outflow.view,
              residual: mass.residual.view,
              rainIn: mass.rainIn.view,
              infiltrationLoss: mass.infiltrationLoss.view,
              bedExchange: mass.bedExchange.view
            }
          }
        }
      })
    );
    const compiled = graph.compile();
    const readScalars = async <Name extends string>(
      fields: Record<Name, {read(): Promise<number[]>}>
    ) => {
      const names = Object.keys(fields) as Name[];
      const entries = await Promise.all(
        names.map(async name => [name, (await fields[name].read())[0]] as const)
      );
      return Object.fromEntries(entries) as Record<Name, number>;
    };
    return {
      async run(timeStep = WATER_SOURCE_TIME_STEP) {
        runoffSettings.write(
          getGPUTerrainSurfaceRunoffParameterValues({timeStep, manningRoughness: 0}, grid)
        );
        runoffDepth.write(initialDepth);
        runoffRemainder.write(initialRemainder);
        runoffMaximum.write(initialDepth);
        momentum?.write(new Float32Array(2 * width));
        const seededDischarge = new Float32Array(faceCount);
        if (width === 2) seededDischarge[1] = input.initialDischarge ?? 0;
        discharge.write(seededDischarge);
        submitGraph(device, compiled, undefined);
        const [
          high,
          low,
          faceDischarge,
          elevationValues,
          sedimentValues,
          cellValidity,
          status,
          ledger,
          runoffStatus,
          waterInfiltrated
        ] = await Promise.all([
          runoffDepth.read(),
          runoffRemainder.read(),
          discharge.read(),
          bedOutput.read(),
          sedimentOutput.read(),
          validityOutput.read(),
          readScalars(words),
          readScalars(mass),
          readScalars({complete: runoffAccepted, stepCount: runoffCount, timeStep: runoffTimeStep}),
          runoffInfiltrationLoss.read()
        ]);
        return {
          depth: Array.from(high, (value, index) => value + low[index]),
          discharge: Array.from(faceDischarge),
          elevation: Array.from(elevationValues),
          sediment: Array.from(sedimentValues),
          cellValidity: Array.from(cellValidity),
          status,
          ledger,
          runoffStatus,
          waterInfiltrated: waterInfiltrated[0]
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

function expectClose(actual: number, expected: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(2e-6);
}

it('infiltrates sediment carried to a dry receiver by Tier B before mixing the donor rain', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(
    device,
    {
      cellSize: 1,
      cells: [
        {bed: 0, depth: 1, suspended: 1, rainfall: 4, rainfallConcentration: 3},
        {bed: 0, depth: 0, suspended: 0, rainfall: 2, rainfallConcentration: 2, infiltration: 8}
      ]
    },
    {shallowWater: true}
  );
  try {
    const duration = 1 / 32;
    const result = await simulation.run(duration);
    // At this flat wet/dry interface the Riemann speeds are -c and 2c. The unit-width
    // mass flux for unit donor depth at rest is 2c/3. Initial sediment concentration is one.
    const discharge = (2 * Math.sqrt(9.81)) / 3;
    const transported = duration * discharge;
    const donorRainMaterial = 0.375;
    const receiverRainMaterial = 0.125;
    expect(result.runoffStatus).toEqual({complete: 1, stepCount: 1, timeStep: duration});
    expectClose(result.discharge[1], discharge);
    expectClose(result.depth[0], 1 - transported + 0.125);
    expect(result.depth[1]).toBe(0);
    expectClose(result.waterInfiltrated, transported + 0.0625);
    expectClose(result.sediment[0], 1 - transported + donorRainMaterial);
    expect(result.sediment[1]).toBe(0);
    expect(result.elevation).toEqual([0, 0]);
    expect(result.ledger.rainIn).toBe(donorRainMaterial + receiverRainMaterial);
    expectClose(result.ledger.infiltrationLoss, transported + receiverRainMaterial);
    expectClose(result.ledger.storedMaterial, 1 - transported + donorRainMaterial);
    expectClose(result.ledger.residual, 0);
    expect(result.status).toMatchObject({
      complete: 1,
      validity: 1,
      stepCount: 1,
      massBalanceExceeded: 0
    });
  } finally {
    simulation.destroy();
  }
});

it('matches independent budgets using accepted runoff depths, rates, time and discharge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const input of [
    CLEAN_RAIN,
    RAIN_AND_DEPOSITION,
    INFILTRATION,
    FULL_INFILTRATION,
    TWO_CELL_WATER_TRANSFER,
    LIMITED_REVERSE_TRANSFER
  ]) {
    const simulation = createSourcedSimulation(device, input);
    try {
      const result = await simulation.run();
      const expected = computeSedimentWaterSourceReference(input);
      expect(result.runoffStatus).toEqual({
        complete: 1,
        stepCount: 1,
        timeStep: WATER_SOURCE_TIME_STEP
      });
      expect(result.status).toEqual({
        complete: 1,
        validity: 1,
        approximation: 1,
        stepCount: 1,
        cflExceeded: 0,
        massBalanceExceeded: 0
      });
      expect(result.cellValidity).toEqual(input.cells.map(() => 1));
      result.discharge.forEach((value, face) =>
        expectClose(
          value,
          input.cells.length === 2 && face === 1
            ? (input.waterTransfer ?? 0) / WATER_SOURCE_TIME_STEP
            : 0
        )
      );
      for (const field of ['depth', 'elevation', 'sediment'] as const) {
        expected[field].forEach((value, index) => expectClose(result[field][index], value));
      }
      for (const name of [
        'initialMaterial',
        'storedMaterial',
        'rainIn',
        'infiltrationLoss',
        'bedExchange',
        'residual'
      ] as const) {
        expectClose(result.ledger[name], expected[name]);
      }
      expect(result.ledger.outflow).toBe(0);
    } finally {
      simulation.destroy();
    }
  }
});

it('clears external terms on upstream rejection and rearms the same compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, INFILTRATION);
  try {
    const first = await simulation.run();
    expect(first.ledger.infiltrationLoss).toBe(1);
    const rejected = await simulation.run(1);
    expect(rejected.runoffStatus).toEqual({complete: 0, stepCount: 0, timeStep: 0});
    expect(rejected.status).toMatchObject({complete: 0, validity: 0, stepCount: 0, cflExceeded: 0});
    expect(rejected.sediment).toEqual([1]);
    expect(rejected.ledger).toEqual({
      initialMaterial: 16,
      storedMaterial: 16,
      outflow: 0,
      rainIn: 0,
      infiltrationLoss: 0,
      bedExchange: 0,
      residual: 0
    });
    expect(await simulation.run()).toEqual(first);
  } finally {
    simulation.destroy();
  }
});

it('retains the positive drawdown remainder in water and suspension', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, REMAINDER_INFILTRATION);
  try {
    const result = await simulation.run();
    const expected = computeSedimentWaterSourceReference(REMAINDER_INFILTRATION);
    expect(result.status).toMatchObject({complete: 1, massBalanceExceeded: 0});
    expect(result.depth).toEqual(expected.depth);
    expect(result.sediment[0]).toBeGreaterThan(0);
    expect(Math.abs(result.sediment[0] - expected.sediment[0])).toBeLessThanOrEqual(2 ** -49);
    expectClose(result.ledger.residual, expected.residual);
  } finally {
    simulation.destroy();
  }
});

it('books tiny incoming rain separately when the same step infiltrates all material', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, {
    ...ROUNDED_RAIN_INPUT,
    cells: [{...ROUNDED_RAIN_INPUT.cells[0], infiltration: 32}]
  });
  try {
    const result = await simulation.run();
    expect(result.runoffStatus).toEqual({
      complete: 1,
      stepCount: 1,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.depth).toEqual([0]);
    expect(result.sediment).toEqual([0]);
    expect(result.ledger).toMatchObject({
      initialMaterial: 2 ** 14,
      storedMaterial: 0,
      rainIn: 2 ** -11,
      infiltrationLoss: Math.fround(2 ** 14 + 2 ** -11),
      bedExchange: 0,
      residual: 0
    });
    expect(result.status).toMatchObject({
      complete: 1,
      validity: 1,
      stepCount: 1,
      massBalanceExceeded: 0
    });
  } finally {
    simulation.destroy();
  }
});

it('reports the exact represented-state loss when tiny rain stays in the cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, ROUNDED_RAIN_INPUT);
  try {
    const result = await simulation.run();
    expect(result.runoffStatus).toEqual({
      complete: 1,
      stepCount: 1,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.sediment).toEqual([1]);
    expect(result.ledger).toMatchObject({
      initialMaterial: 2 ** 14,
      storedMaterial: 2 ** 14,
      rainIn: 2 ** -11,
      infiltrationLoss: 0,
      residual: -(2 ** -11)
    });
    expect(result.status).toMatchObject({
      complete: 0,
      validity: 1,
      stepCount: 1,
      massBalanceExceeded: 1
    });
  } finally {
    simulation.destroy();
  }
});

it('retains suspension with the rain depth remainder after near-total face export', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, REMAINDER_FACE_TRANSFER);
  try {
    const result = await simulation.run();
    const retainedWater = 2 ** -25;
    const concentration = 1 / (1 + retainedWater);
    expect(result.runoffStatus).toEqual({
      complete: 1,
      stepCount: 1,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.discharge[1]).toBe(64);
    expect(result.depth).toEqual([retainedWater, 2]);
    expect(result.sediment).toEqual([
      Math.fround(retainedWater * concentration),
      Math.fround(concentration)
    ]);
    // Independently rounded recipient and donor stores leave a small positive residual.
    expect(result.ledger.residual).toBe(2 ** -23);
    expect(result.status).toMatchObject({complete: 1, stepCount: 1, massBalanceExceeded: 0});
  } finally {
    simulation.destroy();
  }
});

it('advects sourced suspension below dryDepth while keeping bed exchange capacity zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = BELOW_SEDIMENT_DRY_DEPTH;
  const simulation = createSourcedSimulation(device, input, {
    dryDepth: 0.5,
    erosionRate: 16,
    sedimentCapacity: 10
  });
  try {
    const result = await simulation.run();
    const expected = computeSedimentWaterSourceReference(input);
    expect(result.runoffStatus).toEqual({
      complete: 1,
      stepCount: 1,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.discharge[1]).toBe(4);
    expect(result.elevation).toEqual(expected.elevation);
    expect(result.sediment).toEqual([0.0625, 0.0625]);
    expect(result.ledger).toMatchObject({bedExchange: 0, residual: 0});
    expect(result.status).toMatchObject({complete: 1, stepCount: 1});
  } finally {
    simulation.destroy();
  }
});

it('refuses the last discharge of a successful multi-step runoff encoding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, INFILTRATION, {upstreamSteps: 2});
  try {
    const result = await simulation.run();
    expect(result.runoffStatus).toEqual({
      complete: 1,
      stepCount: 2,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.status).toMatchObject({complete: 0, validity: 0, stepCount: 0, cflExceeded: 0});
    expect(result.sediment).toEqual([1]);
    expect(result.ledger.infiltrationLoss).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('rejects an incomplete runoff certificate with a usable count and time after a committed prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(
    device,
    {
      cells: [{bed: 0, depth: 1, suspended: 1, rainfall: 256, rainfallConcentration: 1 / 16}]
    },
    {
      upstreamSteps: 2,
      acceptedPrefix: {depth: 0.5, rainfall: 8, concentration: 1}
    }
  );
  try {
    const result = await simulation.run();
    // At depth 17 the second fixed step exceeds runoff's two-axis CFL bound.
    expect(result.depth).toEqual([17]);
    expect(result.runoffStatus).toEqual({
      complete: 0,
      stepCount: 1,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.status).toMatchObject({complete: 0, validity: 0, stepCount: 1, cflExceeded: 0});
    expect(result.sediment).toEqual([1.5]);
    expect(result.ledger).toMatchObject({
      initialMaterial: 4,
      storedMaterial: 6,
      rainIn: 2,
      residual: 0
    });
  } finally {
    simulation.destroy();
  }
});

it('refuses subnormal material-bearing water fractions for infiltration and face export', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const depth = 2 ** 26;
  const timeStep = 2 ** -17;
  const waterRate = 2 ** -108;
  const cell = {bed: 0, depth, suspended: depth};
  for (const input of [
    {cellSize: 1, cells: [{...cell, infiltration: waterRate}]},
    {cellSize: 1, cells: [cell, {...cell, suspended: 0}], initialDischarge: waterRate}
  ]) {
    const simulation = createSourcedSimulation(device, input);
    try {
      const result = await simulation.run(timeStep);
      expect(result.runoffStatus).toEqual({complete: 1, stepCount: 1, timeStep});
      if (input.cells.length === 2) expect(result.discharge[1]).toBe(waterRate);
      expect(result.status).toMatchObject({complete: 0, validity: 0, stepCount: 0, cflExceeded: 0});
      expect(result.sediment).toEqual(input.cells.map(row => row.suspended));
      expect(result.ledger).toMatchObject({infiltrationLoss: 0, residual: 0});
    } finally {
      simulation.destroy();
    }
  }
});

it('rejects an unresolved rate even if runoff could use its scalar fallback', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSourcedSimulation(device, {
    cells: [{bed: 3, depth: 1, suspended: 1, rainfall: -8}]
  });
  try {
    const result = await simulation.run();
    expect(result.runoffStatus).toEqual({
      complete: 1,
      stepCount: 1,
      timeStep: WATER_SOURCE_TIME_STEP
    });
    expect(result.depth).toEqual([1]);
    expect(result.status).toMatchObject({complete: 0, validity: 0, stepCount: 0, cflExceeded: 0});
    expect(result.sediment).toEqual([1]);
    expect(result.ledger).toMatchObject({rainIn: 0, infiltrationLoss: 0, residual: 0});
  } finally {
    simulation.destroy();
  }
});
