// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getRasterGroundScale,
  type GPURasterCellSizeMode
} from '../../../src/analysis-core/contracts/raster-grid';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainSedimentTransportParameterValues,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  GPUTerrainSedimentTransport,
  type GPUTerrainSedimentTransportFlow
} from '../../../src/gpu-terrain/sediment-transport/index';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPUTerrainSurfaceRunoff,
  type GPUTerrainSurfaceRunoffStatus
} from '../../../src/gpu-terrain/surface-runoff/index';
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
  computeSedimentReference,
  getSedimentCourantEdgeFixture,
  SEDIMENT_ADVECTION_FIXTURE,
  SEDIMENT_CFL_FIXTURE,
  SEDIMENT_DRY_DISCHARGE_FIXTURE,
  SEDIMENT_EXCHANGE_FIXTURE,
  SEDIMENT_INVALID_FORCING_FIXTURE,
  SEDIMENT_INVALID_STATE_FIXTURE,
  SEDIMENT_TEST_SETTINGS,
  type SedimentOracleInput
} from './terrain-sediment-transport-oracle';

function createSimulation(
  device: Device,
  input: SedimentOracleInput,
  options: {
    grid?: GPURasterMetadata;
    cellSizeMode?: GPURasterCellSizeMode;
    sourceFreeRunoff?: {depth: readonly number[]; timeStep: number};
  } = {}
) {
  const {width, height, spacing} = input;
  const grid = options.grid ?? makeGPURasterMetadata({width, height, cellSize: spacing});
  const graph = new GPUCommandGraph(device, {id: 'sediment-test'});
  const owned: {destroy(): void}[] = [];
  const destroyOwned = () => owned.forEach(resource => resource.destroy());
  const cellCount = width * height;
  function allocate<Format extends 'float32' | 'uint32' | 'float32x2'>(
    id: string,
    format: Format,
    length: number,
    initial?: readonly number[]
  ) {
    const words = length * (format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, words);
    owned.push(buffer);
    if (initial)
      buffer.write(format === 'uint32' ? Uint32Array.from(initial) : Float32Array.from(initial));
    return {
      buffer,
      view: importGraphBuffer(graph, id, buffer, format, length),
      read: () => (format === 'uint32' ? readUint32(buffer, words) : readFloat32(buffer, words))
    };
  }
  const makeBand = (id: string, values: readonly number[], mask?: readonly number[]) =>
    makeGPURasterBand(allocate(id, 'float32', cellCount, values).view, grid, {
      id,
      validity: mask && allocate(`${id}-mask`, 'uint32', cellCount, mask).view
    });
  function addSourceFreeRunoff(forcing: NonNullable<typeof options.sourceFreeRunoff>) {
    const timeStep = allocate('runoff-time-step', 'float32', 1);
    const complete = allocate('runoff-complete', 'uint32', 1);
    const cflExceeded = allocate('runoff-cfl', 'uint32', 1);
    const depth = allocate('runoff-depth', 'float32', cellCount, forcing.depth);
    const faceDischarge = allocate(
      'runoff-face-discharge',
      'float32',
      getGPUTerrainSurfaceRunoffFaceCount(width, height)
    );
    const fluxParameters = getGPUTerrainSurfaceRunoffParameterValues(
      {
        timeStep: forcing.timeStep,
        manningRoughness: 0,
        rainfallRate: 0,
        infiltrationRate: 0
      },
      grid,
      options.cellSizeMode
    );
    const massBalance = {
      initialStorage: allocate('runoff-initial-storage', 'float32', 1).view,
      rainIn: allocate('runoff-rain-in', 'float32', 1).view,
      infiltrationLoss: allocate('runoff-infiltration-loss', 'float32', 1).view,
      outflow: allocate('runoff-outflow', 'float32', 1).view,
      stored: allocate('runoff-stored', 'float32', 1).view,
      residual: allocate('runoff-residual', 'float32', 1).view
    } satisfies GPUTerrainSurfaceRunoffStatus['massBalance'];
    graph.add(
      new GPUTerrainSurfaceRunoff({
        grid,
        cellSizeMode: options.cellSizeMode,
        elevation: makeBand('runoff-bed', input.elevation, input.mask),
        parameters: allocate('runoff-parameters', 'float32', fluxParameters.length, [
          ...fluxParameters
        ]).view,
        timeStepping: 'fixed',
        boundary: 'closed',
        stepCount: 1,
        state: {
          depth: depth.view,
          depthRemainder: allocate('runoff-depth-remainder', 'float32', cellCount).view,
          faceDischarge: faceDischarge.view,
          maximumDepth: allocate('runoff-maximum-depth', 'float32', cellCount).view
        },
        output: {
          velocityMagnitude: allocate('runoff-velocity', 'float32', cellCount).view,
          validity: allocate('runoff-validity', 'uint32', cellCount).view,
          status: {
            complete: complete.view,
            approximation: allocate('runoff-approximation', 'uint32', 1).view,
            iterationCount: allocate('runoff-steps', 'uint32', 1).view,
            validity: allocate('runoff-status-validity', 'uint32', 1).view,
            cflExceeded: cflExceeded.view,
            simulatedTime: allocate('runoff-simulated-time', 'float32', 1).view,
            lastTimeStep: timeStep.view,
            massBalance
          }
        }
      })
    );
    return {
      flow: {
        depth: makeBand('runoff-start-depth', forcing.depth, input.mask),
        faceDischarge: faceDischarge.view,
        timeStep: timeStep.view
      } satisfies GPUTerrainSedimentTransportFlow,
      async read() {
        return {
          depth: await depth.read(),
          faceDischarge: await faceDischarge.read(),
          complete: (await complete.read())[0],
          cflExceeded: (await cflExceeded.read())[0],
          timeStep: (await timeStep.read())[0]
        };
      }
    };
  }
  function buildSimulation() {
    const runoffStep = options.sourceFreeRunoff && addSourceFreeRunoff(options.sourceFreeRunoff);
    const durations = input.flowSteps.map((step, index) =>
      step.duration === undefined
        ? undefined
        : allocate(`duration-${index}`, 'float32', 1, [step.duration])
    );
    const flowSteps: GPUTerrainSedimentTransportFlow[] = runoffStep
      ? [runoffStep.flow]
      : input.flowSteps.map((step, index) => {
          const depth = makeBand(`depth-${index}`, step.depth, step.mask);
          const timeStep = durations[index]?.view;
          return step.velocity
            ? {
                depth,
                timeStep,
                velocity: allocate(`velocity-${index}`, 'float32x2', cellCount, step.velocity).view
              }
            : {
                depth,
                timeStep,
                faceDischarge: allocate(
                  `discharge-${index}`,
                  'float32',
                  step.faceDischarge.length,
                  step.faceDischarge
                ).view
              };
        });
    const packed = getGPUTerrainSedimentTransportParameterValues(
      input.settings,
      grid,
      options.cellSizeMode
    );
    const parameters = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
      values: packed
    });
    owned.push(parameters);
    const elevation = allocate('elevation-out', 'float32', cellCount);
    const sediment = allocate('sediment-out', 'float32', cellCount);
    const validity = allocate('validity-out', 'uint32', cellCount);
    const complete = allocate('complete', 'uint32', 1);
    const approximation = allocate('approximation', 'uint32', 1);
    const statusValidity = allocate('status-validity', 'uint32', 1);
    const stepCount = allocate('step-count', 'uint32', 1);
    const cflExceeded = allocate('cfl-exceeded', 'uint32', 1);
    const massBalanceExceeded = allocate('mass-balance-exceeded', 'uint32', 1);
    const initialMaterial = allocate('initial-material', 'float32', 1);
    const storedMaterial = allocate('stored-material', 'float32', 1);
    const outflow = allocate('outflow', 'float32', 1);
    const residual = allocate('residual', 'float32', 1);
    graph.add(
      new GPUTerrainSedimentTransport({
        grid,
        cellSizeMode: options.cellSizeMode,
        flowSteps,
        elevation: makeBand('bed', input.elevation, input.mask),
        sediment: allocate('initial-sediment', 'float32', cellCount, input.sediment).view,
        parameters: parameters.importToGraph(graph),
        output: {
          elevation: elevation.view,
          sediment: sediment.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            approximation: approximation.view,
            validity: statusValidity.view,
            stepCount: stepCount.view,
            cflExceeded: cflExceeded.view,
            massBalanceExceeded: massBalanceExceeded.view,
            massBalance: {
              initialMaterial: initialMaterial.view,
              storedMaterial: storedMaterial.view,
              outflow: outflow.view,
              residual: residual.view
            }
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      packed,
      parameters,
      durations,
      readRunoff: runoffStep?.read,
      async run() {
        outflow.buffer.write(new Float32Array([123.5]));
        submitGraph(device, compiled, undefined);
        return {
          elevation: await elevation.read(),
          sediment: await sediment.read(),
          validity: await validity.read(),
          complete: (await complete.read())[0],
          approximation: (await approximation.read())[0],
          statusValidity: (await statusValidity.read())[0],
          stepCount: (await stepCount.read())[0],
          cflExceeded: (await cflExceeded.read())[0],
          massBalanceExceeded: (await massBalanceExceeded.read())[0],
          initialMaterial: (await initialMaterial.read())[0],
          storedMaterial: (await storedMaterial.read())[0],
          outflow: (await outflow.read())[0],
          residual: (await residual.read())[0]
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyOwned();
        }
      }
    };
  }
  try {
    return buildSimulation();
  } catch (error) {
    destroyOwned();
    throw error;
  }
}

type SimulationResult = Awaited<ReturnType<ReturnType<typeof createSimulation>['run']>>;

function expectClose(actual: number, expected: number, tolerance = 2e-5) {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
  } else {
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
  }
}

function compareToReference(actual: SimulationResult, input: SedimentOracleInput) {
  const expected = computeSedimentReference(input);
  expect(actual.validity).toEqual(expected.validity);
  expected.elevation.forEach((bed, cell) => expectClose(actual.elevation[cell], bed));
  expected.sediment.forEach((amount, cell) => expectClose(actual.sediment[cell], amount));
  expect(actual.stepCount).toBe(expected.stepCount);
  expect(actual.cflExceeded).toBe(expected.cflExceeded);
  expect(actual.complete).toBe(Number(expected.usable));
  expect(actual.statusValidity).toBe(Number(expected.usable));
  expect(actual.approximation).toBe(1);
  expect(actual.massBalanceExceeded).toBe(0);
  expect(actual.outflow).toBe(0);
  expectClose(actual.initialMaterial, expected.initialMaterial);
  expectClose(actual.storedMaterial, expected.storedMaterial);
  expectClose(actual.residual, expected.residual);
}

it('matches capped erosion and deposition, then resolves capacity below the bed-change cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const input of [
    SEDIMENT_EXCHANGE_FIXTURE,
    {
      ...SEDIMENT_EXCHANGE_FIXTURE,
      settings: {
        ...SEDIMENT_EXCHANGE_FIXTURE.settings,
        sedimentCapacity: 0.0625,
        maximumBedChange: 2
      }
    },
    {
      ...SEDIMENT_EXCHANGE_FIXTURE,
      flowSteps: [{depth: [2, 2], faceDischarge: [0, 1, 0, 0, 0, 0, 0]}],
      settings: {...SEDIMENT_EXCHANGE_FIXTURE.settings, maximumBedChange: 2}
    }
  ] satisfies SedimentOracleInput[]) {
    const simulation = createSimulation(device, input);
    try {
      compareToReference(await simulation.run(), input);
    } finally {
      simulation.destroy();
    }
  }
});

it('moves sediment along the rotated affine axes in successive steps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = SEDIMENT_ADVECTION_FIXTURE;
  const grid = {
    ...makeGPURasterMetadata(input),
    affine: [0, 1, 20, 2, 0, 40]
  } satisfies GPURasterMetadata;
  const simulation = createSimulation(device, input, {grid});
  try {
    const result = await simulation.run();
    compareToReference(result, input);
    expect(result.sediment).toEqual([4.5, 5.25, 1.5, 0.75]);
  } finally {
    simulation.destroy();
  }
});

it('rolls back an excessive combined Courant step and rearms on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = SEDIMENT_CFL_FIXTURE;
  const simulation = createSimulation(device, input);
  try {
    compareToReference(await simulation.run(), input);
    const secondDuration = simulation.durations[1];
    if (!secondDuration) throw new Error('expected an uploaded second-step duration');
    secondDuration.buffer.write(new Float32Array([0.5]));
    const stableInput = {
      ...input,
      flowSteps: input.flowSteps.map((step, index) =>
        index === 1 ? {...step, duration: 0.5} : step
      )
    };
    const stable = await simulation.run();
    compareToReference(stable, stableInput);
    expect(stable.sediment).toEqual([3.625, 2.125, 2.25, 0]);
    secondDuration.buffer.write(new Float32Array([0]));
    const invalidInput = {
      ...input,
      flowSteps: input.flowSteps.map((step, index) => (index === 1 ? {...step, duration: 0} : step))
    };
    compareToReference(await simulation.run(), invalidInput);
  } finally {
    simulation.destroy();
  }
});

it('checks prescribed water outflow from dry donors and distinguishes a half-ulp Courant excess', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {
      input: SEDIMENT_DRY_DISCHARGE_FIXTURE,
      accepted: 0,
      exceeded: 1,
      expectedSediment: [1, 0]
    },
    {
      input: {
        ...SEDIMENT_DRY_DISCHARGE_FIXTURE,
        flowSteps: [{depth: [0.25, 1], duration: 1, faceDischarge: [0, 0.25, 0, 0, 0, 0, 0]}],
        settings: {...SEDIMENT_TEST_SETTINGS, dryDepth: 0.5}
      },
      accepted: 1,
      exceeded: 0,
      expectedSediment: [1, 0]
    },
    {
      input: getSedimentCourantEdgeFixture(0),
      accepted: 1,
      exceeded: 0,
      expectedSediment: [0, 0.5, 0.5, 0]
    },
    {
      input: getSedimentCourantEdgeFixture(2 ** -24),
      accepted: 0,
      exceeded: 1,
      expectedSediment: [1, 0, 0, 0]
    }
  ] satisfies {
    input: SedimentOracleInput;
    accepted: number;
    exceeded: number;
    expectedSediment: number[];
  }[];
  for (const {input, accepted, exceeded, expectedSediment} of cases) {
    const simulation = createSimulation(device, input);
    try {
      const result = await simulation.run();
      compareToReference(result, input);
      expect(result.sediment).toEqual(expectedSediment);
      expect(result.stepCount).toBe(accepted);
      expect(result.cflExceeded).toBe(exceeded);
      expect(result.complete).toBe(accepted);
    } finally {
      simulation.destroy();
    }
  }
});

it('consumes one accepted closed, source-free runoff step using its start depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Runoff applies both unit spacings to its fixed-step bound, even for this single row.
  // The default Courant factor gives 0.5 / sqrt(2 * 9.81) ≈ 0.1129 seconds.
  const timeStep = 0.0625;
  const depth = [1, 1];
  // A one-meter bed drop, unit water depth, and zero roughness give Q = g * dt.
  const discharge = 9.81 * timeStep;
  const waterTransfer = discharge * timeStep;
  const input: SedimentOracleInput = {
    width: 2,
    height: 1,
    spacing: [1, 1],
    elevation: [1, 0],
    sediment: [2, 0],
    flowSteps: [{depth, duration: timeStep, faceDischarge: [0, discharge, 0, 0, 0, 0, 0]}],
    settings: SEDIMENT_TEST_SETTINGS
  };
  const simulation = createSimulation(device, input, {sourceFreeRunoff: {depth, timeStep}});
  try {
    const result = await simulation.run();
    const runoff = await simulation.readRunoff?.();
    if (!runoff) throw new Error('expected a runoff observation');
    expect(runoff).toMatchObject({complete: 1, cflExceeded: 0, timeStep});
    expectClose(runoff.faceDischarge[1], discharge);
    expectClose(runoff.depth[0], 1 - waterTransfer);
    expectClose(runoff.depth[1], 1 + waterTransfer);
    compareToReference(result, input);
    expectClose(result.sediment[1], 2 * waterTransfer);
  } finally {
    simulation.destroy();
  }
});

it('checks the exact stored bed increase against both deposition limits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initialBed = 0.25 - 2 ** -26;
  // 1.25 overshoots by 2^-26. The predecessor of 1.25 is one 2^-23 step lower.
  const expectedBed = 1.25 - 2 ** -23;
  const actualBedIncrease = expectedBed - initialBed;
  for (const [suspended, bedLimit] of [
    [1, 1],
    [1, 2],
    [2, 1]
  ] as const) {
    const input: SedimentOracleInput = {
      width: 1,
      height: 1,
      spacing: [1, 1],
      elevation: [initialBed],
      sediment: [suspended],
      flowSteps: [{depth: [0], velocity: [0, 0]}],
      settings: {...SEDIMENT_TEST_SETTINGS, maximumBedChange: bedLimit, depositionRate: 2}
    };
    const simulation = createSimulation(device, input);
    try {
      const result = await simulation.run();
      const storedBedIncrease = result.elevation[0] - initialBed;
      expect(result.complete).toBe(1);
      expect(result.elevation).toEqual([expectedBed]);
      expect(result.sediment).toEqual([Math.fround(suspended - actualBedIncrease)]);
      expect(storedBedIncrease).toBeLessThanOrEqual(Math.min(suspended, bedLimit));
    } finally {
      simulation.destroy();
    }
  }
});

it('rejects a transfer whose positive face volume is below the float32 normal range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const side = 2 ** -19;
  const suspended = 2 ** -120;
  const input: SedimentOracleInput = {
    width: 2,
    height: 1,
    spacing: [side, side],
    elevation: [0, 0],
    sediment: [suspended, 0],
    flowSteps: [{depth: [1, 1], duration: 1, faceDischarge: [0, side * side, 0, 0, 0, 0, 0]}],
    settings: {...SEDIMENT_TEST_SETTINGS, massTolerance: 0}
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    expect(result).toMatchObject({
      sediment: [suspended, 0],
      validity: [1, 1],
      stepCount: 0,
      statusValidity: 0,
      complete: 0,
      cflExceeded: 0,
      massBalanceExceeded: 0,
      residual: 0
    });
  } finally {
    simulation.destroy();
  }
});

it('publishes invalid initial rows and preserves the prefix of a run with invalid wet velocity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [input, steps, validity, sediment] of [
    [SEDIMENT_INVALID_STATE_FIXTURE, 0, [0], [NaN]],
    [SEDIMENT_INVALID_FORCING_FIXTURE, 1, [1, 1], [0.75, 0.25]]
  ] as const) {
    const simulation = createSimulation(device, input);
    try {
      const result = await simulation.run();
      compareToReference(result, input);
      expect(result).toMatchObject({
        complete: 0,
        statusValidity: 0,
        cflExceeded: 0,
        massBalanceExceeded: 0,
        stepCount: steps,
        validity,
        sediment
      });
    } finally {
      simulation.destroy();
    }
  }
});

it('accepts material in dry cells, closes no-data faces, and preserves the masked bed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: SedimentOracleInput = {
    width: 5,
    height: 1,
    spacing: [1, 1],
    elevation: [0, 0, 0, 9, 0],
    sediment: [4, 0, 8, 99, 3],
    mask: [1, 1, 1, 0, 1],
    flowSteps: [
      {
        depth: [1, 0, NaN, 1, 1],
        velocity: [1, 0, NaN, NaN, NaN, NaN, NaN, NaN, 0, 0]
      }
    ],
    settings: {...SEDIMENT_TEST_SETTINGS, depositionRate: 2}
  };
  const simulation = createSimulation(device, input);
  try {
    const result = await simulation.run();
    compareToReference(result, input);
    expect(result.sediment).toEqual([2.75, 0.75, 8, NaN, 2.75]);
    expect(result.elevation).toEqual([0.25, 0.25, 0, NaN, 0.25]);
  } finally {
    simulation.destroy();
  }
});

it('divides a shared face transfer by different donor and receiver ground areas', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 1, height: 2, cellSize: [0.001, 10], origin: [0, 65]});
  const area = (latitude: number) => {
    const [longitudeScale, latitudeScale] = getRasterGroundScale('geographic', latitude);
    return longitudeScale * 0.001 * latitudeScale * 10;
  };
  const firstArea = area(60);
  const secondArea = area(50);
  const input: SedimentOracleInput = {
    width: 1,
    height: 2,
    spacing: [0.001, 10],
    elevation: [0, 0],
    sediment: [1, 0],
    flowSteps: [{depth: [1, 1], faceDischarge: [0, 0, 0, 0, 0, firstArea, 0]}],
    settings: {...SEDIMENT_TEST_SETTINGS, massTolerance: 64}
  };
  const simulation = createSimulation(device, input, {grid, cellSizeMode: 'geographic'});
  try {
    const result = await simulation.run();
    expect(result.complete).toBe(1);
    expectClose(result.sediment[0], 0.5);
    expectClose(result.sediment[1], (0.5 * firstArea) / secondArea);
    expectClose(result.initialMaterial, firstArea, 64);
    expectClose(result.residual, 0, 64);
  } finally {
    simulation.destroy();
  }
});

it('reports mass loss hidden by rounded totals and preserves small deposits at a large datum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: SedimentOracleInput = {
    width: 2,
    height: 1,
    spacing: [1, 1],
    elevation: [0, 0],
    sediment: [1, 16_777_216],
    flowSteps: [{depth: [1, 1], velocity: [1, 0, 1, 0]}],
    settings: {...SEDIMENT_TEST_SETTINGS, massTolerance: 0.25}
  };
  const largeBed: SedimentOracleInput = {
    width: 1,
    height: 1,
    spacing: [1, 1],
    elevation: [16_777_216],
    sediment: [0.25],
    flowSteps: [{depth: [0], velocity: [0, 0]}],
    settings: {...SEDIMENT_TEST_SETTINGS, depositionRate: 2, massTolerance: 0}
  };
  const transport = createSimulation(device, input);
  const deposition = createSimulation(device, largeBed);
  try {
    const rounded = await transport.run();
    expect(rounded.complete).toBe(0);
    expect(rounded.statusValidity).toBe(1);
    expect(rounded.massBalanceExceeded).toBe(1);
    expect(rounded.stepCount).toBe(1);
    expect(rounded.initialMaterial).toBe(16_777_216);
    expect(rounded.storedMaterial).toBe(16_777_216);
    expect(rounded.residual).toBe(-0.5);
    const stalled = await deposition.run();
    expect(stalled.complete).toBe(1);
    expect(stalled.sediment).toEqual([0.25]);
    expect(stalled.elevation).toEqual([16_777_216]);
    expect(stalled.residual).toBe(0);
  } finally {
    transport.destroy();
    deposition.destroy();
  }
});

it('publishes unchanged bed, sediment, and fresh status for an empty flow sequence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {...SEDIMENT_EXCHANGE_FIXTURE, flowSteps: []};
  const simulation = createSimulation(device, input);
  try {
    compareToReference(await simulation.run(), input);
    const invalid = simulation.packed.slice();
    invalid[4] = 0;
    simulation.parameters.write(invalid);
    const result = await simulation.run();
    expect(result.elevation).toEqual(input.elevation);
    expect(result.sediment).toEqual(input.sediment);
    expect(result.complete).toBe(0);
    expect(result.statusValidity).toBe(0);
    expect(result.stepCount).toBe(0);
    expect(result.cflExceeded).toBe(0);
    expect(result.massBalanceExceeded).toBe(0);
    expect(result.residual).toBe(0);
  } finally {
    simulation.destroy();
  }
});
