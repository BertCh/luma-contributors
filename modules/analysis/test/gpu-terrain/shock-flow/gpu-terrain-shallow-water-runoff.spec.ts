// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainShallowWaterRunoff,
  type GPUTerrainShallowWaterRunoffProps
} from '../../../src/gpu-terrain/surface-runoff/shock-flow/index';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  RUNOFF_PARAMETER_SLOT,
  type GPUTerrainSurfaceRunoffSettings
} from '../../../src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters';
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
  getClosedDryFrontStep,
  getLinearVelocityFaceDischarge,
  getRitterCellAverage,
  getStokerWave,
  getStillWaterDepth
} from './shallow-water-runoff-oracle';

type Fixture = Pick<
  GPUTerrainShallowWaterRunoffProps,
  'stepCount' | 'boundary' | 'timeStepping' | 'maximumRetries' | 'maximumIterations'
> & {
  width: number;
  height: number;
  cellSize?: readonly [number, number];
  elevation?: readonly number[];
  mask?: readonly number[];
  depth: readonly number[];
  depthRemainder?: readonly number[];
  maximumDepth?: readonly number[];
  faceDischarge?: readonly number[];
  momentum?: readonly number[];
  rainBand?: readonly number[];
  settings?: GPUTerrainSurfaceRunoffSettings;
};

const MASS_FIELDS = [
  'initialStorage',
  'stored',
  'rainIn',
  'infiltrationLoss',
  'outflow',
  'residual'
] as const;
const STATUS_FIELDS = [
  'complete',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'validity',
  'cflExceeded',
  'rejectionCount',
  'retryLimitReached',
  'minimumDurationReached'
] as const;

function buildSimulation(device: Device, fixture: Fixture) {
  const {
    width,
    height,
    cellSize = [1, 1],
    stepCount,
    maximumIterations,
    maximumRetries,
    boundary,
    timeStepping,
    settings
  } = fixture;
  const cellCount = width * height;
  const faceCount = getGPUTerrainSurfaceRunoffFaceCount(width, height);
  const grid = makeGPURasterMetadata({width, height, cellSize});
  const graph = new GPUCommandGraph(device, {id: 'shallow-water-runoff-spec'});
  const ownedResources: {destroy(): void}[] = [];
  const destroy = () => {
    while (ownedResources.length > 0) {
      ownedResources.pop()!.destroy();
    }
  };
  function allocate<Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    rows: number,
    initial?: readonly number[]
  ) {
    const length = rows * (format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, length);
    ownedResources.push(buffer);
    if (initial) {
      buffer.write(format === 'uint32' ? Uint32Array.from(initial) : Float32Array.from(initial));
    }
    return {
      view: importGraphBuffer(graph, name, buffer, format, rows),
      raw: () => readUint32(buffer, length),
      floats: () => readFloat32(buffer, length)
    };
  }
  try {
    const zeroCell = Array<number>(cellCount).fill(0);
    const depth = allocate('depth', 'float32', cellCount, fixture.depth);
    const depthRemainder = allocate(
      'depth-remainder',
      'float32',
      cellCount,
      fixture.depthRemainder ?? zeroCell
    );
    const maximumDepth = allocate(
      'maximum-depth',
      'float32',
      cellCount,
      fixture.maximumDepth ?? zeroCell
    );
    const faceDischarge = allocate(
      'face-discharge',
      'float32',
      faceCount,
      fixture.faceDischarge ?? Array<number>(faceCount).fill(0)
    );
    const momentum = allocate(
      'momentum',
      'float32x2',
      cellCount,
      fixture.momentum ?? Array<number>(2 * cellCount).fill(0)
    );
    const velocityMagnitude = allocate('speed', 'float32', cellCount);
    const validity = allocate('cell-validity', 'uint32', cellCount);
    const elevation = makeGPURasterBand(
      allocate('bed', 'float32', cellCount, fixture.elevation ?? zeroCell).view,
      grid,
      {
        validity: fixture.mask
          ? allocate('bed-mask', 'uint32', cellCount, fixture.mask).view
          : undefined
      }
    );
    const rainfall = fixture.rainBand
      ? makeGPURasterBand(allocate('rain-rate', 'float32', cellCount, fixture.rainBand).view, grid)
      : undefined;
    const words = Object.fromEntries(
      STATUS_FIELDS.map(name => [name, allocate(name, 'uint32', 1)])
    ) as Record<(typeof STATUS_FIELDS)[number], ReturnType<typeof allocate<'uint32'>>>;
    const mass = Object.fromEntries(
      MASS_FIELDS.map(name => [name, allocate(name, 'float32', 1)])
    ) as Record<(typeof MASS_FIELDS)[number], ReturnType<typeof allocate<'float32'>>>;
    const simulatedTime = allocate('simulated-time', 'float32', 1);
    const lastTimeStep = allocate('last-timestep', 'float32', 1);
    const pack = (overrides?: GPUTerrainSurfaceRunoffSettings) =>
      getGPUTerrainSurfaceRunoffParameterValues(
        {
          manningRoughness: 0,
          dryDepth: 1e-5,
          ...settings,
          ...overrides
        },
        grid
      );
    const parameters = new GPUParameterBuffer(device, {
      id: 'runoff-controls',
      format: 'float32',
      length: GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
      values: pack()
    });
    ownedResources.push(parameters);

    const runoff: GPUTerrainShallowWaterRunoffProps = {
      grid,
      elevation,
      rainfall,
      stepCount,
      maximumIterations,
      maximumRetries,
      boundary,
      timeStepping,
      parameters: parameters.importToGraph(graph),
      state: {
        depth: depth.view,
        depthRemainder: depthRemainder.view,
        momentum: momentum.view,
        maximumDepth: maximumDepth.view,
        faceDischarge: faceDischarge.view
      },
      output: {
        velocityMagnitude: velocityMagnitude.view,
        validity: validity.view,
        status: {
          complete: words.complete.view,
          approximation: words.approximation.view,
          iterationCount: words.iterationCount.view,
          converged: words.converged.view,
          iterationLimitReached: words.iterationLimitReached.view,
          validity: words.validity.view,
          cflExceeded: words.cflExceeded.view,
          rejectionCount: words.rejectionCount.view,
          retryLimitReached: words.retryLimitReached.view,
          minimumDurationReached: words.minimumDurationReached.view,
          simulatedTime: simulatedTime.view,
          lastTimeStep: lastTimeStep.view,
          massBalance: {
            initialStorage: mass.initialStorage.view,
            stored: mass.stored.view,
            rainIn: mass.rainIn.view,
            infiltrationLoss: mass.infiltrationLoss.view,
            outflow: mass.outflow.view,
            residual: mass.residual.view
          }
        }
      }
    };
    graph.add(new GPUTerrainShallowWaterRunoff(runoff));
    const compiled = graph.compile();
    ownedResources.push(compiled);
    const acceptedStateBits = async () =>
      Promise.all([
        depth.raw(),
        depthRemainder.raw(),
        momentum.raw(),
        maximumDepth.raw(),
        faceDischarge.raw()
      ]);
    return {
      acceptedStateBits,
      pack,
      async run(overrides?: GPUTerrainSurfaceRunoffSettings | Float32Array) {
        if (overrides)
          parameters.write(overrides instanceof Float32Array ? overrides : pack(overrides));
        submitGraph(device, compiled, undefined);
        const [
          depthValues,
          remainderValues,
          momentumValues,
          dischargeValues,
          historyValues,
          speedValues,
          validCells,
          elapsed,
          duration,
          statusValues,
          massValues
        ] = await Promise.all([
          depth.floats(),
          depthRemainder.floats(),
          momentum.floats(),
          faceDischarge.floats(),
          maximumDepth.floats(),
          velocityMagnitude.floats(),
          validity.raw(),
          simulatedTime.floats(),
          lastTimeStep.floats(),
          Promise.all(STATUS_FIELDS.map(name => words[name].raw())),
          Promise.all(MASS_FIELDS.map(name => mass[name].floats()))
        ]);
        const status = Object.fromEntries(
          STATUS_FIELDS.map((name, index) => [name, statusValues[index][0]])
        ) as Record<(typeof STATUS_FIELDS)[number], number>;
        const massBalance = Object.fromEntries(
          MASS_FIELDS.map((name, index) => [name, massValues[index][0]])
        ) as Record<(typeof MASS_FIELDS)[number], number>;
        return {
          depth: depthValues,
          depthRemainder: remainderValues,
          momentum: momentumValues,
          faceDischarge: dischargeValues,
          maximumDepth: historyValues,
          velocityMagnitude: speedValues,
          validity: validCells,
          status,
          massBalance,
          simulatedTime: elapsed[0],
          lastTimeStep: duration[0]
        };
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

async function simulate(device: Device, fixture: Fixture) {
  const simulation = buildSimulation(device, fixture);
  try {
    return await simulation.run();
  } finally {
    simulation.destroy();
  }
}

function close(actual: number, expected: number, absoluteTolerance: number) {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(absoluteTolerance);
}

async function getRunoffTestDevice(): Promise<Device> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return device;
}

it.each([
  'buffer allocation',
  'state upload',
  'parameter upload',
  'parameter import'
] as const)('releases fixture buffers after %s fails', async stage => {
  const device = await getRunoffTestDevice();
  const createBuffer = device.createBuffer.bind(device);
  const failure = new Error(`fixture ${stage} failed`);
  const failSetup = () => {
    throw failure;
  };
  const buffers: Buffer[] = [];
  const writeSpies: {mockRestore(): void}[] = [];
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    if (stage === 'buffer allocation' && buffers.length === 2) failSetup();
    const buffer = createBuffer(props);
    buffers.push(buffer);
    if (
      (stage === 'state upload' && buffers.length === 2) ||
      (stage === 'parameter upload' && buffer.id === 'runoff-controls')
    ) {
      writeSpies.push(vi.spyOn(buffer, 'write').mockImplementationOnce(failSetup));
    }
    return buffer;
  });
  const parameterImport =
    stage === 'parameter import'
      ? vi.spyOn(GPUParameterBuffer.prototype, 'importToGraph').mockImplementationOnce(failSetup)
      : undefined;
  try {
    expect(() =>
      buildSimulation(device, {width: 2, height: 1, depth: [1, 0], stepCount: 1})
    ).toThrow(failure);
    expect(buffers.length).toBeGreaterThanOrEqual(2);
    expect(buffers.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    allocation.mockRestore();
    parameterImport?.mockRestore();
    writeSpies.forEach(spy => spy.mockRestore());
    buffers.filter(buffer => !buffer.destroyed).forEach(buffer => buffer.destroy());
  }
});

it('balances a lake across bed steps, a dry sill, NoData walls and both raster axes', async () => {
  const device = await getRunoffTestDevice();
  const elevation = [0, 0.5, 1.25, 2.25, 0, 0.75, 1.5, 2.75, 0.25, 0.5, 1.25, 3];
  const mask = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1];
  const depth = getStillWaterDepth(elevation, 2, mask);
  const actual = await simulate(device, {
    width: 4,
    height: 3,
    cellSize: [1.5, 2],
    elevation,
    mask,
    depth,
    stepCount: 6,
    timeStepping: 'fixed',
    settings: {timeStep: 0.03}
  });
  expect(actual.status).toMatchObject({complete: 1, iterationCount: 6, rejectionCount: 0});
  expect(Array.from(actual.depth)).toEqual(depth);
  expect(Array.from(actual.validity)).toEqual(mask);
  for (const value of [...actual.momentum, ...actual.faceDischarge, ...actual.depthRemainder]) {
    close(value, 0, 1e-7);
  }
  const stored = 3 * depth.reduce((sum, value) => sum + value, 0);
  expect(actual.massBalance).toEqual({
    initialStorage: stored,
    stored,
    rainIn: 0,
    infiltrationLoss: 0,
    outflow: 0,
    residual: 0
  });
});

it('keeps a compensated free surface at rest across a sill', async () => {
  const device = await getRunoffTestDevice();
  const lowWord = 2 ** -25;
  const depth = [1, 0.25 + lowWord];
  const depthRemainder = [lowWord, 0];
  const actual = await simulate(device, {
    width: 2,
    height: 1,
    elevation: [0, 0.75],
    depth,
    depthRemainder,
    stepCount: 1,
    timeStepping: 'fixed',
    settings: {timeStep: 0.04}
  });
  expect(actual.status).toMatchObject({complete: 1, iterationCount: 1});
  expect(actual.depth).toEqual(depth);
  expect(actual.depthRemainder).toEqual(depthRemainder);
  for (const value of [...actual.faceDischarge, ...actual.momentum]) close(value, 0, 0);
});

it('blocks two thin face states and retains wet-side velocity through a conducting sill', async () => {
  const device = await getRunoffTestDevice();
  const fixture: Fixture = {
    width: 2,
    height: 1,
    stepCount: 1,
    timeStepping: 'fixed',
    depth: [0.0625, 0],
    settings: {dryDepth: 0.125, timeStep: 0.04}
  };
  for (const depth of [
    [0.0625, 0],
    [0.125, 0]
  ]) {
    const blocked = await simulate(device, {...fixture, depth, boundary: 'open'});
    expect(blocked.status.complete).toBe(1);
    expect(blocked.depth).toEqual(depth);
    for (const discharge of blocked.faceDischarge) close(discharge, 0, 0);
  }

  const sill = {...fixture, depth: [1, 0.25], elevation: [0, 0.9375]};
  const still = await simulate(device, sill);
  const moving = await simulate(device, {...sill, momentum: [1, 0, 0, 0]});
  expect(still.status.complete).toBe(1);
  expect(moving.status.complete).toBe(1);
  // Cut depths 1/16 and 1/4 give wave speeds c and 2c. For both velocities the
  // outer signals are -3c and 2c, so the first side's mass contribution grows by 2/5 * 1/16.
  close(moving.faceDischarge[1] - still.faceDischarge[1], 0.025, 1e-6);
});

it('wets the dry neighbor with the expected normal discharge and pressure in both directions', async () => {
  const device = await getRunoffTestDevice();
  const timeStep = 0.04;
  const reference = getClosedDryFrontStep(1, 1, timeStep);
  for (const direction of ['column', 'row'] as const) {
    const acrossColumns = direction === 'column';
    const actual = await simulate(device, {
      width: acrossColumns ? 2 : 1,
      height: acrossColumns ? 1 : 2,
      cellSize: acrossColumns ? [1, 2] : [2, 1],
      stepCount: 1,
      timeStepping: 'fixed',
      depth: [1, 0],
      settings: {timeStep}
    });
    const interiorFace = acrossColumns ? 1 : 5;
    const momentumComponent = acrossColumns ? 0 : 1;
    expect(actual.status).toMatchObject({complete: 1, cflExceeded: 0});
    for (let cell = 0; cell < 2; cell++) {
      close(actual.depth[cell] + actual.depthRemainder[cell], reference.depth[cell], 2e-6);
      close(actual.momentum[2 * cell + momentumComponent], reference.normalMomentum[cell], 2e-6);
      close(actual.momentum[2 * cell + 1 - momentumComponent], 0, 1e-7);
    }
    for (const [face, value] of actual.faceDischarge.entries()) {
      close(value, face === interiorFace ? 2 * reference.unitDischarge : 0, 2e-6);
    }
    close(actual.massBalance.stored, 2, 2e-6);
    close(actual.massBalance.residual, 0, 2e-6);
  }
});

it('keeps an HLLC shear contact and uses half-step reconstructed states in smooth flow', async () => {
  const device = await getRunoffTestDevice();
  const shear = await simulate(device, {
    width: 2,
    height: 3,
    depth: [1, 1, 1, 1, 1, 1],
    momentum: [0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1],
    stepCount: 1,
    timeStepping: 'fixed',
    settings: {timeStep: 0.04}
  });
  expect(shear.status.complete).toBe(1);
  expect(Array.from(shear.momentum.slice(4, 8))).toEqual([0, 1, 0, -1]);

  const linear = await simulate(device, {
    width: 5,
    height: 1,
    cellSize: [1, 8],
    depth: [2, 2, 2, 2, 2],
    momentum: [0, 0, 0.5, 0, 1, 0, 1.5, 0, 2, 0],
    stepCount: 1,
    timeStepping: 'fixed',
    settings: {timeStep: 0.04}
  });
  expect(linear.status.complete).toBe(1);
  close(linear.faceDischarge[2], 8 * getLinearVelocityFaceDischarge(0.04), 1e-5);
});

it('upwinds tangential momentum across a translating contact in both directions', async () => {
  const device = await getRunoffTestDevice();
  const timeStep = 0.04;
  for (const normalVelocity of [1, -1]) {
    const donorColumn = normalVelocity > 0 ? 0 : 1;
    const receiverColumn = 1 - donorColumn;
    const momentum = Array.from({length: 6}, (_, cell) => [
      normalVelocity,
      cell % 2 === donorColumn ? 0.5 : 0
    ]).flat();
    const actual = await simulate(device, {
      width: 2,
      height: 3,
      depth: Array<number>(6).fill(1),
      momentum,
      stepCount: 1,
      timeStepping: 'fixed',
      settings: {timeStep}
    });
    expect(actual.status.complete).toBe(1);
    close(actual.faceDischarge[4], normalVelocity, 1e-6);
    // In the middle row both row-normal fluxes cancel. The receiver has a closed
    // outer column face and receives |h * u_normal| * u_tangent = 0.5 per second.
    close(actual.momentum[2 * (2 + receiverColumn) + 1], timeStep * 0.5, 1e-6);
  }
});

it('uses a cell-wide first-order predictor beside a dry neighbor', async () => {
  const device = await getRunoffTestDevice();
  const timeStep = 0.04;
  const actual = await simulate(device, {
    width: 3,
    height: 3,
    depth: [1, 1, 0, 1, 1, 0, 1, 1, 0],
    momentum: [0, 0, 0, -0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25, 0, 0],
    stepCount: 1,
    timeStepping: 'fixed',
    settings: {timeStep}
  });
  expect(actual.status.complete).toBe(1);
  // The center cell has a row velocity slope but its eastern face uses the still cell mean.
  close(actual.faceDischarge[6], getClosedDryFrontStep(1, 1, timeStep).unitDischarge, 1e-6);
});

it('tracks the analytical Ritter fan and conserves water before reflected waves can return', async () => {
  const device = await getRunoffTestDevice();
  const width = 96;
  const dam = width / 2;
  const actual = await simulate(device, {
    width,
    height: 1,
    cellSize: [1, 8],
    depth: Array.from({length: width}, (_, column) => Number(column < dam)),
    stepCount: 96,
    settings: {timeStep: 0.03}
  });
  expect(actual.status).toMatchObject({complete: 1, iterationCount: 96, validity: 1});
  expect(actual.simulatedTime).toBeGreaterThan(2.4);
  const reference = Array.from({length: width}, (_, column) =>
    getRitterCellAverage(column - dam, column + 1 - dam, actual.simulatedTime, 1)
  );
  let depthError = 0;
  let momentumError = 0;
  for (let column = 0; column < width; column++) {
    const waterDepth = actual.depth[column] + actual.depthRemainder[column];
    expect(waterDepth).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(waterDepth)).toBe(true);
    depthError += Math.abs(waterDepth - reference[column].depth);
    momentumError += Math.abs(actual.momentum[2 * column] - reference[column].momentum);
    close(actual.momentum[2 * column + 1], 0, 1e-6);
  }
  // One-metre cells. Allow integrated error for the two numerically smeared fan edges.
  expect(depthError).toBeLessThan(1.2);
  expect(momentumError).toBeLessThan(3);
  expect(actual.depth[dam + 6]).toBeGreaterThan(0.12);
  expect(actual.depth[width - 3]).toBe(0);
  close(actual.massBalance.initialStorage, dam * 8, 1e-4);
  close(actual.massBalance.stored, dam * 8, 1e-4);
  close(actual.massBalance.residual, 0, 1e-4);
}, 60_000);

it('propagates a shock into a wet bed at the Stoker wave speed', async () => {
  const device = await getRunoffTestDevice();
  const width = 64;
  const dam = width / 2;
  const downstreamDepth = 0.25;
  const wave = getStokerWave(1, downstreamDepth);
  const actual = await simulate(device, {
    width,
    height: 1,
    cellSize: [1, 8],
    timeStepping: 'fixed',
    depth: Array.from({length: width}, (_, column) => (column < dam ? 1 : downstreamDepth)),
    stepCount: 80,
    settings: {timeStep: 0.03}
  });
  expect(actual.status).toMatchObject({complete: 1, iterationCount: 80, rejectionCount: 0});
  const plateau = dam + 2;
  close(actual.depth[plateau], wave.depth, 0.055);
  close(actual.velocityMagnitude[plateau], wave.velocity, 0.2);
  const midpoint = 0.5 * (downstreamDepth + wave.depth);
  const lastAbove = actual.depth.reduce(
    (last, depth, column) => (depth > midpoint ? column : last),
    -1
  );
  close(lastAbove + 0.5 - dam, wave.shockSpeed * actual.simulatedTime, 1.5);
  close(actual.massBalance.stored, 8 * dam * (1 + downstreamDepth), 1e-4);
  close(actual.massBalance.residual, 0, 1e-4);
}, 60_000);

it('accepts a halved retry identical to a fresh step including rain, infiltration and outflow', async () => {
  const device = await getRunoffTestDevice();
  const fixture: Fixture = {
    width: 2,
    height: 1,
    cellSize: [1, 8],
    depth: [1, 0],
    boundary: 'open',
    stepCount: 1,
    maximumIterations: 2,
    maximumRetries: 1,
    settings: {timeStep: 0.11, rainfallRate: 0.2, infiltrationRate: 0.05}
  };
  const adaptive = buildSimulation(device, fixture);
  try {
    const retried = await adaptive.run();
    const fresh = buildSimulation(device, {
      ...fixture,
      timeStepping: 'fixed',
      maximumRetries: 0,
      maximumIterations: 1,
      settings: {...fixture.settings, timeStep: retried.lastTimeStep}
    });
    try {
      const fixed = await fresh.run();
      expect(retried.status).toMatchObject({
        complete: 1,
        converged: 1,
        rejectionCount: 1,
        iterationCount: 1,
        retryLimitReached: 0,
        iterationLimitReached: 0,
        cflExceeded: 0
      });
      expect(fixed.status).toMatchObject({complete: 1, rejectionCount: 0});
      expect(retried.lastTimeStep).toBe(Math.fround(Math.fround(0.11) * 0.5));
      expect(retried.simulatedTime).toBe(fixed.simulatedTime);
      expect(retried.lastTimeStep).toBe(fixed.lastTimeStep);
      expect(await adaptive.acceptedStateBits()).toEqual(await fresh.acceptedStateBits());
      expect(retried.massBalance).toEqual(fixed.massBalance);
      expect(retried.velocityMagnitude).toEqual(fixed.velocityMagnitude);

      const step = getClosedDryFrontStep(1, 1, retried.lastTimeStep);
      const outflow = 10 * step.unitDischarge * retried.lastTimeStep;
      const rainIn = 16 * 0.2 * retried.lastTimeStep;
      const infiltrationLoss = 16 * 0.05 * retried.lastTimeStep;
      close(retried.massBalance.outflow, outflow, 2e-6);
      close(retried.massBalance.rainIn, rainIn, 2e-6);
      close(retried.massBalance.infiltrationLoss, infiltrationLoss, 2e-6);
      close(retried.massBalance.stored, 8 + rainIn - infiltrationLoss - outflow, 2e-6);
      close(retried.massBalance.residual, 0, 2e-6);
    } finally {
      fresh.destroy();
    }
  } finally {
    adaptive.destroy();
  }
});

it('retains every state word on exhaustion and clears trial diagnostics on replay', async () => {
  const device = await getRunoffTestDevice();
  const simulation = buildSimulation(device, {
    width: 2,
    height: 1,
    cellSize: [1, 8],
    depth: [1, -0],
    depthRemainder: [2 ** -27, -0],
    faceDischarge: [-1, 0.5, 2, -0, 3, -4, 1],
    maximumDepth: [1.25, -0],
    momentum: [-0, 0, 0, -0],
    boundary: 'open',
    stepCount: 1,
    maximumIterations: 1,
    maximumRetries: 0,
    settings: {timeStep: 0.11, rainfallRate: 0.2}
  });
  try {
    const initialBits = await simulation.acceptedStateBits();
    const refused = await simulation.run();
    expect(await simulation.acceptedStateBits()).toEqual(initialBits);
    expect(refused.status).toMatchObject({
      complete: 0,
      converged: 0,
      validity: 1,
      rejectionCount: 1,
      iterationCount: 0,
      cflExceeded: 1,
      retryLimitReached: 1,
      iterationLimitReached: 1
    });
    expect(refused.simulatedTime).toBe(0);
    expect(refused.lastTimeStep).toBe(0);
    expect(refused.massBalance).toEqual({
      initialStorage: 8,
      stored: 8,
      rainIn: 0,
      infiltrationLoss: 0,
      outflow: 0,
      residual: 0
    });

    const accepted = await simulation.run({timeStep: 0.04});
    expect(accepted.status).toMatchObject({
      complete: 1,
      cflExceeded: 0,
      rejectionCount: 0,
      retryLimitReached: 0,
      iterationLimitReached: 0
    });
    const acceptedBits = await simulation.acceptedStateBits();
    expect(acceptedBits).not.toEqual(initialBits);

    const invalid = simulation.pack({timeStep: 0.04});
    invalid[RUNOFF_PARAMETER_SLOT.timeStep] = 0;
    const invalidControls = await simulation.run(invalid);
    expect(invalidControls.status).toMatchObject({
      complete: 0,
      validity: 0,
      iterationCount: 0,
      rejectionCount: 0
    });
    expect(await simulation.acceptedStateBits()).toEqual(acceptedBits);
  } finally {
    simulation.destroy();
  }
});

it('publishes checkpoints for zero steps and for a fixed CFL refusal', async () => {
  const device = await getRunoffTestDevice();
  const fixture: Fixture = {
    width: 2,
    height: 1,
    cellSize: [1, 8],
    depth: [1, 0],
    faceDischarge: [0, 0.5, 0, 0, 0, 0, 0],
    stepCount: 0,
    timeStepping: 'fixed',
    settings: {timeStep: 0.11, rainfallRate: 0.2}
  };
  for (const stepCount of [0, 1]) {
    const simulation = buildSimulation(device, {...fixture, stepCount});
    try {
      const checkpoint = await simulation.acceptedStateBits();
      const actual = await simulation.run();
      expect(await simulation.acceptedStateBits()).toEqual(checkpoint);
      expect(actual.status).toMatchObject({
        complete: 1 - stepCount,
        cflExceeded: stepCount,
        validity: 1,
        iterationCount: 0,
        rejectionCount: stepCount,
        retryLimitReached: 0
      });
      expect(actual.simulatedTime).toBe(0);
      expect(actual.massBalance).toEqual({
        initialStorage: 8,
        stored: 8,
        rainIn: 0,
        infiltrationLoss: 0,
        outflow: 0,
        residual: 0
      });
    } finally {
      simulation.destroy();
    }
  }
});

it('refuses to certify nonfinite retained faces and permits the first accepted step to replace them', async () => {
  const device = await getRunoffTestDevice();
  const fixture: Fixture = {
    width: 2,
    height: 1,
    depth: [1, 1],
    faceDischarge: [0, NaN, 0, 0, 0, 0, 0],
    stepCount: 1,
    timeStepping: 'fixed',
    settings: {timeStep: 0.04}
  };
  for (const [stepCount, timeStep] of [
    [0, 0.04],
    [1, 0.2]
  ]) {
    const simulation = buildSimulation(device, {...fixture, stepCount, settings: {timeStep}});
    try {
      const checkpoint = await simulation.acceptedStateBits();
      const retained = await simulation.run();
      expect(retained.status).toMatchObject({
        complete: 0,
        converged: 0,
        validity: 0,
        iterationCount: 0,
        rejectionCount: stepCount,
        iterationLimitReached: stepCount
      });
      expect(Number.isNaN(retained.faceDischarge[1])).toBe(true);
      expect(await simulation.acceptedStateBits()).toEqual(checkpoint);
    } finally {
      simulation.destroy();
    }
  }
  const replaced = await simulate(device, fixture);
  expect(replaced.status).toMatchObject({
    complete: 1,
    converged: 1,
    validity: 1,
    iterationCount: 1
  });
  expect(replaced.faceDischarge.every(Number.isFinite)).toBe(true);
});

it('reports the minimum normal duration at initial selection and on a refused retry', async () => {
  const device = await getRunoffTestDevice();
  const minimumDuration = 2 ** -126;
  const fixture: Fixture = {
    width: 2,
    height: 1,
    depth: [1, 0],
    faceDischarge: [0, -1, 0, 0, 0, 0, 0],
    stepCount: 1,
    maximumIterations: 2,
    maximumRetries: 1
  };
  // The cell estimate is 2*sqrt(g). The wet/dry face signal raises the trial estimate to 3*sqrt(g).
  for (const [courantFactor, rejectionCount] of [
    [2 * minimumDuration, 0],
    [7 * minimumDuration, 1]
  ]) {
    const simulation = buildSimulation(device, {
      ...fixture,
      settings: {timeStep: minimumDuration, courantFactor}
    });
    try {
      const checkpoint = await simulation.acceptedStateBits();
      const actual = await simulation.run();
      expect(actual.status).toMatchObject({
        complete: 0,
        validity: 1,
        iterationCount: 0,
        rejectionCount,
        minimumDurationReached: 1,
        cflExceeded: rejectionCount,
        iterationLimitReached: 0,
        retryLimitReached: 0
      });
      expect(actual.simulatedTime).toBe(0);
      expect(await simulation.acceptedStateBits()).toEqual(checkpoint);
      const recovered = await simulation.run({timeStep: 0.04, courantFactor: 0.5});
      expect(recovered.status).toMatchObject({complete: 1, minimumDurationReached: 0});
    } finally {
      simulation.destroy();
    }
  }
});

it('preserves the committed prefix when a later adaptive trial runs out of slots', async () => {
  const device = await getRunoffTestDevice();
  const fixture: Fixture = {
    width: 2,
    height: 1,
    cellSize: [1, 8],
    depth: [1, 0],
    rainBand: [80, 0],
    faceDischarge: [0, -1, 0, 0, 0, 0, 0],
    stepCount: 2,
    maximumIterations: 2,
    settings: {timeStep: 0.055}
  };
  const adaptive = buildSimulation(device, fixture);
  try {
    const initialBits = await adaptive.acceptedStateBits();
    const prefix = await adaptive.run();
    const firstStep = buildSimulation(device, {
      ...fixture,
      stepCount: 1,
      maximumIterations: 1,
      timeStepping: 'fixed'
    });
    try {
      const fresh = await firstStep.run();
      expect(prefix.status).toMatchObject({
        complete: 0,
        validity: 1,
        iterationCount: 1,
        rejectionCount: 1,
        iterationLimitReached: 1,
        retryLimitReached: 0,
        cflExceeded: 1
      });
      const acceptedBits = await firstStep.acceptedStateBits();
      expect(fresh.status.complete).toBe(1);
      expect(fresh.faceDischarge[1]).toBeGreaterThan(0);
      expect(acceptedBits[4]).not.toEqual(initialBits[4]);
      expect(await adaptive.acceptedStateBits()).toEqual(acceptedBits);
      expect(prefix.massBalance).toEqual(fresh.massBalance);
      expect(prefix.simulatedTime).toBe(fresh.simulatedTime);
      expect(prefix.lastTimeStep).toBe(fresh.lastTimeStep);
    } finally {
      firstStep.destroy();
    }
  } finally {
    adaptive.destroy();
  }
});
