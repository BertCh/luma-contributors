// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it, onTestFinished} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainRockfallEnsemble,
  type GPUTerrainRockfallEnsembleProps
} from '../../../src/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble';
import {getRockfallCommandNodes} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-nodes';
import {
  captureRockfallSettings,
  cookRockfallDem,
  getRockfallBasis,
  getRockfallParameterValues
} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeRockfallFixture} from './rockfall-ensemble-fixture';
import {
  computeRockfallRasterReference,
  getBallisticRockfallSamples,
  type RockfallReferenceSample
} from './rockfall-ensemble-oracle';

const UNIT_GRID: GPURasterMetadata = {
  width: 7,
  height: 4,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};

type Fixture = ReturnType<typeof makeRockfallFixture>;
type Result = Awaited<ReturnType<Fixture['read']>>;
type NativeCase = Pick<
  GPUTerrainRockfallEnsembleProps,
  'releaseZones' | 'maximumIterations' | 'settings'
> & {
  grid?: GPURasterMetadata;
  heights?: readonly number[];
  mask?: readonly number[];
};

async function withNativeEnsemble(
  scenario: NativeCase,
  check: (
    actual: Result,
    ensemble: GPUTerrainRockfallEnsemble,
    replay: () => Promise<Result>
  ) => Promise<void> | void
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device, scenario.grid ?? UNIT_GRID);
  onTestFinished(() => fixture.destroy());
  const {graph, props} = fixture;
  const count = props.grid.width * props.grid.height;
  fixture.elevation.write(scenario.heights ?? Array<number>(count).fill(0));
  fixture.mask.write(scenario.mask ?? Array<number>(count).fill(1));
  props.releaseZones = scenario.releaseZones;
  props.maximumIterations = scenario.maximumIterations;
  props.settings = scenario.settings;
  const ensemble = await GPUTerrainRockfallEnsemble.create(graph, props);
  onTestFinished(() => ensemble.destroy());
  graph.add(ensemble);
  const application = await graph.compileAsync();
  onTestFinished(() => application.destroy());
  const replay = () => {
    submitGraph(device, application);
    return fixture.read();
  };
  await check(await replay(), ensemble, replay);
}

function motionBuffer(device: Device, words: Float32Array) {
  const buffer = device.createBuffer({
    data: words,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  onTestFinished(() => buffer.destroy());
  return buffer;
}

async function runPrescribedTrajectory(
  grid: GPURasterMetadata,
  trajectory: readonly RockfallReferenceSample[],
  options: {radius: number; timeStep?: number; mask?: readonly number[]; inertia: number}
): Promise<Result> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device, grid);
  onTestFinished(() => fixture.destroy());
  const {graph} = fixture;
  const basis = getRockfallBasis('prescribed-rockfall', grid);
  const settings = captureRockfallSettings(
    'prescribed-rockfall',
    {
      mass: 2,
      radius: options.radius,
      timeStep: options.timeStep,
      sleepAfter: 0
    },
    basis
  );
  const dem = cookRockfallDem(
    'prescribed-rockfall',
    grid,
    basis,
    new Float32Array(grid.width * grid.height),
    options.mask && Uint32Array.from(options.mask),
    undefined
  );
  const values = getRockfallParameterValues(basis, settings, dem, options.inertia);
  const parameters = new GPUParameterBuffer(device, {
    id: 'prescribed-parameters',
    format: 'float32',
    length: values.length,
    values
  });
  onTestFinished(() => parameters.destroy());
  const frames = trajectory.map(frame => {
    const position = motionBuffer(
      device,
      Float32Array.of(...frame.position, options.radius, 0, 0, 0, 0)
    );
    const velocity = motionBuffer(device, Float32Array.of(...frame.velocity, 0.5, 0, 0, 0, 0));
    const spin = motionBuffer(device, Float32Array.of(...(frame.spin ?? [0, 0, 0]), 0, 0, 0, 0, 0));
    return [position, velocity, spin] as const;
  });
  // The first frame buffers are already populated and serve as the reusable destinations.
  const working = frames[0];
  const sleep = motionBuffer(device, new Float32Array(8));
  graph.add(
    getRockfallCommandNodes(graph, {
      id: 'prescribed',
      width: grid.width,
      height: grid.height,
      realizationCount: 1,
      maximumIterations: frames.length - 1,
      visitationWordsPerCell: 1,
      output: fixture.props.output,
      parameters: parameters.importToGraph(graph),
      motion: {
        positions: importGraphBuffer(graph, 'prescribed-positions', working[0], 'float32x4', 2),
        velocities: importGraphBuffer(graph, 'prescribed-velocities', working[1], 'float32x4', 2),
        angularVelocities: importGraphBuffer(graph, 'prescribed-spin', working[2], 'float32x4', 2),
        sleepStates: importGraphBuffer(graph, 'prescribed-sleep', sleep, 'float32x4', 2)
      },
      physicsStep: {
        workload: {commandCount: 3},
        encode: (encoder, step) => {
          for (const [column, source] of frames[step].entries()) {
            encoder.copyBufferToBuffer({
              sourceBuffer: source,
              destinationBuffer: working[column],
              size: 32
            });
          }
        }
      }
    })
  );
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled);
  return fixture.read();
}

it('withholds energy from a step that tunnels through the flat DEM', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [{cells: [8], realizationCount: 1}],
      maximumIterations: 3,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 0.125,
        initialVelocity: [0, 0, -4],
        gravity: 8,
        timeStep: 0.125,
        damping: 0
      }
    },
    actual => {
      // Center z goes from 0.25 to -0.375. Release energy is 16 J. The 25 J
      // underground endpoint must never contribute, even to the already visited launch cell.
      expect(actual.maximumKineticEnergy[8]).toBe(16);
      expect(actual.passageCounts[8]).toBe(1);
      expect(actual.stoppingCounts[8]).toBe(0);
      expect(actual.status).toMatchObject({
        complete: 0,
        converged: 0,
        unresolvedCount: 1,
        iterationCount: 1,
        iterationLimitReached: 0
      });
    }
  );
}, 60_000);

it('traverses each crossed cell when one accepted step moves three columns', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [{cells: [8], realizationCount: 1}],
      maximumIterations: 1,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 1,
        initialVelocity: [12, 0, 0],
        gravity: 0,
        timeStep: 0.25,
        damping: 0
      }
    },
    actual => {
      expect(actual.passageCounts.slice(7, 14)).toEqual([0, 1, 1, 1, 1, 0, 0]);
      expect(actual.reachProbability.slice(7, 14)).toEqual([0, 1, 1, 1, 1, 0, 0]);
      expect(actual.maximumKineticEnergy.slice(7, 14)).toEqual([0, 144, 144, 144, 144, 0, 0]);
    }
  );
}, 60_000);

it('stops the observed segment at a missing cell between two valid endpoints', async () => {
  const validity = Array<number>(28).fill(1);
  validity[9] = 0;
  const path = getBallisticRockfallSamples([1, 1, 1], [12, 0, 0], 0.25, 1);
  const actual = await runPrescribedTrajectory(UNIT_GRID, path, {
    radius: 0.125,
    inertia: 0.0125,
    mask: validity
  });
  const expected = computeRockfallRasterReference(UNIT_GRID, validity, [path], 1, 2, 0.125);
  expect(actual.passageCounts.slice(7, 14)).toEqual([0, 1, 0, 0, 0, 0, 0]);
  expect(actual.passageCounts).toEqual(expected.passageCounts);
  expect(actual.maximumKineticEnergy).toEqual(expected.maximumKineticEnergy);
  expect(actual.status).toEqual(expected.status);
  expect(actual.status).toMatchObject({complete: 0, unresolvedCount: 1, iterationLimitReached: 0});
}, 60_000);

it('detects a missing 00–11 triangle even when both center positions round to valid cell zero', async () => {
  const grid = {...UNIT_GRID, width: 2, height: 2};
  const validity = [1, 1, 0, 1];
  const path = getBallisticRockfallSamples([0, 0, 1], [0.8, 1.6, 0], 0.25, 1);
  const actual = await runPrescribedTrajectory(grid, path, {
    radius: 0.125,
    inertia: 0.0125,
    mask: validity
  });
  const expected = computeRockfallRasterReference(grid, validity, [path], 1, 2, 0.125);
  expect(actual.passageCounts).toEqual([1, 0, 0, 0]);
  expect(actual.status).toEqual(expected.status);
  expect(actual.status).toMatchObject({
    complete: 0,
    converged: 0,
    unresolvedCount: 1,
    invalidCount: 0,
    iterationLimitReached: 0
  });
}, 60_000);

it('publishes unresolved output when a single step exceeds the bounded cell walk', async () => {
  const grid = {...UNIT_GRID, width: 260, height: 2};
  const path = getBallisticRockfallSamples([1, 1, 1], [1000, 0, 0], 0.25, 1);
  const actual = await runPrescribedTrajectory(grid, path, {radius: 0.125, inertia: 0.0125});
  expect(actual.passageCounts.reduce((total, count) => total + count, 0)).toBe(1);
  expect(actual.passageCounts[261]).toBe(1);
  expect(actual.status).toMatchObject({complete: 0, unresolvedCount: 1, iterationLimitReached: 0});
}, 60_000);

it('keeps an unsupported quiet sphere advancing under Earth gravity', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [{cells: [8], realizationCount: 1}],
      maximumIterations: 2,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 2,
        gravity: 9.81,
        timeStep: 1 / 256,
        sleepAfter: 1 / 256,
        damping: 0
      }
    },
    actual => {
      expect(actual.stoppingCounts[8]).toBe(0);
      expect(actual.status).toMatchObject({
        complete: 0,
        unresolvedCount: 1,
        iterationCount: 2,
        iterationLimitReached: 1
      });
      expect(Number.isFinite(actual.maximumKineticEnergy[8])).toBe(true);
      expect(actual.maximumKineticEnergy[8]).toBeCloseTo(((2 * 9.81) / 256) ** 2, 6);
    }
  );
}, 60_000);

it('exposes native rejected steps when contact traversal rolls back a quiet pose', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [{cells: [8], realizationCount: 1}],
      maximumIterations: 3,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 0,
        gravity: 0,
        damping: 0,
        timeStep: 0.125,
        sleepAfter: 0.125,
        maximumTerrainTestsPerPair: 1
      }
    },
    async (actual, ensemble) => {
      expect(actual.stoppingCounts[8]).toBe(0);
      expect(actual.status).toMatchObject({complete: 0, unresolvedCount: 1});
      const solver = await ensemble.readSolverStatus();
      expect(solver.instances[0]).toMatchObject({acceptedSteps: 0, sharedFailure: true});
      expect(solver.instances[0].rejectedSteps).toBeGreaterThan(0);
    }
  );
}, 60_000);

it('retires an exited world from native solver participation well before the budget', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [{cells: [8], realizationCount: 1}],
      maximumIterations: 100,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 2,
        initialVelocity: [40, 0, 0],
        gravity: 0,
        timeStep: 0.25,
        damping: 0
      }
    },
    async (actual, ensemble) => {
      expect(actual.status).toMatchObject({
        complete: 1,
        converged: 1,
        unresolvedCount: 0,
        iterationCount: 1,
        iterationLimitReached: 0
      });
      expect(actual.passageCounts.slice(7, 14)).toEqual([0, 1, 1, 1, 1, 1, 1]);
      const solver = await ensemble.readSolverStatus();
      expect(solver.activeInstances).toBe(0);
      expect(solver.instances[0].acceptedSteps).toBeGreaterThanOrEqual(1);
      expect(solver.instances[0].acceptedSteps).toBeLessThanOrEqual(2);
    }
  );
}, 90_000);

it('marks the reported float32 pose stall unresolved instead of counting completed runout', async () => {
  const grid: GPURasterMetadata = {
    ...UNIT_GRID,
    width: 65_544,
    height: 3,
    affine: [0.125, 0, 0, 0, 1, 0]
  };
  const timeStep = 1 / 256;
  const releaseColumn = 65_536;
  const position = [8_192, 1, 1] as const;
  const velocity = [0.1, 0, 0] as const;
  expect(Math.fround(position[0] + velocity[0] * timeStep)).toBe(position[0]);
  expect((position[0] + 161 * velocity[0] * timeStep) / 0.125).toBeGreaterThan(releaseColumn + 0.5);
  const actual = await runPrescribedTrajectory(
    grid,
    [
      {position, velocity},
      {position, velocity}
    ],
    {radius: 0.05, timeStep, inertia: 0.002}
  );
  expect(actual.passageCounts[grid.width + releaseColumn + 1]).toBe(0);
  expect(actual.status).toMatchObject({
    complete: 0,
    unresolvedCount: 1,
    invalidCount: 1,
    iterationCount: 1,
    iterationLimitReached: 0
  });
}, 60_000);

it('uses seeded draws across a multi-cell zone with an independently fixed histogram', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [{cells: [8, 9, 10, 11], realizationCount: 2}],
      maximumIterations: 0,
      settings: {mass: 2, radius: 0.125, seed: 0}
    },
    actual => {
      // The committed independent counter-stream goldens give words 0xad5b7105 and
      // 0xfb14f089 for seed 0, scenarios 0 and 1, with every address coordinate zero.
      // The two most significant bits select slots 2 and 3 of the four release cells.
      expect(actual.passageCounts.slice(8, 12)).toEqual([0, 0, 1, 1]);
      expect(actual.reachProbability.slice(8, 12)).toEqual([0, 0, 0.5, 0.5]);
      expect(actual.status).toMatchObject({iterationCount: 0, unresolvedCount: 2});
    }
  );
}, 60_000);

it('gains downslope energy on a frictionless sloped height field', async () => {
  const slope = -0.25;
  await withNativeEnsemble(
    {
      heights: Array.from({length: 28}, (_, cell) => slope * (cell % UNIT_GRID.width)),
      releaseZones: [{cells: [8], realizationCount: 1}],
      maximumIterations: 12,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 0,
        gravity: 2,
        timeStep: 1 / 32,
        restitution: 0,
        friction: 0,
        damping: 0,
        sleepAfter: 0
      }
    },
    actual => {
      const time = 12 / 32;
      const tangentialSpeed = (2 * time * Math.abs(slope)) / Math.hypot(1, slope);
      // The ideal sliding sphere has E≈0.033 J. Allow discrete contact transients,
      // and exclude both a stationary flat-height substitution and unopposed free fall (0.56 J).
      expect(Number.isFinite(actual.maximumKineticEnergy[8])).toBe(true);
      expect(actual.maximumKineticEnergy[8]).toBeGreaterThan(tangentialSpeed ** 2 / 3);
      expect(actual.maximumKineticEnergy[8]).toBeLessThan(3 * tangentialSpeed ** 2);
      expect(actual.passageCounts[8]).toBe(1);
      expect(actual.status).toMatchObject({unresolvedCount: 1, iterationLimitReached: 1});
    }
  );
}, 60_000);

it('counts GPU re-entry twice and one distinct visit, and publishes rotational energy', async () => {
  const path: RockfallReferenceSample[] = [
    {position: [1, 1, 1], velocity: [0, 0, 0]},
    {position: [2, 1, 1], velocity: [0, 0, 0]},
    {position: [1, 1, 1], velocity: [0, 0, 0], spin: [0, 20, 0]}
  ];
  const actual = await runPrescribedTrajectory(UNIT_GRID, path, {radius: 0.25, inertia: 0.05});
  expect(actual.passageCounts.slice(8, 10)).toEqual([2, 1]);
  expect(actual.reachProbability.slice(8, 10)).toEqual([1, 1]);
  // At A, 0.5 * 0.05 * 20² = 10 J. B's return interval sees a maximum of 5 J.
  expect(actual.maximumKineticEnergy[8]).toBeCloseTo(10, 5);
  expect(actual.maximumKineticEnergy[9]).toBeCloseTo(5, 5);
}, 60_000);

it('resets one seeded realization while its peer retains pose and accepted-step history', async () => {
  await withNativeEnsemble(
    {
      releaseZones: [
        {cells: [8], realizationCount: 1},
        {cells: [10], realizationCount: 1}
      ],
      maximumIterations: 1,
      settings: {
        mass: 2,
        radius: 0.125,
        releaseHeight: 1,
        initialVelocity: [4, 0, 0],
        gravity: 0,
        timeStep: 0.25,
        damping: 0
      }
    },
    async (first, ensemble, replay) => {
      expect(first.passageCounts.slice(7, 14)).toEqual([0, 1, 1, 1, 1, 0, 0]);
      await expect(ensemble.resetInstance(2)).rejects.toThrow(/resetInstance instance.*\[0, 1\]/);
      await ensemble.resetInstance(1);
      const afterReset = await ensemble.readSolverStatus();
      expect(afterReset.instances.map(world => world.acceptedSteps)).toEqual([1, 0]);
      const second = await replay();
      expect(second.passageCounts.slice(7, 14)).toEqual([0, 0, 1, 2, 1, 0, 0]);
      const afterReplay = await ensemble.readSolverStatus();
      expect(afterReplay.instances.map(world => world.acceptedSteps)).toEqual([2, 1]);
    }
  );
}, 60_000);
