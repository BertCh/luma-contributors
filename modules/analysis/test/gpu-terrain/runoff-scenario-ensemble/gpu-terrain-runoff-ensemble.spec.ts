// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainRunoffEnsembleParameterValues,
  GPUTerrainRunoffEnsemble,
  type GPUTerrainRunoffEnsembleOutput,
  type GPUTerrainRunoffEnsembleWorld
} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/scenario-ensemble/index';
import {GPUTerrainSurfaceRunoff} from '../../../src/gpu-terrain/surface-runoff/gpu-terrain-surface-runoff';
import {GPUTerrainShallowWaterRunoff} from '../../../src/gpu-terrain/surface-runoff/shock-flow/gpu-terrain-shallow-water-runoff';
import {RUNOFF_PARAMETER_SLOT} from '../../../src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getClosedDryFrontStep} from '../shock-flow/shallow-water-runoff-oracle';
import {
  CELL_COUNT,
  FIXTURE_GRID,
  TERRAIN_VALIDITY,
  WORLD_FIXTURES,
  createRunoffSummary,
  createRunoffTerrain,
  createRunoffWorld,
  createShallowWaterWorld,
  packRunoffWorldSettings,
  type RunoffEnsembleTestAllocate
} from './runoff-ensemble-fixture';
import {
  foldRunoffCheckpoints,
  getClosedBasinDepth,
  type RunoffReferenceCheckpoint
} from './runoff-ensemble-reference';

type Solver = 'surface' | 'shallow-water';
type Track = <Resource extends {destroy(): void}>(resource: Resource) => Resource;

function createResourceTracker(onTestFinished: (cleanup: () => void) => void): Track {
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    const failures: unknown[] = [];
    for (const resource of resources.reverse()) {
      try {
        resource.destroy();
      } catch (error) {
        failures.push(error);
      }
    }
    if (failures.length > 0) throw new AggregateError(failures, 'runoff fixture cleanup failed');
  });
  return resource => {
    resources.push(resource);
    return resource;
  };
}

function createFixtureGraph(
  device: Device,
  track: Track,
  grid = FIXTURE_GRID,
  elevation?: readonly number[],
  validity?: readonly number[]
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new WeakMap<GraphDataView, Buffer>();
  const allocate: RunoffEnsembleTestAllocate = (name, format, rows, data) => {
    const buffer = track(createOutputBuffer(device, rows * (format === 'float32x2' ? 2 : 1)));
    if (data !== undefined) buffer.write(data);
    const view = importGraphBuffer(graph, name, buffer, format, rows);
    buffers.set(view, buffer);
    return view;
  };
  const setup = {
    grid,
    elevation: createRunoffTerrain(allocate, grid, elevation, validity),
    timeStepping: 'fixed',
    stepCount: 1
  } as const;
  return {
    graph,
    allocate,
    setup,
    readWords: (view: GraphDataView) => readUint32(buffers.get(view)!),
    readFloats: (view: GraphDataView) => readFloat32(buffers.get(view)!),
    write: (view: GraphDataView, data: Float32Array) => buffers.get(view)!.write(data)
  };
}

type FixtureGraph = ReturnType<typeof createFixtureGraph>;

function makeEnsemble(device: Device, track: Track, solver: Solver, reversed = false) {
  const fixtureGraph = createFixtureGraph(device, track);
  const {graph, allocate, setup} = fixtureGraph;
  const summary = createRunoffSummary(allocate);
  const worldIndices = reversed ? [2, 1, 0] : [0, 1, 2];
  const createWorld = solver === 'surface' ? createRunoffWorld : createShallowWaterWorld;
  const worlds = worldIndices.map(index =>
    createWorld(allocate, FIXTURE_GRID, `world-${index}`, WORLD_FIXTURES[index])
  );
  if (solver === 'surface') {
    graph.add(track(new GPUTerrainRunoffEnsemble({...setup, ...summary, worlds})));
  } else {
    // Every world in this branch was allocated by the shallow-water factory.
    graph.add(
      track(
        new GPUTerrainRunoffEnsemble({
          ...setup,
          ...summary,
          solver,
          worlds: worlds as ReturnType<typeof createShallowWaterWorld>[]
        })
      )
    );
  }
  const compiled = track(graph.compile());
  return {...fixtureGraph, ...summary, worlds, run: () => submitGraph(device, compiled)};
}

function makeIndependentRun(device: Device, track: Track, solver: Solver, index: number) {
  const fixtureGraph = createFixtureGraph(device, track);
  const {graph, allocate, setup} = fixtureGraph;
  let world: GPUTerrainRunoffEnsembleWorld;
  if (solver === 'surface') {
    world = createRunoffWorld(allocate, FIXTURE_GRID, 'native', WORLD_FIXTURES[index]);
    graph.add(new GPUTerrainSurfaceRunoff({...setup, ...world}));
  } else {
    const shallow = createShallowWaterWorld(
      allocate,
      FIXTURE_GRID,
      'native',
      WORLD_FIXTURES[index]
    );
    graph.add(new GPUTerrainShallowWaterRunoff({...setup, ...shallow}));
    world = shallow;
  }
  const compiled = track(graph.compile());
  return {...fixtureGraph, world, run: () => submitGraph(device, compiled)};
}

async function readNativeWords(fixture: FixtureGraph, world: GPUTerrainRunoffEnsembleWorld) {
  const readRecord = async (record: Readonly<Record<string, GraphDataView>>) =>
    Object.fromEntries(
      await Promise.all(
        Object.entries(record).map(async ([name, view]) => [name, await fixture.readWords(view)])
      )
    );
  const {massBalance, ...status} = world.output.status;
  return {
    state: await readRecord(world.state),
    velocityMagnitude: await fixture.readWords(world.output.velocityMagnitude),
    validity: await fixture.readWords(world.output.validity),
    status: await readRecord(status),
    massBalance: await readRecord(massBalance)
  };
}

async function readCheckpoint(
  fixture: FixtureGraph,
  world: GPUTerrainRunoffEnsembleWorld
): Promise<RunoffReferenceCheckpoint> {
  return {
    complete: (await fixture.readWords(world.output.status.complete))[0],
    depth: await fixture.readFloats(world.state.depth),
    depthRemainder: await fixture.readFloats(world.state.depthRemainder),
    validity: await fixture.readWords(world.output.validity)
  };
}

async function readSummary(fixture: FixtureGraph, output: GPUTerrainRunoffEnsembleOutput) {
  return {
    validCount: await fixture.readWords(output.validCount),
    validity: await fixture.readWords(output.validity),
    exceedanceProbability: await fixture.readFloats(output.exceedanceProbability),
    complete: (await fixture.readWords(output.status.complete))[0],
    invalidCount: (await fixture.readWords(output.status.invalidCount))[0]
  };
}

it.for<Solver>(['surface', 'shallow-water'])(
  'preserves independent %s checkpoints and ledger words through refusal, world reversal and replay',
  {timeout: 120000},
  async (solver, {onTestFinished}) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const track = createResourceTracker(onTestFinished);
    const forward = makeEnsemble(device, track, solver);
    const reversed = makeEnsemble(device, track, solver, true);
    const independent = WORLD_FIXTURES.map((_, index) =>
      makeIndependentRun(device, track, solver, index)
    );
    const refusedWorld = forward.worlds[2];
    const refusedCheckpoint = (await readNativeWords(forward, refusedWorld)).state;

    const checkIndependentAgreement = async (threshold: number) => {
      const references = [];
      for (const [index, native] of independent.entries()) {
        const expected = await readNativeWords(native, native.world);
        expect(await readNativeWords(forward, forward.worlds[index])).toEqual(expected);
        expect(await readNativeWords(reversed, reversed.worlds[2 - index])).toEqual(expected);
        references.push(await readCheckpoint(native, native.world));
      }
      const expected = foldRunoffCheckpoints(references, CELL_COUNT, threshold);
      expect(await readSummary(forward, forward.output)).toEqual(expected);
      expect(await readSummary(reversed, reversed.output)).toEqual(expected);
      return references;
    };

    forward.run();
    reversed.run();
    for (const native of independent) native.run();

    const checkpoints = await checkIndependentAgreement(0.375);
    expect(checkpoints.map(world => world.complete)).toEqual([1, 1, 0]);
    for (const [index, expectedDepth] of [
      getClosedBasinDepth(0.5, 1 / 32, 2, 0),
      getClosedBasinDepth(0.375, 1 / 32, 0.5, 0.5)
    ].entries()) {
      expect(checkpoints[index].depth.slice(0, 2)).toEqual([expectedDepth, expectedDepth]);
      expect(checkpoints[index].depthRemainder.slice(0, 2)).toEqual([0, 0]);
      expect(checkpoints[index].validity).toEqual(TERRAIN_VALIDITY);
    }
    expect(await readNativeWords(forward, refusedWorld)).toMatchObject({
      state: refusedCheckpoint,
      status: {complete: [0], validity: [1], cflExceeded: [1], iterationCount: [0]}
    });
    expect(await forward.readFloats(refusedWorld.output.status.massBalance.rainIn)).toEqual([0]);
    expect(await forward.readFloats(refusedWorld.output.status.massBalance.stored)).toEqual([8]);
    expect(await readSummary(forward, forward.output)).toEqual({
      validCount: [2, 2, 0],
      validity: [1, 1, 0],
      exceedanceProbability: [0.5, 0.5, NaN],
      complete: 0,
      invalidCount: 1
    });

    // Reuse the same programs and checkpoints. The first world's new depth is exactly the new
    // threshold. Giving the refused world a stable step restores its vote for the first cell.
    const replayThreshold = 0.625;
    const recoveredSettings = packRunoffWorldSettings({timeStep: 1 / 32});
    forward.write(refusedWorld.parameters, recoveredSettings);
    reversed.write(reversed.worlds[0].parameters, recoveredSettings);
    independent[2].write(independent[2].world.parameters, recoveredSettings);
    for (const ensemble of [forward, reversed]) {
      ensemble.write(
        ensemble.depthThreshold,
        getGPUTerrainRunoffEnsembleParameterValues(replayThreshold)
      );
      ensemble.run();
    }
    for (const native of independent) native.run();
    const replay = await checkIndependentAgreement(replayThreshold);
    expect(replay[0].depth.slice(0, 2)).toEqual([0.625, 0.625]);
    expect(replay.map(world => world.complete)).toEqual([1, 1, 1]);
    expect((await readNativeWords(forward, refusedWorld)).status.cflExceeded).toEqual([0]);
    expect(await readSummary(forward, forward.output)).toEqual({
      validCount: [3, 3, 0],
      validity: [1, 1, 0],
      exceedanceProbability: [Math.fround(1 / 3), 0, NaN],
      complete: 1,
      invalidCount: 0
    });

    // A wholly refused frame must erase the previous denominator and result.
    const invalidSettings = packRunoffWorldSettings(WORLD_FIXTURES[0].settings);
    invalidSettings[RUNOFF_PARAMETER_SLOT.timeStep] = 0;
    for (const world of forward.worlds) forward.write(world.parameters, invalidSettings);
    forward.run();
    expect(await readSummary(forward, forward.output)).toEqual({
      validCount: [0, 0, 0],
      validity: [0, 0, 0],
      exceedanceProbability: [NaN, NaN, NaN],
      complete: 0,
      invalidCount: 3
    });
  }
);

it('preserves sub-ulp depth comparisons and republishes validity for a bad threshold', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const fixture = createFixtureGraph(device, track, FIXTURE_GRID, undefined, [1, 1, 1]);
  const {graph, allocate, setup} = fixture;
  const world = createRunoffWorld(allocate, FIXTURE_GRID, 'diagnostic', {
    depth: [1, 1, 1],
    depthRemainder: [2 ** -25, 0, -(2 ** -25)],
    settings: {timeStep: 1 / 32}
  });
  const summary = createRunoffSummary(allocate, 1);
  graph.add(
    track(new GPUTerrainRunoffEnsemble({...setup, ...summary, stepCount: 0, worlds: [world]}))
  );
  const compiled = track(graph.compile());

  submitGraph(device, compiled);
  const checkpoint = await readCheckpoint(fixture, world);
  expect(checkpoint.complete).toBe(1);
  const expected = foldRunoffCheckpoints([checkpoint], CELL_COUNT, 1);
  expect(expected.exceedanceProbability).toEqual([1, 0, 0]);
  expect(await readSummary(fixture, summary.output)).toEqual(expected);
  fixture.write(summary.depthThreshold, Float32Array.of(NaN));
  submitGraph(device, compiled);
  expect(await readSummary(fixture, summary.output)).toEqual(
    foldRunoffCheckpoints([checkpoint], CELL_COUNT, NaN)
  );
}, 60000);

it('retains a refused world’s accepted prefix without counting it in the fold', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const fixture = createFixtureGraph(device, track);
  const {graph, allocate, setup} = fixture;
  const low = {depth: [0.125, 0.125, 0], settings: {timeStep: 0.125}};
  // At h = 0.125 m the fixed step fits the CFL bound. The first accepted step adds 2 m
  // everywhere in the basin. At h = 2.125 m the same step exceeds the CFL bound.
  const high = {...low, settings: {...low.settings, rainfallRate: 16}};
  const accepted = createShallowWaterWorld(allocate, FIXTURE_GRID, 'accepted', low);
  const refused = createShallowWaterWorld(allocate, FIXTURE_GRID, 'committed-prefix', high);
  const summary = createRunoffSummary(allocate, 1);
  graph.add(
    track(
      new GPUTerrainRunoffEnsemble({
        ...setup,
        ...summary,
        solver: 'shallow-water',
        stepCount: 2,
        worlds: [refused, accepted]
      })
    )
  );
  const compiled = track(graph.compile());

  const native = createFixtureGraph(device, track);
  const firstStep = createShallowWaterWorld(native.allocate, FIXTURE_GRID, 'first-step', high);
  native.graph.add(new GPUTerrainShallowWaterRunoff({...native.setup, ...firstStep}));
  const nativeCompiled = track(native.graph.compile());
  submitGraph(device, compiled);
  submitGraph(device, nativeCompiled);

  const prefix = await readNativeWords(fixture, refused);
  const independent = await readNativeWords(native, firstStep);
  expect(prefix.state).toEqual(independent.state);
  expect(prefix.massBalance).toEqual(independent.massBalance);
  expect(prefix.status).toMatchObject({
    complete: [0],
    validity: [1],
    iterationCount: [1],
    rejectionCount: [1],
    cflExceeded: [1]
  });
  expect(prefix.status.simulatedTime).toEqual(independent.status.simulatedTime);
  expect(prefix.status.lastTimeStep).toEqual(independent.status.lastTimeStep);
  expect(await fixture.readFloats(refused.state.depth)).toEqual([2.125, 2.125, 0]);
  expect(await fixture.readFloats(refused.output.status.massBalance.rainIn)).toEqual([32]);
  expect(await readSummary(fixture, summary.output)).toEqual({
    validCount: [1, 1, 0],
    validity: [1, 1, 0],
    exceedanceProbability: [0, 0, NaN],
    complete: 0,
    invalidCount: 1
  });
}, 60000);

it('uses the ensemble grid even when a world supplies different packed geometry', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const fixture = createFixtureGraph(device, track);
  const {graph, allocate, setup} = fixture;
  const initial = {depth: [1, 1, 0], settings: {timeStep: 1 / 32}};
  const first = createRunoffWorld(allocate, FIXTURE_GRID, 'matching-geometry', initial);
  const second = createRunoffWorld(allocate, FIXTURE_GRID, 'mismatched-geometry', initial);
  const otherGeometry = packRunoffWorldSettings({...initial.settings, rainfallRate: 2});
  otherGeometry.set([2, 8, 80, 72]);
  fixture.write(second.parameters, otherGeometry);
  const summary = createRunoffSummary(allocate, 1);
  graph.add(track(new GPUTerrainRunoffEnsemble({...setup, ...summary, worlds: [first, second]})));
  const compiled = track(graph.compile());
  submitGraph(device, compiled);

  // Both worlds start with 2 × 8 m² × 1 m. Rain adds 1 m³ only to the second world.
  for (const world of [first, second]) {
    expect(await fixture.readFloats(world.output.status.massBalance.initialStorage)).toEqual([16]);
  }
  expect(await fixture.readFloats(first.output.status.massBalance.stored)).toEqual([16]);
  expect(await fixture.readFloats(second.output.status.massBalance.stored)).toEqual([17]);
  expect(await fixture.readFloats(second.parameters)).toEqual(Array.from(otherGeometry));
  expect(await readSummary(fixture, summary.output)).toEqual({
    validCount: [2, 2, 0],
    validity: [1, 1, 0],
    exceedanceProbability: [0.5, 0.5, NaN],
    complete: 1,
    invalidCount: 0
  });
}, 60000);

it('blocks flux at a shared sill and uses updated elevations on replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const fixture = createFixtureGraph(device, track, FIXTURE_GRID, [0, 2, 0]);
  const {graph, allocate, setup} = fixture;
  const duration = 1 / 32;
  const reservoirDepths = [1, 0.5];
  const worlds = reservoirDepths.map((depth, index) =>
    createShallowWaterWorld(allocate, FIXTURE_GRID, `sill-world-${index}`, {
      depth: [depth, 0, 0],
      settings: {timeStep: duration}
    })
  );
  const summary = createRunoffSummary(allocate, 0);
  graph.add(
    track(
      new GPUTerrainRunoffEnsemble({
        ...setup,
        ...summary,
        solver: 'shallow-water',
        worlds
      })
    )
  );
  const compiled = track(graph.compile());
  submitGraph(device, compiled);
  for (const [index, world] of worlds.entries()) {
    expect(await fixture.readWords(world.output.status.complete)).toEqual([1]);
    expect(await fixture.readFloats(world.state.depth)).toEqual([reservoirDepths[index], 0, 0]);
    expect((await fixture.readFloats(world.state.faceDischarge))[1]).toBe(0);
  }
  expect((await readSummary(fixture, summary.output)).exceedanceProbability).toEqual([1, 0, NaN]);

  fixture.write(setup.elevation.storage.values, Float32Array.of(0, 0, 0));
  submitGraph(device, compiled);
  for (const [index, world] of worlds.entries()) {
    const reference = getClosedDryFrontStep(reservoirDepths[index], 1, duration);
    const discharge = (await fixture.readFloats(world.state.faceDischarge))[1];
    const downstreamDepth = (await fixture.readFloats(world.state.depth))[1];
    expect(Math.abs(discharge - 8 * reference.unitDischarge)).toBeLessThanOrEqual(2e-6);
    expect(Math.abs(downstreamDepth - reference.depth[1])).toBeLessThanOrEqual(2e-6);
  }
  expect((await readSummary(fixture, summary.output)).exceedanceProbability).toEqual([1, 1, NaN]);
}, 60000);

it('retains a world’s halved adaptive step alongside an immediate acceptance', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [1, 8]});
  const fixture = createFixtureGraph(device, track, grid, undefined, [1, 1]);
  const {graph, allocate, setup} = fixture;
  const initial = {
    depth: [1, 0],
    settings: {timeStep: 0.11, rainfallRate: 0.2, infiltrationRate: 0.05}
  };
  const duration = Math.fround(Math.fround(initial.settings.timeStep) / 2);
  const shortStep = {...initial, settings: {...initial.settings, timeStep: duration}};
  const retried = createShallowWaterWorld(allocate, grid, 'retried', initial);
  const immediate = createShallowWaterWorld(allocate, grid, 'immediate', shortStep);
  const summary = createRunoffSummary(allocate, 0.5, 2);
  graph.add(
    track(
      new GPUTerrainRunoffEnsemble({
        ...setup,
        ...summary,
        solver: 'shallow-water',
        boundary: 'open',
        timeStepping: 'adaptive',
        maximumIterations: 2,
        maximumRetries: 1,
        worlds: [retried, immediate]
      })
    )
  );
  const compiled = track(graph.compile());

  const native = createFixtureGraph(device, track, grid, undefined, [1, 1]);
  const fresh = createShallowWaterWorld(native.allocate, grid, 'fresh', shortStep);
  native.graph.add(new GPUTerrainShallowWaterRunoff({...native.setup, ...fresh, boundary: 'open'}));
  const nativeCompiled = track(native.graph.compile());
  submitGraph(device, compiled);
  submitGraph(device, nativeCompiled);

  const nativeWords = await readNativeWords(native, fresh);
  for (const [world, rejections] of [
    [retried, 1],
    [immediate, 0]
  ] as const) {
    const words = await readNativeWords(fixture, world);
    expect(words.state).toEqual(nativeWords.state);
    expect(words.massBalance).toEqual(nativeWords.massBalance);
    expect(words.status).toMatchObject({
      complete: [1],
      rejectionCount: [rejections],
      iterationCount: [1],
      cflExceeded: [0]
    });
    expect(await fixture.readFloats(world.output.status.lastTimeStep)).toEqual([duration]);
    const reference = getClosedDryFrontStep(1, 1, duration);
    const expectedOutflow = 10 * reference.unitDischarge * duration;
    const [outflow] = await fixture.readFloats(world.output.status.massBalance.outflow);
    expect(Math.abs(outflow - expectedOutflow)).toBeLessThanOrEqual(2e-6);
  }
  expect(await readSummary(fixture, summary.output)).toEqual({
    validCount: [2, 2],
    validity: [1, 1],
    exceedanceProbability: [1, 0],
    complete: 1,
    invalidCount: 0
  });
}, 60000);
