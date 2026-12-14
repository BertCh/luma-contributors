// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {GPUEnsembleCMAES} from '../../../src/analysis-core/cma-es/index';
import {getCoreDefaultBuffer} from '../../../src/analysis-core/graph-support/buffer-identity';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUMultilevelMonteCarloParameterValues} from '../../../src/analysis-core/multilevel-monte-carlo/index';
import {
  GPUTerrainSurfaceRunoff,
  getGPUTerrainSurfaceRunoffParameterValues
} from '../../../src/gpu-terrain/surface-runoff/index';
import {
  createGPUTerrainRunoffCMAESModel,
  GPUTerrainRunoffMultilevelMonteCarlo,
  type GPUTerrainRunoffCMAESScenario,
  type GPUTerrainRunoffObservation
} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  EXPECTED_VOLUMES,
  makeForcingFixture,
  makeMonteCarloFixture,
  makeRunoffLevelFixture,
  PATH_COUNT,
  SCENARIO_OFFSET,
  SEED,
  type RunoffLevelFixtureOptions,
  type RunoffTestAllocate
} from './runoff-scenario-fixture';
import {
  getClosedBasinLedger,
  getPairOfSamplesMoments,
  getRunoffTestRainfall,
  getVolumeObjective,
  INFILTRATION_RATE
} from './runoff-scenario-reference';

type TrackResource = <Resource extends {destroy(): void}>(resource: Resource) => Resource;

function createResourceTracker(onTestFinished: (cleanup: () => void) => void): TrackResource {
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  return resource => {
    resources.push(resource);
    return resource;
  };
}

function createAllocator<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  track: TrackResource
): RunoffTestAllocate {
  return (name, format, length, values) => {
    const byteOffset = ['forcing', 'responses', 'monte-carlo-parameters'].includes(name) ? 4 : 0;
    const buffer = track(createOutputBuffer(graph.device, length + byteOffset / 4));
    buffer.write(new Uint32Array(length + byteOffset / 4).fill(0xdeadbeef));
    if (values) buffer.write(values, byteOffset);
    return graph.createDataView(
      graph.importBuffer({id: name, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
      {format, length, byteOffset}
    );
  };
}

function readFloats(view: GraphDataView<'float32'>) {
  return readPackedBuffer(
    getCoreDefaultBuffer(view.buffer.defaultBuffer!),
    view.byteOffset,
    'float32',
    view.length
  );
}

function readWords(view: GraphDataView) {
  return readPackedBuffer(
    getCoreDefaultBuffer(view.buffer.defaultBuffer!),
    view.byteOffset,
    'uint32',
    view.length
  );
}

function writeView(view: GraphDataView, values: Float32Array | Uint32Array) {
  getCoreDefaultBuffer(view.buffer.defaultBuffer!).write(values, view.byteOffset);
}

function expectClose(actual: number, expected: number, tolerance = 2e-6) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

/** Uses plain solver nodes with host-prepared rainfall and explicitly dry state before submission. */
function createIndependentRun(
  device: Device,
  track: TrackResource,
  fine: boolean,
  stepCounts: readonly number[],
  options: RunoffLevelFixtureOptions = {}
) {
  const graph = new GPUCommandGraph(device);
  const level = makeRunoffLevelFixture(
    createAllocator(graph, track),
    'individual',
    fine,
    stepCounts,
    options
  );
  for (const [index, observation] of level.observations.entries()) {
    graph.add(
      new GPUTerrainSurfaceRunoff({
        ...observation,
        id: `individual-${index}`,
        grid: level.grid,
        elevation: level.elevation,
        boundary: level.boundary,
        timeStepping: 'fixed',
        parameters: level.parameters
      })
    );
  }
  const compiled = track(graph.compile());
  return {
    observations: level.observations,
    async run(rainfallRate: number) {
      for (const {state} of level.observations) {
        for (const view of Object.values(state)) writeView(view, new Float32Array(view.length));
      }
      writeView(
        level.parameters,
        getGPUTerrainSurfaceRunoffParameterValues(
          {
            timeStep: level.timeStep,
            rainfallRate,
            infiltrationRate: options.infiltrationRate ?? INFILTRATION_RATE,
            courantFactor: options.courantFactor ?? 1,
            manningRoughness: options.manningRoughness
          },
          level.grid
        )
      );
      submitGraph(device, compiled);
      return Promise.all(
        level.observations.map(async ({output}) => {
          const [stored] = await readFloats(output.status.massBalance.stored);
          const [complete] = await readWords(output.status.complete);
          return {stored, complete};
        })
      );
    }
  };
}

async function readObservationWords(observation: GPUTerrainRunoffObservation) {
  const {state, output} = observation;
  const {massBalance, ...status} = output.status;
  return Promise.all(
    [
      ...Object.values(state),
      output.velocityMagnitude,
      output.validity,
      ...Object.values(status),
      ...Object.values(massBalance)
    ].map(readWords)
  );
}

function createOptimizer(
  device: Device,
  track: TrackResource,
  populationSize: number,
  options: {
    stepCounts?: readonly number[];
    level?: RunoffLevelFixtureOptions;
    maximumIterations?: number;
  } = {}
) {
  const {stepCounts = [1, 2], level, maximumIterations = 1} = options;
  let workspace: GPUTerrainRunoffCMAESScenario | undefined;
  const addModelNodes = createGPUTerrainRunoffCMAESModel(graph => {
    const allocate = createAllocator(graph, track);
    workspace = {
      level: makeRunoffLevelFixture(allocate, 'cma-es', false, stepCounts, level),
      forcing: makeForcingFixture(allocate),
      observedVolume: allocate('observed-volume', 'float32', 2, Float32Array.from(EXPECTED_VOLUMES))
    };
    return workspace;
  }, SEED);
  const batch = {
    parameters: track(createOutputBuffer(device, populationSize)),
    seed: track(createOutputBuffer(device, 1)),
    scores: track(createOutputBuffer(device, populationSize))
  };
  const output = {parameters: new Float32Array(1), score: new Float32Array(1)};
  const optimizer = new GPUEnsembleCMAES({
    device,
    batch,
    output,
    populationSize,
    addModelNodes,
    maximumModelCommandNodes: 1024,
    initialParameters: [2],
    initialStepSize: 0.01,
    maximumIterations,
    seed: SEED
  });
  return {optimizer, batch, output, getWorkspace: () => workspace!};
}

it('scores the shared rainfall draw at two observation times and retains a late CFL refusal', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const {optimizer, batch, getWorkspace} = createOptimizer(device, track, 4);
  track(optimizer);
  batch.parameters.write(Float32Array.of(1, 2, -1, 128));
  batch.seed.write(Uint32Array.of(SEED));
  const graph = new GPUCommandGraph(device);
  graph.add(optimizer);
  const compiled = track(graph.compile());
  submitGraph(device, compiled);
  const scores = await readFloat32(batch.scores);
  const individual = createIndependentRun(device, track, false, [1, 2]);
  for (const [index, multiplier] of [1, 2].entries()) {
    const rainfall = getRunoffTestRainfall(SEED, 0, 0, multiplier);
    const results = await individual.run(rainfall);
    expect(results.map(({complete}) => complete)).toEqual([1, 1]);
    const nativeVolumes = results.map(({stored}) => stored);
    expectClose(scores[index], getVolumeObjective(nativeVolumes, EXPECTED_VOLUMES));
    expectClose(
      scores[index],
      getVolumeObjective(
        [0.25, 0.5].map(time => getClosedBasinLedger(4, time, rainfall).stored),
        EXPECTED_VOLUMES
      )
    );
  }
  expect(Number.isNaN(scores[2])).toBe(true);
  expect(Number.isNaN(scores[3])).toBe(true);

  const lastRainfall = getRunoffTestRainfall(SEED, 0, 0, 128);
  const last = await individual.run(lastRainfall);
  expect(last.map(({complete}) => complete)).toEqual([1, 0]);
  const [early, late] = getWorkspace().level.observations;
  expect(Array.from(await readWords(late.output.status.cflExceeded))).toEqual([1]);
  expect(Array.from(await readWords(late.output.status.iterationCount))).toEqual([1]);
  expect(Array.from(await readFloats(late.output.status.simulatedTime))).toEqual([0.25]);
  expectClose(
    (await readFloats(late.output.status.massBalance.stored))[0],
    getClosedBasinLedger(4, 0.25, lastRainfall).stored
  );
  expect(await readObservationWords(early)).toEqual(
    await readObservationWords(individual.observations[0])
  );
  expect(await readObservationWords(late)).toEqual(
    await readObservationWords(individual.observations[1])
  );

  batch.parameters.write(Float32Array.of(2, 1, 1, 1));
  batch.seed.write(Uint32Array.of(SEED + 1));
  submitGraph(device, compiled);
  const replay = await readFloat32(batch.scores);
  const replayRainfall = getRunoffTestRainfall(SEED, 0, 0);
  expectClose(
    replay[3],
    getVolumeObjective(
      [0.25, 0.5].map(time => getClosedBasinLedger(4, time, replayRainfall).stored),
      EXPECTED_VOLUMES
    )
  );
  expect(replay.slice(1)).toEqual([replay[3], replay[3], replay[3]]);
  expect(replay[3]).toBe(scores[0]);
  expect(replay[0]).toBe(scores[1]);
  expect(Array.from(await readWords(late.output.status.cflExceeded))).toEqual([0]);
  expect(Array.from(await readWords(late.output.status.iterationCount))).toEqual([2]);
}, 60000);

it('preserves nonzero accepted flow and outflow when a later open-boundary step is refused', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const level = {
    width: 2,
    elevation: [0.25, 0],
    boundary: 'open',
    infiltrationRate: 0,
    manningRoughness: 0,
    courantFactor: 0.355
  } as const;
  const stepCounts = [3, 4];
  const rainfallRate = Math.fround(0.8);
  const {optimizer, batch, getWorkspace} = createOptimizer(device, track, 2, {level, stepCounts});
  track(optimizer);
  const graph = new GPUCommandGraph(device);
  graph.add(optimizer);
  const compiled = track(graph.compile());
  writeView(getWorkspace().forcing, Float32Array.of(rainfallRate, 0));
  batch.parameters.write(Float32Array.of(1, 1));
  batch.seed.write(Uint32Array.of(123));
  submitGraph(device, compiled);
  expect((await readFloat32(batch.scores)).every(Number.isNaN)).toBe(true);

  const individual = createIndependentRun(device, track, false, stepCounts, level);
  const reference = await individual.run(rainfallRate);
  expect(reference.map(({complete}) => complete)).toEqual([1, 0]);
  const retained = getWorkspace().level.observations;
  for (const [index, observation] of individual.observations.entries()) {
    const {state, output} = observation;
    expect((await readFloats(state.faceDischarge)).some(value => Math.abs(value) > 0)).toBe(true);
    expect((await readFloats(output.velocityMagnitude)).some(value => value > 0)).toBe(true);
    expect((await readFloats(output.status.massBalance.outflow))[0]).toBeGreaterThan(0);
    expect(Array.from(await readWords(output.status.iterationCount))).toEqual([3]);
    expect(Array.from(await readWords(output.status.cflExceeded))).toEqual([index]);
    expect(await readObservationWords(retained[index])).toEqual(
      await readObservationWords(observation)
    );
  }
}, 60000);

it('retains the best comparable score across hosted generations with changing optimizer seeds', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const populationSize = 2;
  const {optimizer, batch, output} = createOptimizer(device, track, populationSize, {
    maximumIterations: 3
  });
  const populations: number[][] = [];
  const optimizerSeeds: number[] = [];
  const generationScores: Float32Array[] = [];
  const writePopulation = batch.parameters.write.bind(batch.parameters);
  const writeSeed = batch.seed.write.bind(batch.seed);
  const createBuffer = device.createBuffer.bind(device);
  const populationSpy = vi.spyOn(batch.parameters, 'write').mockImplementation((data, offset) => {
    if (data instanceof Float32Array) populations.push(Array.from(data));
    writePopulation(data, offset);
  });
  const seedSpy = vi.spyOn(batch.seed, 'write').mockImplementation((data, offset) => {
    if (data instanceof Uint32Array) optimizerSeeds.push(data[0]);
    writeSeed(data, offset);
  });
  const allocationSpy = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id === 'ensemble-cma-es-readback') {
      const readAsync = buffer.readAsync.bind(buffer);
      vi.spyOn(buffer, 'readAsync').mockImplementation(async (offset, length) => {
        const bytes = await readAsync(offset, length);
        generationScores.push(
          new Float32Array(bytes.buffer, bytes.byteOffset, populationSize).slice()
        );
        return bytes;
      });
    }
    return buffer;
  });
  try {
    const status = await optimizer.run();
    expect(status).toMatchObject({validity: 1, iterationCount: 3, invalidCount: 0});
    expect(new Set(optimizerSeeds).size).toBe(3);
    expect(generationScores).toHaveLength(3);
    expect(populations).toHaveLength(3);
    let bestScore = Infinity;
    let bestCandidate = NaN;
    for (const [generation, candidates] of populations.entries()) {
      for (const [index, candidate] of candidates.entries()) {
        const rainfall = getRunoffTestRainfall(SEED, 0, 0, candidate);
        const score = generationScores[generation][index];
        expectClose(
          score,
          getVolumeObjective(
            [0.25, 0.5].map(time => getClosedBasinLedger(4, time, rainfall).stored),
            EXPECTED_VOLUMES
          )
        );
        if (score < bestScore) {
          bestScore = score;
          bestCandidate = candidate;
        }
      }
    }
    expect(output.score[0]).toBe(bestScore);
    expect(output.parameters[0]).toBe(bestCandidate);
  } finally {
    allocationSpy.mockRestore();
    seedSpy.mockRestore();
    populationSpy.mockRestore();
    optimizer.destroy();
  }
}, 60000);

it('matches individual coarse and fine runs for each pilot and production path', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const graph = new GPUCommandGraph(device);
  const props = makeMonteCarloFixture(createAllocator(graph, track));
  graph.add(new GPUTerrainRunoffMultilevelMonteCarlo(props));
  const compiled = track(graph.compile());
  submitGraph(device, compiled);
  const responses = await readFloats(props.output.responses);
  const coarse = createIndependentRun(device, track, false, [1]);
  const fine = createIndependentRun(device, track, true, [2]);
  const expectedRows = new Set<number>();
  const phaseMeans: number[][] = [[], []];
  const phaseVariances: number[][] = [[], []];
  for (const term of [0, 1]) {
    for (const phase of [0, 1]) {
      const scenario = SCENARIO_OFFSET + term * 2 + phase;
      const terms: number[] = [];
      for (let path = 0; path < PATH_COUNT; path++) {
        const rainfall = getRunoffTestRainfall(SEED, scenario, path);
        const [coarseResult] = await coarse.run(rainfall);
        const row = (scenario % 4) * 2 * PATH_COUNT + path;
        expectedRows.add(row);
        expect(coarseResult.complete).toBe(1);
        expectClose(responses[row], coarseResult.stored);
        expectClose(responses[row], getClosedBasinLedger(4, 0.25, rainfall).stored);
        if (term === 0) {
          terms.push(coarseResult.stored);
          continue;
        }
        const [fineResult] = await fine.run(rainfall);
        expectedRows.add(row + PATH_COUNT);
        expect(fineResult.complete).toBe(1);
        expectClose(responses[row + PATH_COUNT], fineResult.stored);
        expectClose(responses[row + PATH_COUNT], getClosedBasinLedger(3, 0.25, rainfall).stored);
        expectClose(
          responses[row + PATH_COUNT] - responses[row],
          fineResult.stored - coarseResult.stored
        );
        expect(fineResult.stored - coarseResult.stored).toBeLessThan(-0.03);
        terms.push(fineResult.stored - coarseResult.stored);
      }
      const {mean, variance} = getPairOfSamplesMoments(terms[0], terms[1]);
      phaseMeans[phase].push(mean);
      phaseVariances[phase].push(variance);
    }
  }

  expect(Array.from(await readWords(props.output.sampleCount))).toEqual([2, 2]);
  expect(Array.from(await readWords(props.output.status.invalidCount))).toEqual([0]);
  expect(Array.from(await readWords(props.output.validity))).toEqual([1]);
  const means = await readFloats(props.output.mean);
  const variances = await readFloats(props.output.variance);
  const pilotVariances = await readFloats(props.output.pilotVariance);
  for (const term of [0, 1]) {
    expectClose(means[term], phaseMeans[1][term]);
    expectClose(variances[term], phaseVariances[1][term]);
    expectClose(pilotVariances[term], phaseVariances[0][term]);
  }
  expectClose((await readFloats(props.output.estimate))[0], phaseMeans[1][0] + phaseMeans[1][1]);
  expectClose(
    (await readFloats(props.output.estimatedMSE))[0],
    (phaseVariances[1][0] + phaseVariances[1][1]) / 2
  );
  expect((await readFloats(props.output.estimatedCost))[0]).toBe(20);
  expect((await readFloats(props.output.eagerForwardCost))[0]).toBe(20);
  expect(await readObservationWords(props.coarse.observations[0])).toEqual(
    await readObservationWords(coarse.observations[0])
  );
  expect(await readObservationWords(props.fine.observations[0])).toEqual(
    await readObservationWords(fine.observations[0])
  );

  const responseWords = await readWords(props.output.responses);
  for (const [index, word] of responseWords.entries()) {
    if (!expectedRows.has(index)) expect(word).toBe(0xdeadbeef);
  }
  expect(
    (await readUint32(getCoreDefaultBuffer(props.output.responses.buffer.defaultBuffer!)))[0]
  ).toBe(0xdeadbeef);

  // Replay with a different scenario offset and deterministic rainfall. Stale table rows from
  // the previous offset must not participate, even when a previous pilot row now means production.
  writeView(
    props.parameters,
    getGPUMultilevelMonteCarloParameterValues({
      seed: SEED + 1,
      scenarioOffset: SCENARIO_OFFSET + 1,
      costs: [1, 3],
      targetMSE: 1
    })
  );
  writeView(props.forcing, Float32Array.of(0.375, 0));
  submitGraph(device, compiled);
  expect(Array.from(await readFloats(props.output.mean))).toEqual([0.25, -0.0625]);
  expect((await readFloats(props.output.estimate))[0]).toBe(0.1875);

  // Bad forcing in every pilot path must invalidate allocation and withhold the estimate.
  writeView(props.forcing, Float32Array.of(NaN, 0));
  submitGraph(device, compiled);
  expect(Array.from(await readWords(props.output.sampleCount))).toEqual([0, 0]);
  expect(Array.from(await readWords(props.output.status.invalidCount))).toEqual([4]);
  expect(Array.from(await readWords(props.output.validity))).toEqual([0]);
  expect(Number.isNaN((await readFloats(props.output.estimate))[0])).toBe(true);
}, 120000);

it('distinguishes all attempted runoff paths from allocated estimator paths, including pilot failure', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const graph = new GPUCommandGraph(device);
  const allocate = createAllocator(graph, track);
  const base = makeMonteCarloFixture(allocate);
  const shared = track(createOutputBuffer(device, 65));
  const handle = graph.importBuffer(
    {id: 'aligned-estimates', usage: shared.usage, byteLength: shared.byteLength},
    shared
  );
  const maximumSampleCount = 8;
  const output = {
    ...base.output,
    responses: allocate('eager-responses', 'float32', 8 * maximumSampleCount),
    mean: graph.createDataView(handle, {format: 'float32', length: 2}),
    estimate: graph.createDataView(handle, {format: 'float32', length: 1, byteOffset: 256})
  };
  graph.add(new GPUTerrainRunoffMultilevelMonteCarlo({...base, maximumSampleCount, output}));
  const compiled = track(graph.compile());
  writeView(base.forcing, Float32Array.of(0.375, 0));
  submitGraph(device, compiled);
  expect(Array.from(await readWords(output.sampleCount))).toEqual([2, 2]);
  expect(Array.from(await readFloats(output.mean))).toEqual([0.25, -0.0625]);
  expect((await readFloats(output.estimate))[0]).toBe(0.1875);
  expect((await readFloats(output.estimatedCost))[0]).toBe(20);
  expect((await readFloats(output.eagerForwardCost))[0]).toBe(50);
  const lastPairRow = ((SCENARIO_OFFSET + 3) % 4) * 2 * maximumSampleCount + 7;
  expect((await readFloats(output.responses))[lastPairRow]).toBe(0.25);
  expect((await readFloats(output.responses))[lastPairRow + maximumSampleCount]).toBe(0.1875);

  writeView(base.forcing, Float32Array.of(NaN, 0));
  submitGraph(device, compiled);
  expect(Array.from(await readWords(output.sampleCount))).toEqual([0, 0]);
  expect((await readFloats(output.estimatedCost))[0]).toBe(10);
  expect((await readFloats(output.eagerForwardCost))[0]).toBe(50);
  expect(Number.isNaN((await readFloats(output.responses))[lastPairRow + maximumSampleCount])).toBe(
    true
  );
}, 120000);

it('uses the same paired table for a fitted control variate with disjoint pilot indices', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = createResourceTracker(onTestFinished);
  const graph = new GPUCommandGraph(device);
  const allocate = createAllocator(graph, track);
  const base = makeMonteCarloFixture(allocate);
  const pilotSampleCount = 4;
  const coarseMean = 0.1875; // 4 m² × 0.25 s × (expected rain 0.3125 − infiltration 0.125).
  const pilotRain = Array.from({length: pilotSampleCount}, (_, path) =>
    getRunoffTestRainfall(SEED, SCENARIO_OFFSET, path)
  );
  // Place the fine infiltration threshold between two pilot draws. Choose the split that
  // best separates the two held-out adjusted samples; the fit pair itself has zero variance
  // after adjustment. The four draws and their assignment to fit/validation are fixed.
  const orderedRain = pilotRain.slice().sort((first, second) => first - second);
  expect(new Set(orderedRain).size).toBe(4);
  let threshold = 0;
  let maximumHeldOutVariance = 0;
  const pilotCoarse = pilotRain.map(rain => getClosedBasinLedger(4, 0.25, rain).stored);
  for (let index = 1; index < orderedRain.length; index++) {
    const candidate = Math.fround((orderedRain[index - 1] + orderedRain[index]) / 2);
    const pilotFine = pilotRain.map(rain => getClosedBasinLedger(3, 0.25, rain, candidate).stored);
    const coefficient = (pilotFine[1] - pilotFine[0]) / (pilotCoarse[1] - pilotCoarse[0]);
    const adjustedFirst = pilotFine[2] - coefficient * (pilotCoarse[2] - coarseMean);
    const adjustedSecond = pilotFine[3] - coefficient * (pilotCoarse[3] - coarseMean);
    const {variance} = getPairOfSamplesMoments(adjustedFirst, adjustedSecond);
    if (variance > maximumHeldOutVariance) {
      threshold = candidate;
      maximumHeldOutVariance = variance;
    }
  }
  expect(maximumHeldOutVariance).toBeGreaterThan(1e-12);
  const fineOptions = {infiltrationRate: threshold};
  const fineLevel = makeRunoffLevelFixture(allocate, 'control-fine', true, [2], fineOptions);
  writeView(
    base.parameters,
    getGPUMultilevelMonteCarloParameterValues({
      seed: SEED,
      scenarioOffset: SCENARIO_OFFSET,
      costs: [1, 3],
      targetMSE: 1,
      coarseMean
    })
  );
  const output = {
    ...base.output,
    responses: allocate('control-responses', 'float32', 8 * pilotSampleCount),
    mean: allocate('control-mean', 'float32', 1),
    variance: allocate('control-variance', 'float32', 1),
    pilotVariance: allocate('control-pilot-variance', 'float32', 1),
    sampleCount: allocate('control-sample-count', 'uint32', 1)
  };
  graph.add(
    new GPUTerrainRunoffMultilevelMonteCarlo({
      ...base,
      fine: fineLevel,
      output,
      pilotSampleCount,
      method: 'control-variate'
    })
  );
  const compiled = track(graph.compile());
  submitGraph(device, compiled);
  const responses = await readFloats(output.responses);
  const coarse = createIndependentRun(device, track, false, [1]);
  const fine = createIndependentRun(device, track, true, [2], fineOptions);
  const pilot: {coarse: number; fine: number}[] = [];
  const production: {coarse: number; fine: number}[] = [];
  for (const phase of [0, 1]) {
    const scenario = SCENARIO_OFFSET + phase;
    const count = phase === 0 ? pilotSampleCount : PATH_COUNT;
    for (let path = 0; path < count; path++) {
      const rainfall = getRunoffTestRainfall(SEED, scenario, path);
      const row = (scenario % 4) * 2 * pilotSampleCount + path;
      const [coarseResult] = await coarse.run(rainfall);
      const [fineResult] = await fine.run(rainfall);
      expect([coarseResult.complete, fineResult.complete]).toEqual([1, 1]);
      expectClose(responses[row], coarseResult.stored);
      expectClose(responses[row + pilotSampleCount], fineResult.stored);
      expectClose(coarseResult.stored, getClosedBasinLedger(4, 0.25, rainfall).stored);
      expectClose(fineResult.stored, getClosedBasinLedger(3, 0.25, rainfall, threshold).stored);
      (phase === 0 ? pilot : production).push({
        coarse: coarseResult.stored,
        fine: fineResult.stored
      });
    }
  }
  const coefficient = (pilot[1].fine - pilot[0].fine) / (pilot[1].coarse - pilot[0].coarse);
  const adjusted = ({coarse, fine}: {coarse: number; fine: number}) =>
    fine - coefficient * (coarse - coarseMean);
  const fitting = getPairOfSamplesMoments(adjusted(pilot[0]), adjusted(pilot[1]));
  const heldOut = getPairOfSamplesMoments(adjusted(pilot[2]), adjusted(pilot[3]));
  const expected = getPairOfSamplesMoments(adjusted(production[0]), adjusted(production[1]));
  expect(heldOut.variance).toBeGreaterThan(fitting.variance + 1e-12);
  expect(Array.from(await readWords(output.validity))).toEqual([1]);
  expect(Array.from(await readWords(output.sampleCount))).toEqual([2]);
  expectClose((await readFloats(output.controlCoefficient))[0], coefficient, 4e-5);
  expectClose(
    (await readFloats(output.pilotVariance))[0],
    heldOut.variance,
    heldOut.variance * 0.005
  );
  expectClose((await readFloats(output.estimate))[0], expected.mean);
}, 120000);
