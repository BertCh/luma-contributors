// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getGPURasterFireSpreadParameterValues} from '../../../src/raster-analysis/fire-spread/fire-spread-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  allocateFireOutput,
  createFireTestBuffers,
  declareFireWorld,
  decodeFireWords,
  readFireWorld,
  runSeparateFireWorld
} from './fire-frontier-fixture';
import {computeFireFrontierRounds, foldFireDeadlineOnCPU} from './fire-frontier-reference';
import {createParallelWorldsExample} from './parallel-worlds-example';

const SCENES = [
  {
    name: 'disconnected fronts with an ignition masked by a barrier',
    width: 7,
    height: 1,
    speeds: [1, 1, 1, 1, 1, 1, 1],
    ignitions: [0, 4, 6],
    barriers: [3, 6],
    stencil: 8,
    maximumIterations: 5
  },
  {
    name: 'two equal approaches deduplicated before a three-row capacity check',
    width: 5,
    height: 1,
    speeds: [1, 1, 1, 1, 1],
    ignitions: [1, 3],
    barriers: [],
    stencil: 8,
    maximumIterations: 4,
    frontierCapacity: 3
  },
  {
    name: 'a later exact tie from the preferred stencil direction',
    width: 4,
    height: 1,
    speeds: [0.5, 1, 1, 0.25],
    ignitions: [0, 3],
    barriers: [],
    stencil: 8,
    maximumIterations: 4
  },
  {
    name: 'a float64 near tie between two float32 rates',
    width: 3,
    height: 1,
    speeds: [2 - 2 ** -22, 1, 2 - 2 ** -23],
    ignitions: [0, 2],
    barriers: [],
    stencil: 8,
    maximumIterations: 2
  },
  {
    name: 'a knight segment and diagonal corner stopped by a barrier',
    width: 3,
    height: 2,
    speeds: [1, 1, 1, 1, 1, 1],
    ignitions: [0],
    barriers: [1],
    stencil: 16,
    maximumIterations: 6
  },
  {
    name: 'a better route reactivating an already reached cell',
    width: 3,
    height: 2,
    speeds: [1, 8, 0, 0.125, 1, 8],
    ignitions: [0],
    barriers: [],
    stencil: 8,
    maximumIterations: 6
  },
  {
    name: 'a two-round budget with both reached and unreached cells',
    width: 4,
    height: 1,
    speeds: [1, 1, 1, 1],
    ignitions: [0],
    barriers: [],
    stencil: 8,
    maximumIterations: 2
  }
] as const;

it.each(SCENES)('matches dense words and the independent oracle for $name', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, speeds, ignitions, barriers, stencil, maximumIterations} = scene;
  const grid = makeGPURasterMetadata({width, height, cellSize: [1, 1]});
  const headRate = Float32Array.from(speeds);
  const ignitionMask = new Uint32Array(width * height);
  const barrierMask = new Uint32Array(width * height);
  for (const cell of ignitions) ignitionMask[cell] = 1;
  for (const cell of barriers) barrierMask[cell] = 1;
  const expected = computeFireFrontierRounds(
    {
      width,
      height,
      headRate,
      ignitionMask,
      barrierMask,
      stencil
    },
    maximumIterations
  );
  const buffers = createFireTestBuffers(device);
  try {
    const shared = {
      headRate: buffers.upload(headRate),
      headRateValidity: buffers.upload(new Uint32Array(width * height).fill(1)),
      barrierMask: buffers.upload(barrierMask)
    };
    const input = {
      parameters: buffers.upload(getGPURasterFireSpreadParameterValues({}, grid)),
      ignitionMask: buffers.upload(ignitionMask)
    };
    const common = {grid, maximumIterations, stencil};
    const dense = await runSeparateFireWorld(device, common, input, shared);
    const active = await runSeparateFireWorld(
      device,
      {
        ...common,
        dispatchMode: 'active-set',
        frontierCapacity: 'frontierCapacity' in scene ? scene.frontierCapacity : undefined
      },
      input,
      shared
    );
    expect(active).toEqual(dense);
    expect(active).toMatchObject({
      converged: expected.converged,
      iterationCount: expected.iterationCount,
      iterationLimitReached: 1 - expected.converged,
      candidateOverflow: 0
    });
    const times = decodeFireWords(active.timeWords);
    const directions = decodeFireWords(active.directionWords);
    for (const [cell, time] of expected.times.entries()) {
      const [column, row] = directions.slice(2 * cell, 2 * cell + 2);
      if (time === Infinity || time === 0) {
        expect(times[cell]).toBe(time);
        expect([column, row]).toEqual([0, 0]);
      } else {
        const tolerance = 2e-5 * Math.max(1, time);
        expect(Number.isFinite(times[cell])).toBe(true);
        expect(Math.abs(times[cell] - time)).toBeLessThan(tolerance);
        const matches = (expectedColumn: number, expectedRow: number) =>
          Math.abs(column - expectedColumn) < 2e-6 && Math.abs(row - expectedRow) < 2e-6;
        // Rounded edge costs can change which near-equal predecessor wins. Require the
        // direction of the float64 winner or a tight edge from the independently clipped graph.
        const tieTolerance = 8 * 2 ** -23 * Math.max(1, time);
        const tightDirection = expected.incoming[cell].some(
          edge =>
            Math.abs(expected.previousTimes[edge.origin] + edge.time - time) < tieTolerance &&
            matches(...edge.direction)
        );
        const oracleDirection = matches(
          expected.directions[cell * 2],
          expected.directions[cell * 2 + 1]
        );
        expect(oracleDirection || tightDirection).toBe(true);
      }
    }
    if (scene.name.startsWith('two equal')) {
      // The exact tie at cell two keeps the +column arrival from cell one.
      expect(active.directionWords.slice(4, 6)).toEqual([0x3f800000, 0]);
    }
    if (scene.name.startsWith('a later exact tie')) {
      // The second-round eastward path takes 1.5 + 1 s, tying the first-round westward path.
      expect(times[2]).toBe(2.5);
      expect(active.directionWords.slice(4, 6)).toEqual([0xbf800000, 0]);
    }
    if (scene.name.startsWith('a better route')) {
      // (0,0) -> (1,0) -> (1,1) -> (2,1), three steps each taking 9/16 seconds.
      expect(times[5]).toBe(27 / 16);
    }
  } finally {
    buffers.destroy();
  }
});

it.each([
  {seeds: [1, 0], timeWords: [0, 0x7f800000], overflow: 0},
  {seeds: [1, 1], timeWords: [0, 0], overflow: 1}
])('checks seed capacity at zero rounds for $seeds', async ({seeds, timeWords, overflow}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [1, 1]});
  const buffers = createFireTestBuffers(device);
  try {
    const result = await runSeparateFireWorld(
      device,
      {grid, dispatchMode: 'active-set', stencil: 8, maximumIterations: 0, frontierCapacity: 1},
      {
        parameters: buffers.upload(getGPURasterFireSpreadParameterValues({}, grid)),
        ignitionMask: buffers.upload(Uint32Array.from(seeds))
      },
      {
        headRate: buffers.upload(Float32Array.of(1, 1)),
        headRateValidity: buffers.upload(Uint32Array.of(1, 1))
      }
    );
    expect(result).toEqual({
      timeWords,
      directionWords: [0, 0, 0, 0],
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1 - overflow,
      candidateOverflow: overflow
    });
  } finally {
    buffers.destroy();
  }
});

it.each([129, 131])('covers multiple workgroups on an alternating %i-cell strip', async width => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width, height: 1, cellSize: [1, 1]});
  const buffers = createFireTestBuffers(device);
  try {
    const result = await runSeparateFireWorld(
      device,
      {grid, dispatchMode: 'active-set', stencil: 8, maximumIterations: 2},
      {
        parameters: buffers.upload(getGPURasterFireSpreadParameterValues({}, grid)),
        ignitionMask: buffers.upload(Uint32Array.from({length: width}, (_, cell) => 1 - (cell % 2)))
      },
      {
        headRate: buffers.upload(new Float32Array(width).fill(1)),
        headRateValidity: buffers.upload(new Uint32Array(width).fill(1))
      }
    );
    // Both strips expand more than 64 seeds. The longer strip also gathers and commits
    // more than 64 improving destinations. Truncating any of those passes leaves a hole.
    expect(result.timeWords).toEqual(
      Array.from({length: width}, (_, cell) => (cell % 2 ? 0x3f800000 : 0))
    );
    expect(result.directionWords).toEqual(
      Array.from({length: width * 2}, (_, word) => (word % 4 === 2 ? 0x3f800000 : 0))
    );
    expect(result).toMatchObject({
      iterationCount: 2,
      converged: 1,
      iterationLimitReached: 0,
      candidateOverflow: 0
    });
  } finally {
    buffers.destroy();
  }
});

it('discards an overfull round, distinguishes seed loss, then replays empty and isolated worlds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 5, height: 1, cellSize: [1, 1]});
  const buffers = createFireTestBuffers(device);
  try {
    const graph = new GPUCommandGraph(device);
    const output = allocateFireOutput(buffers.allocate, 5);
    const ignitionMask = buffers.upload(Uint32Array.of(1, 0, 0, 0, 0));
    graph.add(
      declareFireWorld(
        graph,
        {grid, dispatchMode: 'active-set', stencil: 8, maximumIterations: 6, frontierCapacity: 1},
        {
          ignitionMask,
          parameters: buffers.upload(getGPURasterFireSpreadParameterValues({}, grid)),
          output
        },
        {
          headRate: buffers.upload(new Float32Array(5).fill(1)),
          headRateValidity: buffers.upload(new Uint32Array(5).fill(1)),
          barrierMask: buffers.upload(Uint32Array.of(0, 0, 0, 1, 0))
        }
      )
    );
    const compiled = graph.compile();
    try {
      const run = async () => {
        submitGraph(device, compiled, undefined);
        const result = await readFireWorld(output);
        return {...result, times: decodeFireWords(result.timeWords)};
      };
      expect(await run()).toMatchObject({
        times: [0, 1, Infinity, Infinity, Infinity],
        iterationCount: 1,
        converged: 0,
        iterationLimitReached: 0,
        candidateOverflow: 1
      });
      ignitionMask.write(Uint32Array.of(1, 0, 0, 0, 1));
      expect(await run()).toMatchObject({
        times: [0, Infinity, Infinity, Infinity, 0],
        directionWords: Array<number>(10).fill(0),
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        candidateOverflow: 1
      });
      ignitionMask.write(new Uint32Array(5));
      expect(await run()).toMatchObject({
        times: Array<number>(5).fill(Infinity),
        directionWords: Array<number>(10).fill(0),
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0,
        candidateOverflow: 0
      });
      ignitionMask.write(Uint32Array.of(0, 0, 0, 0, 1));
      expect(await run()).toMatchObject({
        times: [Infinity, Infinity, Infinity, Infinity, 0],
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0,
        candidateOverflow: 0
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    buffers.destroy();
  }
});

it('runs Parallel Worlds against individual fire models, including a failed world, reversed order and replay', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const grid = makeGPURasterMetadata({width: 5, height: 1, cellSize: [1, 1]});
  const options = {
    grid,
    headRate: new Float32Array(5).fill(1),
    barrierMask: Uint32Array.of(0, 0, 1, 0, 0),
    arrivalDeadline: 1,
    frontierCapacity: 1,
    worlds: [
      {ignitionMask: Uint32Array.of(1, 0, 0, 0, 0), settings: {}},
      {ignitionMask: Uint32Array.of(1, 0, 0, 0, 1), settings: {lengthToBreadth: 2}},
      {ignitionMask: Uint32Array.of(0, 0, 0, 0, 1), settings: {lengthToBreadth: 2}}
    ]
  };
  const example = createParallelWorldsExample(device, options);
  const {props} = example;
  const [, failed, last] = props.worlds;
  const standaloneProps = {...props, dispatchMode: 'active-set' as const};
  async function getStandaloneResults() {
    const results = [];
    for (const world of props.worlds) {
      results.push(await runSeparateFireWorld(device, standaloneProps, world, props.shared));
    }
    return results;
  }
  function expectSummary(
    actual: Awaited<ReturnType<typeof example.readSummary>>,
    expected: ReturnType<typeof foldFireDeadlineOnCPU>
  ) {
    expect(actual.validCount).toEqual(expected.validCount);
    for (const [cell, value] of expected.probability.entries()) {
      if (Number.isNaN(value)) {
        expect(Number.isNaN(actual.probability[cell])).toBe(true);
      } else {
        expect(Math.abs(actual.probability[cell] - value)).toBeLessThan(1e-7);
      }
    }
  }
  async function expectWorlds(
    actual: typeof props.worlds,
    expected: Awaited<ReturnType<typeof getStandaloneResults>>,
    deadline: number
  ) {
    expect(actual).toHaveLength(expected.length);
    for (const [worldIndex, world] of actual.entries()) {
      const standalone = expected[worldIndex];
      const [fire, values, validity] = await Promise.all([
        readFireWorld(world.output),
        readFloat32(world.output.values),
        readUint32(world.output.validity)
      ]);
      expect(fire).toEqual(standalone);
      const usable = standalone.converged === 1 && Number.isFinite(deadline) && deadline >= 0;
      const times = decodeFireWords(standalone.timeWords);
      expect(values).toEqual(times.map(time => Number(usable && time <= deadline)));
      expect(validity).toEqual(Array<number>(times.length).fill(Number(usable)));
    }
  }
  try {
    const standalone = await getStandaloneResults();
    const worlds = standalone.map(result => ({
      ...result,
      times: decodeFireWords(result.timeWords)
    }));
    expect(worlds[0]).toMatchObject({times: [0, 1, Infinity, Infinity, Infinity], converged: 1});
    expect(worlds[1]).toMatchObject({converged: 0, iterationCount: 0, candidateOverflow: 1});
    // Backing rate at ratio two is (1-e)/(1+e) m/s, where e=sqrt(3)/2.
    const eccentricity = Math.sqrt(3) / 2;
    expect(Math.abs(worlds[2].times[3] - (1 + eccentricity) / (1 - eccentricity))).toBeLessThan(
      1e-4
    );
    const expected = foldFireDeadlineOnCPU(worlds, 5, 1);
    expect(expected).toEqual({validCount: [2, 2, 2, 2, 2], probability: [0.5, 0.5, 0, 0, 0.5]});
    expectSummary(await example.run(), expected);
    // At column two, one hit divided by two unmasked worlds gives the conditional 0.5 above.
    // The general threshold probability uses all three accepted submissions as its denominator.
    const thresholdProbability = await readFloat32(props.summary.exceedanceProbability);
    expect(thresholdProbability[1]).toBeCloseTo(1 / 3, 7);
    await expectWorlds(props.worlds, standalone, 1);

    const reversed = createParallelWorldsExample(device, {
      ...options,
      worlds: [...options.worlds].reverse()
    });
    try {
      for (const {output} of reversed.props.worlds) {
        // A failed world has all-zero values and validity, so zero-filled fresh buffers alone
        // would not distinguish skipped writes to these two outputs.
        output.values.write(new Float32Array(5).fill(-1));
        output.validity.write(new Uint32Array(5).fill(0xffffffff));
      }
      expectSummary(await reversed.run(), expected);
      await expectWorlds(reversed.props.worlds, [...standalone].reverse(), 1);
    } finally {
      reversed.destroy();
    }

    last.parameters.write(getGPURasterFireSpreadParameterValues({lengthToBreadth: 1}, grid));
    const updatedLast = await runSeparateFireWorld(device, standaloneProps, last, props.shared);
    expect(updatedLast.timeWords[3]).toBe(0x3f800000);
    expect(updatedLast.timeWords[3]).not.toBe(standalone[2].timeWords[3]);
    expectSummary(await example.run(), {
      validCount: [2, 2, 2, 2, 2],
      probability: [0.5, 0.5, 0, 0.5, 0.5]
    });
    await expectWorlds(props.worlds, [standalone[0], standalone[1], updatedLast], 1);

    failed.ignitionMask.write(Uint32Array.of(0, 0, 0, 1, 0));
    failed.parameters.write(getGPURasterFireSpreadParameterValues({}, grid));
    // A new shared deadline also exercises the per-frame setting without rebuilding the model.
    props.shared.arrivalDeadline.write(Float32Array.of(1.25));
    const replay = await getStandaloneResults();
    const replayExpected = foldFireDeadlineOnCPU(
      replay.map(result => ({...result, times: decodeFireWords(result.timeWords)})),
      5,
      1.25
    );
    expect(replayExpected).toEqual({
      validCount: [3, 3, 3, 3, 3],
      probability: [1 / 3, 1 / 3, 0, 2 / 3, 2 / 3]
    });
    expectSummary(await example.run(), replayExpected);
    await expectWorlds(props.worlds, replay, 1.25);

    props.shared.arrivalDeadline.write(Float32Array.of(NaN));
    expectSummary(await example.run(), foldFireDeadlineOnCPU([], 5, NaN));
    await expectWorlds(props.worlds, replay, NaN);
  } finally {
    example.destroy();
  }
});
