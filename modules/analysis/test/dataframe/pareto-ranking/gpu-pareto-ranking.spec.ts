// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  CPUParetoRankingOperation,
  GPUParetoRanking,
  GPUParetoRankingOperation,
  type ParetoRankingOperationProps,
  getGPUParetoRankingParameterValues
} from '../../../src/dataframe-analysis/pareto-ranking/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {
  CANCELLATION_TIE,
  computeParetoRankingOracle,
  createCrowdingFixture,
  NINE_OBJECTIVES,
  PARAMETER_REPLAY,
  type ParetoRankingFixture,
  SINGLE_OBJECTIVE,
  SUBNORMAL_CHAIN,
  THREE_FRONTS,
  WIDE_WEIGHT_RANGE
} from './pareto-ranking-oracle';

type GPUReplayFrame = ParetoRankingFixture & {expectedGPUCrowding?: readonly number[]};

function expectFloatColumn(actual: number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [row, value] of expected.entries()) {
    if (Number.isFinite(value)) {
      // The oracle uses float64 and the GPU uses float32.
      expect(Number.isFinite(actual[row]), `row ${row}`).toBe(true);
      expect(Math.abs(actual[row] - value), `row ${row}`).toBeLessThanOrEqual(2e-6);
    } else {
      expect(actual[row], `row ${row}`).toBe(value);
    }
  }
}

async function compareReplayFrames(
  device: Device,
  frames: readonly [GPUReplayFrame, ...GPUReplayFrame[]],
  maximumIterations: number
) {
  const first = frames[0];
  const objectiveCount = first.settings.directions.length;
  const rowCount = first.objectives.length / objectiveCount;
  const weightVectorCount = first.settings.weights.length;
  const parameters = new GPUParameterBuffer(device, {
    id: 'pareto-parameters',
    format: 'float32',
    length: (weightVectorCount + 1) * objectiveCount
  });
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const graph = new GPUCommandGraph(device, {id: 'pareto-test'});
  const makeOutput = <Format extends 'uint32' | 'float32'>(
    name: string,
    length: number,
    format: Format
  ) => {
    const buffer = track(createOutputBuffer(device, length));
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: () => (format === 'uint32' ? readUint32(buffer, length) : readFloat32(buffer, length))
    };
  };
  try {
    const objectiveBuffer = track(createInputBuffer(device, first.objectives));
    const maskBuffer = first.mask && track(createInputBuffer(device, first.mask));
    const rank = makeOutput('rank', rowCount, 'uint32');
    const crowdingDistance = makeOutput('crowding-distance', rowCount, 'float32');
    const dominanceCount = makeOutput('dominance-count', rowCount, 'uint32');
    const validity = makeOutput('validity', rowCount, 'uint32');
    const bestRows = makeOutput('best-rows', weightVectorCount, 'uint32');
    const bestFraction = makeOutput('best-fraction', rowCount, 'float32');
    const iterationCount = makeOutput('iteration-count', 1, 'uint32');
    const converged = makeOutput('converged', 1, 'uint32');
    const iterationLimitReached = makeOutput('iteration-limit-reached', 1, 'uint32');
    const unresolvedCount = makeOutput('unresolved-count', 1, 'uint32');
    const invalidCount = makeOutput('invalid-count', 1, 'uint32');
    graph.add(
      new GPUParetoRanking({
        objectiveCount,
        weightVectorCount,
        maximumIterations,
        objectives: importGraphBuffer(
          graph,
          'objectives',
          objectiveBuffer,
          'float32',
          first.objectives.length
        ),
        mask: maskBuffer && importGraphBuffer(graph, 'mask', maskBuffer, 'uint32', rowCount),
        parameters: parameters.importToGraph(graph),
        output: {
          rank: rank.view,
          crowdingDistance: crowdingDistance.view,
          dominanceCount: dominanceCount.view,
          validity: validity.view,
          bestRows: bestRows.view,
          bestFraction: bestFraction.view,
          status: {
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            unresolvedCount: unresolvedCount.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const frame of frames) {
        objectiveBuffer.write(frame.objectives);
        if (frame.mask) maskBuffer?.write(frame.mask);
        parameters.write(frame.rawParameters ?? getGPUParetoRankingParameterValues(frame.settings));
        submitGraph(device, compiled, undefined);
        const expected = computeParetoRankingOracle(frame, maximumIterations);
        const actual = {
          rank: await rank.read(),
          dominanceCount: await dominanceCount.read(),
          validity: await validity.read(),
          bestRows: await bestRows.read(),
          crowdingDistance: await crowdingDistance.read(),
          bestFraction: await bestFraction.read(),
          status: {
            iterationCount: (await iterationCount.read())[0],
            converged: (await converged.read())[0],
            iterationLimitReached: (await iterationLimitReached.read())[0],
            unresolvedCount: (await unresolvedCount.read())[0],
            invalidCount: (await invalidCount.read())[0]
          }
        };
        for (const field of ['rank', 'dominanceCount', 'validity', 'bestRows', 'status'] as const) {
          expect(actual[field]).toEqual(expected[field]);
        }
        expectFloatColumn(
          actual.crowdingDistance,
          frame.expectedGPUCrowding ?? expected.crowdingDistance
        );
        expectFloatColumn(actual.bestFraction, expected.bestFraction);
        if (frame.expected) expect(actual).toMatchObject(frame.expected);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('matches all three mixed-direction fronts and rewrites every result on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const flipped: ParetoRankingFixture = {
    ...THREE_FRONTS,
    settings: {
      directions: ['maximize', 'maximize'],
      weights: [
        [1, 0],
        [0, 1],
        [2, 1],
        [1, 2],
        [0, 0]
      ]
    }
  };
  const empty = {...THREE_FRONTS, mask: new Uint32Array(9)};
  await compareReplayFrames(device, [THREE_FRONTS, empty, flipped, THREE_FRONTS], 9);
});

it('keeps weighted winners and original dominance counts with one or zero budgeted fronts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareReplayFrames(device, [THREE_FRONTS], 1);
  await compareReplayFrames(device, [THREE_FRONTS], 0);
});

it('matches one-objective signed-zero ties and constant fronts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareReplayFrames(device, [SINGLE_OBJECTIVE], 9);
});

it('keeps crowding finite for interior rows when the float32 front span would overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareReplayFrames(
    device,
    [
      {
        objectives: Float32Array.of(-3.4e38, -3.4e38, 0, 0, 3.4e38, 3.4e38),
        settings: {
          directions: ['minimize', 'maximize'],
          weights: [
            [1, 1],
            [2, 1],
            [1, 2]
          ]
        }
      }
    ],
    3
  );
});

it('reports underflow in crowding without changing the front or affecting other rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const ordinary = createCrowdingFixture(2);
  await compareReplayFrames(
    device,
    [
      ordinary,
      {
        ...createCrowdingFixture(2 ** -126),
        expectedGPUCrowding: [Infinity, 8, NaN, 8, Infinity]
      },
      ordinary
    ],
    1
  );
});

it('matches a front extending across workgroups and the multi-tile weighted winner pass', async () => {
  const rowCount = 263;
  const laterWinner = 262;
  const earlierTie = 3;
  const laterTie = 193;
  const objectives = new Float32Array(rowCount * 2);
  const bestFraction = Array<number>(rowCount).fill(0);
  bestFraction[laterWinner] = 0.5;
  bestFraction[earlierTie] = 0.5;
  for (let row = 0; row < rowCount; row++) {
    let firstObjective = (row * 71) % 3;
    if (row === laterWinner) firstObjective = -1;
    if (row === earlierTie || row === laterTie) firstObjective = 3;
    objectives[row * 2] = firstObjective;
    // The objectives trade off, so every row belongs to the same large front.
    objectives[row * 2 + 1] = 3 - firstObjective;
  }
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareReplayFrames(
    device,
    [
      {
        objectives,
        settings: {
          directions: ['minimize', 'minimize'],
          weights: [
            [1, 0],
            [0, 1]
          ]
        },
        expected: {bestRows: [laterWinner, earlierTie], bestFraction}
      }
    ],
    1
  );
});

it('preserves rank and crowding for objectives separated by one subnormal step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const smallestStep = 2 ** -149;
  const base = 2 ** -125;
  await compareReplayFrames(
    device,
    [
      {
        objectives: Float32Array.of(
          base,
          0,
          base + 2 * smallestStep,
          smallestStep,
          base + 4 * smallestStep,
          2 * smallestStep
        ),
        settings: {directions: ['minimize', 'maximize'], weights: [[0, 0]]}
      }
    ],
    3
  );
});

it.each([
  ['wide weights that require preserving the smallest component', WIDE_WEIGHT_RANGE],
  ['exact ties through cancellation', CANCELLATION_TIE],
  ['subnormal order keys', SUBNORMAL_CHAIN],
  ['the second cooperative tile load', NINE_OBJECTIVES]
] as const)('matches literal expectations for %s', async (_, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareReplayFrames(device, [fixture], 2);
});

it('recovers from malformed raw parameters while preserving winners of well-formed vectors', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareReplayFrames(device, PARAMETER_REPLAY, 2);
});

it.each([
  ['ordinary fronts', THREE_FRONTS, 9],
  ['a zero-budget cancellation tie', CANCELLATION_TIE, 0]
] as const)('substitutes the CPU and GPU graph operations for %s', async (_, fixture, maximumIterations) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const objectiveCount = fixture.settings.directions.length;
  const props: ParetoRankingOperationProps = {
    objectives: 'objectives',
    parameters: 'parameters',
    mask: fixture.mask ? 'mask' : undefined,
    rowCount: fixture.objectives.length / objectiveCount,
    objectiveCount,
    weightVectorCount: fixture.settings.weights.length,
    maximumIterations,
    output: {
      rank: 'rank',
      dominanceCount: 'dominanceCount',
      validity: 'validity',
      crowdingDistance: 'crowdingDistance',
      bestRows: 'bestRows',
      bestFraction: 'bestFraction',
      status: {
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached',
        unresolvedCount: 'unresolvedCount',
        invalidCount: 'invalidCount'
      }
    }
  };
  const inputs: Record<string, OperationGraphInput> = {
    objectives: {format: 'float32', values: fixture.objectives},
    parameters: {format: 'float32', values: getGPUParetoRankingParameterValues(fixture.settings)}
  };
  if (fixture.mask) inputs['mask'] = {format: 'uint32', values: fixture.mask};
  const {status, ...outputsByName} = props.output;
  const outputs = [...Object.values(outputsByName), ...Object.values(status)];
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUParetoRankingOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUParetoRankingOperation(props)]
  });
  const expected = computeParetoRankingOracle(fixture, maximumIterations);
  for (const [name, values] of Object.entries({...expected, ...expected.status})) {
    if (name === 'status') continue;
    const reference = typeof values === 'number' ? [values] : (values as number[]);
    for (const result of [cpu, gpu]) {
      if (name === 'crowdingDistance' || name === 'bestFraction') {
        expectFloatColumn(Array.from(result[name]), reference);
      } else {
        expect(Array.from(result[name])).toEqual(reference);
      }
    }
  }
});
