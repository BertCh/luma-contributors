// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUClassBreaksParameterValues} from '../../../src/dataframe-analysis/column-classification/class-breaks-parameters';
import {GPUClassBreaks} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks';
import {getGPUCompositeScoreParameterValues} from '../../../src/dataframe-analysis/composite-indicators/composite-score-parameters';
import {GPUCompositeScore} from '../../../src/dataframe-analysis/composite-indicators/gpu-composite-score';
import {GPUInequality} from '../../../src/dataframe-analysis/composite-indicators/gpu-inequality';
import {getGPUInequalityParameterValues} from '../../../src/dataframe-analysis/composite-indicators/inequality-parameters';
import {GPUTimeWindowFilter} from '../../../src/dataframe-analysis/time-window-filter/gpu-time-window-filter';
import {getGPUTimeWindowFilterParameterValues} from '../../../src/dataframe-analysis/time-window-filter/time-window-parameters';
import {
  getGPUTimeWindowFilterWordParameterValues,
  getInt64TimeWords
} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readCompactIds,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  getNaturalBreaksOracle,
  getSignedCompositeScores,
  getWideRefinementFixture,
  getWordWindowRows,
  MAXIMUM_FLOAT32
} from './packed-dataframe-oracle';

it.each([
  false,
  true
])('word time distinguishes a subnormal start from zero (sorted = %s)', async sorted => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const times = [-1n, 0n, 1n, 2n];
  const start = 2 ** -149;
  const end = 1n;
  const window = getGPUTimeWindowFilterWordParameterValues({start, end});
  const timestampsBuffer = createInputBuffer(device, getInt64TimeWords(BigInt64Array.from(times)));
  const windowBuffer = createInputBuffer(device, window);
  const rowsBuffer = createOutputBuffer(device, times.length);
  const countBuffer = createOutputBuffer(device, 1);
  const overflowBuffer = createOutputBuffer(device, 1);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      new GPUTimeWindowFilter({
        sorted,
        timestamps: importGraphBuffer(
          graph,
          'timestamps',
          timestampsBuffer,
          'uint32x2',
          times.length
        ),
        window: importGraphBuffer(graph, 'window', windowBuffer, 'uint32', window.length),
        output: {
          rows: importGraphBuffer(graph, 'rows', rowsBuffer, 'uint32', times.length),
          status: {
            count: importGraphBuffer(graph, 'count', countBuffer, 'uint32', 1),
            overflow: importGraphBuffer(graph, 'overflow', overflowBuffer, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const windowStart of [start, 0, 2]) {
        windowBuffer.write(getGPUTimeWindowFilterWordParameterValues({start: windowStart, end}));
        submitGraph(device, compiled);
        expect(await readCompactIds(rowsBuffer, countBuffer)).toEqual(
          getWordWindowRows(times, windowStart, end)
        );
        expect(await readUint32(overflowBuffer)).toEqual([0]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      timestampsBuffer,
      windowBuffer,
      rowsBuffer,
      countBuffer,
      overflowBuffer
    ]) {
      buffer.destroy();
    }
  }
});

it.each([
  'float32',
  'int64'
] as const)('%s time fades to zero at the inclusive boundary at the minimum supported duration', async encoding => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {start: 0, end: 1, startFadeDuration: 2 ** -126};
  const wordMode = encoding === 'int64';
  const timestampsBuffer = createInputBuffer(
    device,
    wordMode ? getInt64TimeWords(BigInt64Array.of(0n, 1n)) : Float32Array.of(0, 1)
  );
  const packed = wordMode
    ? getGPUTimeWindowFilterWordParameterValues(settings)
    : getGPUTimeWindowFilterParameterValues(settings);
  const windowBuffer = createInputBuffer(device, packed);
  const weightsBuffer = createOutputBuffer(device, 2);
  const rowsBuffer = createOutputBuffer(device, 2);
  const countBuffer = createOutputBuffer(device, 1);
  const overflowBuffer = createOutputBuffer(device, 1);
  try {
    const graph = new GPUCommandGraph(device);
    const timestamps = wordMode
      ? importGraphBuffer(graph, 'timestamps', timestampsBuffer, 'uint32x2', 2)
      : importGraphBuffer(graph, 'timestamps', timestampsBuffer, 'float32', 2);
    const window = wordMode
      ? importGraphBuffer(graph, 'window', windowBuffer, 'uint32', packed.length)
      : importGraphBuffer(graph, 'window', windowBuffer, 'float32', packed.length);
    graph.add(
      new GPUTimeWindowFilter({
        timestamps,
        window,
        output: {
          rows: importGraphBuffer(graph, 'rows', rowsBuffer, 'uint32', 2),
          fadeWeights: importGraphBuffer(graph, 'weights', weightsBuffer, 'float32', 2),
          status: {
            count: importGraphBuffer(graph, 'count', countBuffer, 'uint32', 1),
            overflow: importGraphBuffer(graph, 'overflow', overflowBuffer, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readCompactIds(rowsBuffer, countBuffer)).toEqual([0, 1]);
      expect(await readFloat32(weightsBuffer)).toEqual([0, 1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      timestampsBuffer,
      windowBuffer,
      weightsBuffer,
      rowsBuffer,
      countBuffer,
      overflowBuffer
    ]) {
      buffer.destroy();
    }
  }
});

it('composite scoring preserves the direction and sign of the largest finite packed weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const indicators = Float32Array.of(0, 0, 1, 4, 2, 8);
  const parameters = getGPUCompositeScoreParameterValues({
    weights: [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32],
    directions: [1, -1]
  });
  const indicatorBuffer = createInputBuffer(device, indicators);
  const parameterBuffer = createInputBuffer(device, parameters);
  const scoreBuffer = createOutputBuffer(device, 3);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      new GPUCompositeScore({
        indicatorCount: 2,
        indicators: importGraphBuffer(
          graph,
          'indicators',
          indicatorBuffer,
          'float32',
          indicators.length
        ),
        parameters: importGraphBuffer(
          graph,
          'parameters',
          parameterBuffer,
          'float32',
          parameters.length
        ),
        output: {score: importGraphBuffer(graph, 'scores', scoreBuffer, 'float32', 3)}
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const scores = await readFloat32(scoreBuffer);
      for (const [index, expected] of getSignedCompositeScores().entries()) {
        // The exact scores are dyadic. Leave an absolute 1e-6 for GPU division.
        expect(Math.abs(scores[index] - expected)).toBeLessThanOrEqual(1e-6);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    indicatorBuffer.destroy();
    parameterBuffer.destroy();
    scoreBuffer.destroy();
  }
});

it('the minimum supported composite weight keeps the normalized single-column scores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const valuesBuffer = createInputBuffer(device, Float32Array.of(0, 1, 2));
  const initial = getGPUCompositeScoreParameterValues({weights: [1]});
  const parametersBuffer = createInputBuffer(device, initial);
  const scoreBuffer = createOutputBuffer(device, 3);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      new GPUCompositeScore({
        indicatorCount: 1,
        indicators: importGraphBuffer(graph, 'values', valuesBuffer, 'float32', 3),
        parameters: importGraphBuffer(
          graph,
          'parameters',
          parametersBuffer,
          'float32',
          initial.length
        ),
        output: {score: importGraphBuffer(graph, 'scores', scoreBuffer, 'float32', 3)}
      })
    );
    const compiled = graph.compile();
    try {
      for (const weight of [1, 2 ** -100]) {
        parametersBuffer.write(getGPUCompositeScoreParameterValues({weights: [weight]}));
        submitGraph(device, compiled);
        expect(await readFloat32(scoreBuffer)).toEqual([0, 0.5, 1]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    valuesBuffer.destroy();
    parametersBuffer.destroy();
    scoreBuffer.destroy();
  }
});

it.each([
  'parallel',
  'reference'
] as const)('%s Palma retains literal one for equal incomes at tiny cuts and integrates past a tile', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 517;
  const values = new Float32Array(rowCount);
  values.fill(1, 0, 256);
  values.fill(4, 256, 512);
  values.fill(8, 512, 516);
  values[516] = 100;
  const zones = new Uint32Array(rowCount);
  zones.fill(1, 512);
  zones[516] = 0xffffffff;
  const pack = (top: number, bottom: number) =>
    getGPUInequalityParameterValues({palmaTopShare: top, palmaBottomShare: bottom});
  const initial = pack(2 ** -26, 2 ** -26);
  const valuesBuffer = createInputBuffer(device, values);
  const zonesBuffer = createInputBuffer(device, zones);
  const parametersBuffer = createInputBuffer(device, initial);
  const outputBuffer = createOutputBuffer(device, 2);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      new GPUInequality({
        mode,
        values: importGraphBuffer(graph, 'values', valuesBuffer, 'float32', rowCount),
        zoneIds: importGraphBuffer(graph, 'zones', zonesBuffer, 'uint32', rowCount),
        parameters: importGraphBuffer(
          graph,
          'parameters',
          parametersBuffer,
          'float32',
          initial.length
        ),
        zoneCount: 2,
        lorenzKnotCount: 2,
        output: {palma: importGraphBuffer(graph, 'palma', outputBuffer, 'float32', 2)}
      })
    );
    const compiled = graph.compile();
    try {
      for (const share of [2 ** -26, 2 ** -60]) {
        parametersBuffer.write(pack(share, share));
        submitGraph(device, compiled);
        const [unequal, equal] = await readFloat32(outputBuffer);
        expect(equal).toBe(1);
        expect(unequal).toBeCloseTo(4, 5);
      }
      parametersBuffer.write(pack(0.75, 0.5));
      submitGraph(device, compiled);
      // Zone 0: 256 richest rows at 4, then 128 at 1. The bottom takes 256 at 1.
      // Zone 1: the constant income makes the ratio equal the population-share ratio.
      const [unequal, equal] = await readFloat32(outputBuffer);
      expect(unequal).toBeCloseTo(4.5, 5);
      expect(equal).toBeCloseTo(1.5, 5);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [valuesBuffer, zonesBuffer, parametersBuffer, outputBuffer])
      buffer.destroy();
  }
});

type NaturalBreaksFrame = {values: Float32Array; classCount: number};

async function runNaturalBreaksFrames(
  frames: readonly NaturalBreaksFrame[],
  maximumClassCount: number
): Promise<{classCount: number; breaks: number[]; counts: number[]}[]> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [first] = frames;
  const pack = (classCount: number) =>
    getGPUClassBreaksParameterValues({method: 'natural-breaks', classCount}, maximumClassCount);
  const initialParameters = pack(first.classCount);
  const valuesBuffer = createInputBuffer(device, first.values);
  const parametersBuffer = createInputBuffer(device, initialParameters);
  const breaksBuffer = createOutputBuffer(device, maximumClassCount + 1);
  const classCountBuffer = createOutputBuffer(device, 1);
  const classCountsBuffer = createOutputBuffer(device, maximumClassCount);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      new GPUClassBreaks({
        values: importGraphBuffer(graph, 'values', valuesBuffer, 'float32', first.values.length),
        parameters: importGraphBuffer(
          graph,
          'parameters',
          parametersBuffer,
          'float32',
          initialParameters.length
        ),
        methods: ['natural-breaks'],
        maximumClassCount,
        naturalBreaksBinCount: 64,
        output: {
          breaks: importGraphBuffer(
            graph,
            'breaks',
            breaksBuffer,
            'float32',
            maximumClassCount + 1
          ),
          classCount: importGraphBuffer(graph, 'class-count', classCountBuffer, 'uint32', 1),
          classCounts: importGraphBuffer(
            graph,
            'class-counts',
            classCountsBuffer,
            'uint32',
            maximumClassCount
          )
        }
      })
    );
    const compiled = graph.compile();
    try {
      const results = [];
      for (const {values, classCount} of frames) {
        valuesBuffer.write(values);
        parametersBuffer.write(pack(classCount));
        submitGraph(device, compiled);
        const [producedClassCount] = await readUint32(classCountBuffer);
        results.push({
          classCount: producedClassCount,
          breaks: await readFloat32(breaksBuffer),
          counts: await readUint32(classCountsBuffer)
        });
      }
      return results;
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      valuesBuffer,
      parametersBuffer,
      breaksBuffer,
      classCountBuffer,
      classCountsBuffer
    ]) {
      buffer.destroy();
    }
  }
}

it('natural breaks keeps finite cuts through the bulk pass and replay after a wide span', async () => {
  const minimum = -MAXIMUM_FLOAT32;
  const maximum = MAXIMUM_FLOAT32;
  const inside = 2 ** 126;
  const frames = [
    // The four central rows share one coarse bin, forcing the bulk pass to split it.
    {values: Float32Array.of(minimum, 1, 2, maximum, minimum, 1, 2, maximum), classCount: 4},
    {
      values: Float32Array.of(minimum, -inside, inside, maximum, minimum, -inside, inside, maximum),
      classCount: 2
    },
    {values: Float32Array.of(-8, -7, 6, 8, -9, -8, 7, 9), classCount: 2}
  ];
  const results = await runNaturalBreaksFrames(frames, 4);
  for (const [index, {values, classCount}] of frames.entries()) {
    const expected = getNaturalBreaksOracle(values, classCount);
    expect(results[index].classCount).toBe(classCount);
    expect(results[index].breaks.slice(0, classCount + 1)).toEqual(expected.breaks);
    expect(results[index].counts.slice(0, classCount)).toEqual(expected.counts);
  }
});

it('natural breaks refines a cut between two rows in the same coarse bin over a wide span', async () => {
  const values = getWideRefinementFixture();
  const scale = 2 ** 122;
  const [result] = await runNaturalBreaksFrames([{values, classCount: 2}], 2);
  // Coarse assignment and snapping always keep the two interior rows together. Only refinement
  // can move the cut between them and give 257 rows to each class.
  expect(result).toEqual({
    classCount: 2,
    breaks: [-32 * scale, 0.75 * scale, 32 * scale],
    counts: [257, 257]
  });
});

it('natural breaks publishes no classes for a subnormal-only range with a nonzero value', async () => {
  const subnormal = 2 ** -149;
  const [unsupported, singleton, normal] = await runNaturalBreaksFrames(
    [
      {values: Float32Array.of(0, subnormal), classCount: 2},
      {values: Float32Array.of(subnormal, subnormal), classCount: 2},
      {values: Float32Array.of(0, 1), classCount: 2}
    ],
    2
  );
  expect(unsupported).toEqual({classCount: 0, breaks: [NaN, NaN, NaN], counts: [0, 0]});
  expect(singleton).toEqual({classCount: 1, breaks: [subnormal, subnormal, NaN], counts: [2, 0]});
  expect(normal).toEqual({classCount: 2, breaks: [0, 1, 1], counts: [1, 1]});
});
