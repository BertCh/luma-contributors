// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUClassBreaksParameterValues,
  type GPUClassBreaksMethod
} from '../../../src/dataframe-analysis/column-classification/class-breaks-parameters';
import {
  GPUClassBreaks,
  type GPUClassBreaksProps
} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {computeNaturalBreaksOracle} from './natural-breaks-oracle';

type Frame = {
  values: Float32Array;
  mask: Uint32Array;
  classCount: number;
  method?: GPUClassBreaksMethod;
  parameterValues?: Float32Array;
  expected?: ReturnType<typeof computeNaturalBreaksOracle>;
  expectedEndpointWords?: readonly [number, number];
  expectedBreakWords?: readonly number[];
};

async function checkFrames(
  maximumClassCount: number,
  [first, ...replays]: readonly [Frame, ...Frame[]],
  options: Pick<GPUClassBreaksProps, 'methods' | 'naturalBreaksExactStorage'> = {}
) {
  const {methods = ['natural-breaks'], naturalBreaksExactStorage = 'divide-and-conquer'} = options;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const rowCount = first.values.length;
  const pack = ({method = 'natural-breaks', classCount, parameterValues}: Frame) =>
    parameterValues ?? getGPUClassBreaksParameterValues({method, classCount}, maximumClassCount);
  const parameters = pack(first);
  const valuesBuffer = createInputBuffer(device, first.values);
  const maskBuffer = createInputBuffer(device, first.mask);
  const parameterBuffer = createInputBuffer(device, parameters);
  const breaksBuffer = createOutputBuffer(device, maximumClassCount + 1);
  const classCountBuffer = createOutputBuffer(device, 1);
  const classCountsBuffer = createOutputBuffer(device, maximumClassCount);
  try {
    graph.add(
      new GPUClassBreaks({
        values: importGraphBuffer(graph, 'values', valuesBuffer, 'float32', rowCount),
        mask: importGraphBuffer(graph, 'mask', maskBuffer, 'uint32', rowCount),
        parameters: importGraphBuffer(
          graph,
          'parameters',
          parameterBuffer,
          'float32',
          parameters.length
        ),
        maximumClassCount,
        methods,
        naturalBreaksMode: 'exact',
        naturalBreaksExactStorage,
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
      for (const frame of [first, ...replays]) {
        valuesBuffer.write(frame.values);
        maskBuffer.write(frame.mask);
        parameterBuffer.write(pack(frame));
        submitGraph(device, compiled);
        const expected =
          frame.expected ??
          computeNaturalBreaksOracle(frame.values, frame.mask, frame.classCount, maximumClassCount);
        expect(await readUint32(classCountBuffer)).toEqual([expected.classCount]);
        expect(await readUint32(classCountsBuffer)).toEqual(expected.classCounts);
        // Interior zero comparisons use numeric membership. Endpoint fixtures also check raw bits.
        expect((await readFloat32(breaksBuffer)).map(value => (value === 0 ? 0 : value))).toEqual(
          expected.breaks
        );
        if (frame.expectedEndpointWords) {
          const words = await readUint32(breaksBuffer);
          expect([words[0], words[expected.classCount]]).toEqual(frame.expectedEndpointWords);
        }
        if (frame.expectedBreakWords) {
          expect(await readUint32(breaksBuffer)).toEqual(frame.expectedBreakWords);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      valuesBuffer,
      maskBuffer,
      parameterBuffer,
      breaksBuffer,
      classCountBuffer,
      classCountsBuffer
    ]) {
      buffer.destroy();
    }
  }
}

it('preserves the weights of 8193 selected finite rows and resets results on replay', async () => {
  const rowCount = 8197;
  const values = Float32Array.from({length: rowCount}, (_, index) => (index % 2 === 0 ? 4 : 2));
  values.set([0, NaN, -Infinity, Infinity, -10000000], 8192);
  const mask = new Uint32Array(rowCount).fill(1);
  mask[rowCount - 1] = 0;
  expect(computeNaturalBreaksOracle(values, mask, 2, 2)).toEqual({
    breaks: [0, 4, 4],
    classCount: 2,
    classCounts: [4098, 4097]
  });
  const zeros = new Float32Array(rowCount);
  zeros[0] = -0;
  const zeroMask = new Uint32Array(rowCount);
  zeroMask.set([1, 1]);
  await checkFrames(2, [
    {values, mask, classCount: 2},
    {values, mask: new Uint32Array(rowCount), classCount: 2},
    {values: zeros, mask: zeroMask, classCount: 2, expectedEndpointWords: [0x80000000, 0x00000000]},
    {values, mask, classCount: 2}
  ]);
}, 120_000);

it('copies every quantile probability and invalidates all edges when a late custom edge is NaN', async () => {
  const classCount = 64;
  const values = Float32Array.from({length: classCount + 1}, (_, index) => index);
  const mask = new Uint32Array(values.length).fill(1);
  const expected = {
    breaks: Array.from(values),
    classCount,
    classCounts: Array.from({length: classCount}, (_, index) => (index === classCount - 1 ? 2 : 1))
  };
  const custom = getGPUClassBreaksParameterValues(
    {method: 'custom', customEdges: values},
    classCount
  );
  const invalidCustom = custom.slice();
  invalidCustom[invalidCustom.length - 1] = NaN;
  const quantileFrame = {values, mask, method: 'quantile', classCount, expected} as const;
  await checkFrames(
    classCount,
    [
      quantileFrame,
      {values, mask, classCount, parameterValues: custom, expected},
      {
        values,
        mask,
        classCount,
        parameterValues: invalidCustom,
        expected: {
          breaks: Array<number>(classCount + 1).fill(NaN),
          classCount: 0,
          classCounts: Array<number>(classCount).fill(0)
        }
      },
      quantileFrame
    ],
    {methods: ['quantile', 'custom']}
  );
}, 60_000);

it('searches all split tiles above 8192 distinct rows and includes a final partial tile', async () => {
  const rowCount = 8194;
  const values = Float32Array.from({length: rowCount}, (_, index) => index);
  const mask = new Uint32Array(rowCount).fill(1);
  const outlierValues = values.slice();
  const outlier = 2 ** 30;
  outlierValues[257] = outlier;
  const outlierMask = new Uint32Array(rowCount).fill(1, 0, 258);
  await checkFrames(2, [
    {
      values,
      mask,
      classCount: 2,
      // SSE for m consecutive integers is m(m² - 1) / 12, minimized jointly at equal lengths.
      expected: {breaks: [0, 4097, 8193], classCount: 2, classCounts: [4097, 4097]}
    },
    {
      values: outlierValues,
      mask: outlierMask,
      classCount: 2,
      // The last of 257 splits has 256 ordinary candidates before it. Mixing the outlier with
      // even one ordinary value costs vastly more than the SSE of the ordinary prefix.
      expected: {breaks: [0, outlier, outlier], classCount: 2, classCounts: [257, 1]}
    }
  ]);
}, 120_000);

it('preserves the split chosen by a low limb when float32 or float64 rounds the costs together', async () => {
  const mask = Uint32Array.of(1, 1, 1);
  const expected = {breaks: [-1, 1, 1], classCount: 2, classCounts: [2, 1]};
  const moderateGap = Float32Array.of(-1, -(2 ** -30), 1);
  expect(computeNaturalBreaksOracle(moderateGap, mask, 2, 2)).toEqual(expected);
  // For t > 0, (1 - t)^2 / 2 < (1 + t)^2 / 2. The former assigns [-1, -t] together.
  // The float64 oracle cannot distinguish these costs at t = 2^-65.
  await checkFrames(2, [
    {values: moderateGap, mask, classCount: 2},
    {values: Float32Array.of(-1, -(2 ** -65), 1), mask, classCount: 2, expected}
  ]);
}, 60_000);

it.each([
  'materialized',
  'recompute',
  'divide-and-conquer'
] as const)('publishes the exact endpoint words for a singleton subnormal with %s storage', async naturalBreaksExactStorage => {
  const subnormal = 2 ** -149;
  await checkFrames(
    1,
    [
      {
        values: Float32Array.of(subnormal),
        mask: Uint32Array.of(1),
        classCount: 1,
        expected: {breaks: [subnormal, subnormal], classCount: 1, classCounts: [1]},
        expectedEndpointWords: [1, 1]
      }
    ],
    {naturalBreaksExactStorage}
  );
}, 60_000);

it('fits 65 classes to 66 distinct values and merges the unique closest pair', async () => {
  const values = Float32Array.from({length: 66}, (_, index) => index * 10);
  values[65] = 641;
  values.reverse();
  const mask = new Uint32Array(values.length).fill(1);
  const expected = computeNaturalBreaksOracle(values, mask, 65, 65);
  expect(expected.breaks.slice(-3)).toEqual([630, 640, 641]);
  expect(expected.classCounts.slice(-3)).toEqual([1, 1, 2]);
  await checkFrames(65, [{values, mask, classCount: 65}]);
}, 120_000);

it('preserves subnormal split words on the exact route', async () => {
  const subnormal = 2 ** -149;
  await checkFrames(2, [
    {
      values: Float32Array.of(0, subnormal),
      mask: Uint32Array.of(1, 1),
      classCount: 2,
      expectedBreakWords: [0, 1, 1]
    }
  ]);
}, 60_000);

it('separates one-ulp clusters between opposite extremes, breaks ties by lowest split, and replays another method', async () => {
  const maximum = Math.fround((2 - 2 ** -23) * 2 ** 127);
  const unit = 2 ** -23;
  const values = Float32Array.of(
    maximum,
    1 + 4 * unit,
    1,
    1 + unit,
    1 + 3 * unit,
    -maximum,
    NaN,
    0
  );
  const mask = Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0);
  expect(computeNaturalBreaksOracle(values, mask, 4, 4).breaks).toEqual([
    -maximum,
    1,
    1 + 3 * unit,
    maximum,
    maximum
  ]);
  const tie = Float32Array.of(1, -1, 0, NaN, NaN, NaN, NaN, NaN);
  await checkFrames(
    4,
    [
      {values, mask, classCount: 4},
      {
        values: Float32Array.of(0, 1, 2, 3, 4, 2, 2, 4),
        mask: new Uint32Array(8).fill(1),
        classCount: 2,
        method: 'equal-interval',
        expected: {breaks: [0, 2, 4, NaN, NaN], classCount: 2, classCounts: [2, 6, 0, 0]}
      },
      {
        values: Float32Array.of(30, 0, 1, 10, 11, 31, NaN, 42),
        mask,
        classCount: 3,
        expected: {breaks: [0, 10, 30, 31, NaN], classCount: 3, classCounts: [2, 2, 2, 0]}
      },
      {values: tie, mask, classCount: 2},
      {values: tie, mask, classCount: 4},
      {values, mask, classCount: 4}
    ],
    {methods: ['natural-breaks', 'equal-interval']}
  );
}, 60_000);
