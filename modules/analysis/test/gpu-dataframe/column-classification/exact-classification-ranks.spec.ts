// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../../src/analysis-core/kernels/uint64-wgsl';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUClassBreaksParameterValues,
  GPU_CLASS_BREAKS_PARAMETER_HEADER_LENGTH
} from '../../../src/dataframe-analysis/column-classification/class-breaks-parameters';
import {
  getGPUColumnQuantilesParameterValues,
  getGPUColumnQuantilesRationalProbabilityValues
} from '../../../src/dataframe-analysis/column-classification/column-quantiles-parameters';
import {GPUClassBreaks} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks';
import {GPUColumnQuantiles} from '../../../src/dataframe-analysis/column-classification/gpu-column-quantiles';
import {
  CLASS_BREAKS_INTEGER_QUANTILE_RANK_WGSL,
  DYADIC_ORDER_STATISTIC_RANK_WGSL,
  RATIONAL_ORDER_STATISTIC_RANK_WGSL
} from '../../../src/dataframe-analysis/column-classification/order-statistic-wgsl';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getFilterRanksOracle,
  getFloatWords,
  getLegacyClassBreaksOracle,
  getNearestFloat32ProbabilityWord,
  getQuantileRankOracle,
  getRepeatedValue,
  RANK_BOUNDARY_COUNTS,
  type ExactProbability
} from './exact-classification-ranks-oracle';

it('matches integer rank arithmetic on both sides of 2^24 and at the largest supported count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The extra odd numerators in the subnormal-probability cases exercise both directions of
  // ties-to-even rounding. The largest count also exercises a carry into the next exponent.
  const cases = [...RANK_BOUNDARY_COUNTS, 2 ** 24 + 2, 2 ** 24 + 4, 2 ** 31 - 1].flatMap(count =>
    (
      [
        [
          [1n, 3n],
          [1n, 2n]
        ],
        [
          [3n, 4n],
          [0n, 1n]
        ],
        [
          [16_777_215n, 16_777_216n],
          [16_777_215n, 16_777_216n]
        ],
        [
          [1n, 1n],
          [1n, 1n]
        ],
        [
          [1n, 2n ** 149n],
          [1n, 2n ** 149n]
        ]
      ] satisfies readonly (readonly [ExactProbability, ExactProbability])[]
    ).map(([classProbability, filterProbability]) => ({count, classProbability, filterProbability}))
  );
  cases.push({
    count: 1_619_001_344,
    classProbability: [2n ** 23n + 1n, 2n ** 55n],
    filterProbability: [16_777_215n, 16_777_216n]
  });
  const graph = new GPUCommandGraph<undefined>(device);
  const input = createInputBuffer(
    device,
    Uint32Array.from(
      cases.flatMap(({count, classProbability, filterProbability}) => [
        count,
        getNearestFloat32ProbabilityWord(classProbability),
        getNearestFloat32ProbabilityWord(filterProbability)
      ])
    )
  );
  const result = createOutputBuffer(device, cases.length * 4);
  try {
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'classification-ranks',
        operation: 'ExactClassificationRanksSpec',
        invocationCount: cases.length,
        bindings: [
          {
            name: 'inputs',
            view: importGraphBuffer(graph, 'inputs', input, 'uint32'),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'ranks',
            view: importGraphBuffer(graph, 'ranks', result, 'uint32'),
            type: 'u32',
            access: 'read_write'
          }
        ],
        declarations: `${UINT64_WGSL}
${RATIONAL_ORDER_STATISTIC_RANK_WGSL}
${DYADIC_ORDER_STATISTIC_RANK_WGSL}
${CLASS_BREAKS_INTEGER_QUANTILE_RANK_WGSL}`,
        body: `let count = inputs[inputsOffset + 3u * index];
  let probability = bitcast<f32>(inputs[inputsOffset + 3u * index + 1u]);
  let bound = bitcast<f32>(inputs[inputsOffset + 3u * index + 2u]);
  let rank = getClassBreaksIntegerQuantileRank(count, 1u, 3u, probability);
  let base = ranksOffset + 4u * index;
  ranks[base] = rank.lower;
  ranks[base + 1u] = bitcast<u32>(rank.fraction);
  ranks[base + 2u] = getExactPercentileFilterRank(count, bound, false);
  ranks[base + 3u] = getExactPercentileFilterRank(count, bound, true);`
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const actual = await readUint32(result);
      const expected = cases.flatMap(({count, classProbability, filterProbability}) => {
        const rank = getQuantileRankOracle(count, classProbability);
        return [
          rank.lower,
          getFloatWords(Float32Array.of(rank.fraction))[0],
          ...getFilterRanksOracle(count, filterProbability)
        ];
      });
      expect(actual).toEqual(expected);
    } finally {
      compiled.destroy();
    }
  } finally {
    input.destroy();
    result.destroy();
  }
});

it('replays large class breaks and both filter cuts using the population counted on the GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const chunkLength = 8_388_608;
  const count = 2 * chunkLength + 1;
  const chunk = new Float32Array(chunkLength).fill(30);
  chunk.fill(6, 0, 2_796_203);
  chunk.fill(18, 2_796_203, 4_194_304);

  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];
  try {
    const track = (buffer: Buffer) => {
      buffers.push(buffer);
      return buffer;
    };
    const input = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      data: Float32Array | Uint32Array
    ) => importGraphBuffer(graph, name, track(createInputBuffer(device, data)), format);
    const sharedBuffer = track(createInputBuffer(device, chunk));
    const sharedChunk = importGraphBuffer(graph, 'shared', sharedBuffer, 'float32');
    const extraBuffer = track(createInputBuffer(device, Float32Array.of(30, NaN, NaN)));
    const extra = importGraphBuffer(graph, 'extra', extraBuffer, 'float32');
    // Reuse the same 32 MiB payload for both logical chunks and both contributors.
    const values = createVectorView('values', 'float32', [sharedChunk, extra, sharedChunk]);
    const breaks = track(createOutputBuffer(device, 8));
    const classCount = track(createOutputBuffer(device, 1));
    const quantiles = track(createOutputBuffer(device, 1));
    const validCount = track(createOutputBuffer(device, 1));
    const filterBounds = track(createOutputBuffer(device, 2));
    const classParameters = (classCount: number) =>
      getGPUClassBreaksParameterValues({method: 'quantile', classCount}, 7);
    const quantileParameters = (filterRange: [number, number]) =>
      getGPUColumnQuantilesParameterValues({quantiles: [0], filterRange});
    const classControls = track(createInputBuffer(device, classParameters(3)));
    const quantileControls = track(createInputBuffer(device, quantileParameters([0.5, 0.5])));
    graph.add(
      new GPUClassBreaks({
        values,
        methods: ['quantile'],
        maximumClassCount: 7,
        parameters: importGraphBuffer(graph, 'class-controls', classControls, 'float32'),
        output: {
          breaks: importGraphBuffer(graph, 'breaks', breaks, 'float32'),
          classCount: importGraphBuffer(graph, 'class-count', classCount, 'uint32')
        }
      })
    );
    graph.add(
      new GPUColumnQuantiles({
        values,
        quantileCount: 1,
        parameters: importGraphBuffer(graph, 'quantile-controls', quantileControls, 'float32'),
        rationalProbabilities: input(
          'rational',
          'uint32',
          getGPUColumnQuantilesRationalProbabilityValues([[1, 2]])
        ),
        output: {
          quantiles: importGraphBuffer(graph, 'quantiles', quantiles, 'float32'),
          validCount: importGraphBuffer(graph, 'valid-count', validCount, 'uint32'),
          filterBounds: importGraphBuffer(graph, 'filter-bounds', filterBounds, 'float32')
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const runs = [
        [6, 5_592_406],
        [18, 2_796_202],
        [30, 8_388_609]
      ] as const;
      const innerEdges = [1n, 2n].map(numerator => {
        const rank = getQuantileRankOracle(count, [numerator, 3n]);
        const lower = getRepeatedValue(rank.lower, runs);
        const upper = getRepeatedValue(rank.lower + 1, runs);
        return Math.fround(lower + Math.fround((upper - lower) * rank.fraction));
      });
      expect(innerEdges).toEqual([10, 30]);
      expect(await readUint32(breaks, 4)).toEqual(
        getFloatWords(Float32Array.of(6, ...innerEdges, 30))
      );
      expect(await readUint32(classCount)).toEqual([3]);
      expect(await readUint32(validCount)).toEqual([count]);
      expect(await readUint32(quantiles)).toEqual(getFloatWords(Float32Array.of(30)));
      const bounds = getFilterRanksOracle(count, [1n, 2n]).map(rank =>
        getRepeatedValue(rank, runs)
      );
      expect(bounds).toEqual([30, 30]);
      expect(await readUint32(filterBounds)).toEqual(getFloatWords(Float32Array.from(bounds)));

      // The two aliased rows move the gap between 18 and 30 to ranks 8,388,609/8,388,610.
      // At 16,777,219 valid rows the legacy lower product rounds up to the first 30.
      sharedBuffer.write(Float32Array.of(18), 4_194_304 * Float32Array.BYTES_PER_ELEMENT);
      extraBuffer.write(Float32Array.of(30, 30, 30));
      classControls.write(Uint32Array.of(0x80000001), GPU_CLASS_BREAKS_PARAMETER_HEADER_LENGTH * 4);
      submitGraph(device, compiled, undefined);
      expect(await readUint32(validCount)).toEqual([16_777_219]);
      expect(await readUint32(filterBounds)).toEqual(getFloatWords(Float32Array.of(18, 18)));
      expect(await readUint32(classCount)).toEqual([0]);
      for (const word of await readUint32(breaks)) {
        expect(word & 0x7fffffff).toBeGreaterThan(0x7f800000);
      }

      // Keep the same logical population and compiled shaders, but leave only ten finite values.
      // The legacy lower cutoff at the packed 0.7 is rank 7 (7); exact arithmetic gives rank 6 (5).
      chunk.fill(NaN);
      chunk.set([0, 2, 4, 7]);
      sharedBuffer.write(chunk);
      extraBuffer.write(Float32Array.of(5, 9, NaN));
      classControls.write(classParameters(7));
      quantileControls.write(quantileParameters([0.7, 1]));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(validCount)).toEqual([10]);
      expect(await readUint32(classCount)).toEqual([7]);
      expect(await readUint32(filterBounds)).toEqual(getFloatWords(Float32Array.of(7, 9)));
      expect(await readUint32(breaks)).toEqual(
        getFloatWords(getLegacyClassBreaksOracle([0, 0, 2, 2, 4, 4, 5, 7, 7, 9], 7))
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}, 90_000);

it('preserves ordinary quantile break words and rational filter mask on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];
  try {
    const track = (buffer: Buffer) => {
      buffers.push(buffer);
      return buffer;
    };
    const values = Float32Array.of(7, 0, 9, 2, 6, 7, 0, 4, 3, 5, Infinity, 100, NaN);
    const inputMask = Uint32Array.of(1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 0, 1);
    const classParameters = getGPUClassBreaksParameterValues(
      {method: 'quantile', classCount: 7},
      7
    );
    const valuesView = importGraphBuffer(
      graph,
      'values',
      track(createInputBuffer(device, values)),
      'float32'
    );
    const mask = importGraphBuffer(
      graph,
      'mask',
      track(createInputBuffer(device, inputMask)),
      'uint32'
    );
    const breaks = track(createOutputBuffer(device, 8));
    const classCount = track(createOutputBuffer(device, 1));
    const classCounts = track(createOutputBuffer(device, 7));
    const classControls = track(createInputBuffer(device, classParameters));
    graph.add(
      new GPUClassBreaks({
        values: valuesView,
        mask,
        methods: ['quantile'],
        maximumClassCount: 7,
        parameters: importGraphBuffer(graph, 'class-controls', classControls, 'float32'),
        output: {
          breaks: importGraphBuffer(graph, 'breaks', breaks, 'float32'),
          classCount: importGraphBuffer(graph, 'class-count', classCount, 'uint32'),
          classCounts: importGraphBuffer(graph, 'class-counts', classCounts, 'uint32')
        }
      })
    );
    const quantiles = track(createOutputBuffer(device, 1));
    const validCount = track(createOutputBuffer(device, 1));
    const bounds = track(createOutputBuffer(device, 2));
    const outputMask = track(createOutputBuffer(device, values.length));
    const parameters = (filterRange: [number, number]) =>
      getGPUColumnQuantilesParameterValues({quantiles: [0], filterRange});
    const controls = track(createInputBuffer(device, parameters([0.7, 1])));
    const rational = track(
      createInputBuffer(device, getGPUColumnQuantilesRationalProbabilityValues([[1, 2]]))
    );
    graph.add(
      new GPUColumnQuantiles({
        values: valuesView,
        mask,
        parameters: importGraphBuffer(graph, 'quantile-controls', controls, 'float32'),
        rationalProbabilities: importGraphBuffer(graph, 'rational', rational, 'uint32'),
        quantileCount: 1,
        output: {
          quantiles: importGraphBuffer(graph, 'quantiles', quantiles, 'float32'),
          validCount: importGraphBuffer(graph, 'valid-count', validCount, 'uint32'),
          filterBounds: importGraphBuffer(graph, 'bounds', bounds, 'float32'),
          outputMask: importGraphBuffer(graph, 'output-mask', outputMask, 'uint32')
        }
      })
    );
    const compiled = graph.compile();
    try {
      const sorted = [0, 0, 2, 3, 4, 5, 6, 7, 7, 9];
      const expectedBreaks = getLegacyClassBreaksOracle(sorted, 7);
      const counts = new Array<number>(7).fill(0);
      for (const value of [...sorted, Infinity]) {
        const classification = expectedBreaks.subarray(1, 7).filter(edge => edge <= value).length;
        counts[classification]++;
      }
      for (const [filterRange, expectedBounds] of [
        [
          [0.7, 1],
          [7, 9]
        ],
        [
          [0, 0.3],
          [0, 2]
        ],
        // The lower 49% cut selects the observation at rank 4, including that row.
        [
          [0.49, 1],
          [4, 9]
        ],
        [
          [NaN, NaN],
          [0, 9]
        ]
      ] satisfies [number[], number[]][]) {
        controls.write(parameters([filterRange[0], filterRange[1]]));
        submitGraph(device, compiled, undefined);
        expect(await readUint32(breaks)).toEqual(getFloatWords(expectedBreaks));
        expect(await readUint32(classCount)).toEqual([7]);
        expect(await readUint32(classCounts)).toEqual(counts);
        expect(await readUint32(validCount)).toEqual([10]);
        expect(await readUint32(quantiles)).toEqual(getFloatWords(Float32Array.of(4.5)));
        expect(await readUint32(bounds)).toEqual(getFloatWords(Float32Array.from(expectedBounds)));
        expect(await readUint32(outputMask)).toEqual(
          Array.from(values, (value, row) =>
            Number(
              inputMask[row] !== 0 &&
                Number.isFinite(value) &&
                value >= expectedBounds[0] &&
                value <= expectedBounds[1]
            )
          )
        );
      }
      classControls.write(Uint32Array.of(0x80000000), GPU_CLASS_BREAKS_PARAMETER_HEADER_LENGTH * 4);
      submitGraph(device, compiled, undefined);
      expectedBreaks[1] = 0;
      expect(await readUint32(classCount)).toEqual([7]);
      expect(await readUint32(breaks)).toEqual(getFloatWords(expectedBreaks));
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
