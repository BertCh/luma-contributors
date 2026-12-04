// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSpaceTimeDiggleTest,
  GPU_SPACE_TIME_DIGGLE_SUMMARY,
  GPU_SPACE_TIME_DIGGLE_SUMMARY_LENGTH
} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPUSpaceTimeParameterValues,
  GPUKnoxTest,
  GPU_SPACE_TIME_SUMMARY,
  GPU_SPACE_TIME_SUMMARY_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {addKernelPass as addRegressionPass} from '../../../../website/src/gpu/runs/entries/regression-weights/shared/kernel';
import {addKernelPass as addEventPass} from '../../../../website/src/gpu/runs/entries/space-time-events/_lib/kernel';
import {drawReferenceHistogram as drawEventHistogram} from '../../../../website/src/gpu/runs/entries/space-time-events/_lib/permutation-chart';
import {drawReferenceHistogram as drawStatisticsHistogram} from '../../../../website/src/gpu/runs/entries/spatial-statistics/shared/permutation-chart';
import {
  DIGGLE_EXPECTED,
  DIGGLE_INPUT,
  DIGGLE_OPTIONS
} from '../../../analysis/test/gpu-dataframe/pair-statistics/pair-output-oracles-fixture';
import {RecipeTestFixture} from '../../../analysis/test/gpu-spatial-analysis/recipes/recipe-harness';
import {computeKnoxOracle} from '../../../analysis/test/gpu-spatial-analysis/space-time-tests/space-time-oracle';
import {
  CHART_RECTANGLE,
  KNOX_SEEDED_COUNTS,
  WORLD,
  wrapRunBuffer
} from './website-run-helpers-reference';

test('seeded Diggle results fill the event chart', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'website-diggle-fixture');
  try {
    const {graph} = fixture;
    const d = fixture.output('diggle-d', 'float32', 4);
    const statistics = fixture.output('statistics', 'float32', 6);
    const summary = fixture.output('summary', 'float32', GPU_SPACE_TIME_DIGGLE_SUMMARY_LENGTH);
    graph.add(
      new GPUSpaceTimeDiggleTest({
        ...DIGGLE_OPTIONS,
        gridSize: [2, 2],
        positions: fixture.input('positions', DIGGLE_INPUT.positions, 'float32x2', 4),
        times: fixture.input('times', DIGGLE_INPUT.times, 'float32', 4),
        parameters: fixture.input('parameters', DIGGLE_INPUT.parameters, 'float32', 11),
        randomParameters: fixture.input('random', DIGGLE_INPUT.randomParameters, 'uint32', 2),
        output: {d: d.view, statistics: statistics.view, summary: summary.view}
      })
    );

    const histogram = wrapRunBuffer('bins', fixture.output('bins', 'float32', 4));

    const captureChart = async () => {
      statistics.buffer.write(new Float32Array(6).fill(NaN));
      histogram.write(new Float32Array(4).fill(NaN));
      fixture.run();
      const samples = await fixture.readFloat32(statistics, 6);
      const observed = (await fixture.readFloat32(summary, GPU_SPACE_TIME_DIGGLE_SUMMARY_LENGTH))[
        GPU_SPACE_TIME_DIGGLE_SUMMARY.observed
      ];
      const chart = drawEventHistogram({
        histogram,
        samples,
        observed,
        start: 1,
        sampleCount: 5,
        rectangle: CHART_RECTANGLE,
        world: WORLD
      });
      const bins = await fixture.readFloat32(histogram, 4);
      return {bins, chart, samples};
    };
    const initial = await captureChart();
    DIGGLE_EXPECTED.statistics.forEach((expected, slot) => {
      expect(Math.abs(initial.samples[slot] - expected)).toBeLessThan(2e-4);
    });
    // Exclude the observed slot: the five shuffles give four low and one high count.
    expect(initial.bins).toEqual([1, 0, 0, 0.25]);
    const meanX = expect.closeTo(21 / 11, 5);
    const observedX = expect.closeTo(53 / 11, 5);
    expect(initial.chart.glyphs).toEqual([
      {shape: 'line', from: [1, 0.5], to: [5, 0.5]},
      {shape: 'line', from: [meanX, 0.5], to: [meanX, 1], dashed: true},
      {shape: 'line', from: [observedX, 0.5], to: [observedX, 1.06]}
    ]);
    expect(await captureChart()).toEqual(initial);
  } finally {
    fixture.destroy();
  }
});

test('ordered Knox draws fill the spatial-statistics chart', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'website-knox-fixture');
  try {
    const offsets = Uint32Array.of(0, 2, 2, 2, 2);
    const neighbors = Uint32Array.of(1, 2);
    const times = Float32Array.of(0, 1, 9, 20);
    const permutationCount = 31;
    const seed = 1;
    const timeThreshold = 1;
    const statistics = fixture.output('statistics', 'uint32', permutationCount + 1);
    const summary = fixture.output('summary', 'float32', GPU_SPACE_TIME_SUMMARY_LENGTH);
    const histogram = wrapRunBuffer('bins', fixture.output('bins', 'float32', 4));
    fixture.graph.add(
      new GPUKnoxTest({
        pairs: {
          offsets: fixture.input('offsets', offsets, 'uint32', offsets.length),
          neighbors: fixture.input('neighbors', neighbors, 'uint32', neighbors.length),
          weights: fixture.input('weights', Float32Array.of(1, 1), 'float32', neighbors.length)
        },
        times: fixture.input('times', times, 'float32', times.length),
        parameters: fixture.parameters(
          'parameters',
          'uint32',
          getGPUSpaceTimeParameterValues({seed, permutationCount, timeThreshold})
        ),
        maximumPermutations: permutationCount,
        output: {statistics: statistics.view, summary: summary.view}
      })
    );
    const reference = computeKnoxOracle(
      {offsets, neighbors},
      times,
      seed,
      permutationCount,
      timeThreshold
    );
    // The only close time pair is (0, 1). Each shuffle has 0 or 1 qualifying spatial pairs.
    expect(reference.statistics[0]).toBe(1);
    const ones = KNOX_SEEDED_COUNTS.filter(count => count === 1).length;
    const zeros = permutationCount - ones;
    expect(ones).toBeGreaterThan(0);
    expect(zeros).toBeGreaterThan(0);
    const tallest = Math.max(ones, zeros);
    const expectedBins = Array.from(Float32Array.of(zeros / tallest, 0, 0, ones / tallest));
    const expectedMean = ones / permutationCount;
    const meanX = expect.closeTo(1 + (4 * (expectedMean + 0.05)) / 1.1, 12);
    const observedX = expect.closeTo(53 / 11, 12);

    fixture.run();
    const samples = await fixture.readUint32(statistics, permutationCount + 1);
    expect(samples[0]).toBe(reference.statistics[0]);
    expect(samples.slice(1)).toEqual(KNOX_SEEDED_COUNTS);
    const diagnostics = await fixture.readFloat32(summary, GPU_SPACE_TIME_SUMMARY_LENGTH);
    const chart = drawStatisticsHistogram({
      histogram,
      samples,
      observed: diagnostics[GPU_SPACE_TIME_SUMMARY.observed],
      pseudoP: diagnostics[GPU_SPACE_TIME_SUMMARY.pseudoPGreater],
      start: 1,
      sampleCount: permutationCount,
      rectangle: CHART_RECTANGLE,
      world: WORLD
    });
    expect(await fixture.readFloat32(histogram, 4)).toEqual(expectedBins);
    expect(chart.summary).toEqual({
      mean: expectedMean,
      greaterCount: ones,
      sampleCount: permutationCount
    });
    expect(chart.glyphs).toEqual([
      {shape: 'line', from: [1, 0.5], to: [5, 0.5]},
      {shape: 'line', from: [meanX, 0.5], to: [meanX, 1], dashed: true},
      {shape: 'line', from: [observedX, 0.5], to: [observedX, 1.06]}
    ]);
  } finally {
    fixture.destroy();
  }
});

test.each([
  {group: 'space-time-events', addPass: addEventPass},
  {group: 'regression-weights', addPass: addRegressionPass}
])('$group copies signed, offset rows across a workgroup boundary', async ({addPass}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'run-kernel-copy-fixture');
  try {
    const {graph} = fixture;
    const rowCount = 257;
    const bufferLength = rowCount + 2;
    const input = fixture.output('input', 'sint32', bufferLength);
    const output = fixture.output('output', 'float32', bufferLength);
    const expected = Array.from({length: rowCount}, (_, row) => -300 - row);
    input.buffer.write(Int32Array.of(41, ...expected, 42));
    output.buffer.write(new Float32Array(bufferLength).fill(71));
    const source = wrapRunBuffer('source', {
      buffer: input.buffer,
      view: graph.createDataView(input.view.buffer, {
        format: 'sint32',
        length: rowCount + 1,
        byteOffset: 4
      })
    });
    const destination = wrapRunBuffer('destination', {
      buffer: output.buffer,
      view: graph.createDataView(output.view.buffer, {
        format: 'float32',
        length: rowCount + 1,
        byteOffset: 4
      })
    });
    addPass(
      {graph},
      {
        id: 'copy-signed-rows',
        invocationCount: rowCount,
        bindings: [
          {name: 'source', buffer: source, access: 'read'},
          {name: 'destination', buffer: destination, access: 'read_write'}
        ],
        body: 'destination[destinationOffset + index] = f32(source[sourceOffset + index]);'
      }
    );
    fixture.run();
    const rows = await fixture.readFloat32(output, bufferLength);
    // Copy through the last lane of workgroup 0 and the first lane of workgroup 1.
    expect(rows.slice(256)).toEqual([-555, -556, 71]);
    expect(rows).toEqual([71, ...expected, 71]);
  } finally {
    fixture.destroy();
  }
});
