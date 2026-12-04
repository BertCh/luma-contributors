// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUEmergingHotSpots} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/gpu-emerging-hot-spots';
import {GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/emerging-hot-spot-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computePopulationSquaresReference,
  createPopulationSquaresFixtures,
  createPopulationSquaresRoundingBoundary
} from './population-squares-reference';

it('distinguishes square overflow, block sum overflow and overflow only in the final merge', () => {
  const {individualSquare, blockSum, finalSum} = createPopulationSquaresFixtures();
  const individual = computePopulationSquaresReference(
    individualSquare.values,
    individualSquare.sliceCount
  );
  expect(individual.globalStatistics).toEqual([4, 2 ** 63, 3 * 2 ** 126, Math.sqrt(3) * 2 ** 63]);
  expect(individual.squares.map(Math.fround)).toEqual([2 ** 126, 2 ** 126, 2 ** 126, Infinity]);
  expect(individual.scores[3]).toBeCloseTo(Math.sqrt(3), 12);

  const block = computePopulationSquaresReference(blockSum.values, blockSum.sliceCount);
  expect(block.globalStatistics[2]).toBe((35 / 12) * 2 ** 124);
  expect(block.squares.every(square => Number.isFinite(Math.fround(square)))).toBe(true);
  expect(Math.fround(block.squares.reduce((sum, square) => sum + square, 0))).toBe(Infinity);

  const final = computePopulationSquaresReference(
    finalSum.values,
    finalSum.sliceCount,
    finalSum.mask
  );
  expect(final.globalStatistics).toEqual([4, 0, 2 ** 126, 2 ** 63]);
  expect(final.squares).toEqual(new Array<number>(4).fill(2 ** 126));
  const blockPartial = Math.fround(final.squares[0] + final.squares[1]);
  expect(blockPartial).toBe(2 ** 127);
  expect(Math.fround(blockPartial + blockPartial)).toBe(Infinity);
  expect(final.scores.at(-1)).toBeNaN();
});

it('distinguishes loss of the mean correction and loss of the second block exponent', () => {
  const {residualCorrection, secondBlock} = createPopulationSquaresFixtures();
  const unit = 2 ** 63;
  const corrected = computePopulationSquaresReference(
    residualCorrection.values,
    residualCorrection.sliceCount
  ).globalStatistics;
  expect(corrected[1]).toBe(2 ** 86 + 0.75 * unit);
  expect(Math.fround(corrected[1]) - corrected[1]).toBe(unit / 4);
  expect(corrected[2]).toBe((27 / 16) * unit ** 2);
  expect(corrected[2]).not.toBe((28 / 16) * unit ** 2);

  const second = computePopulationSquaresReference(secondBlock.values, secondBlock.sliceCount);
  expect(second.squares.map(Math.fround)).toEqual([1, 1, Infinity, Infinity]);
  expect(second.globalStatistics).toEqual([4, 0, 2 ** 127, Math.sqrt(2 ** 127)]);
});

it('pins the float32 restoration boundary with ten sparse observations', () => {
  const {values, sliceCount} = createPopulationSquaresRoundingBoundary();
  const reference = computePopulationSquaresReference(values, sliceCount);
  const highest = 2 ** 64;
  const predecessor = highest * (1 - 2 ** -24);
  const maximumVariance = 2 ** 128 - 2 ** 104;
  const variance = (2 * highest ** 2 + 3 * predecessor ** 2) / 5;
  expect(reference.globalStatistics[1]).toBe(0);
  expect(reference.globalStatistics[2]).toBe(variance);
  expect(variance).toBeLessThan(maximumVariance);
  expect(Math.fround(variance)).toBe(maximumVariance);
  expect(reference.scores[0]).toBeCloseTo(1, 6);
  expect(reference.scores[1]).toBeCloseTo(-1, 6);

  const laneSum = values.reduce((sum, value) => {
    if (!(value > 0)) return sum;
    const scaled = value / highest;
    return Math.fround(sum + Math.fround(scaled * scaled));
  }, 0);
  expect(laneSum).toBe(5);
  const scaledVariance = Math.fround((2 * laneSum) / 10);
  expect(scaledVariance).toBe(1);
  expect(Math.fround(scaledVariance * 2 ** 128)).toBe(Infinity);
});

it('pins the undivided raw-value sum limit even for a constant population', () => {
  const value = 2 ** 127;
  const reference = computePopulationSquaresReference(Float32Array.of(value, value), 1);
  expect(reference.globalStatistics).toEqual([2, value, 0, 0]);
  expect(Math.fround(value + value)).toBe(Infinity);
});

it('retains the population view checks and divides on the square scale before restoring it', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'float32' | 'uint32' | 'sint32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const props = {
      id: 'population-squares',
      values: view('values', 'float32', 6),
      gridWidth: 3,
      gridHeight: 1,
      sliceCount: 2,
      parameters: view('parameters', 'float32', GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH),
      output: {
        giZScores: view('scores', 'float32', 6),
        trendZ: view('trend-z', 'float32', 3),
        trendP: view('trend-p', 'float32', 3),
        trendS: view('trend-s', 'sint32', 3),
        category: view('category', 'uint32', 3),
        hotSliceCount: view('hot-count', 'uint32', 3),
        coldSliceCount: view('cold-count', 'uint32', 3)
      }
    };
    expect(
      () => new GPUEmergingHotSpots({...props, values: view('short-values', 'float32', 5)})
    ).toThrow('population-squares values length must equal cellCount * sliceCount (6); received 5');
    expect(
      () =>
        new GPUEmergingHotSpots({
          ...props,
          output: {...props.output, globalStatistics: view('short-statistics', 'float32', 3)}
        })
    ).toThrow('population-squares globalStatistics length must be at least 4; received 3');
    expect(
      () =>
        new GPUEmergingHotSpots({
          ...props,
          output: {...props.output, includedCount: view('long-included-count', 'uint32', 2)}
        })
    ).toThrow('population-squares output.includedCount length must be an integer in [1, 1]');

    const kernels = getGPUCommandNodeKernelSources(
      new GPUEmergingHotSpots(props).getCommandNodes(graph)
    );
    const raw = kernels.find(kernel => kernel.id === 'population-squares-block-sums')?.source;
    const mean = kernels.find(kernel => kernel.id === 'population-squares-mean')?.source;
    const block = kernels.find(kernel => kernel.id === 'population-squares-block-squares')?.source;
    const final = kernels.find(kernel => kernel.id === 'population-squares-deviation')?.source;
    expect(raw).toContain('sum += readValue(bin);');
    expect(mean).toContain('divideBySpatialCount(partialSums[0], count)');
    expect(block).toContain('let centered = readDeviation(bin) - residual;');
    expect(block).toContain('let centered = readDeviation(bin) * scale - residual * scale;');
    expect(final).toMatch(
      /divideBySpatialCount\(partialSums\[0\], count\)[\s\S]*variance = roundSpatialCountValue\(/
    );
  } finally {
    device.destroy();
  }
});
