// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/emerging-hot-spot-parameters';
import {GPUEmergingHotSpots} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/gpu-emerging-hot-spots';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CELL_COUNT,
  computeGiStarReference,
  createExcludedWeightFixture,
  createMixedValidityFixture,
  EXCLUSION_MODES,
  EXTREME_EXCLUDED_WEIGHT,
  SLICE_COUNT
} from './excluded-weight-scale-reference';

for (const exclusion of EXCLUSION_MODES) {
  it(`W5-22 float64 Gi* agrees with a hand calculation after excluding ${exclusion}`, () => {
    const removed = computeGiStarReference(createExcludedWeightFixture(exclusion));
    const retained = computeGiStarReference(
      createExcludedWeightFixture(exclusion, EXTREME_EXCLUDED_WEIGHT)
    );
    expect(removed.includedCount).toBe(6);
    expect(removed.globalStatistics).toEqual([6, 2.5, 35 / 12, Math.sqrt(35 / 12)]);
    // At the final focal slice all six bins are in the window. The two excess coefficients
    // add (4 - 2.5 + 5 - 2.5) * excess = 4 * excess. Spread is (8/5) * excess².
    expect(removed.scores[1]).toBeCloseTo(Math.sqrt(24 / 7), 12);
    expect(removed.scores.slice(6)).toEqual(Float64Array.of(NaN, NaN));
    expect(retained).toEqual(removed);
  });
}

it('an edge used only in the first slice changes the focal trend and leaves the final Gi* unchanged', () => {
  const retained = computeGiStarReference(createMixedValidityFixture(true)).scores;
  const removed = computeGiStarReference(createMixedValidityFixture(false)).scores;
  // The population is [0, 3, 4], with mean 7/3 and standard deviation sqrt(26)/3.
  // First-slice coefficients [1, 0, 4] give 1/sqrt(2). Focal-only coefficients give -7/sqrt(26).
  expect(retained[0]).toBeCloseTo(Math.SQRT1_2, 12);
  expect(removed[0]).toBeCloseTo(-7 / Math.sqrt(26), 12);
  expect(retained[1]).toBeCloseTo(2 / Math.sqrt(26), 12);
  expect(removed[1]).toBe(retained[1]);
  expect(Math.sign(retained[1] - retained[0])).toBe(-1);
  expect(Math.sign(removed[1] - removed[0])).toBe(1);
});

it('leaves Gi* undefined with uniform full-window weights, zero variance or too few observations', () => {
  const fixture = createExcludedWeightFixture('non-finite bins');
  for (const values of [
    // Six unit coefficients give zero spread. The rounded mean 1/6 leaves a nonzero numerator.
    Float32Array.of(0, 0, 0, 0, 0, 1, NaN, NaN),
    Float32Array.of(1, 1, 1, 1, 1, 1, NaN, NaN),
    Float32Array.of(NaN, 1, NaN, NaN, NaN, NaN, NaN, NaN)
  ]) {
    const reference = computeGiStarReference({...fixture, values, weights: Float32Array.of(1, 1)});
    expect(reference.scores[1]).toBeNaN();
  }
});

it('documents a population whose float32 squared-deviation sum overflows before division', () => {
  const fixture = createExcludedWeightFixture('non-finite bins');
  const scale = 2 ** 62;
  const values = fixture.values.map(value => value * scale);
  const reference = computeGiStarReference({...fixture, values});
  expect(reference.scores[1]).toBeCloseTo(Math.sqrt(24 / 7), 12);

  // The exact centered values are [-2.5, 0.5, 1.5, 2.5, -1.5, -0.5] * scale.
  // Even the largest individual square fits float32, but the sum over the block does not.
  const variance = (35 / 12) * scale ** 2;
  expect(reference.globalStatistics[2]).toBe(variance);
  expect(Number.isFinite(Math.fround(6.25 * scale ** 2))).toBe(true);
  expect(Number.isFinite(Math.fround(variance))).toBe(true);
  expect(Math.fround((35 / 2) * scale ** 2)).toBe(Infinity);
});

it('W5-22 bounds and filters neighbours before they can set the Gi* scale', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'float32' | 'uint32' | 'sint32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const props = {
      values: view('values', 'float32', CELL_COUNT * SLICE_COUNT),
      mask: view('mask', 'uint32', CELL_COUNT),
      sliceCount: SLICE_COUNT,
      multipleTesting: 'none' as const,
      weights: {
        offsets: view('offsets', 'uint32', CELL_COUNT + 1),
        neighbors: view('neighbors', 'uint32', 3),
        weights: view('weights', 'float32', 3)
      },
      parameters: view('parameters', 'float32', GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH),
      output: {
        giZScores: view('giZScores', 'float32', CELL_COUNT * SLICE_COUNT),
        trendZ: view('trendZ', 'float32', CELL_COUNT),
        trendP: view('trendP', 'float32', CELL_COUNT),
        trendS: view('trendS', 'sint32', CELL_COUNT),
        category: view('category', 'uint32', CELL_COUNT),
        hotSliceCount: view('hotSliceCount', 'uint32', CELL_COUNT),
        coldSliceCount: view('coldSliceCount', 'uint32', CELL_COUNT)
      }
    };
    const shortMask = view('short-mask', 'uint32', CELL_COUNT - 1);
    expect(() => new GPUEmergingHotSpots({...props, mask: shortMask})).toThrow(
      'emerging-hot-spots mask length must equal the cell count (4); received 3'
    );
    for (const selfWeight of [-1, Infinity, 2 ** 128]) {
      expect(() => new GPUEmergingHotSpots({...props, selfWeight})).toThrow(
        'emerging-hot-spots selfWeight must round to a finite float32 >= 0'
      );
    }

    const kernels = getGPUCommandNodeKernelSources(
      new GPUEmergingHotSpots(props).getCommandNodes(graph)
    );
    const deviations = kernels.find(kernel => kernel.id.includes('-block-deviations'))?.source;
    const giStar = kernels.find(kernel => kernel.id.includes('-gi-star'))?.source;
    const squareReduction = kernels.find(kernel => kernel.id.includes('-block-squares'))?.source;
    const variance = kernels.find(kernel => kernel.id.endsWith('-deviation'))?.source;
    expect(deviations).toContain('if (mask[maskOffset + cell] == 0u) { return false; }');
    expect(deviations).toContain('select(getQuietNaN(bin), deviation, valid)');
    expect(giStar).toContain('return isFiniteFloat(readDeviation(bin));');
    expect(giStar).toMatch(
      /if \(neighborCell < CELL_COUNT && neighborCell != cell && isBinValid\(neighborCell \* SLICE_COUNT \+ slice, neighborCell\)\)\s*\{\s*let coefficient = weights\[weightsOffset \+ slot\];\s*maximumCoefficient = max\(maximumCoefficient, abs\(coefficient\)\);/
    );
    expect(giStar?.match(/maximumCoefficient = max\(/g)).toHaveLength(1);
    // The documented population limit applies to the undivided f32 sum produced by this tree.
    expect(squareReduction).toContain('sum += centered * centered;');
    expect(squareReduction).toContain('partialSums[localInvocationIndex] += partialSums[');
    expect(variance).toContain('divideBySpatialCount(partialSums[0], count)');
  } finally {
    device.destroy();
  }
});
