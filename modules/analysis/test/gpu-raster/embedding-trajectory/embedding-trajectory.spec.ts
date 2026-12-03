// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPURasterEmbeddingTrajectoryParameterValues,
  GPURasterEmbeddingTrajectory
} from '../../../src/raster-analysis/embedding-trajectory/index';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createEmbeddingScaleHarness} from '../raster-embeddings/embedding-scale-test-utils';
import {
  computeEmbeddingTrajectoryReference,
  getEmbeddingTrajectoryFixture
} from './embedding-trajectory-oracle';

function expectFloatRows(actual: number[], expected: Float64Array, tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [row, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[row], `row ${row}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[row]), `row ${row}`).toBe(true);
      expect(Math.abs(actual[row] - value), `row ${row}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

it('matches a float64 oracle on uneven chunks and rewrites base and path outputs on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const {vectors, mask, yearCount, dimensions, pixelCount} = getEmbeddingTrajectoryFixture();
  const chunkLengths = [2, 1, 5];
  const input = harness.rows('embeddings', 'float32', chunkLengths, yearCount * dimensions);
  const inputMask = harness.rows('input-mask', 'uint32', chunkLengths, yearCount);
  const parameters = harness.packed('base-year', 'uint32', [0]);
  const similarity = harness.rows('similarity', 'float32', chunkLengths, yearCount);
  const similarityValidity = harness.rows('similarity-validity', 'uint32', chunkLengths, yearCount);
  const netAngle = harness.rows('net-angle', 'float32', chunkLengths);
  const largestStepYearIndex = harness.rows('largest-step-year', 'uint32', chunkLengths);
  const largestStepAngle = harness.rows('largest-step-angle', 'float32', chunkLengths);
  const cumulativeAngle = harness.rows('cumulative-angle', 'float32', chunkLengths);
  const validity = harness.rows('trajectory-validity', 'uint32', chunkLengths);
  try {
    harness.graph.add(
      new GPURasterEmbeddingTrajectory({
        pixelCount,
        yearCount,
        dimensions,
        vectors: input.view,
        mask: inputMask.view,
        parameters: parameters.view,
        output: {
          similarity: similarity.view,
          similarityValidity: similarityValidity.view,
          netAngle: netAngle.view,
          largestStepYearIndex: largestStepYearIndex.view,
          largestStepAngle: largestStepAngle.view,
          cumulativeAngle: cumulativeAngle.view,
          validity: validity.view
        }
      })
    );
    const compiled = harness.graph.compile();
    try {
      input.write(Array.from(vectors));
      for (const [submission, baseYearIndex] of [0, 0, 2, yearCount, yearCount - 1].entries()) {
        if (submission === 1) {
          // Change only band 2 of the first pixel's last year; keep the base and mask fixed.
          vectors[(yearCount - 1) * dimensions + 2] = 5;
          input.write(Array.from(vectors));
        }
        if (baseYearIndex === 2) {
          // On replay invalidate a previously complete pixel and repair an invalid base mask.
          mask[2] = 0;
          mask[5 * yearCount] = 3;
        }
        const baseWord =
          baseYearIndex === yearCount
            ? [yearCount]
            : Array.from(getGPURasterEmbeddingTrajectoryParameterValues(baseYearIndex, yearCount));
        parameters.write(baseWord);
        inputMask.write(Array.from(mask));
        submitGraph(device, compiled);
        const expected = computeEmbeddingTrajectoryReference(
          vectors,
          dimensions,
          yearCount,
          baseYearIndex,
          mask
        );
        const net = await netAngle.read();
        const largest = await largestStepAngle.read();
        const cumulative = await cumulativeAngle.read();
        const cosine = await similarity.read();
        const winningYears = await largestStepYearIndex.read();
        expectFloatRows(cosine, expected.similarity, 2e-6);
        expectFloatRows(net, expected.netAngle, 2e-5);
        expectFloatRows(largest, expected.largestStepAngle, 2e-5);
        expectFloatRows(cumulative, expected.cumulativeAngle, 2e-5);
        expect(await similarityValidity.read()).toEqual(Array.from(expected.similarityValidity));
        expect(winningYears).toEqual(Array.from(expected.largestStepYearIndex));
        expect(await validity.read()).toEqual(Array.from(expected.validity));
        if (submission === 0) {
          expect(cosine[yearCount - 1]).toBeCloseTo(1, 6);
          expect(net[0]).toBe(0);
          expect(largest[0]).toBe(0);
          expect(cumulative[0]).toBe(0);
          expect(winningYears[0]).toBe(1);
        }
        if (submission === 1) {
          expect(cosine[yearCount - 1]).toBeCloseTo(Math.SQRT1_2, 6);
          expect(net[0]).toBeCloseTo(Math.PI / 4, 5);
          expect(winningYears[0]).toBe(yearCount - 1);
        }
        // Tight absolute tolerance makes returning zero for these small angles fail.
        expect(Math.abs(largest[7] - expected.largestStepAngle[7])).toBeLessThan(5e-8);
        expect(Math.abs(cumulative[7] - expected.cumulativeAngle[7])).toBeLessThan(5e-8);
        if (baseYearIndex === 0) {
          expect(Math.abs(net[7] - expected.netAngle[7])).toBeLessThan(5e-8);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

async function runPackedTrajectory(vectors: Float32Array, dimensions: number, yearCount: number) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const pixelCount = vectors.length / (dimensions * yearCount);
  const floatPixels = new Array<number>(pixelCount).fill(-1);
  const integerPixels = new Array<number>(pixelCount).fill(9);
  const similarity = harness.packed(
    'similarity',
    'float32',
    new Array<number>(pixelCount * yearCount).fill(-1)
  );
  const similarityValidity = harness.packed(
    'similarity-validity',
    'uint32',
    new Array<number>(pixelCount * yearCount).fill(9)
  );
  const netAngle = harness.packed('net-angle', 'float32', floatPixels);
  const largestStepYearIndex = harness.packed('largest-step-year', 'uint32', integerPixels);
  const largestStepAngle = harness.packed('largest-step-angle', 'float32', floatPixels);
  const cumulativeAngle = harness.packed('cumulative-angle', 'float32', floatPixels);
  const validity = harness.packed('trajectory-validity', 'uint32', integerPixels);
  try {
    harness.graph.add(
      new GPURasterEmbeddingTrajectory({
        pixelCount,
        yearCount,
        dimensions,
        vectors: harness.packed('embeddings', 'float32', Array.from(vectors)).view,
        parameters: harness.packed('base-year', 'uint32', [0]).view,
        output: {
          similarity: similarity.view,
          similarityValidity: similarityValidity.view,
          netAngle: netAngle.view,
          largestStepYearIndex: largestStepYearIndex.view,
          largestStepAngle: largestStepAngle.view,
          cumulativeAngle: cumulativeAngle.view,
          validity: validity.view
        }
      })
    );
    const compiled = harness.graph.compile();
    try {
      submitGraph(device, compiled);
      return {
        similarity: await similarity.read(),
        similarityValidity: await similarityValidity.read(),
        netAngle: await netAngle.read(),
        largestStepYearIndex: await largestStepYearIndex.read(),
        largestStepAngle: await largestStepAngle.read(),
        cumulativeAngle: await cumulativeAngle.read(),
        validity: await validity.read()
      };
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
}

it('accepts a subnormal-only one-year vector and distinguishes it from true zero', async () => {
  const vectors = Float32Array.of(4, 5, 2 ** -140, 0, 0, 0);
  const actual = await runPackedTrajectory(vectors, 2, 1);
  const expected = computeEmbeddingTrajectoryReference(vectors, 2, 1, 0);
  expect(actual.similarity).toEqual([1, 1, NaN]);
  expect(actual.netAngle).toEqual([0, 0, NaN]);
  expect(actual.similarityValidity).toEqual([1, 1, 0]);
  expect(actual.validity).toEqual([1, 1, 0]);
  expectFloatRows(actual.similarity, expected.similarity, 0);
  expectFloatRows(actual.netAngle, expected.netAngle, 0);
  expectFloatRows(actual.largestStepAngle, expected.largestStepAngle, 0);
  expectFloatRows(actual.cumulativeAngle, expected.cumulativeAngle, 0);
  expect(actual.largestStepYearIndex).toEqual(Array.from(expected.largestStepYearIndex));
});

it('normalizes subnormal components before comparing distinct years', async () => {
  const vectors = Float32Array.of(2 ** -140, 0, 0, -(2 ** -146));
  const actual = await runPackedTrajectory(vectors, 2, 2);
  const expected = computeEmbeddingTrajectoryReference(vectors, 2, 2, 0);
  expectFloatRows(actual.similarity, expected.similarity, 0);
  expectFloatRows(actual.netAngle, expected.netAngle, 2e-5);
  expectFloatRows(actual.largestStepAngle, expected.largestStepAngle, 2e-5);
  expectFloatRows(actual.cumulativeAngle, expected.cumulativeAngle, 2e-5);
  expect(actual.largestStepYearIndex).toEqual([1]);
  expect(actual.similarityValidity).toEqual([1, 1]);
  expect(actual.validity).toEqual([1]);
});

it('distinguishes an exact half turn from a near-antipodal step and preserves true ties', async () => {
  const gap = 2 ** -60;
  const vectors = Float32Array.of(1, 0, -1, gap, 1, -gap, 1, 0, -1, 0, 1, 0);
  const actual = await runPackedTrajectory(vectors, 2, 3);
  const expected = computeEmbeddingTrajectoryReference(vectors, 2, 3, 0);
  expect(actual.largestStepYearIndex).toEqual([2, 1]);
  expect(actual.largestStepYearIndex).toEqual(Array.from(expected.largestStepYearIndex));
  expectFloatRows(actual.largestStepAngle, expected.largestStepAngle, 2e-5);
  expectFloatRows(actual.cumulativeAngle, expected.cumulativeAngle, 2e-5);
});

it('keeps exact chord endpoints with mixed signs and either sign of zero', async () => {
  const vectors = Float32Array.of(3, -4, 0, 3, -4, -0, 3, -4, 0, 3, -4, 0, -3, 4, 0, 3, -4, -0);
  const actual = await runPackedTrajectory(vectors, 3, 3);
  expect(actual.netAngle).toEqual([0, 0]);
  expect(actual.largestStepAngle).toEqual([0, Math.fround(Math.PI)]);
  expect(actual.cumulativeAngle).toEqual([0, Math.fround(2 * Math.PI)]);
  expect(actual.largestStepYearIndex).toEqual([1, 1]);
  expect(actual.validity).toEqual([1, 1]);
});

it.each([
  -80, -126
])('preserves a normal 2^%i radian angle when its square underflows', async exponent => {
  const angle = 2 ** exponent;
  const vectors = Float32Array.of(1, 0, 1, angle);
  const actual = await runPackedTrajectory(vectors, 2, 2);
  const expected = computeEmbeddingTrajectoryReference(vectors, 2, 2, 0);
  for (const field of ['netAngle', 'largestStepAngle', 'cumulativeAngle'] as const) {
    expect(actual[field][0], field).toBeGreaterThan(0);
    expect(Math.abs(actual[field][0] / angle - 1), field).toBeLessThan(2e-6);
    expect(Math.abs(actual[field][0] / expected[field][0] - 1), field).toBeLessThan(2e-6);
  }
  expect(actual.largestStepYearIndex).toEqual([1]);
  expect(actual.validity).toEqual([1]);
});

it.each([
  0, 1023
])('preserves cosine evidence with the dominant band at index %i', async dominantBand => {
  const dimensions = 1024;
  const component = 2 ** -13;
  const vectors = new Float32Array(2 * dimensions);
  vectors.fill(component, 0, dimensions);
  vectors.fill(-component, dimensions);
  vectors[dominantBand] = 1;
  vectors[dimensions + dominantBand] = 1;
  const actual = await runPackedTrajectory(vectors, dimensions, 2);
  const expected = computeEmbeddingTrajectoryReference(vectors, dimensions, 2, 0);
  const secondaryEnergy = 1023 * component * component;
  const cosine = (1 - secondaryEnergy) / (1 + secondaryEnergy);
  expectFloatRows(actual.similarity, expected.similarity, 2e-6);
  expect(Math.abs(actual.similarity[1] - cosine)).toBeLessThan(2e-6);
  expect(actual.similarityValidity).toEqual([1, 1]);
});

it.each([
  false,
  true
])('ranks close 1,024-band steps with reversed band order: %s', async reverse => {
  const dimensions = 1024;
  const yearCount = 3;
  const first = new Float32Array(dimensions).fill(2 ** -12);
  const middle = new Float32Array(dimensions);
  const last = new Float32Array(dimensions).fill(2 ** -13);
  first[0] = first[1] = middle[0] = last[0] = last[dimensions - 1] = 1;
  const vectors = Float32Array.from(
    [first, middle, last].flatMap(year => Array.from(reverse ? year.reverse() : year))
  );
  const expected = computeEmbeddingTrajectoryReference(vectors, dimensions, yearCount, 0);
  const actual = await runPackedTrajectory(vectors, dimensions, yearCount);
  expect(actual.largestStepYearIndex).toEqual([1]);
  expect(actual.largestStepYearIndex).toEqual(Array.from(expected.largestStepYearIndex));
  expectFloatRows(actual.largestStepAngle, expected.largestStepAngle, 1e-6);
  expectFloatRows(actual.cumulativeAngle, expected.cumulativeAngle, 1e-6);
});

it('keeps exact zero angles and the first tied step when the direction is rescaled by three', async () => {
  const actual = await runPackedTrajectory(Float32Array.of(1, 1, 1, 1, 3, 3), 2, 3);
  expect(actual.largestStepYearIndex).toEqual([1]);
  expect(actual.largestStepAngle).toEqual([0]);
  expect(actual.netAngle).toEqual([0]);
  expect(actual.cumulativeAngle).toEqual([0]);
});

it('retains 62 individually sub-ulp turns after a quarter turn', async () => {
  const yearCount = 64;
  const smallTurn = 2 ** -25;
  const vectors = new Float32Array(yearCount * 2);
  vectors[0] = 1;
  for (let yearIndex = 1; yearIndex < yearCount; yearIndex++) {
    vectors[yearIndex * 2] = yearIndex % 2 === 0 ? smallTurn : 0;
    vectors[yearIndex * 2 + 1] = 1;
  }
  const actual = await runPackedTrajectory(vectors, 2, yearCount);
  const expected = computeEmbeddingTrajectoryReference(vectors, 2, yearCount, 0);
  expect(actual.largestStepYearIndex).toEqual([1]);
  expectFloatRows(actual.cumulativeAngle, expected.cumulativeAngle, 5e-7);
  expect(
    Math.abs(actual.cumulativeAngle[0] - actual.largestStepAngle[0] - 62 * smallTurn)
  ).toBeLessThan(1.2e-7);
});

it('reads separate annual pixel-major views and their masks on each submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const annual = [
    harness.packed('year-0', 'float32', [1, 0, 1, 0]),
    harness.packed('year-1', 'float32', [0, 1, 1, 0]),
    harness.packed('year-2', 'float32', [0, 1, -1, 0])
  ];
  const middleMask = harness.packed('middle-mask', 'uint32', [2, 1]);
  const similarity = harness.packed('similarity', 'float32', [-1, -1, -1, -1, -1, -1]);
  const similarityValidity = harness.packed('similarity-validity', 'uint32', [9, 9, 9, 9, 9, 9]);
  const netAngle = harness.packed('net-angle', 'float32', [-1, -1]);
  const largestStepYearIndex = harness.packed('largest-step-year', 'uint32', [9, 9]);
  const largestStepAngle = harness.packed('largest-step-angle', 'float32', [-1, -1]);
  const cumulativeAngle = harness.packed('cumulative-angle', 'float32', [-1, -1]);
  const validity = harness.packed('trajectory-validity', 'uint32', [9, 9]);
  try {
    harness.graph.add(
      new GPURasterEmbeddingTrajectory({
        pixelCount: 2,
        yearCount: 3,
        dimensions: 2,
        annual: annual.map(({view}, yearIndex) => ({
          vectors: view,
          mask: yearIndex === 1 ? middleMask.view : undefined
        })),
        parameters: harness.packed('base-year', 'uint32', [0]).view,
        output: {
          similarity: similarity.view,
          similarityValidity: similarityValidity.view,
          netAngle: netAngle.view,
          largestStepYearIndex: largestStepYearIndex.view,
          largestStepAngle: largestStepAngle.view,
          cumulativeAngle: cumulativeAngle.view,
          validity: validity.view
        }
      })
    );
    const compiled = harness.graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await similarity.read()).toEqual([1, 0, 0, 1, 1, -1]);
      expect(await similarityValidity.read()).toEqual([1, 1, 1, 1, 1, 1]);
      expect(await largestStepYearIndex.read()).toEqual([1, 2]);
      expect(await validity.read()).toEqual([1, 1]);
      for (const field of [netAngle, largestStepAngle, cumulativeAngle]) {
        expectFloatRows(await field.read(), Float64Array.of(Math.PI / 2, Math.PI), 2e-6);
      }

      middleMask.write([0, 1]);
      annual[2].write([1, 0, 0, 1]);
      submitGraph(device, compiled);
      expect(await similarity.read()).toEqual([1, NaN, 1, 1, 1, 0]);
      expect(await similarityValidity.read()).toEqual([1, 0, 1, 1, 1, 1]);
      expect(await largestStepYearIndex.read()).toEqual([0xffffffff, 2]);
      expect(await validity.read()).toEqual([0, 1]);
      expectFloatRows(await netAngle.read(), Float64Array.of(0, Math.PI / 2), 2e-6);
      for (const field of [largestStepAngle, cumulativeAngle]) {
        expectFloatRows(await field.read(), Float64Array.of(NaN, Math.PI / 2), 2e-6);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});
