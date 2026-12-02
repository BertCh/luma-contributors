// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import type {
  CounterRandomKey,
  CounterRandomSample
} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';

export function getFloat32Bits(values: readonly number[]): Uint32Array {
  return new Uint32Array(Float32Array.from(values).buffer);
}

export function getReferenceSample(key: CounterRandomKey): CounterRandomSample {
  // Philox 4x32-10 from Salmon et al. (2011), using exact wide products in place of 16-bit partials.
  const mask = 0xffffffffn;
  let [cellWord, stepWord, drawWord, purposeWord] = [key.cell, key.step, key.draw, 0x43525331].map(
    BigInt
  );
  let seedWord = BigInt(key.seed);
  let scenarioWord = BigInt(key.scenario);
  for (let round = 0; round < 10; round++) {
    const firstProduct = 0xd2511f53n * cellWord;
    const thirdProduct = 0xcd9e8d57n * drawWord;
    [cellWord, stepWord, drawWord, purposeWord] = [
      (thirdProduct >> 32n) ^ stepWord ^ seedWord,
      thirdProduct & mask,
      (firstProduct >> 32n) ^ purposeWord ^ scenarioWord,
      firstProduct & mask
    ];
    seedWord = (seedWord + 0x9e3779b9n) & mask;
    scenarioWord = (scenarioWord + 0xbb67ae85n) & mask;
  }
  const openUniform = (word: bigint) => (Number(word >> 9n) + 0.5) / 2 ** 23;
  const phase = Number(purposeWord >> 8n) / 2 ** 24;
  return {
    uint32: Number(cellWord),
    uniform: Number(cellWord >> 8n) / 2 ** 24,
    normal: Math.sqrt(-2 * Math.log(openUniform(drawWord))) * Math.cos(2 * Math.PI * phase),
    exponential: -Math.log(openUniform(stepWord))
  };
}

export const STATISTIC_DRAW_COUNT = 2 ** 20;
export const STATISTIC_SEED = 0xdecafbad;
export const STATISTIC_SCENARIO = 321;
export const STATISTIC_CELL = 45;
export const STATISTIC_STEP = 67;

/** Separate checks for nonfinite inputs, uniformity, normal moments and exponential mean. */
export function expectSampleStatistics(
  getSample: (row: number) => Omit<CounterRandomSample, 'uint32'>
) {
  const bins = new Uint32Array(16);
  let normalSum = 0;
  let normalSquaredSum = 0;
  let normalFourthSum = 0;
  let exponentialSum = 0;
  let validCount = 0;
  for (let row = 0; row < STATISTIC_DRAW_COUNT; row++) {
    const {uniform, normal, exponential} = getSample(row);
    if (
      uniform >= 0 &&
      uniform < 1 &&
      Number.isInteger(uniform * 2 ** 24) &&
      Number.isFinite(normal) &&
      exponential > 0 &&
      Number.isFinite(exponential)
    ) {
      validCount++;
    }
    bins[Math.floor(uniform * bins.length)]++;
    normalSum += normal;
    normalSquaredSum += normal ** 2;
    normalFourthSum += normal ** 4;
    exponentialSum += exponential;
  }
  expect(validCount).toBe(STATISTIC_DRAW_COUNT);
  const expectedBucketCount = STATISTIC_DRAW_COUNT / bins.length;
  const chiSquare = bins.reduce(
    (sum, count) => sum + (count - expectedBucketCount) ** 2 / expectedBucketCount,
    0
  );
  // 15 degrees of freedom. Include a lower bound to catch an exactly stratified sequence.
  expect(chiSquare).toBeGreaterThan(1);
  expect(chiSquare).toBeLessThan(45);
  // Over five standard errors for the normal mean, second and fourth moments and exponential mean.
  expect(Math.abs(normalSum / STATISTIC_DRAW_COUNT)).toBeLessThan(0.006);
  expect(Math.abs(normalSquaredSum / STATISTIC_DRAW_COUNT - 1)).toBeLessThan(0.009);
  expect(Math.abs(normalFourthSum / STATISTIC_DRAW_COUNT - 3)).toBeLessThan(0.06);
  expect(Math.abs(exponentialSum / STATISTIC_DRAW_COUNT - 1)).toBeLessThan(0.006);
}
