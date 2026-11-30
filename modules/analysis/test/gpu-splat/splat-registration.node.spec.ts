// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUPointCloudICPParameterValues} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  composeSplatSimilarities,
  getGPUSplatTransformParameterValues,
  getSplatICPInitialTransform,
  getSplatSimilarityFromICPMatrix,
  getSplatSimilarityFromMatrix,
  invertSplatSimilarity,
  type GPUSplatTransformSettings
} from '@luma-contributors/analysis/splat-analysis';
import {describe, expect, it} from 'vitest';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const IDENTITY_SIMILARITY: GPUSplatTransformSettings = {
  rotation: [1, 0, 0, 0],
  scale: 1,
  translation: [0, 0, 0]
};

function expectComponents(actual: readonly number[], expected: readonly number[]): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    expect(Number.isFinite(actual[index]), `component ${index}: ${actual[index]}`).toBe(true);
    expect(
      Math.abs(actual[index] - value),
      `component ${index}: ${actual[index]} vs ${value}`
    ).toBeLessThanOrEqual(8e-15);
  }
}

describe('splat registration similarities', () => {
  it('reads the ICP column-major convention and returns a transform packer input', () => {
    // A 90-degree rotation about z with scale 2 sends x to positive y and y to negative x.
    const similarity = getSplatSimilarityFromMatrix(
      new Float32Array([0, 2, 0, 0, -2, 0, 0, 0, 0, 0, 2, 0, 3, -4, 5, 1])
    );
    expectComponents(similarity.rotation, [Math.SQRT1_2, 0, 0, Math.SQRT1_2]);
    expect(similarity.scale).toBe(2);
    expect(similarity.translation).toEqual([3, -4, 5]);
    // The packer binary-scales the quaternion. Transform normalizes it on the GPU.
    expect(getGPUSplatTransformParameterValues(similarity)).toEqual(
      new Float32Array([Math.SQRT2, 0, 0, Math.SQRT2, 2, 3, -4, 5])
    );
  });

  it.each([
    {diagonal: [1, -1, -1], rotation: [0, 1, 0, 0]},
    {diagonal: [-1, 1, -1], rotation: [0, 0, 1, 0]},
    {diagonal: [-1, -1, 1], rotation: [0, 0, 0, 1]}
  ])('converts a half turn with diagonal $diagonal', ({diagonal, rotation}) => {
    const matrix = IDENTITY.slice();
    [matrix[0], matrix[5], matrix[10]] = diagonal;
    expectComponents(getSplatSimilarityFromMatrix(matrix).rotation, rotation);
  });

  it('retains host precision across the range of positive float64 scales', () => {
    for (const scale of [Number.MIN_VALUE, 2 ** -400, 2 ** 400, Number.MAX_VALUE]) {
      const matrix = IDENTITY.slice();
      matrix[0] = matrix[5] = matrix[10] = scale;
      matrix[12] = 2 ** 45 + 0.125;
      const similarity = getSplatSimilarityFromMatrix(matrix);
      expect(similarity.scale).toBe(scale);
      expect(similarity.translation[0]).toBe(matrix[12]);
      expectComponents(similarity.rotation, IDENTITY_SIMILARITY.rotation);
    }
  });

  it('accepts small float32 drift and returns a unit rotation', () => {
    const matrix = new Float32Array(IDENTITY);
    matrix[0] += 2e-6;
    matrix[1] += 3e-6;
    const similarity = getSplatSimilarityFromMatrix(matrix);
    expect(Math.abs(Math.hypot(...similarity.rotation) - 1)).toBeLessThanOrEqual(2e-15);
    expect(Math.abs(similarity.scale - (1 + 2e-6 / 3))).toBeLessThan(1e-8);
  });

  it.each([
    {index: 4, value: 0.1, message: 'shear'},
    {index: 4, value: 2e-5, message: 'shear'},
    {index: 5, value: 1 + 2e-5, message: 'non-uniform scale'},
    {index: 5, value: 0, message: 'positive on every axis'},
    {index: 5, value: -1, message: 'reflection'},
    {index: 3, value: 0.1, message: 'affine last row'},
    {index: 15, value: 2, message: 'affine last row'},
    {index: 12, value: Infinity, message: '16 finite'},
    {index: 0, value: NaN, message: '16 finite'}
  ])('identifies $message at matrix word $index', ({index, value, message}) => {
    const matrix = IDENTITY.slice();
    matrix[index] = value;
    expect(() => getSplatSimilarityFromMatrix(matrix)).toThrow(
      new RegExp(`^splat-registration matrix.*${message}`)
    );
  });

  it('rejects short and sparse matrices', () => {
    for (const matrix of [IDENTITY.slice(1), new Array<number>(16)]) {
      expect(() => getSplatSimilarityFromMatrix(matrix)).toThrow(
        /^splat-registration matrix must have 16 finite/
      );
    }
  });

  it('validates the indexed matrix words even when its iterator yields different values', () => {
    const matrix = {
      ...IDENTITY,
      length: 16,
      12: NaN,
      [Symbol.iterator]: () => IDENTITY.values()
    };
    for (const convert of [getSplatSimilarityFromMatrix, getSplatSimilarityFromICPMatrix]) {
      expect(() => convert(matrix)).toThrow(/^splat-registration matrix must have 16 finite/);
    }
  });

  it.each([
    {name: 'one stretched axis', diagonal: [1.00003, 1, 1]},
    {name: 'uniform drift', diagonal: [1.00004, 1.00004, 1.00004]}
  ])('treats ICP-accepted $name as a rigid identity', ({diagonal}) => {
    const matrix = IDENTITY.slice();
    [matrix[0], matrix[5], matrix[10]] = diagonal;
    const packed = getGPUPointCloudICPParameterValues({
      maximumDistance: 0.4,
      initialTransform: matrix
    }).slice(6);
    expectComponents(getSplatICPInitialTransform(matrix), IDENTITY);
    const similarity = getSplatSimilarityFromICPMatrix(packed);
    expectComponents(similarity.rotation, IDENTITY_SIMILARITY.rotation);
    expect(similarity.scale).toBe(1);
    expect(similarity.translation).toEqual([0, 0, 0]);
  });

  it('repairs an admitted rounded yaw and preserves its source-to-target translation', () => {
    const cosine = 0.9976;
    const sine = 0.0698;
    const translation = [3, -4, 5];
    const matrix = [cosine, sine, 0, 0, -sine, cosine, 0, 0, 0, 0, 1, 0, ...translation, 1];
    expect(() =>
      getGPUPointCloudICPParameterValues({
        maximumDistance: 0.4,
        initialTransform: matrix
      })
    ).not.toThrow();
    expect(() => getSplatSimilarityFromMatrix(matrix)).toThrow(/non-uniform scale/);
    const halfAngle = Math.atan2(sine, cosine) / 2;
    const repaired = getSplatICPInitialTransform(matrix);
    const unitCosine = Math.cos(2 * halfAngle);
    const unitSine = Math.sin(2 * halfAngle);
    expectComponents(repaired, [
      unitCosine,
      unitSine,
      0,
      0,
      -unitSine,
      unitCosine,
      0,
      0,
      0,
      0,
      1,
      0,
      ...translation,
      1
    ]);
    const {rotation, scale} = getSplatSimilarityFromICPMatrix(matrix);
    expectComponents(rotation, [Math.cos(halfAngle), 0, 0, Math.sin(halfAngle)]);
    expect(scale).toBe(1);
  });

  it('keeps true scale in a generic similarity and rejects it for a rigid ICP pose', () => {
    const matrix = IDENTITY.slice();
    matrix[0] = matrix[5] = matrix[10] = 2;
    expect(getSplatSimilarityFromMatrix(matrix).scale).toBe(2);
    expect(() => getSplatSimilarityFromICPMatrix(matrix)).toThrow(/near-rigid.*Gram matrix/);
    matrix[0] = -1;
    matrix[5] = matrix[10] = 1;
    expect(() => getSplatICPInitialTransform(matrix)).toThrow(/reflection/);
  });

  it('composes noncommuting rotations, scaled translations, and inverse transforms', () => {
    const first: GPUSplatTransformSettings = {
      rotation: [2 ** 500, 0, 0, 2 ** 500],
      scale: 2,
      translation: [1, 2, 3]
    };
    const second: GPUSplatTransformSettings = {
      rotation: [Number.MIN_VALUE, Number.MIN_VALUE, 0, 0],
      scale: 3,
      translation: [4, 5, 6]
    };
    const combined = composeSplatSimilarities(first, second);
    // Second rotates the first offset to [1, -3, 2], then scales and translates it.
    // Rx(90) Rz(90) cycles the axes x→z, y→x (negative), z→y (negative).
    expectComponents(combined.rotation, [0.5, 0.5, -0.5, 0.5]);
    expectComponents(combined.translation, [7, -4, 12]);
    expect(combined.scale).toBe(6);

    const inverse = invertSplatSimilarity(combined);
    expectComponents(inverse.rotation, [0.5, -0.5, 0.5, -0.5]);
    expectComponents(inverse.translation, [-2, 7 / 6, -2 / 3]);
    expect(inverse.scale).toBe(1 / 6);
    for (const [before, after] of [
      [combined, inverse],
      [inverse, combined]
    ]) {
      const roundTrip = composeSplatSimilarities(before, after);
      expectComponents(roundTrip.rotation, IDENTITY_SIMILARITY.rotation);
      expectComponents(roundTrip.translation, IDENTITY_SIMILARITY.translation);
      expect(roundTrip.scale).toBe(1);
    }
  });

  it.each([
    {invalid: {scale: -1}, message: 'scale'},
    {invalid: {scale: Infinity}, message: 'scale'},
    {invalid: {rotation: [0, 0, 0, 0]}, message: 'rotation'},
    {invalid: {rotation: [1, NaN, 0, 0]}, message: 'rotation'},
    {invalid: {translation: [Infinity, 0, 0]}, message: 'translation'},
    {invalid: {translation: [0, 0]}, message: 'translation'}
  ])('validates $message in both operations', ({invalid, message}) => {
    const similarity = {...IDENTITY_SIMILARITY, ...invalid} as GPUSplatTransformSettings;
    expect(() => composeSplatSimilarities(IDENTITY_SIMILARITY, similarity)).toThrow(
      new RegExp(`^splat-registration second\\.${message}`)
    );
    expect(() => invertSplatSimilarity(similarity)).toThrow(
      new RegExp(`^splat-registration similarity\\.${message}`)
    );
  });

  it('rejects unrepresentable result scales and translations', () => {
    const huge = {...IDENTITY_SIMILARITY, scale: Number.MAX_VALUE};
    const tiny = {...IDENTITY_SIMILARITY, scale: Number.MIN_VALUE};
    const distant: GPUSplatTransformSettings = {
      ...IDENTITY_SIMILARITY,
      translation: [Number.MAX_VALUE, 0, 0]
    };
    expect(() => composeSplatSimilarities(huge, huge)).toThrow(/^splat-registration result\.scale/);
    expect(() => composeSplatSimilarities(tiny, tiny)).toThrow(/^splat-registration result\.scale/);
    expect(() => invertSplatSimilarity(tiny)).toThrow(/^splat-registration result\.scale/);
    expect(() => composeSplatSimilarities(distant, huge)).toThrow(
      /^splat-registration result\.translation/
    );
  });

  it('keeps a representable rotated translation near the float64 limit', () => {
    const similarity: GPUSplatTransformSettings = {
      rotation: [Math.cos(Math.PI / 8), 0, 0, Math.sin(Math.PI / 8)],
      scale: 2,
      translation: [Number.MAX_VALUE, Number.MAX_VALUE, 0]
    };
    const inverse = invertSplatSimilarity(similarity);
    expectComponents(
      inverse.translation.map(value => value / Number.MAX_VALUE),
      [-Math.SQRT1_2, 0, 0]
    );
    expect(inverse.scale).toBe(0.5);
  });

  it('composes near-limit translations even when the scaled offset alone overflows', () => {
    const largest = Number.MAX_VALUE;
    const first: GPUSplatTransformSettings = {
      ...IDENTITY_SIMILARITY,
      translation: [largest, Number.MIN_VALUE, 0]
    };
    const second: GPUSplatTransformSettings = {
      ...IDENTITY_SIMILARITY,
      scale: 2,
      translation: [-largest, 0, 0]
    };
    const result = composeSplatSimilarities(first, second);
    expect(result.scale).toBe(2);
    expect(result.translation).toEqual([largest, 2 * Number.MIN_VALUE, 0]);

    // The fallback can also downscale the multiplier before rotating an ordinary-sized offset.
    const resultWithLargeScale = composeSplatSimilarities(
      {...IDENTITY_SIMILARITY, translation: [2, 0, 0]},
      {...second, scale: largest}
    );
    expect(resultWithLargeScale.scale).toBe(largest);
    expect(resultWithLargeScale.translation).toEqual([largest, 0, 0]);
  });
});
