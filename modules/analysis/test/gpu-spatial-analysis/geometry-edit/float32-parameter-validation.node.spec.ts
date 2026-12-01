// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getGPUAffineTransformParameterValues,
  getGPUGeometryCleanupParameterValues
} from '../../../src/gpu-spatial-analysis/geometry-edit';
import {getGPULineSimplificationParameterValues} from '../../../src/gpu-spatial-analysis/line-simplification/line-simplification-parameters';
import {getGPURectangleClipParameterValues} from '../../../src/gpu-spatial-analysis/rectangle-clip';

it('UGE-08 rejects float32 overflow and positive disable-switch underflow before writing', () => {
  const target = Float32Array.of(7, 7, 7, 7);
  for (const setting of ['gridSize', 'tolerance'] as const) {
    for (const value of [1e40, 1e-50]) {
      expect(() => getGPUGeometryCleanupParameterValues({[setting]: value}, target)).toThrow(
        new RegExp(
          `GPUGeometryCleanup.*${setting}.*${String(value).replace('+', '\\+').replace('-', '\\-')}`
        )
      );
      expect(Array.from(target)).toEqual([7, 7, 7, 7]);
    }
  }
  for (const tolerance of [1e40, 1e-50]) {
    expect(() => getGPULineSimplificationParameterValues({tolerance}, target)).toThrow(
      /GPULineSimplification.*tolerance/
    );
    expect(Array.from(target)).toEqual([7, 7, 7, 7]);
  }
  for (const setting of ['minX', 'minY', 'maxX', 'maxY'] as const) {
    expect(() =>
      getGPURectangleClipParameterValues(
        {minX: 0, minY: 0, maxX: 1, maxY: 1, [setting]: 1e40},
        target
      )
    ).toThrow(new RegExp(`GPURectangleClip.*${setting}`));
    expect(Array.from(target)).toEqual([7, 7, 7, 7]);
  }
  expect(Array.from(getGPUGeometryCleanupParameterValues({gridSize: 0, tolerance: 0}))).toEqual([
    0, 0, 1, 0
  ]);
  expect(Array.from(getGPULineSimplificationParameterValues({tolerance: 0}))).toEqual([0, 0, 0, 0]);
  expect(
    Array.from(getGPURectangleClipParameterValues({minX: 0, minY: 0, maxX: 0, maxY: 0}))
  ).toEqual([0, 0, 0, 0]);
});

it.each([
  {settings: {translate: [1e40, 0]}, field: 'translate[0]'},
  {settings: {origin: [0, -1e40]}, field: 'origin[1]'},
  {settings: {scale: [2e38, 1], skew: [0, 75]}, field: 'matrix[2]'},
  {settings: {scale: 1e308, skew: [0, 75]}, field: 'matrix[0]'}
] as const)('rejects nonfinite affine word $field before writing any parameters', ({
  settings,
  field
}) => {
  const target = new Float32Array(12).fill(7);
  expect(() => getGPUAffineTransformParameterValues(settings, target)).toThrow(
    `GPUAffineTransform ${field} must be a finite number`
  );
  expect(target).toEqual(new Float32Array(12).fill(7));
  expect(
    getGPUAffineTransformParameterValues(
      {scale: [2, 3], translate: [-0, 5.5], origin: [1.25, -2]},
      target
    )
  ).toBe(target);
  expect(new Uint32Array(target.buffer)).toEqual(
    new Uint32Array(Float32Array.of(2, 0, 0, 3, -0, 5.5, 1.25, -2, 0, 0, 0, 0).buffer)
  );
});
