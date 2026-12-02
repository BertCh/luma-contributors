// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';

it('declares point contour and center-based flow coordinates with independent expected samples', async () => {
  const {getGPUIsolinesParameterValues} = await import(
    '../../../src/raster-analysis/isolines/isolines-parameters'
  );
  const {getGPUIsobandsParameterValues} = await import(
    '../../../src/raster-analysis/isolines/isobands-parameters'
  );
  const {sampleFieldOnCPU} = await import(
    '../../../src/raster-analysis/vector-field-common/vector-field-sampling'
  );
  const grid = {
    width: 4,
    height: 2,
    affine: [2, 0, 11, 0, -3, 24.5] as const,
    pixelInterpretation: 'point' as const
  };
  const contours = getGPUIsolinesParameterValues({levelCount: 1}, grid);
  expect(Array.from(contours)).toEqual([1, 11, 24.5, 2, 0, 0, -3, 0, 0, 0, 1]);
  const bands = getGPUIsobandsParameterValues({breakCount: 1}, grid);
  expect(Array.from(bands.slice(3))).toEqual(Array.from(contours.slice(1)));
  // The first and last samples are at their declared point centers.
  expect([contours[1], contours[2]]).toEqual([11, 24.5]);
  expect([contours[1] + 3 * contours[3], contours[2] + contours[6]]).toEqual([17, 21.5]);
  const field = {width: 2, height: 2, velocities: Float32Array.of(1, 10, 2, 20, 3, 30, 4, 40)};
  expect(sampleFieldOnCPU(field, 11, 21.5, [10, 20, 2, 3])).toEqual([1, 10]);
  expect(sampleFieldOnCPU(field, 13, 24.5, [10, 20, 2, 3])).toEqual([4, 40]);
  expect(sampleFieldOnCPU(field, 12, 23, [10, 20, 2, 3])).toEqual([2.5, 25]);
  expect(sampleFieldOnCPU(field, 14, 26, [10, 20, 2, 3])).toBeUndefined();
  // Existing signed field placement is explicit; this does not change the default row direction.
  expect(sampleFieldOnCPU(field, 11, 24.5, [10, 26, 2, -3])).toEqual([1, 10]);
});
