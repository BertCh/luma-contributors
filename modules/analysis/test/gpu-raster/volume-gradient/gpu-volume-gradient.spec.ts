// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUVolumeGradient,
  type GPUVolumeGradientProps
} from '../../../src/raster-analysis/voxelization/volume-gradient/gpu-volume-gradient';
import {getGPUVolumeGradientParameterValues} from '../../../src/raster-analysis/voxelization/volume-gradient/volume-gradient-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  evaluateVolumeGradient,
  iterateVolumeCoordinates,
  sampleVolumeGradientField
} from './volume-gradient-reference';

const FIELD_OFFSET = 20;
const INPUT_VALIDITY_OFFSET = 24;
const SPACING_OFFSET = 12;
const GRADIENT_OFFSET = 16;
const OUTPUT_VALIDITY_OFFSET = 8;
const STATUS_OFFSET = 12;
const SENTINEL = 123456;
const GRADIENT_TOLERANCE = 2e-5;

function attachVolumeGradient(
  fixture: ReturnType<typeof makeSpatialFixture>,
  grid: GPUVolumeGradientProps['grid'],
  boundary: GPUVolumeGradientProps['boundary'],
  samples: Float32Array,
  sourceFlags?: Uint32Array,
  runtimeSpacing?: Float32Array
) {
  const values = fixture.view('float32', samples, FIELD_OFFSET);
  const sourceValidity = sourceFlags && fixture.view('uint32', sourceFlags, INPUT_VALIDITY_OFFSET);
  const parameters = runtimeSpacing && fixture.view('float32', runtimeSpacing, SPACING_OFFSET);
  const gradient = fixture.view(
    'float32x3',
    new Float32Array(3 * samples.length).fill(SENTINEL),
    GRADIENT_OFFSET
  );
  const validity = fixture.view(
    'uint32',
    new Uint32Array(samples.length).fill(SENTINEL),
    OUTPUT_VALIDITY_OFFSET
  );
  const complete = fixture.view('uint32', Uint32Array.of(SENTINEL), STATUS_OFFSET);
  fixture.graph.add(
    new GPUVolumeGradient({
      grid,
      boundary,
      values: values.view,
      validity: sourceValidity?.view,
      parameters: parameters?.view,
      output: {gradient: gradient.view, validity: validity.view, status: {complete: complete.view}}
    })
  );
  return {values, sourceValidity, parameters, gradient, validity, complete};
}

async function expectVolumeGradient(
  result: ReturnType<typeof attachVolumeGradient>,
  expected: ReturnType<typeof evaluateVolumeGradient>
) {
  const [gradient, validity, complete] = await Promise.all([
    readFloats(result.gradient.buffer, GRADIENT_OFFSET),
    readIntegers(result.validity.buffer, OUTPUT_VALIDITY_OFFSET),
    readIntegers(result.complete.buffer, STATUS_OFFSET)
  ]);
  expect(validity).toEqual(Array.from(expected.validity));
  expect(complete).toEqual([expected.complete]);
  expect(gradient).toHaveLength(expected.gradient.length);
  for (const [index, component] of expected.gradient.entries()) {
    if (Number.isNaN(component)) {
      expect(Number.isNaN(gradient[index]), `missing gradient word ${index}`).toBe(true);
    } else {
      expect(
        Number.isFinite(gradient[index]) &&
          Math.abs(gradient[index] - component) <= GRADIENT_TOLERANCE,
        `gradient word ${index} (${gradient[index]}) vs ${component}, ${GRADIENT_TOLERANCE} absolute`
      ).toBe(true);
    }
  }
  return gradient;
}

it('replays a plane and a cross-term quadratic on a non-cubic grid with physical spacings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {dimensions: [5, 4, 6], spacing: [2, 3, 0.5]} as const;
    const plane = sampleVolumeGradientField(
      grid,
      (horizontal, vertical, depth) => 2 * horizontal - 3 * vertical + 5 * depth + 11
    );
    const quadratic = sampleVolumeGradientField(
      grid,
      (horizontal, vertical, depth) =>
        2 * horizontal ** 2 +
        3 * horizontal * vertical -
        0.5 * vertical ** 2 +
        0.5 * depth ** 2 -
        2 * horizontal * depth +
        7 * depth
    );
    const result = attachVolumeGradient(fixture, grid, 'one-sided', plane);
    await fixture.run();
    const planeReference = evaluateVolumeGradient({grid, values: plane, boundary: 'one-sided'});
    expect(Array.from(planeReference.gradient.slice(0, 3))).toEqual([2, -3, 5]);
    await expectVolumeGradient(result, planeReference);
    result.values.buffer.write(quadratic, FIELD_OFFSET);
    await fixture.run();
    const quadraticGradient = await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid, values: quadratic, boundary: 'one-sided'})
    );
    for (const [index, coordinate] of Array.from(
      iterateVolumeCoordinates(grid.dimensions)
    ).entries()) {
      const [horizontal, vertical, depth] = coordinate.map(
        (value, axis) => value * grid.spacing[axis]
      );
      const derivatives = [
        4 * horizontal + 3 * vertical - 2 * depth,
        3 * horizontal - vertical,
        depth - 2 * horizontal + 7
      ];
      for (const [axis, derivative] of derivatives.entries()) {
        expect(Math.abs(quadraticGradient[3 * index + axis] - derivative)).toBeLessThan(
          GRADIENT_TOLERANCE
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {width: 4, value: 1000 + 2 ** -14, spacing: 2 ** -10},
  {width: 3, value: 2 ** 20, spacing: 3 * 2 ** -20}
])('keeps a constant field flat with one-sided edges at width $width', async ({
  width,
  value,
  spacing
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {dimensions: [width, 1, 1], spacing: [spacing, 1, 1]} as const;
    const values = new Float32Array(width).fill(value);
    const result = attachVolumeGradient(fixture, grid, 'one-sided', values);
    await fixture.run();
    const gradient = await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid, values, boundary: 'one-sided'})
    );
    expect(gradient.every(component => component === 0)).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('propagates masked far and nonfinite neighbors, overwrites status, and preserves source bits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // X uses local quadratic stencils, Y is singleton, and padded Z reuses luma.gl's stencil.
    const grid = {dimensions: [3, 1, 5], spacing: [2, 1, 0.5]} as const;
    const values = sampleVolumeGradientField(
      grid,
      (horizontal, _vertical, depth) =>
        horizontal ** 2 + 3 * horizontal * depth + 2 * depth ** 2 - depth
    );
    const validity = new Uint32Array(values.length).fill(7);
    const result = attachVolumeGradient(
      fixture,
      grid,
      'one-sided',
      values,
      validity,
      getGPUVolumeGradientParameterValues(grid.spacing)
    );
    await fixture.run();
    await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid, values, validity, boundary: 'one-sided'})
    );

    const missing = values.slice();
    const sampleWords = new Uint32Array(missing.buffer);
    sampleWords[5] = 0x7fc06789;
    missing[12] = Infinity;
    const flags = validity.slice();
    flags[7] = 0;
    result.values.buffer.write(sampleWords, FIELD_OFFSET);
    result.sourceValidity!.buffer.write(flags, INPUT_VALIDITY_OFFSET);
    await fixture.run();
    const missingReference = evaluateVolumeGradient({
      grid,
      values: missing,
      validity: flags,
      boundary: 'one-sided'
    });
    expect(Array.from(missingReference.validity.slice(0, 3))).toEqual([1, 0, 0]);
    await expectVolumeGradient(result, missingReference);
    expect(await readIntegers(result.values.buffer, FIELD_OFFSET)).toEqual(Array.from(sampleWords));
    expect(await readIntegers(result.sourceValidity!.buffer, INPUT_VALIDITY_OFFSET)).toEqual(
      Array.from(flags)
    );

    const invalidGrid = {...grid, spacing: [2, 0, 0.5]} as const;
    result.parameters!.buffer.write(Float32Array.from(invalidGrid.spacing), SPACING_OFFSET);
    await fixture.run();
    await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid: invalidGrid, values: missing, boundary: 'one-sided'})
    );

    const changedGrid = {...grid, spacing: [1, 2, 2]} as const;
    const changedSpacing = getGPUVolumeGradientParameterValues(changedGrid.spacing);
    result.parameters!.buffer.write(changedSpacing, SPACING_OFFSET);
    result.values.buffer.write(values, FIELD_OFFSET);
    result.sourceValidity!.buffer.write(validity, INPUT_VALIDITY_OFFSET);
    await fixture.run();
    await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid: changedGrid, values, validity, boundary: 'one-sided'})
    );
    expect(await readFloats(result.parameters!.buffer, SPACING_OFFSET)).toEqual(
      Array.from(changedSpacing)
    );
    expect((await readIntegers(result.gradient.buffer)).slice(0, GRADIENT_OFFSET / 4)).toEqual([
      0, 0, 0, 0
    ]);
    expect(
      (await readIntegers(result.validity.buffer)).slice(0, OUTPUT_VALIDITY_OFFSET / 4)
    ).toEqual([0, 0]);
    expect((await readIntegers(result.complete.buffer)).slice(0, STATUS_OFFSET / 4)).toEqual([
      0, 0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('wraps the x edge, marks an invalid wrapped neighbor and keeps a valid two-sample periodic axis flat', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {dimensions: [5, 2, 1], spacing: [2, 3, 5]} as const;
    const values = Float32Array.of(0, 1, 4, 9, 16, 11, 12, 15, 20, 27);
    const validity = new Uint32Array(values.length).fill(3);
    const result = attachVolumeGradient(fixture, grid, 'periodic', values, validity);
    await fixture.run();
    const gradient = await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid, values, validity, boundary: 'periodic'})
    );
    expect(gradient.slice(0, 3)).toEqual([-3.75, 0, 0]);
    expect(gradient.slice(12, 15)).toEqual([-2.25, 0, 0]);

    validity[4] = 0;
    result.sourceValidity!.buffer.write(validity, INPUT_VALIDITY_OFFSET);
    const expected = evaluateVolumeGradient({grid, values, validity, boundary: 'periodic'});
    expect(Array.from(expected.validity)).toEqual([0, 1, 1, 0, 0, 1, 1, 1, 1, 0]);
    await fixture.run();
    await expectVolumeGradient(result, expected);
  } finally {
    fixture.destroy();
  }
});

it('publishes a three-sample periodic derivative across multiple workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {dimensions: [5, 3, 19], spacing: [1, 1, 1]} as const;
    const verticalSamples = [0, 1, 4];
    // X and Z also vary so late rows exercise preparation and upstream evaluation.
    const values = sampleVolumeGradientField(
      grid,
      (horizontal, vertical, depth) => horizontal ** 2 + verticalSamples[vertical] + 2 * depth
    );
    const result = attachVolumeGradient(fixture, grid, 'periodic', values);
    await fixture.run();
    const gradient = await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid, values, boundary: 'periodic'})
    );
    const verticalDerivatives = [-1.5, 2, -0.5];
    for (const [row, [, vertical]] of Array.from(
      iterateVolumeCoordinates(grid.dimensions)
    ).entries()) {
      expect(gradient[3 * row + 1]).toBe(verticalDerivatives[vertical]);
    }
    expect(gradient.slice(3 * 256, 3 * 257)).toEqual([2, -1.5, 2]);
    expect(gradient.slice(3 * 284, 3 * 285)).toEqual([-4.5, -0.5, -17]);
  } finally {
    fixture.destroy();
  }
});

it('handles a two-sample secant and three-sample quadratic without expanding singleton axes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {dimensions: [1, 2, 3], spacing: [4, 0.5, 2]} as const;
    const values = sampleVolumeGradientField(
      grid,
      (_horizontal, vertical, depth) => -7 * vertical + 2 * depth ** 2 - 3 * depth
    );
    const result = attachVolumeGradient(fixture, grid, 'one-sided', values);
    const point = {dimensions: [1, 1, 1], spacing: grid.spacing} as const;
    // The helper's default ID is graph-wide, so test the one-voxel volume on a separate graph.
    await fixture.run();
    const gradient = await expectVolumeGradient(
      result,
      evaluateVolumeGradient({grid, values, boundary: 'one-sided'})
    );
    expect(gradient).toEqual([0, -7, -3, 0, -7, -3, 0, -7, 5, 0, -7, 5, 0, -7, 13, 0, -7, 13]);

    const pointFixture = makeSpatialFixture(device);
    try {
      const pointValues = Float32Array.of(23);
      const pointResult = attachVolumeGradient(pointFixture, point, 'periodic', pointValues);
      await pointFixture.run();
      await expectVolumeGradient(
        pointResult,
        evaluateVolumeGradient({grid: point, values: pointValues, boundary: 'periodic'})
      );
      pointValues[0] = -Infinity;
      pointResult.values.buffer.write(pointValues, FIELD_OFFSET);
      await pointFixture.run();
      await expectVolumeGradient(
        pointResult,
        evaluateVolumeGradient({grid: point, values: pointValues, boundary: 'periodic'})
      );
    } finally {
      pointFixture.destroy();
    }
  } finally {
    fixture.destroy();
  }
});
