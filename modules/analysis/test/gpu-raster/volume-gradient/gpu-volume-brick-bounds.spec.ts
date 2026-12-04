// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUVolumeGradient,
  type GPUVolumeGradientBrickBoundsOutput
} from '../../../src/raster-analysis/voxelization/volume-gradient/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {evaluateVolumeBrickBounds, makeClippedBrickFixture} from './volume-brick-bounds-reference';

const FIELD_OFFSET = 20;
const SOURCE_VALIDITY_OFFSET = 24;
const MINIMUM_OFFSET = 12;
const MAXIMUM_OFFSET = 272;
const BRICK_VALIDITY_OFFSET = 16;
const GRADIENT_OFFSET = 16;
const GRADIENT_VALIDITY_OFFSET = 8;
const COMPLETE_OFFSET = 12;
const SENTINEL = 123456;

function makeBrickOutput(
  fixture: ReturnType<typeof makeSpatialFixture>,
  brickSize: GPUVolumeGradientBrickBoundsOutput['brickSize'],
  brickCount: number
) {
  const initial = new Float32Array(brickCount).fill(SENTINEL);
  const minimum = fixture.view('float32', initial, MINIMUM_OFFSET);
  const maximum = fixture.view('float32', initial, MAXIMUM_OFFSET);
  const validity = fixture.view(
    'uint32',
    new Uint32Array(brickCount).fill(SENTINEL),
    BRICK_VALIDITY_OFFSET
  );
  const output: GPUVolumeGradientBrickBoundsOutput = {
    brickSize,
    minimum: minimum.view,
    maximum: maximum.view,
    validity: validity.view
  };
  return {minimum, maximum, validity, output};
}

function makeGradientOutput(
  fixture: ReturnType<typeof makeSpatialFixture>,
  sampleCount: number,
  sentinel = SENTINEL
) {
  const gradient = fixture.view(
    'float32x3',
    new Float32Array(3 * sampleCount).fill(sentinel),
    GRADIENT_OFFSET
  );
  const validity = fixture.view(
    'uint32',
    new Uint32Array(sampleCount).fill(sentinel),
    GRADIENT_VALIDITY_OFFSET
  );
  const complete = fixture.view('uint32', Uint32Array.of(sentinel), COMPLETE_OFFSET);
  return {
    gradient,
    validity,
    complete,
    output: {gradient: gradient.view, validity: validity.view, status: {complete: complete.view}}
  };
}

async function expectBrickOutput(
  result: ReturnType<typeof makeBrickOutput>,
  expected: ReturnType<typeof evaluateVolumeBrickBounds>
) {
  const [minimum, maximum, validity] = await Promise.all([
    readFloats(result.minimum.buffer, MINIMUM_OFFSET),
    readFloats(result.maximum.buffer, MAXIMUM_OFFSET),
    readIntegers(result.validity.buffer, BRICK_VALIDITY_OFFSET)
  ]);
  // Exact, including the sign of zero and a NaN only for each missing bound.
  expect(minimum).toEqual(Array.from(expected.minimum));
  expect(maximum).toEqual(Array.from(expected.maximum));
  expect(validity).toEqual(Array.from(expected.validity));
}

it('writes two distinct bounds for two one-sample bricks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const values = fixture.view('float32', Float32Array.of(4, 9), FIELD_OFFSET);
    const bricks = makeBrickOutput(fixture, [1, 1, 1], 2);
    const gradient = makeGradientOutput(fixture, 2);
    fixture.graph.add(
      new GPUVolumeGradient({
        grid: {dimensions: [2, 1, 1], spacing: [1, 1, 1]},
        boundary: 'one-sided',
        values: values.view,
        output: {...gradient.output, brickBounds: bricks.output}
      })
    );
    await fixture.run();
    await expectBrickOutput(bricks, {
      minimum: Float32Array.of(4, 9),
      maximum: Float32Array.of(4, 9),
      validity: Uint32Array.of(1, 1)
    });
  } finally {
    fixture.destroy();
  }
});

it('reduces clipped source bricks on replay and preserves every legacy gradient, validity and status word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {dimensions, brickSize, values, sourceValidity} = makeClippedBrickFixture();
    const constant = new Float32Array(values.length).fill(-7);
    const validFlags = new Uint32Array(values.length).fill(2);
    const field = fixture.view('float32', constant, FIELD_OFFSET);
    const flags = fixture.view('uint32', validFlags, SOURCE_VALIDITY_OFFSET);
    const parameters = fixture.view('float32', Float32Array.of(2, 1, 0.5));
    const bricks = makeBrickOutput(fixture, brickSize, 8);
    const ordinary = makeGradientOutput(fixture, values.length);
    const enhanced = makeGradientOutput(fixture, values.length, SENTINEL + 1);
    const props = {
      grid: {dimensions, spacing: [2, 1, 0.5]},
      boundary: 'periodic',
      values: field.view,
      validity: flags.view,
      parameters: parameters.view
    } as const;
    fixture.graph.add(new GPUVolumeGradient({...props, id: 'ordinary', output: ordinary.output}));
    fixture.graph.add(
      new GPUVolumeGradient({
        ...props,
        id: 'with-bricks',
        output: {...enhanced.output, brickBounds: bricks.output}
      })
    );
    const expectUnchangedGradient = async () => {
      for (const band of ['gradient', 'validity', 'complete'] as const) {
        const [legacyWords, enhancedWords] = await Promise.all([
          readIntegers(ordinary[band].buffer),
          readIntegers(enhanced[band].buffer)
        ]);
        expect(enhancedWords, band).toEqual(legacyWords);
      }
    };

    await fixture.run();
    await expectBrickOutput(
      bricks,
      evaluateVolumeBrickBounds(dimensions, brickSize, constant, validFlags)
    );
    await expectUnchangedGradient();
    const constantGradient = await readFloats(enhanced.gradient.buffer, GRADIENT_OFFSET);
    expect(constantGradient).toHaveLength(3 * values.length);
    expect(constantGradient.every(component => component === 0)).toBe(true);
    expect(await readIntegers(enhanced.validity.buffer, GRADIENT_VALIDITY_OFFSET)).toEqual(
      Array.from(validFlags, () => 1)
    );
    expect(await readIntegers(enhanced.complete.buffer, COMPLETE_OFFSET)).toEqual([1]);

    const sourceWords = new Uint32Array(values.buffer);
    field.buffer.write(sourceWords, FIELD_OFFSET);
    flags.buffer.write(sourceValidity, SOURCE_VALIDITY_OFFSET);
    await fixture.run();
    const expected = evaluateVolumeBrickBounds(dimensions, brickSize, values, sourceValidity);
    await expectBrickOutput(bricks, expected);
    await expectUnchangedGradient();

    // Row 43 is the only usable sample in the last brick after this replay.
    values[43] = 37;
    sourceValidity[43] = 7;
    field.buffer.write(sourceWords, FIELD_OFFSET);
    flags.buffer.write(sourceValidity, SOURCE_VALIDITY_OFFSET);
    parameters.buffer.write(Float32Array.of(2, 0, 0.5));
    await fixture.run();
    expect(await readIntegers(enhanced.complete.buffer, COMPLETE_OFFSET)).toEqual([0]);
    const replayBounds = evaluateVolumeBrickBounds(dimensions, brickSize, values, sourceValidity);
    expect([replayBounds.minimum[7], replayBounds.maximum[7], replayBounds.validity[7]]).toEqual([
      37, 37, 1
    ]);
    await expectBrickOutput(bricks, replayBounds);
    await expectUnchangedGradient();
    expect(await readIntegers(field.buffer, FIELD_OFFSET)).toEqual(Array.from(sourceWords));
    expect(await readIntegers(flags.buffer, SOURCE_VALIDITY_OFFSET)).toEqual(
      Array.from(sourceValidity)
    );
    for (const [band, offset] of [
      ['minimum', MINIMUM_OFFSET],
      ['maximum', MAXIMUM_OFFSET],
      ['validity', BRICK_VALIDITY_OFFSET]
    ] as const) {
      const words = await readIntegers(bricks[band].buffer);
      expect(words.slice(0, offset / 4)).toEqual(new Array(offset / 4).fill(0));
    }
  } finally {
    fixture.destroy();
  }
});

it('reduces multiple samples per lane and preserves signed zeros and subnormal extrema without a mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [9, 5, 4] as const;
    const brickSize = [8, 5, 4] as const;
    const values = Float32Array.from({length: 180}, (_, row) => (row % 9 === 8 ? -0 : 6));
    // Local rows 120 and 159 in the first brick require later iterations of the lane loop.
    values[135] = -200;
    values[178] = 300;
    values[17] = -(2 ** -149);
    values[179] = 2 ** -149;
    const field = fixture.view('float32', values, FIELD_OFFSET);
    const bricks = makeBrickOutput(fixture, brickSize, 2);
    const gradient = makeGradientOutput(fixture, values.length);
    fixture.graph.add(
      new GPUVolumeGradient({
        grid: {dimensions, spacing: [1, 1, 1]},
        boundary: 'one-sided',
        values: field.view,
        output: {...gradient.output, brickBounds: bricks.output}
      })
    );
    await fixture.run();
    await expectBrickOutput(bricks, evaluateVolumeBrickBounds(dimensions, brickSize, values));
    expect((await readIntegers(bricks.minimum.buffer, MINIMUM_OFFSET))[1]).toBe(0x80000001);
    expect((await readIntegers(bricks.maximum.buffer, MAXIMUM_OFFSET))[1]).toBe(0x00000001);

    values[17] = -0;
    values[179] = 0;
    field.buffer.write(new Uint32Array(values.buffer), FIELD_OFFSET);
    await fixture.run();
    await expectBrickOutput(bricks, evaluateVolumeBrickBounds(dimensions, brickSize, values));
    expect((await readIntegers(bricks.minimum.buffer, MINIMUM_OFFSET))[1]).toBe(0x80000000);
    expect((await readIntegers(bricks.maximum.buffer, MAXIMUM_OFFSET))[1]).toBe(0x00000000);
  } finally {
    fixture.destroy();
  }
});
