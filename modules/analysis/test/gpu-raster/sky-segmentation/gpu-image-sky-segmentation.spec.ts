// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUImageSkySegmentation,
  GPURasterGuidedFilter,
  getGPURasterGuidedFilterParameterValues
} from '../../../src/raster-analysis/sky-segmentation';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createRasterTimeSeriesHarness,
  getMaximumAbsoluteDifference
} from '../raster-time-series/raster-time-series-test-utils';
import {guidedFilterOnCPU} from './guided-filter-reference';
import {skySegmentationOnCPU} from './sky-segmentation-reference';
import {readCheckpointReference} from './u2netp-reference';
import {
  blueSkyWeights,
  cancellingHalfWeights,
  halfTileWeights,
  randomWeights,
  rgba,
  skyBand
} from './sky-test-data';

function skyOutput(
  harness: ReturnType<typeof createRasterTimeSeriesHarness>,
  grid: {width: number; height: number}
) {
  const pixels = grid.width * grid.height;
  return {
    skyProbability: harness.output('refined', 'float32', pixels),
    rawSkyProbability: harness.output('raw', 'float32', pixels),
    skyMask: harness.output('mask', 'uint32', pixels),
    validity: harness.output('validity', 'uint32', pixels),
    skylineRow: harness.output('skyline', 'float32', grid.width),
    skylineValidity: harness.output('skylineValidity', 'uint32', grid.width),
    status: {complete: harness.output('complete', 'uint32', 1)}
  };
}

it('matches the float64 RGB guided filter at clipped borders and around missing samples', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 5, height: 3};
  const sourceSamples = Float64Array.from({length: 15}, (_, pixel) => ((pixel * 7) % 13) - 4);
  sourceSamples[1] = NaN;
  const red = Float64Array.from({length: 15}, (_, pixel) => (pixel % 5) / 4);
  const green = Float64Array.from({length: 15}, (_, pixel) => ((pixel * 7) % 13) / 12);
  const blue = red.map((value, pixel) => 0.6 * value + 0.4 * green[pixel]);
  red[4] = 2;
  green[12] = NaN;
  const sourceValidity = Uint32Array.from({length: 15}, (_, pixel) => (pixel === 8 ? 0 : 2));
  const guideValidity = Uint32Array.from({length: 15}, (_, pixel) => (pixel === 11 ? 0 : 3));
  const valid = sourceValidity.map((value, pixel) =>
    Number(Boolean(value && guideValidity[pixel]))
  );
  const epsilon = 0.02;
  try {
    const result = await harness.run(
      new GPURasterGuidedFilter({
        device,
        grid,
        source: skyBand(harness.floats(sourceSamples), harness.integers(sourceValidity)),
        guide: [
          skyBand(harness.floats(red)),
          skyBand(harness.floats(green)),
          skyBand(harness.floats(blue), harness.integers(guideValidity))
        ],
        radius: 2,
        parameters: harness.floats(getGPURasterGuidedFilterParameterValues(epsilon)),
        output: {
          values: harness.output('values', 'float32', 15),
          validity: harness.output('validity', 'uint32', 15),
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      })
    );
    const reference = guidedFilterOnCPU(grid, [red, green, blue], sourceSamples, 2, epsilon, valid);
    expect(getMaximumAbsoluteDifference(result['values'], reference)).toBeLessThanOrEqual(5e-5);
    expect(result['validity']).toEqual(
      Array.from(reference, value => Number(Number.isFinite(value)))
    );
    expect(result['complete']).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it('matches the float64 forward pass for dilated random weights, and refines on the image grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 9, height: 7};
  const modelSize = {width: 6, height: 4};
  const image = Uint32Array.from({length: 63}, (_, pixel) =>
    rgba((pixel * 43) % 256, (pixel * 97) % 256, (pixel * 163) % 256, pixel % 2 ? 0 : 255)
  );
  const weights = randomWeights();
  const reference = skySegmentationOnCPU(weights.model, grid, modelSize, image, 1, 0.015);
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize,
        image: skyBand(harness.integers(image)),
        weights: weights.bytes,
        radius: 1,
        epsilon: 0.015,
        output: skyOutput(harness, grid)
      })
    );
    expect(getMaximumAbsoluteDifference(result['raw'], reference.raw)).toBeLessThanOrEqual(3e-5);
    expect(getMaximumAbsoluteDifference(result['refined'], reference.refined)).toBeLessThanOrEqual(
      5e-5
    );
    expect(getMaximumAbsoluteDifference(result['skyline'], reference.skyline)).toBeLessThanOrEqual(
      3e-3
    );
    expect(result['mask']).toEqual(Array.from(reference.mask));
    expect(result['validity']).toEqual(Array(63).fill(1));
    expect(result['skylineValidity']).toEqual(
      Array.from(reference.skyline, row => Number(Number.isFinite(row)))
    );
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it.each([
  true,
  false
])('extracts the topmost crossing with whole-image validity %s', async usable => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 3, height: 5};
  const blues = [250, 40, 245, 30, 40, 245, 220, 40, 245, 10, 220, 245, 5, 230, 245];
  const image = Uint32Array.from(blues, blue => rgba(23, 147, blue, 0));
  const imageValidity = Array(15).fill(7);
  if (!usable) imageValidity[9] = 0;
  const weights = blueSkyWeights();
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize: grid,
        image: skyBand(harness.integers(image), harness.integers(imageValidity)),
        weights: weights.bytes,
        radius: 0,
        output: skyOutput(harness, grid)
      })
    );
    expect(result['complete']).toEqual([Number(usable)]);
    if (usable) {
      const reference = skySegmentationOnCPU(weights.model, grid, grid, image, 0, 0.002);
      expect(result['skylineValidity']).toEqual([1, 0, 0]);
      expect(result['skyline'][0]).toBeLessThan(1.5);
      expect(
        getMaximumAbsoluteDifference(result['skyline'], reference.skyline)
      ).toBeLessThanOrEqual(1e-5);
      expect(result['mask']).toEqual(Array.from(reference.mask));
    } else {
      expect(result['skylineValidity']).toEqual([0, 0, 0]);
      expect(result['validity']).toEqual(Array(15).fill(0));
      expect(result['mask']).toEqual(Array(15).fill(0));
      for (const name of ['raw', 'refined', 'skyline']) {
        for (const value of result[name]) expect(Number.isNaN(value)).toBe(true);
      }
    }
  } finally {
    harness.destroy();
  }
});

const checkpointUrl = import.meta.env['VITE_RIGI_SKYSEG_WEIGHTS'] as string | undefined;

it.runIf(Boolean(checkpointUrl))(
  'matches the original U²-Net-P checkpoint on synthetic sky and ground',
  async () => {
    const response = await fetch(checkpointUrl!);
    expect(response.ok, checkpointUrl).toBe(true);
    const weights = await response.arrayBuffer();
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', weights));
    expect(Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('')).toBe(
      '884ee489b70d2f38f2589489295d98ad5b0f4d62b57582c3cd7aabef74738f6a'
    );
    const grid = {width: 32, height: 32};
    const image = Uint32Array.from({length: 1024}, (_, pixel) => {
      const row = Math.floor(pixel / grid.width);
      const column = pixel % grid.width;
      return row < 12 + Math.round(3 * Math.sin(column / 5))
        ? rgba(70 + row, 145 + row, 235)
        : rgba(78 + (column % 7), 98 + ((row * 7 + column) % 20), 51);
    });
    const reference = skySegmentationOnCPU(
      readCheckpointReference(weights),
      grid,
      grid,
      image,
      3,
      0.002
    );
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    try {
      const result = await harness.run(
        new GPUImageSkySegmentation({
          device,
          grid,
          modelSize: grid,
          image: skyBand(harness.integers(image)),
          weights,
          output: skyOutput(harness, grid)
        })
      );
      expect(result['complete']).toEqual([1]);
      expect(getMaximumAbsoluteDifference(result['raw'], reference.raw)).toBeLessThanOrEqual(2e-3);
      expect(
        getMaximumAbsoluteDifference(result['refined'], reference.refined)
      ).toBeLessThanOrEqual(2e-3);
      for (let pixel = 0; pixel < reference.mask.length; pixel++) {
        if (Math.abs(reference.refined[pixel] - 0.5) > 2e-3)
          expect(result['mask'][pixel]).toBe(reference.mask[pixel]);
      }
    } finally {
      harness.destroy();
    }
  },
  120_000
);

it.each([
  {
    name: 'constant RGB at minimum epsilon',
    source: new Float32Array(64).fill(1),
    colour: 1023 / 1024,
    rgb: true,
    mean: 1
  },
  {
    name: 'cancelling source values',
    source: Float32Array.of(2 ** 26, 1, -(2 ** 26)),
    colour: 0,
    rgb: false,
    mean: Math.fround(1 / 3)
  },
  {
    name: 'a non-binary constant guide with cancelling source values',
    source: Float32Array.of(2 ** 40, 1.5 * 2 ** 40, -2.5 * 2 ** 40, 4),
    colour: 0.8,
    rgb: false,
    mean: 1
  },
  {
    name: 'a sum above the float32 range',
    source: Float32Array.of(2e38, 2e38),
    colour: 0,
    rgb: false,
    mean: Math.fround(2e38)
  },
  {
    name: 'an 8192-cell scan-based window',
    source: Float32Array.from({length: 8192}, (_, index) => (index === 4096 ? 8192 : 0)),
    colour: 0,
    rgb: false,
    mean: 1
  }
])('guides $name without losing the hand-computed mean', async ({source, colour, rgb, mean}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: source.length, height: 1};
  const guide = skyBand(harness.floats(new Float32Array(source.length).fill(colour)));
  try {
    const result = await harness.run(
      new GPURasterGuidedFilter({
        device,
        grid,
        source: skyBand(harness.floats(source)),
        guide: rgb ? [guide, guide, guide] : guide,
        radius: source.length - 1,
        epsilon: 1e-6,
        output: {
          values: harness.output('values', 'float32', source.length),
          validity: harness.output('validity', 'uint32', source.length),
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      })
    );
    expect(result['values']).toEqual(Array(source.length).fill(mean));
    expect(result['validity']).toEqual(Array(source.length).fill(1));
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {name: 'a varying scalar guide', source: [3, 5], epsilon: 0.25, expected: [3.5, 4.5]},
  {
    name: 'a slope outside the float32 range',
    source: [-2e38, 2e38],
    epsilon: undefined,
    expected: [-2e38 / 1.004, 2e38 / 1.004]
  }
])('predicts finite valid values with $name', async ({source, epsilon, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const result = await harness.run(
      new GPURasterGuidedFilter({
        device,
        grid: {width: 2, height: 1},
        source: skyBand(harness.floats(source)),
        guide: skyBand(harness.floats([0, 1])),
        radius: 1,
        epsilon,
        output: {
          values: harness.output('values', 'float32', 2),
          validity: harness.output('validity', 'uint32', 2),
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      })
    );
    for (const [index, value] of result['values'].entries()) {
      expect(Number.isFinite(value)).toBe(true);
      expect(value / expected[index]).toBeCloseTo(1, 6);
    }
    expect(result['validity']).toEqual([1, 1]);
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('keeps zero-logit probabilities at the mask threshold without inventing a skyline', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 1, height: 7};
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize: {width: 1, height: 9},
        radius: 0,
        image: skyBand(harness.integers(new Uint32Array(7).fill(rgba(64, 64, 64)))),
        weights: blueSkyWeights(0).bytes,
        output: skyOutput(harness, grid)
      })
    );
    expect(result['raw']).toEqual(Array(7).fill(0.5));
    expect(result['refined']).toEqual(Array(7).fill(0.5));
    expect(result['mask']).toEqual(Array(7).fill(1));
    expect(result['skylineValidity']).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it('preserves the F16 head bias when the products cancel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 3, height: 2};
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize: grid,
        radius: 0,
        image: skyBand(harness.integers(new Uint32Array(6).fill(rgba(64, 64, 64)))),
        weights: cancellingHalfWeights(),
        output: skyOutput(harness, grid)
      })
    );
    const expected = 1 / (1 + Math.exp(1));
    for (const value of result['raw']) expect(value).toBeCloseTo(expected, 6);
    expect(result['mask']).toEqual(Array(6).fill(0));
  } finally {
    harness.destroy();
  }
});

it('reduces a 65536-pixel area shrink across multiple partial-reduction levels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 65_536, height: 1};
  const image = Uint32Array.from({length: grid.width}, (_, pixel) =>
    rgba(0, 0, pixel < 49_152 ? 255 : 0)
  );
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize: {width: 1, height: 1},
        image: skyBand(harness.integers(image)),
        weights: blueSkyWeights().bytes,
        output: skyOutput(harness, grid)
      })
    );
    // The area mean of blue is 3/4. The blue fixture maps it to logit 1.
    const expected = 1 / (1 + Math.exp(-1));
    expect(
      getMaximumAbsoluteDifference(result['raw'], new Float64Array(grid.width).fill(expected))
    ).toBeLessThanOrEqual(2e-6);
    expect(result['mask'].every(value => value === 1)).toBe(true);
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
}, 30_000);

it('preserves a confident pixel and blends one-third guided probability at a band edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 14, height: 1};
  const blue = Float64Array.from({length: grid.width}, (_, column) =>
    column < 8 ? 255 : column === 8 ? 96 : 0
  );
  const image = Uint32Array.from(blue, value => rgba(19, 121, value));
  const weights = blueSkyWeights(12);
  const reference = skySegmentationOnCPU(weights.model, grid, grid, image, 3, 1);
  const predicted = guidedFilterOnCPU(
    grid,
    [
      new Float64Array(grid.width).fill(19 / 255),
      new Float64Array(grid.width).fill(121 / 255),
      blue.map(value => value / 255)
    ],
    reference.raw,
    3,
    1
  );
  const confident = 3;
  const boundary = 4;
  // First straddle is column 5. Averaging columns 3, 4 and 5 gives a band weight of 1/3 at 4.
  const fractional = (2 * reference.raw[boundary] + predicted[boundary]) / 3;
  expect(reference.raw[confident]).toBeGreaterThan(0.95);
  expect(reference.raw[8]).toBeGreaterThan(0.05);
  expect(reference.raw[8]).toBeLessThan(0.5);
  expect(Math.abs(predicted[confident] - reference.raw[confident])).toBeGreaterThan(0.01);
  expect(Math.abs(fractional - reference.raw[boundary])).toBeGreaterThan(0.01);
  expect(Math.abs(fractional - predicted[boundary])).toBeGreaterThan(0.01);
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize: grid,
        radius: 3,
        epsilon: 1,
        image: skyBand(harness.integers(image)),
        weights: weights.bytes,
        output: skyOutput(harness, grid)
      })
    );
    expect(result['raw'][confident]).toBeCloseTo(reference.raw[confident], 6);
    expect(result['raw'][8]).toBeCloseTo(reference.raw[8], 6);
    expect(result['refined'][confident]).toBe(result['raw'][confident]);
    expect(result['refined'][boundary]).toBeCloseTo(fractional, 5);
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('uses the ninth convolution output channel with independently specified F16 weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const grid = {width: 5, height: 3};
  const image = Uint32Array.from({length: 15}, (_, pixel) =>
    rgba((pixel * 17) % 256, (pixel * 43) % 256, (pixel * 53) % 256)
  );
  const expected = Float64Array.from(image, word => {
    const red = ((word & 255) / 255 - 0.485) / 0.229;
    const green = (((word >>> 8) & 255) / 255 - 0.456) / 0.224;
    const blue = (((word >>> 16) & 255) / 255 - 0.406) / 0.225;
    const ninth = 1.5 * red - 0.375 * green + 2 ** -24 * blue - 0.5;
    return 1 / (1 + Math.exp(-(0.75 * ninth + 0.25)));
  });
  try {
    const result = await harness.run(
      new GPUImageSkySegmentation({
        device,
        grid,
        modelSize: grid,
        radius: 0,
        image: skyBand(harness.integers(image)),
        weights: halfTileWeights().bytes,
        output: skyOutput(harness, grid)
      })
    );
    expect(getMaximumAbsoluteDifference(result['raw'], expected)).toBeLessThanOrEqual(2e-6);
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});
