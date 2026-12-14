// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUImageHazeFit,
  GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
  type GPUImageHazeFitOutput
} from '../../../src/raster-analysis/image-haze-fit/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  makeAdjacentPercentileScene,
  makeBoundaryHazeScene,
  makeCameraRangeHazeScene,
  makeCloseLuminanceSkyScene,
  makeFlatObjectiveHazeScene,
  makeHazeEdgeScene,
  makeHazeRaster,
  makeHazeScene,
  makeIdentityFloorHazeScene,
  makeInsensitiveHazeScene,
  makeLuminanceCollisionHazeScene,
  makeMixedDistanceHazeScene,
  makeOpticallyThinHazeScene,
  makeSmallDenominatorHazeScene
} from './image-haze-fit-fixtures';
import {computeImageHazeFitReference, type HazeReferenceInput} from './image-haze-fit-reference';

function createHarness(device: Device, scene: HazeReferenceInput) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const pixelCount = scene.width * scene.height;
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'haze-parameters',
    format: 'float32',
    length: GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
    values: scene.parameters
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const destroy = () => {
    try {
      compiled?.destroy();
    } finally {
      parameterBuffer.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
  function bind<Format extends 'float32' | 'float32x3' | 'uint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number,
    byteOffset = 0
  ): GraphDataView<Format> {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset});
  }
  function band(id: string, values: Float32Array) {
    return {
      id,
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: bind(id, createInputBuffer(device, values), 'float32', values.length)
      }
    };
  }
  const destinations = new Map<string, {buffer: Buffer; float: boolean}>();
  function destination<Format extends 'float32' | 'float32x3' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length * (format === 'float32x3' ? 3 : 1));
    destinations.set(id, {buffer, float: format !== 'uint32'});
    return bind(id, buffer, format, length);
  }

  try {
    const redSamples = new Float32Array(pixelCount + 1).fill(-88);
    const rawNoData = 0.9375;
    redSamples.set(
      scene.image[0].map(value => (Number.isNaN(value) ? rawNoData : value)),
      1
    );
    const redValues = bind('red', createInputBuffer(device, redSamples), 'float32', pixelCount, 4);
    const rangeBand = band(
      'range',
      scene.range.map(value => value * 0.5)
    );
    const maskBuffer = createInputBuffer(device, scene.mask ?? new Uint32Array(pixelCount).fill(1));
    const mask = bind('fit-mask', maskBuffer, 'uint32', pixelCount);
    const skyMaskBuffer = createInputBuffer(device, scene.skyMask ?? new Uint32Array(pixelCount));
    const skyMask = bind('sky-preference', skyMaskBuffer, 'uint32', pixelCount);
    const rangeValidity = bind(
      'range-validity',
      createInputBuffer(device, scene.validity ?? new Uint32Array(pixelCount).fill(1)),
      'uint32',
      pixelCount
    );
    const cameraCompleteBuffer =
      scene.cameraRangeComplete === undefined
        ? undefined
        : createInputBuffer(device, Uint32Array.of(scene.cameraRangeComplete));
    const cameraRangeComplete = cameraCompleteBuffer
      ? bind('camera-range-complete', cameraCompleteBuffer, 'uint32', 1)
      : undefined;
    const output = {
      airlight: destination('airlight', 'float32', 3),
      extinction: destination('extinction', 'float32', 3),
      darkRadiance: destination('darkRadiance', 'float32', 3),
      dehazed: destination('dehazed', 'float32x3', pixelCount),
      validity: destination('validity', 'uint32', pixelCount),
      skySampleCount: destination('skySampleCount', 'uint32', 1),
      bandCount: destination('bandCount', 'uint32', 1),
      status: {
        approximation: destination('approximation', 'uint32', 1),
        complete: destination('complete', 'uint32', 1),
        converged: destination('converged', 'uint32', 1),
        iterationCount: destination('iterationCount', 'uint32', 1),
        iterationLimitReached: destination('iterationLimitReached', 'uint32', 1),
        invalidCount: destination('invalidCount', 'uint32', 1)
      }
    } satisfies GPUImageHazeFitOutput;
    graph.add(
      new GPUImageHazeFit({
        device,
        grid: {
          width: scene.width,
          height: scene.height,
          affine: [3, 0.2, 520, 0.1, -3, 2480],
          pixelInterpretation: 'area'
        },
        image: {
          red: {
            id: 'red',
            format: 'float32',
            storage: {kind: 'buffer', values: redValues},
            noDataValue: rawNoData
          },
          green: band('green', scene.image[1]),
          blue: band('blue', scene.image[2])
        },
        range: {...rangeBand, scale: 2, validity: rangeValidity, noDataValue: NaN},
        parameters: parameterBuffer.importToGraph(graph),
        mask,
        skyMask,
        cameraRangeComplete,
        depthEdgeRadius: scene.depthEdgeRadius,
        maximumIterations: scene.maximumIterations,
        output
      })
    );
    const execution = graph.compile();
    compiled = execution;
    return {
      parameterBuffer,
      maskBuffer,
      skyMaskBuffer,
      cameraCompleteBuffer,
      destroy,
      async run() {
        submitGraph(device, execution);
        const entries = await Promise.all(
          Array.from(
            destinations,
            async ([name, {buffer, float}]) =>
              [name, await (float ? readFloat32(buffer) : readUint32(buffer))] as const
          )
        );
        return Object.fromEntries(entries);
      }
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

function expectFloats(
  actual: number[],
  expected: ArrayLike<number>,
  tolerance: number,
  name: string
) {
  expect(actual, name).toHaveLength(expected.length);
  let maximumError = 0;
  let maximumErrorIndex = 0;
  for (const [index, value] of actual.entries()) {
    if (Number.isNaN(expected[index])) {
      expect(value, `${name} ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(value), `${name} ${index}`).toBe(true);
      const error = Math.abs(value - expected[index]);
      if (error > maximumError) {
        maximumError = error;
        maximumErrorIndex = index;
      }
    }
  }
  expect(
    maximumError,
    `${name}[${maximumErrorIndex}] = ${actual[maximumErrorIndex]}, expected ${expected[maximumErrorIndex]}`
  ).toBeLessThanOrEqual(tolerance);
}

function compare(
  actual: Record<string, number[]>,
  reference: ReturnType<typeof computeImageHazeFitReference>
) {
  expectFloats(actual['airlight'], reference.airlight, 1e-6, 'airlight');
  expectFloats(actual['extinction'], reference.extinction, 3e-8, 'extinction');
  expectFloats(actual['darkRadiance'], reference.darkRadiance, 5e-5, 'dark radiance');
  expectFloats(actual['dehazed'], reference.dehazed, 6e-4, 'dehazed');
  expect(actual['validity']).toEqual(reference.validity);
  expect(actual['bandCount']).toEqual([reference.bandCount]);
  expect(actual['skySampleCount']).toEqual([reference.skySampleCount]);
  for (const [name, value] of Object.entries(reference.status))
    expect(actual[name], name).toEqual([value]);
}

it('recovers distinct known coefficients, inverts haze, and replays masks and parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeHazeScene();
  const missingRange = scene.range.length - 1;
  scene.range[missingRange] = NaN;
  const harness = createHarness(device, scene);
  try {
    const first = await harness.run();
    compare(first, computeImageHazeFitReference(scene));
    expect(first['invalidCount']).toEqual([3]);
    expect(first['validity'][missingRange]).toBe(0);
    expect(first['dehazed'].slice(3 * missingRange)).toEqual([NaN, NaN, NaN]);
    expectFloats(first['airlight'], scene.trueAirlight, 1e-6, 'known sky');
    expectFloats(first['extinction'], scene.trueExtinction, 3e-8, 'known extinction');

    const unclamped = scene.width * 7 + 13;
    expectFloats(
      first['dehazed'].slice(3 * unclamped, 3 * unclamped + 3),
      scene.radiance.subarray(3 * unclamped, 3 * unclamped + 3),
      4e-4,
      'known clear radiance'
    );
    const far = 13 * scene.width + 23;
    const blueOffset = 3 * far + 2;
    const blueAirlight = scene.trueAirlight[2];
    const floored = blueAirlight + (scene.image[2][far] - blueAirlight) / 0.12;
    expect(first['dehazed'][blueOffset]).toBeCloseTo(floored, 4);
    expect(Math.abs(first['dehazed'][blueOffset] - scene.radiance[blueOffset])).toBeGreaterThan(
      0.2
    );

    const lowerFloor = scene.parameters.slice();
    lowerFloor[2] = 0.01;
    harness.parameterBuffer.write(lowerFloor);
    const refloored = await harness.run();
    compare(refloored, computeImageHazeFitReference({...scene, parameters: lowerFloor}));
    expect(refloored['dehazed'][blueOffset]).toBeCloseTo(scene.radiance[blueOffset], 3);

    // Malformed contents immediately follow a successful fit with measured sky and supported bands.
    expect(refloored['complete']).toEqual([1]);
    expect(refloored['converged']).toEqual([1]);
    expect(refloored['bandCount'][0]).toBeGreaterThan(0);
    expect(refloored['skySampleCount'][0]).toBeGreaterThan(0);
    expect(refloored['iterationCount'][0]).toBeGreaterThan(0);
    expect(refloored['darkRadiance'].every(Number.isFinite)).toBe(true);
    const invalidParameters = scene.parameters.slice();
    invalidParameters[2] = NaN;
    harness.parameterBuffer.write(invalidParameters);
    compare(
      await harness.run(),
      computeImageHazeFitReference({...scene, parameters: invalidParameters})
    );
    harness.parameterBuffer.write(scene.parameters);
    expect(await harness.run()).toEqual(first);

    const mask = new Uint32Array(scene.range.length);
    harness.maskBuffer.write(mask);
    compare(await harness.run(), computeImageHazeFitReference({...scene, mask}));
    harness.maskBuffer.write(scene.mask);
    expect(await harness.run()).toEqual(first);
  } finally {
    harness.destroy();
  }
});

it('uses dilated depth-edge filtering, robust outlier weights and the all-sky fallback', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeHazeEdgeScene();
  const harness = createHarness(device, scene);
  try {
    const first = await harness.run();
    compare(first, computeImageHazeFitReference(scene));
    expect(first['bandCount']).toEqual([10]);
    expect(first['iterationLimitReached']).toEqual([1]);

    const skyMask = new Uint32Array(scene.range.length);
    harness.skyMaskBuffer.write(skyMask);
    const fallback = await harness.run();
    compare(fallback, computeImageHazeFitReference({...scene, skyMask}));
    expect(fallback['airlight'][0]).toBeCloseTo(scene.trueAirlight[0] + 0.09, 5);
  } finally {
    harness.destroy();
  }
});

it.each([
  ['adjacent float32 values outside the dark percentiles', makeAdjacentPercentileScene, 0],
  ['no transmission sensitivity in the extinction interval', makeInsensitiveHazeScene, 3]
] as const)('withholds a fit for %s and preserves measured sky', async (_, createScene, bandCount) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    compare(actual, computeImageHazeFitReference(scene));
    expectFloats(actual['airlight'], [0.8, 0.8, 0.8], 1e-6, 'measured sky');
    expect(actual['bandCount']).toEqual([bandCount]);
    expect(actual['extinction']).toEqual([NaN, NaN, NaN]);
    expect(actual['iterationCount']).toEqual([0]);
    expect(actual['complete']).toEqual([0]);
    expect(actual['validity'].slice(0, scene.width)).toEqual(new Array(scene.width).fill(1));
    expect(actual['validity'].slice(scene.width)).toEqual(new Array(scene.width * 3).fill(0));
  } finally {
    harness.destroy();
  }
});

it('distinguishes sky luminances that tie when their products round to float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeCloseLuminanceSkyScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    compare(actual, computeImageHazeFitReference(scene));
    expect(actual['skySampleCount']).toEqual([12]);
    expect(actual['airlight'][1]).toBe(0);
  } finally {
    harness.destroy();
  }
});

it('recovers the same extinction after scaling the sky and terrain radiance down together', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeHazeScene();
  const radianceScale = 1e-5;
  for (const channel of scene.image) {
    channel.set(channel.map(value => value * radianceScale));
  }
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    compare(actual, computeImageHazeFitReference(scene));
    expectFloats(
      actual['extinction'],
      scene.trueExtinction,
      3e-8,
      'known extinction after scaling'
    );
    expectFloats(
      actual['airlight'],
      scene.trueAirlight.map(value => value * radianceScale),
      1e-11,
      'scaled sky'
    );
    const pixel = 7 * scene.width + 13;
    expectFloats(
      actual['dehazed'].slice(3 * pixel, 3 * pixel + 3),
      scene.radiance.slice(3 * pixel, 3 * pixel + 3).map(value => value * radianceScale),
      4e-9,
      'scaled clear radiance'
    );
    expect(actual['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('sets first-round dark radiance to zero when the Rigi denominator is too small', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeSmallDenominatorHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['bandCount']).toEqual([3]);
    expect(actual['iterationCount']).toEqual([1]);
    expect(actual['iterationLimitReached']).toEqual([1]);
    expect(actual['darkRadiance']).toEqual([0, 0, 0]);
    expect(actual['validity'].every(value => value === 1)).toBe(true);
    expect(actual['extinction']).toEqual(Array(3).fill(scene.parameters[4]));
  } finally {
    harness.destroy();
  }
});

it('recovers known RGB extinction when red and green dark tails occur at different ranges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeMixedDistanceHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    compare(actual, computeImageHazeFitReference(scene));
    expect(actual['bandCount']).toEqual([8]);
    expectFloats(
      actual['extinction'],
      scene.trueExtinction,
      3e-8,
      'known extinction across mixed ranges'
    );
  } finally {
    harness.destroy();
  }
});

it('withholds a flat fitted prediction while copying sky and preserving measured airlight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeFlatObjectiveHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['bandCount']).toEqual([3]);
    expect(actual['airlight']).toEqual([0.5, 0.5, 0.5]);
    expect(actual['extinction']).toEqual([NaN, NaN, NaN]);
    expect(actual['darkRadiance']).toEqual([NaN, NaN, NaN]);
    expect(actual['complete']).toEqual([0]);
    expect(actual['iterationLimitReached']).toEqual([0]);
    expect(actual['validity'].slice(0, scene.width).every(value => value === 1)).toBe(true);
    expect(actual['validity'].slice(scene.width).every(value => value === 0)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it('recovers optically thin extinction and zero dark radiance from distinguishable samples', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeOpticallyThinHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['complete']).toEqual([1]);
    expectFloats(
      actual['extinction'],
      Array(3).fill(scene.trueExtinction),
      3e-15,
      'thin extinction'
    );
    expect(actual['validity'].every(value => value === 1)).toBe(true);
    expect(actual['dehazed'].slice(scene.width * 3).every(value => Math.abs(value) < 1e-11)).toBe(
      true
    );
  } finally {
    harness.destroy();
  }
});

it('keeps the predecessor of a power-of-two range edge in its own supported band', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeBoundaryHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['bandCount']).toEqual([3]);
    expect(actual['validity'].every(value => value === 1)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it('uses camera range misses as measured sky only on complete frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeCameraRangeHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['complete']).toEqual([1]);
    expect(actual['skySampleCount']).toEqual([scene.width - 1]);
    expect(actual['invalidCount']).toEqual([1]);
    expect(actual['airlight']).toEqual([0.75, 0.75, 0.75]);
    expect(actual['dehazed'].slice(0, 3)).toEqual([0.75, 0.75, 0.75]);
    expect(actual['validity'][scene.width - 1]).toBe(0);
    expect(actual['validity'][scene.width]).toBe(1);
    expectFloats(actual['extinction'], Array(3).fill(0.0003), 3e-8, 'camera-range extinction');
    harness.cameraCompleteBuffer!.write(Uint32Array.of(0));
    const incomplete = await harness.run();
    expect(incomplete['invalidCount']).toEqual([scene.range.length]);
    expect(incomplete['skySampleCount']).toEqual([0]);
    expect(incomplete['extinction']).toEqual([NaN, NaN, NaN]);
    expect(incomplete['complete']).toEqual([0]);
    expect(incomplete['validity'].every(value => value === 0)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it('does not invent dark-tail contrast in a uniform dim megapixel raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const intensity = 2 ** -50 + 2 ** -69;
  const distances = [0, 1000, 2000, 4000];
  const raster = makeHazeRaster(1024, 1024, row => ({
    range: distances[Math.floor(row / 256)],
    color: [intensity, intensity, intensity]
  }));
  const mask = new Uint32Array(raster.range.length);
  for (let row = 0; row < raster.height; row += 256) {
    mask.fill(1, row * raster.width, row * raster.width + 64);
  }
  const scene = {...raster, mask};
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['bandCount']).toEqual([3]);
    expect(actual['airlight']).toEqual(Array(3).fill(intensity));
    expect(actual['extinction']).toEqual([NaN, NaN, NaN]);
    expect(actual['iterationCount']).toEqual([0]);
    expect(actual['validity'][256 * scene.width]).toBe(0);
  } finally {
    harness.destroy();
  }
}, 30_000);

it('uses the low luminance bits to select the bright-sky subset and every channel median', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, makeLuminanceCollisionHazeScene());
  try {
    const actual = await harness.run();
    expect(actual['skySampleCount']).toEqual([12]);
    expect(actual['airlight']).toEqual([7152 / 2 ** 24, 0, 2 ** -60]);
  } finally {
    harness.destroy();
  }
});

it('copies small valid terrain intensities exactly at a transmission floor of one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeIdentityFloorHazeScene();
  const harness = createHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual['complete']).toEqual([1]);
    expect(actual['validity'][scene.pixel]).toBe(1);
    expect(actual['dehazed'].slice(3 * scene.pixel, 3 * scene.pixel + 3)).toEqual(scene.intensity);
  } finally {
    harness.destroy();
  }
});
