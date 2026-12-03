// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImageHazeFitParameterValues,
  type GPUImageHazeFitParameterOptions
} from '../../../src/raster-analysis/image-haze-fit/index';
import type {HazeReferenceInput} from './image-haze-fit-reference';

export function makeHazeScene(outlier = false) {
  const width = 40;
  const distances = [145, 255, 420, 655, 1000, 1610, 2580, 4000, 6300, 9500];
  const height = 4 + distances.length + 1;
  const length = width * height;
  const airlight = [0.55, 0.7, 0.85];
  const extinction = [0.00011, 0.000185, 0.00031];
  const image = [
    new Float32Array(length),
    new Float32Array(length),
    new Float32Array(length)
  ] as const;
  const range = new Float32Array(length);
  const skyMask = new Uint32Array(length);
  const mask = new Uint32Array(length).fill(1);
  const validity = new Uint32Array(length).fill(1);
  const radiance = new Float32Array(length * 3);
  const parameters = getGPUImageHazeFitParameterValues({
    minimumRange: 100,
    maximumRange: 12000,
    minimumTransmission: 0.12,
    minimumBandCount: 15,
    minimumTailCount: 4,
    maximumLogRangeJump: 0
  });
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const index = row * width + column;
      const distance = row < 4 ? 0 : (distances[row - 4] ?? 80000);
      range[index] = distance;
      skyMask[index] = Number(row < 2);
      for (let channel = 0; channel < 3; channel++) {
        const dark = 0.04 + (outlier && row === 9 ? 0.16 : 0);
        // Dark objects occupy different columns in each channel, so a shared dark mask fails.
        const emitted = (column + channel * 11) % width < 6 ? dark : 0.32 + 0.004 * column;
        radiance[index * 3 + channel] = emitted;
        const transmission = Math.exp(-extinction[channel] * distance);
        image[channel][index] =
          distance === 0
            ? row >= 2
              ? airlight[channel] + 0.09
              : airlight[channel] - (column < 12 ? 0.2 : 0)
            : emitted * transmission + airlight[channel] * (1 - transmission);
      }
    }
  }
  // Test fit masking independently of raster validity. The pixel still dehazes.
  mask[width * 6 + 20] = 0;
  validity[width * 10 + 16] = 0;
  image[0][width * 10 + 17] = NaN;
  return {
    width,
    height,
    image,
    range,
    skyMask,
    mask,
    validity,
    parameters,
    depthEdgeRadius: 1,
    maximumIterations: 4,
    radiance,
    trueAirlight: airlight,
    trueExtinction: extinction
  } satisfies HazeReferenceInput & {
    radiance: Float32Array;
    trueAirlight: number[];
    trueExtinction: number[];
  };
}

export function makeHazeEdgeScene() {
  const original = makeHazeScene(true);
  const repetitions = 8;
  const rows = Array.from(
    {length: original.width * original.height * repetitions},
    (_, index) =>
      Math.floor(index / (original.width * repetitions)) * original.width + (index % original.width)
  );
  return {
    ...original,
    height: original.height * repetitions,
    // Contaminate the second row in each terrain strip. It is excluded only after dilation
    // and would otherwise dominate every band's low-percentile statistics.
    image: original.image.map(channel =>
      Float32Array.from(rows, (source, index) => {
        const row = Math.floor(index / original.width);
        return row % repetitions === 1 && original.range[source] > 0 ? 0.01 : channel[source];
      })
    ) as [Float32Array, Float32Array, Float32Array],
    range: Float32Array.from(rows, index => original.range[index]),
    validity: Uint32Array.from(rows, index => original.validity[index]),
    mask: Uint32Array.from(rows, index => original.mask[index]),
    skyMask: Uint32Array.from(rows, index => original.skyMask[index]),
    parameters: getGPUImageHazeFitParameterValues({
      minimumRange: 100,
      maximumRange: 12000,
      minimumTransmission: 0.12,
      minimumBandCount: 15,
      minimumTailCount: 4,
      maximumLogRangeJump: 0.12,
      fitTolerance: 0
    })
  };
}

type Sample = {range: number; color: readonly [number, number, number]};

export function makeHazeRaster(
  width: number,
  height: number,
  sample: (row: number, column: number) => Sample,
  parameters = getGPUImageHazeFitParameterValues({maximumLogRangeJump: 0}),
  maximumIterations = 4
): HazeReferenceInput {
  const length = width * height;
  const image = [
    new Float32Array(length),
    new Float32Array(length),
    new Float32Array(length)
  ] as const;
  const range = new Float32Array(length);
  const skyMask = new Uint32Array(length);
  for (let index = 0; index < length; index++) {
    const entry = sample(Math.floor(index / width), index % width);
    range[index] = entry.range;
    skyMask[index] = Number(entry.range === 0);
    image.forEach((channel, channelIndex) => {
      channel[index] = entry.color[channelIndex];
    });
  }
  return {width, height, image, range, skyMask, parameters, depthEdgeRadius: 0, maximumIterations};
}

export function makeAdjacentPercentileScene() {
  const distances = [0, 1000, 2000, 4000];
  return makeHazeRaster(40, 4, (row, column) => {
    const intensity = row === 0 ? 0.8 : 0.5 + column * 2 ** -24;
    return {range: distances[row], color: [intensity, intensity, intensity]};
  });
}

export function makeInsensitiveHazeScene() {
  const distances = [0, 1000, 2000, 4000];
  const parameters = getGPUImageHazeFitParameterValues({
    minimumExtinction: 1,
    maximumExtinction: 2,
    maximumLogRangeJump: 0
  });
  return makeHazeRaster(
    40,
    4,
    row => {
      const intensity = row === 0 ? 0.8 : 0.2;
      return {range: distances[row], color: [intensity, intensity, intensity]};
    },
    parameters
  );
}

export function makeCloseLuminanceSkyScene() {
  return makeHazeRaster(20, 1, (_, column) => ({
    range: 0,
    color: column < 8 ? [0, 0.2126, 0] : column < 16 ? [0.7152, 0, 0] : [1, 1, 1]
  }));
}

export function makeSmallDenominatorHazeScene() {
  const distances = [0, 1600, 2500, 4000];
  const intensities = [0.8, 0.9, 0.2, 0.2];
  const parameters = getGPUImageHazeFitParameterValues({
    minimumExtinction: 0.01,
    maximumExtinction: 0.011,
    maximumLogRangeJump: 0
  });
  return makeHazeRaster(
    100,
    4,
    row => ({
      range: distances[row],
      color: [intensities[row], intensities[row], intensities[row]]
    }),
    parameters,
    1
  );
}

function makeUniformStrips(
  distances: number[],
  intensities: number[],
  options: GPUImageHazeFitParameterOptions = {}
) {
  return makeHazeRaster(
    64,
    distances.length,
    row => {
      const intensity = intensities[row];
      return {range: distances[row], color: [intensity, intensity, intensity]};
    },
    getGPUImageHazeFitParameterValues({maximumLogRangeJump: 0, ...options})
  );
}

export function makeFlatObjectiveHazeScene() {
  return makeUniformStrips([0, 1000, 2000, 4000], [0.5, 0.75, 0.75, 0.25]);
}

export function makeOpticallyThinHazeScene() {
  const distances = [1000, 2000, 4000];
  const trueExtinction = 3e-12;
  const airlight = Math.fround(0.8);
  const scene = makeUniformStrips(
    [0, ...distances],
    [airlight, ...distances.map(distance => -airlight * Math.expm1(-trueExtinction * distance))],
    {minimumExtinction: Math.fround(1e-12), maximumExtinction: 5e-12}
  );
  return {...scene, trueExtinction};
}

export function makeBoundaryHazeScene() {
  const distances = [8 - 2 ** -21, 8, 8 + 2 ** -20, 9, 17];
  return makeUniformStrips(
    [0, ...distances],
    [0.75, ...distances.map(distance => 0.75 - 0.7 * Math.exp(-0.03 * distance))],
    {minimumRange: 1, maximumRange: 2 ** 24, minimumExtinction: 0.001, maximumExtinction: 0.1}
  );
}

function makeFittedUniformHazeScene() {
  const distances = [1000, 2000, 4000];
  const airlight = 0.75;
  return makeUniformStrips(
    [0, ...distances],
    [airlight, ...distances.map(distance => airlight - 0.7 * Math.exp(-0.0003 * distance))]
  );
}

export function makeCameraRangeHazeScene() {
  const scene = makeFittedUniformHazeScene();
  scene.range.fill(Infinity, 0, scene.width);
  // A miss without the camera's sky flag is invalid, even when the frame is complete.
  scene.skyMask![scene.width - 1] = 0;
  return {...scene, cameraRangeComplete: 1};
}

export function makeLuminanceCollisionHazeScene() {
  return makeHazeRaster(20, 1, (_, column) => ({
    range: 0,
    color:
      column < 8 ? [0, 2126 / 2 ** 24, 0] : column < 16 ? [7152 / 2 ** 24, 0, 2 ** -60] : [1, 1, 1]
  }));
}

export function makeIdentityFloorHazeScene() {
  const {parameters, ...scene} = makeFittedUniformHazeScene();
  parameters[2] = 1;
  const pixel = scene.range.length - 1;
  const mask = new Uint32Array(scene.range.length).fill(1);
  mask[pixel] = 0;
  const intensity = [2 ** -27, 2 ** -28, 2 ** -29];
  scene.image.forEach((channel, index) => {
    channel[pixel] = intensity[index];
  });
  return {...scene, parameters, mask, pixel, intensity};
}

export function makeMixedDistanceHazeScene() {
  const airlight = [0.55, 0.7, 0.85];
  const extinction = [0.00011, 0.000185, 0.00031];
  const bandIndices = [2, 4, 6, 8, 10, 12, 14, 17];
  const bandWidth = Math.log(150000 / 200) / 24;
  const scene = makeHazeRaster(40, 1 + bandIndices.length, (row, column) => {
    if (row === 0) return {range: 0, color: [airlight[0], airlight[1], airlight[2]]};
    const nearRange = 200 * Math.exp((bandIndices[row - 1] + 0.1) * bandWidth);
    const range = column < 8 ? 1.2 * nearRange : nearRange;
    const observed = (channel: number) => {
      const dark = channel === 0 ? column < 8 : column >= 8 && column < 16;
      const radiance = dark ? 0.04 : 0.55;
      return (
        airlight[channel] + (radiance - airlight[channel]) * Math.exp(-extinction[channel] * range)
      );
    };
    return {range, color: [observed(0), observed(1), observed(2)]};
  });
  return {...scene, trueExtinction: extinction};
}
