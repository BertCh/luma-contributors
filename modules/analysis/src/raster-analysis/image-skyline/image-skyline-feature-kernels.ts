// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

export const IMAGE_DIMENSIONS = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override PIXEL_COUNT: u32;
`;

export const SKYLINE_UNPACK = /* wgsl */ `
  let pixel = image[imageOffset + index];
  colours[coloursOffset + index] = f32(pixel & 255u) / 255.0;
  colours[coloursOffset + PIXEL_COUNT + index] = f32((pixel >> 8u) & 255u) / 255.0;
  colours[coloursOffset + 2u * PIXEL_COUNT + index] = f32((pixel >> 16u) & 255u) / 255.0;
`;

export const SKYLINE_CORRECT_BLUR = /* wgsl */ `
  let pixel = index % PIXEL_COUNT;
  let plane = index - pixel;
  let column = pixel % WIDTH;
  let row = pixel / WIDTH;
  let coordinate = select(column, row, VERTICAL);
  let lastCoordinate = select(WIDTH, HEIGHT, VERTICAL) - 1u;
  let firstPixel = select(plane + row * WIDTH, plane + column, VERTICAL);
  let stride = select(1u, WIDTH, VERTICAL);
  let firstCopies = RADIUS - min(RADIUS, coordinate);
  let lastCopies = RADIUS - min(RADIUS, lastCoordinate - coordinate);
  let first = source[sourceOffset + firstPixel];
  let last = source[sourceOffset + firstPixel + lastCoordinate * stride];
  destination[destinationOffset + index] =
    (sums[sumsOffset + index] + f32(firstCopies) * first + f32(lastCopies) * last) /
    f32(2u * RADIUS + 1u);
`;

export const SKYLINE_LUMINANCE = /* wgsl */ `
const LUMINANCE_WEIGHTS = vec3<f32>(0.3, 0.59, 0.11);
`;

export const SKYLINE_COLOUR = /* wgsl */ `
fn imageColour(pixel: u32) -> vec3<f32> {
  return vec3<f32>(
    colours[coloursOffset + pixel],
    colours[coloursOffset + PIXEL_COUNT + pixel],
    colours[coloursOffset + 2u * PIXEL_COUNT + pixel]
  );
}
`;

export const SKYLINE_GRADIENT = /* wgsl */ `
  let column = index % WIDTH;
  let row = index / WIDTH;
  var magnitude = 0.0;
  if (column > 0u && column + 1u < WIDTH && row > 0u && row + 1u < HEIGHT) {
    let horizontal = dot(LUMINANCE_WEIGHTS, imageColour(index + 1u) - imageColour(index - 1u));
    let vertical = dot(LUMINANCE_WEIGHTS, imageColour(index + WIDTH) - imageColour(index - WIDTH));
    magnitude = length(vec2<f32>(horizontal, vertical));
  }
  gradient[gradientOffset + index] = magnitude;
`;

export const SKYLINE_EDGE = /* wgsl */ `
  let row = index / WIDTH;
  var signedStep = 0.0;
  var magnitude = 0.0;
  if (row >= 3u && row + 3u < HEIGHT) {
    let above = imageColour(index - WIDTH) + imageColour(index - 2u * WIDTH) +
      imageColour(index - 3u * WIDTH);
    let below = imageColour(index) + imageColour(index + WIDTH) + imageColour(index + 2u * WIDTH);
    let difference = (above - below) / 3.0;
    signedStep = dot(LUMINANCE_WEIGHTS, difference);
    magnitude = length(difference) * select(0.4, 1.0, signedStep > 0.0);
  }
  edge[edgeOffset + index] = magnitude;
  polarity[polarityOffset + index] = signedStep;
`;

export const SKYLINE_PRIOR = /* wgsl */ `
  let colour = imageColour(index);
  let luminance = dot(LUMINANCE_WEIGHTS, colour);
  let brightest = max(colour.r, max(colour.g, colour.b));
  let darkest = min(colour.r, min(colour.g, colour.b));
  let saturation = (brightest - darkest) / max(brightest, 1e-10);
  let textureValue = textureValues[textureValuesOffset + index];
  let blue = smoothstep(0.02, 0.12, colour.b - colour.r) *
    smoothstep(-0.02, 0.04, colour.b - colour.g);
  let blueSky = blue * smoothstep(0.15, 0.4, luminance);
  let cloud = smoothstep(0.5, 0.7, luminance) * (1.0 - smoothstep(0.15, 0.3, saturation)) *
    (1.0 - smoothstep(0.04, 0.12, textureValue));
  let green = smoothstep(0.0, 0.06, colour.g - colour.b);
  let smoothness = 1.0 - smoothstep(0.015, 0.05, textureValue);
  prior[priorOffset + index] = max(blueSky * smoothness, cloud) * (1.0 - green);
`;
