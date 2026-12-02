// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

export const DILATED_CONVOLUTION_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override INPUT_CHANNELS: u32;
override OUTPUT_CHANNELS: u32;
override KERNEL_SIZE: u32;
override DILATION: u32;
const TILE_SIZE: u32 = 8u;
var<workgroup> sourceTile: array<f32, 64>;
var<workgroup> weightTile: array<f32, 64>;
`;

/** One lane computes an output channel at one pixel; the tile shares inputs and weights. */
export const DILATED_CONVOLUTION = /* wgsl */ `
if (workgroupIndex >= INVOCATION_COUNT / (TILE_SIZE * TILE_SIZE)) { return; }
let pixelCount = WIDTH * HEIGHT;
let pixelTiles = (pixelCount + TILE_SIZE - 1u) / TILE_SIZE;
let pixelLane = localInvocationIndex % TILE_SIZE;
let channelLane = localInvocationIndex / TILE_SIZE;
let pixel = workgroupIndex % pixelTiles * TILE_SIZE + pixelLane;
let outputChannel = workgroupIndex / pixelTiles * TILE_SIZE + channelLane;
let kernelArea = KERNEL_SIZE * KERNEL_SIZE;
let innerLength = INPUT_CHANNELS * kernelArea;
let padding = i32((KERNEL_SIZE / 2u) * DILATION);
var sum = 0.0;
for (var firstInner = 0u; firstInner < innerLength; firstInner += TILE_SIZE) {
  let sourceInner = firstInner + channelLane;
  let weightInner = firstInner + pixelLane;
  var sampleValue = 0.0;
  if (pixel < pixelCount && sourceInner < innerLength) {
    let inputChannel = sourceInner / kernelArea;
    let tap = sourceInner % kernelArea;
    let column = i32(pixel % WIDTH) + i32(tap % KERNEL_SIZE * DILATION) - padding;
    let row = i32(pixel / WIDTH) + i32(tap / KERNEL_SIZE * DILATION) - padding;
    if (column >= 0 && column < i32(WIDTH) && row >= 0 && row < i32(HEIGHT)) {
      sampleValue = source[sourceOffset + inputChannel * pixelCount + u32(row) * WIDTH + u32(column)];
    }
  }
  sourceTile[localInvocationIndex] = sampleValue;
  var weight = 0.0;
  if (outputChannel < OUTPUT_CHANNELS && weightInner < innerLength) {
    weight = weights[weightsOffset + outputChannel * innerLength + weightInner];
  }
  weightTile[localInvocationIndex] = weight;
  workgroupBarrier();
  for (var tapLane = 0u; tapLane < TILE_SIZE; tapLane++) {
    sum += weightTile[channelLane * TILE_SIZE + tapLane] * sourceTile[tapLane * TILE_SIZE + pixelLane];
  }
  workgroupBarrier();
}
if (pixel < pixelCount && outputChannel < OUTPUT_CHANNELS) {
  result[resultOffset + outputChannel * pixelCount + pixel] = sum;
}
`;

// A storage boundary before the bias prevents the driver from reassociating it with
// the dot product, where large cancelling terms can otherwise erase a small bias.
export const CONVOLUTION_BIAS_DECLARATIONS = /* wgsl */ `
override PIXEL_COUNT: u32;
override BIAS_START: u32;
`;

export const CONVOLUTION_BIAS = /* wgsl */ `
let channel = index / PIXEL_COUNT;
let resultIndex = resultOffset + index;
result[resultIndex] = result[resultIndex] + weights[weightsOffset + BIAS_START + channel];
`;

export const POOL_DECLARATIONS = /* wgsl */ `
override INPUT_WIDTH: u32;
override INPUT_HEIGHT: u32;
override OUTPUT_WIDTH: u32;
override OUTPUT_HEIGHT: u32;
`;

export const MAX_POOL = /* wgsl */ `
let channel = index / (OUTPUT_WIDTH * OUTPUT_HEIGHT);
let first = sourceOffset + channel * INPUT_WIDTH * INPUT_HEIGHT +
  2u * (index / OUTPUT_WIDTH % OUTPUT_HEIGHT) * INPUT_WIDTH + 2u * (index % OUTPUT_WIDTH);
result[resultOffset + index] = max(max(source[first], source[first + 1u]),
  max(source[first + INPUT_WIDTH], source[first + INPUT_WIDTH + 1u]));
`;

export const NETWORK_BILINEAR = /* wgsl */ `
let channel = index / (OUTPUT_WIDTH * OUTPUT_HEIGHT);
let column = index % OUTPUT_WIDTH;
let row = index / OUTPUT_WIDTH % OUTPUT_HEIGHT;
let position = clamp(
  (vec2f(f32(column), f32(row)) + vec2f(0.5)) *
    (vec2f(f32(INPUT_WIDTH), f32(INPUT_HEIGHT)) / vec2f(f32(OUTPUT_WIDTH), f32(OUTPUT_HEIGHT))) - vec2f(0.5),
  vec2f(0.0), vec2f(f32(INPUT_WIDTH - 1u), f32(INPUT_HEIGHT - 1u))
);
let lower = vec2u(position);
let upper = min(lower + vec2u(1u), vec2u(INPUT_WIDTH - 1u, INPUT_HEIGHT - 1u));
let fraction = position - vec2f(lower);
let first = sourceOffset + channel * INPUT_WIDTH * INPUT_HEIGHT;
let top = mix(source[first + lower.y * INPUT_WIDTH + lower.x],
  source[first + lower.y * INPUT_WIDTH + upper.x], fraction.x);
let bottom = mix(source[first + upper.y * INPUT_WIDTH + lower.x],
  source[first + upper.y * INPUT_WIDTH + upper.x], fraction.x);
result[resultOffset + index] = mix(top, bottom, fraction.y);
`;

export const NETWORK_SIGMOID = /* wgsl */ `
let logit = source[sourceOffset + index];
let magnitude = exp(-abs(logit));
let probability = select(magnitude, 1.0, logit >= 0.0) / (1.0 + magnitude);
result[resultOffset + index] = select(getNaN(), probability, isFiniteValue(logit));
`;
