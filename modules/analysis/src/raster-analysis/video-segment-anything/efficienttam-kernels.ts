// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_GELU_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {MobileSAMImage} from '../segment-anything/mobile-sam-kernels';
import type {MobileSAMProgram, MobileSAMTensor} from '../segment-anything/mobile-sam-program';

/** Convolution checkpoint tensors use [output, input, kernelY, kernelX]. */
export function convolveEfficientTAM(
  program: MobileSAMProgram,
  name: string,
  input: MobileSAMImage,
  channels: number,
  kernel: number,
  stride = 1,
  padding = 0,
  withBias = true
): MobileSAMImage {
  const side = Math.floor((input.side + 2 * padding - kernel) / stride) + 1;
  const patchWidth = input.channels * kernel ** 2;
  let matrix = input.data;
  if (kernel !== 1 || stride !== 1 || padding !== 0) {
    matrix = program.allocate(`${name}-patches`, side ** 2 * patchWidth, 'float32');
    program.kernel(
      matrix.name,
      {source: input.data},
      {destination: matrix},
      matrix.length,
      /* wgsl */ `
      let pixel = index / ${patchWidth}u;
      let tap = index % ${kernel ** 2}u;
      let channel = (index / ${kernel ** 2}u) % ${input.channels}u;
      let column = i32(pixel % ${side}u * ${stride}u + tap % ${kernel}u) - ${padding};
      let row = i32(pixel / ${side}u * ${stride}u + tap / ${kernel}u) - ${padding};
      var value = 0.0;
      if (column >= 0 && row >= 0 && column < ${input.side} && row < ${input.side}) {
        let sourcePixel = u32(row) * ${input.side}u + u32(column);
        value = source[sourceOffset + sourcePixel * ${input.channels}u + channel];
      }
      destination[destinationOffset + index] = value;
    `
    );
  }
  const weight = program.weight(
    `${name}.weight`,
    [channels, input.channels, kernel, kernel],
    'transpose'
  );
  const data = program.multiply(matrix, weight, side ** 2, patchWidth, channels);
  if (withBias) {
    const bias = program.weight(`${name}.bias`, [channels]);
    program.kernel(
      `${name}-bias`,
      {weights: program.weightTensor(bias)},
      {destination: data},
      data.length,
      /* wgsl */ `
      destination[destinationOffset + index] += weights[weightsOffset + ${bias.offset}u + index % ${channels}u];
    `
    );
  }
  return {data, side, channels};
}

export function activateEfficientTAMGelu(
  program: MobileSAMProgram,
  name: string,
  data: MobileSAMTensor
) {
  program.kernel(
    name,
    {},
    {destination: data},
    data.length,
    /* wgsl */ `
    destination[destinationOffset + index] = gelu(destination[destinationOffset + index]);
  `,
    {declarations: DEPTH_GELU_WGSL}
  );
}

export function checkEfficientTAMFinite(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor
) {
  const flags = program.allocate(`${name}-flags`, source.length, 'uint32');
  program.kernel(
    flags.name,
    {source},
    {flags},
    flags.length,
    /* wgsl */ `
    flags[flagsOffset + index] = select(1u, 0u, finite(source[sourceOffset + index]));
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  return program.reduce(`${name}-invalid`, flags);
}

export const EFFICIENT_TAM_RESIZE_WGSL = /* wgsl */ `
fn resizeCoordinate(pixel: vec2u, sourceSize: vec2u, destinationSize: vec2u) -> vec2f {
  let position = (vec2f(pixel) + vec2f(0.5)) * vec2f(sourceSize) / vec2f(destinationSize) - vec2f(0.5);
  return clamp(position, vec2f(0.0), vec2f(sourceSize - vec2u(1u)));
}

fn bilinearCornerIndices(position: vec2f, size: vec2u) -> vec4u {
  let first = vec2u(position);
  let second = min(first + vec2u(1u), size - vec2u(1u));
  return vec4u(first.y * size.x + first.x, first.y * size.x + second.x,
    second.y * size.x + first.x, second.y * size.x + second.x);
}

fn interpolateBilinear(corners: vec4f, fraction: vec2f) -> f32 {
  return mix(mix(corners.x, corners.y, fraction.x), mix(corners.z, corners.w, fraction.x), fraction.y);
}
`;

export const EFFICIENT_TAM_SIGMOID_WGSL = /* wgsl */ `
fn efficientTAMSigmoid(value: f32) -> f32 {
  let decay = exp(-abs(value));
  return select(decay, 1.0, value >= 0.0) / (1.0 + decay);
}
`;
