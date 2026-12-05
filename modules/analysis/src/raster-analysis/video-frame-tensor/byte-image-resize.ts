// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';

export const BYTE_FILTER_FRACTION_BITS = 22;
export const BYTE_FILTER_SCALE = 2 ** BYTE_FILTER_FRACTION_BITS;
export const BYTE_FILTER_ROUNDING_BIAS = BYTE_FILTER_SCALE / 2;
export const BYTE_FILTER_ROW_HEADER_WORD_COUNT = 2;

export function getLanczos3Weight(distance: number): number {
  if (distance === 0) return 1;
  if (Math.abs(distance) >= 3) return 0;
  const angle = Math.PI * distance;
  return (Math.sin(angle) / angle) * (Math.sin(angle / 3) / (angle / 3));
}

export function packByteResizeCoefficient(weight: number): number {
  return Math.sign(weight) * Math.floor(Math.abs(weight) * BYTE_FILTER_SCALE + 0.5);
}

/**
 * Plans a Pillow RGB byte Lanczos axis. The row contains the first in-crop source index,
 * tap count, and signed coefficients. A destination window retains the scale and phase
 * of the full resized grid. Each row's worst-case byte sum fits in signed 32 bits.
 */
export function getPillowLanczos3Axis(
  id: string,
  port: string,
  sourceSize: number,
  destinationSize: number,
  destinationOrigin = 0,
  destinationCount = destinationSize
): {maximumTapCount: number; rowWidth: number; table: Int32Array} {
  const ratio = sourceSize / destinationSize;
  const filterScale = Math.max(1, ratio);
  const distanceScale = 1 / filterScale;
  const radius = 3 * filterScale;
  const maximumTapCount = Math.min(sourceSize, 2 * Math.ceil(radius) + 1);
  const rowWidth = maximumTapCount + BYTE_FILTER_ROW_HEADER_WORD_COUNT;
  const table = new Int32Array(destinationCount * rowWidth);
  const weights = new Float64Array(maximumTapCount);
  for (let destination = 0; destination < destinationCount; destination++) {
    const center = (destination + destinationOrigin + 0.5) * ratio;
    const first = Math.max(0, Math.floor(center - radius + 0.5));
    const end = Math.min(sourceSize, Math.floor(center + radius + 0.5));
    const tapCount = end - first;
    const row = destination * rowWidth;
    table[row] = first;
    table[row + 1] = tapCount;
    let total = 0;
    for (let tap = 0; tap < tapCount; tap++) {
      const weight = getLanczos3Weight((first + tap - center + 0.5) * distanceScale);
      weights[tap] = weight;
      total += weight;
    }
    let absoluteSum = 0;
    for (let tap = 0; tap < tapCount; tap++) {
      const coefficient = packByteResizeCoefficient(weights[tap] / total);
      table[row + BYTE_FILTER_ROW_HEADER_WORD_COUNT + tap] = coefficient;
      absoluteSum += Math.abs(coefficient);
    }
    validateMaximumCount(
      id,
      `${port} byte resize accumulator`,
      255 * absoluteSum + BYTE_FILTER_ROUNDING_BIAS,
      0x7fffffff
    );
  }
  return {maximumTapCount, rowWidth, table};
}

/** Shared straight-alpha RGB conversion before any spatial filtering. */
export const COMPOSITE_RGB_BYTE_ON_WHITE_WGSL = /* wgsl */ `
fn compositeRGBByteOnWhite(pixel: vec4f, channel: u32) -> i32 {
  let color = i32(round(pixel[channel] * 255.0));
  let alpha = i32(round(pixel.a * 255.0));
  return (color * alpha + 255 * (255 - alpha) + 127) / 255;
}
`;

/** Accumulate signed coefficient products from zero and round and saturate once per axis. */
export const FINISH_BYTE_IMAGE_RESIZE_WGSL = /* wgsl */ `
fn finishByteImageResize(sum: i32) -> i32 {
  return clamp((sum + ${BYTE_FILTER_ROUNDING_BIAS}) >> ${BYTE_FILTER_FRACTION_BITS}u, 0, 255);
}
`;
