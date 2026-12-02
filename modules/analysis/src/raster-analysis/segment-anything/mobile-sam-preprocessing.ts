// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {MobileSAMGrid} from './mobile-sam-parameters';
import {mobileSAMPort, type MobileSAMProgram} from './mobile-sam-program';

const BYTE_RESIZE_FRACTION_BITS = 22;

/**
 * Pillow's byte-image bilinear resize widens its tent when shrinking and uses 22 fractional bits.
 * Each output coordinate has a clipped, normalized filter computed in double precision.
 * The tables depend only on validated grid dimensions.
 */
function getByteResizeFilter(sourceSize: number, targetSize: number) {
  const spacing = sourceSize / targetSize;
  const radius = Math.max(1, spacing);
  const inverseRadius = 1 / radius;
  const taps = 2 * Math.ceil(radius) + 1;
  const stride = 2 + taps;
  const words = new Uint32Array(targetSize * stride);
  const weights = new Float64Array(taps);
  for (let coordinate = 0; coordinate < targetSize; coordinate++) {
    const center = (coordinate + 0.5) * spacing;
    const first = Math.max(0, Math.trunc(center - radius + 0.5));
    const end = Math.min(sourceSize, Math.trunc(center + radius + 0.5));
    const start = coordinate * stride;
    words[start] = first;
    words[start + 1] = end - first;
    let total = 0;
    for (let tap = 0; tap < end - first; tap++) {
      const weight = Math.max(0, 1 - Math.abs((first + tap - center + 0.5) * inverseRadius));
      weights[tap] = weight;
      total += weight;
    }
    for (let tap = 0; tap < end - first; tap++)
      words[start + 2 + tap] = Math.trunc(
        0.5 + (weights[tap] / total) * 2 ** BYTE_RESIZE_FRACTION_BITS
      );
  }
  return {words, stride};
}

export function planMobileSAMPreprocessing(
  program: MobileSAMProgram,
  grid: MobileSAMGrid,
  masks: readonly boolean[]
) {
  const {width, height, resizedWidth, resizedHeight, imageSize} = grid;
  const pixels = width * height;
  const bands = ['red', 'green', 'blue'];
  const sources = Object.fromEntries(
    bands.map(name => [name, mobileSAMPort(name, pixels, 'float32')])
  );
  const validity = Object.fromEntries(
    bands.flatMap((name, index) =>
      masks[index] ? [[`${name}Mask`, mobileSAMPort(`${name}Mask`, pixels, 'uint32')]] : []
    )
  );
  const invalidPixels = program.allocate('invalid-pixels', pixels, 'uint32');
  const conditions = bands.flatMap((name, index) => [
    `finite(${name}Value) && ${name}Value >= 0.0 && ${name}Value <= 255.0`,
    ...(masks[index] ? [`${name}Mask[${name}MaskOffset + index] != 0u`] : [])
  ]);
  program.kernel(
    'check-image',
    {...sources, ...validity},
    {invalidPixels},
    pixels,
    /* wgsl */ `
    ${bands.map(name => `let ${name}Value = ${name}[${name}Offset + index];`).join('\n')}
    invalidPixels[invalidPixelsOffset + index] = select(1u, 0u, ${conditions.join(' && ')});
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const invalid = program.reduce('invalid-image', invalidPixels);
  const horizontal = getByteResizeFilter(width, resizedWidth);
  const horizontalFilter = program.uploadWords('horizontal-byte-filter', horizontal.words);
  const intermediate = program.allocate('horizontal-rgb-bytes', resizedWidth * height, 'uint32');
  program.kernel(
    'resize-rgb-horizontal',
    {...sources, invalidPixels, coefficients: horizontalFilter},
    {destination: intermediate},
    intermediate.length,
    /* wgsl */ `
      let column = index % ${resizedWidth}u;
      let row = index / ${resizedWidth}u;
      let filterRow = coefficientsOffset + column * ${horizontal.stride}u;
      let sourceStart = row * ${width}u + coefficients[filterRow];
      let tapCount = min(coefficients[filterRow + 1u], ${horizontal.stride - 2}u);
      var sum = vec3<u32>(1u << ${BYTE_RESIZE_FRACTION_BITS - 1}u);
      for (var tap = 0u; tap < tapCount; tap++) {
        let sourceIndex = sourceStart + tap;
        if (invalidPixels[invalidPixelsOffset + sourceIndex] == 0u) {
          let rgb = vec3<u32>(quantizeByte(red[redOffset + sourceIndex]),
            quantizeByte(green[greenOffset + sourceIndex]), quantizeByte(blue[blueOffset + sourceIndex]));
          sum += rgb * coefficients[filterRow + 2u + tap];
        }
      }
      let bytes = min(sum >> vec3<u32>(${BYTE_RESIZE_FRACTION_BITS}u), vec3<u32>(255u));
      destination[destinationOffset + index] = bytes.x | (bytes.y << 8u) | (bytes.z << 16u);
    `,
    {
      declarations: /* wgsl */ `
      fn quantizeByte(value: f32) -> u32 {
        let whole = floor(value);
        return u32(whole) + select(0u, 1u, value - whole >= 0.5);
      }
    `
    }
  );
  const vertical = getByteResizeFilter(height, resizedHeight);
  const verticalFilter = program.uploadWords('vertical-byte-filter', vertical.words);
  const preprocessed = program.allocate('preprocessed', imageSize ** 2 * 3, 'float32');
  program.kernel(
    'resize-rgb-vertical-and-normalize',
    {source: intermediate, coefficients: verticalFilter},
    {destination: preprocessed},
    imageSize ** 2,
    /* wgsl */ `
      let column = index % ${imageSize}u;
      let row = index / ${imageSize}u;
      var normalized = vec3<f32>(0.0);
      if (column < ${resizedWidth}u && row < ${resizedHeight}u) {
        let filterRow = coefficientsOffset + row * ${vertical.stride}u;
        let first = coefficients[filterRow];
        let tapCount = min(coefficients[filterRow + 1u], ${vertical.stride - 2}u);
        var sum = vec3<u32>(1u << ${BYTE_RESIZE_FRACTION_BITS - 1}u);
        for (var tap = 0u; tap < tapCount; tap++) {
          let packed = source[sourceOffset + (first + tap) * ${resizedWidth}u + column];
          let rgb = vec3<u32>(packed & 255u, (packed >> 8u) & 255u, packed >> 16u);
          sum += rgb * coefficients[filterRow + 2u + tap];
        }
        let bytes = vec3<f32>(min(sum >> vec3<u32>(${BYTE_RESIZE_FRACTION_BITS}u), vec3<u32>(255u)));
        normalized = (bytes - vec3<f32>(123.675, 116.28, 103.53)) /
          vec3<f32>(58.395, 57.12, 57.375);
      }
      let scalar = destinationOffset + index * 3u;
      destination[scalar] = normalized.x;
      destination[scalar + 1u] = normalized.y;
      destination[scalar + 2u] = normalized.z;
    `
  );
  return {preprocessed, invalid};
}
