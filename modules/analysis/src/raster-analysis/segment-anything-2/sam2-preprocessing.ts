// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IMAGE_GEOMETRY_TRIANGLE_WGSL} from '../image-geometry/image-geometry-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  mobileSAMPort,
  type MobileSAMProgram,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';
import type {SAM2Grid} from './sam2-parameters';

export function planSAM2ImagePreparation(
  program: MobileSAMProgram,
  grid: SAM2Grid,
  imageSize: number,
  masks: readonly boolean[]
) {
  const {width, height} = grid;
  const pixelCount = width * height;
  const colors = ['red', 'green', 'blue'];
  const colorViews = Object.fromEntries(
    colors.map(color => [color, mobileSAMPort(color, pixelCount, 'float32')])
  );
  const maskViews: Record<string, MobileSAMTensor<'uint32'>> = {};
  for (const [channel, color] of colors.entries()) {
    if (masks[channel]) {
      const name = `${color}Mask`;
      maskViews[name] = mobileSAMPort(name, pixelCount, 'uint32');
    }
  }
  const invalidPixels = program.allocate('invalid-rgb-pixels', pixelCount, 'uint32');
  program.kernel(
    invalidPixels.name,
    {...colorViews, ...maskViews},
    {invalidPixels},
    pixelCount,
    /* wgsl */ `
      let valid = ${colors.map(color => `validRgb(${color}[${color}Offset + index])`).join(' && ')}
        ${colors.map((color, channel) => (masks[channel] ? `&& ${color}Mask[${color}MaskOffset + index] != 0u` : '')).join(' ')};
      invalidPixels[invalidPixelsOffset + index] = u32(!valid);
    `,
    {
      declarations: /* wgsl */ `
      ${RASTER_FINITE_WGSL}
      fn validRgb(value: f32) -> bool { return finite(value) && value >= 0.0 && value <= 255.0; }
    `
    }
  );
  const invalid = program.reduce('invalid-rgb', invalidPixels);
  const horizontal = program.allocate('horizontal-rgb-resize', height * imageSize * 3, 'float32');
  // Torchvision's antialiased triangle widens when shrinking. At edges only in-bounds taps
  // contribute and the surviving weights are renormalized. Each pass uses pixel centers.
  program.kernel(
    horizontal.name,
    colorViews,
    {horizontal},
    horizontal.length,
    /* wgsl */ `
    let channel = index % 3u;
    let column = index / 3u % ${imageSize}u;
    let row = index / ${imageSize * 3}u;
    let center = sourceCenter(column, ${width}u, ${imageSize}u);
    let radius = triangleRadius(${width}u, ${imageSize}u);
    let taps = triangleRange(center, radius, ${width}u);
    var total = 0.0;
    var weightSum = 0.0;
    for (var tap = taps.x; tap <= taps.y; tap++) {
      let weight = triangleWeight(tap, center, radius);
      let pixel = row * ${width}u + u32(tap);
      var rgb = red[redOffset + pixel];
      if (channel == 1u) { rgb = green[greenOffset + pixel]; }
      if (channel == 2u) { rgb = blue[blueOffset + pixel]; }
      total += weight * (rgb / 255.0);
      weightSum += weight;
    }
    horizontal[horizontalOffset + index] = total / weightSum;
  `,
    {declarations: IMAGE_GEOMETRY_TRIANGLE_WGSL}
  );
  const data = program.allocate('square-normalized-rgb', imageSize ** 2 * 3, 'float32');
  program.kernel(
    data.name,
    {horizontal},
    {destination: data},
    data.length,
    /* wgsl */ `
    let channel = index % 3u;
    let row = index / ${imageSize * 3}u;
    let horizontalIndex = index % ${imageSize * 3}u;
    let center = sourceCenter(row, ${height}u, ${imageSize}u);
    let radius = triangleRadius(${height}u, ${imageSize}u);
    let taps = triangleRange(center, radius, ${height}u);
    var total = 0.0;
    var weightSum = 0.0;
    for (var tap = taps.x; tap <= taps.y; tap++) {
      let weight = triangleWeight(tap, center, radius);
      total += weight * horizontal[horizontalOffset + u32(tap) * ${imageSize * 3}u + horizontalIndex];
      weightSum += weight;
    }
    let mean = vec3f(0.485, 0.456, 0.406);
    let deviation = vec3f(0.229, 0.224, 0.225);
    destination[destinationOffset + index] = (total / weightSum - mean[channel]) / deviation[channel];
  `,
    {declarations: IMAGE_GEOMETRY_TRIANGLE_WGSL}
  );
  return {image: {data, side: imageSize, channels: 3}, invalid};
}
