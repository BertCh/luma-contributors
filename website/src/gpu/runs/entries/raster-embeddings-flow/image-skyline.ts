// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImageSkylineParameterValues,
  GPU_IMAGE_SKYLINE_PARAMETER_LENGTH,
  GPUImageSkyline
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getCellAt, getCurtainX, getSwipeResult} from '../raster-bands-indices/support/gestures';
import {parameters} from './image-skyline.parameters';

const GRID = {width: 61, height: 41};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;

export default defineOperationRun({
  parameters,
  createInputs({random, world}) {
    const pixels = new Uint32Array(PIXEL_COUNT);
    const colors = new Float32Array(4 * PIXEL_COUNT);
    for (let row = 0; row < GRID.height; row++) {
      for (let column = 0; column < GRID.width; column++) {
        // The headless ridge fixture with a steep spur and a lighter distant slope.
        const ridge = Math.round(
          25 +
            4 * Math.sin(column / 7) +
            2 * Math.cos(column / 12) -
            9 * Math.exp(-(((column - 39) / 2.3) ** 2))
        );
        const cloud = Math.round(
          68 * Math.exp(-(((column - 23) / 11) ** 2 + ((row - 8) / 3.5) ** 2))
        );
        const grain = Math.round(6 * (random() - 0.5));
        const distantSlope = row < ridge + 4 + 2 * Math.sin(column / 11);
        const [red, green, blue] = (
          row < ridge
            ? [83 + row / 2 + cloud, 141 + row / 2 + cloud * 0.6, 199 + row / 4 + cloud * 0.2]
            : distantSlope
              ? [98, 114, 117]
              : [35 + row / 4, 53 + row / 3 + (column % 4), 34 + row / 3]
        ).map(channel => Math.round(channel + grain));
        const pixel = row * GRID.width + column;
        pixels[pixel] = (255 << 24) | (blue << 16) | (green << 8) | red;
        colors.set([(red / 255) ** 2.2, (green / 255) ** 2.2, (blue / 255) ** 2.2, 1], 4 * pixel);
      }
    }
    return {pixels, colors, world};
  },
  build(builder, {pixels, colors}) {
    const photo = builder.upload('photo', 'uint32', pixels);
    const settings = builder.allocate('settings', 'float32', GPU_IMAGE_SKYLINE_PARAMETER_LENGTH);
    const skyline = builder.allocate('skyline', 'float32', GRID.width);
    const confidence = builder.allocate('confidence', 'float32', GRID.width);
    const skyMask = builder.allocate('sky-mask', 'uint32', PIXEL_COUNT);
    builder.graph.add(
      new GPUImageSkyline({
        device: builder.device,
        grid: GRID,
        image: {id: 'photo', format: 'uint32', storage: {kind: 'buffer', values: photo.view}},
        parameters: settings.view,
        output: {skylineRow: skyline.view, confidence: confidence.view, skyMask: skyMask.view}
      })
    );
    return {
      outputs: {
        skyline,
        confidence,
        skyMask,
        colors: builder.upload('colors', 'float32x4', colors)
      },
      update: ({jumpCost, minimumConfidence}) =>
        settings.write(getGPUImageSkylineParameterValues(GRID, {jumpCost, minimumConfidence}))
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const bytes = await outputs.skyline.buffer.readAsync();
    const rows = new Float32Array(bytes.buffer, bytes.byteOffset, GRID.width);
    const segments: number[] = [];
    for (let column = 1; column < GRID.width; column++) {
      const before = rows[column - 1];
      const after = rows[column];
      if (Number.isFinite(before) && Number.isFinite(after)) {
        segments.push(
          ((column - 0.5) / GRID.width) * inputs.world.width,
          1 - before / GRID.height,
          ((column + 0.5) / GRID.width) * inputs.world.width,
          1 - after / GRID.height
        );
      }
    }
    return segments.length
      ? upload('skyline-segments', 'float32x4', Float32Array.from(segments))
      : undefined;
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare sky mask',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, peek, world}) {
      const {column} = getCellAt(RASTER, world, pointer);
      const row = peek(outputs.skyline)?.[column];
      const confidence = peek(outputs.confidence)?.[column];
      return getSwipeResult(
        pointer,
        row !== undefined && Number.isFinite(row) && confidence !== undefined
          ? `Row ${row.toFixed(1)} px · ${Math.round(confidence * 100)}%`
          : 'Photo / detected sky'
      );
    }
  },
  draw: ({outputs, interaction, world, extra, theme}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER, smoothing: true},
    {
      layer: 'raster',
      values: outputs.skyMask,
      ...RASTER,
      categories: [
        [theme.background[0], theme.background[1], theme.background[2]],
        theme.categories[0]
      ],
      alpha: 0.46,
      clip: {side: 'right', x: getCurtainX(interaction, world)}
    },
    ...(extra ? [{layer: 'lines' as const, segments: extra}] : [])
  ]
});
