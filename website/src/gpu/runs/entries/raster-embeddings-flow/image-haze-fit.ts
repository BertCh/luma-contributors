// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImageHazeFitParameterValues,
  GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
  GPUImageHazeFit
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {getCellAt, getCurtainX, getSwipeResult} from '../raster-bands-indices/support/gestures';
import {parameters} from './image-haze-fit.parameters';

const GRID: GPURasterMetadata = {
  width: 96,
  height: 54,
  affine: [1, 0, 0, 0, -1, 54],
  pixelInterpretation: 'area'
};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;
const DISTANCES = [9500, 6300, 4000, 2580, 1610, 1000, 655, 420, 255, 145];
const AIRLIGHT = [0.55, 0.7, 0.85];
const EXTINCTION = [0.00011, 0.000185, 0.00031];
const DARK_RADIANCE = [0.035, 0.045, 0.05];

export default defineOperationRun({
  parameters,
  createInputs({random}) {
    const image = AIRLIGHT.map(() => new Float32Array(PIXEL_COUNT));
    const colors = new Float32Array(PIXEL_COUNT * 3);
    const range = new Float32Array(PIXEL_COUNT);
    const skyMask = new Uint32Array(PIXEL_COUNT);

    // Adapt the known-coefficient fixture: keep the bright sky and dark tails in each range band.
    for (let column = 0; column < GRID.width; column++) {
      const horizon = Math.round(17 + 3 * Math.cos(column / 10) - 4 * Math.sin(column / 19));
      for (let row = 0; row < GRID.height; row++) {
        const pixel = row * GRID.width + column;
        const depth = (row - horizon) / (GRID.height - horizon);
        const distance = depth < 0 ? 0 : DISTANCES[Math.floor(depth * DISTANCES.length)];
        const forest = Math.sin(column * 0.26 + row * 0.17) + 0.38 * Math.sin(column * 0.81);
        const river = Math.abs(column - (61 + 11 * Math.sin(row / 7))) < 1 + 4 * depth;
        const ground = river ? [0.055, 0.24, 0.31] : [0.15, 0.31, 0.13];
        const shade = 0.7 + 0.3 * Math.sin(column * 0.12 + row * 0.53) + 0.16 * random();
        const cloud = 0.09 * Math.exp(-(((column - 27) / 13) ** 2 + ((row - 9) / 2.5) ** 2));
        range[pixel] = distance;
        skyMask[pixel] = Number(row < 5);
        for (let channel = 0; channel < image.length; channel++) {
          const airlight = AIRLIGHT[channel];
          const radiance = forest < -0.65 ? DARK_RADIANCE[channel] : ground[channel] * shade;
          const transmission = Math.exp(-EXTINCTION[channel] * distance);
          const observed = distance
            ? airlight + (radiance - airlight) * transmission
            : airlight + (row < 5 ? 0 : cloud);
          image[channel][pixel] = observed;
          colors[3 * pixel + channel] = observed;
        }
      }
    }
    return {image, colors, range, skyMask};
  },
  build(builder, {image, colors, range, skyMask}) {
    const band = (id: string, values: Float32Array<ArrayBuffer>) => ({
      id,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: builder.upload(id, 'float32', values).view}
    });
    const settings = builder.allocate('settings', 'float32', GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH);
    const dehazed = builder.allocate('dehazed', 'float32x3', PIXEL_COUNT);
    const bandCount = builder.allocate('band-count', 'uint32', 1);
    builder.graph.add(
      new GPUImageHazeFit({
        device: builder.device,
        grid: GRID,
        image: {
          red: band('red', image[0]),
          green: band('green', image[1]),
          blue: band('blue', image[2])
        },
        range: band('range', range),
        skyMask: builder.upload('sky-mask', 'uint32', skyMask).view,
        parameters: settings.view,
        output: {
          airlight: builder.allocate('airlight', 'float32', 3).view,
          extinction: builder.allocate('extinction', 'float32', 3).view,
          dehazed: dehazed.view,
          validity: builder.allocate('validity', 'uint32', PIXEL_COUNT).view,
          bandCount: bandCount.view
        }
      })
    );
    return {
      outputs: {source: builder.upload('hazy-rgb', 'float32x3', colors), dehazed, bandCount},
      update: ({minimumTransmission, maximumExtinction}) =>
        settings.write(
          getGPUImageHazeFitParameterValues({
            minimumRange: 100,
            maximumRange: 12000,
            maximumLogRangeJump: 0,
            minimumTransmission,
            maximumExtinction
          })
        )
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare haze removal',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek, world}) {
      const {index} = getCellAt(RASTER, world, pointer);
      const distance = inputs.range[index];
      const count = peek(outputs.bandCount)?.[0];
      const sample = distance === 0 ? 'Sky' : `${(distance / 1000).toFixed(2)} km`;
      return getSwipeResult(
        pointer,
        count === undefined ? 'Hazy / recovered' : `${sample} · ${count} fit bands`
      );
    }
  },
  draw: ({outputs, interaction, world}) => {
    const x = getCurtainX(interaction, world);
    return [
      {
        layer: 'image',
        context: true,
        alpha: 1,
        colors: outputs.source,
        ...RASTER,
        smoothing: true,
        clip: {side: 'left', x}
      },
      {
        layer: 'image',
        colors: outputs.dehazed,
        ...RASTER,
        smoothing: true,
        clip: {side: 'right', x}
      }
    ];
  }
});
