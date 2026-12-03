// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainCameraRangeImageParameterValues,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH,
  GPUTerrainCameraRangeImage
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-camera-range-image.parameters';

const CAMERA_PITCH = (12 * Math.PI) / 180;
const pitchSine = Math.sin(CAMERA_PITCH);
const pitchCosine = Math.cos(CAMERA_PITCH);

export default defineOperationRun({
  parameters,
  createInputs({aspect}) {
    const width = 128;
    const height = 96;
    const cellSize = 10;
    const grid = makeGPURasterMetadata({width, height, cellSize, origin: [0, height * cellSize]});
    // Extend the headless test's oblique ray and raised block to a camera facing two ridges.
    const elevation = Float32Array.from({length: width * height}, (_, index) => {
      const east = index % width;
      const across = (Math.floor(index / width) - height / 2) / (height / 2);
      const nearRidge = (east - 42 - 8 * Math.sin(4 * across)) / 12;
      const farRidge = (east - 83 + 11 * across) / 17;
      return (
        (130 + 100 * Math.exp(-(((across - 0.36) / 0.32) ** 2))) * Math.exp(-(nearRidge ** 2)) +
        (120 + 180 * Math.exp(-(((across + 0.34) / 0.38) ** 2))) * Math.exp(-(farRidge ** 2))
      );
    });
    const imageHeight = 72;
    const imageWidth = Math.max(24, Math.min(160, Math.round(imageHeight * aspect)));
    return {grid, elevation, imageWidth, imageHeight};
  },
  build(builder, {grid, elevation, imageWidth, imageHeight}) {
    const terrain = builder.upload('terrain', 'float32', elevation);
    const settings = builder.allocate(
      'camera',
      'float32',
      GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH
    );
    const pixelCount = imageWidth * imageHeight;
    const range = builder.allocate('range', 'float32', pixelCount);
    const sky = builder.allocate('sky', 'uint32', pixelCount);
    builder.graph.add(
      new GPUTerrainCameraRangeImage(builder.graph, {
        grid,
        elevation: makeGPURasterBand(terrain.view, grid),
        imageWidth,
        imageHeight,
        parameters: settings.view,
        output: {
          range: range.view,
          zDepth: builder.allocate('z-depth', 'float32', pixelCount).view,
          hitEast: builder.allocate('hit-east', 'float32', pixelCount).view,
          hitNorth: builder.allocate('hit-north', 'float32', pixelCount).view,
          hitUp: builder.allocate('hit-up', 'float32', pixelCount).view,
          sky: sky.view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
          }
        }
      })
    );
    const focalLength = imageHeight * 1.1;
    return {
      outputs: {terrain, range, sky},
      update({eye, maximumDistance}) {
        settings.write(
          getGPUTerrainCameraRangeImageParameterValues(
            {
              intrinsics: [
                focalLength,
                0,
                imageWidth / 2,
                0,
                focalLength,
                imageHeight / 2,
                0,
                0,
                1
              ],
              cameraToEnu: [0, -pitchSine, pitchCosine, -1, 0, 0, 0, -pitchCosine, -pitchSine],
              eye: [-20, 480, eye],
              maximumDistance,
              earthCurvature: false
            },
            grid
          )
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set range and elevation',
    x: 'maximumDistance',
    y: 'eye',
    decorate: ({maximumDistance, eye}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Limit ${maximumDistance} m · eye ${eye} m`
    })
  }),
  draw: ({inputs, outputs, theme}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.terrain,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 300],
      hillshade: 0.6
    },
    {
      layer: 'raster',
      values: outputs.sky,
      columns: inputs.imageWidth,
      rows: inputs.imageHeight,
      ramp: 'categorical',
      categories: [theme.muted, theme.background]
    },
    {
      layer: 'raster',
      values: outputs.range,
      columns: inputs.imageWidth,
      rows: inputs.imageHeight,
      range: [100, 1050],
      smoothing: true
    }
  ]
});
