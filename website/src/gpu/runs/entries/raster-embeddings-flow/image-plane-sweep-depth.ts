// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImagePlaneSweepDepthParameterValues,
  GPUImagePlaneSweepDepth
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './image-plane-sweep-depth.parameters';

const GRID = {width: 40, height: 24};
const PIXEL_COUNT = GRID.width * GRID.height;
const PLANE_COUNT = 17;
const MINIMUM_DEPTH = 2;
const FOCAL_LENGTH = 28;
const CENTER_COLUMN = (GRID.width - 1) / 2;
const CENTER_ROW = (GRID.height - 1) / 2;
const CAMERA_CENTERS = [
  [0, 0],
  [-0.9, 0.08],
  [0.9, 0.04],
  [0.45, -0.38]
] as const;

// As in the headless fixture, intersect each camera ray with an independently textured plane.
function renderViews() {
  const luminance = new Float32Array(PIXEL_COUNT * CAMERA_CENTERS.length);
  const mask = new Uint32Array(luminance.length).fill(1);
  const tilt = 0.6;
  CAMERA_CENTERS.forEach(([centerX, centerY], viewIndex) => {
    for (let row = 0; row < GRID.height; row++) {
      for (let column = 0; column < GRID.width; column++) {
        const rayX = (column - CENTER_COLUMN) / FOCAL_LENGTH;
        const rayY = (row - CENTER_ROW) / FOCAL_LENGTH;
        const depth = (4 - tilt * centerX) / (1 + tilt * rayX);
        const textureX = (centerX / depth + rayX) * FOCAL_LENGTH;
        const textureY = (centerY / depth + rayY) * FOCAL_LENGTH;
        const index = viewIndex * PIXEL_COUNT + row * GRID.width + column;
        luminance[index] =
          viewIndex === 3
            ? 1
            : 0.5 +
              0.24 * Math.sin(textureX * 0.81 + textureY * 0.19) +
              0.14 * Math.cos(textureY * 0.69 - textureX * 0.11) +
              0.08 * Math.sin(textureX * 0.37 - textureY * 0.57);
        if (viewIndex === 0 && Math.hypot(column - 23, row - 10) < 2.5) mask[index] = 0;
      }
    }
  });
  return {luminance, mask};
}

export default defineOperationRun({
  parameters,
  caption:
    'Sweep a tilted plane with one occluded source. Ambiguity compares the selected depth with nonadjacent planes.',
  createInputs: renderViews,
  build(builder, {luminance, mask}) {
    const image = builder.upload('luminance', 'float32', luminance);
    const intrinsics = builder.upload(
      'intrinsics',
      'float32',
      Float32Array.from(
        CAMERA_CENTERS.flatMap(() => [
          FOCAL_LENGTH,
          0,
          CENTER_COLUMN,
          0,
          FOCAL_LENGTH,
          CENTER_ROW,
          0,
          0,
          1
        ])
      )
    );
    const extrinsics = builder.upload(
      'extrinsics',
      'float32',
      Float32Array.from(
        CAMERA_CENTERS.flatMap(([centerX, centerY]) => [
          1,
          0,
          0,
          -centerX,
          0,
          1,
          0,
          -centerY,
          0,
          0,
          1,
          0
        ])
      )
    );
    const settings = builder.allocate('parameters', 'float32', 3);
    const depth = builder.allocate('depth', 'float32', PIXEL_COUNT);
    const ambiguity = builder.allocate('ambiguity', 'float32', PIXEL_COUNT);
    builder.graph.add(
      new GPUImagePlaneSweepDepth({
        device: builder.device,
        grid: GRID,
        viewCount: CAMERA_CENTERS.length,
        planeCount: PLANE_COUNT,
        image: {
          id: 'luminance',
          format: 'float32',
          storage: {kind: 'buffer', values: image.view},
          validity: builder.upload('image-mask', 'uint32', mask).view
        },
        intrinsics: intrinsics.view,
        extrinsics: extrinsics.view,
        parameters: settings.view,
        output: {
          depth: depth.view,
          selectedPlane: builder.allocate('selected-plane', 'uint32', PIXEL_COUNT).view,
          support: builder.allocate('support', 'uint32', PIXEL_COUNT).view,
          ambiguity: ambiguity.view,
          validity: builder.allocate('validity', 'uint32', PIXEL_COUNT).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        depth,
        ambiguity,
        reference: builder.upload('reference', 'float32', luminance.subarray(0, PIXEL_COUNT))
      },
      update: ({maximumDepth, maximumPhotometricError}) =>
        settings.write(
          getGPUImagePlaneSweepDepthParameterValues({
            minimumDepth: MINIMUM_DEPTH,
            maximumDepth,
            maximumPhotometricError
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust depth sweep',
    x: 'maximumDepth',
    y: 'maximumPhotometricError',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs, values}) => [
    {
      layer: 'raster',
      columns: GRID.width,
      rows: GRID.height,
      values: outputs.reference,
      context: true,
      ramp: 'grey',
      range: [0, 1]
    },
    {
      layer: 'raster',
      columns: GRID.width,
      rows: GRID.height,
      values: values.display === 0 ? outputs.depth : outputs.ambiguity,
      ramp: 'sequential',
      range: values.display === 0 ? [MINIMUM_DEPTH, 8.5] : [0, 1]
    }
  ]
});
