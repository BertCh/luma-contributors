// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUVolumeGradientParameterValues,
  GPU_VOLUME_GRADIENT_PARAMETER_LENGTH,
  GPUVolumeGradient
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './volume-gradient.parameters';

const GRID = {dimensions: [33, 25, 7], spacing: [0.06, 0.08, 0.3]} as const;
const [WIDTH, HEIGHT, DEPTH] = GRID.dimensions;
const SLICE_COUNT = WIDTH * HEIGHT;
const SLICE_START = SLICE_COUNT * Math.floor(DEPTH / 2);

export default defineOperationRun({
  parameters,
  rebuildOn: ['boundary'],
  caption: 'Gradient magnitude through the middle of a synthetic quadratic volume.',
  createInputs() {
    // Adapt the GPU spec's cross-term quadratic to a centered domain with x varying fastest.
    const samples = Float32Array.from({length: SLICE_COUNT * DEPTH}, (_, row) => {
      const horizontal = ((row % WIDTH) - Math.floor(WIDTH / 2)) * GRID.spacing[0];
      const vertical =
        ((Math.floor(row / WIDTH) % HEIGHT) - Math.floor(HEIGHT / 2)) * GRID.spacing[1];
      const depth = (Math.floor(row / SLICE_COUNT) - Math.floor(DEPTH / 2)) * GRID.spacing[2];
      return (
        2 * horizontal ** 2 +
        3 * horizontal * vertical -
        0.5 * vertical ** 2 +
        0.5 * depth ** 2 -
        2 * horizontal * depth +
        0.5 * depth
      );
    });
    return {samples, scalarSlice: samples.slice(SLICE_START, SLICE_START + SLICE_COUNT)};
  },
  build(builder, {samples, scalarSlice}, values) {
    const spacing = builder.allocate('spacing', 'float32', GPU_VOLUME_GRADIENT_PARAMETER_LENGTH);
    const gradient = builder.allocate('gradient', 'float32x3', samples.length);
    builder.graph.add(
      new GPUVolumeGradient({
        grid: GRID,
        values: builder.upload('samples', 'float32', samples).view,
        boundary: values.boundary === 0 ? 'one-sided' : 'periodic',
        parameters: spacing.view,
        output: {
          gradient: gradient.view,
          validity: builder.allocate('validity', 'uint32', samples.length).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );

    const magnitude = builder.allocate('slice-magnitude', 'float32', SLICE_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'volume-gradient-slice-magnitude',
          operation: 'VolumeGradientDisplay',
          invocationCount: SLICE_COUNT,
          bindings: [
            {name: 'gradient', view: gradient.view, type: 'f32', access: 'read'},
            {name: 'magnitude', view: magnitude.view, type: 'f32', access: 'read_write'}
          ],
          body: /* wgsl */ `
let gradientWord = gradientOffset + 3u * (${SLICE_START}u + index);
let derivative = vec3f(gradient[gradientWord], gradient[gradientWord + 1u], gradient[gradientWord + 2u]);
magnitude[magnitudeOffset + index] = length(derivative);`
        })
      ]
    });

    return {
      outputs: {magnitude, scalarSlice: builder.upload('scalar-slice', 'float32', scalarSlice)},
      update(current) {
        spacing.write(
          getGPUVolumeGradientParameterValues([current.spacingX, current.spacingY, GRID.spacing[2]])
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'change axis spacing',
    x: 'spacingX',
    y: 'spacingY',
    decorate: (_, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.scalarSlice,
      columns: WIDTH,
      rows: HEIGHT,
      range: [-2, 4]
    },
    {
      layer: 'raster',
      values: outputs.magnitude,
      columns: WIDTH,
      rows: HEIGHT,
      range: [0, 12],
      smoothing: true
    }
  ]
});
