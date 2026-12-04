// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterSceneFlowParameterValues,
  GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH,
  GPURasterSceneFlow,
  type GPURasterSceneFlowParameters
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-scene-flow.parameters';

const GRID = {width: 64, height: 36};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;
const CAMERA: GPURasterSceneFlowParameters['firstCamera'] = {
  intrinsics: [36, 0, (GRID.width - 1) / 2, 0, 36, (GRID.height - 1) / 2, 0, 0, 1],
  extrinsics: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
  near: 0.5,
  far: 10
};

function band(values: RunBuffer<'float32'>) {
  return {
    id: values.id,
    format: 'float32',
    storage: {kind: 'buffer', values: values.view}
  } as const;
}

export default defineOperationRun({
  parameters,
  caption: 'Motion magnitude from synthetic depth and flow. Purple marks unknown pixels.',
  createInputs() {
    const firstDepth = new Float32Array(PIXEL_COUNT).fill(8);
    const secondDepth = firstDepth.slice();
    const horizontal = new Float32Array(PIXEL_COUNT);
    const vertical = new Float32Array(PIXEL_COUNT);
    const mask = new Uint32Array(PIXEL_COUNT).fill(1);
    // Enlarge the moving-foreground fixture. Half-pixel flow samples two depth columns.
    for (let row = 8; row < 28; row++) {
      const depthSpread = (1 + Math.floor((row - 8) / 4)) * 0.25;
      for (let column = 15; column < 46; column++) {
        const pixel = row * GRID.width + column;
        if (column < 39) {
          firstDepth[pixel] = 2;
          horizontal[pixel] = 6.5;
        } else {
          // This static first-image background is covered by the shifted foreground.
          mask[pixel] = 0;
        }
        if (column >= 21) secondDepth[pixel] = 3.5 + (column % 2) * depthSpread;
      }
    }
    return {firstDepth, secondDepth, horizontal, vertical, mask};
  },
  build(builder, inputs) {
    const firstDepth = builder.upload('first-depth', 'float32', inputs.firstDepth);
    const calibration = builder.allocate(
      'calibration',
      'float32',
      GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH
    );
    const displacement = builder.allocate('displacement', 'float32x3', PIXEL_COUNT);
    const validity = builder.allocate('validity', 'uint32', PIXEL_COUNT);
    builder.graph.add(
      new GPURasterSceneFlow({
        grid: GRID,
        firstDepth: band(firstDepth),
        secondDepth: band(builder.upload('second-depth', 'float32', inputs.secondDepth)),
        flow: {
          u: builder.upload('flow-horizontal', 'float32', inputs.horizontal).view,
          v: builder.upload('flow-vertical', 'float32', inputs.vertical).view
        },
        mask: builder.upload('visibility', 'uint32', inputs.mask).view,
        parameters: calibration.view,
        output: {
          displacement: displacement.view,
          validity: validity.view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    const colors = builder.allocate('colors', 'float32x4', PIXEL_COUNT);
    builder.graph.add(
      createWGSLKernelNode(builder.graph, {
        id: 'scene-flow-colors',
        operation: 'SceneFlowDisplay',
        invocationCount: PIXEL_COUNT,
        bindings: [
          getWGSLKernelBinding('displacement', displacement.view),
          getWGSLKernelBinding('validity', validity.view),
          getWGSLKernelBinding('colors', colors.view, 'read_write')
        ],
        body: /* wgsl */ `
var shade = vec3f(0.26, 0.09, 0.40);
if (validity[validityOffset + index] != 0u) {
  let word = displacementOffset + index * 3u;
  let motion = vec3f(displacement[word], displacement[word + 1u], displacement[word + 2u]);
  let magnitude = length(motion);
  shade = vec3f(0.045, 0.082, 0.13);
  if (magnitude > 0.0) {
    shade = mix(vec3f(0.38, 0.12, 0.013), vec3f(0.98, 0.50, 0.065), min(magnitude / 4.0, 1.0));
  }
}
let destination = colorsOffset + index * 4u;
colors[destination] = shade.r;
colors[destination + 1u] = shade.g;
colors[destination + 2u] = shade.b;
colors[destination + 3u] = 1.0;`
      })
    );
    return {
      outputs: {firstDepth, colors},
      update(values) {
        calibration.write(
          getGPURasterSceneFlowParameterValues({
            firstCamera: CAMERA,
            secondCamera: {...CAMERA, far: values['secondCamera.far']},
            maximumDepthDifference: values.maximumDepthDifference
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust depth limits',
    x: 'maximumDepthDifference',
    y: 'secondCamera.far',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}],
      readout: `Spread ${values.maximumDepthDifference} m · far ${values['secondCamera.far']} m`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'raster', context: true, values: outputs.firstDepth, ...RASTER, range: [2, 8]},
    {layer: 'image', colors: outputs.colors, ...RASTER}
  ]
});
