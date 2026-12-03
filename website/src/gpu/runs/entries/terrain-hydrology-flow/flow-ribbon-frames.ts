// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUFlowRibbonFramesParameterValues,
  GPUFlowRibbonFrames,
  GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './flow-ribbon-frames.parameters';

const SAMPLE_COUNT = 97;
const TIE_STRIDE = 4;

export default defineOperationRun({
  parameters,
  caption: 'Change the width and starting direction of a ribbon on a synthetic helix.',
  createInputs: ({world}) => {
    const scale = Math.min(world.width, 1.4);
    const positions = new Float32Array(3 * SAMPLE_COUNT);
    const centerline = new Float32Array(4 * (SAMPLE_COUNT - 1));
    // Like the helical GPU fixture, rotate a fixed radius and advance along the axis.
    for (let sample = 0; sample < SAMPLE_COUNT; sample++) {
      const fraction = sample / (SAMPLE_COUNT - 1);
      const angle = (fraction * 2.6 - 0.25) * Math.PI;
      const longitudinal = 0.72 * (fraction - 0.5);
      const vertical = 0.19 * Math.cos(angle);
      const depth = 0.19 * Math.sin(angle);
      positions.set([longitudinal, vertical, depth], sample * 3);
      const projected = [
        world.width / 2 + scale * (longitudinal + 0.3 * depth),
        0.5 + scale * (0.82 * vertical + 0.45 * depth)
      ];
      if (sample > 0) centerline.set(projected, sample * 4 - 2);
      if (sample < SAMPLE_COUNT - 1) centerline.set(projected, sample * 4);
    }
    return {positions, centerline, scale, centerX: world.width / 2};
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x3', inputs.positions);
    const centerline = builder.upload('centerline', 'float32x4', inputs.centerline);
    const shape = builder.allocate('shape', 'float32', GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT);
    const ribbonEdges = builder.allocate('ribbon-edges', 'float32x3', SAMPLE_COUNT * 2);
    const validity = builder.allocate('validity', 'uint32', SAMPLE_COUNT);
    builder.graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        samplesPerTrajectory: SAMPLE_COUNT,
        parameters: shape.view,
        output: {
          frames: builder.allocate('frames', 'float32x3', SAMPLE_COUNT * 3).view,
          ribbonEdges: ribbonEdges.view,
          validity: validity.view,
          status: {
            uncertainCount: builder.allocate('uncertain-count', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    const rails = builder.allocate('rails', 'float32x4', (SAMPLE_COUNT - 1) * 2);
    const ties = builder.allocate('ties', 'float32x4', Math.ceil(SAMPLE_COUNT / TIE_STRIDE));
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'project-flow-ribbon',
          operation: 'project-flow-ribbon',
          bindings: [
            {name: 'edgeWords', view: ribbonEdges.view, type: 'f32', access: 'read'},
            {name: 'validity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'rails', view: rails.view, type: 'f32', access: 'read_write'},
            {name: 'ties', view: ties.view, type: 'f32', access: 'read_write'}
          ],
          invocationCount: SAMPLE_COUNT,
          declarations: `
fn projectEdge(row: u32) -> vec2f {
  let word = edgeWordsOffset + 3u * row;
  let depth = edgeWords[word + 2u];
  return vec2f(${inputs.centerX.toFixed(8)}, 0.5) + ${inputs.scale.toFixed(8)} *
    vec2f(edgeWords[word] + 0.3 * depth, 0.82 * edgeWords[word + 1u] + 0.45 * depth);
}`,
          body: `
  let valid = validity[validityOffset + index] != 0u;
  let edgeRow = 2u * index;
  if (index + 1u < ${SAMPLE_COUNT}u) {
    for (var side = 0u; side < 2u; side += 1u) {
      var line = vec4f(-10.0);
      if (valid && validity[validityOffset + index + 1u] != 0u) {
        line = vec4f(projectEdge(edgeRow + side), projectEdge(edgeRow + side + 2u));
      }
      let word = railsOffset + 4u * (edgeRow + side);
      rails[word] = line.x;
      rails[word + 1u] = line.y;
      rails[word + 2u] = line.z;
      rails[word + 3u] = line.w;
    }
  }
  if (index % ${TIE_STRIDE}u == 0u) {
    var tie = vec4f(-10.0);
    if (valid) {
      tie = vec4f(projectEdge(edgeRow), projectEdge(edgeRow + 1u));
    }
    let word = tiesOffset + 4u * (index / ${TIE_STRIDE}u);
    ties[word] = tie.x;
    ties[word + 1u] = tie.y;
    ties[word + 2u] = tie.z;
    ties[word + 3u] = tie.w;
  }`
        })
      ]
    });
    return {
      outputs: {centerline, rails, ties},
      update: values => {
        const angle = (values.initialNormal * Math.PI) / 180;
        shape.write(
          getGPUFlowRibbonFramesParameterValues({
            ribbonWidth: values.ribbonWidth,
            initialNormal: [0, Math.cos(angle), Math.sin(angle)]
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set width and tilt',
    x: 'ribbonWidth',
    y: 'initialNormal',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {layer: 'lines', segments: outputs.centerline, context: true, radius: 1},
    {layer: 'lines', segments: outputs.ties, radius: 1, color: [0.93, 0.56, 0.21, 0.8]},
    {layer: 'lines', segments: outputs.rails, radius: 1.5, color: [0.04, 0.64, 0.7, 1]}
  ]
});
