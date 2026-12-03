// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPUPointCloudNormalOrientation} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './pointcloud-normal-orientation.parameters';

const POINT_COUNT = 16;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic surface section. Dots mark oriented normal tips and share a color within each tree.',
  createInputs({world}) {
    const positions = new Float32Array(POINT_COUNT * 2);
    const axes = new Float32Array(POINT_COUNT * 3);
    for (let row = 0; row < POINT_COUNT; row++) {
      const fraction = row / (POINT_COUNT - 1);
      const pair = Math.floor(row / 2);
      const angle = -0.55 + pair * 0.08 + Math.floor(pair / 4) * 0.45;
      const sign = row % 4 === 0 || row % 4 === 3 ? 1 : -1;
      positions.set(
        [world.width * (0.09 + 0.82 * fraction), 0.42 + 0.23 * Math.sin(Math.PI * fraction)],
        row * 2
      );
      axes.set([sign * Math.sin(angle), sign * Math.cos(angle), 0], row * 3);
    }
    return {positions, axes, index: createPointIndex(positions), focus: {row: -1}};
  },
  build(builder, {positions, axes}, values) {
    const capacity = values['capacity'];
    // As in the weighted fixture, strong links form pairs before one-way bridges join them.
    const indices = new Uint32Array(POINT_COUNT * capacity);
    const counts = new Uint32Array(POINT_COUNT);
    for (let row = 0; row < POINT_COUNT; row++) {
      indices[row * capacity] = row ^ 1;
      counts[row] = 1;
      if (capacity === 2 && row % 2 === 1 && row + 1 < POINT_COUNT) {
        indices[row * capacity + 1] = row + 1;
        counts[row] = 2;
      }
    }
    const centers = builder.upload('positions', 'float32x2', positions);
    const normals = builder.allocate('oriented-normals', 'float32x3', POINT_COUNT);
    const componentRows = builder.allocate('component-rows', 'uint32', POINT_COUNT);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPointCloudNormalOrientation({
        normals: builder.upload('input-normals', 'float32x3', axes).view,
        neighbors: {
          indices: builder.upload('neighbor-indices', 'uint32', indices).view,
          counts: builder.upload('neighbor-counts', 'uint32', counts).view,
          capacity
        },
        maximumIterations: values['maximumIterations'],
        output: {
          normals: normals.view,
          validity: builder.allocate('validity', 'uint32', POINT_COUNT).view,
          componentRows: componentRows.view,
          status: {
            complete: statusView('complete'),
            converged: statusView('converged'),
            iterationCount: iterationCount.view,
            iterationLimitReached: statusView('iteration-limit-reached'),
            candidateOverflow: statusView('candidate-overflow'),
            inputIncomplete: statusView('input-incomplete')
          }
        }
      })
    );
    const segments = builder.allocate('normal-segments', 'float32x4', POINT_COUNT);
    const tips = builder.allocate('normal-tips', 'float32x2', POINT_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'draw-oriented-normals',
          operation: 'PointCloudNormalOrientationDisplay',
          invocationCount: POINT_COUNT,
          bindings: [
            {name: 'centers', view: centers.view, type: 'f32', access: 'read'},
            {name: 'normals', view: normals.view, type: 'f32', access: 'read'},
            {name: 'segments', view: segments.view, type: 'f32', access: 'read_write'},
            {name: 'tips', view: tips.view, type: 'f32', access: 'read_write'}
          ],
          body: /* wgsl */ `
let point = centersOffset + index * 2u;
let axis = normalsOffset + index * 3u;
let segment = segmentsOffset + index * 4u;
let tip = tipsOffset + index * 2u;
let start = vec2f(centers[point], centers[point + 1u]);
let end = start + 0.16 * vec2f(normals[axis], normals[axis + 1u]);
segments[segment] = start.x;
segments[segment + 1u] = start.y;
segments[segment + 2u] = end.x;
segments[segment + 3u] = end.y;
tips[tip] = end.x;
tips[tip + 1u] = end.y;`
        })
      ]
    });
    return {outputs: {centers, segments, tips, componentRows, iterationCount}};
  },
  rebuildOn: ['capacity', 'maximumIterations'],
  interaction: {
    kind: 'probe',
    hint: 'probe a normal',
    rest: [0.47, 0.35],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.focus.row);
      inputs.focus.row = row;
      const roots = peek(outputs.componentRows);
      const round = peek(outputs.iterationCount)?.[0];
      const tips = peek(outputs.tips);
      const from = [inputs.positions[row * 2], inputs.positions[row * 2 + 1]] as const;
      return {
        glyphs: tips
          ? [{shape: 'arrow', from, to: [tips[row * 2], tips[row * 2 + 1]]}]
          : [{shape: 'dot', at: from}],
        readout:
          roots && round !== undefined
            ? `Row ${row} · root ${roots[row]} · ${round} rounds`
            : 'Reading oriented normals'
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.centers, radius: 4},
    {layer: 'lines', segments: outputs.segments, radius: 3.25},
    {layer: 'dots', positions: outputs.tips, values: outputs.componentRows, radius: 7.5}
  ]
});
