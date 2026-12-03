// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointMinimumSpanningForestParameterValues,
  GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH,
  GPUPointMinimumSpanningForest
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {findParameter, snapToParameter} from '../../interaction';
import {addKernelPass} from '../geometry-construction-overlay/shared/kernel';
import {parameters} from './point-minimum-spanning-forest.parameters';

// Two separated chains, as in the headless forest fixture, spaced in two dimensions.
const POINTS = [
  [-0.53, -0.17],
  [-0.56, -0.02],
  [-0.48, 0.1],
  [-0.35, 0.14],
  [-0.32, -0.09],
  [-0.27, 0.04],
  [0.26, -0.12],
  [0.29, 0.05],
  [0.38, 0.17],
  [0.53, 0.14],
  [0.6, 0.01],
  [0.5, -0.13]
];
const THRESHOLD = findParameter(parameters, 'distanceThreshold');
const ANCHOR_ROW = 2;
const REACH_SCALE = 0.5;

export default defineOperationRun({
  parameters,
  rebuildOn: ['neighborCount'],
  caption: 'Lines show the minimum spanning forest. Point colors show clusters at the cutoff.',
  createInputs({world}) {
    const scale = Math.min(1, world.width / 1.4);
    const positions = Float32Array.from(
      POINTS.flatMap(([x, y]) => [world.width / 2 + x * scale, 0.5 + y * scale])
    );
    const anchor: [number, number] = [positions[ANCHOR_ROW * 2], positions[ANCHOR_ROW * 2 + 1]];
    return {positions, anchor};
  },
  build(builder, inputs, values) {
    const points = builder.upload('points', 'float32x2', inputs.positions);
    const capacity = points.length - 1;
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH
    );
    const endpoints = builder.allocate('endpoints', 'uint32x2', capacity);
    const clusterLabels = builder.allocate('cluster-labels', 'uint32', points.length);
    const count = builder.allocate('count', 'uint32', 1);
    const componentCount = builder.allocate('component-count', 'uint32', 1);
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPointMinimumSpanningForest({
        input: {kind: 'points', positions: points.view, neighborCount: values.neighborCount},
        parameters: parameterBuffer.view,
        output: {
          ids: builder.allocate('ids', 'uint32', capacity).view,
          endpoints: endpoints.view,
          weights: builder.allocate('weights', 'float32', capacity).view,
          persistencePairs: builder.allocate('persistence-pairs', 'float32x2', capacity).view,
          clusterLabels: clusterLabels.view,
          status: {
            count: count.view,
            requiredCount: statusView('required-count'),
            overflow: statusView('overflow'),
            candidateOverflow: statusView('candidate-overflow'),
            componentCount: componentCount.view,
            invalidCount: statusView('invalid-count'),
            iterationCount: statusView('iteration-count'),
            converged: statusView('converged'),
            iterationLimitReached: statusView('iteration-limit-reached'),
            approximation: statusView('approximation'),
            complete: statusView('complete')
          }
        }
      })
    );
    const segments = builder.allocate('segments', 'float32x4', capacity);
    addKernelPass(builder, {
      id: 'draw-forest-edges',
      invocationCount: capacity,
      bindings: [
        {name: 'points', buffer: points, access: 'read'},
        {name: 'endpoints', buffer: endpoints, access: 'read'},
        {name: 'edgeCount', buffer: count, access: 'read'},
        {name: 'segments', buffer: segments, access: 'read_write'}
      ],
      body: /* wgsl */ `
  if (index < edgeCount[edgeCountOffset]) {
    let endpointsRow = endpoints[endpointsOffset + index];
    segments[segmentsOffset + index] = vec4f(
      points[pointsOffset + endpointsRow.x], points[pointsOffset + endpointsRow.y]
    );
  }`
    });
    return {
      outputs: {points, clusterLabels, segments, count, componentCount},
      update: current =>
        parameterBuffer.write(
          getGPUPointMinimumSpanningForestParameterValues({
            distanceThreshold: current.distanceThreshold
          })
        )
    };
  },
  interaction: {
    kind: 'reach',
    hint: 'set cluster cutoff',
    rest: ({inputs: {anchor}, toUnit}) =>
      toUnit([anchor[0] + THRESHOLD.default / REACH_SCALE, anchor[1]]),
    resolve(pointer, {inputs: {anchor}, outputs, peek}) {
      const distanceThreshold = snapToParameter(
        THRESHOLD,
        Math.hypot(pointer.x - anchor[0], pointer.y - anchor[1]) * REACH_SCALE
      );
      const componentCount = peek(outputs.componentCount)?.[0];
      return {
        values: {distanceThreshold},
        glyphs: [{shape: 'ring', at: anchor, radius: distanceThreshold}],
        readout: `distanceThreshold ${distanceThreshold.toFixed(2)}${componentCount === undefined ? '' : ` · trees ${componentCount}`}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.points, radius: 4},
    {layer: 'lines', segments: outputs.segments, count: outputs.count, radius: 1.5, alpha: 0.65},
    {layer: 'dots', positions: outputs.points, values: outputs.clusterLabels, radius: 5}
  ]
});
