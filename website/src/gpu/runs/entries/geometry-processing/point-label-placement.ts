// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointLabelPlacementParameterValues,
  GPUPointLabelPlacement,
  GPU_POINT_LABEL_NOT_PLACED,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  GPU_POINT_LABEL_POSITIONS
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {addBoxSegments, addKernel} from './shared/shape-segments';
import {parameters} from './point-label-placement.parameters';

const REST = [0.5, 0.5] as const;
const CELL_SIZE = 0.25;
const ANCHORS_PER_CLUSTER = 5;
const CLUSTER_CENTERS = [
  [0.22, 0.32],
  [0.5, 0.32],
  [0.78, 0.32],
  [0.22, 0.68],
  [0.5, 0.68],
  [0.78, 0.68]
];
const POSITION_COUNTS = [1, 4, GPU_POINT_LABEL_POSITIONS.length];

// Binary fractions keep these synthetic footprints representable in float32.
const snap = (value: number) => Math.round(value * 1024) / 1024;

export default defineOperationRun({
  parameters,
  rebuildOn: ['candidatePositions'],
  buildCache: 3,
  caption: 'An obstacle redirects the placement of boxes around clustered points.',
  createInputs({world, random}) {
    const labelCount = CLUSTER_CENTERS.length * ANCHORS_PER_CLUSTER;
    const anchors = new Float32Array(2 * labelCount);
    const sizes = new Float32Array(2 * labelCount);
    const priorities = new Float32Array(labelCount);
    for (const [cluster, [centerX, centerY]] of CLUSTER_CENTERS.entries()) {
      for (let offset = 0; offset < ANCHORS_PER_CLUSTER; offset++) {
        const row = cluster * ANCHORS_PER_CLUSTER + offset;
        anchors[2 * row] = snap(centerX * world.width + (random() - 0.5) * 0.055);
        anchors[2 * row + 1] = snap(centerY + (random() - 0.5) * 0.055);
        sizes[2 * row] = snap(Math.min(0.18, (0.075 + 0.04 * random()) * world.width));
        sizes[2 * row + 1] = snap(0.042 + 0.026 * random());
        priorities[row] = ANCHORS_PER_CLUSTER - offset;
      }
    }
    return {
      labelCount,
      anchors,
      sizes,
      priorities,
      obstacleCenter: [snap(REST[0] * world.width), snap(1 - REST[1])],
      obstacleHalfWidth: snap(Math.min(0.09, world.width * 0.07)),
      obstacleHalfHeight: 5 / 64
    };
  },
  build(builder, inputs, values) {
    const anchors = builder.upload('anchors', 'float32x2', inputs.anchors);
    const obstacle = builder.allocate('obstacle', 'float32x4', 1);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH
    );
    const boxes = builder.allocate('boxes', 'float32x4', inputs.labelCount);
    const choices = builder.allocate('chosen-positions', 'uint32', inputs.labelCount);
    const count = builder.allocate('count', 'uint32', 1);
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPointLabelPlacement({
        coordinateUnits: 'map',
        anchors: anchors.view,
        labelSizes: builder.upload('sizes', 'float32x2', inputs.sizes).view,
        priorities: builder.upload('priorities', 'float32', inputs.priorities).view,
        obstacleBoxes: obstacle.view,
        gridSize: 16,
        maximumIterations: 8,
        candidatePositions: GPU_POINT_LABEL_POSITIONS.slice(
          0,
          POSITION_COUNTS[values.candidatePositions]
        ),
        parameters: controls.view,
        output: {
          chosenPositions: choices.view,
          boxes: boxes.view,
          status: {
            count: count.view,
            unplacedCount: statusView('unplaced-count'),
            unresolvedCount: statusView('unresolved-count'),
            invalidCount: statusView('invalid-count'),
            validity: statusView('validity'),
            candidateOverflow: statusView('candidate-overflow'),
            iterationCount: statusView('iteration-count'),
            converged: statusView('converged'),
            iterationLimitReached: statusView('iteration-limit-reached'),
            complete: statusView('complete')
          }
        }
      })
    );
    const displayBoxes = builder.allocate('display-boxes', 'float32x4', inputs.labelCount);
    addKernel(builder, {
      id: 'mask-unplaced-boxes',
      invocationCount: inputs.labelCount * 4,
      bindings: [
        {name: 'choices', buffer: choices, access: 'read'},
        {name: 'boxes', buffer: boxes, access: 'read'},
        {name: 'displayBoxes', buffer: displayBoxes, access: 'read_write'}
      ],
      body: `let placed = choices[choicesOffset + index / 4u] != ${GPU_POINT_LABEL_NOT_PLACED}u;
  displayBoxes[displayBoxesOffset + index] = select(1.0e6, boxes[boxesOffset + index], placed);`
    });
    return {
      outputs: {anchors, segments: addBoxSegments(builder, 'labels', displayBoxes), count},
      update(current) {
        const [centerX, centerY] = inputs.obstacleCenter;
        const {obstacleHalfWidth, obstacleHalfHeight} = inputs;
        obstacle.write(
          Float32Array.of(
            centerX - obstacleHalfWidth,
            centerY - obstacleHalfHeight,
            centerX + obstacleHalfWidth,
            centerY + obstacleHalfHeight
          )
        );
        controls.write(
          getGPUPointLabelPlacementParameterValues({cellSize: CELL_SIZE, gap: current.gap})
        );
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move the obstacle',
    rest: REST,
    resolve(pointer, {inputs, outputs, peek}) {
      const centerX = snap(pointer.x);
      const centerY = snap(pointer.y);
      const {obstacleCenter, obstacleHalfWidth, obstacleHalfHeight} = inputs;
      const changed = centerX !== obstacleCenter[0] || centerY !== obstacleCenter[1];
      obstacleCenter[0] = centerX;
      obstacleCenter[1] = centerY;
      const placed = peek(outputs.count)?.[0];
      return {
        rerun: changed,
        glyphs: [
          {
            shape: 'box',
            minimum: [centerX - obstacleHalfWidth, centerY - obstacleHalfHeight],
            maximum: [centerX + obstacleHalfWidth, centerY + obstacleHalfHeight],
            dashed: true
          }
        ],
        readout: `${placed ?? '…'}/${inputs.labelCount} labels placed`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.anchors, radius: 2.4},
    {layer: 'lines', segments: outputs.segments, radius: 1.5, color: [...theme.categories[1], 1]}
  ]
});
