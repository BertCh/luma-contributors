// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatCollisionQuery,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  getGPUSplatCollisionQueryParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-collision-query.parameters';

const ROWS = 28;
const POSE_RADIUS = 0.045;
const CLUSTERS = [
  [0.24, 0.64],
  [0.51, 0.33],
  [0.78, 0.64]
] as const;
const SPLATS = [
  [-0.04, 0.04, 0.01, 0.051, 0.022, 0.6],
  [0.04, 0.01, -0.02, 0.049, 0.026, -0.75],
  [0.006, -0.045, 0.035, 0.04, 0.024, 0.22]
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Color shows the capped contact count at each sphere centre. Dots mark splat centres.',
  createInputs({world}) {
    const columns = Math.max(12, Math.min(64, Math.round(ROWS * world.width)));
    const bounds = [0, 0, world.width, 1] as const;
    const centers: number[] = [];
    const positions: number[] = [];
    const scales: number[] = [];
    const rotations: number[] = [];
    for (const [clusterX, clusterY] of CLUSTERS) {
      for (const [offsetX, offsetY, height, major, minor, angle] of SPLATS) {
        const x = (clusterX + offsetX) * world.width;
        const y = clusterY + offsetY;
        centers.push(x, y);
        positions.push(x, y, height);
        scales.push(major, minor, 0.028);
        rotations.push(Math.cos(angle / 2), 0, 0, Math.sin(angle / 2));
      }
    }
    const poseCount = columns * ROWS;
    const posePositions = new Float32Array(3 * poseCount);
    const poseRotations = new Float32Array(4 * poseCount);
    for (let pose = 0; pose < poseCount; pose++) {
      const [x, y] = getRasterCellCenter(
        columns,
        ROWS,
        bounds,
        pose % columns,
        Math.floor(pose / columns)
      );
      posePositions.set([x, y, 0], 3 * pose);
      poseRotations[4 * pose] = 1;
    }
    return {
      columns,
      bounds,
      centers: Float32Array.from(centers),
      positions: Float32Array.from(positions),
      scales: Float32Array.from(scales),
      rotations: Float32Array.from(rotations),
      opacities: new Float32Array(positions.length / 3).fill(1),
      posePositions,
      poseRadii: new Float32Array(3 * poseCount).fill(POSE_RADIUS),
      poseRotations
    };
  },
  build(builder, inputs) {
    const poseCount = inputs.posePositions.length / 3;
    const knobValues = builder.allocate(
      'parameters',
      'float32',
      GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH
    );
    const centers = builder.upload('centers', 'float32x2', inputs.centers);
    const collisionCount = builder.allocate('collision-count', 'uint32', poseCount);
    const nearestMargin = builder.allocate('nearest-margin', 'float32', poseCount);
    const validity = builder.allocate('validity', 'uint32', poseCount);
    const status = allocateSplatStatus(builder, 'collision', [
      'invalidCount',
      'unresolvedCount',
      'overflow'
    ]);
    builder.graph.add(
      new GPUSplatCollisionQuery({
        search: 'exhaustive',
        scene: {
          positions: builder.upload('splat-positions', 'float32x3', inputs.positions).view,
          scales: builder.upload('splat-scales', 'float32x3', inputs.scales).view,
          rotations: builder.upload('splat-rotations', 'float32x4', inputs.rotations).view,
          opacities: builder.upload('splat-opacities', 'float32', inputs.opacities).view
        },
        queries: {
          positions: builder.upload('pose-positions', 'float32x3', inputs.posePositions).view,
          radii: builder.upload('pose-radii', 'float32x3', inputs.poseRadii).view,
          rotations: builder.upload('pose-rotations', 'float32x4', inputs.poseRotations).view
        },
        parameters: knobValues.view,
        output: {
          collides: builder.allocate('collides', 'uint32', poseCount).view,
          collisionCount: collisionCount.view,
          nearestMargin: nearestMargin.view,
          validity: validity.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {centers, collisionCount, nearestMargin, validity},
      update: ({sigmaLevel, maximumCollisionCount}) =>
        knobValues.write(
          getGPUSplatCollisionQueryParameterValues({sigmaLevel, maximumCollisionCount})
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a pose',
    rest: [0.24, 0.36],
    resolve(pointer, {inputs: {bounds, columns}, outputs, peek}) {
      const {column, row, index} = getRasterCell(columns, ROWS, bounds, pointer.x, pointer.y);
      const count = peek(outputs.collisionCount)?.[index];
      const margin = peek(outputs.nearestMargin)?.[index];
      const valid = peek(outputs.validity)?.[index];
      return {
        glyphs: [
          {
            shape: 'ring',
            at: getRasterCellCenter(columns, ROWS, bounds, column, row),
            radius: POSE_RADIUS
          }
        ],
        readout:
          valid === 0
            ? 'Unresolved pose'
            : valid && count !== undefined && margin !== undefined
              ? `${count} contacts · margin ${margin.toFixed(3)}`
              : 'Reading contact count and margin…'
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {layer: 'dots', context: true, positions: outputs.centers, radius: 3.5},
    {
      layer: 'raster',
      values: outputs.collisionCount,
      columns: inputs.columns,
      rows: ROWS,
      ramp: 'sequential',
      range: [0, 3],
      fade: true,
      alpha: 0.78
    }
  ]
});
