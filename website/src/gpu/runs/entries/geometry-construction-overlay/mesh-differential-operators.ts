// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMeshDifferentialParameterValues,
  getMeshDifferentialEntryCapacity,
  GPUMeshDifferentialOperators,
  MESH_DIFFERENTIAL_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './mesh-differential-operators.parameters';

const GRID_SIDE = 13;
const GRID_INTERVALS = GRID_SIDE - 1;
const VERTEX_COUNT = GRID_SIDE ** 2;
const TRIANGLE_COUNT = 2 * GRID_INTERVALS ** 2;
const SOURCE_COLUMN = 2;
const SOURCE_ROW = GRID_INTERVALS / 2;
const FRAME_LEFT = 0.1;
const FRAME_WIDTH = 0.8;
const FRAME_BOTTOM = 0.14;
const FRAME_HEIGHT = 0.66;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption: 'Colors show estimated distance along a synthetic folded mesh from the selected vertex.',
  createInputs({world}) {
    const positions = new Float32Array(VERTEX_COUNT * 3);
    const projected = new Float32Array(VERTEX_COUNT * 2);
    const triangles = new Uint32Array(TRIANGLE_COUNT * 3);
    const owners = new Uint32Array(TRIANGLE_COUNT);
    for (let row = 0; row < GRID_SIDE; row++) {
      for (let column = 0; column < GRID_SIDE; column++) {
        const vertex = row * GRID_SIDE + column;
        const height = 4.5 * Math.max(0, 1 - Math.abs(column - GRID_INTERVALS / 2) / 3);
        positions.set([column, row, height], vertex * 3);
        projected.set(
          [
            world.width * (FRAME_LEFT + (FRAME_WIDTH * column) / GRID_INTERVALS),
            FRAME_BOTTOM + (FRAME_HEIGHT * row) / GRID_INTERVALS + 0.025 * height
          ],
          vertex * 2
        );
        if (row === GRID_INTERVALS || column === GRID_INTERVALS) continue;
        const firstTriangle = 2 * (row * GRID_INTERVALS + column);
        const east = vertex + 1;
        const north = vertex + GRID_SIDE;
        const northeast = north + 1;
        const corners =
          (row + column) % 2 === 0
            ? [vertex, east, northeast, vertex, northeast, north]
            : [vertex, east, north, east, northeast, north];
        triangles.set(corners, firstTriangle * 3);
        owners.set([corners[1], corners[5]], firstTriangle);
      }
    }
    return {
      positions,
      projected,
      triangles,
      owners,
      pointIndex: createPointIndex(projected),
      sourceVertex: SOURCE_ROW * GRID_SIDE + SOURCE_COLUMN
    };
  },
  build(builder, inputs, {maximumIterations}) {
    const positions = builder.upload('mesh-positions', 'float32x3', inputs.positions);
    const triangles = builder.upload('mesh-triangles', 'uint32x3', inputs.triangles);
    const projected = builder.upload('projected-positions', 'float32x2', inputs.projected);
    const owners = builder.upload('display-owners', 'uint32', inputs.owners);
    const settings = builder.allocate(
      'heat-parameters',
      'float32',
      MESH_DIFFERENTIAL_PARAMETER_LENGTH
    );
    const distance = builder.allocate('distance', 'float32', VERTEX_COUNT);
    const limitReached = builder.allocate('heat-iteration-limit-reached', 'uint32', 1);
    const complete = builder.allocate('heat-complete', 'uint32', 1);
    const capacity = getMeshDifferentialEntryCapacity(VERTEX_COUNT, TRIANGLE_COUNT);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUMeshDifferentialOperators({
        positions: positions.view,
        triangles: triangles.view,
        geodesic: {parameters: settings.view, maximumIterations},
        output: {
          laplacian: {
            rowOffsets: builder.allocate('row-offsets', 'uint32', VERTEX_COUNT + 1).view,
            columnIndices: builder.allocate('column-indices', 'uint32', capacity).view,
            values: builder.allocate('stiffness', 'float32', capacity).view
          },
          mass: builder.allocate('mass', 'float32', VERTEX_COUNT).view,
          status: {
            code: status('mesh-code'),
            complete: status('mesh-complete'),
            invalidCount: status('mesh-invalid-count')
          },
          geodesic: {
            distance: distance.view,
            validity: builder.allocate('heat-validity', 'uint32', VERTEX_COUNT).view,
            status: {
              code: status('heat-code'),
              complete: complete.view,
              converged: status('heat-converged'),
              iterationLimitReached: limitReached.view,
              approximation: status('heat-approximation')
            }
          }
        }
      })
    );
    return {
      outputs: {projected, triangles, owners, distance, limitReached, complete},
      update({timeStep}) {
        settings.write(
          getGPUMeshDifferentialParameterValues({sourceVertex: inputs.sourceVertex, timeStep})
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the source',
    rest: [
      FRAME_LEFT + (FRAME_WIDTH * SOURCE_COLUMN) / GRID_INTERVALS,
      1 - (FRAME_BOTTOM + (FRAME_HEIGHT * SOURCE_ROW) / GRID_INTERVALS)
    ],
    resolve(pointer, {inputs, outputs, peek}) {
      const sourceVertex = chooseSticky(
        inputs.pointIndex,
        pointer.x,
        pointer.y,
        inputs.sourceVertex
      );
      const rerun = sourceVertex !== inputs.sourceVertex;
      inputs.sourceVertex = sourceVertex;
      const limitReached = peek(outputs.limitReached)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const status = limitReached ? ' · budget reached' : ' · incomplete';
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: [inputs.projected[2 * sourceVertex], inputs.projected[2 * sourceVertex + 1]]
          }
        ],
        readout: `sourceVertex ${sourceVertex}${!rerun && complete === 0 ? status : ''}`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.projected,
      triangles: outputs.triangles,
      count: TRIANGLE_COUNT,
      alpha: 0.45
    },
    {
      layer: 'polygons',
      positions: outputs.projected,
      indices: outputs.triangles,
      owners: outputs.owners,
      values: outputs.distance,
      triangleCount: TRIANGLE_COUNT,
      range: [0, 18],
      alpha: 0.82
    }
  ]
});
