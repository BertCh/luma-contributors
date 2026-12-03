// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeA5PointToCellOnCPU,
  GPUA5CellAggregation
} from '@luma-contributors/analysis/geospatial-analysis';
import {GPUCellGeometry} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {addIntegerToFloat} from '../dataframe-pointcloud-records/_lib/convert';
import {parameters} from './a5-cell-aggregation.parameters';
import {createCellFanMesh} from './support/cells';
import {getWindowCenter} from './support/pointer';

const WINDOW = [140, 36, 144, 39] as const;
const MASK_RADIUS = 0.8;
const VERTICES_PER_CELL = 5;

export default defineOperationRun({
  parameters,
  geographicWindow: WINDOW,
  caption: 'Synthetic points indexed on the CPU and counted per A5 cell on the GPU.',
  createInputs: ({random}) => {
    const columns = 32;
    const rows = 24;
    const positions = new Float32Array(columns * rows * 2);
    const [west, south, east, north] = WINDOW;
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const offset = 2 * (row * columns + column);
        positions[offset] = west + ((column + random()) / columns) * (east - west);
        positions[offset + 1] = south + ((row + random()) / rows) * (north - south);
      }
    }
    return {positions, center: getWindowCenter(WINDOW)};
  },
  build(builder, inputs, {resolution, cellCapacity}) {
    const {cells: keyWords, validity} = computeA5PointToCellOnCPU(inputs.positions, {resolution});
    const selection = new Uint32Array(validity.length);
    const mask = builder.allocate('mask', 'uint32', selection.length);
    const keys = builder.upload('keys', 'uint32x2', keyWords);
    const cells = builder.allocate('cells', 'uint32x2', cellCapacity);
    const rowCount = builder.allocate('row-count', 'uint32', cellCapacity);
    const status = {
      count: builder.allocate('count', 'uint32', 1),
      requiredCount: builder.allocate('required-count', 'uint32', 1),
      overflow: builder.allocate('overflow', 'uint32', 1),
      invalidCount: builder.allocate('invalid-count', 'uint32', 1),
      complete: builder.allocate('complete', 'uint32', 1)
    };
    builder.graph.add(
      new GPUA5CellAggregation({
        resolution,
        cellCapacity,
        cells: keys.view,
        mask: mask.view,
        output: {
          cells: cells.view,
          rowCount: rowCount.view,
          status: {
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            invalidCount: status.invalidCount.view,
            complete: status.complete.view
          }
        }
      })
    );
    const boundaries = builder.allocate(
      'boundaries',
      'float32x2',
      cellCapacity * VERTICES_PER_CELL
    );
    builder.graph.add(
      new GPUCellGeometry({family: 'a5', cells: cells.view, output: {boundaries: boundaries.view}})
    );
    const mesh = createCellFanMesh(cellCapacity, VERTICES_PER_CELL, VERTICES_PER_CELL);
    return {
      outputs: {
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        boundaries,
        indices: builder.upload('indices', 'uint32', mesh.indices),
        owners: builder.upload('owners', 'uint32', mesh.owners),
        rowCount: addIntegerToFloat(builder, 'display-row-count', rowCount),
        count: status.count,
        requiredCount: status.requiredCount,
        triangleCount: mesh.triangleCount
      },
      update() {
        const [longitude, latitude] = inputs.center;
        for (let row = 0; row < selection.length; row++) {
          const east = inputs.positions[2 * row] - longitude;
          const north = inputs.positions[2 * row + 1] - latitude;
          selection[row] = east * east + north * north <= MASK_RADIUS ** 2 ? validity[row] : 0;
        }
        mask.write(selection);
      }
    };
  },
  rebuildOn: ['resolution', 'cellCapacity'],
  interaction: {
    kind: 'window',
    hint: 'move selection',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const rerun = inputs.center[0] !== pointer.x || inputs.center[1] !== pointer.y;
      inputs.center = [pointer.x, pointer.y];
      const count = peek(outputs.count)?.[0];
      const requiredCount = peek(outputs.requiredCount)?.[0];
      return {
        rerun,
        glyphs: [{shape: 'ring', at: inputs.center, radius: MASK_RADIUS}],
        readout:
          count === undefined || requiredCount === undefined
            ? 'Counting cells…'
            : `${count} of ${requiredCount} cells retained`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.positions, radius: 1.4},
    {
      layer: 'polygons',
      positions: outputs.boundaries,
      indices: outputs.indices,
      owners: outputs.owners,
      values: outputs.rowCount,
      triangleCount: outputs.triangleCount,
      ramp: 'sequential',
      range: [0, 6]
    }
  ]
});
