// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {
  GPUDirtyRegionInvalidation,
  GPU_DIRTY_REGION_TILE_SIZE,
  getGPUDirtyRegionInvalidationParameterValues
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './dirty-region-invalidation.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 96;
const ROWS = 64;
const TILE_SIZE = GPU_DIRTY_REGION_TILE_SIZE;
const TILE_COUNT = Math.ceil(COLUMNS / TILE_SIZE) * Math.ceil(ROWS / TILE_SIZE);
const REST_COLUMN = Math.floor(COLUMNS / 2);
const REST_ROW = Math.floor(ROWS / 2);
const BRUSH_RADIUS = 4;

function getEditBounds(cell: number) {
  const column = cell % COLUMNS;
  const row = Math.floor(cell / COLUMNS);
  return [
    Math.max(0, column - BRUSH_RADIUS),
    Math.max(0, row - BRUSH_RADIUS),
    Math.min(COLUMNS, column + BRUSH_RADIUS + 1),
    Math.min(ROWS, row + BRUSH_RADIUS + 1)
  ] as const;
}

// Adapted from the dirty-region GPU parity fixture, without its dispatch instrumentation.
const CLAMPED_ADDRESS_WGSL = /* wgsl */ `
fn clampedAddress(column: i32, row: i32) -> u32 {
  return u32(clamp(row, 0, i32(RASTER_HEIGHT) - 1)) * RASTER_WIDTH +
    u32(clamp(column, 0, i32(RASTER_WIDTH) - 1));
}`;

function getFocalMeanWGSL(radius: number) {
  return /* wgsl */ `${CLAMPED_ADDRESS_WGSL}
const FOCAL_RADIUS = ${radius}i;
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  var sum = 0.0;
  for (var rowOffset = -FOCAL_RADIUS; rowOffset <= FOCAL_RADIUS; rowOffset++) {
    for (var columnOffset = -FOCAL_RADIUS; columnOffset <= FOCAL_RADIUS; columnOffset++) {
      let address = clampedAddress(i32(column) + columnOffset, i32(row) + rowOffset);
      sum += sourceValues[sourceValuesOffset + address];
    }
  }
  let diameter = 2 * FOCAL_RADIUS + 1;
  meanValues[meanValuesOffset + cellIndex] = sum / f32(diameter * diameter);
}`;
}

const SLOPE_WGSL = /* wgsl */ `${CLAMPED_ADDRESS_WGSL}
fn meanAt(column: i32, row: i32) -> f32 {
  return meanValues[meanValuesOffset + clampedAddress(column, row)];
}

fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let centerColumn = i32(column);
  let centerRow = i32(row);
  let northwest = meanAt(centerColumn - 1, centerRow - 1);
  let northeast = meanAt(centerColumn + 1, centerRow - 1);
  let southwest = meanAt(centerColumn - 1, centerRow + 1);
  let southeast = meanAt(centerColumn + 1, centerRow + 1);
  let west = meanAt(centerColumn - 1, centerRow);
  let east = meanAt(centerColumn + 1, centerRow);
  let north = meanAt(centerColumn, centerRow - 1);
  let south = meanAt(centerColumn, centerRow + 1);
  let eastDifference = (northeast + 2.0 * east + southeast) - (northwest + 2.0 * west + southwest);
  let southDifference = (southwest + 2.0 * south + southeast) - (northwest + 2.0 * north + northeast);
  slopeValues[slopeValuesOffset + cellIndex] = length(vec2<f32>(eastDifference, southDifference)) / 8.0;
}`;

const THRESHOLD_WGSL = /* wgsl */ `
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let slope = slopeValues[slopeValuesOffset + cellIndex];
  selection[selectionOffset + cellIndex] = select(0u, 1u, slope > threshold[thresholdOffset]);
}`;

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius'],
  caption: 'Move a raised patch on synthetic terrain. Orange marks slope above the threshold.',
  createInputs: ({world}) => {
    const bounds = [0, 0, world.width, world.height] as const;
    const cellCount = COLUMNS * ROWS;
    const centers = new Float32Array(2 * cellCount);
    const terrain = Float32Array.from({length: cellCount}, (_, cell) => {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), 2 * cell);
      return (
        3 * Math.sin(column * 0.1 + Math.sin(row * 0.12)) +
        2 * Math.cos(row * 0.15 + column * 0.05) +
        Math.sin((column - row) * 0.21)
      );
    });
    return {
      terrain,
      bounds,
      centers: createPointIndex(centers),
      cell: REST_ROW * COLUMNS + REST_COLUMN
    };
  },
  build(builder, inputs, values) {
    const cellCount = inputs.terrain.length;
    const elevation = builder.allocate('elevation', 'float32', cellCount);
    const mean = builder.allocate('mean', 'float32', cellCount);
    const slope = builder.allocate('slope', 'float32', cellCount);
    const selection = builder.allocate('selection', 'uint32', cellCount);
    const threshold = builder.allocate('threshold', 'float32', 1);
    const editParameters = builder.allocate('edit-parameters', 'uint32', 5);
    const planning = ['mean', 'slope', 'threshold'].map(stage => ({
      pixelBounds: builder.allocate(`${stage}-bounds`, 'uint32', 4).view,
      tileMask: builder.allocate(`${stage}-tiles`, 'uint32', TILE_COUNT).view,
      count: builder.allocate(`${stage}-tile-count`, 'uint32', 1)
    }));
    const radius = Math.round(values.radius);
    builder.graph.add(
      new GPUDirtyRegionInvalidation({
        width: COLUMNS,
        height: ROWS,
        parameters: editParameters.view,
        stages: [
          {
            radius,
            source: getFocalMeanWGSL(radius),
            bindings: [
              {name: 'sourceValues', view: elevation.view, kind: 'raster', access: 'read'},
              {name: 'meanValues', view: mean.view, kind: 'raster', access: 'read_write'}
            ]
          },
          {
            radius: 1,
            source: SLOPE_WGSL,
            bindings: [
              {name: 'meanValues', view: mean.view, kind: 'raster', access: 'read'},
              {name: 'slopeValues', view: slope.view, kind: 'raster', access: 'read_write'}
            ]
          },
          {
            radius: 0,
            source: THRESHOLD_WGSL,
            bindings: [
              {name: 'slopeValues', view: slope.view, kind: 'raster', access: 'read'},
              {name: 'threshold', view: threshold.view, kind: 'auxiliary', access: 'read'},
              {name: 'selection', view: selection.view, kind: 'raster', access: 'read_write'}
            ]
          }
        ],
        output: {
          stages: planning.map(({pixelBounds, tileMask, count}) => ({
            pixelBounds,
            tileMask,
            status: {count: count.view}
          })),
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    const editedTerrain = inputs.terrain.slice();
    let previousCell = -1;
    let previousThreshold: number | undefined;
    return {
      outputs: {elevation, selection, tileCount: planning[2].count},
      update(current) {
        const patch = getEditBounds(inputs.cell);
        const moved = inputs.cell !== previousCell;
        const thresholdChanged = current.threshold !== previousThreshold;
        if (moved) {
          editedTerrain.set(inputs.terrain);
          for (let row = patch[1]; row < patch[3]; row++) {
            for (let column = patch[0]; column < patch[2]; column++) {
              editedTerrain[row * COLUMNS + column] += 5;
            }
          }
          elevation.write(editedTerrain);
        }
        if (thresholdChanged) threshold.write(Float32Array.of(current.threshold));

        let bounds = [0, 0, 0, 0] as [number, number, number, number];
        let firstStage = 0;
        if (previousCell < 0 || thresholdChanged) {
          bounds = [0, 0, COLUMNS, ROWS];
          // A threshold-only change can reuse both upstream caches.
          if (!moved) firstStage = 2;
        } else if (moved) {
          // The former patch returns to its original elevation when the pointer moves.
          const previous = getEditBounds(previousCell);
          bounds = [
            Math.min(previous[0], patch[0]),
            Math.min(previous[1], patch[1]),
            Math.max(previous[2], patch[2]),
            Math.max(previous[3], patch[3])
          ];
        }
        editParameters.write(getGPUDirtyRegionInvalidationParameterValues(bounds, firstStage));
        previousCell = inputs.cell;
        previousThreshold = current.threshold;
      }
    };
  },
  interaction: {
    kind: 'window',
    hint: 'move the patch',
    rest: [(REST_COLUMN + 0.5) / COLUMNS, (REST_ROW + 0.5) / ROWS],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const cell = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.cell);
      const rerun = cell !== inputs.cell;
      inputs.cell = cell;
      const [left, top, right, bottom] = getEditBounds(cell);
      const count = peek(outputs.tileCount)?.[0];
      return {
        rerun,
        glyphs: [
          {
            shape: 'box',
            minimum: [(left / COLUMNS) * world.width, (1 - bottom / ROWS) * world.height],
            maximum: [(right / COLUMNS) * world.width, (1 - top / ROWS) * world.height]
          }
        ],
        readout:
          count === undefined || rerun
            ? `Patch at ${cell % COLUMNS}, ${Math.floor(cell / COLUMNS)}`
            : `Threshold tiles ${count}/${TILE_COUNT}`
      };
    }
  },
  draw: ({outputs}) => [
    drawRaster({columns: COLUMNS, rows: ROWS}, outputs.elevation, {
      context: true,
      range: [-6, 11],
      smoothing: true
    }),
    drawRaster({columns: COLUMNS, rows: ROWS}, outputs.selection, {
      range: [0, 1],
      categories: [
        [0, 0, 0, 0],
        [0.98, 0.36, 0.08, 0.8]
      ]
    })
  ]
});
