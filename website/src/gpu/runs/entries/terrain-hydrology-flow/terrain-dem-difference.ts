// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainDEMDifferenceParameterValues,
  GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH,
  GPUTerrainDEMDifference
} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './terrain-dem-difference.parameters';

const COLUMNS = 28;
const ROWS = 20;
const CELL_COUNT = COLUMNS * ROWS;
const FOOTPRINT_HEIGHT = 11.5;
const MAP_PANEL = [0.03, 0.15, 0.59, 0.88] as const;
const VOLUME_PANEL = [0.72, 0.19, 0.98, 0.82] as const;
const VOLUME_RANGE = [-420, 420] as const;
const GRID = {
  width: COLUMNS,
  height: ROWS,
  affine: [1, 0, 0, 0, -1, ROWS],
  pixelInterpretation: 'area'
} as const;

function getFootprint(cell: number, width: number) {
  const columnCenter = (cell % COLUMNS) + 0.5;
  const rowCenter = Math.floor(cell / COLUMNS) + 0.5;
  return {
    left: Math.max(0, columnCenter - width / 2),
    right: Math.min(COLUMNS, columnCenter + width / 2),
    top: Math.max(0, rowCenter - FOOTPRINT_HEIGHT / 2),
    bottom: Math.min(ROWS, rowCenter + FOOTPRINT_HEIGHT / 2)
  };
}

export default defineOperationRun({
  parameters,
  caption:
    'Move the footprint over synthetic terrain changes. The dots show GPU fill, cut and signed net in cubic metres.',
  createInputs() {
    // Expand the mixed-change fixture into two patches with a gap in the later DEM.
    const before = new Float32Array(CELL_COUNT);
    const after = new Float32Array(CELL_COUNT);
    const afterValidity = new Uint32Array(CELL_COUNT);
    const difference = new Float32Array(CELL_COUNT);
    const centers = new Float32Array(CELL_COUNT * 2);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const columnCenter = (cell % COLUMNS) + 0.5;
      const rowCenter = Math.floor(cell / COLUMNS) + 0.5;
      centers[cell * 2] = columnCenter;
      centers[cell * 2 + 1] = rowCenter;
      const x = columnCenter / COLUMNS;
      const y = rowCenter / ROWS;
      const fill = 4 * Math.exp(-(((x - 0.29) / 0.19) ** 2 + ((y - 0.43) / 0.28) ** 2));
      const cut = 3.6 * Math.exp(-(((x - 0.71) / 0.18) ** 2 + ((y - 0.63) / 0.24) ** 2));
      before[cell] = 100 + 8 * y + 2 * x;
      after[cell] = before[cell] + fill - cut;
      afterValidity[cell] = x > 0.68 && x < 0.84 && y > 0.2 && y < 0.38 ? 0 : 1;
      difference[cell] = afterValidity[cell] ? after[cell] - before[cell] : NaN;
    }
    return {
      before,
      after,
      afterValidity,
      difference,
      cellIndex: createPointIndex(centers),
      footprintCell: (ROWS / 2) * COLUMNS + COLUMNS / 2
    };
  },
  build(builder, inputs) {
    const before = builder.upload('before', 'float32', inputs.before);
    const after = builder.upload('after', 'float32', inputs.after);
    const afterValidity = builder.upload('after-validity', 'uint32', inputs.afterValidity);
    const difference = builder.upload('input-difference', 'float32', inputs.difference);
    const coverage = builder.allocate('coverage', 'float32', CELL_COUNT);
    const coverageValues = new Float32Array(CELL_COUNT);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH
    );
    const volume = builder.allocate('volume', 'float32', 3);
    const categories = builder.upload(
      'volume-categories',
      'float32',
      Float32Array.of(0.5, 1.5, 2.5)
    );
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUTerrainDEMDifference({
        grid: GRID,
        before: {id: 'before', format: 'float32', storage: {kind: 'buffer', values: before.view}},
        after: {
          id: 'after',
          format: 'float32',
          storage: {kind: 'buffer', values: after.view},
          validity: afterValidity.view
        },
        coverage: coverage.view,
        parameters: settings.view,
        output: {
          volume: volume.view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            complete: complete.view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {difference, volume, categories, complete},
      update(values) {
        const {left, right, top, bottom} = getFootprint(inputs.footprintCell, values.coverage);
        for (let row = 0; row < ROWS; row++) {
          const rowOverlap = Math.max(0, Math.min(row + 1, bottom) - Math.max(row, top));
          for (let column = 0; column < COLUMNS; column++) {
            const columnOverlap = Math.max(0, Math.min(column + 1, right) - Math.max(column, left));
            coverageValues[row * COLUMNS + column] = rowOverlap * columnOverlap;
          }
        }
        coverage.write(coverageValues);
        settings.write(
          getGPUTerrainDEMDifferenceParameterValues(GRID, {
            levelOfDetection: values.levelOfDetection
          })
        );
      }
    };
  },
  interaction: {
    kind: 'window',
    hint: 'move the footprint',
    rest: [0.32, 0.49],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const bounds = getChartRectangle(world, MAP_PANEL);
      const mapWidth = bounds[2] - bounds[0];
      const mapHeight = bounds[3] - bounds[1];
      const column = clamp(((pointer.x - bounds[0]) / mapWidth) * COLUMNS, 0.5, COLUMNS - 0.5);
      const row = clamp(((bounds[3] - pointer.y) / mapHeight) * ROWS, 0.5, ROWS - 0.5);
      const cell = chooseSticky(inputs.cellIndex, column, row, inputs.footprintCell);
      const rerun = cell !== inputs.footprintCell;
      inputs.footprintCell = cell;
      const {left, right, top, bottom} = getFootprint(cell, values.coverage);
      const volume = peek(outputs.volume);
      const complete = peek(outputs.complete);
      return {
        rerun,
        glyphs: [
          {
            shape: 'box',
            minimum: [
              bounds[0] + (left / COLUMNS) * mapWidth,
              bounds[3] - (bottom / ROWS) * mapHeight
            ],
            maximum: [
              bounds[0] + (right / COLUMNS) * mapWidth,
              bounds[3] - (top / ROWS) * mapHeight
            ]
          }
        ],
        readout:
          !volume || !complete
            ? 'Reading volumes…'
            : Number.isFinite(volume[2])
              ? `Fill ${volume[0].toFixed(1)} · cut ${volume[1].toFixed(1)} · net ${volume[2].toFixed(1)} m³${complete[0] ? '' : ' · partial overlap'}`
              : 'Volume unavailable'
      };
    }
  },
  draw({outputs, world}) {
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, VOLUME_PANEL),
      x: {categories: ['Fill', 'Cut', 'Net']},
      y: {range: VOLUME_RANGE, ticks: [-400, 0, 400], title: 'Volume (m³)'},
      references: [{value: 0}]
    });
    return [
      {
        layer: 'raster',
        context: true,
        values: outputs.difference,
        columns: COLUMNS,
        rows: ROWS,
        panel: MAP_PANEL,
        ramp: 'diverging',
        range: [-4, 4]
      },
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.volume,
        xValues: outputs.categories,
        xRange: [0, 3],
        range: VOLUME_RANGE,
        rectangle: VOLUME_PANEL,
        radius: 5
      },
      {layer: 'text', ...axes}
    ];
  }
});
