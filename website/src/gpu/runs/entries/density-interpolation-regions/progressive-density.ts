// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUProgressiveDensity,
  getGPUProgressiveDensityBatchParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {getRasterCell} from '../../pick';
import {parameters} from './progressive-density.parameters';

const POPULATION_ROW_COUNT = 64;
const FIRST_BATCH_ROW_COUNT = 16;
const GRID_SIZE = [8, 6] as const;
const [COLUMNS, ROWS] = GRID_SIZE;
const CELL_COUNT = COLUMNS * ROWS;
const OBSERVED_PANEL = [0.03, 0.19, 0.48, 0.86] as const;
const UPPER_PANEL = [0.52, 0.19, 0.97, 0.86] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['remainingRowCount'],
  caption:
    'Observed mass on the left, upper bound on the right. A cluster arrives in the final rows.',
  createInputs({random, world}) {
    const positions = new Float32Array(2 * POPULATION_ROW_COUNT);
    const weights = new Float32Array(POPULATION_ROW_COUNT);
    for (let row = 0; row < POPULATION_ROW_COUNT; row++) {
      // Adapt the adversarial prefix fixture: the last 16 points all hit the same cell.
      const late = row >= 48;
      const center = late ? [0.81, 0.73] : row % 3 ? [0.27, 0.35] : [0.61, 0.23];
      const spread = late ? 0.03 : 0.32;
      positions[2 * row] = center[0] + spread * (random() - 0.5);
      positions[2 * row + 1] = center[1] + spread * (random() - 0.5);
      weights[row] = late ? 3 : 1 + (row % 3);
    }
    positions[8] = 2; // Outside the grid, with a valid weight. This row still advances coverage.
    return {positions, weights, width: world.width};
  },
  build(builder, inputs, values) {
    const prefixLength = POPULATION_ROW_COUNT - values.remainingRowCount;
    const progress = builder.allocate('progress', 'uint32', 3);
    const sum = builder.allocate('sum', 'uint32', CELL_COUNT);
    const lower = builder.allocate('lower', 'float32', CELL_COUNT);
    const upper = builder.allocate('upper', 'float32', CELL_COUNT);
    const rowCount = builder.allocate('row-count', 'uint32', 1);
    const complete = builder.allocate('complete', 'uint32', 1);
    const output = {
      values: lower.view,
      upperBound: upper.view,
      rowCount: rowCount.view,
      coverage: builder.allocate('coverage', 'float32', 1).view,
      status: {
        complete: complete.view,
        approximation: builder.allocate('approximation', 'uint32', 1).view,
        invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
      }
    };
    const batches = [
      [0, FIRST_BATCH_ROW_COUNT],
      [FIRST_BATCH_ROW_COUNT, prefixLength]
    ].map(([rowOffset, end]) => {
      const parameterBuffer = builder.allocate(`parameters-${rowOffset}`, 'uint32', 3);
      const positions = builder.upload(
        `positions-${rowOffset}`,
        'float32x2',
        inputs.positions.subarray(2 * rowOffset, 2 * end)
      );
      const weights = builder.upload(
        `weights-${rowOffset}`,
        'float32',
        inputs.weights.subarray(rowOffset, end)
      );
      builder.graph.add(
        new GPUProgressiveDensity({
          id: `progressive-density-${rowOffset}`,
          populationRowCount: POPULATION_ROW_COUNT,
          positions: positions.view,
          weights: weights.view,
          parameters: parameterBuffer.view,
          bounds: [0, 0, 1, 1],
          gridSize: GRID_SIZE,
          state: {progress: progress.view, sum: sum.view},
          output
        })
      );
      return {parameterBuffer, rowOffset, remainingRowCount: POPULATION_ROW_COUNT - end};
    });
    // Grid row zero draws at the top, so convert the input scene's grid y to world y.
    const [left, bottom, right, top] = OBSERVED_PANEL;
    const dots = new Float32Array(2 * prefixLength).fill(NaN);
    for (let row = 0; row < prefixLength; row++) {
      const x = inputs.positions[2 * row];
      const y = inputs.positions[2 * row + 1];
      if (x <= 1) {
        dots[2 * row] = (left + (right - left) * x) * inputs.width;
        dots[2 * row + 1] = top - (top - bottom) * y;
      }
    }
    const positions = builder.upload('observed-points', 'float32x2', dots);
    const emptyProgress = new Uint32Array(3);
    const emptySum = new Uint32Array(CELL_COUNT);
    return {
      outputs: {lower, upper, rowCount, complete, positions},
      update({maximumContribution}) {
        // Rewind before replaying both batches. They share state and execute in graph order.
        progress.write(emptyProgress);
        sum.write(emptySum);
        for (const {parameterBuffer, rowOffset, remainingRowCount} of batches) {
          parameterBuffer.write(
            getGPUProgressiveDensityBatchParameterValues({
              rowOffset,
              remainingRowCount,
              maximumContribution
            })
          );
        }
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a cell',
    rest: [0.39, 0.65],
    resolve(pointer, {outputs, world, peek}) {
      const panel = pointer.x < world.width / 2 ? OBSERVED_PANEL : UPPER_PANEL;
      const [left, bottom, right, top] = panel;
      const cell = getRasterCell(
        COLUMNS,
        ROWS,
        [left * world.width, bottom, right * world.width, top],
        pointer.x,
        pointer.y
      );
      const lower = peek(outputs.lower)?.[cell.index];
      const upper = peek(outputs.upper)?.[cell.index];
      const rowCount = peek(outputs.rowCount)?.[0];
      const complete = peek(outputs.complete)?.[0];
      let readout = 'Reading cell bounds…';
      if (
        lower !== undefined &&
        upper !== undefined &&
        rowCount !== undefined &&
        complete !== undefined
      ) {
        readout = complete
          ? `Census · ${lower}`
          : `[${lower}, ${upper}] · ${rowCount}/${POPULATION_ROW_COUNT} rows`;
      }
      return {
        spotlight: null,
        glyphs: [OBSERVED_PANEL, UPPER_PANEL].map(
          ([panelLeft, panelBottom, panelRight, panelTop]): RunGlyph => {
            const cellWidth = ((panelRight - panelLeft) * world.width) / COLUMNS;
            const cellHeight = (panelTop - panelBottom) / ROWS;
            const x = panelLeft * world.width + cell.column * cellWidth;
            const y = panelTop - cell.row * cellHeight;
            return {shape: 'box', minimum: [x, y - cellHeight], maximum: [x + cellWidth, y]};
          }
        ),
        readout
      };
    }
  },
  draw: ({outputs}) => {
    const field = {
      layer: 'raster',
      columns: COLUMNS,
      rows: ROWS,
      logarithmic: true,
      range: [0, 9]
    } as const;
    return [
      {...field, values: outputs.lower, panel: OBSERVED_PANEL},
      {...field, values: outputs.upper, panel: UPPER_PANEL},
      {layer: 'dots', positions: outputs.positions, context: true, radius: 2}
    ];
  }
});
