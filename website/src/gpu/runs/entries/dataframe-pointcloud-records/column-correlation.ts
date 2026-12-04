// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUColumnCorrelation} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createMatrixTicks, getChartRectangle} from '../../text';
import {parameters} from './column-correlation.parameters';

const COLUMN_NAMES = ['A', 'B', 'C', 'Constant'];
const MATRIX_PANEL = [0.25, 0.22, 0.92, 0.81] as const;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic observations. Probe a pair for its Pearson coefficient and row count.',
  createInputs: () => ({
    // The headless pairwise-deletion fixture, including its constant fourth column.
    observations: Float32Array.of(
      0,
      0,
      NaN,
      7,
      1,
      1,
      200,
      7,
      0,
      200,
      0,
      7,
      1,
      -Infinity,
      1,
      7,
      Infinity,
      0,
      1,
      7,
      200,
      1,
      0,
      7
    ),
    cellMasks: Uint32Array.of(
      1,
      1,
      1,
      1,
      1,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      2,
      1,
      0,
      1,
      1,
      1
    )
  }),
  rebuildOn: ['columnCount', 'mask'],
  build(builder, {observations, cellMasks}, {columnCount, mask}) {
    const selectColumn = (_value: number, index: number) =>
      index % COLUMN_NAMES.length < columnCount;
    const values = builder.upload('values', 'float32', observations.filter(selectColumn));
    const cellMask = mask
      ? builder.upload('mask', 'uint32', cellMasks.filter(selectColumn)).view
      : undefined;
    const square = columnCount ** 2;
    const correlation = builder.allocate('correlation', 'float32', square);
    const pairCounts = builder.allocate('pair-counts', 'uint32', square);
    builder.graph.add(
      new GPUColumnCorrelation({
        values: values.view,
        columnCount,
        mask: cellMask,
        output: {
          correlation: correlation.view,
          pairCounts: pairCounts.view,
          validity: builder.allocate('validity', 'uint32', square).view
        }
      })
    );
    return {outputs: {columnCount, correlation, pairCounts}};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a column pair',
    rest: [0.5, 0.26],
    resolve(pointer, {outputs, world, peek}) {
      const {columnCount, correlation, pairCounts} = outputs;
      const bounds = getChartRectangle(world, MATRIX_PANEL);
      const {row, column, index} = getRasterCell(
        columnCount,
        columnCount,
        bounds,
        pointer.x,
        pointer.y
      );
      const [centerX, centerY] = getRasterCellCenter(columnCount, columnCount, bounds, column, row);
      const coefficient = peek(correlation)?.[index];
      const count = peek(pairCounts)?.[index];
      let value = '…';
      if (coefficient !== undefined) {
        value = Number.isFinite(coefficient) ? coefficient.toFixed(2) : 'undefined';
      }
      return {
        glyphs: [{shape: 'crosshair', at: [centerX, centerY]}],
        spotlight: null,
        readout: `${COLUMN_NAMES[row]} × ${COLUMN_NAMES[column]} · r ${value} · n ${count ?? '…'}`
      };
    }
  },
  draw: ({outputs, world}) => {
    const columns = COLUMN_NAMES.slice(0, outputs.columnCount);
    return [
      {
        layer: 'raster',
        values: outputs.correlation,
        columns: columns.length,
        rows: columns.length,
        ramp: 'diverging',
        range: [-1, 1],
        panel: MATRIX_PANEL
      },
      {
        layer: 'text',
        ...createMatrixTicks({
          rectangle: getChartRectangle(world, MATRIX_PANEL),
          rows: columns,
          columns
        })
      }
    ];
  }
});
