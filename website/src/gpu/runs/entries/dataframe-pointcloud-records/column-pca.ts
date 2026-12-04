// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUColumnPCA} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createMatrixTicks, getChartRectangle} from '../../text';
import {parameters} from './column-pca.parameters';

const COLUMN_COUNT = 4;
const SCORE_PANEL = [0.25, 0.22, 0.92, 0.81] as const;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic observations. Blank rows were excluded from the complete-case fit.',
  createInputs: () => ({
    // The headless NumPy fixture has one masked row, one nonfinite row and one constant column.
    values: Float32Array.of(
      1,
      5,
      2,
      7,
      200,
      100,
      2,
      7,
      3,
      0,
      1,
      7,
      4,
      1,
      5,
      7,
      -2,
      2,
      1,
      7,
      1,
      Infinity,
      3,
      7,
      1,
      1,
      -2,
      7
    )
  }),
  rebuildOn: ['componentCount', 'maximumIterations'],
  build(builder, inputs, {componentCount, maximumIterations}) {
    const rowCount = inputs.values.length / COLUMN_COUNT;
    const values = builder.upload('values', 'float32', inputs.values);
    const maskWords = new Uint32Array(inputs.values.length).fill(1);
    maskWords[COLUMN_COUNT + 2] = 0;
    const mask = builder.upload('mask', 'uint32', maskWords);
    const scores = builder.allocate('scores', 'float32', rowCount * componentCount);
    const sourceRows = builder.allocate('source-rows', 'uint32', rowCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUColumnPCA({
        values: values.view,
        columnCount: COLUMN_COUNT,
        componentCount,
        mask: mask.view,
        maximumIterations,
        output: {
          covariance: builder.allocate('covariance', 'float32', COLUMN_COUNT ** 2).view,
          mean: builder.allocate('mean', 'float32', COLUMN_COUNT).view,
          eigenvalues: builder.allocate('eigenvalues', 'float32', componentCount).view,
          loadings: builder.allocate('loadings', 'float32', componentCount * COLUMN_COUNT).view,
          explainedVarianceRatio: builder.allocate('ratios', 'float32', componentCount).view,
          scores: scores.view,
          validity: builder.allocate('row-validity', 'uint32', rowCount).view,
          sourceRows: sourceRows.view,
          validCount: builder.allocate('valid-count', 'uint32', 1).view,
          status: {
            validity: builder.allocate('fit-validity', 'uint32', 1).view,
            complete: complete.view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view
          }
        }
      })
    );
    return {outputs: {scores, sourceRows, complete, rowCount, componentCount}};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a row score',
    rest: [0.42, 0.4],
    resolve(pointer, {outputs, world, peek}) {
      const {rowCount, componentCount, sourceRows, scores, complete} = outputs;
      const bounds = getChartRectangle(world, SCORE_PANEL);
      const {row, column, index} = getRasterCell(
        componentCount,
        rowCount,
        bounds,
        pointer.x,
        pointer.y
      );
      const [centerX, centerY] = getRasterCellCenter(componentCount, rowCount, bounds, column, row);
      const sourceRow = peek(sourceRows)?.[row] ?? row;
      const score = peek(scores)?.[index];
      const fitComplete = peek(complete)?.[0];
      const fit = fitComplete === 0 ? ' · uncertified' : '';
      let value = '…';
      if (score !== undefined) {
        value = Number.isFinite(score) ? score.toFixed(2) : 'excluded';
      }
      return {
        glyphs: [{shape: 'crosshair', at: [centerX, centerY]}],
        spotlight: null,
        readout: `Row ${sourceRow} · PC${column + 1} ${value}${fit}`
      };
    }
  },
  draw: ({outputs, world}) => [
    {
      layer: 'raster',
      values: outputs.scores,
      columns: outputs.componentCount,
      rows: outputs.rowCount,
      ramp: 'diverging',
      range: [-5, 5],
      panel: SCORE_PANEL
    },
    {
      layer: 'text',
      ...createMatrixTicks({
        rectangle: getChartRectangle(world, SCORE_PANEL),
        rows: Array.from({length: outputs.rowCount}, (_, row) => String(row)),
        columns: Array.from({length: outputs.componentCount}, (_, column) => `PC${column + 1}`),
        rowTitle: 'Source row'
      })
    }
  ]
});
