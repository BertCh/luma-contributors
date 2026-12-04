// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUClassificationAgreement} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createMatrixTicks, getChartRectangle} from '../../text';
import {parameters} from './classification-agreement.parameters';

const CLASS_ORDERS = [
  [17, 4, 92],
  [4, 17, 92]
] as const;
const CLASS_COUNT = CLASS_ORDERS[0].length;
const MATRIX_PANEL = [0.24, 0.16, 0.94, 0.78] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['classOrder'],
  caption: 'Synthetic pairs. The weights slider scales mismatches. Class 92 is absent.',
  createInputs: () => ({
    reference: Uint32Array.of(17, 17, 17, 17, 4, 4, 4),
    prediction: Uint32Array.of(17, 17, 4, 4, 17, 4, 4),
    baseWeights: Float32Array.of(1, 2, 0.5, 1.5, 1, 1, 4)
  }),
  build(builder, {reference, prediction, baseWeights}, values) {
    const referenceLabels = builder.upload('reference-labels', 'uint32', reference);
    const predictedLabels = builder.upload('predicted-labels', 'uint32', prediction);
    const weights = builder.allocate('weights', 'float32', baseWeights.length);
    const confusionMatrix = builder.allocate('confusion-matrix', 'float32', CLASS_COUNT ** 2);
    const classOrder = CLASS_ORDERS[values.classOrder];
    builder.graph.add(
      new GPUClassificationAgreement({
        classOrder,
        columns: {
          referenceLabels: {values: referenceLabels.view},
          predictedLabels: {values: predictedLabels.view}
        },
        weights: weights.view,
        output: {
          confusionMatrix: confusionMatrix.view,
          support: builder.allocate('support', 'float32', CLASS_COUNT).view,
          precision: builder.allocate('precision', 'float32', CLASS_COUNT).view,
          recall: builder.allocate('recall', 'float32', CLASS_COUNT).view,
          f1: builder.allocate('f1', 'float32', CLASS_COUNT).view,
          intersectionOverUnion: builder.allocate('intersection-over-union', 'float32', CLASS_COUNT)
            .view,
          validity: builder.allocate('validity', 'uint32', CLASS_COUNT).view,
          overallAccuracy: builder.allocate('overall-accuracy', 'float32', 1).view,
          kappa: builder.allocate('kappa', 'float32', 1).view,
          status: {
            validCount: builder.allocate('valid-count', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            code: builder.allocate('code', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {confusionMatrix, classOrder},
      update: current => {
        weights.write(
          baseWeights.map((weight, row) =>
            reference[row] === prediction[row] ? weight : weight * current.weights
          )
        );
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a class pair',
    rest: [0.59, 0.32],
    resolve(pointer, {outputs, world, peek}) {
      const bounds = getChartRectangle(world, MATRIX_PANEL);
      const {column, row, index} = getRasterCell(
        CLASS_COUNT,
        CLASS_COUNT,
        bounds,
        pointer.x,
        pointer.y
      );
      const [x, y] = getRasterCellCenter(CLASS_COUNT, CLASS_COUNT, bounds, column, row);
      const halfWidth = (bounds[2] - bounds[0]) / (2 * CLASS_COUNT);
      const halfHeight = (bounds[3] - bounds[1]) / (2 * CLASS_COUNT);
      const weight = peek(outputs.confusionMatrix)?.[index];
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: [x - halfWidth, y - halfHeight],
            maximum: [x + halfWidth, y + halfHeight]
          }
        ],
        spotlight: null,
        readout: `${outputs.classOrder[row]} → ${outputs.classOrder[column]} · weight ${weight?.toFixed(2) ?? '…'}`
      };
    }
  },
  draw: ({outputs, world}) => [
    {
      layer: 'raster',
      values: outputs.confusionMatrix,
      columns: CLASS_COUNT,
      rows: CLASS_COUNT,
      range: [0, 8],
      panel: MATRIX_PANEL
    },
    {
      layer: 'text',
      ...createMatrixTicks({
        rectangle: getChartRectangle(world, MATRIX_PANEL),
        rows: outputs.classOrder.map(String),
        columns: outputs.classOrder.map(String),
        rowTitle: 'Reference',
        columnTitle: 'Prediction'
      })
    }
  ]
});
