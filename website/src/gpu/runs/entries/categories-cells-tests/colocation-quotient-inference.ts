// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCategoricalInferenceParameterValues,
  GPUColocationQuotientInference,
  GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {buildRows, uploadSpatialWeights} from '../../inputs';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './colocation-quotient-inference.parameters';

const CATEGORY_COUNT = 3;
const GROUP_SIZE = 3;
const ROW_COUNT = CATEGORY_COUNT * GROUP_SIZE;
const LABELS = ['A', 'B', 'C'];

export default defineOperationRun({
  parameters,
  caption:
    'Global two-sided p-values for three synthetic marks. Rows are sources and columns are neighbors.',
  createInputs() {
    // Like the headless weighted fixture, links are directed and differ in magnitude.
    const categories = Uint32Array.from({length: ROW_COUNT}, (_, row) =>
      Math.floor(row / GROUP_SIZE)
    );
    const weights = buildRows(ROW_COUNT, row => {
      const start = categories[row] * GROUP_SIZE;
      const member = row % GROUP_SIZE;
      return [
        [start + ((member + 1) % GROUP_SIZE), 4],
        [start + ((member + 2) % GROUP_SIZE), 2],
        [(row + GROUP_SIZE) % ROW_COUNT, 1]
      ];
    });
    weights.weights.set(weights.distances);
    return {categories, weights};
  },
  build(builder, inputs, values) {
    const settings = builder.allocate(
      'parameters',
      'uint32',
      GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH
    );
    const globalPValues = builder.allocate('global-p-values', 'float32', CATEGORY_COUNT ** 2);
    const validDraws = builder.allocate('valid-draws', 'uint32', CATEGORY_COUNT ** 2);
    builder.graph.add(
      new GPUColocationQuotientInference({
        weights: uploadSpatialWeights(builder, inputs.weights),
        categories: builder.upload('categories', 'uint32', inputs.categories).view,
        categoryCount: CATEGORY_COUNT,
        permutationCount: values.permutationCount,
        parameters: settings.view,
        output: {globalPValues: globalPValues.view, globalValidPermutationCounts: validDraws.view}
      })
    );
    return {
      outputs: {globalPValues, validDraws},
      update: current => settings.write(getGPUCategoricalInferenceParameterValues(current.seed, 17))
    };
  },
  rebuildOn: ['permutationCount'],
  buildCache: 3,
  interaction: {
    kind: 'probe',
    hint: 'inspect ordered pairs',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {row, column, index} = getRasterCell(
        CATEGORY_COUNT,
        CATEGORY_COUNT,
        bounds,
        pointer.x,
        pointer.y
      );
      const center = getRasterCellCenter(CATEGORY_COUNT, CATEGORY_COUNT, bounds, column, row);
      const halfWidth = (0.46 * world.width) / CATEGORY_COUNT;
      const halfHeight = (0.46 * world.height) / CATEGORY_COUNT;
      const probability = peek(outputs.globalPValues)?.[index];
      const draws = peek(outputs.validDraws)?.[index];
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: [center[0] - halfWidth, center[1] - halfHeight],
            maximum: [center[0] + halfWidth, center[1] + halfHeight]
          }
        ],
        spotlight: null,
        readout: `${LABELS[row]} → ${LABELS[column]} · p ${probability?.toPrecision(2) ?? '…'} · ${draws ?? '…'} valid draws`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.globalPValues,
      columns: CATEGORY_COUNT,
      rows: CATEGORY_COUNT,
      range: [0, 1]
    }
  ]
});
