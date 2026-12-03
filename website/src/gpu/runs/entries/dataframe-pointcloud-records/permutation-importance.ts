// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUPermutationImportance,
  createLinearPermutationImportancePredictor,
  getGPUPermutationImportanceParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './permutation-importance.parameters';

const FEATURES = ['Signal', 'Unused', 'Block'];
const PLOT = [0.08, 0.24, 0.94, 0.86] as const;
const LOSS_RANGE = [0, 850] as const;

export default defineOperationRun({
  parameters,
  caption: 'Illustrative linear model. Within-block shuffling preserves the Block feature.',
  createInputs({world}) {
    // The headless fixture has one dominant column, an ignored column and a block constant.
    const signal = [0, 1, 3, 2, 7, 6, 4, 5];
    const unused = [6, 3, 4, 1, 9, 12, 15, 18];
    const block = signal.map((_, row) => (row % 2 ? -2 : 9));
    const coefficients = Float32Array.of(7, 0, 1);
    const intercept = 3;
    const targets = Float32Array.from(
      signal,
      (value, row) =>
        coefficients[0] * value + coefficients[2] * block[row] + intercept + (row % 2 ? 1 : -1)
    );
    const centers = FEATURES.map((_, index) =>
      getChartWorldX(PLOT, world, (index + 0.5) / FEATURES.length)
    );
    const probe = createPointIndex(centers.flatMap(x => [x, 0]));
    return {
      features: Float32Array.from([...signal, ...unused, ...block]),
      targets,
      coefficients,
      intercept,
      globalBlockIds: new Uint32Array(signal.length),
      spatialBlockIds: Uint32Array.from(signal, (_, row) => row % 2),
      centers,
      probe,
      selected: 0
    };
  },
  build(builder, inputs, values) {
    const rowCount = inputs.targets.length;
    const featureCount = FEATURES.length;
    const blockIds = builder.allocate('block-ids', 'uint32', rowCount);
    const mean = builder.allocate('mean', 'float32', featureCount);
    const standardDeviation = builder.allocate('standard-deviation', 'float32', featureCount);
    builder.graph.add(
      new GPUPermutationImportance({
        rowCount,
        featureCount,
        repeatCount: values.repeatCount,
        metric: 'mse',
        features: builder.upload('features', 'float32', inputs.features).view,
        targets: builder.upload('targets', 'float32', inputs.targets).view,
        blockIds: blockIds.view,
        parameters: builder.upload(
          'seed',
          'uint32',
          getGPUPermutationImportanceParameterValues([0xfedcba98, 0x89abcdef])
        ).view,
        predictor: createLinearPermutationImportancePredictor({
          coefficients: builder.upload('coefficients', 'float32', inputs.coefficients).view,
          intercept: builder.upload('intercept', 'float32', Float32Array.of(inputs.intercept)).view
        }),
        output: {
          baselineScore: builder.allocate('baseline-score', 'float32', 1).view,
          mean: mean.view,
          standardDeviation: standardDeviation.view,
          validity: builder.allocate('validity', 'uint32', featureCount).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {mean, standardDeviation},
      update: current =>
        blockIds.write(current.blockIds === 0 ? inputs.globalBlockIds : inputs.spatialBlockIds)
    };
  },
  rebuildOn: ['repeatCount'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a feature',
    rest: [PLOT[0] + (PLOT[2] - PLOT[0]) / (2 * FEATURES.length), 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const feature = chooseSticky(inputs.probe, pointer.x, 0, inputs.selected);
      inputs.selected = feature;
      const mean = peek(outputs.mean)?.[feature];
      const spread = peek(outputs.standardDeviation)?.[feature];
      const x = inputs.centers[feature];
      const halfWidth = ((PLOT[2] - PLOT[0]) * world.width * 0.42) / FEATURES.length;
      const y = world.height * PLOT[1];
      return {
        spotlight: {
          at: [x, world.height * 0.51],
          radius: Math.min(world.width * 0.16, world.height * 0.32)
        },
        glyphs: [{shape: 'line', from: [x - halfWidth, y], to: [x + halfWidth, y]}],
        readout:
          mean === undefined || spread === undefined
            ? FEATURES[feature]
            : `${FEATURES[feature]} · ΔMSE ${mean.toFixed(1)} ± ${spread.toFixed(1)} SD`
      };
    }
  },
  draw: ({outputs, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: FEATURES},
      y: {range: LOSS_RANGE, ticks: [0, 250, 500, 750], title: 'Mean ΔMSE'}
    });
    return [
      {layer: 'text', ...grid},
      {layer: 'chart', kind: 'bars', values: outputs.mean, range: LOSS_RANGE, rectangle: PLOT},
      {layer: 'text', ...labels}
    ];
  }
});
