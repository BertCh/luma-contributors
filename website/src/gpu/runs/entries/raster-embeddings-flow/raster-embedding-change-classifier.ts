// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterEmbeddingChangeClassifierLayout,
  GPURasterEmbeddingChangeClassifier,
  type GPURasterEmbeddingChangeClassifierModel
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {getCellBox, getCellCenter} from '../raster-bands-indices/support/gestures';
import {parameters} from './raster-embedding-change-classifier.parameters';

const DIMENSIONS = 2;
const CLASS_NAMES = ['unchanged', 'construction', 'flooding'];
const BASELINE_NAMES = ['unchanged', 'changed'];

function makeIllustrativeWeights() {
  const {parameterCount, layers} = getGPURasterEmbeddingChangeClassifierLayout(
    DIMENSIONS,
    CLASS_NAMES.length
  );
  const weights = new Float32Array(parameterCount);
  // Positive and negative changes in the second component favor different classes.
  weights.set([0, -14, 14], layers[0].weightOffset + CLASS_NAMES.length);
  weights.set([0, 14, -14], layers[0].weightOffset + (DIMENSIONS + 1) * CLASS_NAMES.length);
  weights.set([0, -3.5, -3.5], layers[0].biasOffset);
  return weights;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['model.kind'],
  buildCache: 2,
  caption: 'Synthetic date pair. The linear head uses deterministic illustrative weights.',
  createInputs({aspect, world}) {
    const rows = 40;
    const columns = Math.max(16, Math.min(96, Math.round(rows * aspect)));
    const grid = {columns, rows};
    const pixelCount = columns * rows;
    const before = new Float32Array(pixelCount * DIMENSIONS);
    const after = new Float32Array(before.length);
    const referenceBand = new Float32Array(pixelCount);
    const afterMask = new Uint32Array(pixelCount);
    const allValid = new Uint32Array(pixelCount).fill(1);
    const positions = new Float32Array(2 * pixelCount);
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      const column = pixel % columns;
      const row = Math.floor(pixel / columns);
      const x = (column + 0.5) / columns;
      const y = (row + 0.5) / rows;
      const angle = 0.45 + 0.16 * Math.sin(8 * x + 3 * y) * Math.cos(7 * y);
      const construction = Math.max(
        0,
        1 - Math.max(Math.abs(x - 0.3) / 0.22, Math.abs(y - 0.37) / 0.25)
      );
      const river = 0.69 + 0.08 * Math.sin(8 * y);
      const flooding = Math.max(0, 1 - Math.abs(x - river) / 0.16);
      const laterAngle = angle + 1.3 * construction - 1.55 * flooding;
      before.set([Math.cos(angle), Math.sin(angle)], pixel * DIMENSIONS);
      after.set([Math.cos(laterAngle), Math.sin(laterAngle)], pixel * DIMENSIONS);
      referenceBand[pixel] = Math.sin(angle);
      afterMask[pixel] = Number(Math.hypot((x - 0.68) / 1.3, y - 0.52) > 0.105);
      positions.set(getCellCenter(grid, world, column, row), 2 * pixel);
    }
    return {
      ...grid,
      pixelCount,
      before,
      after,
      referenceBand,
      afterMask,
      allValid,
      centers: createPointIndex(positions),
      probeCell: -1
    };
  },
  build(builder, inputs, values) {
    const {pixelCount} = inputs;
    const afterMask = builder.allocate('after-mask', 'uint32', pixelCount);
    const probability = builder.allocate('change-probability', 'float32', pixelCount);
    const labels = builder.allocate('labels', 'uint32', pixelCount);
    const model: GPURasterEmbeddingChangeClassifierModel =
      values['model.kind'] === 1
        ? {kind: 'cosine-otsu'}
        : {
            kind: 'weights',
            classNames: CLASS_NAMES,
            parameters: builder.upload('illustrative-weights', 'float32', makeIllustrativeWeights())
              .view
          };
    builder.graph.add(
      new GPURasterEmbeddingChangeClassifier({
        pixelCount,
        dimensions: DIMENSIONS,
        before: builder.upload('before', 'float32', inputs.before).view,
        after: builder.upload('after', 'float32', inputs.after).view,
        afterMask: afterMask.view,
        model,
        output: {
          changeProbability: probability.view,
          labels: labels.view,
          validity: builder.allocate('validity', 'uint32', pixelCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        probability,
        labels,
        reference: builder.upload('before-band', 'float32', inputs.referenceBand)
      },
      update: current => afterMask.write(current.afterMask ? inputs.afterMask : inputs.allValid)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a pixel',
    rest: [0.3, 0.37],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const pixel = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = pixel;
      const probability = peek(outputs.probability)?.[pixel];
      const label = peek(outputs.labels)?.[pixel];
      const baseline = values['model.kind'] === 1;
      const names = baseline ? BASELINE_NAMES : CLASS_NAMES;
      return {
        glyphs: [
          getCellBox(inputs, world, pixel % inputs.columns, Math.floor(pixel / inputs.columns))
        ],
        readout:
          probability === undefined || label === undefined
            ? 'Reading change'
            : Number.isFinite(probability)
              ? `${names[label]} · ${probability.toFixed(2)} ${baseline ? 'score' : 'prob.'}`
              : 'Masked pixel'
      };
    }
  },
  draw: ({inputs: {columns, rows}, outputs, values}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.reference,
      columns,
      rows,
      ramp: 'grey',
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.probability,
      columns,
      rows,
      range: [0, values['model.kind'] === 1 ? 0.5 : 1]
    }
  ]
});
