// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterEmbeddingHead,
  getGPURasterEmbeddingHeadLayout
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-embedding-head.parameters';

export default defineOperationRun({
  parameters,
  rebuildOn: ['model.classCount', 'model.hiddenWidths'],
  caption:
    'Class labels from synthetic embeddings and deterministic illustrative weights. Supply trained weights for real predictions.',
  createInputs({aspect}) {
    const rows = 48;
    const columns = Math.max(24, Math.min(144, Math.round(rows * aspect)));
    const pixelCount = rows * columns;
    const vectors = new Float32Array(pixelCount * 2);
    const firstFeature = new Float32Array(pixelCount);
    const validity = new Uint32Array(pixelCount);
    for (let index = 0; index < pixelCount; index++) {
      const x = 2 * (((index % columns) + 0.5) / columns) - 1;
      const y = 1 - 2 * ((Math.floor(index / columns) + 0.5) / rows);
      validity[index] = Number((x + 0.64) ** 2 + (y - 0.55) ** 2 > 0.11 ** 2);
      const first = x + 0.3 * Math.sin(4 * y + x);
      vectors[index * 2] = first;
      vectors[index * 2 + 1] = y + 0.36 * Math.sin(5 * x - y);
      firstFeature[index] = validity[index] ? first : NaN;
    }
    return {columns, rows, pixelCount, vectors, firstFeature, validity, aspect};
  },
  build(builder, inputs, values) {
    const {columns, rows, pixelCount, aspect} = inputs;
    const classCount = values['model.classCount'];
    const hasHiddenLayer = values['model.hiddenWidths'] === 1;
    const model = {
      kind: 'classification',
      dimensions: 2,
      classCount,
      hiddenWidths: hasHiddenLayer ? [4] : []
    } as const;
    const layout = getGPURasterEmbeddingHeadLayout(model);
    const weights = new Float32Array(layout.parameterCount);
    // Lift the two features into positive and negative parts for the ReLU head.
    if (hasHiddenLayer) weights.set([1, -1, 0, 0, 0, 0, 1, -1], layout.layers[0].weightOffset);
    const coefficients = hasHiddenLayer
      ? [
          [2.4, 0, 1.7, 0],
          [0, 2.4, 0, 1.7],
          [0, 0, 1.1, 1.1]
        ]
      : [
          [2.4, 0],
          [-2.4, 0],
          [0, 1.8]
        ];
    const biases = hasHiddenLayer ? [-0.6, -0.6, 0.05] : [0, 0, 0.2];
    const finalLayer = layout.layers[layout.layers.length - 1];
    for (let label = 0; label < classCount; label++) {
      for (let channel = 0; channel < finalLayer.inputWidth; channel++) {
        weights[finalLayer.weightOffset + channel * classCount + label] =
          coefficients[label][channel];
      }
      weights[finalLayer.biasOffset + label] = biases[label];
    }
    const probabilities = Array.from({length: classCount}, (_, label) =>
      builder.allocate(`probability-${label}`, 'float32', pixelCount)
    );
    const labels = builder.allocate('labels', 'uint32', pixelCount);
    builder.graph.add(
      new GPURasterEmbeddingHead({
        mode: 'inference',
        grid: {
          width: columns,
          height: rows,
          affine: [aspect / columns, 0, 0, 0, -1 / rows, 1],
          pixelInterpretation: 'area'
        },
        model,
        vectors: builder.upload('vectors', 'float32', inputs.vectors).view,
        validity: builder.upload('input-validity', 'uint32', inputs.validity).view,
        weights: builder.upload('illustrative-weights', 'float32', weights).view,
        output: {
          probabilities: probabilities.map(band => band.view),
          labels: labels.view,
          validity: builder.allocate('output-validity', 'uint32', pixelCount).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    const firstFeature = builder.upload('first-feature', 'float32', inputs.firstFeature);
    return {outputs: {firstFeature, labels, probabilities}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a pixel',
    rest: [0.52, 0.53],
    resolve(pointer, {inputs: {columns, rows}, outputs, world, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(columns, rows, bounds, pointer.x, pointer.y);
      const at = getRasterCellCenter(columns, rows, bounds, column, row);
      const label = peek(outputs.labels)?.[index];
      const probabilities = outputs.probabilities.map(band => peek(band)?.[index]);
      const probability = label === undefined ? undefined : probabilities[label];
      const readout =
        label === 0xffffffff
          ? 'No data'
          : probability === undefined
            ? 'Reading class probabilities'
            : `Class ${label} · ${Math.round(100 * probability)}%`;
      return {glyphs: [{shape: 'crosshair', at}], readout};
    }
  },
  draw: ({inputs: {columns, rows}, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.firstFeature,
      columns,
      rows,
      ramp: 'diverging',
      range: [-1.3, 1.3]
    },
    {layer: 'raster', values: outputs.labels, columns, rows}
  ]
});
