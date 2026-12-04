// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUEmbeddingMixtureParameterValues,
  GPUEmbeddingMixture
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './embedding-mixture.parameters';

const ROW_COUNT = 160;
const COMPONENT_COUNT = 2;
const DIMENSIONS = 2;

export default defineOperationRun({
  parameters,
  caption: 'Color shows the probability of component 1 for each synthetic embedding.',
  rebuildOn: ['maximumIterations'],
  createInputs({random, world}) {
    // Expand the overlapping two-component GPU fixture into two asymmetric point clouds.
    const vectors = new Float32Array(ROW_COUNT * DIMENSIONS);
    const positions = new Float32Array(vectors.length);
    const mask = new Uint32Array(ROW_COUNT);
    for (let row = 0; row < ROW_COUNT; row++) {
      const first = row < 72;
      const angle = 2 * Math.PI * random();
      const radius = Math.sqrt(random());
      const x = (first ? -0.85 : 0.8) + (first ? 1.05 : 1.35) * radius * Math.cos(angle);
      const y = (first ? 0.25 : -0.15) + (first ? 1.05 : 0.63) * radius * Math.sin(angle);
      vectors.set([x, y], row * DIMENSIONS);
      positions.set([world.width * (0.5 + x / 5.2), 0.53 + y / 3.3], row * DIMENSIONS);
      mask[row] = Number(row % 19 !== 0);
    }
    return {vectors, positions, mask, index: createPointIndex(positions), selected: -1};
  },
  build(builder, inputs, values) {
    const controls = builder.allocate('fit-settings', 'float32', 2);
    const labels = builder.allocate('labels', 'uint32', ROW_COUNT);
    const responsibilities = builder.allocate(
      'responsibilities',
      'float32',
      ROW_COUNT * COMPONENT_COUNT
    );
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUEmbeddingMixture({
        rowCount: ROW_COUNT,
        dimensions: DIMENSIONS,
        componentCount: COMPONENT_COUNT,
        maximumIterations: values.maximumIterations,
        vectors: builder.upload('embeddings', 'float32', inputs.vectors).view,
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        initialWeights: builder.upload('initial-weights', 'float32', Float32Array.of(0.5, 0.5))
          .view,
        initialMeans: builder.upload('initial-means', 'float32', Float32Array.of(-1, 0, 1, 0)).view,
        initialVariance: builder.upload('initial-variance', 'float32', Float32Array.of(1, 2, 1, 2))
          .view,
        parameters: controls.view,
        output: {
          labels: labels.view,
          responsibilities: responsibilities.view,
          weights: builder.allocate('weights', 'float32', COMPONENT_COUNT).view,
          means: builder.allocate('means', 'float32', COMPONENT_COUNT * DIMENSIONS).view,
          variance: builder.allocate('variance', 'float32', COMPONENT_COUNT * DIMENSIONS).view,
          logLikelihood: builder.allocate('log-likelihood', 'float32', 1).view,
          validity: statusView('validity'),
          status: {
            invalidCount: statusView('invalid-count'),
            emptyComponentCount: statusView('empty-component-count'),
            iterationCount: statusView('iteration-count'),
            converged: statusView('converged'),
            iterationLimitReached: statusView('iteration-limit-reached')
          }
        }
      })
    );
    return {
      outputs: {
        positions: builder.upload('points', 'float32x2', inputs.positions),
        labels,
        responsibilities
      },
      update(current) {
        controls.write(
          getGPUEmbeddingMixtureParameterValues({regularization: current.regularization})
        );
      }
    };
  },
  async afterRun({outputs, read, upload}) {
    const [labelBytes, posteriorBytes] = await Promise.all([
      read(outputs.labels),
      read(outputs.responsibilities)
    ]);
    const labels = new Uint32Array(labelBytes.buffer, labelBytes.byteOffset, ROW_COUNT);
    const posterior = new Float32Array(
      posteriorBytes.buffer,
      posteriorBytes.byteOffset,
      ROW_COUNT * COMPONENT_COUNT
    );
    const probabilities = Float32Array.from(labels, (label, row) =>
      label === 0xffffffff ? NaN : posterior[row * COMPONENT_COUNT + 1]
    );
    return {labels, probabilities, colors: upload('component-one', 'float32', probabilities)};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a posterior',
    rest: [0.5, 0.47],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.selected);
      inputs.selected = row;
      const position = [inputs.positions[2 * row], inputs.positions[2 * row + 1]] as const;
      return {
        glyphs: [{shape: 'ring', at: position, radius: 0.027}],
        readout: !inputs.mask[row]
          ? 'Masked embedding'
          : extra
            ? `Label ${extra.labels[row]} · P(1) ${(100 * extra.probabilities[row]).toFixed(0)}%`
            : 'Fitting components'
      };
    }
  },
  draw({outputs, extra}) {
    const context = {
      layer: 'dots' as const,
      context: true,
      positions: outputs.positions,
      radius: 3
    };
    if (!extra) return [context];
    return [
      context,
      {
        layer: 'dots',
        positions: outputs.positions,
        values: extra.colors,
        radius: 4,
        ramp: 'diverging',
        range: [0, 1]
      }
    ];
  }
});
