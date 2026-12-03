// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCategoricalInferenceParameterValues,
  GPULocalCategoryConfiguration,
  GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {buildRows, uploadSpatialWeights} from '../../inputs';
import type {Point} from '../../interaction';
import {createPointIndex} from '../../pick';
import {parameters} from './local-category-configuration.parameters';

const CATEGORY_COUNT = 2;
const PAIR_COUNT = 3;
const CATEGORIES = Uint32Array.of(0, 0, 0, 0, 1, 1, 1, 1);
// Extend the headless triangle and leaf with two same-class paths. Some links exist in one direction only.
const NEIGHBORS = [[1, 2, 3, 4, 5, 6], [0, 2, 3, 4], [0, 3], [0, 1], [0, 5], [4, 6], [0, 7], [6]];
const EDGES = Uint32Array.from(
  NEIGHBORS.flatMap((neighbors, row) =>
    neighbors.flatMap(neighbor =>
      neighbor > row || !NEIGHBORS[neighbor].includes(row) ? [row, neighbor] : []
    )
  )
);

export default defineOperationRun({
  parameters,
  caption: 'Synthetic marks. Dot colors show local permutation p-values.',
  createInputs: ({world, pixelRows = 540}) => {
    const points: Point[] = [
      [0.51, 0.52],
      [0.3, 0.78],
      [0.17, 0.56],
      [0.31, 0.29],
      [0.63, 0.81],
      [0.83, 0.66],
      [0.7, 0.36],
      [0.86, 0.19]
    ].map(([x, y]) => [x * world.width, y]);
    const positions = Float32Array.from(points.flat());
    return {points, positions, index: createPointIndex(positions), dotRadius: 0.06 * pixelRows};
  },
  build(builder, inputs, values) {
    const rowCount = CATEGORIES.length;
    const settings = builder.allocate(
      'parameters',
      'uint32',
      GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH
    );
    const joinCounts = builder.allocate('join-counts', 'uint32', rowCount * PAIR_COUNT);
    const joinPValues = builder.allocate('join-p-values', 'float32', rowCount * PAIR_COUNT);
    const pValues = builder.allocate('p-values', 'float32', rowCount);
    const categories = builder.upload('categories', 'uint32', CATEGORIES);
    builder.graph.add(
      new GPULocalCategoryConfiguration({
        weights: uploadSpatialWeights(
          builder,
          buildRows(rowCount, row => NEIGHBORS[row].map(neighbor => [neighbor, 1]))
        ),
        categories: categories.view,
        categoryCount: CATEGORY_COUNT,
        permutationCount: values.permutationCount,
        parameters: settings.view,
        output: {joinCounts: joinCounts.view, joinPValues: joinPValues.view, pValues: pValues.view}
      })
    );
    return {
      outputs: {
        joinCounts,
        pValues,
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        edges: builder.upload('adjacency', 'uint32x2', EDGES)
      },
      update: current => settings.write(getGPUCategoricalInferenceParameterValues(current.seed, 17))
    };
  },
  rebuildOn: ['permutationCount'],
  buildCache: 3,
  interaction: {
    kind: 'probe',
    hint: 'inspect local joins',
    rest: [0.51, 0.48],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = inputs.index.nearest(pointer.x, pointer.y);
      const point = inputs.points[row];
      const counts = peek(outputs.joinCounts)?.subarray(row * PAIR_COUNT, (row + 1) * PAIR_COUNT);
      const probability = peek(outputs.pValues)?.[row];
      const category = CATEGORIES[row] === 0 ? 'A' : 'B';
      return {
        glyphs: [
          {shape: 'crosshair', at: point},
          ...NEIGHBORS[row].map(neighbor => ({
            shape: 'line' as const,
            from: point,
            to: inputs.points[neighbor]
          }))
        ],
        spotlight: null,
        readout: `row ${row + 1} (${category}) · AA/AB/BB ${counts?.join('/') ?? '…'} · p ${probability?.toPrecision(2) ?? '…'}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.pValues,
      radius: inputs.dotRadius,
      range: [0, 1]
    }
  ]
});
