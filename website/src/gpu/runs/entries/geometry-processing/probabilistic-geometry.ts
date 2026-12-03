// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUProbabilisticGeometry} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import type {Point} from '../../interaction';
import {getRasterCellCenter} from '../../pick';
import {parameters} from './probabilistic-geometry.parameters';

const COLUMNS = 56;
const ROWS = 36;
const PAIR_COUNT = COLUMNS * ROWS;
const REFERENCE_STANDARD_DEVIATION = 0.05;
const REST = [0.5, 0.5] as const;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic planar pairs. Color shows the probability of lying within the radius.',
  createInputs({world}) {
    // Adapt the headless distance case: each grid cell supplies one mean in an aligned pair.
    const bounds = [0, 0, world.width, world.height] as const;
    const points = new Float32Array(PAIR_COUNT * 2);
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        points.set(
          getRasterCellCenter(COLUMNS, ROWS, bounds, column, row),
          (row * COLUMNS + column) * 2
        );
      }
    }
    return {points, reference: [world.width * REST[0], world.height * (1 - REST[1])] as Point};
  },
  build(builder, inputs) {
    const otherPoints = builder.allocate('other-points', 'float32x2', PAIR_COUNT);
    const standardDeviation = builder.allocate('standard-deviation', 'float32', PAIR_COUNT);
    const radii = builder.allocate('radii', 'float32', PAIR_COUNT);
    const probability = builder.allocate('probability', 'float32', PAIR_COUNT);
    builder.graph.add(
      new GPUProbabilisticGeometry({
        points: builder.upload('points', 'float32x2', inputs.points).view,
        standardDeviation: standardDeviation.view,
        spatialContext: {coordinateSpace: 'planar', metric: 'native'},
        predicate: {
          kind: 'distance',
          otherPoints: otherPoints.view,
          otherStandardDeviation: builder.upload(
            'other-standard-deviation',
            'float32',
            new Float32Array(PAIR_COUNT).fill(REFERENCE_STANDARD_DEVIATION)
          ).view,
          radii: radii.view
        },
        output: {
          probability: probability.view,
          probabilityInterval: builder.allocate('probability-interval', 'float32x2', PAIR_COUNT)
            .view,
          validity: builder.allocate('validity', 'uint32', PAIR_COUNT).view,
          status: {
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
          }
        }
      })
    );
    const referencePoints = new Float32Array(PAIR_COUNT * 2);
    const deviations = new Float32Array(PAIR_COUNT);
    const thresholds = new Float32Array(PAIR_COUNT);
    return {
      outputs: {otherPoints, probability},
      update(values) {
        for (let pair = 0; pair < PAIR_COUNT; pair++)
          referencePoints.set(inputs.reference, pair * 2);
        otherPoints.write(referencePoints);
        standardDeviation.write(deviations.fill(values.standardDeviation));
        radii.write(thresholds.fill(values.radii));
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move reference point',
    rest: REST,
    resolve(pointer, {inputs, values}) {
      const at: Point = [pointer.x, pointer.y];
      const rerun = at[0] !== inputs.reference[0] || at[1] !== inputs.reference[1];
      inputs.reference = at;
      return {
        rerun,
        glyphs: [
          {shape: 'ring', at, radius: values.radii, dashed: true},
          {shape: 'crosshair', at}
        ],
        readout: `Radius ${values.radii.toFixed(2)} · σ ${values.standardDeviation.toFixed(2)}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.otherPoints, count: 1, radius: 4},
    {
      layer: 'raster',
      values: outputs.probability,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1],
      smoothing: true
    }
  ]
});
