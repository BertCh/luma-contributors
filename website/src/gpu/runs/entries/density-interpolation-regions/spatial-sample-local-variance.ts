// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSpatialSampleLocalVariance} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './spatial-sample-local-variance.parameters';

// Two groups of four observed sites, adapted from the GPU reference fixture.
const SITE_POSITIONS = [
  0.12, 0.64, 0.18, 0.79, 0.25, 0.6, 0.31, 0.73, 0.64, 0.6, 0.7, 0.78, 0.83, 0.7
];
const REST = [0.75, 0.46] as const;
const CHART_RECTANGLE = [0.12, 0.15, 0.88, 0.42] as const;
const VARIANCE_RANGE = [0, 10] as const;

export default defineOperationRun({
  parameters,
  createInputs: ({world}) => ({
    positions: Float32Array.from([...SITE_POSITIONS, REST[0], 1 - REST[1]], (value, index) =>
      index % 2 === 0 ? value * world.width : value
    ),
    responses: Float32Array.of(0, 0, 0, 0.25, 0.8, 0.8, 0.8, 1.5),
    probabilities: new Float32Array(8)
  }),
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const responses = builder.upload('values', 'float32', inputs.responses);
    const probabilities = builder.allocate('inclusion-probabilities', 'float32', responses.length);
    const variance = builder.allocate('variance', 'float32', 1);
    const validity = builder.allocate('validity', 'uint32', 1);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    builder.graph.add(
      new GPUSpatialSampleLocalVariance({
        positions: positions.view,
        values: responses.view,
        inclusionProbabilities: probabilities.view,
        output: {
          variance: variance.view,
          validity: validity.view,
          status: {invalidCount: invalidCount.view}
        }
      })
    );
    return {
      outputs: {positions, responses, variance, validity, invalidCount},
      update(values) {
        inputs.responses[inputs.responses.length - 1] = values.values;
        positions.write(inputs.positions);
        responses.write(inputs.responses);
        probabilities.write(inputs.probabilities.fill(values.inclusionProbabilities));
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move sampled site',
    rest: REST,
    resolve(pointer, {inputs, outputs, world, peek}) {
      const x = Math.fround(Math.max(0.07 * world.width, Math.min(0.93 * world.width, pointer.x)));
      const y = Math.fround(Math.max(0.48, Math.min(0.9, pointer.y)));
      const rowOffset = inputs.positions.length - 2;
      const rerun = inputs.positions[rowOffset] !== x || inputs.positions[rowOffset + 1] !== y;
      inputs.positions[rowOffset] = x;
      inputs.positions[rowOffset + 1] = y;
      const variance = peek(outputs.variance)?.[0];
      const validity = peek(outputs.validity)?.[0];
      const invalidCount = peek(outputs.invalidCount)?.[0];
      let readout = 'Estimating design variance';
      if (validity === 1 && variance !== undefined)
        readout = `Design variance ${variance.toFixed(2)}`;
      if (validity === 0)
        readout = invalidCount ? `Invalid sites ${invalidCount}` : 'Variance unavailable';
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: [x, y]}],
        readout
      };
    }
  },
  draw: ({outputs, world, theme}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, CHART_RECTANGLE),
      y: {title: 'Design variance', range: VARIANCE_RANGE, ticks: [0, 5, 10]}
    });
    return [
      {
        layer: 'dots',
        context: true,
        positions: outputs.positions,
        values: outputs.responses,
        range: [-0.5, 2],
        radius: 5
      },
      {layer: 'text', ...grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.variance,
        range: VARIANCE_RANGE,
        rectangle: CHART_RECTANGLE,
        color: [...theme.categories[0], 1]
      },
      {layer: 'text', ...labels}
    ];
  },
  caption: 'Design variance for a synthetic survey stratum with eight observed sites.'
});
