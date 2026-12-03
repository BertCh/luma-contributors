// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createGPUSensitivitySaltelliDesign,
  getGPUSensitivitySobolParameterValues,
  GPUSensitivityIndices
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './sensitivity-indices.parameters';

const SEED = [189, 77] as const;
const PARAMETERS = ['x1', 'x2', 'x3', 'x4'];
const TOTAL_PLOT = [0.08, 0.24, 0.47, 0.84] as const;
const CONFIDENCE_PLOT = [0.59, 0.24, 0.98, 0.84] as const;
const PLOTS = [TOTAL_PLOT, CONFIDENCE_PLOT];

export default defineOperationRun({
  parameters,
  caption: 'Ishigami model with an inactive fourth input. The right chart shows 95% half-widths.',
  createInputs({world}) {
    const centers = PLOTS.flatMap(plot =>
      PARAMETERS.map((_, index) => getChartWorldX(plot, world, (index + 0.5) / PARAMETERS.length))
    );
    return {centers, probe: createPointIndex(centers.flatMap(x => [x, 0])), selected: 0};
  },
  build(builder, _inputs, {baseSampleCount, resampleCount}) {
    const design = createGPUSensitivitySaltelliDesign({
      bounds: [
        [-Math.PI, Math.PI],
        [-Math.PI, Math.PI],
        [-Math.PI, Math.PI],
        [0, 1]
      ],
      baseSampleCount,
      seed: SEED
    });
    const {parameterCount, sampleCount, values} = design;
    const response = Float32Array.from({length: sampleCount}, (_, sampleIndex) => {
      const [first, second, third] = values.subarray(
        sampleIndex * parameterCount,
        sampleIndex * parameterCount + 3
      );
      return Math.sin(first) * (1 + 0.1 * third ** 4) + 7 * Math.sin(second) ** 2;
    });
    const firstOrder = builder.allocate('first-order', 'float32', parameterCount);
    const totalOrder = builder.allocate('total-order', 'float32', parameterCount);
    const totalOrderConfidence = builder.allocate('total-confidence', 'float32', parameterCount);
    builder.graph.add(
      new GPUSensitivityIndices({
        method: 'sobol',
        parameterCount,
        columnCount: 1,
        baseSampleCount,
        resampleCount,
        modelOutputs: builder.upload('model-outputs', 'float32', response).view,
        parameters: builder.upload('seed', 'uint32', getGPUSensitivitySobolParameterValues(SEED))
          .view,
        output: {
          firstOrder: firstOrder.view,
          totalOrder: totalOrder.view,
          totalOrderConfidence: totalOrderConfidence.view,
          firstOrderConfidence: builder.allocate('first-confidence', 'float32', parameterCount)
            .view,
          confidenceValidity: builder.allocate('confidence-validity', 'uint32', parameterCount)
            .view,
          validity: builder.allocate('validity', 'uint32', parameterCount).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {outputs: {firstOrder, totalOrder, totalOrderConfidence}};
  },
  rebuildOn: ['baseSampleCount', 'resampleCount'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a parameter',
    rest: [TOTAL_PLOT[0] + (TOTAL_PLOT[2] - TOTAL_PLOT[0]) / (2 * PARAMETERS.length), 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      inputs.selected = chooseSticky(inputs.probe, pointer.x, 0, inputs.selected);
      const parameter = inputs.selected % PARAMETERS.length;
      const first = peek(outputs.firstOrder)?.[parameter];
      const total = peek(outputs.totalOrder)?.[parameter];
      const confidence = peek(outputs.totalOrderConfidence)?.[parameter];
      return {
        spotlight: null,
        glyphs: PLOTS.map((plot, index) => {
          const x = inputs.centers[index * PARAMETERS.length + parameter];
          const halfWidth = ((plot[2] - plot[0]) * world.width * 0.4) / PARAMETERS.length;
          const y = world.height * plot[1];
          return {shape: 'line', from: [x - halfWidth, y], to: [x + halfWidth, y]};
        }),
        readout:
          first === undefined || total === undefined || confidence === undefined
            ? PARAMETERS[parameter]
            : `${PARAMETERS[parameter]} · ST ${total.toFixed(2)} ± ${confidence.toFixed(2)} · S1 ${first.toFixed(2)}`
      };
    }
  },
  draw: ({outputs, world}) =>
    [
      {plot: TOTAL_PLOT, values: outputs.totalOrder, maximum: 0.8, title: 'Total order'},
      {
        plot: CONFIDENCE_PLOT,
        values: outputs.totalOrderConfidence,
        maximum: 0.3,
        title: '95% half-width'
      }
    ].flatMap(({plot, values, maximum, title}) => {
      const range = [0, maximum] as const;
      const {grid, ...labels} = createChartAxes({
        rectangle: getChartRectangle(world, plot),
        x: {categories: PARAMETERS},
        y: {range, ticks: [0, maximum / 2, maximum], title}
      });
      return [
        {layer: 'text', ...grid},
        {layer: 'chart', kind: 'bars', values, range, rectangle: plot},
        {layer: 'text', ...labels}
      ];
    })
});
