// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSpatialInteractionGLM,
  getGPUSpatialInteractionGLMParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './spatial-interaction-glm.parameters';

const PLOT = [0.13, 0.31, 0.96, 0.83] as const;
const COUNT_RANGE = [0, 20] as const;
const CELL_LABELS = ['0, 0', '1, 0', '0, 1', '1, 1'];
const CELL_COUNT = CELL_LABELS.length;
const COVARIATE_COUNT = 2;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic trip counts for four pairs of binary covariates. Bars show observations and dots show fitted means. Negative binomial dispersion is fixed at 0.5.',
  createInputs({world}) {
    // Retain one copy of the headless fixture’s full-rank two-covariate design.
    const centers = CELL_LABELS.map((_, row) =>
      getChartWorldX(PLOT, world, (row + 0.5) / CELL_COUNT)
    );
    return {
      flows: Float32Array.of(4, 1, 2, 19),
      covariates: Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1),
      centers,
      index: createPointIndex(centers.flatMap(x => [x, 0])),
      selected: 0
    };
  },
  build(builder, inputs, values) {
    const family = values.family === 0 ? 'poisson' : 'negative-binomial';
    const flows = builder.upload('observed-flows', 'float32', inputs.flows);
    const predictions = builder.allocate('fitted-flows', 'float32', CELL_COUNT);
    const covariates = builder.upload('covariates', 'float32', inputs.covariates);
    const coefficientCount = COVARIATE_COUNT + 1;
    builder.graph.add(
      new GPUSpatialInteractionGLM({
        family,
        flows: flows.view,
        covariateCount: COVARIATE_COUNT,
        covariates: covariates.view,
        parameters: builder.upload(
          'parameters',
          'float32',
          getGPUSpatialInteractionGLMParameterValues(family, {
            dispersion: family === 'poisson' ? 0 : 0.5
          })
        ).view,
        maximumIterations: values.maximumIterations,
        output: {
          predictions: predictions.view,
          coefficients: builder.allocate('coefficients', 'float32', coefficientCount).view,
          coefficientStandardErrors: builder.allocate(
            'standard-errors',
            'float32',
            coefficientCount
          ).view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            validCount: builder.allocate('valid-count', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    const cellColumns = builder.upload(
      'cell-columns',
      'float32',
      Float32Array.of(0.5, 1.5, 2.5, 3.5)
    );
    return {outputs: {flows, predictions, cellColumns}};
  },
  rebuildOn: ['family', 'maximumIterations'],
  interaction: {
    kind: 'probe',
    hint: 'inspect fitted flow',
    rest: [PLOT[0] + (PLOT[2] - PLOT[0]) / (2 * CELL_COUNT), 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, 0, inputs.selected);
      inputs.selected = row;
      const fitted = peek(outputs.predictions)?.[row];
      const x = inputs.centers[row];
      const observed = inputs.flows[row];
      if (fitted === undefined || !Number.isFinite(fitted)) {
        return {readout: `Observed ${observed} trips`};
      }
      const y = (PLOT[1] + (PLOT[3] - PLOT[1]) * (fitted / COUNT_RANGE[1])) * world.height;
      return {
        glyphs: [{shape: 'ring', at: [x, y], radius: 0.035}],
        spotlight: null,
        readout: `Fit ${fitted.toFixed(1)} · observed ${observed} trips`
      };
    }
  },
  draw: ({outputs, theme, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: CELL_LABELS, title: 'Covariate pair'},
      y: {range: COUNT_RANGE, ticks: [0, 10, 20], title: 'Trips'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'chart',
        kind: 'bars',
        context: true,
        values: outputs.flows,
        range: COUNT_RANGE,
        rectangle: PLOT
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.predictions,
        xValues: outputs.cellColumns,
        xRange: [0, CELL_COUNT],
        range: COUNT_RANGE,
        rectangle: PLOT,
        color: [...theme.categories[0], 1],
        radius: 7
      },
      {layer: 'text', ...labels}
    ];
  }
});
