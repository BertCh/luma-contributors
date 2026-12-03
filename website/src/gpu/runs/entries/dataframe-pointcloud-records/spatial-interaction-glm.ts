// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSpatialInteractionGLM,
  getGPUSpatialInteractionGLMParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './spatial-interaction-glm.parameters';

const PLOT = [0.13, 0.31, 0.96, 0.83] as const;
const COUNT_RANGE = [0, 24] as const;
const CELL_LABELS = ['0, 0', '1, 0', '0, 1', '1, 1'];
const CELL_COUNT = CELL_LABELS.length;
const COVARIATE_COUNT = 2;
const OBSERVED_FLOWS = [4, 1, 2, 19] as const;
const SLOTS_PER_PAIR = 4;
const OBSERVED_SLOT = 1;
const FITTED_SLOT = 2;
const PLOT_SLOT_COUNT = CELL_COUNT * SLOTS_PER_PAIR;

function flowHeight(count: number): number {
  return PLOT[1] + ((PLOT[3] - PLOT[1]) * count) / COUNT_RANGE[1];
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic trip counts for four pairs of binary covariates. Drag a muted observation bar to update the blue fitted means. Negative binomial dispersion is fixed at 0.5.',
  createInputs({world}) {
    // Retain one copy of the headless fixture’s full-rank two-covariate design.
    const centers = CELL_LABELS.map((_, row) =>
      getChartWorldX(PLOT, world, (row * SLOTS_PER_PAIR + OBSERVED_SLOT + 0.5) / PLOT_SLOT_COUNT)
    );
    return {
      flows: Float32Array.from(OBSERVED_FLOWS),
      covariates: Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1),
      centers,
      index: createPointIndex(centers.flatMap(x => [x, 0])),
      selected: 0
    };
  },
  build(builder, inputs, values) {
    const family = values.family === 0 ? 'poisson' : 'negative-binomial';
    const flows = builder.allocate('observed-flows', 'float32', CELL_COUNT);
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
    // The two series share an axis. Unused slots leave a gap between adjacent covariate pairs.
    const observedBars = builder.allocate('observed-bars', 'float32', PLOT_SLOT_COUNT);
    const fittedBars = builder.allocate('fitted-bars', 'float32', PLOT_SLOT_COUNT);
    const observedValues = new Float32Array(PLOT_SLOT_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-fitted-flows',
          operation: 'SpatialInteractionGLMDisplay',
          invocationCount: CELL_COUNT,
          bindings: [
            {name: 'predictions', view: predictions.view, type: 'f32', access: 'read'},
            {name: 'fittedBars', view: fittedBars.view, type: 'f32', access: 'read_write'}
          ],
          body: /* wgsl */ `
let slot = index * ${SLOTS_PER_PAIR}u + ${FITTED_SLOT}u;
fittedBars[fittedBarsOffset + slot] = predictions[predictionsOffset + index];`
        })
      ]
    });
    return {
      outputs: {predictions, observedBars, fittedBars},
      update() {
        for (let row = 0; row < CELL_COUNT; row++) {
          observedValues[row * SLOTS_PER_PAIR + OBSERVED_SLOT] = inputs.flows[row];
        }
        flows.write(inputs.flows);
        observedBars.write(observedValues);
      }
    };
  },
  rebuildOn: ['family', 'maximumIterations'],
  interaction: {
    kind: 'drag',
    hint: 'adjust observed trips',
    rest: ({inputs, world}) => [inputs.centers[0] / world.width, 1 - flowHeight(OBSERVED_FLOWS[0])],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, 0, inputs.selected);
      const {v} = getChartPosition(PLOT, world, pointer.x, pointer.y);
      const observed = Math.round(v * COUNT_RANGE[1]);
      const rerun = row !== inputs.selected || observed !== inputs.flows[row];
      if (rerun) {
        inputs.flows[inputs.selected] = OBSERVED_FLOWS[inputs.selected];
        inputs.flows[row] = observed;
        inputs.selected = row;
      }
      const fitted = peek(outputs.predictions)?.[row];
      return {
        rerun,
        glyphs: [{shape: 'dot', at: [inputs.centers[row], flowHeight(observed) * world.height]}],
        readout:
          !rerun && fitted !== undefined && Number.isFinite(fitted)
            ? `Observed ${observed} · fit ${fitted.toFixed(1)}`
            : `Observed ${observed} trips`
      };
    }
  },
  draw: ({outputs, theme, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: CELL_LABELS, title: 'Covariate pair'},
      y: {range: COUNT_RANGE, ticks: [0, 8, 16, 24], title: 'Trips'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'chart',
        kind: 'bars',
        context: true,
        values: outputs.observedBars,
        range: COUNT_RANGE,
        rectangle: PLOT,
        color: [...theme.muted, 0.75]
      },
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.fittedBars,
        range: COUNT_RANGE,
        rectangle: PLOT,
        color: [...theme.categories[0], 1]
      },
      {layer: 'text', ...labels}
    ];
  }
});
