// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSpatialSyntheticControl,
  getGPUSpatialSyntheticControlParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './spatial-synthetic-control.parameters';

const UNIT_COUNT = 3;
const PERIOD_COUNT = 8;
const TREATED_UNIT_ROW = 1;
const PLOT = [0.1, 0.24, 0.94, 0.9] as const;
const OUTCOME_RANGE = [0, 24] as const;

export default defineOperationRun({
  parameters,
  caption: 'Illustrative panel with observed (muted) and synthetic (bright) outcomes.',
  createInputs: ({world}) => ({
    world,
    // Extend the headless fixture's two-donor panel to make the fit window adjustable.
    outcomes: Float32Array.from(
      [
        [0, 0, 0, 0, 3, 4, 5, 6],
        [1, 2, 1.25, 1.75, 15, 17, 19, 21],
        [4, 0, 6, 5, 7, 8, 10, 12]
      ].flat()
    )
  }),
  rebuildOn: ['preTreatmentPeriodCount', 'maximumIterations'],
  build(builder, {outcomes, world}, values) {
    const treatedStart = TREATED_UNIT_ROW * PERIOD_COUNT;
    const observed = builder.upload(
      'observed',
      'float32',
      outcomes.subarray(treatedStart, treatedStart + PERIOD_COUNT)
    );
    const counterfactual = builder.allocate('counterfactual', 'float32', PERIOD_COUNT);
    const effects = builder.allocate('effects', 'float32', PERIOD_COUNT);
    const pValue = builder.allocate('p-value', 'float32', 1);
    const complete = builder.allocate('complete', 'uint32', 1);
    const boundaryX = getChartWorldX(
      PLOT,
      world,
      (values.preTreatmentPeriodCount - 0.5) / (PERIOD_COUNT - 1)
    );
    const boundary = builder.upload(
      'intervention',
      'float32x4',
      Float32Array.of(boundaryX, PLOT[1] * world.height, boundaryX, PLOT[3] * world.height)
    );
    builder.graph.add(
      new GPUSpatialSyntheticControl({
        unitCount: UNIT_COUNT,
        periodCount: PERIOD_COUNT,
        treatedUnitRow: TREATED_UNIT_ROW,
        preTreatmentPeriodCount: values.preTreatmentPeriodCount,
        maximumIterations: values.maximumIterations,
        outcomes: builder.upload('outcomes', 'float32', outcomes).view,
        parameters: builder.upload(
          'parameters',
          'float32',
          getGPUSpatialSyntheticControlParameterValues()
        ).view,
        output: {
          weights: builder.allocate('weights', 'float32', UNIT_COUNT).view,
          counterfactual: counterfactual.view,
          effects: effects.view,
          fitErrors: builder.allocate('fit-errors', 'float32x2', UNIT_COUNT).view,
          placeboStatistics: builder.allocate('placebo-statistics', 'float32', UNIT_COUNT).view,
          pValue: pValue.view,
          validity: builder.allocate('validity', 'uint32', UNIT_COUNT).view,
          status: {
            complete: complete.view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
          }
        }
      })
    );
    return {outputs: {observed, counterfactual, effects, pValue, complete, boundary}};
  },
  draw: ({outputs, world}) => {
    const rectangle = getChartRectangle(world, PLOT);
    const axes = createChartAxes({
      rectangle,
      x: {range: [1, PERIOD_COUNT], ticks: [1, 4, 8], title: 'Period'},
      y: {range: OUTCOME_RANGE, ticks: [0, 8, 16, 24], title: 'Outcome'}
    });
    return [
      {layer: 'text', ...axes.grid},
      {layer: 'lines', segments: outputs.boundary, context: true},
      {
        layer: 'chart',
        kind: 'line',
        values: outputs.observed,
        range: OUTCOME_RANGE,
        rectangle,
        context: true
      },
      {
        layer: 'chart',
        kind: 'line',
        values: outputs.counterfactual,
        range: OUTCOME_RANGE,
        rectangle
      },
      {layer: 'text', ...axes}
    ];
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect the gap',
    rest: [PLOT[0] + (PLOT[2] - PLOT[0]) * (5 / (PERIOD_COUNT - 1)), 0.5],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const {u} = getChartPosition(PLOT, world, pointer.x, pointer.y);
      const period = Math.round(u * (PERIOD_COUNT - 1));
      const effect = peek(outputs.effects)?.[period];
      const pValue = peek(outputs.pValue)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const phase = period < values.preTreatmentPeriodCount ? 'pre' : 'post';
      const gap = effect === undefined ? '…' : effect.toFixed(2);
      const inference =
        complete === undefined
          ? 'placebo p …'
          : complete && pValue !== undefined
            ? `placebo p ${pValue.toFixed(2)}`
            : 'placebo ranking incomplete';
      const x = getChartWorldX(PLOT, world, period / (PERIOD_COUNT - 1));
      const observed = inputs.outcomes[TREATED_UNIT_ROW * PERIOD_COUNT + period];
      const getPlotY = (outcome: number) =>
        (PLOT[1] + (outcome / OUTCOME_RANGE[1]) * (PLOT[3] - PLOT[1])) * world.height;
      const observedPoint = [x, getPlotY(observed)] as const;
      const syntheticPoint = [x, getPlotY(observed - (effect ?? 0))] as const;
      return {
        glyphs:
          effect === undefined || !Number.isFinite(effect)
            ? [{shape: 'curtain', x}]
            : [
                {shape: 'dot', at: observedPoint},
                {shape: 'dot', at: syntheticPoint},
                {shape: 'line', from: observedPoint, to: syntheticPoint}
              ],
        readout: `Period ${period + 1} (${phase}) · gap ${gap} · ${inference}`
      };
    }
  }
});
