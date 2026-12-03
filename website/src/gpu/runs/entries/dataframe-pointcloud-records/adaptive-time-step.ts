// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAdaptiveTimeStepParameterValues,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  GPUAdaptiveTimeStep
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './adaptive-time-step.parameters';

const CELL_COUNT = 48;
const MAXIMUM_STEPS = 16;
const FIELD_PLOT = [0.14, 0.57, 0.95, 0.94] as const;
const STEP_PLOT = [0.14, 0.18, 0.95, 0.44] as const;
const FIELD_RANGE = [0, 1.1] as const;
const STEP_RANGE = [0, 0.125] as const;

export default defineOperationRun({
  parameters,
  caption: 'The muted line is the initial pulse. The bars show the durations the GPU accepted.',
  createInputs: () =>
    Float32Array.from({length: CELL_COUNT}, (_, cell) => (cell >= 7 && cell < 15 ? 1 : 0)),
  build(builder, field) {
    const initialValues = builder.upload('initial-values', 'float32', field);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH
    );
    const values = builder.allocate('values', 'float32', field.length);
    const acceptedTimeSteps = builder.allocate('accepted-time-steps', 'float32', MAXIMUM_STEPS);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUAdaptiveTimeStep({
        initialValues: initialValues.view,
        parameters: controls.view,
        maximumSteps: MAXIMUM_STEPS,
        maximumIterations: 40,
        output: {
          values: values.view,
          acceptedTimeSteps: acceptedTimeSteps.view,
          status: {
            stepCount: status('step-count'),
            rejectionCount: status('rejection-count'),
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached'),
            retryLimitReached: status('retry-limit-reached'),
            validity: status('validity'),
            approximation: status('approximation')
          }
        }
      })
    );
    return {
      outputs: {initialValues, values, acceptedTimeSteps},
      update: ({maximumTimeStep, errorTolerance}) =>
        controls.write(
          getGPUAdaptiveTimeStepParameterValues({
            cellCrossingRate: 8,
            maximumTimeStep,
            errorTolerance
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'cap and tolerance',
    x: 'maximumTimeStep',
    y: 'errorTolerance',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs, world}) => {
    const {grid: fieldGrid, ...fieldLabels} = createChartAxes({
      rectangle: getChartRectangle(world, FIELD_PLOT),
      y: {range: FIELD_RANGE, ticks: [0, 1], title: 'Scalar field'}
    });
    const {grid: stepGrid, ...stepLabels} = createChartAxes({
      rectangle: getChartRectangle(world, STEP_PLOT),
      y: {range: STEP_RANGE, ticks: [0, 0.125], title: 'Accepted duration (s)'}
    });
    return [
      {layer: 'text', context: true, ...fieldGrid},
      {
        layer: 'chart',
        kind: 'line',
        values: outputs.initialValues,
        context: true,
        range: FIELD_RANGE,
        rectangle: FIELD_PLOT
      },
      {layer: 'text', ...stepGrid},
      {
        layer: 'chart',
        kind: 'line',
        values: outputs.values,
        range: FIELD_RANGE,
        rectangle: FIELD_PLOT
      },
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.acceptedTimeSteps,
        range: STEP_RANGE,
        rectangle: STEP_PLOT
      },
      {layer: 'text', ...fieldLabels},
      {layer: 'text', ...stepLabels}
    ];
  }
});
