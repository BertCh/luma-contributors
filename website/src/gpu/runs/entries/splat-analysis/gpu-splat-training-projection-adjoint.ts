// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatTrainingProjectionAdjoint,
  GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './gpu-splat-training-projection-adjoint.parameters';
import {
  addTrainingProjection,
  allocateTrainingProjectionStatus,
  createTrainingProjectionInputs
} from './gpu-splat-training-projection';

const CHART_RECTANGLE = [0.13, 0.25, 0.95, 0.91] as const;
const GRADIENT_RANGE = [-24, 24] as const;
const CAMERA_TERMS = ['Rx', 'Ry', 'Rz', 'Tx', 'Ty', 'Tz', 'fx', 'fy', 'cx', 'cy'];

export default defineOperationRun({
  parameters,
  caption:
    'Camera derivatives of a fixed illustrative screen-space and depth loss. R is rotation and T is translation.',
  createInputs: createTrainingProjectionInputs,
  build(builder, inputs, values) {
    const {scene, splatCount, validity, update} = addTrainingProjection(builder, inputs, values);
    // Use the gradient-check fixture's two source rows, with smaller covariance adjoints for display.
    const projectedGradients = builder.upload(
      'screen-adjoints',
      'float32',
      Float32Array.of(
        0,
        0,
        0,
        0,
        -0.34,
        0.12,
        -0.019,
        0.031,
        0.028,
        0,
        0,
        0,
        0,
        0.21,
        -0.31,
        0.045,
        -0.022,
        0.011
      )
    );
    const depthAdjoints = builder.upload('depth-adjoints', 'float32', Float32Array.of(-0.47, 0.73));
    const gradients = builder.allocate(
      'scene-gradients',
      'float32',
      splatCount * GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH
    );
    const cameraGradients = builder.allocate(
      'camera-gradients',
      'float32',
      GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH
    );
    const cameraTermPositions = builder.upload(
      'camera-term-positions',
      'float32',
      Float32Array.from(CAMERA_TERMS, (_, index) => (index + 0.5) / CAMERA_TERMS.length)
    );
    builder.graph.add(
      new GPUSplatTrainingProjectionAdjoint({
        ...scene,
        projectionValidity: validity.view,
        projectedGradients: projectedGradients.view,
        depthAdjoints: depthAdjoints.view,
        output: {
          gradients: gradients.view,
          cameraGradients: cameraGradients.view,
          status: allocateTrainingProjectionStatus(builder, 'adjoint')
        }
      })
    );
    return {outputs: {cameraGradients, cameraTermPositions}, update};
  },
  interaction: bindAxes<unknown, {cameraGradients: RunBuffer<'float32'>}>(parameters, {
    kind: 'pad',
    hint: 'adjust focal lengths',
    x: 'focalLengthX',
    y: 'focalLengthY',
    decorate({focalLengthX, focalLengthY}, pointer, {outputs, peek}) {
      const camera = peek(outputs.cameraGradients);
      const focals = `fx ${focalLengthX} · fy ${focalLengthY} px`;
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: camera ? `${focals} · Tx ${camera[3].toFixed(2)}` : focals
      };
    }
  }),
  draw: ({outputs, world}) => {
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, CHART_RECTANGLE),
      x: {categories: CAMERA_TERMS},
      y: {range: GRADIENT_RANGE},
      references: [{value: 0}]
    });
    return [
      {layer: 'text', ...axes.grid, context: true},
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.cameraGradients,
        xValues: outputs.cameraTermPositions,
        radius: 4.5,
        rectangle: CHART_RECTANGLE,
        range: GRADIENT_RANGE,
        ramp: 'diverging'
      },
      {layer: 'text', labels: axes.labels, rules: axes.rules}
    ];
  }
});
