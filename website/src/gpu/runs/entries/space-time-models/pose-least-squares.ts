// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUPoseLeastSquares,
  getGPUPoseLeastSquaresParameterValues
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './pose-least-squares.parameters';

const OBSERVATION_COUNT = 8;
const STEP_LENGTH = 6;

/** Apply the rotation vector and translation, then project into the normalized image. */
function projectPose(positions: Float32Array, step: ArrayLike<number>): Float32Array {
  const rotationX = step[0];
  const rotationY = step[1];
  const rotationZ = step[2];
  const angle = Math.hypot(rotationX, rotationY, rotationZ);
  const sinc = angle === 0 ? 1 : Math.sin(angle) / angle;
  const halfSinc = angle === 0 ? 1 : Math.sin(angle / 2) / (angle / 2);
  const cosineTerm = (halfSinc * halfSinc) / 2;
  const projections = new Float32Array(2 * OBSERVATION_COUNT);
  for (let row = 0; row < OBSERVATION_COUNT; row++) {
    const positionX = positions[3 * row];
    const positionY = positions[3 * row + 1];
    const positionZ = positions[3 * row + 2];
    const crossX = rotationY * positionZ - rotationZ * positionY;
    const crossY = rotationZ * positionX - rotationX * positionZ;
    const crossZ = rotationX * positionY - rotationY * positionX;
    const nextX =
      positionX + sinc * crossX + cosineTerm * (rotationY * crossZ - rotationZ * crossY) + step[3];
    const nextY =
      positionY + sinc * crossY + cosineTerm * (rotationZ * crossX - rotationX * crossZ) + step[4];
    const nextZ =
      positionZ + sinc * crossZ + cosineTerm * (rotationX * crossY - rotationY * crossX) + step[5];
    projections[2 * row] = nextX / nextZ;
    projections[2 * row + 1] = nextY / nextZ;
  }
  return projections;
}

function getImagePoints(projections: Float32Array, width: number): Float32Array {
  const scale = 0.9 * Math.min(1, width);
  return projections.map((value, index) =>
    index % 2 === 0 ? width / 2 + value * scale : 0.53 - value * scale
  );
}

function getResidualSegments(first: Float32Array, second: Float32Array): Float32Array {
  const segments = new Float32Array(4 * OBSERVATION_COUNT);
  for (let row = 0; row < OBSERVATION_COUNT; row++) {
    segments.set(first.subarray(2 * row, 2 * row + 2), 4 * row);
    segments.set(second.subarray(2 * row, 2 * row + 2), 4 * row + 2);
  }
  return segments;
}

export default defineOperationRun({
  parameters,
  caption: 'One pose update fits eight synthetic image observations, including one outlier.',
  createInputs({world}) {
    // The coupled headless fixture spans several depths and moves one observation off target.
    const cameraPositions = Float32Array.of(
      -1,
      -0.5,
      2,
      0.5,
      -1,
      2.25,
      1,
      0.5,
      2.75,
      -0.75,
      1,
      3,
      -0.5,
      -0.5,
      4,
      0.75,
      -0.25,
      4.5,
      0.25,
      1,
      3.5,
      -1,
      0.25,
      4.25
    );
    const observations = projectPose(cameraPositions, [0.03, -0.025, 0.04, 0.12, -0.08, 0.16]);
    observations[0] += 0.24;
    observations[1] -= 0.17;
    const initialProjections = projectPose(cameraPositions, new Float32Array(STEP_LENGTH));
    const initialPoints = getImagePoints(initialProjections, world.width);
    const observedPoints = getImagePoints(observations, world.width);
    return {cameraPositions, observations, initialPoints, observedPoints, width: world.width};
  },
  build(builder, inputs) {
    const cameraPositions = builder.upload('camera-positions', 'float32x3', inputs.cameraPositions);
    const observations = builder.upload('observations', 'float32x2', inputs.observations);
    const mask = builder.upload('mask', 'uint32', new Uint32Array(OBSERVATION_COUNT).fill(1));
    const damping = builder.allocate('damping', 'float32', 1);
    const parameterBuffer = builder.allocate('parameters', 'float32', 4);
    const step = builder.allocate('step', 'float32', STEP_LENGTH);
    const diagnostics = builder.allocate('diagnostics', 'float32x4', 1);
    const flags = builder.allocate('flags', 'uint32', 1);
    builder.graph.add(
      new GPUPoseLeastSquares({
        batchCount: 1,
        observationCount: OBSERVATION_COUNT,
        cameraPositions: cameraPositions.view,
        observations: observations.view,
        mask: mask.view,
        damping: damping.view,
        parameters: parameterBuffer.view,
        output: {step: step.view, diagnostics: diagnostics.view, flags: flags.view}
      })
    );
    return {
      outputs: {
        step,
        initialPoints: builder.upload('initial-points', 'float32x2', inputs.initialPoints),
        observedPoints: builder.upload('observed-points', 'float32x2', inputs.observedPoints),
        initialResiduals: builder.upload(
          'initial-residuals',
          'float32x4',
          getResidualSegments(inputs.initialPoints, inputs.observedPoints)
        )
      },
      update(values) {
        damping.write(Float32Array.of(values.damping));
        parameterBuffer.write(
          getGPUPoseLeastSquaresParameterValues({huberScale: values.huberScale})
        );
      }
    };
  },
  async afterRun({inputs, outputs, upload, read}) {
    const bytes = await read(outputs.step);
    const step = new Float32Array(bytes.buffer, bytes.byteOffset, STEP_LENGTH);
    const retainedPoints = getImagePoints(projectPose(inputs.cameraPositions, step), inputs.width);
    return {
      retainedPoints: upload('retained-points', 'float32x2', retainedPoints),
      retainedResiduals: upload(
        'retained-residuals',
        'float32x4',
        getResidualSegments(retainedPoints, inputs.observedPoints)
      )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'tune pose update',
    x: 'damping',
    y: 'huberScale',
    decorate: ({damping, huberScale}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Damping ${damping.toFixed(3)} · Huber ${huberScale.toFixed(2)}`
    })
  }),
  draw: ({outputs, extra}) => [
    {layer: 'lines', segments: outputs.initialResiduals, context: true, alpha: 0.45},
    {
      layer: 'dots',
      positions: outputs.initialPoints,
      context: true,
      radius: 3,
      color: [0.52, 0.58, 0.66, 1]
    },
    {layer: 'lines', segments: extra.retainedResiduals, color: [0.18, 0.62, 0.81, 0.75]},
    {layer: 'dots', positions: extra.retainedPoints, radius: 3, color: [0.18, 0.62, 0.81, 1]},
    {
      layer: 'dots',
      positions: outputs.observedPoints,
      context: true,
      radius: 2,
      color: [0.83, 0.54, 0.14, 1]
    }
  ]
});
