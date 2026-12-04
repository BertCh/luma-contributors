// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatCameraParameterValues,
  GPUSplatTrainingProjection,
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {
  defineOperationRun,
  type ParameterValues,
  type RunBuilder,
  type RunInputContext
} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatDisplayKernel, DISPLAY_NO_DATA, formatFloat} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './gpu-splat-training-projection.parameters';

const IMAGE_WIDTH = 100;
const IMAGE_HEIGHT = 58;
const PRINCIPAL_POINT = [45, 29] as const;
const ELLIPSE_SEGMENTS = 48;
const STATUS_FIELDS = ['complete', 'invalidCount', 'approximation'] as const;

export function allocateTrainingProjectionStatus(builder: RunBuilder, id: string) {
  return allocateSplatStatus(builder, id, STATUS_FIELDS).views;
}

export function createTrainingProjectionInputs({world}: RunInputContext) {
  // Adapt the GPU fixture's two correlated covariances and rotated camera. The farther row comes first.
  return {
    world,
    positions: Float32Array.of(-4, -0.8, 4.4, -0.1, 0.45, 3.25),
    covariances: Float32Array.from([
      0.31, -0.045, 0.061, 0.24, -0.033, 0.37, 0.17, 0.036, -0.029, 0.25, 0.04, 0.31
    ]),
    appearance: Float32Array.of(0.1, 0.8, 0.4, -0.3, 0.7, 0.2, 0.1, 0.4)
  };
}

export function addTrainingProjection(
  builder: RunBuilder,
  inputs: ReturnType<typeof createTrainingProjectionInputs>,
  values: ParameterValues
) {
  const packCamera = ({focalLengthX, focalLengthY}: ParameterValues) =>
    getGPUSplatCameraParameterValues({
      kind: 'perspective',
      viewMatrix: [0.8, 0, -0.6, 0, 0, 1, 0, 0, 0.6, 0, 0.8, 0, -0.3, 0.2, 0.6, 1],
      focalLength: [focalLengthX, focalLengthY],
      principalPoint: PRINCIPAL_POINT,
      near: 0.5,
      far: 8
    });
  const positions = builder.upload('positions', 'float32x3', inputs.positions);
  const covariances = builder.upload('covariances', 'float32', inputs.covariances);
  const camera = builder.upload('camera', 'float32', packCamera(values));
  const appearance = builder.upload('appearance', 'float32x4', inputs.appearance);
  const splatCount = positions.length;
  const weights = builder.allocate(
    'projected-weights',
    'float32',
    splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH
  );
  const depths = builder.allocate('depths', 'float32', splatCount);
  const validity = builder.allocate('projection-validity', 'uint32', splatCount);
  const scene = {positions: positions.view, covariances: covariances.view, camera: camera.view};
  builder.graph.add(
    new GPUSplatTrainingProjection({
      ...scene,
      appearance: appearance.view,
      output: {
        weights: weights.view,
        depths: depths.view,
        validity: validity.view,
        status: allocateTrainingProjectionStatus(builder, 'projection')
      }
    })
  );
  return {
    scene,
    splatCount,
    weights,
    validity,
    update: (current: ParameterValues) => camera.write(packCamera(current))
  };
}

export default defineOperationRun({
  parameters,
  caption:
    'Two-standard-deviation outlines from projected covariance. The dot marks the principal point.',
  createInputs: createTrainingProjectionInputs,
  build(builder, inputs, values) {
    const {splatCount, weights, validity, update} = addTrainingProjection(builder, inputs, values);
    const horizontalScale = inputs.world.width / IMAGE_WIDTH;
    const verticalScale = inputs.world.height / IMAGE_HEIGHT;
    const principalPoint = builder.upload(
      'principal-point',
      'float32x2',
      Float32Array.of(
        PRINCIPAL_POINT[0] * horizontalScale,
        inputs.world.height - PRINCIPAL_POINT[1] * verticalScale
      )
    );
    const ellipses = builder.allocate(
      'ellipse-segments',
      'float32x4',
      splatCount * ELLIPSE_SEGMENTS
    );
    addSplatDisplayKernel(builder, {
      id: 'display-projection-ellipses',
      count: ellipses.length,
      bindings: {
        weights: {buffer: weights, type: 'f32', access: 'read'},
        validity: {buffer: validity, type: 'u32', access: 'read'},
        ellipses: {buffer: ellipses, type: 'f32', access: 'read_write'}
      },
      declarations: /* wgsl */ `
fn ellipsePoint(angle: f32, centre: vec2f, factor: vec3f) -> vec2f {
  let direction = 2.0 * vec2f(cos(angle), sin(angle));
  let pixel = centre + vec2f(factor.x * direction.x, dot(factor.yz, direction));
  return vec2f(pixel.x * ${formatFloat(horizontalScale)},
    ${formatFloat(inputs.world.height)} - pixel.y * ${formatFloat(verticalScale)});
}`,
      body: /* wgsl */ `
let splat = index / ${ELLIPSE_SEGMENTS}u;
let segment = index % ${ELLIPSE_SEGMENTS}u;
let word = weightsOffset + splat * ${GPU_SPLAT_TRAINING_WEIGHT_LENGTH}u;
var endpoints = vec4f(${DISPLAY_NO_DATA});
if (validity[validityOffset + splat] != 0u) {
  let centre = vec2f(weights[word + 4u], weights[word + 5u]);
  let factor = vec3f(exp(weights[word + 6u]), weights[word + 7u], exp(weights[word + 8u]));
  let angleStep = 6.28318530718 / ${formatFloat(ELLIPSE_SEGMENTS)};
  endpoints = vec4f(ellipsePoint(f32(segment) * angleStep, centre, factor),
    ellipsePoint(f32(segment + 1u) * angleStep, centre, factor));
}
let destination = ellipsesOffset + index * 4u;
ellipses[destination] = endpoints.x;
ellipses[destination + 1u] = endpoints.y;
ellipses[destination + 2u] = endpoints.z;
ellipses[destination + 3u] = endpoints.w;`
    });
    return {outputs: {principalPoint, ellipses}, update};
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust focal lengths',
    x: 'focalLengthX',
    y: 'focalLengthY',
    decorate({focalLengthX, focalLengthY}, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `focalLength ${focalLengthX} × ${focalLengthY} px`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'dots', positions: outputs.principalPoint, context: true, radius: 3},
    {layer: 'lines', segments: outputs.ellipses, radius: 1.8}
  ]
});
