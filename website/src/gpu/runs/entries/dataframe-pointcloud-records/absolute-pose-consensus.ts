// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ABSOLUTE_POSE_PARAMETER_LENGTH,
  ABSOLUTE_POSE_TRANSFORM_LENGTH,
  GPUAbsolutePoseConsensus,
  getGPUAbsolutePoseConsensusParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './absolute-pose-consensus.parameters';

const IMAGE_WIDTH = 840;
const IMAGE_HEIGHT = 520;
const ROW_COUNT = 81;
const CAMERA = {focalLengthX: 620, focalLengthY: 600, principalPointX: 420, principalPointY: 260};
const FIT_COLOR = [0.25, 0.68, 1, 1] as const;
const REJECTED_COLOR = [1, 0.53, 0.24, 1] as const;

type Outputs = {
  observations: RunBuffer<'float32x2'>;
  transform: RunBuffer<'float32'>;
  inliers: RunBuffer<'uint32'>;
  inlierCount: RunBuffer<'uint32'>;
};

function project(
  source: Float32Array,
  row: number,
  transform: ArrayLike<number>,
  focalLengthX: number
) {
  const [sourceX, sourceY, sourceZ] = source.subarray(row * 3, row * 3 + 3);
  const cameraCoordinate = (offset: number) =>
    transform[offset] * sourceX +
    transform[offset + 1] * sourceY +
    transform[offset + 2] * sourceZ +
    transform[offset + 3];
  const depth = cameraCoordinate(8);
  return [
    CAMERA.principalPointX + (focalLengthX * transform[12] * cameraCoordinate(0)) / depth,
    CAMERA.principalPointY + (CAMERA.focalLengthY * transform[12] * cameraCoordinate(4)) / depth,
    depth
  ];
}

function createInputs({
  random,
  world,
  seed
}: {
  random: () => number;
  world: {width: number};
  seed: number;
}) {
  // As in the headless P3P fixture, project noncoplanar points through a known rigid pose.
  const sineYaw = Math.sin(0.31);
  const cosineYaw = Math.cos(0.31);
  const sinePitch = Math.sin(-0.27);
  const cosinePitch = Math.cos(-0.27);
  const trueTransform = [
    cosineYaw,
    -sineYaw * cosinePitch,
    sineYaw * sinePitch,
    0.6,
    sineYaw,
    cosineYaw * cosinePitch,
    -cosineYaw * sinePitch,
    -1.6,
    0,
    sinePitch,
    cosinePitch,
    2,
    1
  ];
  const source = new Float32Array(ROW_COUNT * 3);
  const target = new Float32Array(ROW_COUNT * 2);
  const observations = new Float32Array(target.length);
  const displayScale = 0.9 * Math.min(world.width / IMAGE_WIDTH, 1 / IMAGE_HEIGHT);
  const toWorld = (pixelX: number, pixelY: number) =>
    [
      world.width / 2 + (pixelX - CAMERA.principalPointX) * displayScale,
      0.5 - (pixelY - CAMERA.principalPointY) * displayScale
    ] as const;
  for (let row = 0; row < ROW_COUNT; row++) {
    source.set([7 * random() - 3.5, 4 * random() - 2, 4 + 8 * random()], row * 3);
    const [pixelX, pixelY] = project(source, row, trueTransform, CAMERA.focalLengthX);
    const angle = 2 * Math.PI * random();
    const error = row % 4 === 0 ? 65 + 75 * random() : 1 + 17 * random();
    const observedX = pixelX + error * Math.cos(angle);
    const observedY = pixelY + error * Math.sin(angle);
    target.set([observedX, observedY], row * 2);
    observations.set(toWorld(observedX, observedY), row * 2);
  }
  return {source, target, observations, displayScale, seed, toWorld};
}

type Inputs = ReturnType<typeof createInputs>;
type Extra = {
  fitted: RunBuffer<'float32x2'>;
  rejected: RunBuffer<'float32x2'> | null;
  residuals: RunBuffer<'float32x4'>;
} | null;

export default defineOperationRun<Inputs, Outputs, Extra>({
  parameters,
  caption:
    'P3P fits a camera from synthetic 3D points and noisy pixel matches. Blue dots show reprojections. Lines link them to observed pixels, with rejected observations in orange.',
  createInputs,
  build(builder, inputs) {
    const source = builder.upload('source', 'float32x3', inputs.source);
    const target = builder.upload('target', 'float32x2', inputs.target);
    const parameterBuffer = builder.allocate(
      'pose-parameters',
      'uint32',
      ABSOLUTE_POSE_PARAMETER_LENGTH
    );
    const transform = builder.allocate('transform', 'float32', ABSOLUTE_POSE_TRANSFORM_LENGTH);
    const inliers = builder.allocate('inliers', 'uint32', ROW_COUNT);
    const inlierCount = builder.allocate('inlier-count', 'uint32', 1);
    builder.graph.add(
      new GPUAbsolutePoseConsensus({
        mode: 'p3p',
        source: source.view,
        target: target.view,
        parameters: parameterBuffer.view,
        hypothesisCount: 48,
        maximumIterations: 8,
        output: {
          transform: transform.view,
          inliers: inliers.view,
          inlierCount: inlierCount.view,
          truncatedCost: builder.allocate('truncated-cost', 'float32', 1).view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        observations: builder.upload('observations', 'float32x2', inputs.observations),
        transform,
        inliers,
        inlierCount
      },
      update: values =>
        parameterBuffer.write(
          getGPUAbsolutePoseConsensusParameterValues('p3p', {
            camera: {...CAMERA, focalLengthX: values.focalLengthX},
            inlierThreshold: values.inlierThreshold,
            correspondenceCount: ROW_COUNT,
            seed: inputs.seed
          })
        )
    };
  },
  async afterRun({inputs, outputs, values, upload}) {
    const [transformBytes, inlierBytes] = await Promise.all([
      outputs.transform.buffer.readAsync(),
      outputs.inliers.buffer.readAsync()
    ]);
    const transform = new Float32Array(
      transformBytes.buffer,
      transformBytes.byteOffset,
      ABSOLUTE_POSE_TRANSFORM_LENGTH
    );
    if (!Number.isFinite(transform[12])) return null;
    const inliers = new Uint32Array(inlierBytes.buffer, inlierBytes.byteOffset, ROW_COUNT);
    const fitted: number[] = [];
    const rejected: number[] = [];
    const residuals: number[] = [];
    for (let row = 0; row < ROW_COUNT; row++) {
      const [pixelX, pixelY, depth] = project(inputs.source, row, transform, values.focalLengthX);
      const observedX = inputs.observations[row * 2];
      const observedY = inputs.observations[row * 2 + 1];
      if (!inliers[row]) rejected.push(observedX, observedY);
      if (depth <= 0 || !Number.isFinite(pixelX) || !Number.isFinite(pixelY)) continue;
      const [projectedX, projectedY] = inputs.toWorld(pixelX, pixelY);
      fitted.push(projectedX, projectedY);
      residuals.push(observedX, observedY, projectedX, projectedY);
    }
    return {
      fitted: upload('fitted-pixels', 'float32x2', Float32Array.from(fitted)),
      rejected: rejected.length
        ? upload('rejected-pixels', 'float32x2', Float32Array.from(rejected))
        : null,
      residuals: upload('pixel-residuals', 'float32x4', Float32Array.from(residuals))
    };
  },
  interaction: bindAxes<Inputs, Outputs>(parameters, {
    kind: 'pad',
    hint: 'focal length and cutoff',
    x: 'focalLengthX',
    y: 'inlierThreshold',
    decorate: (values, pointer, {inputs, outputs, peek}) => {
      const count = peek(outputs.inlierCount)?.[0];
      return {
        glyphs: [
          {shape: 'crosshair', at: [pointer.x, pointer.y], size: 5},
          {
            shape: 'ring',
            at: [pointer.x, pointer.y],
            radius: values.inlierThreshold * inputs.displayScale
          }
        ],
        readout: `focalLengthX ${values.focalLengthX}px · inlierThreshold ${values.inlierThreshold}px${count === undefined ? '' : ` · ${count}/${ROW_COUNT} inliers`}`
      };
    }
  }),
  draw: ({outputs, extra}) => [
    {layer: 'dots', positions: outputs.observations, context: true, radius: 4},
    ...(extra
      ? [
          {layer: 'lines' as const, segments: extra.residuals, color: FIT_COLOR, alpha: 0.42},
          {layer: 'dots' as const, positions: extra.fitted, color: FIT_COLOR, radius: 2.8}
        ]
      : []),
    ...(extra?.rejected
      ? [{layer: 'dots' as const, positions: extra.rejected, color: REJECTED_COLOR, radius: 3.1}]
      : [])
  ]
});
