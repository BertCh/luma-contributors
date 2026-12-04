// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DEPTH_ODOMETRY_PARAMETER_COUNT,
  DEPTH_ODOMETRY_TRANSFORM_LENGTH,
  getGPUDepthOdometryParameterValues,
  GPUDepthOdometry,
  type GPUDepthOdometryFrame,
  type GPUDepthOdometryIntrinsics
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './depth-odometry.parameters';

type Point = readonly [number, number, number];
type World = {width: number; height: number};
const GRID = {width: 64, height: 60};
const FIRST_INTRINSICS = {
  focalLengthX: 32,
  focalLengthY: 40,
  principalPointX: 31.25,
  principalPointY: 30.25
};
const SECOND_INTRINSICS = {
  focalLengthX: 44,
  focalLengthY: 36,
  principalPointX: 30.75,
  principalPointY: 32.25
};
const KNOWN_POSE = [0, -1, 0, 0.5, 1, 0, 0, -0.25, 0, 0, 1, 0.5];
const ORIGIN_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

function projectFrame(points: readonly Point[], intrinsics: GPUDepthOdometryIntrinsics) {
  const coordinates = new Float32Array(2 * points.length);
  const depth = new Float32Array(GRID.width * GRID.height);
  const validity = new Uint32Array(depth.length);
  points.forEach(([x, y, z], row) => {
    coordinates[2 * row] = intrinsics.principalPointX + (intrinsics.focalLengthX * x) / z;
    coordinates[2 * row + 1] = intrinsics.principalPointY + (intrinsics.focalLengthY * y) / z;
    const cell =
      Math.round(coordinates[2 * row + 1]) * GRID.width + Math.round(coordinates[2 * row]);
    depth[cell] = z;
    validity[cell] = 1;
  });
  return {coordinates, depth, validity};
}

function createScene(world: World) {
  // The GPU spec's cuboid and rolled, translated camera, with two mismatches at the centroid.
  const firstPoints: Point[] = [];
  for (const x of [-1, 1]) {
    for (const y of [-0.75, 0.75]) {
      for (const z of [4, 6]) firstPoints.push([x, y, z]);
    }
  }
  firstPoints.push([0, 0, 5], [0, 0, 5], [0, 1.75, 7]);
  const secondPoints = firstPoints.map(
    ([x, y, z], row): Point => [0.5 - y + (row === 8 ? 0.24 : row === 9 ? 1 : 0), x - 0.25, z + 0.5]
  );
  const first = projectFrame(firstPoints, FIRST_INTRINSICS);
  const second = projectFrame(secondPoints.reverse(), SECOND_INTRINSICS);
  const count = firstPoints.length;
  const missingColumn = Math.round(first.coordinates[2 * (count - 1)]);
  const missingRow = Math.round(first.coordinates[2 * (count - 1) + 1]);
  first.validity[missingRow * GRID.width + missingColumn] = 0;
  return {first, second, count, world};
}

/** Project the camera's image plane into the origin camera's XY plane for display. */
function getCameraOutline(pose: ArrayLike<number>, world: World, size: number) {
  const scale = 0.48 * Math.min(world.width, world.height);
  const project = (x: number, y: number) => [
    0.35 * world.width +
      scale * (pose[0] * (x - pose[3]) + pose[4] * (y - pose[7]) - pose[8] * pose[11]),
    0.65 * world.height -
      scale * (pose[1] * (x - pose[3]) + pose[5] * (y - pose[7]) - pose[9] * pose[11])
  ];
  const center = project(0, 0);
  const topLeft = project(-size, -size);
  const topRight = project(size, -size);
  const bottom = project(0, size);
  return Float32Array.of(
    ...topLeft,
    ...topRight,
    ...topRight,
    ...bottom,
    ...bottom,
    ...topLeft,
    ...center,
    ...project(size, 0)
  );
}

export default defineOperationRun({
  parameters,
  createInputs: ({world}) => createScene(world),
  build(builder, inputs) {
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const frame = (side: 'first' | 'second'): GPUDepthOdometryFrame => ({
      grid: GRID,
      coordinates: builder.upload(`${side}-coordinates`, 'float32', inputs[side].coordinates).view,
      depth: {
        id: `${side}-depth`,
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: builder.upload(`${side}-depth`, 'float32', inputs[side].depth).view
        },
        validity: builder.upload(`${side}-depth-mask`, 'uint32', inputs[side].validity).view
      }
    });
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      DEPTH_ODOMETRY_PARAMETER_COUNT
    );
    const path = builder.allocate('path', 'float32', DEPTH_ODOMETRY_TRANSFORM_LENGTH);
    const pathValidity = builder.allocate('path-validity', 'uint32', 1);
    const inlierCount = builder.allocate('inlier-count', 'uint32', 1);
    const drift = builder.allocate('drift', 'float32', 2);
    const leftRows = Uint32Array.from({length: inputs.count}, (_, row) => row);
    const rightRows = Uint32Array.from(leftRows, row => inputs.count - 1 - row);
    builder.graph.add(
      new GPUDepthOdometry({
        first: frame('first'),
        second: frame('second'),
        matches: {
          leftRows: builder.upload('left-rows', 'uint32', leftRows).view,
          rightRows: builder.upload('right-rows', 'uint32', rightRows).view,
          status: {
            count: builder.upload('match-count', 'uint32', Uint32Array.of(inputs.count)).view
          }
        },
        parameters: parameterBuffer.view,
        knownPose: builder.upload('known-pose', 'float32', Float32Array.from(KNOWN_POSE)).view,
        output: {
          relativeTransform: builder.allocate(
            'relative-transform',
            'float32',
            DEPTH_ODOMETRY_TRANSFORM_LENGTH
          ).view,
          validity: scalar('relative-validity'),
          inlierCount: inlierCount.view,
          path: {transform: path.view, validity: pathValidity.view},
          drift: {values: drift.view, validity: scalar('drift-validity')},
          status: {
            complete: scalar('complete'),
            invalidCount: scalar('invalid-count'),
            inputIncomplete: scalar('input-incomplete'),
            approximation: scalar('approximation')
          }
        }
      })
    );
    return {
      outputs: {
        origin: builder.upload(
          'origin-outline',
          'float32x4',
          getCameraOutline(ORIGIN_POSE, inputs.world, 0.14)
        ),
        known: builder.upload(
          'known-outline',
          'float32x4',
          getCameraOutline(KNOWN_POSE, inputs.world, 0.32)
        ),
        path,
        pathValidity,
        inlierCount,
        drift
      },
      update: values =>
        parameterBuffer.write(
          getGPUDepthOdometryParameterValues({
            first: FIRST_INTRINSICS,
            second: {...SECOND_INTRINSICS, focalLengthX: values['second.focalLengthX']},
            inlierRadius: values.inlierRadius
          })
        )
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [poseBytes, validityBytes] = await Promise.all([
      read(outputs.path),
      read(outputs.pathValidity)
    ]);
    if (new Uint32Array(validityBytes.buffer, validityBytes.byteOffset, 1)[0] === 0) return null;
    const pose = new Float32Array(
      poseBytes.buffer,
      poseBytes.byteOffset,
      DEPTH_ODOMETRY_TRANSFORM_LENGTH
    );
    return upload('estimated-outline', 'float32x4', getCameraOutline(pose, inputs.world, 0.23));
  },
  interaction: bindAxes<
    unknown,
    {inlierCount: RunBuffer<'uint32'>; drift: RunBuffer<'float32'>},
    RunBuffer<'float32x4'> | null
  >(parameters, {
    kind: 'pad',
    hint: 'adjust fit and calibration',
    x: 'inlierRadius',
    y: 'second.focalLengthX',
    decorate: ({inlierRadius}, pointer, {outputs, peek}) => {
      const inliers = peek(outputs.inlierCount)?.[0];
      const drift = peek(outputs.drift)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          drift !== undefined && Number.isFinite(drift)
            ? `${inliers ?? '–'} inliers · drift ${drift.toFixed(2)} m`
            : `inlierRadius ${inlierRadius.toFixed(2)} m${inliers === 0 ? ' · no fit' : ''}`
      };
    }
  }),
  draw: ({outputs, extra, theme}) => [
    {layer: 'lines', segments: outputs.origin, context: true},
    {layer: 'lines', segments: outputs.known, color: [...theme.categories[1], 1], context: true},
    ...(extra
      ? [
          {
            layer: 'lines' as const,
            segments: extra,
            radius: 4,
            color: [...theme.categories[0], 1] as const
          }
        ]
      : []),
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.inlierCount,
      range: [0, 11],
      rectangle: [0.16, 0.11, 0.84, 0.27],
      color: [...theme.categories[0], 1]
    }
  ],
  caption: 'Estimated and reference camera outlines. The bar shows the number of inlier matches.'
});
