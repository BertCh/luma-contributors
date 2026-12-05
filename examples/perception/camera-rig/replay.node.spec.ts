// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {ReplayPipeline, type Track} from './src/pipeline';
import {GPU_MULTI_CAMERA_VISIBILITY} from '../../../modules/analysis/src/pointcloud-analysis/multi-camera-association/index';
import {
  GPU_POSE_RECORD_LAYOUT,
  transformPosePoint
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  getGPUCameraRigFrameStampValues,
  getGPUCameraRigFramesParameterValues
} from '../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {RigHistory, trackTrailSegments} from './src/queries';
import {
  BACKGROUND_LABEL,
  CAMERAS,
  DEFAULT_GOAL,
  FRAME_COUNT,
  IMAGE,
  MAP,
  ROUTE_SOURCE,
  cameraToWorld,
  dot,
  viewAToViewB,
  worldToCamera
} from './src/scene';
import {
  CLOCK_EPOCH_MICROSECONDS,
  getReplayFrameInputs,
  makeSynchronizer,
  replayAt,
  replayWindows
} from './src/synchronization';
import {
  oracleCostField,
  oracleFrameFriction,
  oracleFrameZeroFriction,
  oracleTrace
} from './rig-oracle';

it('refuses invalid replay inputs before selecting a frame', () => {
  expect(() => new ReplayPipeline({} as Device, CAMERAS.slice(0, 3))).toThrow(
    /camera-rig.*cameras.*4 rows/
  );
  expect(
    () =>
      new ReplayPipeline(
        {} as Device,
        Array.from({length: 7}, () => CAMERAS[0])
      )
  ).toThrow(/camera-rig cameras\.length.*2.*6/);
  expect(() => replayWindows(-1)).toThrow(/camera-rig.*frame.*0.*119/);
  expect(() => replayWindows(FRAME_COUNT)).toThrow(/camera-rig.*frame.*0.*119/);
  expect(() => makeSynchronizer(-0.1)).toThrow(/camera-rig.*toleranceMilliseconds.*0/);
  expect(() => makeSynchronizer(Infinity)).toThrow(/camera-rig.*toleranceMilliseconds.*finite/);
  expect(() => makeSynchronizer(43)).toThrow(/camera-rig.*toleranceMilliseconds.*41/);
});

it('publishes the rig tick even when all capture stamps are missing', () => {
  const synchronizer = makeSynchronizer();
  const selected = replayAt(synchronizer, 18);
  const first = getReplayFrameInputs(18, selected);
  expect([...first.availability]).toEqual([0, 0, 1, 0]);
  expect([...first.frameStamp]).toEqual([18, 0, 1_600_000, 0]);
  expect([...first.sourceStamps]).toEqual([
    0xffffffff, 0xffffffff, 0, 0, 0xffffffff, 0xffffffff, 0, 0, 18, 0, 1_651_000, 0, 0xffffffff,
    0xffffffff, 0, 0
  ]);
  const missing = getReplayFrameInputs(30, replayAt(synchronizer, 30, selected));
  expect([...missing.availability]).toEqual([0, 0, 0, 0]);
  expect([...missing.frameStamp]).toEqual([30, 0, 2_600_000, 0]);
  expect([...missing.sourceStamps]).toEqual(
    Array.from({length: 4}, () => [0xffffffff, 0xffffffff, 0, 0]).flat()
  );
});

it('applies both signs of hardware offset and preserves stale, dropped and skew evidence', () => {
  const synchronizer = makeSynchronizer();
  const starting = replayAt(synchronizer, 0);
  expect(starting.cameras.map(camera => camera.status)).toEqual([
    'fresh',
    'fresh',
    'fresh',
    'fresh'
  ]);
  expect(
    starting.cameras.map(camera => 'skewMicroseconds' in camera && camera.skewMicroseconds)
  ).toEqual([0n, 0n, 0n, 0n]);
  expect(
    starting.cameras.map(camera => 'frame' in camera && camera.frame.timestampMicroseconds)
  ).toEqual([118000, 75000, 142000, 67000]);
  const repeated = synchronizer.synchronize(
    CLOCK_EPOCH_MICROSECONDS + 5000,
    replayWindows(0),
    starting
  );
  expect(repeated.cameras.map(camera => camera.status)).toEqual([
    'stale',
    'stale',
    'stale',
    'stale'
  ]);
  expect([...getGPUCameraRigFramesParameterValues(repeated)]).toEqual([0, 0, 0, 0]);
  expect([...getGPUCameraRigFrameStampValues(repeated).subarray(0, 4)]).toEqual([0, 0, 118000, 0]);
  expect(
    repeated.cameras.map(camera => 'ageMicroseconds' in camera && camera.ageMicroseconds)
  ).toEqual([5000n, 5000n, 5000n, 5000n]);
  expect(replayAt(synchronizer, 8).cameras[2]).toMatchObject({
    status: 'out-of-tolerance',
    skewMicroseconds: 31000n
  });
  expect(replayAt(synchronizer, 10).cameras[3]).toEqual({cameraId: 'West', status: 'dropped'});
  expect(replayAt(synchronizer, 11).cameras[3].status).toBe('fresh');
});

it('packs source-to-target poses as 12 row-major words', () => {
  const first = CAMERAS[0];
  const second = CAMERAS[1];
  expect(dot(first.forward, first.down)).toBeCloseTo(0, 10);
  expect(dot(first.right, first.right)).toBeCloseTo(1, 10);
  const pose = cameraToWorld(first);
  expect(pose).toHaveLength(GPU_POSE_RECORD_LAYOUT.wordCount);
  expect(transformPosePoint(pose, [0, 0, 0])).toEqual(first.origin.map(Math.fround));
  const world = [0.25, -1.5, 0.4] as const;
  const inFirst = worldToCamera(first, [...world]);
  const inSecond = worldToCamera(second, [...world]);
  const transform = viewAToViewB(first, second);
  for (let row = 0; row < 3; row++) {
    const base = row * 4;
    const actual =
      transform[base] * inFirst[0] +
      transform[base + 1] * inFirst[1] +
      transform[base + 2] * inFirst[2] +
      transform[base + 3];
    expect(actual).toBeCloseTo(inSecond[row], 5);
  }
  expect(IMAGE.column).toBe(31.5);
  expect(IMAGE.row).toBe(23.5);
});

it('publishes synchronizer geometry in the optical frame of camera zero', () => {
  const [anchor, east] = makeSynchronizer().cameras;
  expect(anchor.cameraToRig).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);
  const inRig = transformPosePoint(east.cameraToRig, [0, 0, 0]);
  const inWorld = transformPosePoint(cameraToWorld(CAMERAS[0]), inRig);
  for (const [axis, expected] of CAMERAS[1].origin.entries()) {
    expect(inWorld[axis]).toBeCloseTo(expected, 5);
  }
});

it('distinguishes axial ray depth, reversed faces, floors and misses on a hand-checkable scene', () => {
  const near = {minimum: [-1, -1, 1], maximum: [1, 1, 2], label: 0} as const;
  const patch = {
    minimum: [...near.minimum] as [number, number, number],
    maximum: [...near.maximum] as [number, number, number],
    label: near.label
  };
  expect(oracleTrace([0, 0, 4], [0.25, 0, -1], [patch])).toEqual({depth: 2, label: 0});
  expect(oracleTrace([0, 0, 4], [1, 0, -1], [patch])).toEqual({depth: 4, label: 3});
  expect(oracleTrace([0, 0, 4], [0, 0, 1], [patch])).toEqual({depth: 0, label: BACKGROUND_LABEL});
});

it('checks a mixed-cardinal and diagonal route against a closed form and leaves barriers unreachable', () => {
  const friction = new Float32Array(MAP.width * MAP.height).fill(NaN);
  friction[0] = 1;
  friction[MAP.width + 1] = 1;
  friction[MAP.width + 2] = 1;
  friction[3 * MAP.width] = 1;
  const distances = oracleCostField(friction, 0);
  expect(distances[MAP.width + 2]).toBeCloseTo(0.75 * (Math.SQRT2 + 1), 8);
  expect(distances[3 * MAP.width]).toBe(Infinity);
});

it('finds the fixed startup destination from the frame-zero camera rays', () => {
  const evidence = oracleFrameZeroFriction();
  expect(evidence[ROUTE_SOURCE]).toBe(1);
  expect(evidence[DEFAULT_GOAL]).toBe(1);
  expect(Number.isFinite(oracleCostField(evidence, ROUTE_SOURCE)[DEFAULT_GOAL])).toBe(true);
});

it('finds a one-cell route from the South-only capture rays', () => {
  // The two adjacent cells at row 3 are in the unobstructed foreground of South.
  const source = 10 + 3 * MAP.width;
  const goal = 9 + 3 * MAP.width;
  const evidence = oracleFrameFriction([{camera: CAMERAS[2], timeMilliseconds: 1509}]);
  expect(evidence[source]).toBe(1);
  expect(evidence[goal]).toBe(1);
  expect(oracleCostField(evidence, source)[goal]).toBe(MAP.cellSize);
});

it('bounds history by generation and frame and splits trails at unmeasured poses', () => {
  const history = new RigHistory();
  const replayGeneration = Symbol();
  const append = (frame: number, measured = true, occluded = false) => {
    const tracks: Track[] = [
      {
        id: 1,
        position: [measured ? frame : frame - 1, 2, 3],
        missedFrames: measured ? 0 : 1,
        measured,
        views: [
          occluded
            ? GPU_MULTI_CAMERA_VISIBILITY.centerOccluded
            : GPU_MULTI_CAMERA_VISIBILITY.unavailable
        ]
      }
    ];
    history.push({replayGeneration, frame, tracks});
  };
  append(0);
  append(1);
  append(2, false, true);
  append(3);
  append(4);
  append(5, false);
  append(7);
  append(8);
  const atFour = history.samples(1, {frame: 4, replayGeneration});
  expect(atFour.map(sample => sample.frame)).toEqual([0, 1, 2, 3, 4]);
  expect(atFour[2]).toMatchObject({visibility: 'occluded', position: null});
  const atEight = history.samples(1, {frame: 8, replayGeneration});
  expect(atEight[5]).toMatchObject({visibility: 'missing', position: null});
  expect(trackTrailSegments(atEight)).toEqual([
    [
      [0, 2, 3],
      [1, 2, 3]
    ],
    [
      [3, 2, 3],
      [4, 2, 3]
    ],
    [
      [7, 2, 3],
      [8, 2, 3]
    ]
  ]);
  expect(history.samples(1, {frame: 8, replayGeneration: Symbol()})).toEqual([]);
});
