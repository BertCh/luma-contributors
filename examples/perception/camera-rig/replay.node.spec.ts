// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {ReplayPipeline, type RigSnapshot, type Track} from './src/pipeline';
import {
  GPU_MULTI_CAMERA_TRACK_LAYOUT,
  GPU_MULTI_CAMERA_VISIBILITY
} from '../../../modules/analysis/src/pointcloud-analysis/multi-camera-association/index';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  transformPosePoint
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  getGPUCameraRigFrameStampValues,
  getGPUCameraRigFramesParameterValues
} from '../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {RigHistory, rigQuery, trackTrailSegments} from './src/queries';
import {pointForCell} from './src/display';
import {RigResources} from './src/resources';
import {createNullWebGPUDevice} from '../../../modules/analysis/src/testing/gpu-contributor-test-utils';
import {
  BACKGROUND_LABEL,
  CAMERAS,
  CLASS_NAME,
  DEFAULT_GOAL,
  FRAME_COUNT,
  IMAGE,
  MAP,
  PIXELS,
  PINHOLE_RECORD,
  getBoxes,
  ray,
  ROUTE_SOURCE,
  cameraToWorld,
  dot,
  viewAToViewB,
  worldToCamera,
  type Position
} from './src/scene';
import {
  CLOCK_EPOCH_MICROSECONDS,
  getReplayFrameInputs,
  makeSynchronizer,
  replayAt,
  replayWindows
} from './src/synchronization';
import {
  oracleCameraCoordinates,
  oracleCostField,
  oracleFrameEvidence,
  oracleRay,
  oracleReplayVoxel,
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

it('keeps camera axes and transform direction over seeded, asymmetric positions', () => {
  let seed = 12658;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  for (let testCase = 0; testCase < 24; testCase++) {
    const first = CAMERAS[testCase % 4];
    const second = CAMERAS[(testCase + 1 + (testCase % 3)) % 4];
    const column = -0.5 + 64 * random();
    const row = -0.5 + 48 * random();
    const axial = 0.5 + random() * 7;
    const expectedRay = oracleRay(first, column, row);
    const actualRay = ray(first, column, row);
    // Float64 ray evaluation has four sums or products on values below 2 on each axis.
    actualRay.forEach((value, axis) =>
      expect(Math.abs(value - expectedRay[axis])).toBeLessThan(16 * Number.EPSILON)
    );
    const world = first.origin.map(
      (origin, axis) => origin + axial * expectedRay[axis]
    ) as Position;
    const local = [((column - 31.5) * axial) / 45, ((row - 23.5) * axial) / 45, axial] as const;
    const expected = oracleCameraCoordinates(second, world);
    // Four packed pose coefficients, with encoded input and pose compositions, over
    // translations below 12 m. 32 terms × 12 m × the binary32 unit roundoff.
    const poseError = 32 * 12 * 2 ** -24;
    for (const actual of [
      worldToCamera(second, world),
      transformPosePoint(viewAToViewB(first, second), local)
    ]) {
      actual.forEach((value, axis) =>
        expect(Math.abs(value - expected[axis])).toBeLessThan(poseError)
      );
    }
  }
});

it('locates occupied footprints in frame 81 and enumerates West’s partial cart support', () => {
  expect(pointForCell(75)).toEqual([2.625, -2.625, 0.1]);
  expect(pointForCell(166)).toEqual([-1.125, 1.875, 0.1]);
  const ordinal = 80;
  const selection = replayAt(makeSynchronizer(), ordinal);
  const captures = selection.cameras.flatMap((entry, index) =>
    entry.status === 'fresh'
      ? [{camera: CAMERAS[index], timeMilliseconds: entry.frame.source / 1000}]
      : []
  );
  expect(captures.map(({camera}) => camera.name)).toEqual(['North', 'East', 'South', 'West']);
  const evidence = oracleFrameEvidence(captures);
  const interior = (cell: number) => cell % 16 > 0 && cell % 16 < 15 && cell >= 16 && cell < 240;
  const compare = (left: number, right: number) => left - right;
  expect([...evidence.structureCells].filter(interior).sort(compare)).toEqual([
    103, 104, 119, 120, 135, 136, 151, 152
  ]);
  // At this phase the cart footprints are in columns 10–11 by rows 4–5
  // and columns 5–6 by rows 10–11. The central partition is the 2×4 rectangle above.
  expect(evidence.cartCells.map(cells => [...cells].sort(compare))).toEqual([
    [74, 75, 90, 91],
    [165, 166, 181, 182]
  ]);
  const occupied = [...evidence.occupied.keys()].filter(
    cell => interior(cell) && evidence.occupied[cell] > 0
  );
  expect(occupied).toEqual([
    74, 75, 90, 91, 103, 104, 119, 120, 135, 136, 151, 152, 165, 166, 181, 182
  ]);
  for (const cell of occupied) {
    const signedEvidence = 2 * evidence.occupied[cell] - evidence.free[cell];
    if (evidence.structureCells.has(cell)) expect(signedEvidence).toBeGreaterThan(8);
    else expect(signedEvidence).toBeLessThan(-8);
  }
  const west = CAMERAS[3];
  const box = getBoxes(1576.333);
  const partial = Array.from({length: PIXELS}, (_, pixel) => pixel).filter(
    pixel =>
      oracleTrace(west.origin, oracleRay(west, pixel % 64, Math.floor(pixel / 64)), box).label === 1
  );
  expect(partial).toEqual([915, 979, 1043, 1108, 1172, 1236, 1300]);
  expect(oracleTrace(west.origin, oracleRay(west, 22, 16), box).label).toBe(4);
});

it('distinguishes unavailable captures from rejected resident query calibration', async () => {
  const device = new NullDevice({});
  const resources = new RigResources(device);
  try {
    const selection = replayAt(makeSynchronizer(), 0);
    const snapshot: RigSnapshot = {
      frame: 0,
      replayGeneration: Symbol(),
      selection,
      tracks: [],
      trackComplete: true,
      trackCount: 0,
      centreDistance: null,
      mapFrame: 0,
      mapComplete: true
    };
    const calibrationComplete = resources.column(
      'test-rig-complete',
      'uint32',
      1,
      Uint32Array.of(0)
    );
    const cameraInputComplete = resources.column(
      'test-camera-complete',
      'uint32',
      4,
      Uint32Array.of(1, 1, 1, 1)
    );
    const startupCameraToRig = Float32Array.from(
      CAMERAS.flatMap(camera => [...viewAToViewB(camera, CAMERAS[0])])
    );
    const cameraToRig = resources.column(
      'test-camera-to-rig',
      'float32',
      startupCameraToRig.length,
      startupCameraToRig
    );
    const pinholes = Float32Array.from(CAMERAS.flatMap(() => [...PINHOLE_RECORD]));
    const intrinsics = resources.column('test-pinhole', 'float32', pinholes.length, pinholes);
    const pipeline: ReplayPipeline = Object.assign(Object.create(ReplayPipeline.prototype), {
      cameras: CAMERAS,
      startupCameraToRig,
      residentSnapshot: snapshot,
      columns: {calibrationComplete, cameraInputComplete, cameraToRig, intrinsics}
    });
    Object.defineProperty(pipeline, 'device', {
      get() {
        throw new Error('Reached the GPU query');
      }
    });
    const query = rigQuery(pipeline, snapshot, new RigHistory());
    const request = {
      name: 'locateInView',
      arguments: {point: {x: 30, y: 36, view: 'North'}, viewB: 'East'}
    } as const;
    const invalid = {
      value: {point: null, visibility: 'invalid'},
      status: {complete: 0, inputIncomplete: 1}
    };
    const dropped = {...snapshot, frame: 30, selection: replayAt(makeSynchronizer(), 30)};
    Object.assign(pipeline, {residentSnapshot: dropped});
    await expect(
      rigQuery(pipeline, dropped, new RigHistory()).dispatch(request)
    ).resolves.toMatchObject({...invalid, value: {point: null, visibility: 'no-depth'}});
    Object.assign(pipeline, {residentSnapshot: snapshot});
    await expect.soft(query.dispatch(request)).resolves.toMatchObject(invalid);
    calibrationComplete.buffer.write(Uint32Array.of(1));
    for (const certificates of [Uint32Array.of(0, 1, 1, 1), Uint32Array.of(1, 2, 1, 1)]) {
      cameraInputComplete.buffer.write(certificates);
      await expect.soft(query.dispatch(request)).resolves.toMatchObject(invalid);
    }
    cameraInputComplete.buffer.write(Uint32Array.of(1, 1, 1, 1));
    // The rig and both camera certificates are intact, but East's rotation has rank zero.
    cameraToRig.buffer.write(new Float32Array(GPU_POSE_RECORD_LAYOUT.wordCount), 48);
    await expect.soft(query.dispatch(request)).resolves.toMatchObject(invalid);
    cameraToRig.buffer.write(startupCameraToRig);
    const {wordCount, fx} = GPU_PINHOLE_RECORD_LAYOUT;
    intrinsics.buffer.write(Float32Array.of(0), (wordCount + fx) * 4);
    await expect.soft(query.dispatch(request)).resolves.toMatchObject(invalid);
    intrinsics.buffer.write(pinholes);
    const readPoses = vi.spyOn(cameraToRig.buffer, 'readAsync');
    const readPinholes = vi.spyOn(intrinsics.buffer, 'readAsync');
    try {
      await expect(query.dispatch(request)).rejects.toThrow('Reached the GPU query');
      expect(readPoses.mock.calls).toEqual([[]]);
      expect(readPinholes.mock.calls).toEqual([[]]);
      expect((await readPoses.mock.results[0].value).byteLength).toBe(192);
      expect((await readPinholes.mock.results[0].value).byteLength).toBe(64);
    } finally {
      readPoses.mockRestore();
      readPinholes.mockRestore();
    }
    await expect(
      query.dispatch({...request, arguments: {...request.arguments, viewB: 'North'}})
    ).rejects.toThrow('Select two different cameras');
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('clears every reconstruction word and expires queries immediately on reset', async () => {
  const device = new NullDevice({});
  const resources = new RigResources(device);
  try {
    const count = 32 * 32 * 12;
    const columns = {
      tsdf: resources.column('test-volume', 'float32', count, new Float32Array(count).fill(-0.25)),
      tsdfWeights: resources.column(
        'test-weights',
        'float32',
        count,
        new Float32Array(count).fill(1)
      ),
      tsdfValidity: resources.column(
        'test-validity',
        'uint32',
        count,
        new Uint32Array(count).fill(1)
      )
    };
    const snapshot: RigSnapshot = {
      frame: 0,
      replayGeneration: Symbol(),
      selection: replayAt(makeSynchronizer(), 0),
      tracks: [],
      trackComplete: true,
      trackCount: 1,
      centreDistance: null,
      mapFrame: 0,
      mapComplete: true
    };
    const pipeline: ReplayPipeline = Object.assign(Object.create(ReplayPipeline.prototype), {
      resources,
      columns,
      residentSnapshot: snapshot
    });
    const query = rigQuery(pipeline, snapshot, new RigHistory());
    const request = {name: 'count', arguments: {class: CLASS_NAME}} as const;
    await expect(query.dispatch(request)).resolves.toMatchObject({value: 1, status: {complete: 1}});
    pipeline.reset();
    for (const column of Object.values(columns)) {
      const bytes = await column.buffer.readAsync();
      expect(bytes.length, column.buffer.id).toBe(count * 4);
      expect(
        bytes.findIndex(value => value !== 0),
        column.buffer.id
      ).toBe(-1);
    }
    await expect(query.dispatch(request)).rejects.toThrow('snapshot has expired');
    pipeline.destroy();
    pipeline.destroy();
    expect(() => pipeline.reset()).toThrow('requires an idle, active pipeline');
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('publishes zero tracks when track rows have no accompanying count and accepts sparse slots', async () => {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 12});
  const compile = vi
    .spyOn(RigResources.prototype, 'compile')
    .mockReturnValue({encode() {}, destroy() {}} as unknown as ReturnType<RigResources['compile']>);
  let pipeline: ReplayPipeline | undefined;
  try {
    pipeline = new ReplayPipeline(device, CAMERAS);
    const unwritten = await pipeline.step(30);
    expect(unwritten.trackCount).toBe(0);
    expect(unwritten.tracks).toEqual([]);
    expect(unwritten.centreDistance).toBeNull();

    // Zero is a usable ID, and the first physical slot can be empty.
    const {objectId, centerUpdated, strideWords} = GPU_MULTI_CAMERA_TRACK_LAYOUT;
    pipeline.columns.tracks.buffer.write(Uint32Array.of(BACKGROUND_LABEL), objectId * 4);
    pipeline.columns.tracks.buffer.write(Uint32Array.of(1), (strideWords + centerUpdated) * 4);
    pipeline.columns.trackCount.buffer.write(Uint32Array.of(1));
    const sparse = await pipeline.step(31);
    expect(sparse.trackCount).toBe(1);
    expect(sparse.tracks).toHaveLength(1);
    expect(sparse.tracks[0]).toMatchObject({id: 0, missedFrames: 0, measured: true});
    expect(sparse.mapFrame).toBe(31);
    for (let ordinal = 32; ordinal <= 80; ordinal++) {
      const presented = await pipeline.step(ordinal);
      expect(presented.mapFrame, `display frame ${ordinal + 1}`).toBe(
        ordinal % 2 ? ordinal : ordinal - 1
      );
    }

    const cameraToRig = pipeline.columns.cameraToRig.buffer;
    const readPoses = async () => {
      const bytes = await cameraToRig.readAsync();
      return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    };
    const startup = pipeline.crossViewPose(0, 1, await readPoses());
    expect(startup).toEqual(viewAToViewB(CAMERAS[0], CAMERAS[1]));
    const original = await readPoses();
    const {wordCount, rowStride, translationX} = GPU_POSE_RECORD_LAYOUT;
    const east = Float32Array.from({length: wordCount}, (_, word) =>
      original.getFloat32((wordCount + word) * 4, true)
    );
    for (let axis = 0; axis < 3; axis++) {
      const row = axis * rowStride;
      east[row + translationX] += 0.25 * east[row];
    }
    cameraToRig.write(east, wordCount * 4);
    const point = [0.6, 0.4, 4] as const;
    const shifted = transformPosePoint(pipeline.crossViewPose(0, 1, await readPoses()), point);
    const before = transformPosePoint(startup, point);
    // Moving the destination 0.25 m along its right axis subtracts 0.25 from
    // its local X. Allow 32 float32 unit roundoffs on ≤12 m for the packed poses.
    expect(
      Math.hypot(shifted[0] - before[0] + 0.25, shifted[1] - before[1], shifted[2] - before[2])
    ).toBeLessThan(32 * 12 * 2 ** -24);
  } finally {
    pipeline?.destroy();
    compile.mockRestore();
    device.destroy();
  }
});

it('distinguishes an unwritten saturated voxel from both observation orders', () => {
  // Cell centre = (-1.6875, -3.5625, 0.1875). Three cameras see the floor
  // at raster positions (48,18), (17,18), and (0,35), in declaration order.
  const {samples} = oracleReplayVoxel(11, 6, 1);
  expect(samples).toHaveLength(3);
  const incoming = 0.4;
  const combine = (previous: number, observation: number) => (24 * previous + observation) / 25;
  const forward = samples.reduce(combine, incoming);
  const reverse = samples.reduceRight(combine, incoming);
  // Published here to 12 decimal places, with < 5e-13 decimal rounding.
  expect(forward).toBeCloseTo(0.408581982374, 12);
  expect(reverse).toBeCloseTo(0.40914398685, 12);
  expect(Math.abs(forward - Math.fround(incoming))).toBeGreaterThan(0.00858);
  expect(Math.abs(forward - reverse)).toBeGreaterThan(0.00056);
});
