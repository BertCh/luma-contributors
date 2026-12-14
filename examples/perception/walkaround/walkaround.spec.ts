// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  packGPUPoseRecord
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {submitGPUCommandGraphWithTimings} from '@luma-contributors/analysis/computation-record';
import {readMolmoGrounding} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {getExternalImageSize} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../../modules/analysis/src/testing/require-test-device';
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {
  referenceFittedCratePlinthGap,
  referenceReplayBounds,
  referenceReplayPixel,
  referenceReplayPointToWorld,
  referenceReplayRgb,
  referenceVisibleCratePlinthGap
} from './replay-reference';
import {addWalkaroundDepthScale} from './src/depth-scale';
import {
  addWalkaroundKernel,
  getBindings,
  IMAGE_WGSL,
  ANCHOR_FLOW,
  REPLAY_INGEST,
  SCENE_WGSL,
  VIDEO_FLOW,
  VIDEO_TRANSPORT_DEPTH
} from './src/kernels';
import {
  ACCEPTED_OBJECT_OBSERVATION_WGSL,
  addReplayImageExtents,
  addWalkaroundImageBoxes,
  addWalkaroundLabelPublication,
  addWalkaroundLiveObjects
} from './src/object-masks';
import {addLiveObjectObservations, initialObjectRecords} from './src/object-records';
import {
  addWalkaroundCenterDepthAnswer,
  askWalkaround,
  createWalkaroundQuery,
  QUERY_ANSWER_LAYOUT
} from './src/queries';
import {WalkaroundPipeline} from './src/pipeline';
import {allocateWalkaround, WalkaroundBuffers, WalkaroundGraph, type Column} from './src/resources';
import {
  getReplayCamera,
  getWalkaroundVideoIntrinsics,
  IMAGE,
  INTRINSICS,
  MAP,
  MAP_CELLS,
  NO_CELL,
  PIXELS,
  VOLUME
} from './src/scene';
import {addWalkaroundOdometryFit} from './src/tracking';

async function readFloat(column: Column, index: number): Promise<number> {
  const bytes = await column.buffer.readAsync(index * 4, 4);
  return new DataView(bytes.buffer, bytes.byteOffset).getFloat32(0, true);
}

async function readUint(column: Column, index = 0): Promise<number> {
  const bytes = await column.buffer.readAsync(index * 4, 4);
  return new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true);
}

async function readMask(column: Column): Promise<Uint32Array> {
  const bytes = await column.buffer.readAsync();
  return new Uint32Array(bytes.buffer, bytes.byteOffset, column.length);
}

function interceptStage(
  pipeline: WalkaroundPipeline,
  skip: (name: string, sourceFrame: number) => boolean
) {
  const stages = pipeline as unknown as {
    run(
      name: string,
      submittedFrame: number,
      sourceFrame: number,
      timestamp: boolean,
      fresh?: boolean,
      epoch?: number
    ): void;
  };
  const run = stages.run.bind(stages);
  return vi.spyOn(stages, 'run').mockImplementation((...args) => {
    if (!skip(args[0], args[2])) run(...args);
  });
}

const voxel = (column: number, row: number, slice: number) =>
  column + VOLUME.dimensions[0] * (row + VOLUME.dimensions[1] * slice);

const FRESH = ['depth', 'scale', 'odometry', 'objects', 'fusion', 'occupancy', 'route', 'history'];
const PROPAGATED = ['ingest', 'flow', 'reproject', 'objects', 'history'];

it('runs the scheduled RGB-D replay through depth alignment, mask motion and signed TSDF', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device);
  try {
    expect(pipeline.step(0)).toEqual(['ingest', ...FRESH]);
    const {columns} = pipeline;
    const jadeBox = (column: typeof columns.boxes) =>
      Promise.all([4, 5, 6, 7].map(word => readFloat(column, word)));
    const exactJadeBounds = async () => {
      const labels = await readMask(columns.exactLabels);
      const bounds = [160, 96, -1, -1];
      labels.forEach((label, pixel) => {
        if (label !== 1) return;
        const column = pixel % 160;
        const row = Math.floor(pixel / 160);
        bounds[0] = Math.min(bounds[0], column);
        bounds[1] = Math.min(bounds[1], row);
        bounds[2] = Math.max(bounds[2], column);
        bounds[3] = Math.max(bounds[3], row);
      });
      return bounds.map((coordinate, edge) => coordinate + (edge < 2 ? -0.5 : 0.5));
    };
    const exactLabels = await readMask(columns.labels);
    const background = 30 * IMAGE.width + 79;
    expect(exactLabels[background]).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.labelValidity, background)).toBe(1);
    const center = 48 * IMAGE.width + 80;
    for (const [column, row] of [
      [40, 64],
      [108, 57],
      [80, 48],
      [79, 30],
      [80, 90]
    ]) {
      const expected = referenceReplayPixel(getReplayCamera(0), column, row);
      const address = row * IMAGE.width + column;
      expect(exactLabels[address]).toBe(expected.label);
      expect(await readFloat(columns.depth, address)).toBeCloseTo(expected.depth, 4);
      for (const [channel, component] of referenceReplayRgb(column, row).entries()) {
        expect(await readFloat(columns.rgb, channel * PIXELS + address)).toBeCloseTo(component, 3);
      }
    }
    // Independently evaluated RGBA8 channels for floor and back wall, before normalization.
    for (const [column, row, rgb8] of [
      [80, 90, [70, 90, 111]],
      [79, 30, [111, 136, 166]]
    ] as const) {
      const address = row * IMAGE.width + column;
      const channels = await Promise.all(
        [0, 1, 2].map(channel => readFloat(columns.rgb, channel * PIXELS + address))
      );
      expect(channels.map(value => Math.round(255 * value))).toEqual(rgb8);
    }
    expect(await readUint(columns.tsdfValidity, voxel(16, 6, 22))).toBe(1);
    expect(await readFloat(columns.tsdf, voxel(16, 6, 22))).toBeCloseTo((4.63 - 4.625) / 0.38, 4);
    expect(await readUint(columns.tsdfValidity, voxel(16, 6, 23))).toBe(1);
    expect(await readFloat(columns.tsdf, voxel(16, 6, 23))).toBeCloseTo((4.63 - 4.875) / 0.38, 4);
    expect(await readUint(columns.tsdfValidity, voxel(16, 6, 25))).toBe(0);
    let left = IMAGE.width;
    let top = IMAGE.height;
    let right = 0;
    let bottom = 0;
    for (let row = 0; row < IMAGE.height; row++) {
      for (let column = 0; column < IMAGE.width; column++) {
        if (referenceReplayPixel(getReplayCamera(0), column, row).label !== 0) continue;
        left = Math.min(left, column);
        top = Math.min(top, row);
        right = Math.max(right, column);
        bottom = Math.max(bottom, row);
      }
    }
    expect(await Promise.all([0, 1, 2, 3].map(word => readFloat(columns.boxes, word)))).toEqual([
      left - 0.5,
      top - 0.5,
      right + 0.5,
      bottom + 0.5
    ]);

    expect(pipeline.step(1)).toEqual(PROPAGATED);
    const discontinuity = 40 * IMAGE.width + 96;
    expect(referenceReplayPixel(getReplayCamera(1), 96, 40).label).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.exactLabels, discontinuity)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.labels, discontinuity)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.labelValidity, discontinuity)).toBe(0);
    expect(await readUint(columns.labels, background)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.labelValidity, background)).toBe(1);
    const uncovered = 30 * IMAGE.width + 159; // Right border moves beyond the previous image.
    expect(await readUint(columns.labels, uncovered)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.labelValidity, uncovered)).toBe(0);
    expect(await readUint(columns.age, center)).toBe(1);
    const currentDepth = await readFloat(columns.depth, center);
    const expectedDepth = referenceReplayPixel(getReplayCamera(1), 80, 48).depth;
    expect(Math.abs(currentDepth - expectedDepth)).toBeLessThan(0.001);
    expect(Math.abs(currentDepth - 4.63)).toBeGreaterThan(0.003);
    expect(await readUint(columns.frameIdentity)).toBe(1);

    for (let frame = 2; frame <= 5; frame++) expect(pipeline.step(frame)).toEqual(PROPAGATED);
    const silhouette = 55 * IMAGE.width + 64;
    expect(exactLabels[silhouette]).not.toBe(2);
    expect(referenceReplayPixel(getReplayCamera(5), 64, 55).label).toBe(2);
    expect(await readUint(columns.labels, silhouette)).toBe(2);
    expect(await readUint(columns.boxAge, 2)).toBe(5);
    expect(await readFloat(columns.referenceFlowU, center)).toBeGreaterThan(3.5);
    expect(await exactJadeBounds()).toEqual(referenceReplayBounds(getReplayCamera(5), 1));
    expect(await jadeBox(columns.boxes)).toEqual(await jadeBox(columns.warpedBoxes));
    expect(await readUint(columns.boxAge, 1)).toBe(5);

    expect(pipeline.step(6)).toEqual(['ingest', 'flow', 'reproject', ...FRESH]);
    const metric = referenceReplayPixel(getReplayCamera(6), 80, 48).depth;
    const raw = await readFloat(columns.rawDepth, center);
    const corrected = await readFloat(columns.depth, center);
    expect(raw).toBeCloseTo(metric * (1 + 0.15 * Math.sin(6 / 24)), 4);
    expect(Math.abs(corrected - metric)).toBeLessThan(0.05);
    expect(raw - corrected).toBeGreaterThan(0.1);
    expect(await readUint(columns.age, center)).toBe(0);
    // Propagated depth can move the mean but adds no independent information. The initial
    // prior is 0.02, and the filter has elapsed one bootstrap frame plus six source frames.
    const varianceAtSix = 0.02 + 7 / 300;
    expect(await readFloat(columns.scaleVariance, 0)).toBeCloseTo(varianceAtSix, 5);
    expect(pipeline.step(7)).toEqual(PROPAGATED);
    const jadeEdge = 64 * 160 + 115;
    // The exact Jade point on column 115 projects into frame-six background at (116, 64).
    expect(referenceReplayPixel(getReplayCamera(7), 115, 64).label).toBe(1);
    expect(referenceReplayPixel(getReplayCamera(6), 116, 64).label).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.exactLabels, jadeEdge)).toBe(1);
    expect(await readUint(columns.labels, jadeEdge)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.labelValidity, jadeEdge)).toBe(0);
    const exactBounds = await exactJadeBounds();
    expect(exactBounds).toEqual(referenceReplayBounds(getReplayCamera(7), 1));
    expect(exactBounds[2]).toBe(115.5);
    expect(await readUint(columns.warpedBoxValidity, 1)).toBe(1);
    expect(await readUint(columns.boxValidity, 1)).toBe(1);
    const propagatedBounds = await jadeBox(columns.boxes);
    expect(propagatedBounds).toEqual(await jadeBox(columns.warpedBoxes));
    // Independent rays give the reference edge 115.5 and a median shift of -0.891 px.
    expect(propagatedBounds[2]).toBeGreaterThan(114.5);
    expect(propagatedBounds[2]).toBeLessThan(115);
    expect(await readUint(columns.warpedBoxAge, 1)).toBe(1);
    expect(await readUint(columns.boxAge, 1)).toBe(1);
    expect(await readUint(columns.boxDrift, 1)).toBe(0); // Flow range is below 0.069 px, threshold 3.
    expect(pipeline.step(8, undefined, {sequence: 10, timestampMicroseconds: 333333})).toEqual(
      PROPAGATED
    );
    expect(await readFloat(columns.scaleVariance, 0)).toBeCloseTo(varianceAtSix, 5);
    expect(await readUint(columns.boxAge, 0)).toBe(4);
    // No work was submitted for keyframe 12. At source 30, elapsed scale time is 24 frames
    // since submission at source 6. The adjacent analyzed frame was only 20 source frames ago.
    expect(pipeline.step(18, undefined, {sequence: 30, timestampMicroseconds: 1000000})).toEqual([
      'ingest',
      'flow',
      'reproject',
      ...FRESH
    ]);
    expect(await readUint(columns.frameGap)).toBe(20);
    expect(await readUint(columns.reprojectionFrameGap)).toBe(24);
    expect(await readFloat(columns.scaleVariance, 0)).toBeCloseTo(varianceAtSix + 24 / 300, 5);
    expect(pipeline.step(19, undefined, {sequence: 33, timestampMicroseconds: 1100000})).toEqual(
      PROPAGATED
    );
    expect(pipeline.frameIndex).toBe(19);
    expect(await readUint(columns.frameIdentity, 0)).toBe(33);
    expect(
      await readUint(columns.frameIdentity, GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow)
    ).toBe(1100000);

    pipeline.step(306);
    expect((await readMask(columns.previousLabels)).includes(1)).toBe(false);
    expect(await readUint(columns.boxValidity, 1)).toBe(0);
    pipeline.step(307);
    const jadePixels = [...(await readMask(columns.exactLabels)).entries()].flatMap(
      ([pixel, label]) => (label === 1 ? [pixel] : [])
    );
    expect(jadePixels).toEqual(Array.from({length: 60}, (_, row) => (row + 36) * 160 + 159));
    expect((await readMask(columns.labels)).includes(1)).toBe(false);
    expect(await readUint(columns.warpedBoxValidity, 1)).toBe(0);
    expect(await readUint(columns.boxValidity, 1)).toBe(0);
    expect(await readUint(columns.boxAge, 1)).toBe(1); // elapsed since reference, even when unavailable

    pipeline.step(354);
    pipeline.step(359);
    expect(await readUint(columns.boxValidity, 1)).toBe(1);
    expect(await readUint(columns.boxAge, 1)).toBe(5);
    expect(await exactJadeBounds()).toEqual(referenceReplayBounds(getReplayCamera(359), 1));
    expect(await jadeBox(columns.boxes)).toEqual(await jadeBox(columns.warpedBoxes));
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('retains a measured keyframe on pose loss and fuses again in its original map frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device, {kind: 'replay', mapWithEstimatedPose: true});
  try {
    const {columns} = pipeline;
    pipeline.step(0);
    expect(await readUint(columns.fusionCount)).toBeGreaterThan(0);
    const start = 10 * MAP.width + 2;
    const end = start + 6;
    const corridor = new Uint32Array(MAP_CELLS);
    corridor.fill(1, start, end + 1);
    columns.map.buffer.write(corridor);
    columns.traversable.buffer.write(corridor);
    columns.source.buffer.write(Uint32Array.of(start));
    pipeline.setGoal(end);
    pipeline.route();
    expect(await readMask(columns.routeMask)).toEqual(corridor);
    const originalValidity = await readMask(columns.anchorValidity);
    const originalAnchorDepth = await readFloat(columns.anchorDepth, 48 * IMAGE.width + 80);
    columns.anchorValidity.buffer.write(new Uint32Array(PIXELS));
    const deferred = interceptStage(
      pipeline,
      (name, sourceFrame) => name === 'route' && sourceFrame === 6
    );
    try {
      pipeline.step(6);
    } finally {
      deferred.mockRestore();
    }
    expect(await readUint(columns.poseValidity)).toBe(0);
    expect(await readUint(columns.anchorReady)).toBe(1);
    expect(await readFloat(columns.anchorDepth, 48 * IMAGE.width + 80)).toBe(originalAnchorDepth);
    expect(await readUint(columns.fusionCount)).toBe(0);
    expect(await readUint(columns.objectStamps, GPU_FRAME_STAMP_LAYOUT.frameIndexLow)).toBe(0);
    expect(await readUint(columns.source)).toBe(NO_CELL);
    expect(await readMask(columns.routeMask)).toEqual(new Uint32Array(MAP_CELLS));

    // Restore the fixture's correspondence support without writing its pose or depth.
    columns.anchorValidity.buffer.write(originalValidity);
    expect(pipeline.step(12)).toEqual(['ingest', 'flow', 'reproject', ...FRESH]);
    expect(await readUint(columns.poseValidity)).toBe(1);
    expect(await readUint(columns.fusionCount)).toBeGreaterThan(0);
    expect(await readFloat(columns.path, 4 * 12 + 3)).toBe(1);
    const center = 48 * IMAGE.width + 80;
    const freshCorrected = await readFloat(columns.depth, center);
    const raw = await readFloat(columns.rawDepth, center);
    expect(raw - freshCorrected).toBeGreaterThan(0.2);
    expect(await readFloat(columns.anchorDepth, center)).toBe(freshCorrected);
    expect(await readMask(columns.anchorValidity)).toEqual(await readMask(columns.validity));
    const origin = getReplayCamera(12).position;
    expect(Math.abs((await readFloat(columns.path, 4 * 12)) - origin[0])).toBeLessThan(0.05);
    expect(Math.abs((await readFloat(columns.path, 4 * 12 + 2)) - origin[2])).toBeLessThan(0.04);
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('clears a stale route on the next ordinary map update and refuses seeds across a wall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device);
  try {
    const {columns} = pipeline;
    pipeline.step(0);
    const start = 10 * MAP.width + 2;
    const end = start + 6;
    const corridor = new Uint32Array(MAP_CELLS);
    corridor.fill(1, start, end + 1);
    columns.map.buffer.write(corridor);
    columns.traversable.buffer.write(corridor);
    columns.source.buffer.write(Uint32Array.of(start));
    pipeline.setGoal(end);
    pipeline.route();
    expect(await readMask(columns.routeMask)).toEqual(corridor);
    pipeline.setGoal(NO_CELL);
    expect(await readMask(columns.routeMask)).toEqual(new Uint32Array(MAP_CELLS));
    pipeline.route();
    expect(await readMask(columns.routeMask)).toEqual(new Uint32Array(MAP_CELLS));
    pipeline.setGoal(end);
    pipeline.route();
    expect(await readMask(columns.routeMask)).toEqual(corridor);

    // Publish the blocked occupancy map while the route dispatch is withheld by the fixture.
    const occupied = new Uint32Array(columns.observed.length);
    const evidence = new Int32Array(columns.logOdds.length);
    occupied[voxel(5, 6, 10)] = 1;
    evidence[voxel(5, 6, 10)] = 1024;
    columns.observed.buffer.write(occupied);
    columns.logOdds.buffer.write(evidence);
    const deferred = interceptStage(
      pipeline,
      (name, sourceFrame) => name === 'route' && sourceFrame === 6
    );
    try {
      pipeline.step(6);
    } finally {
      deferred.mockRestore();
    }
    expect(await readUint(columns.map, start + 3)).toBe(2);
    expect(await readMask(columns.routeMask)).toEqual(new Uint32Array(MAP_CELLS));

    const blocked = corridor.slice();
    blocked[start + 1] = 2;
    const beyondWall = new Uint32Array(MAP_CELLS);
    beyondWall.fill(1, start + 2, end + 1);
    columns.map.buffer.write(blocked);
    columns.traversable.buffer.write(beyondWall);
    columns.source.buffer.write(Uint32Array.of(start));
    pipeline.setGoal(end);
    pipeline.route();
    expect(await readUint(columns.routeSeed)).toBe(NO_CELL);
    expect(await readMask(columns.routeMask)).toEqual(new Uint32Array(MAP_CELLS));

    pipeline.step(18);
    expect(await readUint(columns.source)).toBe(144);
    const adjacent = new Uint32Array(MAP_CELLS);
    adjacent.fill(1, 144, 146);
    columns.map.buffer.write(adjacent);
    columns.traversable.buffer.write(adjacent);
    pipeline.setGoal(145);
    pipeline.route();
    expect(await readUint(columns.routeSeed)).toBe(144);
    expect(await readMask(columns.routeMask)).toEqual(adjacent);
    pipeline.step(21);
    expect(await readUint(columns.source)).toBe(145);
    expect(await readUint(columns.routeSeed)).toBe(145);
    const expectedRoute = new Uint32Array(MAP_CELLS);
    expectedRoute[145] = 1;
    expect(await readMask(columns.routeMask)).toEqual(expectedRoute);
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('answers separation from measured box records and responds to moving a record', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device);
  try {
    pipeline.step(0);
    const answers = await pipeline.query();
    expect(answers.slice(0, 2)).toEqual([1, 1]);
    expect(referenceVisibleCratePlinthGap()).toBeGreaterThanOrEqual(1.18 - 1e-8);
    // At these yaws, two atan2 calls (up to 2^-12 rad each) and two sin/cos evaluations
    // (up to 2^-11 per component each) contribute under 0.0019 of axis-vector error.
    // A 5 µm error per endpoint component on a 0.075 m side edge adds at most 0.00019.
    // The moved corner-to-center vectors are under 4.5 m, so the two-axis projection
    // error is at most sqrt(2) * 4.5 * 0.0021 < 0.014 m. Corner reconstruction with
    // combined horizontal half extents under 0.81 m adds less than 0.002 m.
    const gapTolerance = 0.02;
    expect(Math.abs(answers[3] - referenceFittedCratePlinthGap())).toBeLessThan(gapTolerance);
    expect(answers[QUERY_ANSWER_LAYOUT.relationComplete]).toBe(0);
    const query = createWalkaroundQuery(pipeline);
    const gapCall = {
      name: 'measure',
      arguments: {a: {kind: 'object', objectId: 0}, b: {kind: 'object', objectId: 1}}
    } as const;
    const summary = vi
      .spyOn(pipeline, 'query')
      .mockRejectedValue(new Error('unexpected summary readback'));
    const [gap, scene] = await Promise.all([
      query.dispatch(gapCall),
      query.dispatch({name: 'describeScene', arguments: {}})
    ]).finally(() => summary.mockRestore());
    expect(scene.value.objects.slice(0, 2).map(object => object.objectId)).toEqual([0, 1]);
    expect(await askWalkaround(pipeline, 'scene')).toMatch(/^Coral crate, Jade plinth(?:,|$)/);
    const cameraRelation = {name: 'relate', arguments: {a: 0, b: 1}} as const;
    const supportedTools =
      'walkaround-query supports describeScene, count and object-to-object measure';
    await expect(query.dispatch(cameraRelation)).rejects.toThrow(supportedTools);
    await expect(query.dispatchGrounding(cameraRelation)).rejects.toThrow(supportedTools);
    expect(gap.value.distanceMeters).toBe(answers[3]);
    expect(gap.status).toMatchObject({
      complete: 0,
      invalidCount: answers[QUERY_ANSWER_LAYOUT.relationInvalidCount],
      unresolvedCount: answers[QUERY_ANSWER_LAYOUT.relationUnresolvedCount],
      approximation: 1
    });
    const centerWord = GPU_OBJECT_BOX_RECORD_LAYOUT.center;
    const center = await readFloat(pipeline.columns.objectRecords, centerWord);
    const crateLeftwardShift = 2;
    pipeline.columns.objectRecords.buffer.write(
      Float32Array.of(center - crateLeftwardShift),
      4 * centerWord
    );
    const moved = await query.dispatch(gapCall);
    expect(moved.value.distanceMeters).toBeGreaterThan(answers[3] + 1.7);
    const movedGap = (await pipeline.query())[3];
    expect(moved.value.distanceMeters).toBe(movedGap);
    expect(Math.abs(movedGap - referenceFittedCratePlinthGap(crateLeftwardShift))).toBeLessThan(
      gapTolerance
    );
    const {strideWords, status, flags, objectId} = GPU_OBJECT_BOX_RECORD_LAYOUT;
    const completeRows = await readMask(pipeline.columns.objectRecords);
    // A front-only cabinet can be degenerate. Use another usable row when exercising an
    // all-complete scene, independently of which surfaces the replay has seen.
    completeRows.copyWithin(2 * strideWords, 0, strideWords);
    for (let object = 0; object < 3; object++) {
      completeRows[object * strideWords + status] = GPU_OBJECT_BOX_STATUS.ok;
      completeRows[object * strideWords + flags] = 0;
      completeRows[object * strideWords + objectId] = object;
    }
    pipeline.columns.objectRecords.buffer.write(completeRows);
    expect((await pipeline.query())[QUERY_ANSWER_LAYOUT.relationComplete]).toBe(1);
    pipeline.columns.objectRecords.buffer.write(
      Uint32Array.of(GPU_OBJECT_BOX_STATUS.tooFewPoints),
      4 * (2 * strideWords + status)
    );
    const incomplete = await pipeline.query();
    expect(incomplete[QUERY_ANSWER_LAYOUT.relationComplete]).toBe(0);
    expect(incomplete[QUERY_ANSWER_LAYOUT.relationInvalidCount]).toBe(1);
    expect(incomplete[3]).toBeGreaterThan(answers[3] + 1.7);
    const partialGap = await query.dispatch(gapCall);
    expect(partialGap.value.distanceMeters).toBe(incomplete[3]);
    expect(partialGap.status).toMatchObject({complete: 0, invalidCount: 1});
    const partialScene = await query.dispatch({name: 'describeScene', arguments: {}});
    expect(partialScene.value.objects.map(object => object.objectId)).toEqual([0, 1]);
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('does not treat display-transported depth as metric evidence during forward motion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new WalkaroundBuffers(device);
  const columns = allocateWalkaround(buffers);
  const graph = new WalkaroundGraph(device);
  addWalkaroundDepthScale(graph, buffers, columns, 'video');
  const compiled = graph.compile();
  try {
    const valid = new Uint32Array(PIXELS).fill(1);
    const center = 48 * IMAGE.width + 80;
    columns.rawValidity.buffer.write(valid);
    for (const [index, [transported, measured]] of [
      [4, 3],
      [3, 2]
    ].entries()) {
      columns.validity.buffer.write(valid);
      columns.depth.buffer.write(new Float32Array(PIXELS).fill(transported));
      columns.rawDepth.buffer.write(new Float32Array(PIXELS).fill(measured));
      submitGPUCommandGraphWithTimings(
        device,
        compiled,
        {parameters: undefined},
        {timestamps: false}
      ).destroy();
      expect(await readFloat(columns.depth, center)).toBeCloseTo(measured, 6);
      expect(await readFloat(columns.scale, 0)).toBeCloseTo(1, 6);
      expect(await readFloat(columns.scaleVariance, 0)).toBeCloseTo(0.02 + (index + 1) / 300, 6);
    }
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
}, 120_000);

it('reports current live center depth only for certified fresh pixels and preserves replay eligibility', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new WalkaroundBuffers(device);
  const columns = allocateWalkaround(buffers);
  const graph = new WalkaroundGraph(device);
  addWalkaroundKernel(
    graph,
    'transport-display-depth',
    PIXELS,
    getBindings(
      columns,
      ['previousDepth', 'previousValidity', 'previousAge', 'flow', 'frameGap'],
      ['age', 'depth', 'validity']
    ),
    VIDEO_TRANSPORT_DEPTH,
    IMAGE_WGSL
  );
  addWalkaroundCenterDepthAnswer(graph, columns, true);
  const transported = graph.compile();
  const replayGraph = new WalkaroundGraph(device);
  addWalkaroundCenterDepthAnswer(replayGraph, columns, false);
  const replay = replayGraph.compile();
  const freshGraph = new WalkaroundGraph(device);
  addWalkaroundDepthScale(freshGraph, buffers, columns, 'video');
  addWalkaroundCenterDepthAnswer(freshGraph, columns, true);
  const fresh = freshGraph.compile();
  const center = 48 * IMAGE.width + 80;
  const run = (stage: typeof transported) =>
    submitGPUCommandGraphWithTimings(
      device,
      stage,
      {parameters: undefined},
      {timestamps: false}
    ).destroy();
  try {
    columns.previousDepth.buffer.write(new Float32Array(PIXELS).fill(4));
    columns.previousValidity.buffer.write(new Uint32Array(PIXELS).fill(1));
    columns.depthComplete.buffer.write(Uint32Array.of(1));
    run(transported);
    expect(await readFloat(columns.depth, center)).toBe(4);
    expect(await readUint(columns.validity, center)).toBe(1);
    expect(await readUint(columns.age, center)).toBe(1);
    expect(await readFloat(columns.answer, QUERY_ANSWER_LAYOUT.centerDepth)).toBe(-1);
    run(replay);
    expect(await readFloat(columns.answer, QUERY_ANSWER_LAYOUT.centerDepth)).toBe(4);

    const depths = new Float32Array(PIXELS).fill(4);
    const previousValidity = new Uint32Array(PIXELS).fill(1);
    const flow = new Float32Array(2 * PIXELS);
    depths.set([2, 8, 0, -1, NaN, Infinity, 3, 5]);
    previousValidity[6] = 0;
    flow[0] = 0.4999999701976776; // Largest float32 below 0.5 at the first column.
    flow[IMAGE.width] = 0.5; // Exactly on the boundary, with the same source depths.
    flow[PIXELS + IMAGE.width] = -1;
    flow[7] = NaN;
    flow[IMAGE.width - 1] = 0.5;
    columns.previousDepth.buffer.write(depths);
    columns.previousValidity.buffer.write(previousValidity);
    columns.flow.buffer.write(flow);
    run(transported);
    expect(await readFloat(columns.depth, 0)).toBe(2);
    expect(await readFloat(columns.depth, IMAGE.width)).toBe(8);
    expect(await readUint(columns.validity, 0)).toBe(1);
    expect(await readUint(columns.validity, IMAGE.width)).toBe(1);
    for (const pixel of [2, 3, 4, 5, 6, 7, IMAGE.width - 1]) {
      expect(await readFloat(columns.depth, pixel)).toBe(0);
      expect(await readUint(columns.validity, pixel)).toBe(0);
      expect(await readUint(columns.age, pixel)).toBe(0);
    }

    // A single kernel dispatch covers 24 seeded spatial taps with negative,
    // positive and exact half-pixel movement, varied history age, and invalid data.
    const age = new Uint32Array(PIXELS);
    const samplePixels: number[] = [];
    for (let pixel = 0; pixel < PIXELS; pixel++) {
      depths[pixel] = 1 + (pixel % 107) / 16;
      previousValidity[pixel] = Number(pixel % 13 !== 0);
      age[pixel] = pixel % 37;
    }
    flow.fill(0);
    const displacements = [-1.5, -0.5000000596046448, -0.5, -0.25, 0.4999999701976776, 0.5, 1.75];
    let seed = 24859;
    for (let testCase = 0; testCase < 24; testCase++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const column = 5 + ((seed >>> 17) % 146);
      const row = 3 + 3 * testCase;
      const pixel = row * IMAGE.width + column;
      samplePixels.push(pixel);
      flow[pixel] = displacements[testCase % 7];
      flow[pixel + PIXELS] = displacements[(Math.floor(testCase / 7) * 3 + testCase + 2) % 7];
    }
    samplePixels.push(0, 1, 2, IMAGE.width - 1);
    // The lower edge is closed and the upper edge is open. Exactly 30 frames is usable.
    flow[0] = -0.5;
    flow[1] = -0.5000000596046448;
    flow[IMAGE.width - 1] = 0.5;
    previousValidity[0] = 1;
    age[0] = 23;
    age[1] = 24;
    columns.previousDepth.buffer.write(depths);
    columns.previousValidity.buffer.write(previousValidity);
    columns.previousAge.buffer.write(age);
    columns.frameGap.buffer.write(Uint32Array.of(7));
    columns.flow.buffer.write(flow);
    run(transported);
    const [actualDepth, actualValidity, actualAge] = await Promise.all([
      columns.depth.buffer.readAsync(),
      readMask(columns.validity),
      readMask(columns.age)
    ]);
    const computed = new Float32Array(actualDepth.buffer, actualDepth.byteOffset, PIXELS);
    for (const pixel of samplePixels) {
      // Float64 can express integer plus each of the selected binary32 offsets
      // exactly. The shader copies depth bits, so exact output equality is required.
      const column = Math.floor((pixel % IMAGE.width) + flow[pixel] + 0.5);
      const row = Math.floor(Math.floor(pixel / IMAGE.width) + flow[pixel + PIXELS] + 0.5);
      const source = row * IMAGE.width + column;
      const usable =
        column >= 0 &&
        column < IMAGE.width &&
        row >= 0 &&
        row < IMAGE.height &&
        previousValidity[source] === 1 &&
        age[source] + 7 <= 30;
      expect(computed[pixel]).toBe(usable ? depths[source] : 0);
      expect(actualValidity[pixel]).toBe(Number(usable));
      expect(actualAge[pixel]).toBe(usable ? age[source] + 7 : 0);
    }
    columns.frameGap.buffer.write(Uint32Array.of(0));
    run(transported);
    expect(await readMask(columns.validity)).toEqual(new Uint32Array(PIXELS));

    columns.rawDepth.buffer.write(new Float32Array(PIXELS).fill(3));
    columns.rawValidity.buffer.write(new Uint32Array(PIXELS).fill(1));
    columns.depthComplete.buffer.write(Uint32Array.of(0));
    run(fresh);
    expect(await readUint(columns.validity, center)).toBe(1);
    expect(await readFloat(columns.answer, QUERY_ANSWER_LAYOUT.centerDepth)).toBe(-1);
    columns.depthComplete.buffer.write(Uint32Array.of(1));
    run(fresh);
    expect(await readFloat(columns.answer, QUERY_ANSWER_LAYOUT.centerDepth)).toBeCloseTo(3, 6);
  } finally {
    fresh.destroy();
    replay.destroy();
    transported.destroy();
    buffers.destroy();
  }
}, 120_000);

it('rejects retry before queue writes and advances scale from its own last successful submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device);
  const {columns} = pipeline;
  const fault = interceptStage(pipeline, (name, sourceFrame) => {
    if (name === 'odometry' && sourceFrame === 6) throw new Error('fixture throws after scale');
    return false;
  });
  try {
    pipeline.step(0);
    pipeline.step(1);
    expect(() => pipeline.step(6)).toThrow('fixture throws after scale');
    expect(pipeline.sourceFrameIndex).toBe(1);
    expect(pipeline.stageReadings.find(stage => stage.name === 'scale')?.sourceFrameId).toBe(6);
    expect(await readFloat(columns.scaleVariance, 0)).toBeCloseTo(0.02 + 7 / 300, 5);
    expect(await pipeline.query()).toEqual([]);
    const query = createWalkaroundQuery(pipeline);
    const status = {complete: 0, inputIncomplete: 1};
    const sceneCall = {name: 'describeScene', arguments: {}} as const;
    await expect(query.dispatch(sceneCall)).resolves.toMatchObject({value: {objects: []}, status});
    await expect(
      query.dispatch({name: 'count', arguments: {class: 'Coral crate'}})
    ).resolves.toMatchObject({value: 0, status});
    const grounding = readMolmoGrounding(await query.dispatchGrounding(sceneCall));
    expect(grounding.spatial_query_status?.answer).toMatchObject(status);
    expect(grounding.text).toContain('Result incomplete.');
    await expect(askWalkaround(pipeline, 'scene')).resolves.toBe(
      'Scene observations are unavailable.'
    );
    await expect(askWalkaround(pipeline, 'gap')).resolves.toBe(
      'Scene observations are unavailable.'
    );
    expect(() => pipeline.step(6, undefined, {sequence: 6, timestampMicroseconds: 222222})).toThrow(
      'source sequence must increase after a frame starts submission'
    );
    expect(
      await readUint(columns.frameStamp, GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow)
    ).toBe(200000);
    pipeline.step(12, undefined, {sequence: 20, timestampMicroseconds: 666667});
    expect((await query.dispatch(sceneCall)).status.inputIncomplete).toBeUndefined();
    // Scale submitted on 6, while the last retained depth still came from 0 and history from 1.
    expect(await readUint(columns.reprojectionFrameGap)).toBe(20);
    expect(await readUint(columns.frameGap)).toBe(19);
    expect(await readFloat(columns.scaleVariance, 0)).toBeCloseTo(0.02 + (7 + 14) / 300, 5);
  } finally {
    fault.mockRestore();
    pipeline.destroy();
  }
}, 120_000);

it('withholds an anchor until depth, rank and subsequent tracking are certified', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new WalkaroundBuffers(device);
  const columns = allocateWalkaround(buffers);
  const graph = new WalkaroundGraph(device);
  addWalkaroundOdometryFit(graph, buffers, columns, INTRINSICS, true);
  const compiled = graph.compile();
  const run = () =>
    submitGPUCommandGraphWithTimings(
      device,
      compiled,
      {parameters: undefined},
      {timestamps: false}
    ).destroy();
  const solid = Float32Array.from({length: PIXELS}, (_, pixel) => 1.8 + (pixel % 7) * 0.24);
  const valid = new Uint32Array(PIXELS).fill(1);
  try {
    columns.depthComplete.buffer.write(Uint32Array.of(1));
    columns.depth.buffer.write(new Float32Array(PIXELS).fill(3));
    const sparse = new Uint32Array(PIXELS);
    sparse[5 * IMAGE.width + 6] = 1;
    columns.validity.buffer.write(sparse);
    run();
    expect(await readUint(columns.anchorReady)).toBe(0);
    columns.validity.buffer.write(valid);
    run();
    expect(await readUint(columns.anchorReady)).toBe(0);

    columns.depth.buffer.write(solid);
    columns.depthComplete.buffer.write(Uint32Array.of(0));
    run();
    expect(await readUint(columns.poseValidity)).toBe(0);
    expect(await readUint(columns.anchorReady)).toBe(0);
    columns.depthComplete.buffer.write(Uint32Array.of(1));
    run();
    expect(await readUint(columns.poseValidity)).toBe(1);
    expect(await readUint(columns.anchorReady)).toBe(1);
    expect(await readFloat(columns.anchorDepth, 0)).toBe(solid[0]);

    // Zero displacement and valid matches would give an exact identity pose. The altered
    // pixel outside the sample lattice tells whether an uncertified fit replaced the anchor.
    const nextDepth = solid.slice();
    nextDepth[0] += 0.5;
    columns.depth.buffer.write(nextDepth);
    columns.matchFlowValidity.buffer.write(valid);
    columns.anchorFlowConverged.buffer.write(Uint32Array.of(0));
    run();
    expect(await readUint(columns.poseValidity)).toBe(0);
    expect(await readFloat(columns.anchorDepth, 0)).toBe(solid[0]);
    columns.anchorFlowConverged.buffer.write(Uint32Array.of(1));
    run();
    expect(await readUint(columns.poseValidity)).toBe(1);
    expect(await readFloat(columns.anchorDepth, 0)).toBe(nextDepth[0]);

    // Last sample in the first odometry row has X=153 and Y=5. Its
    // displacement is strictly below 6.5, but the absolute sum rounds to 159.5.
    const matchPixel = 5 * 160 + 153;
    columns.matchFlow.buffer.write(Float32Array.of(6.499999523162842), matchPixel * 4);
    run();
    expect(await readFloat(columns.previousCoordinates, 2 * 23)).toBe(159.5 - 2 ** -16);
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
}, 120_000);

it('projects one isolated sample from its fresh camera and records gaps in the source clock', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device);
  try {
    const {columns} = pipeline;
    pipeline.step(0, undefined, {sequence: 10, timestampMicroseconds: 0});
    const row = 48;
    const center = row * IMAGE.width + 80;
    const retainedDepth = new Float32Array(PIXELS);
    const retainedValidity = new Uint32Array(PIXELS);
    retainedDepth[center] = 4.63;
    retainedValidity[center] = 1;
    columns.previousDepth.buffer.write(retainedDepth);
    columns.previousValidity.buffer.write(retainedValidity);

    for (const [index, sequence] of [11, 12, 13, 16].entries()) {
      expect(
        pipeline.step(index + 1, undefined, {
          sequence,
          timestampMicroseconds: (sequence - 10) * 33333
        })
      ).toEqual(PROPAGATED);
    }
    // Independently transform the original source pixel on the cabinet front. Its fourth-frame
    // camera projects it at column about 76.88. Rounding a -0.78 px step four times gives 76.
    const camera = getReplayCamera(4);
    const distanceX = 0.005 * 4.63 - camera.position[0];
    const distanceZ = 4.63 - camera.position[2];
    const cameraX = Math.cos(camera.yaw) * distanceX - Math.sin(camera.yaw) * distanceZ;
    const cameraZ = Math.sin(camera.yaw) * distanceX + Math.cos(camera.yaw) * distanceZ;
    const projectedColumn = Math.round(79.5 + (100 * cameraX) / cameraZ);
    expect(projectedColumn).toBe(77);
    const projected = row * IMAGE.width + projectedColumn;
    expect(await readUint(columns.reprojectionStatus, projected)).toBe(0);
    expect(await readFloat(columns.depth, projected)).toBeCloseTo(cameraZ, 5);
    expect(await readUint(columns.age, projected)).toBe(6);
    expect(await readMask(columns.previousValidity)).toEqual(retainedValidity);

    const depthReading = pipeline.stageReadings.find(stage => stage.name === 'depth');
    const ingestReading = pipeline.stageReadings.find(stage => stage.name === 'ingest');
    expect(depthReading).toMatchObject({sourceFrameId: 10, submissions: 1});
    expect(ingestReading).toMatchObject({sourceFrameId: 16, submissions: 5});
    expect(pipeline.frameIndex).toBe(4);
    expect(pipeline.sourceFrameIndex - depthReading!.sourceFrameId).toBe(6);
    expect(await readUint(columns.frameIdentity)).toBe(16);
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('uses shared camera-to-world geometry for ray endpoints and stamps the transformed box', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = new WalkaroundPipeline(device);
  try {
    pipeline.step(0);
    pipeline.step(6);
    const {columns} = pipeline;
    const camera = getReplayCamera(6);
    expect(await readUint(columns.cameraAvailability)).toBe(1);
    expect(await readUint(columns.rayMask)).toBe(1);
    // GPUDepthUnprojection's stride-four grid starts at pixel (0, 0).
    const axialDepth = await readFloat(columns.depth, 0);
    const expectedRay = referenceReplayPointToWorld(camera, [
      -0.795 * axialDepth,
      -0.475 * axialDepth,
      axialDepth
    ]);
    const {center, status, objectId} = GPU_OBJECT_BOX_RECORD_LAYOUT;
    expect(await readUint(columns.cameraBoxRecords, status)).toBeLessThanOrEqual(
      GPU_OBJECT_BOX_STATUS.partial
    );
    const boxCenter = await Promise.all(
      [0, 1, 2].map(axis => readFloat(columns.cameraBoxRecords, center + axis))
    );
    const expectedBox = referenceReplayPointToWorld(camera, boxCenter);
    for (const axis of [0, 1, 2]) {
      expect(await readFloat(columns.rayEnds, axis)).toBeCloseTo(expectedRay[axis], 4);
      expect(await readFloat(columns.objectRecords, center + axis)).toBeCloseTo(
        expectedBox[axis],
        4
      );
    }
    expect(await readUint(columns.objectRecords, objectId)).toBe(0);
    expect(await readUint(columns.objectRecords, status)).toBe(GPU_OBJECT_BOX_STATUS.partial);
    expect(await readUint(columns.objectStamps, GPU_FRAME_STAMP_LAYOUT.frameIndexLow)).toBe(6);

    pipeline.step(7, undefined, {sequence: 10, timestampMicroseconds: 333333});
    expect(await readUint(columns.cameraAvailability)).toBe(0);
    expect(await readUint(columns.boxAge, 0)).toBe(4);
    expect(await readUint(columns.objectStamps, GPU_FRAME_STAMP_LAYOUT.frameIndexLow)).toBe(6);
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('retains calibrated fitted boxes and remaps live component numbers to stable labels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new WalkaroundBuffers(device);
  const pinhole = getWalkaroundVideoIntrinsics({
    width: 640,
    height: 480,
    displayIntrinsics: {fx: 480, fy: 320, cx: 239.5, cy: 279.5}
  });
  const columns = allocateWalkaround(buffers, packGPUPinholeRecord(pinhole));
  const detected = buffers.column('fixture-component-labels', 'uint32', PIXELS);
  const graph = new WalkaroundGraph(device);
  const {stableLabels} = addLiveObjectObservations(graph, buffers, columns, detected);
  const compiled = graph.compile();
  const stamps = GPU_FRAME_STAMP_LAYOUT;
  const record = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const left = 20 * IMAGE.width + 20;
  const right = 30 * IMAGE.width + 100;
  const patch = (
    labels: Uint32Array,
    depths: Float32Array,
    firstColumn: number,
    firstRow: number,
    label: number,
    nearDepth: number
  ) => {
    for (let row = firstRow; row < firstRow + 10; row++) {
      for (let column = firstColumn; column < firstColumn + 10; column++) {
        const pixel = row * IMAGE.width + column;
        labels[pixel] = label;
        depths[pixel] = nearDepth + (column < firstColumn + 5 ? 0 : 0.2);
      }
    }
  };
  const submit = (
    sequence: number,
    leftLabel: number | undefined,
    rightLabel: number,
    localized: boolean,
    splitLeft = false
  ) => {
    const labels = new Uint32Array(PIXELS).fill(GPU_BACKGROUND_LABEL);
    const depths = new Float32Array(PIXELS);
    if (leftLabel !== undefined) patch(labels, depths, 20, 20, leftLabel, 2);
    patch(labels, depths, 100, 30, rightLabel, 2.7);
    if (splitLeft) patch(labels, depths, 33, 20, 2, 2);
    detected.buffer.write(labels);
    columns.depth.buffer.write(depths);
    columns.mapDepthValidity.buffer.write(Uint32Array.from(depths, depth => Number(depth > 0)));
    columns.cameraAvailability.buffer.write(Uint32Array.of(Number(localized)));
    columns.frameStamp.buffer.write(
      packGPUFrameStamp({frameIndex: sequence, timestampMicroseconds: sequence * 1000})
    );
    submitGPUCommandGraphWithTimings(
      device,
      compiled,
      {parameters: undefined},
      {timestamps: false}
    ).destroy();
  };
  try {
    columns.cameraToWorld.buffer.write(
      packGPUPoseRecord([1, 0, 0, 1, 0, 1, 0, -0.2, 0, 0, 1, 0.5])
    );
    submit(7, 0, 1, true);
    expect(await readUint(stableLabels, left)).toBe(0);
    expect(await readUint(stableLabels, right)).toBe(1);
    expect(await readUint(stableLabels, 0)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(columns.objectRecords, record.status)).toBe(
      GPU_OBJECT_BOX_STATUS.partial
    );
    expect(await readUint(columns.objectRecords, record.objectId)).toBe(0);
    // In the source sensor the patch's extremes have rows 129.5 and 165.5,
    // at 2.2 and 2 metres. Recover Y using source K, then apply the map's -0.2 m shift.
    const lowestY = ((129.5 - 279.5) * 2.2) / 320;
    const highestY = ((165.5 - 279.5) * 2) / 320;
    expect(await readFloat(columns.objectRecords, record.center + 1)).toBeCloseTo(
      (lowestY + highestY) / 2 - 0.2,
      5
    );
    const firstLeft = (await readMask(columns.objectRecords)).slice(0, record.strideWords);

    submit(13, undefined, 0, true);
    expect(await readUint(stableLabels, left)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(stableLabels, right)).toBe(1);
    expect((await readMask(columns.objectRecords)).slice(0, record.strideWords)).toEqual(firstLeft);
    expect(await readUint(columns.objectRecords, record.strideWords + record.objectId)).toBe(1);
    expect(await readUint(columns.objectStamps, stamps.frameIndexLow)).toBe(7);
    expect(await readUint(columns.objectStamps, stamps.wordCount + stamps.frameIndexLow)).toBe(13);
    expect(
      await readUint(columns.objectStamps, stamps.wordCount + stamps.timestampMicrosecondsLow)
    ).toBe(13000);

    submit(21, 1, 0, true);
    expect(await readUint(stableLabels, left)).toBe(0);
    expect(await readUint(stableLabels, right)).toBe(1);
    submit(24, 0, 1, true, true);
    expect(await readUint(stableLabels, left)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(stableLabels, 20 * IMAGE.width + 33)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readUint(stableLabels, right)).toBe(1);
    expect(await readUint(columns.objectStamps, stamps.frameIndexLow)).toBe(21);
    expect(await readUint(columns.objectRecords, 2 * record.strideWords + record.objectId)).toBe(
      GPU_BACKGROUND_LABEL
    );
    const retained = (await readMask(columns.objectRecords)).slice();
    const retainedStamps = (await readMask(columns.objectStamps)).slice();
    submit(27, 0, 1, false);
    expect(await readUint(stableLabels, right)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readMask(columns.objectRecords)).toEqual(retained);
    expect(await readMask(columns.objectStamps)).toEqual(retainedStamps);
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
}, 120_000);

it('uses the displayed raster for calibration on a non-square-pixel VideoFrame', () => {
  const frame = new VideoFrame(new Uint8Array(720 * 576 * 4), {
    format: 'RGBA',
    codedWidth: 720,
    codedHeight: 576,
    displayWidth: 1024,
    displayHeight: 576,
    timestamp: 0
  });
  try {
    expect(frame.visibleRect?.width).toBe(720);
    const {width, height} = getExternalImageSize(frame);
    expect([width, height]).toEqual([1024, 576]);
    // Aspect correction changes fx from 360 on the visible raster to 512 on the display.
    // Scaling 1024 × 576 to 170 × 96 then cropping five columns gives fx = 85 and cx = 79.5.
    const working = getWalkaroundVideoIntrinsics({
      width,
      height,
      displayIntrinsics: {fx: 512, fy: 360, cx: 511.5, cy: 287.5}
    });
    expect(working.fx).toBeCloseTo(85, 6);
    expect(working.fy).toBeCloseTo(60, 6);
    expect(working.cx).toBeCloseTo(79.5, 6);
    expect(working.cy).toBeCloseTo(47.5, 6);
  } finally {
    frame.close();
  }
});

it('withholds truncated component adoption and uses map height, map up and remapped component extents', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new WalkaroundBuffers(device);
  const columns = allocateWalkaround(buffers);
  const graph = new WalkaroundGraph(device);
  const observations = addWalkaroundLiveObjects(graph, buffers, columns);
  addWalkaroundImageBoxes(
    graph,
    columns,
    observations.extents,
    ['freshObjectObservation'],
    ACCEPTED_OBJECT_OBSERVATION_WGSL
  );
  const compiled = graph.compile();
  const stamp = GPU_FRAME_STAMP_LAYOUT;
  const record = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const left = 20 * IMAGE.width + 20;
  const right = 30 * IMAGE.width + 100;

  type Patch = readonly [column: number, row: number, depth: number, depthStep?: number];
  const submit = (sequence: number, patches: readonly Patch[]) => {
    const values = new Float32Array(PIXELS);
    for (const [leftColumn, topRow, depth, depthStep = 0.2] of patches) {
      for (let row = topRow; row < topRow + 10; row++) {
        for (let column = leftColumn; column < leftColumn + 10; column++) {
          values[row * IMAGE.width + column] = depth + (column < leftColumn + 5 ? 0 : depthStep);
        }
      }
    }
    columns.depth.buffer.write(values);
    columns.mapDepthValidity.buffer.write(Uint32Array.from(values, depth => Number(depth > 0)));
    columns.frameStamp.buffer.write(
      packGPUFrameStamp({frameIndex: sequence, timestampMicroseconds: sequence * 1000})
    );
    submitGPUCommandGraphWithTimings(
      device,
      compiled,
      {parameters: undefined},
      {timestamps: false}
    ).destroy();
  };
  const readBox = async (slot: number) => {
    const bytes = await columns.boxes.buffer.readAsync(slot * 16, 16);
    return Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, 4));
  };
  const liveQuery = {
    device,
    columns,
    hasQuerySnapshot: true,
    isVideo: true,
    query: async () => {
      throw new Error('unexpected summary readback');
    }
  };
  try {
    columns.cameraAvailability.buffer.write(Uint32Array.of(1));
    await expect(askWalkaround(liveQuery, 'scene')).resolves.toBe(
      'No usable object boxes observed yet.'
    );
    submit(7, [
      [20, 20, 2],
      [100, 30, 2.7]
    ]);
    expect(await readUint(observations.componentComplete)).toBe(1);
    expect(await readUint(observations.stableLabels, left)).toBe(0);
    expect(await readUint(observations.stableLabels, right)).toBe(1);
    expect(await readBox(0)).toEqual([19.5, 19.5, 29.5, 29.5]);
    expect(await readBox(1)).toEqual([99.5, 29.5, 109.5, 39.5]);

    submit(10, [[100, 30, 2.7]]);
    expect(await readUint(observations.stableLabels, right)).toBe(1);
    expect(await readUint(columns.boxValidity, 0)).toBe(0);
    expect(await readBox(1)).toEqual([99.5, 29.5, 109.5, 39.5]);
    const retained = (await readMask(columns.objectRecords)).slice();
    const retainedStamps = (await readMask(columns.objectStamps)).slice();
    expect(retained[record.classId]).toBe(GPU_BACKGROUND_LABEL);
    expect(retained[record.strideWords + record.classId]).toBe(GPU_BACKGROUND_LABEL);
    expect(retained[record.strideWords + record.objectId]).toBe(1);
    expect(retainedStamps[stamp.wordCount + stamp.frameIndexLow]).toBe(10);

    // The last component is within the association radius of the first. The three-row
    // table omits it, so a converged-only gate would update slot 1 as the only contender.
    submit(13, [
      [100, 30, 2.7],
      [30, 31, 1.9],
      [60, 32, 3.4],
      [111, 34, 2.7]
    ]);
    expect(await readUint(observations.componentCount)).toBe(4);
    expect(await readUint(observations.componentComplete)).toBe(0);
    expect(await readUint(columns.freshObjectObservation)).toBe(0);
    expect(await readUint(observations.stableLabels, right)).toBe(GPU_BACKGROUND_LABEL);
    expect(await readMask(columns.objectRecords)).toEqual(retained);
    expect(await readMask(columns.objectStamps)).toEqual(retainedStamps);

    submit(14, []);
    expect(await readUint(observations.componentCount)).toBe(0);
    expect(await readUint(observations.componentComplete)).toBe(1);
    expect(await readUint(columns.freshObjectObservation)).toBe(1);
    expect(await readMask(columns.boxValidity)).toEqual(Uint32Array.of(0, 0, 0));
    expect(await readMask(columns.objectRecords)).toEqual(retained);
    expect(await readMask(columns.objectStamps)).toEqual(retainedStamps);

    // Slot one was reacquired from component zero and now occupies the first visible result row.
    columns.objectRecords.buffer.write(
      Uint32Array.of(GPU_OBJECT_BOX_STATUS.tooFewPoints),
      4 * record.status
    );
    await expect(askWalkaround(liveQuery, 'scene')).resolves.toBe('Obstacle 2');

    submit(15, [
      [20, 20, 2],
      [100, 30, 2.7],
      [60, 32, 3.4]
    ]);
    expect(await readUint(observations.componentCount)).toBe(3);
    expect(await readUint(observations.componentComplete)).toBe(1);
    expect(await readUint(columns.freshObjectObservation)).toBe(1);
    expect(await readUint(observations.stableLabels, left)).toBe(0);
    expect(await readUint(observations.stableLabels, right)).toBe(1);
    expect(await readUint(observations.stableLabels, 32 * IMAGE.width + 60)).toBe(2);
    expect(await readBox(2)).toEqual([59.5, 31.5, 69.5, 41.5]);

    const cosine = Math.sqrt(3) / 2;
    columns.objectRecords.buffer.write(initialObjectRecords());
    columns.cameraToWorld.buffer.write(
      packGPUPoseRecord([1, 0, 0, 0, 0, cosine, 0.5, 0, 0, -0.5, cosine, 0])
    );
    submit(18, [
      [60, 5, 1.8],
      [76, 47, 2.5, 0]
    ]);
    expect(await readUint(observations.componentComplete)).toBe(1);
    expect(await readUint(observations.componentCount)).toBe(1);
    expect(await readUint(observations.stableLabels, 48 * IMAGE.width + 80)).toBe(
      GPU_BACKGROUND_LABEL
    );
    expect(await readUint(observations.stableLabels, 5 * IMAGE.width + 60)).toBe(0);
    expect(await readUint(columns.objectStamps, stamp.frameIndexLow)).toBe(18);
    expect(await readFloat(columns.objectRecords, record.up)).toBeCloseTo(0, 5);
    expect(await readFloat(columns.objectRecords, record.up + 1)).toBeCloseTo(-1, 5);
    expect(await readFloat(columns.objectRecords, record.up + 2)).toBeCloseTo(0, 5);
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
}, 120_000);

it('fits the final replay silhouette in pixel-centre coordinates and exactly repeats the raster', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const buffers = new WalkaroundBuffers(device);
  const {columns, compiled} = (() => {
    const columns = allocateWalkaround(buffers);
    const graph = new WalkaroundGraph(device);
    addWalkaroundKernel(
      graph,
      'trace-replay',
      PIXELS,
      getBindings(columns, ['frame'], ['replayColor', 'exactDepth', 'exactLabels']),
      REPLAY_INGEST,
      IMAGE_WGSL + SCENE_WGSL
    );
    const extents = addReplayImageExtents(graph, buffers, columns);
    addWalkaroundImageBoxes(graph, columns, extents, ['frame'], 'frame[8] != 0.0');
    return {columns, compiled: graph.compile()};
  })();
  const render = async (frame: number) => {
    const camera = getReplayCamera(frame);
    columns.frame.buffer.write(
      Float32Array.of(...camera.position, camera.yaw, 0, 0, 0, 0, 1, frame, 1)
    );
    submitGPUCommandGraphWithTimings(
      device,
      compiled,
      {parameters: undefined},
      {timestamps: false}
    ).destroy();
    return Promise.all(
      [columns.replayColor, columns.exactDepth, columns.exactLabels, columns.boxes].map(column =>
        column.buffer.readAsync()
      )
    );
  };
  try {
    const initial = await render(359);
    const [, depth, labels, boxes] = initial.map(
      bytes => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    );
    const camera = getReplayCamera(359);
    expect([4, 5, 6, 7].map(word => boxes.getFloat32(word * 4, true))).toEqual(
      referenceReplayBounds(camera, 1)
    );
    expect(await readUint(columns.boxValidity, 1)).toBe(1);
    expect(await readUint(columns.boxAge, 1)).toBe(0);

    let seed = 27344;
    for (let testCase = 0; testCase < 24; testCase++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const column = (seed >>> 8) % 160;
      const row = (seed >>> 16) % 96;
      const address = row * 160 + column;
      const expected = referenceReplayPixel(camera, column, row);
      expect(labels.getUint32(address * 4, true)).toBe(expected.label);
      // Scene distances are ≤7 m, ray/slab input needs under ten rounded operations,
      // and a visible limiting face has direction magnitude greater than 0.08.
      expect(Math.abs(depth.getFloat32(address * 4, true) - expected.depth)).toBeLessThan(
        (12 * 7 * 2 ** -24) / 0.08
      );
    }

    const intervening = await render(31);
    expect(intervening[2]).not.toEqual(initial[2]);
    expect(await render(359)).toEqual(initial);
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
}, 120_000);

it('preserves observed live background through identity transport and rejects an unsupported sample', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const buffers = new WalkaroundBuffers(device);
  const columns = allocateWalkaround(buffers);
  const graph = new WalkaroundGraph(device);
  addWalkaroundLabelPublication(
    graph,
    buffers,
    columns,
    columns.exactLabels,
    ['freshObjectObservation'],
    ACCEPTED_OBJECT_OBSERVATION_WGSL,
    true
  );
  const compiled = graph.compile();
  const start = 31 * IMAGE.width + 19;
  try {
    // The categorical gather leaves background unresolved, but ID zero is foreground.
    const labels = Uint32Array.of(
      GPU_BACKGROUND_LABEL,
      GPU_BACKGROUND_LABEL,
      0,
      GPU_BACKGROUND_LABEL
    );
    const run = () =>
      submitGPUCommandGraphWithTimings(
        device,
        compiled,
        {parameters: undefined},
        {timestamps: false}
      ).destroy();
    const freshValidity = Uint32Array.of(1, 0, 1, 1);
    columns.freshObjectObservation.buffer.write(Uint32Array.of(1));
    columns.exactLabels.buffer.write(labels, start * 4);
    columns.validity.buffer.write(freshValidity, start * 4);
    run();
    const referenceLabels = (await readMask(columns.labels)).slice(start, start + 4);
    const referenceValidity = (await readMask(columns.labelValidity)).slice(start, start + 4);
    expect(referenceLabels).toEqual(labels);
    expect(referenceValidity).toEqual(freshValidity);
    columns.previousLabels.buffer.write(referenceLabels, start * 4);
    columns.previousLabelValidity.buffer.write(referenceValidity, start * 4);
    columns.freshObjectObservation.buffer.write(Uint32Array.of(0));
    columns.warpedLabels.buffer.write(labels, start * 4);
    columns.warpedValidity.buffer.write(Uint32Array.of(0, 0, 1, 0), start * 4);
    columns.composedFlowU.buffer.write(Float32Array.of(0, 0, 0, NaN), start * 4);
    columns.composedFlowV.buffer.write(Float32Array.of(0, 0, 0, 0), start * 4);
    run();
    expect((await readMask(columns.labels)).slice(start, start + 4)).toEqual(labels);
    expect((await readMask(columns.labelValidity)).slice(start, start + 4)).toEqual(
      Uint32Array.of(1, 0, 1, 0)
    );
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
});

it('keeps the float32 predecessor of the outer half-pixel through flow packing and depth transport', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const buffers = new WalkaroundBuffers(device);
  const columns = allocateWalkaround(buffers);
  const graph = new WalkaroundGraph(device);
  addWalkaroundKernel(
    graph,
    'pack-lucas-kanade-flow',
    PIXELS,
    getBindings(
      columns,
      ['displacement', 'displacementValidity', 'confidence'],
      ['flow', 'flowValidity', 'visibility']
    ),
    VIDEO_FLOW,
    IMAGE_WGSL
  );
  addWalkaroundKernel(
    graph,
    'pack-anchor-flow',
    PIXELS,
    getBindings(
      columns,
      ['displacement', 'displacementValidity', 'confidence'],
      ['matchFlow', 'matchFlowValidity']
    ),
    ANCHOR_FLOW,
    IMAGE_WGSL
  );
  addWalkaroundKernel(
    graph,
    'transport-display-depth',
    PIXELS,
    getBindings(
      columns,
      ['previousDepth', 'previousValidity', 'previousAge', 'flow', 'frameGap'],
      ['age', 'depth', 'validity']
    ),
    VIDEO_TRANSPORT_DEPTH,
    IMAGE_WGSL
  );
  const compiled = graph.compile();
  try {
    const cases = [
      {pixel: 17 * 160 + 159, displacement: 0.4999999701976776, depth: 2, expected: 1},
      {pixel: 33 * 160 + 159, displacement: 0.5, depth: 4, expected: 0},
      {pixel: 57 * 160 + 159, displacement: 0.25, depth: 8, expected: 1}
    ];
    for (const {pixel, displacement, depth} of cases) {
      columns.displacement.buffer.write(Float32Array.of(0, displacement), 8 * pixel);
      columns.displacementValidity.buffer.write(Uint32Array.of(1), 4 * pixel);
      columns.confidence.buffer.write(Float32Array.of(1), 4 * pixel);
      columns.previousDepth.buffer.write(Float32Array.of(depth), 4 * pixel);
      columns.previousValidity.buffer.write(Uint32Array.of(1), 4 * pixel);
    }
    submitGPUCommandGraphWithTimings(
      device,
      compiled,
      {parameters: undefined},
      {timestamps: false}
    ).destroy();
    for (const {pixel, depth, expected} of cases) {
      expect(await readUint(columns.flowValidity, pixel)).toBe(expected);
      expect(await readUint(columns.matchFlowValidity, pixel)).toBe(expected);
      expect(await readUint(columns.visibility, pixel)).toBe(expected);
      expect(await readUint(columns.validity, pixel)).toBe(expected);
      expect(await readFloat(columns.depth, pixel)).toBe(expected ? depth : 0);
    }
  } finally {
    compiled.destroy();
    buffers.destroy();
  }
});
