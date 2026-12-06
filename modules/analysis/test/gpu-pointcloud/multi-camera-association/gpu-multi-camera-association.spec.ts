// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  type GPUCameraFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUMultiCameraAssociation,
  getGPUMultiCameraAssociationParameterValues,
  getGPUMultiCameraAssociationTrackStateWordCount,
  type GPUMultiCameraAssociationSettings
} from '../../../src/pointcloud-analysis/multi-camera-association/index';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {GPU_OBJECT_BOX_TRANSFORM_FLAGS} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {GPUObjectBoxes3D} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  CENTER_TOLERANCE,
  makeSeededAssociationScenes,
  createAssociationReference,
  EMBEDDING_DIMENSION,
  IMAGE_SIZE,
  makeAppearanceHandoverScenes,
  makeDiagonalBaselineScene,
  makeGateScenes,
  makeHandoverScenes,
  makeMixedConflictScene,
  makeNearestCentreScene,
  makeRefitScene,
  makeShortBaselineAttachmentScene,
  makeUninformativePairScene,
  MISSING,
  toCamera,
  type Point,
  type Scene
} from './multi-camera-association-reference';

function encode(scene: Scene) {
  const cameraPoses: number[] = [];
  const pinhole: number[] = [];
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const slotsPerCamera = scene.rows.length / scene.cameras.length;
  const boxEvidence = {
    tooFewPoints: 0,
    degenerate: 0,
    upUnavailable: GPU_OBJECT_BOX_FLAGS.upUnavailable,
    candidateOverflow: GPU_OBJECT_BOX_FLAGS.candidateOverflow,
    invalidParameters: GPU_OBJECT_BOX_FLAGS.invalidParameters,
    uncertifiedGeometry: GPU_OBJECT_BOX_FLAGS.uncertifiedGeometry
  };
  const cameraInputs = scene.cameras.map((camera, cameraIndex) => {
    const [right, down, forward] = camera.axes;
    const poseRows = camera.origin.flatMap((coordinate, axis) => [
      right[axis],
      down[axis],
      forward[axis],
      coordinate
    ]);
    cameraPoses.push(...packGPUPoseRecord(poseRows));
    pinhole.push(...packGPUPinholeRecord(camera.intrinsics ?? {fx: 16, fy: 16, cx: 16, cy: 16}));

    const detections = new Uint32Array(10 * slotsPerCamera);
    const boxes = new Uint32Array(layout.strideWords * slotsPerCamera);
    const embeddings = new Float32Array(EMBEDDING_DIMENSION * slotsPerCamera);
    const depth = new Float32Array((camera.width ?? IMAGE_SIZE) * (camera.height ?? IMAGE_SIZE));
    const detectionFloats = new Float32Array(detections.buffer);
    const boxFloats = new Float32Array(boxes.buffer);
    for (let slot = 0; slot < slotsPerCamera; slot++) {
      const observation = scene.rows[cameraIndex * slotsPerCamera + slot];
      const box = slot * layout.strideWords;
      boxes[box + layout.status] = GPU_OBJECT_BOX_STATUS.tooFewPoints;
      if (!observation) continue;
      if (observation.boxFailure) {
        boxes[box + layout.status] =
          observation.boxFailure === 'tooFewPoints'
            ? GPU_OBJECT_BOX_STATUS.tooFewPoints
            : GPU_OBJECT_BOX_STATUS.degenerate;
        boxes[box + layout.flags] = boxEvidence[observation.boxFailure];
        boxes[box + layout.supportPixelCount] = observation.boxSupport ?? 0;
      }
      if (observation.pixel) {
        const row = slot * 10;
        const [column, line] = observation.pixel;
        detections[row] = 1;
        detections[row + 1] = observation.classId;
        // With an interior point, the bounding box centre is deliberately displaced right by 4 px.
        detectionFloats.set(
          [
            observation.score ?? 1,
            column - 1,
            line - 1,
            column + (observation.interior ? 9 : 1),
            line + 1
          ],
          row + 2
        );
        if (observation.interior) {
          detections[row + 7] = 1;
          detectionFloats.set(observation.pixel, row + 8);
        }
      }
      if (observation.point) {
        boxes[box + layout.status] = GPU_OBJECT_BOX_STATUS.partial;
        boxes[box + layout.classId] = observation.classId;
        boxes[box + layout.objectId] = slot;
        boxes[box + layout.supportPixelCount] = observation.boxSupport ?? 12;
        boxFloats[box + layout.confidence] = observation.score ?? 1;
        boxFloats.set(toCamera(camera, observation.point), box + layout.center);
        boxFloats.set([2, 1, 0.5], box + layout.size);
        boxFloats.set([0, -1, 0], box + layout.up);
      }
      if (observation.embedding) embeddings.set(observation.embedding, slot * EMBEDDING_DIMENSION);
    }
    for (const [cell, value] of Object.entries(camera.occluders ?? {})) depth[Number(cell)] = value;
    return {detections, boxes, embeddings, depth};
  });
  return {
    cameraPoses: Float32Array.from(cameraPoses),
    pinhole: Float32Array.from(pinhole),
    cameraValidity: Uint32Array.from(scene.cameras, camera => Number(camera.available)),
    cameraInputs
  };
}

async function makeFixture(
  scene: Scene,
  trackCapacity: number,
  withInputComplete = true,
  withFrameStamp = false,
  withBoxes = false
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const offset = 4;
  const uints = (count: number) =>
    fixture.view('uint32', new Uint32Array(count).fill(0xdeadbeef), offset);
  const floats = (values: Float32Array) => fixture.view('float32', values, offset);
  const words = (values: Uint32Array) => fixture.view('uint32', values, offset);
  const first = encode(scene);
  const parameters = words(getGPUMultiCameraAssociationParameterValues());
  const inputComplete = withInputComplete ? words(Uint32Array.of(1)) : undefined;
  const cameraToRig = floats(first.cameraPoses);
  const intrinsics = floats(first.pinhole);
  const frameStamp = withFrameStamp
    ? words(packGPUFrameStamp({frameIndex: 0, timestampMicroseconds: 0}))
    : undefined;
  const cameraValidity = words(first.cameraValidity);
  const state = words(
    new Uint32Array(
      getGPUMultiCameraAssociationTrackStateWordCount(trackCapacity, EMBEDDING_DIMENSION)
    )
  );
  const cameras = first.cameraInputs.map(camera => ({
    detections: words(camera.detections),
    objectBoxes: words(camera.boxes),
    embeddings: floats(camera.embeddings),
    depth: floats(camera.depth)
  }));
  const ids = uints(scene.rows.length);
  const validity = uints(scene.rows.length);
  const tracks = uints(trackCapacity * 8);
  const fusedBoxes = withBoxes
    ? uints(trackCapacity * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords)
    : undefined;
  const membership = uints(trackCapacity * cameras.length);
  const visibility = uints(trackCapacity * cameras.length);
  const count = uints(1);
  const requiredCount = uints(1);
  const overflow = uints(1);
  const invalidCount = uints(1);
  const unresolvedCount = uints(1);
  const iterationLimitReached = uints(1);
  const complete = uints(1);
  const converged = uints(1);
  const candidateOverflow = uints(1);
  const status = {
    count,
    requiredCount,
    overflow,
    invalidCount,
    unresolvedCount,
    iterationLimitReached,
    complete,
    converged,
    candidateOverflow
  };
  try {
    fixture.graph.add(
      new GPUMultiCameraAssociation({
        cameras: cameras.map((camera, index) => ({
          width: scene.cameras[index].width ?? IMAGE_SIZE,
          height: scene.cameras[index].height ?? IMAGE_SIZE,
          detections: camera.detections.view,
          objectBoxes: camera.objectBoxes.view,
          embeddings: camera.embeddings.view,
          occlusionDepth: camera.depth.view
        })),
        cameraToRig: cameraToRig.view,
        intrinsics: intrinsics.view,
        cameraValidity: cameraValidity.view,
        frameStamp: frameStamp?.view,
        parameters: parameters.view,
        embeddingDimension: EMBEDDING_DIMENSION,
        trackCapacity,
        trackState: state.view,
        inputComplete: inputComplete?.view,
        output: {
          tracks: tracks.view,
          boxes: fusedBoxes?.view,
          objectIds: ids.view,
          validity: validity.view,
          membership: membership.view,
          visibility: visibility.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            invalidCount: invalidCount.view,
            unresolvedCount: unresolvedCount.view,
            iterationLimitReached: iterationLimitReached.view,
            complete: complete.view,
            converged: converged.view,
            candidateOverflow: candidateOverflow.view
          }
        }
      })
    );
  } catch (error) {
    fixture.destroy();
    throw error;
  }

  return {
    destroy: fixture.destroy,
    seedLastOrdinal(value: number) {
      state.buffer.write(Uint32Array.of(value), offset);
    },
    async submit(
      frame: Scene & {firstCameraFocalLengthOverride?: number},
      settings: GPUMultiCameraAssociationSettings = {},
      invalidSettings = false,
      stamp?: GPUCameraFrameStamp
    ) {
      const input = encode(frame);
      if (frame.firstCameraFocalLengthOverride !== undefined) {
        // Inject malformed resident calibration after the validating host packer has run.
        input.pinhole[GPU_PINHOLE_RECORD_LAYOUT.fx] = frame.firstCameraFocalLengthOverride;
      }
      cameraToRig.buffer.write(input.cameraPoses, offset);
      intrinsics.buffer.write(input.pinhole, offset);
      if (frameStamp && stamp) frameStamp.buffer.write(packGPUFrameStamp(stamp), offset);
      cameraValidity.buffer.write(input.cameraValidity, offset);
      for (const [cameraIndex, camera] of cameras.entries()) {
        const values = input.cameraInputs[cameraIndex];
        camera.detections.buffer.write(values.detections, offset);
        camera.objectBoxes.buffer.write(values.boxes, offset);
        camera.embeddings.buffer.write(values.embeddings, offset);
        camera.depth.buffer.write(values.depth, offset);
      }
      const parameterWords = getGPUMultiCameraAssociationParameterValues(settings);
      if (invalidSettings) parameterWords[7] = 2;
      parameters.buffer.write(parameterWords, offset);
      inputComplete?.buffer.write(Uint32Array.of(Number(frame.complete !== false)), offset);
      await fixture.run();
      const [objectIds, validityWords, trackBytes, memberRows, visibilityCodes, statusEntries] =
        await Promise.all([
          readIntegers(ids.buffer, offset),
          readIntegers(validity.buffer, offset),
          tracks.buffer.readAsync(offset),
          readIntegers(membership.buffer, offset),
          readIntegers(visibility.buffer, offset),
          Promise.all(
            Object.entries(status).map(
              async ([name, output]) =>
                [name, (await readIntegers(output.buffer, offset))[0]] as const
            )
          )
        ]);
      return {
        boxWords: fusedBoxes ? await readIntegers(fusedBoxes.buffer, offset) : undefined,
        objectIds,
        validityWords,
        trackWords: Array.from(
          new Uint32Array(trackBytes.buffer, trackBytes.byteOffset, trackBytes.byteLength / 4)
        ),
        trackFloats: Array.from(
          new Float32Array(trackBytes.buffer, trackBytes.byteOffset, trackBytes.byteLength / 4)
        ),
        memberRows,
        visibilityCodes,
        status: Object.fromEntries(statusEntries)
      };
    }
  };
}

function compare(
  actual: Awaited<ReturnType<Awaited<ReturnType<typeof makeFixture>>['submit']>>,
  expected: ReturnType<ReturnType<typeof createAssociationReference>>,
  centerTolerance = CENTER_TOLERANCE
): void {
  expect(actual.objectIds, JSON.stringify(actual.status)).toEqual(expected.ids);
  expect(actual.validityWords).toEqual(expected.ids.map(id => Number(id !== MISSING)));
  expect(actual.memberRows).toEqual(expected.membership);
  expect(actual.visibilityCodes).toEqual(expected.visibility);
  expect(actual.status).toEqual(expected.status);
  for (const [slot, track] of expected.tracks.entries()) {
    const start = slot * 8;
    expect(actual.trackWords.slice(start, start + 3)).toEqual(
      track ? [track.id, track.classId, track.missed] : [MISSING, MISSING, 0]
    );
    expect(actual.trackWords.slice(start + 6, start + 8)).toEqual(
      track ? [track.observationCount, track.centerUpdated] : [0, 0]
    );
    for (let axis = 0; axis < 3; axis++) {
      const value = actual.trackFloats[start + 3 + axis];
      if (track) {
        expect(Number.isFinite(value)).toBe(true);
        expect(Math.abs(value - track.point[axis])).toBeLessThan(centerTolerance);
      } else {
        expect(Number.isNaN(value)).toBe(true);
      }
    }
  }
}

it('keeps IDs through camera handover, bearing-only updates, occlusion and expiry', async () => {
  const frames = makeHandoverScenes();
  const oracle = createAssociationReference(3);
  const fixture = await makeFixture(frames[0], 3);
  try {
    const settings = {maximumMissedFrames: 1};
    for (const frame of frames) {
      compare(await fixture.submit(frame, settings), oracle(frame, settings));
    }

    const reset = {maximumMissedFrames: 1, reset: 1} as const;
    const replay = await fixture.submit(frames[0], reset);
    compare(replay, oracle(frames[0], reset));
    expect(replay.objectIds).toEqual([0, 1, 0, MISSING, MISSING, 1, 0, 1]);
    expect(replay.visibilityCodes.slice(0, 4)).toEqual([1, 1, 2, 1]);

    const invalid = await fixture.submit(frames[4], settings, true);
    expect(invalid.status['complete']).toBe(0);
    expect(invalid.objectIds.every(id => id === MISSING)).toBe(true);
    expect(invalid.trackWords[0]).toBe(0);
    expect(invalid.trackWords[8]).toBe(1);
    // A malformed settings update holds track state. The next valid frame still hands over ID 0.
    compare(await fixture.submit(frames[1], settings), oracle(frames[1], settings));
  } finally {
    fixture.destroy();
  }
});

it('matches complete-link gates, exact tie order, overflow, cheirality and reprojection refusals', async () => {
  const frames = makeGateScenes();
  const fixture = await makeFixture(frames[0], 1);
  const oracle = createAssociationReference(1);
  const settings = {reset: 1, maximumReprojectionError: 1} as const;
  try {
    for (const frame of frames) {
      compare(await fixture.submit(frame, settings), oracle(frame, settings));
    }
  } finally {
    fixture.destroy();
  }
});

it('refits a noisy centre with all three views instead of retaining a pair seed', async () => {
  const scene = makeRefitScene();
  const fixture = await makeFixture(scene, 2);
  try {
    const actual = await fixture.submit(scene);
    // The float64 ray-distance oracle and float32 algebraic DLT have different noisy objectives.
    compare(actual, createAssociationReference(2)(scene), 0.04);
    // At Z ≈ 8 and focal length 16, mean vertical offset 1/6 px implies Y ≈ 1/12 m.
    expect(actual.trackFloats[4]).toBeGreaterThan(0.06);
    expect(actual.trackFloats[4]).toBeLessThan(0.1);
    expect(actual.trackWords[6]).toBe(3);
  } finally {
    fixture.destroy();
  }
});

it('reports a malformed enabled box and clears its row on the next frame', async () => {
  const fixtureScene = makeGateScenes()[0];
  const malformed: Scene = {
    cameras: fixtureScene.cameras,
    rows: [{classId: 3, point: [1, 0, -4]}, null, {classId: 7, point: [1, 0, 4]}, null]
  };
  const corrected: Scene = {...malformed, rows: [null, null, malformed.rows[2], null]};
  const fixture = await makeFixture(malformed, 2);
  try {
    const first = await fixture.submit(malformed);
    expect(first.objectIds).toEqual([MISSING, MISSING, 0, MISSING]);
    expect(first.status).toMatchObject({invalidCount: 1, unresolvedCount: 0, complete: 0});
    const second = await fixture.submit(corrected);
    expect(second.objectIds).toEqual(first.objectIds);
    expect(second.status).toMatchObject({invalidCount: 0, complete: 1});
  } finally {
    fixture.destroy();
  }
});

it('admits a redundant bearing after an independent pair localizes all three views', async () => {
  const scene = makeUninformativePairScene();
  const fixture = await makeFixture(scene, 2);
  try {
    const actual = await fixture.submit(scene);
    compare(actual, createAssociationReference(2)(scene));
    expect(actual.objectIds).toEqual([0, MISSING, 0, MISSING, 0, MISSING]);
    expect(actual.memberRows.slice(0, 3)).toEqual([0, 2, 4]);
    expect(actual.trackWords[6]).toBe(3);
    expect(actual.trackFloats[5]).toBeCloseTo(4, 4);
  } finally {
    fixture.destroy();
  }
});

it('accepts an 11.3 micrometre diagonal baseline and recovers 40 micrometre depth', async () => {
  const scene = makeDiagonalBaselineScene();
  const fixture = await makeFixture(scene, 2);
  try {
    const actual = await fixture.submit(scene);
    compare(actual, createAssociationReference(2)(scene), 5e-8);
    expect(actual.objectIds).toEqual([0, MISSING, 0, MISSING]);
    expect(actual.trackWords[6]).toBe(2);
    expect(Math.abs(actual.trackFloats[5] - 0.00004)).toBeLessThan(5e-8);
  } finally {
    fixture.destroy();
  }
});

it('reports a conflicting singleton and withholds its inconsistent metric centre', async () => {
  const conflict = makeMixedConflictScene(true);
  const aligned = makeMixedConflictScene(false);
  const fixture = await makeFixture(conflict, 2);
  const oracle = createAssociationReference(2);
  try {
    const first = await fixture.submit(conflict);
    compare(first, oracle(conflict));
    expect(first.objectIds).toEqual([MISSING, MISSING]);
    expect(first.status).toMatchObject({
      count: 0,
      invalidCount: 1,
      unresolvedCount: 1,
      complete: 0
    });

    const accepted = await fixture.submit(aligned);
    compare(accepted, oracle(aligned));
    expect(accepted.objectIds).toEqual([0, MISSING]);
    expect(accepted.status['complete']).toBe(1);

    const repeatedConflict = await fixture.submit(conflict);
    compare(repeatedConflict, oracle(conflict));
    expect(repeatedConflict.objectIds).toEqual([MISSING, MISSING]);
    expect(repeatedConflict.trackWords[7]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('publishes box record loss without an upstream completeness view', async () => {
  const cameras = makeMixedConflictScene(false).cameras;
  const frame = (
    boxFailure: 'candidateOverflow' | 'invalidParameters' | 'uncertifiedGeometry' | 'tooFewPoints'
  ): Scene => ({cameras, rows: [{classId: MISSING, boxFailure}, null]});
  const fixture = await makeFixture(frame('candidateOverflow'), 2, false);
  const oracle = createAssociationReference(2);
  try {
    for (const [boxFailure, candidateOverflow, complete] of [
      ['candidateOverflow', 1, 0],
      ['invalidParameters', 0, 0],
      ['uncertifiedGeometry', 0, 0],
      ['tooFewPoints', 0, 1]
    ] as const) {
      const scene = frame(boxFailure);
      const actual = await fixture.submit(scene);
      compare(actual, oracle(scene));
      expect(actual.status).toMatchObject({
        count: 0,
        invalidCount: 0,
        unresolvedCount: 0,
        overflow: 0,
        candidateOverflow,
        complete
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the highest-score descriptor to hand over against a geometrically closer live track', async () => {
  const [first, handover] = makeAppearanceHandoverScenes();
  const fixture = await makeFixture(first, 3);
  const settings = {minimumCosineSimilarity: 0.7};
  const oracle = createAssociationReference(3, settings);
  try {
    const initial = await fixture.submit(first, settings);
    compare(initial, oracle(first));
    expect(initial.objectIds).toEqual([0, 1, 0, MISSING, MISSING, MISSING]);

    // The new descriptor has cosine 0.8 to the chosen representative, 0.28 to the earlier
    // member, and -0.28 to the competing track exactly at the new position.
    const actual = await fixture.submit(handover, settings);
    compare(actual, oracle(handover));
    expect(actual.objectIds[4]).toBe(0);
    expect(actual.trackWords[10]).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('breaks an equal temporal cost between live tracks by lowest track slot', async () => {
  const cameras = makeGateScenes()[0].cameras;
  const point = [1, 0, 4] as const;
  const observation = {classId: 3, point};
  const first = {cameras, rows: [observation, observation, null, null]};
  const next = {cameras, rows: [null, null, observation, null]};
  const fixture = await makeFixture(first, 3);
  const oracle = createAssociationReference(3);
  try {
    const initial = await fixture.submit(first);
    compare(initial, oracle(first));
    expect(initial.objectIds).toEqual([0, 1, MISSING, MISSING]);
    const actual = await fixture.submit(next);
    compare(actual, oracle(next));
    expect(actual.objectIds).toEqual([MISSING, MISSING, 0, MISSING]);
    expect(actual.trackWords[10]).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('samples aligned depth at the nearest integer centre and respects half-open bounds', async () => {
  const cases = [
    [0.75, 0, 4],
    [0.75, 1, 2],
    [-0.5, 0, 2],
    [31.5, 31, 3]
  ] as const;
  const fixture = await makeFixture(makeNearestCentreScene(0.75, 0), 1);
  const settings = {reset: 1} as const;
  const oracle = createAssociationReference(1, settings);
  try {
    for (const [pixel, occluder, visibility] of cases) {
      const scene = makeNearestCentreScene(pixel, occluder);
      const actual = await fixture.submit(scene, settings);
      compare(actual, oracle(scene));
      expect(actual.visibilityCodes).toEqual([1, visibility]);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses uint32 rig validity and ignores stale loss in an unavailable camera', async () => {
  const scene = makeNearestCentreScene(0.75, 0);
  const dropped: Scene = {
    cameras: [scene.cameras[0], {...scene.cameras[1], available: false}],
    rows: [scene.rows[0], null, {classId: MISSING, boxFailure: 'candidateOverflow'}, null]
  };
  const available: Scene = {...dropped, cameras: scene.cameras};
  const fixture = await makeFixture(dropped, 1, false);
  const oracle = createAssociationReference(1);
  try {
    const first = await fixture.submit(dropped);
    compare(first, oracle(dropped));
    expect(first.status).toMatchObject({complete: 1, candidateOverflow: 0});
    expect(first.visibilityCodes).toEqual([1, 0]);

    const second = await fixture.submit(available);
    compare(second, oracle(available));
    expect(second.status).toMatchObject({complete: 0, candidateOverflow: 1});
  } finally {
    fixture.destroy();
  }
});

it('ages by elapsed source frames before matching and when publishing misses', async () => {
  const visible = makeNearestCentreScene(0.75, 0);
  const absent: Scene = {...visible, rows: visible.rows.map(() => null)};
  const settings = {maximumMissedFrames: 2};
  const fixture = await makeFixture(visible, 1);
  const oracle = createAssociationReference(1, settings);
  try {
    const sequence = [
      {scene: visible, gap: 1, id: 0, misses: 0},
      {scene: absent, gap: 2, id: 0, misses: 2},
      {scene: visible, gap: 1, id: 0, misses: 0},
      {scene: visible, gap: 3, id: 0, misses: 0},
      {scene: visible, gap: 10, id: 1, misses: 0},
      {scene: absent, gap: 0xffffffff, id: MISSING, misses: 0}
    ];
    for (const {scene, gap, id, misses} of sequence) {
      const frameSettings = {...settings, frameGap: gap};
      const actual = await fixture.submit(scene, frameSettings);
      compare(actual, oracle(scene, frameSettings));
      expect(actual.trackWords[0]).toBe(id);
      expect(actual.trackWords[2]).toBe(misses);
    }
  } finally {
    fixture.destroy();
  }
});

it('distinguishes an occupied failed box fit from a vacant slot', async () => {
  const cameras = makeMixedConflictScene(false).cameras;
  const cases = [
    {boxFailure: 'upUnavailable', boxSupport: 5, complete: 0},
    {boxFailure: 'upUnavailable', boxSupport: 0, complete: 1},
    {boxFailure: 'tooFewPoints', boxSupport: 1, complete: 0},
    {boxFailure: 'degenerate', boxSupport: 8, complete: 0},
    {boxFailure: 'tooFewPoints', boxSupport: 0, complete: 1}
  ] as const;
  const makeScene = (record: (typeof cases)[number]): Scene => ({
    cameras,
    rows: [{classId: MISSING, boxFailure: record.boxFailure, boxSupport: record.boxSupport}, null]
  });
  const fixture = await makeFixture(makeScene(cases[0]), 2, false);
  const oracle = createAssociationReference(2);
  try {
    for (const record of cases) {
      const scene = makeScene(record);
      const actual = await fixture.submit(scene);
      compare(actual, oracle(scene));
      expect(actual.status).toMatchObject({
        count: 0,
        candidateOverflow: 0,
        complete: record.complete
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('attaches the middle camera when only the outer pair clears the minimum baseline', async () => {
  const scene = makeShortBaselineAttachmentScene();
  const fixture = await makeFixture(scene, 2);
  try {
    const actual = await fixture.submit(scene);
    compare(actual, createAssociationReference(2)(scene), 5e-8);
    expect(actual.objectIds).toEqual([0, MISSING, 0, MISSING, 0, MISSING]);
    expect(actual.memberRows.slice(0, 3)).toEqual([0, 2, 4]);
    expect(actual.trackWords[6]).toBe(3);
    expect(Math.abs(actual.trackFloats[5] - 0.00004)).toBeLessThan(5e-8);
  } finally {
    fixture.destroy();
  }
});

it('uses shared frame stamps across a low-word rollover and rejects regressing or duplicate frames', async () => {
  const scene = makeNearestCentreScene(0.75, 0);
  const fixture = await makeFixture(scene, 1, true, true);
  const settings = {maximumMissedFrames: 2};
  const stamp = (frameIndex: bigint) => ({frameIndex, timestampMicroseconds: frameIndex * 20n});
  try {
    const before = await fixture.submit(scene, settings, false, stamp(0xffffffffn));
    expect(before.objectIds[0]).toBe(0);
    const next = await fixture.submit(scene, settings, false, stamp(0x100000000n));
    expect(next.objectIds[0]).toBe(0);
    expect(next.status['complete']).toBe(1);
    for (const stale of [0xffffffffn, 0x100000000n]) {
      const rejected = await fixture.submit(scene, settings, false, stamp(stale));
      expect(rejected.objectIds[0]).toBe(MISSING);
      expect(rejected.trackWords[0]).toBe(0);
      expect(rejected.status['complete']).toBe(0);
    }
    // Skip two full frames from the last accepted stamp. This remains the same track.
    const matched = await fixture.submit(scene, settings, false, stamp(0x100000003n));
    expect(matched.objectIds[0]).toBe(0);
    // A low-word difference of one would match; the high-word difference ages the track out.
    const expired = await fixture.submit(scene, settings, false, stamp(0x200000004n));
    expect(expired.objectIds[0]).toBe(1);
    expect(expired.status['complete']).toBe(1);
    const reset = await fixture.submit(scene, {...settings, reset: 1}, false, stamp(2n));
    expect(reset.objectIds[0]).toBe(0);
    expect(reset.status['complete']).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('fuses real box-fitter outputs from two camera frames into a v1 rig-frame record', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeHandoverScenes()[0];
  const cameras = [scene.cameras[0], scene.cameras[2]];
  const grid = {width: 8, height: 4};
  const offset = 4;
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const uints = (length: number) => fixture.view('uint32', new Uint32Array(length), offset);
  const floats = (data: Float32Array) => fixture.view('float32', data, offset);
  const worldCorners: Point[] = [0, 2].flatMap(x =>
    [-0.5, 0.5].flatMap(y => [3.75, 4.25].map((z): Point => [x, y, z]))
  );
  const labels = new Uint32Array(grid.width * grid.height).fill(MISSING);
  const validity = new Uint32Array(labels.length);
  const cornerPixels = [9, 10, 11, 12, 17, 18, 19, 20];
  for (const pixel of cornerPixels) {
    labels[pixel] = 0;
    validity[pixel] = 1;
  }
  const labelPort = fixture.view('uint32', labels, offset);
  const validityPort = fixture.view('uint32', validity, offset);
  const tracks = uints(16);
  const objectIds = uints(2);
  const boxes = uints(2 * layout.strideWords);
  const complete = uints(1);
  const fittedBoxes = cameras.map(() => uints(layout.strideWords));

  try {
    const perCamera = cameras.map((camera, cameraIndex) => {
      const points = new Float32Array(labels.length * 3);
      for (const [row, pixel] of cornerPixels.entries()) {
        points.set(toCamera(camera, worldCorners[row]), pixel * 3);
      }
      const fitted = fittedBoxes[cameraIndex];
      fixture.graph.add(
        new GPUObjectBoxes3D({
          id: `box-fit-${cameraIndex}`,
          grid,
          objectCount: 1,
          labels: labelPort.view,
          pointMap: fixture.view('float32x3', points, offset).view,
          validity: validityPort.view,
          lowerPercentile: 0,
          upperPercentile: 1,
          output: {boxes: fitted.view}
        })
      );
      return {...grid, objectBoxes: fitted.view};
    });
    const calibration = encode({cameras, rows: [null, null, null, null]});
    fixture.graph.add(
      new GPUMultiCameraAssociation({
        cameras: perCamera,
        cameraToRig: floats(calibration.cameraPoses).view,
        intrinsics: floats(calibration.pinhole).view,
        cameraValidity: fixture.view('uint32', calibration.cameraValidity, offset).view,
        trackCapacity: 2,
        trackState: uints(getGPUMultiCameraAssociationTrackStateWordCount(2)).view,
        parameters: fixture.view('uint32', getGPUMultiCameraAssociationParameterValues(), offset)
          .view,
        output: {
          tracks: tracks.view,
          objectIds: objectIds.view,
          validity: uints(2).view,
          boxes: boxes.view,
          membership: uints(4).view,
          visibility: uints(4).view,
          status: {
            count: uints(1).view,
            requiredCount: uints(1).view,
            overflow: uints(1).view,
            invalidCount: uints(1).view,
            unresolvedCount: uints(1).view,
            iterationLimitReached: uints(1).view,
            complete: complete.view,
            converged: uints(1).view
          }
        }
      })
    );
    await fixture.run();
    for (const [cameraIndex, fitted] of fittedBoxes.entries()) {
      const fittedFloats = await readFloats(fitted.buffer, offset);
      const expectedLocalCenter = toCamera(cameras[cameraIndex], [1, 0, 4]);
      for (const [axis, expected] of expectedLocalCenter.entries()) {
        expect(
          Math.abs(fittedFloats[layout.center + axis] - expected),
          `camera ${cameraIndex} box centre axis ${axis}`
        ).toBeLessThan(CENTER_TOLERANCE);
      }
    }
    expect(await readIntegers(objectIds.buffer, offset)).toEqual([0, 0]);
    expect((await readIntegers(complete.buffer, offset))[0]).toBe(1);
    const boxWords = await readIntegers(boxes.buffer, offset);
    const boxFloats = await readFloats(boxes.buffer, offset);
    expect(boxWords[layout.objectId]).toBe(0);
    expect(boxWords[layout.status]).toBe(GPU_OBJECT_BOX_STATUS.ok);
    expect(boxWords[layout.supportPixelCount]).toBe(16);
    expect(boxWords[layout.strideWords + layout.objectId]).toBe(MISSING);
    const expectVector = (start: number, expected: Point) => {
      for (const [axis, value] of expected.entries()) {
        expect(Number.isFinite(boxFloats[start + axis])).toBe(true);
        expect(Math.abs(boxFloats[start + axis] - value)).toBeLessThan(CENTER_TOLERANCE);
      }
    };
    expectVector(layout.center, [1, 0, 4]);
    expectVector(layout.size, [2, 1, 0.5]);
    expectVector(layout.up, [0, -1, 0]);
    expect(boxFloats[layout.yaw]).toBeCloseTo(0, 4);

    labelPort.buffer.write(new Uint32Array(labels.length).fill(MISSING), offset);
    await fixture.run();
    expect((await readIntegers(tracks.buffer, offset))[0]).toBe(0);
    expect(await readIntegers(objectIds.buffer, offset)).toEqual([MISSING, MISSING]);
    const absent = await readIntegers(boxes.buffer, offset);
    expect(absent[layout.objectId]).toBe(MISSING);
    expect(absent[layout.status]).toBe(GPU_OBJECT_BOX_STATUS.tooFewPoints);
  } finally {
    fixture.destroy();
  }
});

const IDENTITY_AXES = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1]
] as const;

it('keeps an exact metric-to-bearing match under a common world translation', async () => {
  const scene = (origin: number): Scene => ({
    cameras: [0, 1 / 16].map(y => ({
      axes: IDENTITY_AXES,
      origin: [origin, y, 0],
      available: true,
      width: 640,
      height: 640,
      intrinsics: {fx: 1024, fy: 1024, cx: 320, cy: 320}
    })),
    rows: [
      {classId: 5, point: [origin + 1 / 1024, 0, 1 / 4]},
      {classId: 5, pixel: [324, 64]}
    ]
  });
  const fixture = await makeFixture(scene(0), 1);
  try {
    for (const origin of [0, 32768]) {
      const actual = await fixture.submit(scene(origin), {reset: 1});
      expect(actual.objectIds).toEqual([0, 0]);
      expect(actual.validityWords).toEqual([1, 1]);
      expect(actual.memberRows).toEqual([0, 1]);
      expect(actual.status).toMatchObject({
        count: 1,
        unresolvedCount: 0,
        complete: 1
      });
      const translated = scene(origin);
      const first = await fixture.submit(
        {...translated, rows: [translated.rows[0], null]},
        {reset: 1}
      );
      expect(first.objectIds).toEqual([0, MISSING]);
      const next = await fixture.submit({...translated, rows: [null, translated.rows[1]]});
      expect(next.objectIds).toEqual([MISSING, 0]);
      expect(next.memberRows).toEqual([MISSING, 1]);
      expect(next.trackWords.slice(0, 3)).toEqual([0, 5, 0]);
      expect(next.status).toMatchObject({count: 1, unresolvedCount: 0, complete: 1});
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves the committed metric mean at ordinary world origins', async () => {
  const scene = (centres: readonly number[]): Scene => ({
    cameras: Array.from({length: 3}, () => ({
      axes: IDENTITY_AXES,
      origin: [0, 0, 0],
      available: true
    })),
    rows: Array.from({length: 3}, (_, index) =>
      index < centres.length ? {classId: 5, point: [centres[index], 0, 4]} : null
    )
  });
  const fixture = await makeFixture(scene([0.25, -0.2]), 1);
  try {
    for (const centres of [
      [0.25, -0.2],
      [0.1, -0.09],
      [-0.22, 0, 0.22]
    ]) {
      const actual = await fixture.submit(scene(centres), {reset: 1});
      const encoded = Float32Array.from(centres);
      // For these fixtures the arithmetic mean of the encoded words is exactly representable.
      const mean = encoded.reduce((sum, coordinate) => sum + coordinate, 0) / encoded.length;
      expect(actual.trackWords[6]).toBe(centres.length);
      expect(actual.trackFloats[3]).toBe(mean);
      expect(actual.status).toMatchObject({count: 1, complete: 1});
    }
    // Distinct centres in the committed coordinate range keep its sequential float32 mean.
    const ordinary = await fixture.submit(scene([90000, 90000, 90000.046875]), {reset: 1});
    expect(ordinary.trackFloats[3]).toBe(90000.0234375);
    expect(ordinary.trackWords[6]).toBe(3);
  } finally {
    fixture.destroy();
  }
});

it('fits three identical metric centres at large origins without moving their mean', async () => {
  const scene = (origin: number): Scene => {
    const point = [origin + 1 / 64, 0, 4] as const;
    return {
      cameras: Array.from({length: 3}, () => ({
        axes: IDENTITY_AXES,
        origin: [origin, 0, 0],
        available: true
      })),
      rows: Array.from({length: 3}, () => ({classId: 5, point}))
    };
  };
  const fixture = await makeFixture(scene(90000), 2);
  try {
    for (const origin of [0, 90000, 500000]) {
      const actual = await fixture.submit(scene(origin), {
        reset: 1,
        maximumDistance: 0.005
      });
      expect(actual.objectIds).toEqual([0, 0, 0]);
      expect(actual.trackWords[6]).toBe(3);
      expect(actual.trackFloats.slice(3, 6)).toEqual([Math.fround(origin + 1 / 64), 0, 4]);
      expect(actual.status).toMatchObject({
        count: 1,
        requiredCount: 1,
        unresolvedCount: 0,
        complete: 1
      });
    }
    for (const origin of [0, 500000]) {
      const singleton = scene(origin);
      const actual = await fixture.submit(
        {
          cameras: singleton.cameras.map((camera, index) => ({
            ...camera,
            available: index === 0
          })),
          rows: [{classId: 5, point: [origin, 0, 4]}, null, null]
        },
        {reset: 1}
      );
      expect(actual.objectIds).toEqual([0, MISSING, MISSING]);
      expect(actual.trackFloats.slice(3, 6)).toEqual([origin, 0, 4]);
      expect(actual.status).toMatchObject({
        count: 1,
        invalidCount: 0,
        unresolvedCount: 0,
        complete: 1
      });
    }
    const unequal = scene(500000);
    const actual = await fixture.submit(
      {
        ...unequal,
        rows: [0, 0, 3 / 16].map(localX => ({classId: 5, point: [500000 + localX, 0, 4]}))
      },
      {reset: 1}
    );
    expect(actual.objectIds).toEqual([0, 0, 0]);
    expect(actual.trackWords[6]).toBe(3);
    expect(actual.trackFloats.slice(3, 6)).toEqual([500000 + 1 / 16, 0, 4]);
  } finally {
    fixture.destroy();
  }
});

it('samples both sides of the internal half-pixel boundary and ignores invalid depths', async () => {
  const camera = {
    axes: IDENTITY_AXES,
    origin: [0, 0, 0] as const,
    available: true,
    width: 2,
    height: 1,
    intrinsics: {fx: 1, fy: 1, cx: 0, cy: 0}
  };
  const scene = (column: number, depth: number): Scene => ({
    cameras: [camera, {...camera, occluders: {0: depth, 1: 2}}],
    rows: [{classId: 1, point: [column, 0, 1]}, null, null, null]
  });
  const fixture = await makeFixture(scene(0.5, 0.25), 1);
  try {
    for (const [column, depth, visibility] of [
      [0.5 - 2 ** -25, 0.25, 2],
      [0.5, 0.25, 4],
      [0.25, -1, 4],
      [0.25, NaN, 4],
      [0.25, Infinity, 4],
      [0.25, 0, 4]
    ]) {
      const actual = await fixture.submit(scene(column, depth), {
        reset: 1,
        occlusionTolerance: 0
      });
      expect(actual.visibilityCodes).toEqual([1, visibility]);
      expect(actual.status).toMatchObject({complete: 1, invalidCount: 0});
    }
  } finally {
    fixture.destroy();
  }
});

it('admits exact bearings and in-frame visibility at any positive axial depth', async () => {
  const camera = {
    axes: IDENTITY_AXES,
    origin: [0, 0, 0] as const,
    available: true,
    width: 1,
    height: 1,
    intrinsics: {fx: 1, fy: 1, cx: 0, cy: 0}
  };
  const scene = (depth: number, withBearing = false): Scene => ({
    cameras: [camera, camera],
    rows: [
      {
        classId: 5,
        point: [0, 0, depth],
        pixel: withBearing ? [0, 0] : undefined
      },
      null,
      null,
      null
    ]
  });
  const fixture = await makeFixture(scene(2 ** -17), 1);
  try {
    for (const withBearing of [false, true]) {
      const actual = await fixture.submit(scene(2 ** -17, withBearing), {
        reset: 1
      });
      expect(actual.objectIds).toEqual([0, MISSING, MISSING, MISSING]);
      expect(actual.trackFloats.slice(3, 6)).toEqual([0, 0, 2 ** -17]);
      expect(actual.visibilityCodes).toEqual([1, 4]);
      expect(actual.status).toMatchObject({
        invalidCount: 0,
        unresolvedCount: 0,
        complete: 1
      });
    }
    for (const depth of [0, -1, NaN, Infinity]) {
      const actual = await fixture.submit(scene(depth), {reset: 1});
      expect(actual.validityWords).toEqual([0, 0, 0, 0]);
      expect(actual.status).toMatchObject({
        invalidCount: 1,
        unresolvedCount: 0,
        complete: 0
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('reports available producer overflow even with invalid focal length', async () => {
  const makeScene = (available: boolean | 2): Scene => ({
    cameras: [
      {
        axes: IDENTITY_AXES,
        origin: [0, 0, 0],
        available,
        intrinsics: {fx: 1, fy: 1, cx: 0, cy: 0}
      }
    ],
    rows: [{classId: MISSING, boxFailure: 'candidateOverflow'}, null]
  });
  const fixture = await makeFixture(makeScene(true), 1, false);
  try {
    for (const [focalLength, available, candidateOverflow, complete] of [
      [1, true, 1, 0],
      [0, true, 1, 0],
      [1, false, 0, 1],
      [1, 2, 0, 0]
    ] as const) {
      const actual = await fixture.submit(
        {...makeScene(available), firstCameraFocalLengthOverride: focalLength},
        {reset: 1}
      );
      expect(actual.status).toMatchObject({
        count: 0,
        invalidCount: 0,
        candidateOverflow,
        complete
      });
      expect(actual.validityWords).toEqual([0, 0]);
    }

    // A second, usable box shows that the calibration gate actually changes on replay.
    const availableScene = makeScene(true);
    const sceneWithGeometry: Scene = {
      ...availableScene,
      rows: [availableScene.rows[0], {classId: 7, point: [0, 0, 4]}]
    };
    const validCalibration = await fixture.submit(sceneWithGeometry, {reset: 1});
    expect(validCalibration.objectIds).toEqual([MISSING, 0]);
    expect(validCalibration.validityWords).toEqual([0, 1]);
    expect(validCalibration.status).toMatchObject({count: 1, candidateOverflow: 1, complete: 0});

    const invalidCalibration = await fixture.submit(
      {...sceneWithGeometry, firstCameraFocalLengthOverride: 0},
      {reset: 1}
    );
    expect(invalidCalibration.objectIds).toEqual([MISSING, MISSING]);
    expect(invalidCalibration.validityWords).toEqual([0, 0]);
    expect(invalidCalibration.status).toMatchObject({count: 0, candidateOverflow: 1, complete: 0});
  } finally {
    fixture.destroy();
  }
});

it('issues the final global ID without overwriting earlier outputs and restarts on reset', async () => {
  const scene: Scene = {
    cameras: [{axes: IDENTITY_AXES, origin: [0, 0, 0], available: true}],
    rows: [
      {classId: 1, point: [1, 0, 3]},
      {classId: 2, point: [-2, 1, 4]}
    ]
  };
  const fixture = await makeFixture(scene, 2);
  try {
    fixture.seedLastOrdinal(0xfffffffe);
    const exhausted = await fixture.submit(scene);
    expect(exhausted.objectIds).toEqual([0xfffffffe, MISSING]);
    expect(exhausted.validityWords).toEqual([1, 0]);
    expect(exhausted.memberRows).toEqual([0, MISSING]);
    expect(exhausted.trackFloats.slice(3, 6)).toEqual([1, 0, 3]);
    expect(exhausted.status).toEqual({
      count: 1,
      requiredCount: 2,
      overflow: 1,
      invalidCount: 0,
      unresolvedCount: 1,
      iterationLimitReached: 0,
      complete: 0,
      converged: 1,
      candidateOverflow: 0
    });
    const reset = await fixture.submit(scene, {reset: 1});
    expect(reset.objectIds).toEqual([0, 1]);
    expect(reset.validityWords).toEqual([1, 1]);
    expect(reset.status).toMatchObject({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      complete: 1
    });
    expect(await fixture.submit(scene, {reset: 1})).toEqual(reset);
  } finally {
    fixture.destroy();
  }
});

it('associates seeded shuffled detections under asymmetric camera poses with exact centres', async () => {
  const scenes = makeSeededAssociationScenes();
  const fixture = await makeFixture(scenes[0], 2);
  try {
    for (const scene of scenes) {
      const actual = await fixture.submit(scene, {reset: 1});
      expect(actual.objectIds).toEqual([0, 1, 1, 0]);
      expect(actual.validityWords).toEqual([1, 1, 1, 1]);
      expect(actual.memberRows).toEqual([0, 3, 1, 2]);
      expect(actual.visibilityCodes).toEqual([1, 1, 1, 1]);
      expect(actual.status).toEqual({
        count: 2,
        requiredCount: 2,
        overflow: 0,
        invalidCount: 0,
        unresolvedCount: 0,
        iterationLimitReached: 0,
        complete: 1,
        converged: 1,
        candidateOverflow: 0
      });
      // The camera transforms are signed permutations and dyadic translations. Both observations
      // of each point and their average are exactly representable in float32.
      expect(actual.trackFloats.slice(3, 6)).toEqual(scene.rows[0]!.point);
      expect(actual.trackFloats.slice(11, 14)).toEqual(scene.rows[1]!.point);
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects duplicate fitter IDs and occupied zero-support slots but accepts a vacant raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const grid = {width: 3, height: 3};
  const uints = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(0xdeadbeef));
  const labelWords = new Uint32Array(9).fill(MISSING);
  const labels = fixture.view('uint32', labelWords);
  const sourceIds = fixture.view('uint32', Uint32Array.of(7, 7));
  const records = uints(2 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords);
  const statuses = {
    count: uints(1),
    requiredCount: uints(1),
    overflow: uints(1),
    invalidCount: uints(1),
    unresolvedCount: uints(1),
    iterationLimitReached: uints(1),
    complete: uints(1),
    converged: uints(1)
  };
  const assignments = uints(2);
  const validity = uints(2);
  try {
    fixture.graph.add(
      new GPUObjectBoxes3D({
        grid,
        objectCount: 2,
        labels: labels.view,
        labelEncoding: 'object-id',
        objectIds: sourceIds.view,
        pointMap: fixture.view('float32x3', new Float32Array(27)).view,
        validity: fixture.view('uint32', new Uint32Array(9)).view,
        invalidFractionThreshold: 1,
        output: {boxes: records.view}
      })
    );
    fixture.graph.add(
      new GPUMultiCameraAssociation({
        cameras: [{...grid, objectBoxes: records.view}],
        cameraToWorld: fixture.view(
          'float32',
          packGPUPoseRecord([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
        ).view,
        intrinsics: fixture.view('float32', packGPUPinholeRecord({fx: 1, fy: 1, cx: 0, cy: 0}))
          .view,
        trackCapacity: 1,
        trackState: fixture.view(
          'uint32',
          new Uint32Array(getGPUMultiCameraAssociationTrackStateWordCount(1))
        ).view,
        parameters: fixture.view('uint32', getGPUMultiCameraAssociationParameterValues()).view,
        output: {
          objectIds: assignments.view,
          validity: validity.view,
          tracks: uints(8).view,
          membership: uints(1).view,
          visibility: uints(1).view,
          status: {
            count: statuses.count.view,
            requiredCount: statuses.requiredCount.view,
            overflow: statuses.overflow.view,
            invalidCount: statuses.invalidCount.view,
            unresolvedCount: statuses.unresolvedCount.view,
            iterationLimitReached: statuses.iterationLimitReached.view,
            complete: statuses.complete.view,
            converged: statuses.converged.view
          }
        }
      })
    );
    for (const [secondId, labelPixel, expectedFlag, complete] of [
      [7, 0, GPU_OBJECT_BOX_FLAGS.invalidObjectIds, 0],
      [8, 0, GPU_OBJECT_BOX_FLAGS.touchesImageBorder | GPU_OBJECT_BOX_FLAGS.occupied, 0],
      [8, 4, GPU_OBJECT_BOX_FLAGS.occupied, 0],
      [8, undefined, 0, 1]
    ] as const) {
      sourceIds.buffer.write(Uint32Array.of(7, secondId));
      labelWords.fill(MISSING);
      if (labelPixel !== undefined) labelWords[labelPixel] = 7;
      labels.buffer.write(labelWords);
      await fixture.run();
      const source = await readIntegers(records.buffer);
      expect(source[GPU_OBJECT_BOX_RECORD_LAYOUT.flags]).toBe(expectedFlag);
      expect(source[GPU_OBJECT_BOX_RECORD_LAYOUT.supportPixelCount]).toBe(0);
      if (secondId === 7) {
        expect(
          source[GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords + GPU_OBJECT_BOX_RECORD_LAYOUT.flags] &
            2048
        ).toBe(2048);
      }
      expect(await readIntegers(assignments.buffer)).toEqual([MISSING, MISSING]);
      expect(await readIntegers(validity.buffer)).toEqual([0, 0]);
      expect(
        await Promise.all(Object.values(statuses).map(output => readIntegers(output.buffer)))
      ).toEqual([[0], [0], [0], [0], [0], [0], [complete], [1]]);
    }
  } finally {
    fixture.destroy();
  }
});

it('applies an inclusive score floor to detections and positive-confidence boxes', async () => {
  const camera = {
    axes: IDENTITY_AXES,
    origin: [0, 0, 0] as const,
    available: true
  };
  const scene = (score: number): Scene => ({
    cameras: [camera, camera],
    rows: [
      {classId: 7, point: [0.25, -0.5, 4], score},
      {classId: 7, pixel: [17, 14], score}
    ]
  });
  const fixture = await makeFixture(scene(0.25), 1);
  try {
    const settings = {reset: 1, minimumScore: 0.5} as const;
    const rejected = await fixture.submit(scene(0.25), settings);
    expect(rejected.objectIds).toEqual([MISSING, MISSING]);
    expect(rejected.validityWords).toEqual([0, 0]);
    expect(rejected.status).toMatchObject({
      complete: 1,
      count: 0,
      invalidCount: 0,
      unresolvedCount: 0
    });
    const boundary = await fixture.submit(scene(0.5), settings);
    expect(boundary.objectIds).toEqual([0, 0]);
    expect(boundary.validityWords).toEqual([1, 1]);
    expect(boundary.trackFloats.slice(3, 6)).toEqual([0.25, -0.5, 4]);
    expect(boundary.status).toMatchObject({
      complete: 1,
      count: 1,
      invalidCount: 0,
      unresolvedCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('ranks same-class metric candidates by the exact local separation at large origins', async () => {
  const scene = (origin: number): Scene => ({
    cameras: Array.from({length: 2}, () => ({
      axes: IDENTITY_AXES,
      origin: [origin, 0, 0],
      available: true
    })),
    rows: [
      {classId: 5, point: [origin, 0, 4]},
      {classId: 5, point: [origin + 3 / 16, 0, 4]},
      {classId: 5, point: [origin + 3 / 16, 0, 4]},
      null
    ]
  });
  const fixture = await makeFixture(scene(0), 2);
  try {
    for (const origin of [0, 2 ** 22]) {
      const actual = await fixture.submit(scene(origin), {reset: 1});
      expect(actual.objectIds).toEqual([0, 1, 1, MISSING]);
      expect(actual.memberRows).toEqual([0, MISSING, 1, 2]);
      expect(actual.status).toMatchObject({count: 2, complete: 1});
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps a nonzero metric separation when a different camera origin cancels its local offset', async () => {
  const scene = (firstX: number): Scene => ({
    cameras: [0, 32768].map(x => ({axes: IDENTITY_AXES, origin: [x, 0, 0], available: true})),
    rows: [
      {classId: 5, point: [firstX, 0, 4]},
      {classId: 5, point: [0, 0, 4]}
    ]
  });
  const fixture = await makeFixture(scene(1 / 1024), 2);
  try {
    for (const [firstX, ids, count] of [
      [1 / 1024, [0, 1], 2],
      [0, [0, 0], 1]
    ] as const) {
      const actual = await fixture.submit(scene(firstX), {reset: 1, maximumDistance: 0.0005});
      expect(actual.objectIds).toEqual(ids);
      expect(actual.status).toMatchObject({count, complete: 1});
    }
  } finally {
    fixture.destroy();
  }
});

it('identifies the track and reason when a world box transform cannot publish geometry', async () => {
  const scene = (origin: number): Scene => ({
    cameras: [{axes: IDENTITY_AXES, origin: [origin, 0, 0], available: true}],
    rows: [{classId: 5, point: [origin, 0, 4]}]
  });
  const fixture = await makeFixture(scene(2 ** 30), 1, true, false, true);
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  try {
    for (const [origin, validShape] of [
      [2 ** 30, true],
      [2 ** 31, false]
    ] as const) {
      const actual = await fixture.submit(scene(origin), {reset: 1});
      expect(actual.objectIds).toEqual([0]);
      expect(actual.trackFloats.slice(3, 6)).toEqual([origin, 0, 4]);
      const box = Uint32Array.from(actual.boxWords!);
      const floats = new Float32Array(box.buffer);
      expect(box[layout.objectId]).toBe(0);
      expect(box[layout.status]).toBe(
        validShape ? GPU_OBJECT_BOX_STATUS.partial : GPU_OBJECT_BOX_STATUS.degenerate
      );
      expect(box[layout.flags] & GPU_OBJECT_BOX_TRANSFORM_FLAGS.invalidPose).toBe(
        validShape ? 0 : GPU_OBJECT_BOX_TRANSFORM_FLAGS.invalidPose
      );
      expect(Array.from(floats.slice(layout.center, layout.center + 3))).toEqual(
        validShape ? [origin, 0, 4] : [NaN, NaN, NaN]
      );
      if (!validShape) {
        expect(Array.from(floats.slice(layout.size, layout.size + 3))).toEqual([NaN, NaN, NaN]);
        expect(floats[layout.yaw]).toBeNaN();
        expect(floats[layout.confidence]).toBe(0);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('accepts a shared positive-normal focal word below the former association cutoff', async () => {
  const scene = (withBearing: boolean): Scene => ({
    cameras: [
      {
        axes: IDENTITY_AXES,
        origin: [0, 0, 0],
        available: true,
        intrinsics: {fx: 2 ** -10, fy: 1, cx: 0, cy: 0}
      }
    ],
    rows: [{classId: 5, point: [0, 0, 4], pixel: withBearing ? [0, 0] : undefined}]
  });
  const fixture = await makeFixture(scene(false), 1);
  try {
    for (const withBearing of [false, true]) {
      const actual = await fixture.submit(scene(withBearing), {reset: 1});
      expect(actual.objectIds).toEqual([0]);
      expect(actual.trackFloats.slice(3, 6)).toEqual([0, 0, 4]);
      expect(actual.status).toMatchObject({count: 1, complete: 1});
    }
    const zero = await fixture.submit(
      {...scene(false), firstCameraFocalLengthOverride: 0},
      {reset: 1}
    );
    expect(zero.objectIds).toEqual([MISSING]);
    expect(zero.status).toMatchObject({count: 0, complete: 0});
  } finally {
    fixture.destroy();
  }
});
