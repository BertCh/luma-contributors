// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../../modules/analysis/src/testing/require-test-device';
import {
  GPUMultiCameraAssociation,
  GPU_MULTI_CAMERA_DETECTION_LAYOUT,
  GPU_MULTI_CAMERA_TRACK_LAYOUT,
  GPU_MULTI_CAMERA_VISIBILITY,
  getGPUMultiCameraAssociationParameterValues,
  getGPUMultiCameraAssociationTrackStateWordCount
} from '../../../modules/analysis/src/pointcloud-analysis/multi-camera-association/index';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  packGPUPoseRecord
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  GPUBirdsEyeViewFusion,
  getGPUBirdsEyeViewFusionParameterValues,
  getGPUBirdsEyeViewFusionRasterGrid
} from '../../../modules/analysis/src/raster-analysis/birds-eye-view-fusion/index';
import {CameraRigFrameSynchronizer} from '../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {
  GPURigExtrinsicCalibration,
  getGPURigExtrinsicCalibrationParameterValues
} from '../../../modules/analysis/src/raster-analysis/rig-extrinsic-calibration/index';
import {addCameraInputCertificates, addReplayTargetPose} from './src/calibration';
import {ReplayPipeline} from './src/pipeline';
import {RigHistory, rigQuery} from './src/queries';
import {rasterBand, readWords, RigGraph, RigResources, submitRigGraph} from './src/resources';
import {
  BACKGROUND_LABEL,
  CALIBRATION_POINTS,
  CAMERAS,
  CELL_COUNT,
  CLASS_NAME,
  DEFAULT_GOAL,
  FLOOR_LABEL,
  IMAGE,
  MAP,
  PIXELS,
  ROUTE_SOURCE,
  STEP_MILLISECONDS,
  STRUCTURE_LABEL,
  TRACK_CAPACITY,
  VOLUME,
  dot,
  getBoxes,
  worldToCamera,
  type Position
} from './src/scene';
import {
  oracleCostField,
  oracleFrameEvidence,
  oracleFrameFriction,
  oracleFrameZeroFriction,
  oracleRay,
  oracleReplayVoxel,
  oracleTrace
} from './rig-oracle';
import {getReplayFrameInputs} from './src/synchronization';

function oracleSupport(cameraIndex: number, timeMilliseconds: number, slot: number): number[] {
  const camera = CAMERAS[cameraIndex];
  const boxes = getBoxes(timeMilliseconds);
  return Array.from({length: PIXELS}, (_, pixel) => pixel).filter(
    pixel =>
      oracleTrace(
        camera.origin,
        oracleRay(camera, pixel % IMAGE.width, Math.floor(pixel / IMAGE.width)),
        boxes
      ).label === slot
  );
}

it('refines camera extrinsics with a conflicting redundant edge from a second noisy target capture', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const {pipeline, estimates, calibration} = await ReplayPipeline.createCalibrated(device);
  try {
    const frame = await pipeline.step(0);
    expect(frame.mapComplete).toBe(true);
    expect(frame.trackComplete).toBe(false);
    expect(frame.trackCount).toBe(2);
    expect(frame.tracks).toHaveLength(2);
    expect(pipeline.columns.cameraToRig.buffer).toBe(calibration.cameraToRig.buffer);
    const records = await readWords(calibration.cameraToRig);
    // The calibration writes the camera-zero gauge, while the rendered world camera is rotated and translated.
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    for (let word = 0; word < GPU_POSE_RECORD_LAYOUT.wordCount; word++) {
      expect(records.getFloat32(word * 4, true)).toBeCloseTo(identity[word], 7);
    }
    const expectedCentres = getBoxes(0)
      .slice(0, 2)
      .map(box => box.minimum.map((minimum, axis) => (minimum + box.maximum[axis]) / 2));
    const tracks = [...frame.tracks].sort((left, right) => left.position[1] - right.position[1]);
    for (const [index, track] of tracks.entries()) {
      expect(
        Math.hypot(...track.position.map((value, axis) => value - expectedCentres[index][axis]))
      ).toBeLessThan(0.18);
    }
    expect((await pipeline.step(30)).mapComplete).toBe(false);
    expect((await pipeline.step(31)).mapFrame).toBe(31);
    const map79 = await pipeline.step(79);
    expect(map79.mapFrame).toBe(79);
    const frame81 = await pipeline.step(80);
    expect(frame81.mapComplete).toBe(true);
    expect(frame81.mapFrame).toBe(79);
    // Rendering uses the procedural sensor poses, then BEV places the exact axial
    // samples with the solved calibration. The scene is also at the capture's PTS.
    const captures = map79.selection.cameras.flatMap((entry, index) =>
      entry.status === 'fresh'
        ? [
            {
              camera: estimates[index].camera,
              sensorCamera: CAMERAS[index],
              timeMilliseconds: entry.frame.source / 1000
            }
          ]
        : []
    );
    expect(captures).toHaveLength(4);
    const evidence = oracleFrameEvidence(captures);
    const [validity, friction] = await Promise.all(
      [pipeline.columns.mapValidity, pipeline.columns.friction].map(readWords)
    );
    for (const cell of [103, 104, 119, 120, 135, 136, 151, 152]) {
      expect(validity.getUint32(cell * 4, true)).toBe(1);
      expect(friction.getFloat32(cell * 4, true)).toBeNaN();
    }
    const actualBlocked: number[] = [];
    const expectedBlocked: number[] = [];
    for (let row = 1; row < 15; row++) {
      for (let column = 1; column < 15; column++) {
        const cell = 16 * row + column;
        if (evidence.occupied[cell] > 0) expectedBlocked.push(cell);
        if (validity.getUint32(cell * 4, true) === 1 && friction.getFloat32(cell * 4, true) !== 1)
          actualBlocked.push(cell);
      }
    }
    expect(actualBlocked).toEqual(expectedBlocked);
    for (const cell of [51, 52, 67, 68]) {
      expect(evidence.occupied[cell]).toBe(0);
      expect(evidence.free[cell]).toBeGreaterThan(0);
      expect(validity.getUint32(cell * 4, true)).toBe(1);
      expect(friction.getFloat32(cell * 4, true)).toBe(1);
    }
    pipeline.reset();

    // Only South supplies frame 18. A malformed South record in the retained buffer must
    // reach both consumers even though the CPU startup estimates and certificates stay valid.
    const {wordCount} = GPU_POSE_RECORD_LAYOUT;
    calibration.cameraToRig.buffer.write(new Float32Array(wordCount), 2 * wordCount * 4);
    const malformed = await pipeline.step(18);
    expect(malformed.trackComplete).toBe(false);
    expect(malformed.mapComplete).toBe(false);
    const southVoxel = 15 + 32 * 6 + 32 * 32 * 2;
    expect((await readWords(pipeline.columns.tsdfWeights)).getFloat32(southVoxel * 4, true)).toBe(
      0
    );
    expect((await readWords(pipeline.columns.tsdfValidity)).getUint32(southVoxel * 4, true)).toBe(
      0
    );
    expect(malformed.route).toEqual({cells: [], status: 'map-incomplete'});
  } finally {
    pipeline.destroy();
  }
  expect(estimates.map(estimate => estimate.camera.name)).toEqual([
    'North',
    'East',
    'South',
    'West'
  ]);
  const packedAnchorOrigin = CAMERAS[0].origin.map(Math.fround);
  expect(estimates[0].camera.origin).toEqual(packedAnchorOrigin);
  const anchorEncodingError = Math.hypot(
    ...CAMERAS[0].origin.map((value, axis) => packedAnchorOrigin[axis] - value)
  );
  expect(estimates[0].translationErrorMeters).toBe(anchorEncodingError);
  expect(estimates.map(estimate => estimate.edgeCount)).toEqual([4, 3, 4, 3]);
  const edgeMismatch = Math.max(
    ...estimates.map(estimate => Math.hypot(estimate.residualRadians, estimate.residualMeters))
  );
  expect(edgeMismatch).toBeGreaterThan(1e-5);
  expect(edgeMismatch).toBeLessThan(0.02);
  // Each edge is incident to two cameras. Weighting each reported RMS square by degree
  // recovers twice the sum of its squared residual in the one-metre-per-radian objective.
  const seededError = estimates.reduce(
    (error, estimate) =>
      error +
      estimate.edgeCount *
        (estimate.initialResidualRadians ** 2 + estimate.initialResidualMeters ** 2),
    0
  );
  const refinedError = estimates.reduce(
    (error, estimate) =>
      error + estimate.edgeCount * (estimate.residualRadians ** 2 + estimate.residualMeters ** 2),
    0
  );
  expect(refinedError).toBeLessThan(seededError);
  for (const estimate of estimates.slice(1)) {
    expect(estimate.translationErrorMeters).toBeLessThan(0.18);
    expect(estimate.rotationErrorDegrees).toBeLessThan(1.5);
    expect(estimate.residualMeters).toBeLessThan(0.01);
  }
}, 120_000);

it('rejects a valid PnP consensus winner that exhausted its refinement budget', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const resources = new RigResources(device);
  try {
    const graph = new RigGraph(device, {id: 'exhausted-replay-target-pose'});
    const world = graph.view(
      resources.column(
        'calibration-target',
        'float32x3',
        CALIBRATION_POINTS.length,
        Float32Array.from(CALIBRATION_POINTS.flat())
      )
    );
    const {pose, consensusValidity, iterationLimitReached, accepted} = addReplayTargetPose(
      graph,
      resources,
      world,
      0,
      0,
      0
    );
    expect(pose.validity.buffer).toBe(graph.view(accepted).buffer);
    submitRigGraph(device, resources.compile(graph));
    const evidence = await Promise.all(
      [consensusValidity, iterationLimitReached, accepted].map(readWords)
    );
    expect(evidence.map(record => record.getUint32(0, true))).toEqual([1, 1, 0]);
  } finally {
    resources.destroy();
  }
}, 120_000);

it.for([4, 0])(
  'composes six synchronized cameras with a rig refinement budget of %i',
  {timeout: 120_000},
  async (maximumIterations, context) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device, context);
    const resources = new RigResources(device);
    try {
      const cameraCount = 6;
      const grid = {width: 8, height: 3};
      const image = {width: 1, height: 1};
      const cellCount = grid.width * grid.height;
      const {wordCount: poseWords} = GPU_POSE_RECORD_LAYOUT;
      const {wordCount: pinholeWords} = GPU_PINHOLE_RECORD_LAYOUT;
      const graph = new RigGraph(device, {id: 'six-camera-composition'});
      const column = resources.column.bind(resources);
      const uints = (name: string, data: Uint32Array) =>
        graph.view(column(name, 'uint32', data.length, data));
      const floats = (name: string, data: Float32Array) =>
        graph.view(column(name, 'float32', data.length, data));
      const scalar = (name: string) => graph.view(column(name, 'uint32', 1));
      const poseAt = (translation: number) =>
        packGPUPoseRecord([1, 0, 0, translation, 0, 1, 0, 0, 0, 0, 1, 0]);
      const cameras = Array.from({length: cameraCount}, (_, index) => ({
        id: `view-${index}`,
        cameraToRig: poseAt(index),
        intrinsics: packGPUPinholeRecord({fx: 1, fy: 1, cx: index === 5 ? -1 : 0, cy: 0}),
        nominalRateHz: 10,
        timestampOffsetMicroseconds: -index
      }));
      const synchronizer = new CameraRigFrameSynchronizer({cameras, toleranceMicroseconds: 0});
      const selection = synchronizer.synchronize(
        100,
        new Map(
          cameras.map(({id}, index) => [
            id,
            [{frameIndex: 20 + index, timestampMicroseconds: 100 + index, source: index}]
          ])
        )
      );
      const {availability, frameStamp} = getReplayFrameInputs(7, selection);
      const cameraValidity = column('frame-availability', 'uint32', cameraCount, availability);
      const stamp = uints('rig-stamp', frameStamp);
      const cameraToRig = column('camera-to-rig', 'float32', cameraCount * poseWords);
      const intrinsics = column(
        'intrinsics',
        'float32',
        pinholeWords * cameraCount,
        Float32Array.from(
          cameras.flatMap((_, index) => [...synchronizer.getPinholeIntrinsics(index)])
        )
      );
      const calibrated = column('calibration-validity', 'uint32', cameraCount);
      const calibrationComplete = column('calibration-complete', 'uint32', 1);
      const calibrationLimit = column('calibration-limit', 'uint32', 1);
      const cameraCertificates = column('camera-certificates', 'uint32', cameraCount);
      const targetPoses = cameras.map((_, index) => ({
        targetToCamera: floats(`target-pose-${index}`, poseAt(-index)),
        validity: uints(`target-valid-${index}`, Uint32Array.of(1))
      }));
      graph.add(
        new GPURigExtrinsicCalibration({
          cameraCount,
          hypothesisCount: 1,
          maximumIterations,
          parameters: uints(
            'calibration-parameters',
            getGPURigExtrinsicCalibrationParameterValues()
          ),
          observations: targetPoses.slice(1).map((rightPose, index) => ({
            kind: 'known-target',
            frameSet: 0,
            leftCamera: index,
            rightCamera: index + 1,
            leftPose: targetPoses[index],
            rightPose
          })),
          output: {
            cameraToRig: graph.view(cameraToRig),
            validity: graph.view(calibrated),
            residuals: graph.view(column('calibration-residuals', 'float32x2', cameraCount)),
            edgeCounts: graph.view(column('incident-edges', 'uint32', cameraCount)),
            edgeStatus: graph.view(column('edge-status', 'uint32', cameraCount - 1)),
            status: {
              code: scalar('calibration-code'),
              complete: graph.view(calibrationComplete),
              inputIncomplete: scalar('calibration-input-incomplete'),
              iterationCount: scalar('calibration-iterations'),
              converged: scalar('calibration-converged'),
              iterationLimitReached: graph.view(calibrationLimit)
            }
          }
        })
      );
      addCameraInputCertificates(
        graph,
        graph.view(calibrated),
        graph.view(calibrationComplete),
        graph.view(cameraCertificates)
      );

      const box = new Uint32Array(BOX.strideWords);
      const boxFloats = new Float32Array(box.buffer);
      box[BOX.status] = BOX_STATUS.partial;
      box[BOX.supportPixelCount] = 1;
      boxFloats[BOX.confidence] = 1;
      boxFloats.set([2, 0, 2], BOX.center);
      const lastBox = uints('last-camera-box', box);
      const detectionLayout = GPU_MULTI_CAMERA_DETECTION_LAYOUT;
      const detection = new Uint32Array(detectionLayout.strideWords);
      const detectionFloats = new Float32Array(detection.buffer);
      detection[detectionLayout.mask] = 1;
      detectionFloats[detectionLayout.score] = 1;
      detectionFloats.set([-0.25, -0.25, 0.25, 0.25], detectionLayout.box);
      const lastDetection = uints('last-camera-pixel-detection', detection);
      const membership = column('membership', 'uint32', cameraCount);
      const tracks = column('tracks', 'uint32', GPU_MULTI_CAMERA_TRACK_LAYOUT.strideWords);
      const associationComplete = column('association-complete', 'uint32', 1);
      graph.add(
        new GPUMultiCameraAssociation({
          cameras: cameras.map((_, index) => ({
            ...image,
            objectBoxes: index === cameraCount - 1 ? lastBox : undefined,
            detections: index === cameraCount - 1 ? lastDetection : undefined
          })),
          cameraToRig: graph.view(cameraToRig),
          intrinsics: graph.view(intrinsics),
          cameraValidity: graph.view(cameraValidity),
          frameStamp: stamp,
          inputComplete: graph.view(calibrationComplete),
          trackCapacity: 1,
          trackState: uints(
            'track-state',
            new Uint32Array(getGPUMultiCameraAssociationTrackStateWordCount(1))
          ),
          parameters: uints(
            'association-parameters',
            getGPUMultiCameraAssociationParameterValues({reset: 1, maximumReprojectionError: 0.25})
          ),
          output: {
            objectIds: scalar('object-ids'),
            validity: scalar('detection-validity'),
            tracks: graph.view(tracks),
            membership: graph.view(membership),
            visibility: graph.view(column('visibility', 'uint32', cameraCount)),
            status: {
              count: scalar('track-count'),
              requiredCount: scalar('required-tracks'),
              overflow: scalar('track-overflow'),
              invalidCount: scalar('invalid-track-inputs'),
              unresolvedCount: scalar('unresolved-tracks'),
              iterationLimitReached: scalar('association-limit'),
              complete: graph.view(associationComplete),
              converged: scalar('association-converged')
            }
          }
        })
      );

      const coverage = column('coverage-mask', 'uint32', cellCount);
      const odds = column('log-odds', 'sint32', cellCount);
      const mapComplete = column('map-complete', 'uint32', 1);
      const mapInputIncomplete = column('map-input-incomplete', 'uint32', 1);
      const {wordCount: stampWords} = GPU_FRAME_STAMP_LAYOUT;
      const history = column('map-history', 'uint32', cellCount * stampWords);
      graph.add(
        new GPUBirdsEyeViewFusion({
          grid,
          // The optical forward axis maps to world Y. The cameras are one metre above the ground.
          rigToWorld: floats(
            'rig-to-world',
            packGPUPoseRecord([1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1])
          ),
          frameStamp: stamp,
          parameters: uints(
            'map-parameters',
            getGPUBirdsEyeViewFusionParameterValues({
              grid: getGPUBirdsEyeViewFusionRasterGrid(grid, {origin: [-0.5, -0.5], cellSize: 1}),
              minimumHeight: 0.5,
              maximumHeight: 1.5,
              reset: true
            })
          ),
          cameras: cameras.map((_, index) => ({
            imageGrid: image,
            intrinsics: graph.view(intrinsics, pinholeWords, index * pinholeWords),
            cameraToRig: graph.view(cameraToRig, poseWords, index * poseWords),
            availability: graph.view(cameraValidity, 1, index),
            inputComplete: graph.view(cameraCertificates, 1, index),
            depth: rasterBand(`camera-${index}`, floats(`depth-${index}`, Float32Array.of(2)))
          })),
          output: {
            logOdds: graph.view(odds),
            validity: graph.view(column('occupancy-validity', 'uint32', cellCount)),
            maximumHeight: graph.view(column('height', 'float32', cellCount)),
            coverageMask: graph.view(coverage),
            coverageCount: graph.view(column('coverage-count', 'uint32', cellCount)),
            lastSeenFrameStamp: graph.view(history),
            lastSeenValidity: graph.view(column('map-history-validity', 'uint32', cellCount)),
            status: {
              invalidCount: scalar('invalid-returns'),
              invalidParameters: scalar('invalid-map-parameters'),
              inputIncomplete: graph.view(mapInputIncomplete),
              approximation: scalar('map-approximation'),
              complete: graph.view(mapComplete)
            }
          }
        })
      );
      submitRigGraph(device, resources.compile(graph));
      const [
        association,
        map,
        track,
        members,
        mask,
        logOdds,
        stamps,
        flags,
        solve,
        limit,
        incomplete
      ] = await Promise.all(
        [
          associationComplete,
          mapComplete,
          tracks,
          membership,
          coverage,
          odds,
          history,
          calibrated,
          calibrationComplete,
          calibrationLimit,
          mapInputIncomplete
        ].map(readWords)
      );
      expect(cameras.map((_, index) => flags.getUint32(4 * index, true))).toEqual([
        1, 1, 1, 1, 1, 1
      ]);
      if (maximumIterations === 0) {
        expect(
          [solve, limit, association, map, incomplete].map(record => record.getUint32(0, true))
        ).toEqual([0, 1, 0, 0, 1]);
        for (let cell = 0; cell < cellCount; cell++) expect(mask.getUint32(4 * cell, true)).toBe(0);
        return;
      }
      expect(association.getUint32(0, true)).toBe(1);
      expect(map.getUint32(0, true)).toBe(1);
      const {center} = GPU_MULTI_CAMERA_TRACK_LAYOUT;
      // The local centre (2, 0, 2) reprojects to (0, 0) only with the last camera's principal point.
      for (const [axis, expected] of [7, 0, 2].entries()) {
        expect(track.getFloat32(4 * (center + axis), true)).toBeCloseTo(expected, 6);
      }
      expect(cameras.map((_, index) => members.getUint32(4 * index, true))).toEqual([
        BACKGROUND_LABEL,
        BACKGROUND_LABEL,
        BACKGROUND_LABEL,
        BACKGROUND_LABEL,
        BACKGROUND_LABEL,
        0
      ]);
      // The last ray follows x = 5 + y, traversing (5,0), (6,1) and hitting (7,2).
      // All other rays stay in their own columns.
      for (let cell = 0; cell < cellCount; cell++) {
        const row = Math.floor(cell / grid.width);
        const columnIndex = cell % grid.width;
        const camera = columnIndex < 5 ? columnIndex : columnIndex === 5 + row ? 5 : -1;
        expect(mask.getUint32(4 * cell, true)).toBe(camera < 0 ? 0 : 1 << camera);
        expect(logOdds.getInt32(4 * cell, true)).toBe(camera < 0 ? 0 : row < 2 ? -512 : 1024);
        expect(
          Array.from({length: stampWords}, (_, word) =>
            stamps.getUint32(4 * (cell * stampWords + word), true)
          )
        ).toEqual(camera < 0 ? [0, 0, 0, 0] : [7, 0, 100, 0]);
      }
    } finally {
      resources.destroy();
    }
  }
);

it('composes exact axial depth, static TSDF, global IDs, GPU routing and cross-view queries', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  // Ground-truth extrinsics isolate replay composition from the separately tested pose fit.
  const pipeline = new ReplayPipeline(device, CAMERAS);
  try {
    const history = new RigHistory();
    const first = await pipeline.step(0);
    history.push(first);
    expect(first.mapComplete).toBe(true);
    expect(first.trackComplete).toBe(false);
    expect(first.trackCount).toBe(2);
    expect(first.tracks).toHaveLength(2);
    expect(first.mapFrame).toBe(0);
    const stamps = await readWords(pipeline.columns.frameStamps);
    const availability = await readWords(pipeline.columns.cameraValidity);
    const {wordCount, frameIndexLow, timestampMicrosecondsLow} = GPU_FRAME_STAMP_LAYOUT;
    for (const [cameraIndex, timestamp] of [118000, 75000, 142000, 67000].entries()) {
      const start = cameraIndex * wordCount;
      expect(stamps.getUint32(4 * (start + frameIndexLow), true)).toBe(0);
      expect(stamps.getUint32(4 * (start + timestampMicrosecondsLow), true)).toBe(timestamp);
      expect(availability.getUint32(cameraIndex * 4, true)).toBe(1);
    }
    const centres = getBoxes(0)
      .slice(0, 2)
      .map(box => box.minimum.map((value, axis) => (value + box.maximum[axis]) * 0.5));
    const separation = Math.hypot(...centres[0].map((value, axis) => value - centres[1][axis]));
    expect(Math.abs((first.centreDistance ?? Infinity) - separation)).toBeLessThan(1e-4);

    const [depth, labels, surfaces, weights, tsdf, frictionWords, coverage, classes] =
      await Promise.all(
        [
          pipeline.columns.depth,
          pipeline.columns.labels,
          pipeline.columns.surfaces,
          pipeline.columns.tsdfWeights,
          pipeline.columns.tsdf,
          pipeline.columns.friction,
          pipeline.columns.mapCoverage,
          pipeline.columns.classProbabilities
        ].map(readWords)
      );
    const expectedLabels = new Set<number>();
    for (const [cameraIndex, camera] of CAMERAS.entries()) {
      for (let row = 2; row < IMAGE.height; row += 5) {
        for (let column = 2; column < IMAGE.width; column += 4) {
          const expected = oracleTrace(camera.origin, oracleRay(camera, column, row), getBoxes(0));
          const index = cameraIndex * PIXELS + row * IMAGE.width + column;
          expect(surfaces.getUint32(4 * index, true)).toBe(expected.label);
          expect(labels.getUint32(4 * index, true)).toBe(
            expected.label < TRACK_CAPACITY ? expected.label : BACKGROUND_LABEL
          );
          // 1e-4 m absolute keeps axial depth distinct from the normalized-ray range.
          expect(Math.abs(depth.getFloat32(4 * index, true) - expected.depth)).toBeLessThan(1e-4);
          expectedLabels.add(expected.label);
        }
      }
    }
    expect([...expectedLabels]).toEqual(
      expect.arrayContaining([0, 1, FLOOR_LABEL, STRUCTURE_LABEL])
    );

    const records = await Promise.all(pipeline.columns.detections.map(readWords));
    // North slot 0 and East slot 1 have visible edges with off-image centres.
    // A failed box retains both its support and the evidence that it touches the image border.
    expect(records[0].getUint32(BOX.status * 4, true)).toBe(BOX_STATUS.tooFewPoints);
    expect(records[0].getUint32(BOX.supportPixelCount * 4, true)).toBe(19);
    expect(records[1].getUint32(BOX.status * 4, true)).toBe(BOX_STATUS.tooFewPoints);
    expect(records[1].getUint32(BOX.supportPixelCount * 4, true)).toBe(106);
    for (const [camera, slot, borderCount] of [
      [0, 0, 8],
      [1, 1, 19]
    ]) {
      const onBorder = (pixel: number) =>
        pixel % 64 === 0 || pixel % 64 === 63 || pixel < 64 || pixel >= 64 * 47;
      expect(oracleSupport(camera, 0, slot).filter(onBorder)).toHaveLength(borderCount);
      expect(records[camera].getUint32(BOX.flags * 4, true)).toBe(
        GPU_OBJECT_BOX_FLAGS.touchesImageBorder | GPU_OBJECT_BOX_FLAGS.occupied
      );
    }
    const detectedIds = new Set<number>();
    for (const [cameraIndex, output] of records.entries()) {
      const camera = CAMERAS[cameraIndex];
      for (let row = 0; row < TRACK_CAPACITY; row++) {
        const word = (offset: number) =>
          output.getUint32(4 * (row * BOX.strideWords + offset), true);
        const float = (offset: number) =>
          output.getFloat32(4 * (row * BOX.strideWords + offset), true);
        const expectedSlot = (row + cameraIndex) % TRACK_CAPACITY;
        const supportPixels = oracleSupport(cameraIndex, 0, expectedSlot);
        expect(word(BOX.supportPixelCount)).toBe(supportPixels.length);
        if (word(BOX.status) === BOX_STATUS.tooFewPoints) {
          expect(word(BOX.objectId)).toBe(BACKGROUND_LABEL);
          expect(word(BOX.classId)).toBe(BACKGROUND_LABEL);
          expect(float(BOX.confidence)).toBe(0);
          for (let offset = BOX.center; offset <= BOX.yaw; offset++)
            expect(float(offset)).toBeNaN();
          continue;
        }
        const slot = word(BOX.objectId);
        expect(slot).toBe((row + cameraIndex) % TRACK_CAPACITY);
        expect(word(BOX.classId)).toBe(1);
        expect(float(BOX.confidence)).toBe(1);
        detectedIds.add(slot);
        const size = getBoxes(0)[slot];
        for (const [index, axis] of [0, 2, 1].entries()) {
          expect(float(BOX.size + index)).toBeCloseTo(size.maximum[axis] - size.minimum[axis], 5);
        }
        const up: Position = [float(BOX.up), float(BOX.up + 1), float(BOX.up + 2)];
        expect(Math.hypot(...up)).toBeCloseTo(1, 5);
        expect(dot(up, [camera.right[2], camera.down[2], camera.forward[2]])).toBeCloseTo(1, 5);
        const seed: Position = Math.abs(up[0]) > 0.9 ? [0, 0, 1] : [1, 0, 0];
        const alignment = dot(seed, up);
        const projected = seed.map((value, axis) => value - alignment * up[axis]) as Position;
        const reference = projected.map(value => value / Math.hypot(...projected)) as Position;
        const side = [
          up[1] * reference[2] - up[2] * reference[1],
          up[2] * reference[0] - up[0] * reference[2],
          up[0] * reference[1] - up[1] * reference[0]
        ];
        const yaw = float(BOX.yaw);
        const heading = reference.map(
          (value, axis) => Math.cos(yaw) * value + Math.sin(yaw) * side[axis]
        ) as Position;
        expect(
          Math.abs(dot(heading, [camera.right[0], camera.down[0], camera.forward[0]]))
        ).toBeCloseTo(1, 5);
        let support = 0;
        let touchesBorder = false;
        for (let pixel = 0; pixel < PIXELS; pixel++) {
          if (labels.getUint32(4 * (cameraIndex * PIXELS + pixel), true) !== slot) continue;
          support++;
          const column = pixel % IMAGE.width;
          touchesBorder ||=
            column === 0 ||
            column === IMAGE.width - 1 ||
            pixel < IMAGE.width ||
            pixel >= PIXELS - IMAGE.width;
        }
        expect(word(BOX.supportPixelCount)).toBe(support);
        expect(support).toBeGreaterThan(0);
        expect(word(BOX.status)).toBe(touchesBorder ? BOX_STATUS.partial : BOX_STATUS.ok);
        expect(word(BOX.flags)).toBe(
          GPU_OBJECT_BOX_FLAGS.occupied |
            (touchesBorder ? GPU_OBJECT_BOX_FLAGS.touchesImageBorder : 0)
        );
      }
    }
    expect(detectedIds).toEqual(new Set([0, 1]));

    // Find non-truncated cells with two or more different camera observations at fixed grid positions.
    let checkedVoxels = 0;
    for (const level of [1, 2, 3, 4, 5, 6]) {
      for (const row of [6, 10, 14, 17, 21, 25]) {
        for (const column of [6, 11, 15, 17, 20, 25]) {
          const expected = oracleReplayVoxel(column, row, level);
          if (expected.count < 2 || Math.abs(expected.mean) > 0.95) continue;
          const index = column + VOLUME.width * (row + VOLUME.height * level);
          expect(weights.getFloat32(index * 4, true)).toBe(expected.count);
          expect(Math.abs(tsdf.getFloat32(index * 4, true) - expected.mean)).toBeLessThan(1e-4);
          checkedVoxels++;
        }
      }
    }
    expect(checkedVoxels).toBeGreaterThan(4);

    const friction = Float32Array.from({length: CELL_COUNT}, (_, index) =>
      frictionWords.getFloat32(index * 4, true)
    );
    // The four cells straddling the partition faces should receive structural hits rather than
    // being a uniformly traversable plane. Their exact mixed probabilities depend on ray counts.
    const partition = [7 + 7 * MAP.width, 8 + 7 * MAP.width, 7 + 8 * MAP.width, 8 + 8 * MAP.width];
    expect(
      partition.some(
        cell =>
          !Number.isFinite(friction[cell]) &&
          coverage.getUint32(4 * cell, true) > 0 &&
          classes.getFloat32(4 * (3 * cell + 1), true) > 0
      )
    ).toBe(true);
    expect(friction[ROUTE_SOURCE]).toBe(1);
    const oracleFriction = oracleFrameZeroFriction();
    const oracle = oracleCostField(oracleFriction, ROUTE_SOURCE);
    expect(oracle.filter(Number.isFinite).length).toBeGreaterThan(15);
    expect(Number.isFinite(oracle[DEFAULT_GOAL])).toBe(true);
    const route = first.route;
    expect(route?.status).toBe('found');
    if (!route) throw new Error('The startup frame must publish its default route');
    expect(route.cells[0]).toBe(DEFAULT_GOAL);
    expect(route.cells.at(-1)).toBe(ROUTE_SOURCE);
    for (const cell of route.cells) {
      expect(oracleFriction[cell]).toBe(1);
      expect(friction[cell]).toBe(1);
    }
    let length = 0;
    for (let index = 1; index < route.cells.length; index++) {
      const previous = route.cells[index - 1];
      const next = route.cells[index];
      const across = Math.abs((previous % MAP.width) - (next % MAP.width));
      const down = Math.abs(Math.floor(previous / MAP.width) - Math.floor(next / MAP.width));
      expect(Math.max(across, down)).toBe(1);
      length += MAP.cellSize * Math.hypot(across, down);
    }
    expect(length).toBeCloseTo(oracle[DEFAULT_GOAL], 4);

    // A paused goal change plans against the same certified map without resubmitting fusion.
    pipeline.setGoal(ROUTE_SOURCE);
    await expect(pipeline.planLatestMap()).resolves.toEqual({
      status: 'found',
      cells: [ROUTE_SOURCE]
    });
    pipeline.setGoal(DEFAULT_GOAL);
    await expect(pipeline.planLatestMap()).resolves.toMatchObject({status: 'found'});

    const query = rigQuery(pipeline, first, history);
    const count = await query.dispatch({name: 'count', arguments: {class: CLASS_NAME}});
    expect(count.value).toBe(2);
    expect(count.status.complete).toBe(0);
    const firstCamera = CAMERAS[0];
    const secondCamera = CAMERAS[1];
    let hiddenPixel: {x: number; y: number; expected: number[]} | undefined;
    for (let row = 6; row < IMAGE.height - 6 && !hiddenPixel; row += 2) {
      for (let column = 6; column < IMAGE.width - 6 && !hiddenPixel; column += 2) {
        const direction = oracleRay(firstCamera, column, row);
        const observed = oracleTrace(firstCamera.origin, direction, getBoxes(0));
        if (observed.label === BACKGROUND_LABEL) continue;
        const world = firstCamera.origin.map(
          (value, axis) => value + observed.depth * direction[axis]
        ) as Position;
        const [across, down, axial] = worldToCamera(secondCamera, world);
        if (axial <= 0) continue;
        const x = IMAGE.column + (IMAGE.focal * across) / axial;
        const y = IMAGE.row + (IMAGE.focal * down) / axial;
        if (x < 3 || x > IMAGE.width - 4 || y < 3 || y > IMAGE.height - 4) continue;
        const occluder = oracleTrace(
          secondCamera.origin,
          oracleRay(secondCamera, Math.round(x), Math.round(y)),
          getBoxes(0)
        );
        if (occluder.label !== BACKGROUND_LABEL && axial - occluder.depth > 0.6)
          hiddenPixel = {x: column, y: row, expected: [x, y]};
      }
    }
    expect(hiddenPixel).toBeDefined();
    if (!hiddenPixel) throw new Error('Fixture must include a North pixel occluded in East');
    const readPoses = vi.spyOn(pipeline.columns.cameraToRig.buffer, 'readAsync');
    const readPinholes = vi.spyOn(pipeline.columns.intrinsics.buffer, 'readAsync');
    const located = await query
      .dispatch({
        name: 'locateInView',
        arguments: {
          point: {view: firstCamera.name, x: hiddenPixel.x, y: hiddenPixel.y},
          viewB: secondCamera.name
        }
      })
      .then(async answer => {
        expect(readPoses.mock.calls).toEqual([[]]);
        expect(readPinholes.mock.calls).toEqual([[]]);
        expect((await readPoses.mock.results[0].value).byteLength).toBe(192);
        expect((await readPinholes.mock.results[0].value).byteLength).toBe(64);
        return answer;
      })
      .finally(() => {
        readPoses.mockRestore();
        readPinholes.mockRestore();
      });
    expect(located.status.complete).toBe(1);
    expect(located.value.visibility).toBe('hidden');
    expect(located.value.point?.x).toBeCloseTo(hiddenPixel.expected[0], 3);
    expect(located.value.point?.y).toBeCloseTo(hiddenPixel.expected[1], 3);
    expect(located.value.point?.pixelOrigin).toBe('center');
    const outside = await query.dispatch({
      name: 'locateInView',
      arguments: {point: {view: 'North', x: -2, y: 23}, viewB: 'East'}
    });
    expect(outside.value.visibility).toBe('outside');
    const invalid = await query.dispatch({
      name: 'locateInView',
      arguments: {point: {view: 'North', x: Number.MAX_VALUE, y: 23}, viewB: 'East'}
    });
    expect(invalid.value).toMatchObject({visibility: 'invalid', point: null});

    const poseWords = GPU_POSE_RECORD_LAYOUT.wordCount;
    const originalEast = await pipeline.columns.cameraToRig.buffer.readAsync(
      poseWords * 4,
      poseWords * 4
    );
    pipeline.columns.cameraToRig.buffer.write(new Float32Array(poseWords), poseWords * 4);
    try {
      await expect(
        query.dispatch({
          name: 'locateInView',
          arguments: {point: {view: 'North', x: 30, y: 36}, viewB: 'East'}
        })
      ).resolves.toMatchObject({
        value: {point: null, visibility: 'invalid'},
        status: {complete: 0, inputIncomplete: 1}
      });
    } finally {
      pipeline.columns.cameraToRig.buffer.write(originalEast, poseWords * 4);
    }

    const firstIds = [...first.tracks]
      .sort((left, right) => left.position[1] - right.position[1])
      .map(track => track.id);
    const cameraSets = firstIds.map(() => new Set<string>());
    const singleCameraHandoffs = firstIds.map(() => new Set<number>());
    let latest = first;
    for (let frame = 1; frame <= 29; frame++) {
      const snapshot = await pipeline.step(frame);
      latest = snapshot;
      history.push(snapshot);
      if (frame === 1) {
        expect(snapshot.selection.cameras.slice(0, 2)).toMatchObject([
          {status: 'fresh', frame: {source: 86_333}},
          {status: 'fresh', frame: {source: 78_333}}
        ]);
        const timed = await rigQuery(pipeline, snapshot, history).dispatch({
          name: 'locateInView',
          arguments: {point: {view: 'North', x: 31, y: 24}, viewB: 'East'}
        });
        expect(timed.value.point).toMatchObject({
          mm_ix: 1,
          media: {
            kind: 'video',
            width: IMAGE.width,
            height: IMAGE.height,
            timestampMicroseconds: 78_333
          }
        });
      }
      expect(snapshot.mapFrame).toBe(frame - (frame % 2));
      expect(Boolean(snapshot.route)).toBe(frame % 2 === 0);
      expect(snapshot.tracks.map(track => track.id).sort()).toEqual([...firstIds].sort());
      for (const [index, id] of firstIds.entries()) {
        const track = snapshot.tracks.find(candidate => candidate.id === id)!;
        const expected = getBoxes(frame * STEP_MILLISECONDS)[index];
        expect(Math.sign(track.position[1])).toBe(index === 0 ? -1 : 1);
        if (track.measured) {
          const expectedCentre = expected.minimum.map(
            (value, axis) => (value + expected.maximum[axis]) / 2
          );
          expect(
            Math.hypot(...track.position.map((value, axis) => value - expectedCentre[axis]))
          ).toBeLessThan(0.04);
        }
        const members = track.views.flatMap((value, camera) =>
          value === GPU_MULTI_CAMERA_VISIBILITY.observed ? [camera] : []
        );
        if (members.length) cameraSets[index].add(members.join(','));
        if (members.length === 1) singleCameraHandoffs[index].add(members[0]);
      }
      if (frame === 18 || frame === 19) {
        const southern = snapshot.tracks.find(track => track.id === firstIds[0])!;
        const active = frame === 18 ? 2 : 3;
        expect(
          southern.views.flatMap((value, camera) =>
            value === GPU_MULTI_CAMERA_VISIBILITY.observed ? [camera] : []
          )
        ).toEqual([active]);
      }
      if (frame === 19) {
        const west = await readWords(pipeline.columns.detections[3]);
        const westSelection = snapshot.selection.cameras[3];
        expect(westSelection.status).toBe('fresh');
        if (westSelection.status !== 'fresh') throw new Error('West capture is required');
        const westSupport = oracleSupport(3, westSelection.frame.source / 1000, 1);
        expect(westSupport).toEqual([915, 979, 1043, 1108, 1172, 1236, 1300]);
        // The camera's permuted storage places slot 1 at row 0.
        expect(west.getUint32(BOX.status * 4, true)).toBe(BOX_STATUS.tooFewPoints);
        expect(west.getUint32(BOX.supportPixelCount * 4, true)).toBe(westSupport.length);
        expect(west.getFloat32(BOX.center * 4, true)).toBeNaN();
        const south = await readWords(pipeline.columns.detections[2]);
        for (let row = 0; row < TRACK_CAPACITY; row++) {
          const start = row * BOX.strideBytes;
          expect(south.getUint32(start + BOX.objectId * 4, true)).toBe(BACKGROUND_LABEL);
          expect(south.getFloat32(start + BOX.center * 4, true)).toBeNaN();
        }
      }
      if (frame === 10) {
        expect(snapshot.selection.cameras[3].status).toBe('dropped');
        expect(
          snapshot.tracks.every(track => track.views[3] !== GPU_MULTI_CAMERA_VISIBILITY.observed)
        ).toBe(true);
        await expect(
          query.dispatch({
            name: 'locateInView',
            arguments: {point: {view: 'North', x: 30, y: 36}, viewB: 'West'}
          })
        ).rejects.toThrow('snapshot has expired');
        const dropped = await rigQuery(pipeline, snapshot, history).dispatch({
          name: 'locateInView',
          arguments: {point: {view: 'North', x: 30, y: 36}, viewB: 'West'}
        });
        expect(dropped).toMatchObject({
          value: {visibility: 'no-depth'},
          status: {complete: 0, inputIncomplete: 1}
        });
      }
    }
    expect(cameraSets.every(sets => sets.size > 1)).toBe(true);
    expect(singleCameraHandoffs[0].has(2) && singleCameraHandoffs[0].has(3)).toBe(true);
    await expect(query.dispatch({name: 'track', arguments: {object: firstIds[0]}})).rejects.toThrow(
      'snapshot has expired'
    );
    const historyAnswer = await rigQuery(pipeline, latest, history).dispatch({
      name: 'track',
      arguments: {object: firstIds[0]}
    });
    expect(historyAnswer.value.samples).toHaveLength(30);

    // The 81st displayed replay frame uses ordinal 80. Check the actual per-camera
    // acquisition times, then intersect independent world-space rays with the scene.
    const frame81 = await pipeline.step(80);
    expect(frame81.mapFrame).toBe(80);
    expect(frame81.mapComplete).toBe(true);
    const captures = frame81.selection.cameras.flatMap((entry, index) =>
      entry.status === 'fresh'
        ? [{camera: CAMERAS[index], timeMilliseconds: entry.frame.source / 1000}]
        : []
    );
    expect(captures).toHaveLength(4);
    const evidence = oracleFrameEvidence(captures);
    const [odds, validity, costs, depth81, surfaces81] = await Promise.all(
      [
        pipeline.columns.logOdds,
        pipeline.columns.mapValidity,
        pipeline.columns.friction,
        pipeline.columns.depth,
        pipeline.columns.surfaces
      ].map(readWords)
    );
    const blocked: number[] = [];
    for (let row = 1; row < 15; row++) {
      for (let column = 1; column < 15; column++) {
        const cell = row * 16 + column;
        const valid = validity.getUint32(cell * 4, true);
        expect([0, 1]).toContain(valid);
        const friction = costs.getFloat32(cell * 4, true);
        if (valid === 0) expect(friction).toBeNaN();
        else if (friction !== 1) {
          expect(friction).toBeNaN();
          blocked.push(cell);
        }
        if (evidence.occupied[cell] === 0) continue;
        const signedHalfUnits = 2 * evidence.occupied[cell] - evidence.free[cell];
        expect(Math.abs(signedHalfUnits)).toBeGreaterThan(8);
        expect(odds.getInt32(cell * 4, true)).toBe(Math.sign(signedHalfUnits) * 4096);
      }
    }
    // The 2×4 partition and the two 2×2 cart footprints. Either axis reversal
    // or confusing negative log odds with traversability moves or deletes cells.
    expect(blocked).toEqual([
      74, 75, 90, 91, 103, 104, 119, 120, 135, 136, 151, 152, 165, 166, 181, 182
    ]);

    let seed = 76543;
    for (let testCase = 0; testCase < 24; testCase++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const column = (seed >>> 7) % 64;
      const row = (seed >>> 16) % 48;
      const cameraIndex = testCase % 4;
      const {camera, timeMilliseconds} = captures[cameraIndex];
      const expected = oracleTrace(
        camera.origin,
        oracleRay(camera, column, row),
        getBoxes(timeMilliseconds)
      );
      const address = cameraIndex * PIXELS + row * 64 + column;
      expect(surfaces81.getUint32(address * 4, true)).toBe(expected.label);
      const actual = depth81.getFloat32(address * 4, true);
      // The ray direction uses up to eight rounded operations per axis followed by
      // one division. At ≤14 m and a face normal component above 0.08, a bound
      // of 12 × 14 × 2⁻²⁴ / 0.08 covers encoded pose and intersection error.
      expect(Math.abs(actual - expected.depth)).toBeLessThan((12 * 14 * 2 ** -24) / 0.08);
    }
    pipeline.reset();
    const westOnly = await pipeline.step(19);
    expect(westOnly.tracks.filter(track => track.measured)).toHaveLength(1);
    expect(westOnly.trackComplete).toBe(false);
    await expect(
      rigQuery(pipeline, westOnly, new RigHistory()).dispatch({
        name: 'count',
        arguments: {class: CLASS_NAME}
      })
    ).resolves.toMatchObject({value: 1, status: {complete: 0}});
  } finally {
    pipeline.destroy();
  }
}, 180_000);

it('routes only on certified BEV and ignores a failed certificate for a dropped camera', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const pipeline = new ReplayPipeline(device, CAMERAS);
  const pathCount = vi.spyOn(pipeline.columns.pathCount.buffer, 'readAsync');
  try {
    const {
      cameraInputComplete,
      calibrationComplete,
      mapInputIncomplete,
      mapCoverageMask,
      friction,
      lastSeenFrameStamp,
      lastSeenValidity,
      frameStamp,
      frameStamps
    } = pipeline.columns;
    // West has a fresh capture at frame zero and is unavailable at frame 18.
    // Its failed input certificate stays the same across both submissions.
    cameraInputComplete.buffer.write(Uint32Array.of(1, 1, 1, 0));
    const frame = await pipeline.step(0);
    expect(frame.mapFrame).toBe(0);
    expect(frame.mapComplete).toBe(false);
    expect(frame.route).toEqual({cells: [], status: 'map-incomplete'});
    await expect(pipeline.planLatestMap()).resolves.toEqual({cells: [], status: 'map-incomplete'});
    expect(pathCount).not.toHaveBeenCalled();
    const [incomplete, partialMask, blockedFriction] = await Promise.all(
      [mapInputIncomplete, mapCoverageMask, friction].map(readWords)
    );
    expect(incomplete.getUint32(0, true)).toBe(1);
    let hasPartialCoverage = false;
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const mask = partialMask.getUint32(cell * 4, true);
      expect(mask & (1 << 3)).toBe(0);
      hasPartialCoverage ||= mask !== 0;
      expect(blockedFriction.getFloat32(cell * 4, true)).toBeNaN();
    }
    expect(hasPartialCoverage).toBe(true);

    const source = 10 + 3 * MAP.width;
    const goal = 9 + 3 * MAP.width;
    const southFriction = oracleFrameFriction([{camera: CAMERAS[2], timeMilliseconds: 1509}]);
    expect(oracleCostField(southFriction, source)[goal]).toBe(MAP.cellSize);
    pipeline.columns.routeSource.buffer.write(Uint32Array.of(source));
    pipeline.setGoal(goal);
    const southOnly = await pipeline.step(18);
    expect(southOnly.mapFrame).toBe(18);
    expect(southOnly.mapComplete).toBe(true);
    expect(southOnly.route).toEqual({status: 'found', cells: [goal, source]});
    const [cleared, singleMask, history, historyValidity, tick, captures] = await Promise.all(
      [
        mapInputIncomplete,
        mapCoverageMask,
        lastSeenFrameStamp,
        lastSeenValidity,
        frameStamp,
        frameStamps
      ].map(readWords)
    );
    expect(cleared.getUint32(0, true)).toBe(0);
    const {wordCount} = GPU_FRAME_STAMP_LAYOUT;
    const wordsAt = (view: DataView, record: number) =>
      Array.from({length: wordCount}, (_, word) =>
        view.getUint32(4 * (record * wordCount + word), true)
      );
    expect(wordsAt(tick, 0)).toEqual([18, 0, 1_600_000, 0]);
    expect(wordsAt(captures, 2)).toEqual([18, 0, 1_651_000, 0]);
    expect(wordsAt(captures, 3)).toEqual([0xffffffff, 0xffffffff, 0, 0]);
    let updatedCells = 0;
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const mask = singleMask.getUint32(cell * 4, true);
      expect([0, 1 << 2]).toContain(mask);
      if (mask !== 0) {
        updatedCells++;
        expect(historyValidity.getUint32(cell * 4, true)).toBe(1);
        expect(wordsAt(history, cell)).toEqual([18, 0, 1_600_000, 0]);
      } else if (partialMask.getUint32(cell * 4, true) !== 0) {
        expect(historyValidity.getUint32(cell * 4, true)).toBe(1);
        expect(wordsAt(history, cell)).toEqual([0, 0, 100_000, 0]);
      }
    }
    expect(updatedCells).toBeGreaterThan(0);
    expect(pathCount).toHaveBeenCalledTimes(1);

    // A failed whole-rig certificate blocks the map even with every per-camera source certified.
    cameraInputComplete.buffer.write(Uint32Array.of(1, 1, 1, 1));
    calibrationComplete.buffer.write(Uint32Array.of(0));
    const uncertifiedRig = await pipeline.step(20);
    await expect(
      rigQuery(pipeline, uncertifiedRig, new RigHistory()).dispatch({
        name: 'locateInView',
        arguments: {point: {view: 'North', x: 30, y: 36}, viewB: 'East'}
      })
    ).resolves.toMatchObject({status: {complete: 0, inputIncomplete: 1}, value: {point: null}});
    expect(uncertifiedRig.mapComplete).toBe(false);
    expect(uncertifiedRig.trackComplete).toBe(false);
    expect(uncertifiedRig.tracks.every(track => !track.measured)).toBe(true);
    expect(uncertifiedRig.route).toEqual({status: 'map-incomplete', cells: []});
    expect((await readWords(mapInputIncomplete)).getUint32(0, true)).toBe(1);
    expect(pathCount).toHaveBeenCalledTimes(1);
  } finally {
    pathCount.mockRestore();
    pipeline.destroy();
  }
}, 120_000);

it('excludes a fresh South camera with an invalid calibration from TSDF and measured tracks', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const pipeline = new ReplayPipeline(device, CAMERAS);
  try {
    const {cameraInputComplete, tsdf, tsdfWeights, tsdfValidity} = pipeline.columns;
    const voxel = 15 + 32 * 6 + 32 * 32 * 2;
    cameraInputComplete.buffer.write(Uint32Array.of(1, 1, 0, 1));
    const rejected = await pipeline.step(18);
    expect(rejected.selection.cameras.map(camera => camera.status)).toEqual([
      'dropped',
      'dropped',
      'fresh',
      'dropped'
    ]);
    expect(rejected.tracks.filter(track => track.measured)).toEqual([]);
    expect(rejected.trackComplete).toBe(false);
    await expect(
      rigQuery(pipeline, rejected, new RigHistory()).dispatch({
        name: 'count',
        arguments: {class: CLASS_NAME}
      })
    ).resolves.toMatchObject({value: 0, status: {complete: 0}});
    expect(
      rejected.tracks.every(track => track.views[2] !== GPU_MULTI_CAMERA_VISIBILITY.observed)
    ).toBe(true);
    expect((await readWords(tsdfWeights)).getFloat32(voxel * 4, true)).toBe(0);
    expect((await readWords(tsdfValidity)).getUint32(voxel * 4, true)).toBe(0);

    pipeline.reset();
    cameraInputComplete.buffer.write(Uint32Array.of(1, 1, 1, 0));
    const certified = await pipeline.step(18);
    expect(certified.trackComplete).toBe(true);
    expect(certified.tracks.filter(track => track.measured)).toHaveLength(2);
    await expect(
      rigQuery(pipeline, certified, new RigHistory()).dispatch({
        name: 'count',
        arguments: {class: CLASS_NAME}
      })
    ).resolves.toMatchObject({value: 2, status: {complete: 1}});
    expect((await readWords(tsdfWeights)).getFloat32(voxel * 4, true)).toBe(1);
    expect((await readWords(tsdfValidity)).getUint32(voxel * 4, true)).toBe(1);
    // The closed-form South ray hits the floor more than one truncation distance behind the voxel.
    expect((await readWords(tsdf)).getFloat32(voxel * 4, true)).toBe(1);
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('withdraws the route on a one-frame outage and while paused on a new goal', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const pipeline = new ReplayPipeline(device, CAMERAS);
  const pathCount = vi.spyOn(pipeline.columns.pathCount.buffer, 'readAsync');
  try {
    const initial = await pipeline.step(29);
    expect(initial.mapFrame).toBe(29);
    expect(initial.mapComplete).toBe(true);
    expect(pathCount).toHaveBeenCalledTimes(1);
    const outage = await pipeline.step(30);
    expect(outage.selection.cameras.every(camera => camera.status === 'dropped')).toBe(true);
    expect(outage.mapFrame).toBe(30);
    expect(outage.mapComplete).toBe(false);
    expect(outage.route).toEqual({status: 'map-incomplete', cells: []});
    pipeline.setGoal(ROUTE_SOURCE);
    await expect(pipeline.planLatestMap()).resolves.toEqual({status: 'map-incomplete', cells: []});
    expect(pathCount).toHaveBeenCalledTimes(1);

    const recovered = await pipeline.step(31);
    expect(recovered.mapComplete).toBe(true);
    expect(recovered.mapFrame).toBe(31);
  } finally {
    pathCount.mockRestore();
    pipeline.destroy();
  }
}, 120_000);

it('retains tracks across a two-frame gap after starting replay at a nonzero ordinal', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const pipeline = new ReplayPipeline(device, CAMERAS);
  const history = new RigHistory();
  try {
    const {tsdf, tsdfWeights, tsdfValidity, tracks, trackViews, trackCount, trackComplete} =
      pipeline.columns;
    const reconstruction = [tsdf, tsdfWeights, tsdfValidity];
    const publication = [...reconstruction, tracks, trackViews, trackCount, trackComplete];
    const byteReadback = () => Promise.all(publication.map(column => column.buffer.readAsync()));
    const expectPublication = async (expected: Uint8Array[]) => {
      for (const [index, bytes] of (await byteReadback()).entries()) {
        expect(bytes.length).toBe(expected[index].length);
        expect(
          bytes.findIndex((byte, address) => byte !== expected[index][address]),
          publication[index].buffer.id
        ).toBe(-1);
      }
    };

    await pipeline.step(30);
    const coldOutage = await byteReadback();
    pipeline.reset();
    const initial = await pipeline.step(28);
    const original = await byteReadback();
    expect(initial.tracks).toHaveLength(2);
    expect(initial.mapComplete).toBe(true);
    const objectId = initial.tracks[0].id;
    history.push(initial);
    const firstQuery = rigQuery(pipeline, initial, history);
    const {lastSeenFrameStamp, lastSeenValidity, mapCoverageMask, mapComplete} = pipeline.columns;
    const [initialStamps, initialValidity] = await Promise.all(
      [lastSeenFrameStamp, lastSeenValidity].map(readWords)
    );
    const missed = await pipeline.step(30);
    expect(missed.selection.cameras.every(camera => camera.status === 'dropped')).toBe(true);
    expect(missed.tracks.map(track => track.id)).toEqual(initial.tracks.map(track => track.id));
    expect(missed.tracks.every(track => !track.measured && track.missedFrames === 2)).toBe(true);
    expect(missed.mapComplete).toBe(false);
    expect(missed.route).toEqual({cells: [], status: 'map-incomplete'});
    const [currentStamps, currentValidity, currentMask, emptyCertificate] = await Promise.all(
      [lastSeenFrameStamp, lastSeenValidity, mapCoverageMask, mapComplete].map(readWords)
    );
    // BEV certifies the empty snapshot. Replay requires observations to make it a routing map.
    expect(emptyCertificate.getUint32(0, true)).toBe(1);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      expect(currentMask.getUint32(4 * cell, true)).toBe(0);
      expect(currentValidity.getUint32(4 * cell, true)).toBe(
        initialValidity.getUint32(4 * cell, true)
      );
    }
    for (let word = 0; word < CELL_COUNT * GPU_FRAME_STAMP_LAYOUT.wordCount; word++) {
      expect(currentStamps.getUint32(4 * word, true)).toBe(initialStamps.getUint32(4 * word, true));
    }
    history.push(missed);
    const answer = await rigQuery(pipeline, missed, history).dispatch({
      name: 'track',
      arguments: {object: objectId}
    });
    expect(answer.value.samples).toHaveLength(2);
    expect(answer.value.samples[1]).toMatchObject({position: null, visibility: 'missing'});

    pipeline.reset();
    const voxel = 15 + 32 * 6 + 32 * 32 * 2;
    expect((await readWords(tsdfValidity)).getUint32(4 * voxel, true)).toBe(0);
    const restarted = await pipeline.step(28);
    expect(restarted.frame).toBe(initial.frame);
    await expectPublication(original);
    pipeline.reset();
    await pipeline.step(30);
    await expectPublication(coldOutage);
    await expect(
      firstQuery.dispatch({name: 'count', arguments: {class: CLASS_NAME}})
    ).rejects.toThrow('snapshot has expired');
  } finally {
    pipeline.destroy();
  }
}, 120_000);

it('integrates saturated TSDF observations in camera order on shared volume buffers', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const pipeline = new ReplayPipeline(device, CAMERAS);
  try {
    const {tsdf, tsdfWeights} = pipeline.columns;
    tsdf.buffer.write(new Float32Array(tsdf.length).fill(0.4));
    tsdfWeights.buffer.write(new Float32Array(tsdfWeights.length).fill(24));
    await pipeline.step(0);
    const packed = await readWords(tsdf);
    const fold = (samples: number[]) =>
      samples.reduce((distance, sample) => (24 * distance + sample) / 25, 0.4);
    let tested = 0;
    for (const level of [1, 2, 3, 4, 5, 6]) {
      for (const row of [6, 10, 14, 17, 21, 25]) {
        for (const column of [6, 11, 15, 17, 20, 25]) {
          const {samples} = oracleReplayVoxel(column, row, level);
          const expected = fold(samples);
          if (Math.abs(expected - fold([...samples].reverse())) < 2e-4) continue;
          const cell = column + VOLUME.width * (row + VOLUME.height * level);
          expect(Math.abs(packed.getFloat32(cell * 4, true) - expected)).toBeLessThan(2e-5);
          tested++;
        }
      }
    }
    expect(tested).toBeGreaterThan(0);
  } finally {
    pipeline.destroy();
  }
}, 120_000);
