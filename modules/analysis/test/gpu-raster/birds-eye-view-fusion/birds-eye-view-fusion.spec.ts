// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  type GPUCameraFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUBirdsEyeViewFusion,
  getGPUBirdsEyeViewFusionCameraParameterValues,
  getGPUBirdsEyeViewFusionParameterValues,
  getGPUBirdsEyeViewFusionRasterGrid,
  getGPUBirdsEyeViewFusionRigPoseParameterValues
} from '../../../src/raster-analysis/birds-eye-view-fusion/index';
import {
  GPUCostDistance,
  getGPUCostDistanceParameterValues
} from '../../../src/raster-analysis/cost-distance/index';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeBirdsEyeViewOnCPU,
  createCornerRay,
  createFloorPlan,
  createGramBoundaryPose,
  createGridFaceRay,
  createRigOriginBoundaryRay,
  type BirdsEyeViewOracleFrame
} from './birds-eye-view-fusion-oracle';

type OracleResult = ReturnType<typeof computeBirdsEyeViewOnCPU>;

function createFixture(
  device: Device,
  initial: BirdsEyeViewOracleFrame,
  routeSource?: number,
  sharedRecords = false
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const guard = 0xdeadbeef;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;

  function allocate<Format extends 'float32' | 'uint32' | 'sint32'>(
    id: string,
    format: Format,
    length: number
  ) {
    const data = new Uint32Array(length + 2).fill(guard);
    const buffer = device.createBuffer({
      id,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: data.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length, byteOffset: wordBytes});
    return {
      view,
      write(values: Float32Array | Int32Array | Uint32Array) {
        expect(values.length).toBe(length);
        buffer.write(values, wordBytes);
      },
      async read() {
        const bytes = await buffer.readAsync();
        const guards = new Uint32Array(bytes.buffer, bytes.byteOffset, length + 2);
        expect(guards[0]).toBe(guard);
        expect(guards[length + 1]).toBe(guard);
        const byteOffset = bytes.byteOffset + wordBytes;
        const values =
          format === 'float32'
            ? new Float32Array(bytes.buffer, byteOffset, length)
            : format === 'sint32'
              ? new Int32Array(bytes.buffer, byteOffset, length)
              : new Uint32Array(bytes.buffer, byteOffset, length);
        return Array.from(values);
      }
    };
  }

  const {grid, classCount} = initial;
  const cellCount = grid.width * grid.height;
  const parameters = allocate('frame-parameters', 'uint32', 7);
  const rigPose = allocate('rig-pose', 'float32', 12);
  const frameStamp = sharedRecords
    ? allocate('frame-stamp', 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount)
    : undefined;
  const cameraInputs = initial.cameras.map((camera, index) => {
    const pixelCount = camera.imageGrid.width * camera.imageGrid.height;
    return {
      description: camera,
      cameraParameters: allocate(
        `calibration-${index}`,
        'float32',
        sharedRecords ? GPU_POSE_RECORD_LAYOUT.wordCount : 16
      ),
      intrinsics: sharedRecords
        ? allocate(`intrinsics-${index}`, 'float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount)
        : undefined,
      depth: allocate(`depth-${index}`, 'float32', pixelCount),
      validity: camera.validity && allocate(`depth-validity-${index}`, 'uint32', pixelCount),
      classProbabilities:
        camera.classProbabilities &&
        allocate(`class-probabilities-${index}`, 'float32', classCount * pixelCount),
      availability:
        camera.availability !== undefined
          ? allocate(`availability-${index}`, 'uint32', 1)
          : undefined,
      inputComplete:
        camera.inputComplete !== undefined
          ? allocate(`input-complete-${index}`, 'uint32', 1)
          : undefined
    };
  });
  const logOdds = allocate('log-odds', 'sint32', cellCount);
  const validity = allocate('validity', 'uint32', cellCount);
  const maximumHeight = allocate('maximum-height', 'float32', cellCount);
  const coverageMask = allocate('coverage-mask', 'uint32', cellCount);
  const coverageCount = allocate('coverage-count', 'uint32', cellCount);
  const lastSeenFrame = sharedRecords
    ? undefined
    : allocate('last-seen-frame', 'uint32', cellCount);
  const lastSeenFrameStamp = sharedRecords
    ? allocate('last-seen-frame-stamp', 'uint32', cellCount * GPU_FRAME_STAMP_LAYOUT.wordCount)
    : undefined;
  const lastSeenValidity = sharedRecords
    ? allocate('last-seen-validity', 'uint32', cellCount)
    : undefined;
  const classProbabilities =
    classCount > 0
      ? allocate('fused-class-probabilities', 'float32', cellCount * classCount)
      : undefined;
  const friction = allocate('friction', 'float32', cellCount);
  const invalidCount = allocate('invalid-count', 'uint32', 1);
  const invalidParameters = allocate('invalid-parameters', 'uint32', 1);
  const inputIncomplete = allocate('input-incomplete', 'uint32', 1);
  const approximation = allocate('approximation', 'uint32', 1);
  const complete = allocate('complete', 'uint32', 1);

  graph.add(
    new GPUBirdsEyeViewFusion({
      grid,
      cameras: cameraInputs.map((camera, index) => ({
        imageGrid: camera.description.imageGrid,
        ...(camera.intrinsics
          ? {intrinsics: camera.intrinsics.view, cameraToRig: camera.cameraParameters.view}
          : {cameraParameters: camera.cameraParameters.view}),
        depth: {
          id: `depth-${index}`,
          format: 'float32',
          storage: {kind: 'buffer', values: camera.depth.view},
          validity: camera.validity?.view
        },
        classProbabilities: camera.classProbabilities?.view,
        availability: camera.availability?.view,
        inputComplete: camera.inputComplete?.view
      })),
      classCount,
      ...(sharedRecords ? {rigToWorld: rigPose.view} : {rigPose: rigPose.view}),
      frameStamp: frameStamp?.view,
      parameters: parameters.view,
      output: {
        logOdds: logOdds.view,
        validity: validity.view,
        maximumHeight: maximumHeight.view,
        coverageMask: coverageMask.view,
        coverageCount: coverageCount.view,
        lastSeenFrame: lastSeenFrame?.view,
        lastSeenFrameStamp: lastSeenFrameStamp?.view,
        lastSeenValidity: lastSeenValidity?.view,
        classProbabilities: classProbabilities?.view,
        friction: friction.view,
        status: {
          invalidCount: invalidCount.view,
          invalidParameters: invalidParameters.view,
          inputIncomplete: inputIncomplete.view,
          approximation: approximation.view,
          complete: complete.view
        }
      }
    })
  );

  const routeCosts =
    routeSource !== undefined ? allocate('route-cost', 'float32', cellCount) : undefined;
  if (routeCosts && routeSource !== undefined) {
    const routingGrid = getGPUBirdsEyeViewFusionRasterGrid(grid, initial.settings);
    const routingParameters = allocate('routing-parameters', 'float32', 8);
    routingParameters.write(getGPUCostDistanceParameterValues({}, routingGrid));
    const sources = allocate('routing-sources', 'uint32', 1);
    sources.write(Uint32Array.of(routeSource));
    graph.add(
      new GPUCostDistance({
        grid: routingGrid,
        friction: {
          id: 'bev-friction',
          format: 'float32',
          storage: {kind: 'buffer', values: friction.view},
          validity: validity.view
        },
        parameters: routingParameters.view,
        sources: sources.view,
        maximumIterations: 12,
        output: {costs: routeCosts.view}
      })
    );
  }

  let compiled: ReturnType<typeof graph.compile> | undefined;
  return {
    async expectFrame(
      frame: BirdsEyeViewOracleFrame,
      expected: OracleResult,
      rawInputs: {
        rigPose?: Float32Array;
        firstCameraCalibration?: Float32Array;
        frameStamp?: GPUCameraFrameStamp;
      } = {}
    ) {
      parameters.write(
        getGPUBirdsEyeViewFusionParameterValues(
          frameStamp ? {...frame.settings, frameIndex: undefined} : frame.settings
        )
      );
      if (frameStamp && rawInputs.frameStamp)
        frameStamp.write(packGPUFrameStamp(rawInputs.frameStamp));
      rigPose.write(
        rawInputs.rigPose ??
          (sharedRecords
            ? packGPUPoseRecord(frame.rigPose)
            : getGPUBirdsEyeViewFusionRigPoseParameterValues(frame.rigPose))
      );
      for (const [index, camera] of frame.cameras.entries()) {
        const input = cameraInputs[index];
        input.depth.write(Float32Array.from(camera.depth));
        const calibration = index === 0 ? rawInputs.firstCameraCalibration : undefined;
        if (input.intrinsics) {
          const {focalLengthX, focalLengthY, principalPointX, principalPointY, cameraToRig} =
            camera.calibration;
          input.intrinsics.write(
            packGPUPinholeRecord({
              fx: focalLengthX,
              fy: focalLengthY,
              cx: principalPointX,
              cy: principalPointY
            })
          );
          input.cameraParameters.write(calibration ?? packGPUPoseRecord(cameraToRig));
        } else {
          input.cameraParameters.write(
            calibration ?? getGPUBirdsEyeViewFusionCameraParameterValues(camera.calibration)
          );
        }
        if (camera.validity) input.validity?.write(Uint32Array.from(camera.validity));
        if (camera.classProbabilities)
          input.classProbabilities?.write(Float32Array.from(camera.classProbabilities));
        if (camera.availability !== undefined) {
          input.availability?.write(Uint32Array.of(camera.availability));
        }
        if (camera.inputComplete !== undefined)
          input.inputComplete?.write(Uint32Array.of(camera.inputComplete));
      }
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
      expect(await logOdds.read()).toEqual(expected.logOdds);
      expect(await validity.read()).toEqual(expected.validity);
      expect(await coverageMask.read()).toEqual(expected.coverageMask);
      expect(await coverageCount.read()).toEqual(expected.coverageCount);
      if (lastSeenFrame) expect(await lastSeenFrame.read()).toEqual(expected.lastSeenFrame);
      expectFloats(await maximumHeight.read(), expected.maximumHeight);
      expectFloats(await friction.read(), expected.friction);
      if (classProbabilities) {
        expectFloats(await classProbabilities.read(), expected.classProbabilities);
      }
      expect(await invalidCount.read()).toEqual([expected.status.invalidCount]);
      expect(await invalidParameters.read()).toEqual([expected.status.invalidParameters]);
      expect(await inputIncomplete.read()).toEqual([expected.status.inputIncomplete]);
      expect(await approximation.read()).toEqual([expected.status.approximation]);
      expect(await complete.read()).toEqual([expected.status.complete]);
      return routeCosts?.read();
    },
    async readStampHistory() {
      return {
        stamps: await lastSeenFrameStamp?.read(),
        validity: await lastSeenValidity?.read()
      };
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectFloats(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(1e-6);
    }
  }
}

it('fuses a rotated two-camera rig and routes directly on the current free-space grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = createFloorPlan();
  const [first, second] = frame.cameras;
  const fixture = createFixture(device, frame, 9);
  try {
    const expectedFirst = computeBirdsEyeViewOnCPU(frame);
    const initialCosts = Array(20).fill(Infinity);
    initialCosts[9] = 0;
    expect(await fixture.expectFrame(frame, expectedFirst)).toEqual(initialCosts);

    const partial = {
      ...frame,
      settings: {...frame.settings, frameIndex: 18, reset: false},
      cameras: [
        {
          ...first,
          validity: [1, 5, 1, 1],
          classProbabilities: [0.9, 0.9, 0.2, 0.8, 0, 1, NaN, NaN]
        },
        {...second, inputComplete: 0}
      ]
    };
    const expectedPartial = computeBirdsEyeViewOnCPU(partial, expectedFirst.lastSeenFrame);
    expect(expectedPartial.status).toEqual({
      invalidCount: 2,
      inputIncomplete: 1,
      invalidParameters: 0,
      approximation: 1,
      complete: 0
    });
    expect(expectedPartial.classProbabilities.slice(16, 18)).toEqual([205 / 1024, 819 / 1024]);
    expect(await fixture.expectFrame(partial, expectedPartial)).toEqual(Array(20).fill(Infinity));

    const replay = {
      ...frame,
      settings: {...frame.settings, frameIndex: 0xfffffffe, reset: false},
      cameras: [
        {...first, validity: [0, 0, 0, 0]},
        {...second, depth: [2]}
      ]
    };
    const expectedReplay = computeBirdsEyeViewOnCPU(replay, expectedPartial.lastSeenFrame);
    const replayCosts = Array(20).fill(Infinity);
    replayCosts[9] = 0;
    replayCosts[8] = 1;
    expect(await fixture.expectFrame(replay, expectedReplay)).toEqual(replayCosts);
    expect(expectedReplay.lastSeenFrame.slice(5, 10)).toEqual([
      18, 18, 0xfffffffe, 0xfffffffe, 0xfffffffe
    ]);

    // A bad per-camera focal length skips just that camera and preserves the newer ordinals.
    const badCalibration = getGPUBirdsEyeViewFusionCameraParameterValues(first.calibration);
    badCalibration[0] = 0;
    const older = {...frame, settings: {...frame.settings, frameIndex: 19, reset: false}};
    const expectedOlder = computeBirdsEyeViewOnCPU(
      {
        ...older,
        cameras: [{...first, calibration: {...first.calibration, focalLengthX: 0}}, second]
      },
      expectedReplay.lastSeenFrame
    );
    expect(expectedOlder.status).toEqual({
      invalidCount: 0,
      invalidParameters: 1,
      inputIncomplete: 0,
      approximation: 0,
      complete: 0
    });
    expect(
      await fixture.expectFrame(older, expectedOlder, {firstCameraCalibration: badCalibration})
    ).toEqual(Array(20).fill(Infinity));

    // An invalid rig supplied directly by an upstream GPU stage cannot clear last-seen state.
    const invalidRig = Float32Array.from(frame.rigPose, (value, index) =>
      index === 0 ? NaN : value
    );
    const invalid = {...frame, settings: {...frame.settings, frameIndex: 2, reset: true}};
    const expectedInvalid = computeBirdsEyeViewOnCPU(
      {
        ...invalid,
        settings: {...invalid.settings, reset: false},
        cameras: []
      },
      expectedOlder.lastSeenFrame
    );
    expectedInvalid.status.invalidParameters = 1;
    expectedInvalid.status.complete = 0;
    expect(await fixture.expectFrame(invalid, expectedInvalid, {rigPose: invalidRig})).toEqual(
      Array(20).fill(Infinity)
    );

    // A valid reset then discards the large ordinals, including for cells unseen in that frame.
    const reset = {...replay, settings: {...replay.settings, frameIndex: 2, reset: true}};
    const expectedReset = computeBirdsEyeViewOnCPU(reset, expectedReplay.lastSeenFrame);
    expect(await fixture.expectFrame(reset, expectedReset)).toEqual(replayCosts);
    expect(expectedReset.lastSeenFrame.slice(5, 10)).toEqual([0xffffffff, 0xffffffff, 2, 2, 2]);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('consumes separate shared camera records and retains the newest full frame stamp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createFloorPlan();
  const frame = {
    ...initial,
    cameras: initial.cameras.map(camera => ({...camera, availability: 1}))
  };
  const fixture = createFixture(device, frame, undefined, true);
  const expected = computeBirdsEyeViewOnCPU(frame);
  const stamp = {frameIndex: 0x100000005n, timestampMicroseconds: -3n};
  const history = {
    stamps: expected.coverageMask.flatMap(mask =>
      mask === 0 ? [0, 0, 0, 0] : [5, 1, 0xfffffffd, 0xffffffff]
    ),
    validity: expected.coverageMask.map(mask => Number(mask !== 0))
  };
  try {
    await fixture.expectFrame(frame, expected, {frameStamp: stamp});
    expect(await fixture.readStampHistory()).toEqual(history);
    const replay = {...frame, settings: {...frame.settings, reset: false}};
    await fixture.expectFrame(replay, expected, {
      frameStamp: {frameIndex: 0xffffffffn, timestampMicroseconds: 7n}
    });
    expect(await fixture.readStampHistory()).toEqual(history);
    const reset = {
      ...frame,
      cameras: frame.cameras.map((camera, index) => ({
        ...camera,
        availability: index === 0 ? 0 : 7
      }))
    };
    await fixture.expectFrame(reset, computeBirdsEyeViewOnCPU(reset), {frameStamp: stamp});
    expect(await fixture.readStampHistory()).toEqual({
      stamps: Array(80).fill(0),
      validity: Array(20).fill(0)
    });
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('keeps healthy-camera routes during expected dropouts and blocks them on admitted failures', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createFloorPlan();
  const [healthy, second] = initial.cameras;
  const frameWithCamera = (frameIndex: number, availability: number, inputComplete: number) => ({
    ...initial,
    settings: {...initial.settings, frameIndex, reset: frameIndex === 17},
    cameras: [healthy, {...second, availability, inputComplete}]
  });
  const online = frameWithCamera(17, 1, 1);
  const expectedOnline = computeBirdsEyeViewOnCPU(online);
  const routeCosts = Array(20).fill(Infinity);
  routeCosts[5] = 0;
  routeCosts[6] = 1;
  routeCosts[7] = 2;
  const fixture = createFixture(device, online, 5);
  try {
    expect(await fixture.expectFrame(online, expectedOnline)).toEqual(routeCosts);

    // The dropped slot still holds its previous depth sample and a failed certificate.
    const dropped = frameWithCamera(18, 0, 0);
    const expectedDropped = computeBirdsEyeViewOnCPU(dropped, expectedOnline.lastSeenFrame);
    expect(expectedDropped.status).toEqual(expectedOnline.status);
    expect(expectedDropped.coverageMask.slice(5, 10)).toEqual([1, 1, 1, 1, 0]);
    expect(expectedDropped.lastSeenFrame[9]).toBe(17);
    expect(await fixture.expectFrame(dropped, expectedDropped)).toEqual(routeCosts);

    const failed = frameWithCamera(19, 1, 0);
    const expectedFailed = computeBirdsEyeViewOnCPU(failed, expectedDropped.lastSeenFrame);
    expect(expectedFailed.status.inputIncomplete).toBe(1);
    expect(expectedFailed.status.complete).toBe(0);
    expect(await fixture.expectFrame(failed, expectedFailed)).toEqual(Array(20).fill(Infinity));

    const recovered = frameWithCamera(20, 1, 1);
    const expectedRecovered = computeBirdsEyeViewOnCPU(recovered, expectedFailed.lastSeenFrame);
    expect(expectedRecovered.coverageMask[9]).toBe(2);
    expect(expectedRecovered.lastSeenFrame[9]).toBe(20);
    expect(await fixture.expectFrame(recovered, expectedRecovered)).toEqual(routeCosts);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('clips rays against the XY grid and height band with exact corner and face ownership', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const frame of [createCornerRay(), createGridFaceRay()]) {
    const fixture = createFixture(device, frame);
    try {
      await fixture.expectFrame(frame, computeBirdsEyeViewOnCPU(frame));
    } finally {
      fixture.destroy();
    }
  }
});

it('keeps a near-plane obstacle and its friction fixed when the internal rig origin moves', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = createRigOriginBoundaryRay();
  const [camera] = frame.cameras;
  const rigPose = [...frame.rigPose];
  rigPose[3] = -2;
  const cameraToRig = [...camera.calibration.cameraToRig];
  cameraToRig[3] = 2;
  const shifted = {
    ...frame,
    rigPose,
    cameras: [{...camera, calibration: {...camera.calibration, cameraToRig}}]
  };
  const expected = computeBirdsEyeViewOnCPU(frame);
  expect(expected.logOdds).toEqual([1024, 0]);
  expect(expected.friction).toEqual([NaN, NaN]);
  expect(computeBirdsEyeViewOnCPU(shifted)).toEqual(expected);
  const fixture = createFixture(device, frame);
  try {
    await fixture.expectFrame(frame, expected);
    await fixture.expectFrame(shifted, expected);
  } finally {
    fixture.destroy();
  }
});

it('agrees with the pose packers on both sides of the exact Gram tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createRigOriginBoundaryRay();
  const [camera] = initial.cameras;
  const inside = createGramBoundaryPose(Math.fround(0.03162277));
  const outside = createGramBoundaryPose(Math.fround(0.03162278));
  const frame = {
    ...initial,
    rigPose: inside,
    cameras: [
      {
        ...camera,
        calibration: {...camera.calibration, principalPointX: 0, cameraToRig: inside}
      }
    ]
  };
  const expected = computeBirdsEyeViewOnCPU(frame);
  expect(expected.logOdds).toEqual([1024, 0]);
  const rejected = computeBirdsEyeViewOnCPU({...frame, cameras: []});
  rejected.status.invalidParameters = 1;
  rejected.status.complete = 0;

  const badCamera = getGPUBirdsEyeViewFusionCameraParameterValues(frame.cameras[0].calibration);
  badCamera.set(outside, 4);
  const fixture = createFixture(device, frame);
  try {
    await fixture.expectFrame(frame, expected);
    // These records mimic a GPU producer writing directly into the views, bypassing the packers.
    const noReset = {...frame, settings: {...frame.settings, reset: false}};
    const badRigExpected = {...rejected, lastSeenFrame: expected.lastSeenFrame};
    await fixture.expectFrame(noReset, badRigExpected, {rigPose: Float32Array.from(outside)});
    await fixture.expectFrame(frame, rejected, {firstCameraCalibration: badCamera});
  } finally {
    fixture.destroy();
  }
});

it('fuses opposite semantic distributions from two cameras and removes a masked camera on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createRigOriginBoundaryRay();
  const [camera] = initial.cameras;
  const first = {...camera, classProbabilities: [1, 0]};
  const second = {...camera, validity: [1], classProbabilities: [0, 1]};
  const frame = {...initial, classCount: 2, cameras: [first, second]};
  const replay = {...frame, cameras: [first, {...second, validity: [0]}]};
  const fused = computeBirdsEyeViewOnCPU(frame);
  const masked = computeBirdsEyeViewOnCPU(replay);
  expect(fused.classProbabilities.slice(0, 2)).toEqual([0.5, 0.5]);
  expect(masked.classProbabilities.slice(0, 2)).toEqual([1, 0]);
  const fixture = createFixture(device, frame);
  try {
    await fixture.expectFrame(frame, fused);
    await fixture.expectFrame(replay, masked);
  } finally {
    fixture.destroy();
  }
});

it('checks the exact probability sum at both tolerance edges and rounds half-unit mass independently', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createCornerRay();
  const [camera] = initial.cameras;
  const withProbabilities = (classProbabilities: number[]) => ({
    ...initial,
    classCount: 2,
    cameras: [{...camera, classProbabilities}]
  });
  const halfUnit = 2 ** -11;
  const cases = [
    {probabilities: [1, Math.fround(0.00999999)], firstMass: 1024, secondMass: 10},
    {probabilities: [1, Math.fround(0.01000001)], firstMass: 0, secondMass: 0},
    {probabilities: [0.5, Math.fround(0.49000001)], firstMass: 512, secondMass: 502},
    {probabilities: [0.5, Math.fround(0.48999998)], firstMass: 0, secondMass: 0},
    {probabilities: [1, halfUnit - 2 ** -35], firstMass: 1024, secondMass: 0},
    {probabilities: [1, halfUnit], firstMass: 1024, secondMass: 1},
    {probabilities: [1, halfUnit + 2 ** -34], firstMass: 1024, secondMass: 1}
  ];
  const fixture = createFixture(device, withProbabilities(cases[0].probabilities));
  try {
    for (const {probabilities, firstMass, secondMass} of cases) {
      const frame = withProbabilities(probabilities);
      const expected = computeBirdsEyeViewOnCPU(frame);
      const totalMass = firstMass + secondMass;
      expect(expected.classProbabilities.slice(30, 32)).toEqual([
        firstMass / totalMass,
        secondMass / totalMass
      ]);
      expect(expected.status.invalidCount).toBe(totalMass === 0 ? 1 : 0);
      expect(expected.friction[0]).toEqual(totalMass === 0 ? NaN : 1);
      await fixture.expectFrame(frame, expected);
    }
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('retains bit 31 and clamps evidence after all cameras have voted', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const single = createCornerRay();
  const camera = single.cameras[0];
  const frame = {
    ...single,
    settings: {...single.settings, maximumHeight: 4},
    cameras: Array.from({length: 32}, (_, index) =>
      index < 10 ? {...camera, depth: [1.75]} : camera
    )
  };
  const fixture = createFixture(device, frame);
  try {
    await fixture.expectFrame(frame, computeBirdsEyeViewOnCPU(frame));
  } finally {
    fixture.destroy();
  }
}, 30_000);
