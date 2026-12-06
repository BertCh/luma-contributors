// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_PINHOLE_RECORD_LAYOUT,
  pixelCentreToEdge
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../../modules/analysis/src/testing/gpu-contributor-test-utils';
import {
  referenceReplayPixel,
  referenceReplayPointToWorld,
  referenceReplayRgb
} from './replay-reference';
import {addReplayImageExtents, addWalkaroundImageBoxes} from './src/object-masks';
import {allocateWalkaround, WalkaroundBuffers, WalkaroundGraph} from './src/resources';
import {
  getReplayCamera,
  getWalkaroundVideoIntrinsics,
  packReplayRelativeTransform,
  packReplayCameraToWorld,
  PINHOLE,
  validateVideoDimensions
} from './src/scene';
import {
  createWalkaroundScheduler,
  getWalkaroundFrameGaps,
  planFrame,
  PresentedFrameClock,
  settleFrame,
  submitWalkaroundFrame,
  VIDEO_TIMESTAMP_FEATURES
} from './src/schedule';
import {loadWeights} from './src/weights';

it('rejects invalid replay indices and video axes with named bounds', () => {
  expect(() => getReplayCamera(-1)).toThrow('walkaround frameIndex must be an integer in [0, 359]');
  expect(() => getReplayCamera(360)).toThrow(
    'walkaround frameIndex must be an integer in [0, 359]'
  );
  expect(() => getReplayCamera(0.5)).toThrow(
    'walkaround frameIndex must be an integer in [0, 359]'
  );
  expect(() => validateVideoDimensions(0, 480)).toThrow(
    'walkaround video.width must be an integer in [1, 4096]'
  );
  expect(() => validateVideoDimensions(640, 4097)).toThrow(
    'walkaround video.height must be an integer in [1, 4096]'
  );
  expect(() => validateVideoDimensions(640, 480)).not.toThrow();
});

it('hits foreground boxes ahead of the back wall and reports axial depth', () => {
  const camera = getReplayCamera(0);
  expect(camera).toEqual({position: [0, 0, 0], yaw: 0});
  expect(referenceReplayPixel(camera, 40, 64)).toEqual({label: 0, depth: 2.35});
  expect(referenceReplayPixel(camera, 108, 57)).toEqual({label: 1, depth: 3.12});
  expect(referenceReplayPixel(camera, 80, 48)).toEqual({label: 2, depth: 4.63});
  expect(referenceReplayPixel(camera, 79, 30)).toEqual({label: GPU_BACKGROUND_LABEL, depth: 6.75});
  const floor = referenceReplayPixel(camera, 80, 90);
  expect(floor.label).toBe(GPU_BACKGROUND_LABEL);
  expect(floor.depth).toBeCloseTo(1.25 / 0.425, 10);
});

it('packs a signed source-to-current transform with row-major translation', () => {
  const transform = packReplayRelativeTransform(
    {position: [0, 0, 0], yaw: 0},
    {position: [2, -1, 0], yaw: Math.PI / 2}
  );
  // World (4, 0, 3) minus camera origin is (2, 1, 3).
  // The new camera faces +X and its right axis is -Z.
  const mapped = [0, 4, 8].map(
    offset => transform[offset] * 4 + transform[offset + 2] * 3 + transform[offset + 3]
  );
  expect(mapped[0]).toBeCloseTo(-3, 12);
  expect(mapped[1]).toBe(1);
  expect(mapped[2]).toBeCloseTo(2, 12);
});

it('requests the correct dependent stages on fresh, propagated and manually routed frames', () => {
  expect(planFrame({frameIndex: 0, routeRequested: false})).toEqual([
    'ingest',
    'depth',
    'scale',
    'odometry',
    'objects',
    'fusion',
    'occupancy',
    'route',
    'history'
  ]);
  expect(planFrame({frameIndex: 1, routeRequested: false})).toEqual([
    'ingest',
    'flow',
    'reproject',
    'objects',
    'history'
  ]);
  expect(planFrame({frameIndex: 1, routeRequested: true})).toContain('route');
  expect(planFrame({frameIndex: 6, routeRequested: false})).toEqual([
    'ingest',
    'flow',
    'reproject',
    'depth',
    'scale',
    'odometry',
    'objects',
    'fusion',
    'occupancy',
    'route',
    'history'
  ]);
  expect(planFrame({frameIndex: 7, fresh: true, routeRequested: false})).toContain('depth');
});

it('admits a 10 Hz source only on presented frames and preserves gaps and PTS', () => {
  const clock = new PresentedFrameClock();
  const first = {presentedFrames: 18, mediaTime: 4.1};
  expect(clock.take(0, first, false)).toEqual({sequence: 18, timestampMicroseconds: 4100000});
  expect(clock.take(34, first, false)).toBeUndefined();
  expect(clock.take(100, {presentedFrames: 19, mediaTime: 4.2}, true)).toBeUndefined();
  expect(clock.take(200, {presentedFrames: 20, mediaTime: 4.3}, false)).toEqual({
    sequence: 20,
    timestampMicroseconds: 4300000
  });
  expect(clock.take(300, {presentedFrames: 23, mediaTime: 4.6}, false)?.sequence).toBe(23);
  const camera = new PresentedFrameClock(true);
  expect(
    camera.take(0, {...first, mediaTime: 0, presentationTime: 25}, false)?.timestampMicroseconds
  ).toBe(25000);
  expect(
    camera.take(100, {presentedFrames: 19, mediaTime: 0, presentationTime: 125}, false)
      ?.timestampMicroseconds
  ).toBe(125000);
});

it('requests optional GPU timing and makes admission decisions using the measured keyframe time', () => {
  expect(VIDEO_TIMESTAMP_FEATURES).toContain('timestamp-query');
  const scheduler = createWalkaroundScheduler(true);
  const request = ['keyframe', 'mapping'];
  scheduler.runFrame({frameId: 0, timeMilliseconds: 0, requestedStageIds: request}, () => true);
  const timedFrame = (frameId: number, cost: number) =>
    scheduler.runFrame(
      {
        frameId,
        timeMilliseconds: frameId * 100,
        requestedStageIds: request,
        timings: [
          {
            stageId: 'keyframe',
            submittedFrameId: frameId - 1,
            resolutionIndex: 0,
            gpuTimeMilliseconds: cost,
            source: 'gpu'
          }
        ]
      },
      run => run.stageId !== 'mapping'
    );
  const slow = timedFrame(1, 700);
  expect(
    slow.submissions.find(stage => stage.stageId === 'keyframe')?.estimatedGPUTimeMilliseconds
  ).toBe(700);
  expect(slow.status.get('mapping')).toBe('skipped');
  const overBudget = timedFrame(2, 1010);
  expect(overBudget.status.get('keyframe')).toBe('budget');
  expect(overBudget.outputs.get('keyframe')?.submittedFrameId).toBe(1);
});

it('clears in-flight state before notifying failure and never resumes routing after rejection', async () => {
  const session = {busy: true};
  const failure = new Error('synthetic GPU loss');
  const resumed = vi.fn();
  const stopped = vi.fn(() => {
    expect(session.busy).toBe(false);
  });
  await settleFrame(session, Promise.reject(failure), resumed, stopped);
  expect(stopped).toHaveBeenCalledWith(failure);
  expect(resumed).not.toHaveBeenCalled();
  expect(session.busy).toBe(false);
});

it('preflights byte limits before requesting weights and rejects a changed digest', async () => {
  const fetcher = vi.fn(async () => new Response(Uint8Array.of(1, 2, 3)));
  vi.stubGlobal('fetch', fetcher);
  const source = {
    url: 'https://example.invalid/walkaround-weights',
    sha256: '0'.repeat(64),
    bytes: 3
  };
  const signal = new AbortController().signal;
  const report = () => {};
  const limits = {maxBufferSize: 128 * 1024 * 1024, maxStorageBufferBindingSize: 128 * 1024 * 1024};
  try {
    await expect(
      loadWeights(source, {...limits, maxBufferSize: 4}, signal, report)
    ).rejects.toThrow('maxBufferSize');
    await expect(
      loadWeights({...source, bytes: 268435457}, limits, signal, report)
    ).rejects.toThrow('weights.bytes');
    expect(fetcher).not.toHaveBeenCalled();
    await expect(loadWeights(source, limits, signal, report)).rejects.toThrow(/SHA-256/i);
    expect(fetcher).toHaveBeenCalledOnce();
  } finally {
    vi.unstubAllGlobals();
  }
});

it('uses an integer-centre packed pinhole and admits video keyframes on the source clock', () => {
  expect(Array.from(PINHOLE)).toEqual([100, 100, 79.5, 47.5]);
  expect(pixelCentreToEdge(PINHOLE[GPU_PINHOLE_RECORD_LAYOUT.cx])).toBe(80);
  const scheduler = createWalkaroundScheduler(true);
  const frame = (frameId: number, timestampMicroseconds: number) =>
    scheduler.runFrame({frameId, timestampMicroseconds}, run => run.stageId !== 'mapping');
  expect(frame(10, 0).status.get('keyframe')).toBe('submitted');
  expect(frame(15, 99999).status.get('keyframe')).toBe('not-due');
  expect(frame(16, 100000).status.get('keyframe')).toBe('submitted');
});

it('uses the elapsed source frames of each consumer independently', () => {
  expect(getWalkaroundFrameGaps(8, {})).toEqual({transport: 1, reprojection: 1, scale: 1});
  // Transport used frame 30. Depth still references 10, while the scale graph submitted at
  // frame 18 before a later stage failed to retain the fresh image.
  expect(getWalkaroundFrameGaps(35, {previous: 30, reference: 10, scale: 18})).toEqual({
    transport: 5,
    reprojection: 25,
    scale: 17
  });
  expect(getWalkaroundFrameGaps(0x100000006, {reference: 4}).reprojection).toBe(0xffffffff);
  expect(() => getWalkaroundFrameGaps(35, {previous: 35})).toThrow('source sequence must increase');
});

it('maps asymmetric source calibration through a vertical center crop in pixel-centre coordinates', () => {
  // 640 × 480 becomes 160 × 120. Twelve working rows are cropped from the top, so
  // working centres map to source centres as (4x + 1.5, 4y + 49.5).
  const source = {fx: 480, fy: 320, cx: 239.5, cy: 279.5};
  const dimensions = {width: 640, height: 480};
  expect(getWalkaroundVideoIntrinsics({...dimensions, displayIntrinsics: source})).toEqual({
    fx: 120,
    fy: 80,
    cx: 59.5,
    cy: 57.5
  });
  expect(getWalkaroundVideoIntrinsics(dimensions)).toEqual({fx: 100, fy: 100, cx: 79.5, cy: 47.5});
  expect(() =>
    getWalkaroundVideoIntrinsics({...dimensions, displayIntrinsics: {...source, fx: 0}})
  ).toThrow(/walkaround intrinsics\.fx must be a finite number/);
  expect(() =>
    getWalkaroundVideoIntrinsics({...dimensions, displayIntrinsics: {...source, cy: Infinity}})
  ).toThrow(/walkaround intrinsics\.cy must be a finite number/);
  expect(() =>
    getWalkaroundVideoIntrinsics({...dimensions, displayIntrinsics: {...source, fy: -1}})
  ).toThrow(/walkaround intrinsics\.fy must be a finite number/);
  expect(() =>
    getWalkaroundVideoIntrinsics({...dimensions, displayIntrinsics: {...source, cx: NaN}})
  ).toThrow(/walkaround intrinsics\.cx must be a finite number/);
});

it('admits a near-budget live keyframe before routing and services the pending route on the next frame', () => {
  const scheduler = createWalkaroundScheduler(true);
  const submit = (
    frameIndex: number,
    frameId: number,
    timestampMicroseconds: number,
    routePending: boolean,
    keyframeCost?: number
  ) =>
    submitWalkaroundFrame(
      scheduler,
      {
        frameId,
        timestampMicroseconds,
        timings:
          keyframeCost === undefined
            ? []
            : [
                {
                  stageId: 'keyframe',
                  resolutionIndex: 0,
                  submittedFrameId: 10,
                  gpuTimeMilliseconds: keyframeCost,
                  source: 'gpu'
                }
              ]
      },
      true,
      planFrame({frameIndex, fresh: true, routeRequested: routePending}),
      routePending,
      () => {}
    );

  expect(submit(0, 10, 0, true).routeCanRun).toBe(true);
  const due = submit(1, 20, 100000, true, 987);
  expect(due.submitted).toEqual([
    'ingest',
    'flow',
    'reproject',
    'depth',
    'scale',
    'odometry',
    'objects',
    'fusion',
    'occupancy',
    'history'
  ]);
  expect(due.result.estimatedGPUTimeMilliseconds).toBe(999);
  expect(due.routeRequested).toBe(true);
  expect(due.routeCanRun).toBe(false);
  const next = submit(2, 21, 133333, due.routeRequested);
  expect(next.result.status.get('keyframe')).toBe('not-due');
  expect(next.submitted).toEqual(['ingest', 'flow', 'reproject', 'objects', 'history']);
  expect(next.routeCanRun).toBe(true);
  const later = submit(3, 26, 200000, false);
  expect(later.publishedFresh).toBe(true);
  expect(later.routeRequested).toBe(true);
  expect(later.routeCanRun).toBe(false);
});

it('defers a keyframe reconsidered after its object consumer ran', () => {
  const scheduler = createWalkaroundScheduler(true);
  submitWalkaroundFrame(
    scheduler,
    {frameId: 10, timestampMicroseconds: 0},
    true,
    planFrame({frameIndex: 0, fresh: true, routeRequested: false}),
    false,
    () => {}
  );
  // Reserving 12 ms leaves 988 ms for the keyframe. Skipping mapping releases 4 ms,
  // which makes a 989 ms keyframe fit after the object consumer has already run.
  const deferred = submitWalkaroundFrame(
    scheduler,
    {
      frameId: 20,
      timestampMicroseconds: 100000,
      timings: [
        {
          stageId: 'keyframe',
          resolutionIndex: 0,
          submittedFrameId: 10,
          gpuTimeMilliseconds: 989,
          source: 'gpu'
        }
      ]
    },
    true,
    planFrame({frameIndex: 1, fresh: true, routeRequested: false}),
    false,
    () => {}
  );
  expect(deferred.keyframeDeferred).toBe(true);
  expect(deferred.result.status.get('keyframe')).toBe('skipped');
  expect(deferred.submitted).toEqual(['ingest', 'flow', 'reproject', 'objects', 'history']);
});

it('checks replay RGB palette and the nearest reference samples at the two wall rays', () => {
  expect(referenceReplayRgb(80, 90).map(value => Math.round(255 * value))).toEqual([70, 90, 111]);
  expect(referenceReplayRgb(79, 30).map(value => Math.round(255 * value))).toEqual([111, 136, 166]);
  const current = getReplayCamera(1);
  const old = getReplayCamera(0);
  for (const [column, row, nearest] of [
    [96, 40, 1],
    [79, 30, GPU_BACKGROUND_LABEL],
    [159, 30, -1]
  ]) {
    const point = referenceReplayPixel(current, column, row);
    expect(point.label).toBe(GPU_BACKGROUND_LABEL);
    const lateral = ((column - 79.5) * point.depth) / 100;
    const horizontal =
      current.position[0] + lateral * Math.cos(current.yaw) + point.depth * Math.sin(current.yaw);
    const axial =
      current.position[2] - lateral * Math.sin(current.yaw) + point.depth * Math.cos(current.yaw);
    const referenceColumn = Math.floor(80 + (100 * horizontal) / axial);
    const referenceRow = Math.floor(48 + ((row - 47.5) * point.depth) / axial);
    expect(
      referenceColumn >= 160 ? -1 : referenceReplayPixel(old, referenceColumn, referenceRow).label
    ).toBe(nearest);
  }
});

it('agrees with a float64 pinhole and pose oracle across seeded replay and crop cases', () => {
  let seed = 42;
  const random = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  const rotate = (angle: number, point: readonly number[]) => [
    Math.cos(angle) * point[0] + Math.sin(angle) * point[2],
    point[1],
    -Math.sin(angle) * point[0] + Math.cos(angle) * point[2]
  ];
  const apply = (matrix: Float32Array, point: readonly number[]) =>
    [0, 4, 8].map(
      offset =>
        matrix[offset + 3] +
        point.reduce((sum, value, axis) => sum + matrix[offset + axis] * value, 0)
    );
  for (let testCase = 0; testCase < 24; testCase++) {
    const width = testCase === 0 ? 1 : testCase === 23 ? 4096 : 80 + Math.floor(random() * 900);
    const height = testCase === 0 ? 4096 : testCase === 23 ? 1 : 90 + Math.floor(random() * 740);
    const source = {
      fx: 120 + 750 * random(),
      fy: 300 + 800 * random(),
      cx: width * 0.31,
      cy: height * 0.64
    };
    const actual = getWalkaroundVideoIntrinsics({width, height, displayIntrinsics: source});
    // The resize protocol covers the frame with integer resized dimensions. The
    // closest even offset wins ties when centering the integer crop.
    const ratio = 3 * width <= 5 * height ? [160, width] : [96, height];
    const resized = [width, height].map(length => Math.floor((length * ratio[0]) / ratio[1]));
    const centreCrop = (surplus: number) => {
      const low = Math.floor(surplus / 2);
      return surplus % 2 === 0 || low % 2 === 0 ? low : low + 1;
    };
    const horizontal = resized[0] / width;
    const vertical = resized[1] / height;
    const x = (source.cx + 0.5) * horizontal - centreCrop(resized[0] - 160) - 0.5;
    const y = (source.cy + 0.5) * vertical - centreCrop(resized[1] - 96) - 0.5;
    // Float64 cover/crop arithmetic has at most eight operations at this scale.
    for (const [value, expected] of [
      [actual.fx, source.fx * horizontal],
      [actual.fy, source.fy * vertical],
      [actual.cx, x],
      [actual.cy, y]
    ]) {
      expect(Math.abs(value - expected)).toBeLessThan(
        12 * Number.EPSILON * Math.max(...resized, Math.abs(expected))
      );
    }
    const first = getReplayCamera(Math.floor(360 * random()));
    const second = getReplayCamera(Math.floor(360 * random()));
    const point = [2 * random() - 1, random() - 0.4, 0.25 + 6 * random()];
    const world = rotate(first.yaw, point).map(
      (coordinate, axis) => coordinate + first.position[axis]
    );
    const expected = rotate(
      -second.yaw,
      world.map((coordinate, axis) => coordinate - second.position[axis])
    );
    // The packed 3×4 poses each quantize two trigonometric coefficients and a translation
    // per output; composition rounds again. Twenty binary32 roundoffs at 8 m bound both.
    const tolerance = 20 * 8 * 2 ** -24;
    apply(packReplayCameraToWorld(first), point).forEach((value, axis) =>
      expect(Math.abs(value - world[axis])).toBeLessThan(tolerance)
    );
    apply(packReplayRelativeTransform(first, second), point).forEach((value, axis) =>
      expect(Math.abs(value - expected[axis])).toBeLessThan(tolerance)
    );
  }
  expect(() => validateVideoDimensions(4097, 64)).toThrow(
    'walkaround video.width must be an integer in [1, 4096]'
  );
  expect(() => validateVideoDimensions(64, 0)).toThrow(
    'walkaround video.height must be an integer in [1, 4096]'
  );
  expect(() => validateVideoDimensions(4096, 1)).not.toThrow();
});

it('keeps the float32 predecessor of a half pixel in the lower integer-centred cell', () => {
  const insideLowerCell = Math.fround(0.5 - 2 ** -25);
  expect(insideLowerCell).toBeLessThan(0.5);
  // Round-to-nearest-even in the old f32 expression promotes this exact
  // predecessor to 1.0. The closed-form integer-centre partition does not.
  expect(Math.floor(Math.fround(insideLowerCell + 0.5))).toBe(1);
  for (const column of [0, 17, 158]) {
    expect(Math.floor(column + insideLowerCell + 0.5)).toBe(column);
    expect(Math.floor(column + 0.5 + 0.5)).toBe(column + 1);
  }
});

it('independently locates the Jade disocclusion and the last-column float32 rounding trap', () => {
  const reference = getReplayCamera(6);
  const current = getReplayCamera(7);
  const hit = referenceReplayPixel(current, 115, 64);
  expect(hit.label).toBe(1);
  const world = referenceReplayPointToWorld(current, [
    0.355 * hit.depth,
    0.165 * hit.depth,
    hit.depth
  ]);
  const [x, y, z] = world.map((value, axis) => value - reference.position[axis]);
  const referenceDepth = x * Math.sin(reference.yaw) + z * Math.cos(reference.yaw);
  const column = Math.floor(
    80 + (100 * (x * Math.cos(reference.yaw) - z * Math.sin(reference.yaw))) / referenceDepth
  );
  const row = Math.floor(48 + (100 * y) / referenceDepth);
  expect([column, row]).toEqual([116, 64]);
  expect(referenceReplayPixel(reference, column, row).label).toBe(GPU_BACKGROUND_LABEL);

  const jade = (ordinal: number) => {
    const camera = getReplayCamera(ordinal);
    return Array.from({length: 160 * 96}, (_, pixel) => pixel).filter(
      pixel => referenceReplayPixel(camera, pixel % 160, Math.floor(pixel / 160)).label === 1
    );
  };
  expect(jade(306)).toEqual([]);
  expect(jade(307)).toEqual(Array.from({length: 60}, (_, row) => (row + 36) * 160 + 159));
  const below = Math.fround(0.5 - 2 ** -25);
  expect(159 + below).toBeLessThan(159.5);
  expect(Math.fround(159 + below)).toBe(159.5);
});

it('publishes the committed propagated box with its own validity and age', () => {
  const device = createNullWebGPUDevice();
  const buffers = new WalkaroundBuffers(device);
  try {
    const columns = allocateWalkaround(buffers);
    const graph = new WalkaroundGraph(device);
    const addPass = vi.spyOn(graph, 'addComputePass');
    const extents = addReplayImageExtents(graph, buffers, columns);
    addWalkaroundImageBoxes(graph, columns, extents, ['frame'], 'frame[8] != 0.0');
    const [kernel] = getGPUCommandNodeKernelSources(
      addPass.mock.calls
        .map(([pass]) => pass)
        .filter(pass => pass.id === 'publish-instance-extents')
    );
    const memory = {
      frame: new Float32Array(11),
      // An asymmetric reference rectangle translated left by 0.75 px and down by 0.25 px.
      warpedBoxes: Float32Array.of(3.75, 1.75, 7.75, 4.75, 0, 0, 0, 0, 0, 0, 0, 0),
      warpedBoxAge: Uint32Array.of(1, 1, 1),
      warpedBoxValidity: Uint32Array.of(1, 0, 0),
      imageExtents: Uint32Array.of(5, 2, 9, 4, 159, 36, 159, 95, 160, 96, 0, 0),
      boxes: new Float32Array(12),
      boxAge: new Uint32Array(3),
      boxValidity: new Uint32Array(3)
    };
    const storage: Record<string, Float32Array | Uint32Array> = memory;
    const bindings: Record<number, Float32Array | Uint32Array> = {};
    for (const binding of new WgslReflect(kernel.source).storage) {
      bindings[binding.binding] = storage[binding.name];
    }
    // The CPU interpreter does not recognize the WGSL phony assignment.
    const executable = new WgslExec(
      new WgslParser().parse(kernel.source.replace(/^\s*_ = [^;]+;/gm, ''))
    );
    const publish = () =>
      executable.dispatchWorkgroups('main', 1, {0: bindings}, {constants: kernel.constants});
    publish();
    expect.soft([...memory.boxes]).toEqual([3.75, 1.75, 7.75, 4.75, 0, 0, 0, 0, 0, 0, 0, 0]);
    expect([...memory.boxValidity]).toEqual([1, 0, 0]);
    expect([...memory.boxAge]).toEqual([1, 1, 1]);
    memory.frame[8] = 1;
    publish();
    expect([...memory.boxes]).toEqual([4.5, 1.5, 9.5, 4.5, 158.5, 35.5, 159.5, 95.5, 0, 0, 0, 0]);
    expect([...memory.boxValidity]).toEqual([1, 1, 0]);
    expect([...memory.boxAge]).toEqual([0, 0, 0]);
  } finally {
    buffers.destroy();
    device.destroy();
  }
});
