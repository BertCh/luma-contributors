// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture, type Device} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  CameraRigFrameSynchronizer,
  GPUCameraRigFrames,
  getGPUCameraRigFrameStampValues,
  getGPUCameraRigFramesParameterValues,
  replayCameraRigFrames,
  type GPUCameraRigFrame,
  type GPUCameraRigFramesProps
} from '../../../src/raster-analysis/camera-rig-frames/index';
import {
  getGPUVideoFrameTensorIntrinsics,
  mapGPUVideoFrameTensorPixelToSource,
  VideoFrameReplaySource
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {alignCameraRigOnCPU, makeRigCamera} from './camera-rig-frames-reference';

it('applies signed offsets, keeps distinct drop and skew statuses, and resets deterministic replay', () => {
  const cameras = [
    makeRigCamera('front', 3),
    makeRigCamera('side', -7),
    makeRigCamera('offline', 5)
  ];
  const sync = new CameraRigFrameSynchronizer({cameras, toleranceMicroseconds: 3});
  const front = new VideoFrameReplaySource([
    {source: 'front zero', timestampMicroseconds: -3},
    {source: 'front twenty', timestampMicroseconds: 17}
  ]);
  const side = new VideoFrameReplaySource([
    {source: 'side zero', timestampMicroseconds: 7},
    {source: 'side forty', timestampMicroseconds: 47}
  ]);
  const windows = new Map<string, readonly GPUCameraRigFrame<string>[]>([
    ['front', front.frames],
    ['side', side.frames]
  ]);
  const ticks = [-2, 0, 3, 20, 40];
  const replay = [...replayCameraRigFrames(sync, windows, ticks)];
  expect(replay.map(set => set.cameras.map(camera => camera.status))).toEqual([
    ['fresh', 'fresh', 'dropped'],
    ['stale', 'stale', 'dropped'],
    ['stale', 'stale', 'dropped'],
    ['fresh', 'out-of-tolerance', 'dropped'],
    ['out-of-tolerance', 'fresh', 'dropped']
  ]);
  expect(replay[0].cameras[0]).toMatchObject({
    rigTimestampMicroseconds: 0n,
    skewMicroseconds: 2n,
    ageMicroseconds: 0n
  });
  expect(replay[2].cameras[1]).toMatchObject({
    rigTimestampMicroseconds: 0n,
    skewMicroseconds: -3n,
    ageMicroseconds: 3n
  });
  expect(replay[3].cameras[1]).toMatchObject({
    nearestFrameIndex: 0,
    skewMicroseconds: -20n,
    ageMicroseconds: 20n
  });
  expect([...getGPUCameraRigFramesParameterValues(replay[2])]).toEqual([0, 0, 0]);
  expect([...getGPUCameraRigFramesParameterValues(replay[2], {reuseStale: true})]).toEqual([
    1, 1, 0
  ]);
  expect([...getGPUCameraRigFramesParameterValues(replay[3])]).toEqual([1, 0, 0]);
  expect([...getGPUCameraRigFramesParameterValues(replay[3], {reuseStale: true})]).toEqual([
    1, 0, 0
  ]);
  expect([...replayCameraRigFrames(sync, windows, ticks)]).toEqual(replay);
  let previous: (typeof replay)[number] | undefined;
  for (const [index, tick] of ticks.entries()) {
    previous = alignCameraRigOnCPU(cameras, tick, 3, windows, previous);
    expect(replay[index]).toEqual(previous);
  }
});

it('packs original capture stamps, keeps stale identity, and marks missing selections', () => {
  const cameras = [makeRigCamera('front', 12), makeRigCamera('side'), makeRigCamera('offline')];
  const sync = new CameraRigFrameSynchronizer({cameras, toleranceMicroseconds: 2});
  const windows = new Map<string, readonly GPUCameraRigFrame<string>[]>([
    ['front', [{frameIndex: 2 ** 32 + 7, timestampMicroseconds: -4, source: 'capture'}]],
    ['side', [{frameIndex: 2, timestampMicroseconds: 200, source: 'outside'}]]
  ]);
  const first = sync.synchronize(8, windows);
  const stale = sync.synchronize(9, windows, first);
  expect(stale.referenceTimestampMicroseconds).toBe(9);
  expect(stale.cameras[0]).toMatchObject({status: 'stale', rigTimestampMicroseconds: 8n});
  const expected = [
    7, 1, 0xfffffffc, 0xffffffff, 0xffffffff, 0xffffffff, 0, 0, 0xffffffff, 0xffffffff, 0, 0
  ];
  expect([...getGPUCameraRigFrameStampValues(first)]).toEqual(expected);
  expect([...getGPUCameraRigFrameStampValues(stale)]).toEqual(expected);
});

it('selects adjacent bigint microseconds exactly and publishes the original stamp words', () => {
  const sourceTime = (1n << 53n) + 1n;
  const reference = sourceTime + 2n;
  const sync = new CameraRigFrameSynchronizer({
    cameras: [makeRigCamera('front', 2)],
    toleranceMicroseconds: 1
  });
  const replaySource = new VideoFrameReplaySource([
    {source: 'earlier', timestampMicroseconds: sourceTime - 1n},
    {source: 'exact', timestampMicroseconds: sourceTime}
  ]);
  const [first, stale] = [
    ...replayCameraRigFrames(sync, new Map([['front', replaySource.frames]]), [
      reference,
      reference + 1n
    ])
  ];
  expect(first.referenceTimestampMicroseconds).toBe(reference);
  expect(first.cameras[0]).toMatchObject({
    status: 'fresh',
    rigTimestampMicroseconds: reference,
    frame: {frameIndex: 1, timestampMicroseconds: sourceTime}
  });
  expect(stale.cameras[0]).toMatchObject({status: 'stale', ageMicroseconds: 1n});
  expect([...getGPUCameraRigFrameStampValues(stale)]).toEqual([1, 0, 1, 0x00200000]);
  expect([...getGPUCameraRigFramesParameterValues(stale)]).toEqual([0]);
});

it('rejects live stamps that cannot be packed and unsafe numeric reference timestamps', () => {
  const sync = new CameraRigFrameSynchronizer({
    cameras: [makeRigCamera('front')],
    toleranceMicroseconds: 0
  });
  const window = (frameIndex: number, timestampMicroseconds: number | bigint) =>
    new Map([['front', [{frameIndex, timestampMicroseconds, source: 'capture'}]]]);
  expect.soft(() => sync.synchronize(0, window(-1, 0))).toThrow(/camera-rig-frames.*frameIndex/);
  expect
    .soft(() => sync.synchronize(2n ** 63n, window(0, 2n ** 63n)))
    .toThrow(/camera-rig-frames.*timestampMicroseconds/);
  expect
    .soft(() => sync.synchronize(2 ** 53, window(0, 2n ** 53n)))
    .toThrow(/camera-rig-frames.*referenceTimestampMicroseconds/);
  const exact = sync.synchronize(2n ** 53n, window(0, 2n ** 53n));
  expect([...getGPUCameraRigFramesParameterValues(exact)]).toEqual([1]);
  expect([...getGPUCameraRigFrameStampValues(exact)]).toEqual([0, 0, 0, 0x00200000]);
});

it('treats numeric and bigint spellings of the same safe capture timestamp as stale', () => {
  const sync = new CameraRigFrameSynchronizer({
    cameras: [makeRigCamera('front')],
    toleranceMicroseconds: 1
  });
  const first = sync.synchronize(
    4,
    new Map([['front', [{frameIndex: 9, timestampMicroseconds: 4, source: 'same'}]]])
  );
  const next = sync.synchronize(
    5n,
    new Map([['front', [{frameIndex: 9, timestampMicroseconds: 4n, source: 'same'}]]]),
    first
  );
  expect(next.cameras[0]).toMatchObject({status: 'stale', ageMicroseconds: 1n});
});

it('uses duplicate timestamps, ties, future frames and exact microseconds at safe integer limits', () => {
  const timestampLimit = Number.MAX_SAFE_INTEGER;
  const cameras = [makeRigCamera('left'), makeRigCamera('right', timestampLimit)];
  const sync = new CameraRigFrameSynchronizer({cameras, toleranceMicroseconds: 5});
  const windows = new Map<string, readonly GPUCameraRigFrame<string>[]>([
    [
      'left',
      new VideoFrameReplaySource([
        {source: 'first duplicate', timestampMicroseconds: 5},
        {source: 'second duplicate', timestampMicroseconds: 5},
        {source: 'later', timestampMicroseconds: 15}
      ]).frames
    ],
    ['right', [{source: 'near limit', timestampMicroseconds: 4, frameIndex: 80}]]
  ]);
  expect(sync.synchronize(10, windows).cameras[0]).toMatchObject({
    status: 'fresh',
    frame: {frameIndex: 0}
  });
  expect(sync.synchronize(11, windows).cameras[0]).toMatchObject({
    status: 'fresh',
    frame: {frameIndex: 2}
  });
  expect(sync.synchronize(timestampLimit - 1, windows).cameras[1]).toMatchObject({
    status: 'fresh',
    skewMicroseconds: 5n,
    rigTimestampMicroseconds: BigInt(timestampLimit) + 4n
  });
  expect(sync.synchronize(timestampLimit - 2, windows).cameras[1]).toMatchObject({
    status: 'out-of-tolerance',
    skewMicroseconds: 6n
  });
  expect(sync.synchronize(-timestampLimit, windows)).toEqual(
    alignCameraRigOnCPU(cameras, -timestampLimit, 5, windows)
  );
  const exact = new CameraRigFrameSynchronizer({
    cameras: cameras.slice(0, 1),
    toleranceMicroseconds: 0
  });
  expect(exact.synchronize(5, windows).cameras[0].status).toBe('fresh');
  expect(exact.synchronize(6, windows).cameras[0].status).toBe('out-of-tolerance');
});

it('rejects malformed rig descriptions with named bounds', () => {
  const camera = makeRigCamera('front');
  const malformedCameras = [
    [{id: ' '}, /cameras\[0\]\.id must be a unique nonempty string/],
    [{pixelOrigin: 'edge'}, /cameras\[0\]\.pixelOrigin must be integer-centres/],
    [{intrinsics: [1]}, /cameras\[0\]\.intrinsics must have 4 pinhole values or 9 matrix values/],
    [{intrinsics: [Infinity, 0, 0, 0, 1, 0, 0, 0, 1]}, /intrinsics\.fx must be a finite number/],
    [{intrinsics: [0, 0, 0, 0, 1, 0, 0, 0, 1]}, /intrinsics\.fx must be a finite number/],
    [{intrinsics: [2, 2 ** -130, 0, 0]}, /intrinsics\.fy must be a finite number/],
    [
      {intrinsics: [2, 10, 0.5, 0, 3, 0.5, 0, 0, 1]},
      /intrinsics matrix must have zero-skew.*rectify skewed pixels first/
    ],
    [{cameraToRig: [1]}, /cameraToRig must have 12 rows/],
    [
      {cameraToRig: [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]},
      /cameraToRig rotation must have determinant \+1 and orthonormal rows and columns/
    ],
    [
      {cameraToRig: [1, 0.1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]},
      /cameraToRig rotation must have determinant \+1 and orthonormal rows and columns/
    ],
    [{distortion: null}, /distortion must contain Brown-Conrady coefficients/],
    [{distortion: {radial: [1, 2]}}, /distortion\.radial must have 3 rows/],
    [{distortion: {tangential: [0, NaN]}}, /distortion\[3\] must be a finite number/],
    [{nominalRateHz: 0}, /nominalRateHz must be a finite number in/],
    [{timestampOffsetMicroseconds: 0.5}, /timestampOffsetMicroseconds must be an integer in/]
  ] as const;
  for (const [patch, message] of malformedCameras) {
    const make = () =>
      new CameraRigFrameSynchronizer({
        id: 'rig-calibration',
        cameras: [{...camera, ...patch} as typeof camera],
        toleranceMicroseconds: 0
      });
    expect(make).toThrow(new RegExp(`^rig-calibration .*${message.source}`));
  }
  for (const cameras of [[], Array.from({length: 17}, () => camera)]) {
    expect(() => new CameraRigFrameSynchronizer({cameras, toleranceMicroseconds: 0})).toThrow(
      /^camera-rig-frames cameras\.length must be an integer in \[1, 16\]/
    );
  }
  expect(
    () => new CameraRigFrameSynchronizer({cameras: [camera, camera], toleranceMicroseconds: 0})
  ).toThrow(/^camera-rig-frames cameras\[1\]\.id must be a unique/);
  expect(
    () => new CameraRigFrameSynchronizer({cameras: [camera], toleranceMicroseconds: -1})
  ).toThrow(/^camera-rig-frames toleranceMicroseconds must be an integer in/);
});

it('exposes separate pinhole and distortion records and guards pinhole-only handoff', () => {
  const camera = makeRigCamera('front');
  const coefficients = [0.25, -0.125, 0.0625, -0.03125, 0.015625];
  const sync = new CameraRigFrameSynchronizer({
    cameras: [
      {...camera, distortion: new Float32Array(coefficients)},
      {
        ...camera,
        id: 'rectified',
        intrinsics: [2, 0, 0.5, 0, 3, 0.5, 0, 0, 1],
        distortion: undefined
      },
      {
        ...camera,
        id: 'legacy',
        distortion: {radial: [0.25, -0.125, 0.015625], tangential: [0.0625, -0.03125]}
      }
    ],
    toleranceMicroseconds: 0
  });
  expect(sync.cameras[0].intrinsics).toEqual([2, 3, 0.5, 0.5]);
  expect(sync.cameras[0].pixelOrigin).toBe('integer-centres');
  expect(sync.cameras[0].distortion).toEqual(coefficients);
  expect(sync.cameras[2].distortion).toEqual(coefficients);
  expect(sync.cameras[1].distortion).toEqual([0, 0, 0, 0, 0]);
  expect(sync.getPinholeIntrinsics(1)).toEqual([2, 3, 0.5, 0.5]);
  expect(() => sync.getPinholeIntrinsics(0)).toThrow(
    /^camera-rig-frames cameras\[0\]\.distortion must be zero.*rectified pixels and intrinsics/
  );
  expect(() => sync.getPinholeIntrinsics(3)).toThrow(
    /^camera-rig-frames cameraIndex must be an integer in \[0, 2\]/
  );
});

it('accepts pose drift within the shared float32 rigidity tolerance', () => {
  const camera = {
    ...makeRigCamera('front'),
    cameraToRig: [1.0004, 0, 0, 1.25, 0, 1, 0, -2, 0, 0, 1, 3]
  };
  const rig = new CameraRigFrameSynchronizer({cameras: [camera], toleranceMicroseconds: 0});
  expect(rig.cameras[0].cameraToRig).toEqual(camera.cameraToRig.map(Math.fround));
});

function createGraphFixture() {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {
    maxBindingsPerBindGroup: 16,
    maxBindGroups: 4,
    minStorageBufferOffsetAlignment: 256
  });
  const graph = new GPUCommandGraph(device);
  let resourceCount = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `port-${resourceCount++}`, format, length);
  function texture(
    width: number,
    format: 'rgba8unorm' | 'rgba8unorm-srgb' = 'rgba8unorm',
    usage = Texture.SAMPLE,
    samples = 1
  ) {
    const handle = graph.importTexture({
      id: `image-${resourceCount++}`,
      format,
      width,
      height: 1,
      usage,
      samples
    });
    return {kind: 'texture', view: graph.createTextureView(handle)} as const;
  }
  const cameras = [makeRigCamera('front', 3), makeRigCamera('side', -7)];
  const sources = [texture(2), texture(1)];
  const model = {tensorSize: [1, 1] as [number, number], layout: 'NHWC', dtype: 'float16'} as const;
  const props: GPUCameraRigFramesProps = {
    id: 'rig-fixture',
    device,
    cameras,
    sources,
    model,
    toleranceMicroseconds: 3,
    parameters: view('uint32', 2),
    output: {
      tensor: view('uint32', 3),
      validity: view('uint32', 2),
      cameraValidity: view('uint32', 2),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, props, view, texture, cameras, sources, model};
}

it('refuses incompatible graph resources, model shapes, and writable status destinations', () => {
  const {props, graph, view, texture} = createGraphFixture();
  const foreign = new GPUCommandGraph(graph.device);
  const external = foreign.importExternalTexture({id: 'foreign', width: 1, height: 1});
  const ordinaryTexture = texture(1).view.texture;
  const invalid = [
    [{device: {type: 'webgl'} as Device}, /device must be WebGPU/],
    [{sources: null}, /sources must be an array in camera order/],
    [{sources: []}, /sources must have 2 rows/],
    [
      {sources: [{kind: 'unknown'}, props.sources[1]]},
      /sources\[0\]\.kind must be texture or external/
    ],
    [
      {sources: [{kind: 'texture'}, props.sources[1]]},
      /sources\[0\]\.view must be a texture view in the caller graph/
    ],
    [
      {sources: [{kind: 'external', texture: external}, props.sources[1]]},
      /sources\[0\]\.texture must be an external texture in the caller graph/
    ],
    [
      {sources: [{kind: 'external', texture: ordinaryTexture}, props.sources[1]]},
      /sources\[0\]\.texture must be an external texture in the caller graph/
    ],
    [
      {
        sources: [
          texture(2, 'rgba8unorm', Texture.SAMPLE | Texture.RENDER_ATTACHMENT, 4),
          props.sources[1]
        ]
      },
      /sources\[0\]\.view must be 2D and single sampled/
    ],
    [
      {sources: [texture(2, 'rgba8unorm-srgb'), props.sources[1]]},
      /sources\[0\]\.view\.format must be rgba8unorm or bgra8unorm/
    ],
    [
      {sources: [texture(2, 'rgba8unorm', Texture.COPY_DST), props.sources[1]]},
      /sources\[0\]\.view texture usage must include Texture\.SAMPLE/
    ],
    [{model: undefined}, /model must supply video tensor settings/],
    [{model: {...props.model, tensorSize: [1]}}, /model\.tensorSize must be \[width, height\]/],
    [{model: {...props.model, mean: [0, 0]}}, /model\.mean must have three RGB values/],
    [
      {model: {...props.model, standardDeviation: [1, 1]}},
      /model\.standardDeviation must have three RGB values/
    ],
    [
      {model: {...props.model, sourceCrop: null}},
      /model\.sourceCrop must contain left, top, width and height/
    ],
    [
      {model: {...props.model, tensorSize: [0, 1]}},
      /model for sources\[0\] tensorSize\.width must be an integer in/
    ],
    [{model: {dtype: 'float16'}}, /model\.tensorSize must resolve to the same width and height/],
    [
      {model: {...props.model, standardDeviation: [1, 0, 1]}},
      /model standardDeviation\[1\] must be a finite number/
    ],
    [{parameters: view('uint32', 1)}, /parameters must have 2 rows/],
    [
      {normalizationParameters: view('uint32', 7)},
      /normalizationParameters must be packed, uint32-aligned float32/
    ],
    [{normalizationParameters: view('float32', 6)}, /normalizationParameters must have 7 rows/],
    [
      {normalizationParameters: createTransientView(foreign, 'norm', 'float32', 7)},
      /views must belong to the target graph/
    ],
    [{output: undefined}, /output must supply the batch tensor/],
    [{output: {...props.output, status: undefined}}, /output\.status must supply complete/],
    [
      {output: {...props.output, tensor: view('float32', 3)}},
      /output\.tensor must be packed, uint32-aligned uint32/
    ],
    [{output: {...props.output, tensor: view('uint32', 4)}}, /output\.tensor must have 3 rows/],
    [{output: {...props.output, validity: view('uint32', 1)}}, /output\.validity must have 2 rows/],
    [
      {output: {...props.output, cameraValidity: view('uint32', 1)}},
      /output\.cameraValidity must have 2 rows/
    ],
    [
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      /output\.status\.complete must have 1 rows/
    ],
    [
      {output: {...props.output, status: {...props.output.status, overflow: view('uint32', 1)}}},
      /output\.status\.overflow/
    ],
    [
      {output: {...props.output, cameraValidity: props.parameters}},
      /outputs must not share buffers with inputs: output\.cameraValidity conflicts with parameters/
    ]
  ] as const;
  for (const [patch, message] of invalid) {
    expect(() => new GPUCameraRigFrames({...props, ...patch} as GPUCameraRigFramesProps)).toThrow(
      new RegExp(`^rig-fixture ${message.source}`)
    );
  }
  expect(() => new GPUCameraRigFrames(props).getCommandNodes(foreign)).toThrow(
    /^rig-fixture graph must match the graph/
  );
});

it('uses the video adapter to express source pinhole calibration on the letterboxed grid', () => {
  const {props, view} = createGraphFixture();
  const rig = new GPUCameraRigFrames({
    ...props,
    cameras: props.cameras.map(camera => ({...camera, distortion: undefined})),
    model: {...props.model, tensorSize: [4, 4], resizeMode: 'letterbox'},
    output: {...props.output, tensor: view('uint32', 48), validity: view('uint32', 32)}
  });
  const pinhole = rig.getPinholeIntrinsics(0);
  const [fx, fy, cx, cy] = pinhole;
  const {cropTransform} = rig.cameraPlans[0];
  const tensorIntrinsics = getGPUVideoFrameTensorIntrinsics(cropTransform, {fx, fy, cx, cy});
  expect(tensorIntrinsics).toEqual({fx: 4, fy: 6, cx: 1.5, cy: 2.5});
  expect(getGPUVideoFrameTensorIntrinsics(cropTransform, pinhole)).toEqual(tensorIntrinsics);
  expect(
    mapGPUVideoFrameTensorPixelToSource(cropTransform, [tensorIntrinsics.cx, tensorIntrinsics.cy])
  ).toEqual([cx, cy]);
});

it('snapshots calibration, sources and shape and declares an aligned, bounded packing pass', () => {
  const {graph, props, cameras, sources, model, view} = createGraphFixture();
  Object.defineProperty(cameras, Symbol.iterator, {
    value: function* () {
      yield cameras[0];
    }
  });
  Object.defineProperty(sources, Symbol.iterator, {
    value: function* () {
      yield sources[0];
    }
  });
  const extrinsic = cameras[1].cameraToRig;
  Object.defineProperty(extrinsic, Symbol.iterator, {
    value: function* () {
      for (let index = 0; index < 11; index++) yield extrinsic[index];
    }
  });
  const rig = new GPUCameraRigFrames(props);
  const originalOutput = props.output.tensor;
  cameras[0].intrinsics[0] = 100;
  cameras[0].cameraToRig[3] = 200;
  cameras[0].distortion.radial[0] = -1;
  cameras[0].timestampOffsetMicroseconds = 400;
  sources.reverse();
  model.tensorSize[0] = 5;
  props.output.tensor = view('uint32', 9);
  expect(rig.cameras[0].intrinsics[0]).toBe(2);
  expect(rig.cameras[0].cameraToRig[3]).toBe(1.5);
  expect(rig.cameras[0].distortion[0]).toBe(Math.fround(0.02));
  expect(rig.cameras[0].timestampOffsetMicroseconds).toBe(3);
  expect(rig.cameras.map(camera => camera.id)).toEqual(['front', 'side']);
  expect(rig.cameras[1].cameraToRig[11]).toBe(3);
  expect(rig.cameraPlans.map(plan => plan.sourceSize[0])).toEqual([2, 1]);
  expect(rig.inputShape).toEqual([2, 1, 1, 3]);
  recordWGSLKernelNodes(graph);
  const nodes = rig.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(rig.estimatedCommandNodeCount);
  expect(rig.estimatedCommandNodeCount).toBe(15);
  expect(nodes).toHaveLength(15);
  const publish = getWGSLKernelNodeRecord(graph, nodes[nodes.length - 1].id);
  expect(publish?.invocationCount).toBe(3);
  expect(publish?.bindings.find(binding => binding.name === 'tensorValues')?.view).toBe(
    originalOutput
  );
  expect(publish?.declarations).toContain('const TENSOR_STRIDE = 64u');
  expect(publish?.declarations).toContain('frameMask[frameMaskOffset + cameraIndex] == 1u');
  expect(publish?.declarations).toContain('localValue / 2u');
  expect(publish?.body).toContain('readTensorHalf(2u * index + 1u)');
});

it('validates the indexed transform even when its iterator supplies a missing translation', () => {
  const camera = makeRigCamera('front');
  const transform = Object.assign({}, camera.cameraToRig.slice(0, 11), {
    length: 12,
    [Symbol.iterator]: () => camera.cameraToRig[Symbol.iterator]()
  });
  expect(
    () =>
      new CameraRigFrameSynchronizer({
        cameras: [{...camera, cameraToRig: transform}],
        toleranceMicroseconds: 3
      })
  ).toThrow(/^camera-rig-frames cameras\[0\]\.cameraToRig\[11\] must be a finite number/);
});

it('counts the external render pass and omits each mapper’s default normalization upload', () => {
  const {graph, props, view} = createGraphFixture();
  const external = graph.importExternalTexture({id: 'external', width: 1, height: 1});
  const rig = new GPUCameraRigFrames({
    ...props,
    sources: [props.sources[0], {kind: 'external', texture: external}],
    normalizationParameters: view('float32', 7)
  });
  expect(rig.estimatedCommandNodeCount).toBe(14);
  expect(rig.getCommandNodes(graph)).toHaveLength(rig.estimatedCommandNodeCount);
});

it('requires paired four-word stamp ports and declares their copy after publication', () => {
  const {graph, props, view} = createGraphFixture();
  const frameStamps = createTransientView(
    graph,
    'stamps-input',
    'uint32',
    8,
    Buffer.STORAGE | Buffer.COPY_SRC
  );
  const published = createTransientView(
    graph,
    'stamps-output',
    'uint32',
    8,
    Buffer.STORAGE | Buffer.COPY_DST
  );
  const output = {...props.output, frameStamps: published};
  expect(() => new GPUCameraRigFrames({...props, frameStamps})).toThrow(
    /^rig-fixture frameStamps and output.frameStamps must be supplied together/
  );
  expect(() => new GPUCameraRigFrames({...props, output})).toThrow(
    /^rig-fixture frameStamps and output.frameStamps must be supplied together/
  );
  expect(() => new GPUCameraRigFrames({...props, frameStamps: view('uint32', 7), output})).toThrow(
    /^rig-fixture frameStamps must have 8 rows/
  );
  expect(() => new GPUCameraRigFrames({...props, frameStamps: view('uint32', 8), output})).toThrow(
    /^rig-fixture frameStamps buffer usage must include Buffer.COPY_SRC/
  );
  expect(
    () =>
      new GPUCameraRigFrames({
        ...props,
        frameStamps,
        output: {...output, frameStamps: view('uint32', 8)}
      })
  ).toThrow(/^rig-fixture output.frameStamps buffer usage must include Buffer.COPY_DST/);
  const rig = new GPUCameraRigFrames({...props, frameStamps, output});
  const nodes = rig.getCommandNodes(graph);
  expect(nodes).toHaveLength(rig.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(16);
  expect(nodes[nodes.length - 1]).toMatchObject({type: 'copy', dependsOn: ['rig-fixture-publish']});
});

it('refuses an oversized later mapper before declaring any caller graph scratch', () => {
  const {graph, props, view} = createGraphFixture();
  Object.assign(graph.device.limits, {maxTextureDimension2D: 4096});
  const sources = [1, 4096].map((height, cameraIndex) => ({
    kind: 'texture' as const,
    view: graph.createTextureView(
      graph.importTexture({
        id: `wide-${cameraIndex}`,
        width: 4096,
        height,
        format: 'rgba8unorm',
        usage: Texture.SAMPLE
      })
    )
  }));
  const output = {...props.output, tensor: view('float32', 24576), validity: view('uint32', 8192)};
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  try {
    expect(() =>
      new GPUCameraRigFrames({
        ...props,
        sources,
        output,
        model: {tensorSize: [4096, 1]}
      }).getCommandNodes(graph)
    ).toThrow(
      /^rig-fixture-internal-camera-1 horizontal resize needs 201326592 bytes in one binding \(limit 134217728\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

it('matches exhaustive timing, availability and stamp oracles across seeded live windows', () => {
  const random = createSeededRandom(0x2315cafe);
  for (let scene = 0; scene < 24; scene++) {
    const cameraCount = [1, 2, 3, 16][scene % 4];
    const tolerance = Math.floor(12 * random());
    const cameras = Array.from({length: cameraCount}, (_, camera) =>
      makeRigCamera(`camera-${camera}`, Math.floor(13 * random()) - 6)
    );
    const sync = new CameraRigFrameSynchronizer({cameras, toleranceMicroseconds: tolerance});
    const windows = new Map(
      cameras.map((camera, cameraIndex) => {
        let timestamp = -20 + cameraIndex;
        const exposed = Array.from({length: Math.floor(12 * random())}, (_, frame) => {
          timestamp += Math.floor(8 * random());
          return {source: frame, frameIndex: 2 ** 32 + frame, timestampMicroseconds: timestamp};
        });
        return [camera.id, exposed] as const;
      })
    );
    const ticks = [-20, -20, -13, -2, 0, 9, 25, 100];
    const seen = [...replayCameraRigFrames(sync, windows, ticks)];
    expect([...replayCameraRigFrames(sync, windows, ticks)]).toEqual(seen);
    let previous: (typeof seen)[number] | undefined;
    for (const [index, tick] of ticks.entries()) {
      previous = alignCameraRigOnCPU(cameras, tick, tolerance, windows, previous);
      expect(seen[index]).toEqual(previous);
      for (const reuseStale of [false, true]) {
        expect([...getGPUCameraRigFramesParameterValues(seen[index], {reuseStale})]).toEqual(
          previous.cameras.map(camera =>
            Number(camera.status === 'fresh' || (reuseStale && camera.status === 'stale'))
          )
        );
      }
      const expected = new DataView(new ArrayBuffer(16 * cameraCount));
      for (const [cameraIndex, camera] of previous.cameras.entries()) {
        const start = 16 * cameraIndex;
        if ('frame' in camera) {
          expected.setBigUint64(start, BigInt(camera.frame.frameIndex), true);
          expected.setBigInt64(start + 8, BigInt(camera.frame.timestampMicroseconds), true);
        } else {
          expected.setBigUint64(start, 0xffffffffffffffffn, true);
        }
      }
      expect([...getGPUCameraRigFrameStampValues(seen[index])]).toEqual(
        Array.from({length: 4 * cameraCount}, (_, word) => expected.getUint32(word * 4, true))
      );
    }
  }
  expect(
    () =>
      new CameraRigFrameSynchronizer({
        id: 'live-rig',
        toleranceMicroseconds: 0,
        cameras: Array.from({length: 17}, (_, index) => makeRigCamera(`camera-${index}`))
      })
  ).toThrow(/^live-rig cameras\.length.*16/);
});
