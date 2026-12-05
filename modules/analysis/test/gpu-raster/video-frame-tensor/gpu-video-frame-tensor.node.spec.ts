// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUImageDenseFeatures,
  getImageDenseFeaturesWeightLayout,
  IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL
} from '../../../src/raster-analysis/image-dense-features/index';
import {
  packGPUFrameStamp,
  packGPUPinholeRecord,
  projectPinhole,
  unprojectPinhole
} from '../../../src/analysis-core/contracts/camera-geometry';
import {getPillowLanczos3Axis} from '../../../src/raster-analysis/video-frame-tensor/byte-image-resize';
import {getVideoFrameFilters} from '../../../src/raster-analysis/video-frame-tensor/video-frame-filters';
import {
  GPUVideoFrameTensor,
  VideoFrameReplaySource,
  getGPUVideoFrameStampWords,
  getGPUVideoFrameRGBBands,
  getGPUVideoFrameTensorIntrinsics,
  getGPUVideoFrameTensorParameterValues,
  getGPUVideoFrameTensorPlan,
  mapGPUVideoFrameTensorPixelToSource,
  VIDEO_FRAME_CROP_PIXEL_ORIGIN,
  type GPUVideoFrameTensorProps
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {prepareVideoFrameOnCPU, SAM_TIE_BYTES} from './video-frame-tensor-reference';

function createFixture() {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
  const graph = new GPUCommandGraph(device);
  let bufferIndex = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `port-${bufferIndex++}`, format, length);
  const texture = graph.importTexture({
    id: 'rgba',
    width: 3,
    height: 2,
    format: 'rgba8unorm',
    usage: Texture.SAMPLE
  });
  const props: GPUVideoFrameTensorProps = {
    id: 'video-fixture',
    device,
    source: {kind: 'texture', view: graph.createTextureView(texture)},
    tensorSize: [4, 2],
    output: {
      tensor: view('float32', 24),
      validity: view('uint32', 8),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, props, view};
}

it('plans each model family with checkpoint-specific shape, filter and channel statistics', () => {
  const source = [1280, 720] as const;
  const moge = getGPUVideoFrameTensorPlan(source, {preset: 'moge-2'});
  expect(moge.tensorSize).toEqual([1120, 630]);
  expect([moge.filter, moge.antialias]).toEqual(['bilinear', true]);
  const rawMoge = getGPUVideoFrameTensorPlan(source, {preset: 'moge-2-raw'});
  expect(rawMoge.inputShape).toEqual([1, 3, 576, 1024]);
  expect(rawMoge.cropTransform.tensorToSource).toEqual([1.25, 1.25, 0, 0]);
  expect([...getGPUVideoFrameTensorParameterValues({preset: 'moge-2-raw'})]).toEqual([
    0, 0, 0, 1, 1, 1, 0
  ]);
  expect(() =>
    getGPUVideoFrameTensorPlan(source, {
      preset: 'moge-2-raw',
      tensorSize: [1025, 576]
    })
  ).toThrow(/video-frame-tensor.*tensorSize.width.*1024/);
  const depth = getGPUVideoFrameTensorPlan(source, {preset: 'depth-anything-v2'});
  expect(depth.tensorSize).toEqual([924, 518]);
  expect([depth.filter, depth.antialias, depth.byteResize]).toEqual(['bicubic', false, false]);
  const sam = getGPUVideoFrameTensorPlan(source, {preset: 'sam'});
  expect(sam.cropTransform.tensorContent).toEqual({left: 0, top: 0, width: 1024, height: 576});
  expect([sam.filter, sam.byteResize]).toEqual(['bilinear', true]);
  expect(
    getGPUVideoFrameTensorPlan(source, {preset: 'sam-2'}).cropTransform.tensorContent.height
  ).toBe(1024);
  const efficienttam = getGPUVideoFrameTensorPlan(source, {preset: 'efficienttam'});
  expect(efficienttam.inputShape).toEqual([1, 3, 512, 512]);
  expect([efficienttam.filter, efficienttam.antialias]).toEqual(['bilinear', true]);
  const efficienttamLive = getGPUVideoFrameTensorPlan(source, {preset: 'efficienttam-live'});
  expect(efficienttamLive.inputShape).toEqual([1, 3, 512, 512]);
  expect([efficienttamLive.filter, efficienttamLive.antialias]).toEqual(['bilinear', false]);
  expect(getGPUVideoFrameTensorPlan(source, {preset: 'rf-detr'}).inputShape).toEqual([
    1, 3, 384, 384
  ]);
  const dino = getGPUVideoFrameTensorPlan(source, {preset: 'dinov2-classification'});
  expect(dino.resizedSize).toEqual([455, 256]);
  expect(dino.resizedOrigin).toEqual([116, 16]); // Torchvision rounds center-crop ties to even.
  const clip = getGPUVideoFrameTensorPlan(source, {preset: 'tinyclip'});
  expect(clip.resizedSize).toEqual([398, 224]);
  expect([clip.filter, clip.byteResize]).toEqual(['bicubic', true]);
  expect(getGPUVideoFrameTensorParameterValues({preset: 'tinyclip'})[0]).toBeCloseTo(0.48145466, 7);
  const smol = getGPUVideoFrameTensorPlan([1024, 512], {preset: 'smolvlm-single-view'});
  expect(smol.inputShape).toEqual([1, 3, 512, 512]);
  expect([smol.filter, smol.antialias, smol.byteResize]).toEqual(['lanczos3', true, true]);
  expect([...getGPUVideoFrameTensorParameterValues({preset: 'smolvlm-single-view'})]).toEqual([
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0
  ]);
});

it('maps crop, centered letterbox and half-pixel sample positions in top-left source coordinates', () => {
  const plan = getGPUVideoFrameTensorPlan([5, 4], {
    sourceCrop: {left: 1, top: 2, width: 4, height: 2},
    tensorSize: [4, 4],
    resizeMode: 'letterbox',
    layout: 'NHWC'
  });
  expect(plan.inputShape).toEqual([1, 4, 4, 3]);
  expect(plan.cropTransform.tensorContent).toEqual({left: 0, top: 1, width: 4, height: 2});
  expect(plan.cropTransform.tensorToSource).toEqual([1, 1, 1, 1]);

  const crop = getGPUVideoFrameTensorPlan([6, 2], {tensorSize: [2, 2], resizeMode: 'center-crop'});
  expect(crop.resizedOrigin).toEqual([2, 0]);
  expect(crop.cropTransform.tensorToSource).toEqual([1, 1, 2, 0]);
});

it('distinguishes bilinear, replicated OpenCV cubic and antialiased triangle on hand-derived inputs', () => {
  const step = Uint8Array.of(0, 35, 9, 0, 255, 85, 11, 255);
  const linear = prepareVideoFrameOnCPU({
    rgba: step,
    sourceSize: [2, 1],
    tensorSize: [4, 1],
    mean: [0.5, 0, 0],
    standardDeviation: [0.5, 1, 1]
  }).tensor;
  expect(linear.slice(0, 4)).toEqual([-1, -0.5, 0.5, 1]);
  expect(linear[5]).toBeCloseTo(47.5 / 255, 12);
  const cubic = prepareVideoFrameOnCPU({
    rgba: step,
    sourceSize: [2, 1],
    tensorSize: [4, 1],
    filter: 'bicubic'
  });
  expect(cubic.tensor.slice(0, 4)).toEqual([-27 / 256, 58 / 256, 198 / 256, 283 / 256]);
  const impulse = Uint8Array.of(0, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255);
  const [left, right] = prepareVideoFrameOnCPU({
    rgba: impulse,
    sourceSize: [4, 1],
    tensorSize: [2, 1],
    antialias: true
  }).tensor;
  expect(left).toBeCloseTo(3 / 7, 12);
  expect(right).toBeCloseTo(1 / 7, 12);
});

it('snapshots replay identity and preserves signed microseconds beyond a single word', () => {
  const original = [
    {source: Uint8Array.of(11), timestampMicroseconds: -2},
    {
      source: Uint8Array.of(12),
      timestampMicroseconds: 2 ** 32 + 17
    }
  ];
  const replay = new VideoFrameReplaySource(original);
  original[0].timestampMicroseconds = 99;
  const expected = [
    [0, -2],
    [1, 4294967313]
  ];
  expect([...replay].map(frame => [frame.frameIndex, frame.timestampMicroseconds])).toEqual(
    expected
  );
  expect([...replay].map(frame => [frame.frameIndex, frame.timestampMicroseconds])).toEqual(
    expected
  );
  expect(replay.getFrame(2)).toBeUndefined();
  expect(replay.getFrame(1)?.source).toBe(original[1].source);
  expect([
    ...getGPUVideoFrameStampWords({frameIndex: 2 ** 32 + 1, timestampMicroseconds: -2})
  ]).toEqual([1, 1, 0xfffffffe, 0xffffffff]);
  expect(
    () =>
      new VideoFrameReplaySource([
        {source: 1, timestampMicroseconds: 44},
        {source: 2, timestampMicroseconds: 43}
      ])
  ).toThrow(/video-frame-replay-source.*frames\[1\].timestampMicroseconds must be nondecreasing/);
  expect(() => new VideoFrameReplaySource([{source: 1, timestampMicroseconds: 0.5}])).toThrow(
    /video-frame-replay-source.*frames\[0\].timestampMicroseconds/
  );
  expect(() => getGPUVideoFrameStampWords({frameIndex: -1, timestampMicroseconds: 0})).toThrow(
    /getGPUVideoFrameStampWords.*frameIndex/
  );
  expect(() => getGPUVideoFrameStampWords({frameIndex: 0, timestampMicroseconds: 0.5})).toThrow(
    /getGPUVideoFrameStampWords.*timestampMicroseconds/
  );
});

it('rejects bad geometry, presets, filters and unsafe parameters before declaring nodes', () => {
  const {props} = createFixture();
  const invalid = [
    [{device: {type: 'webgl'} as Device}, 'device must be WebGPU'],
    [{source: undefined}, 'source.kind must be texture or external'],
    [{source: {kind: 'external'}}, 'source must supply a graph texture binding'],
    [{output: undefined}, 'output must supply tensor, validity and status.complete'],
    [{tensorSize: [0, 2]}, 'tensorSize.width'],
    [{tensorSize: [4, 8193]}, 'tensorSize.height'],
    [{sourceCrop: {left: 3, top: 0, width: 1, height: 1}}, 'sourceCrop.left'],
    [{sourceCrop: {left: 0, top: -1, width: 1, height: 1}}, 'sourceCrop.top'],
    [{sourceCrop: {left: 1, top: 0, width: 3, height: 1}}, 'sourceCrop.width'],
    [{sourceCrop: {left: 0, top: 1, width: 2, height: 2}}, 'sourceCrop.height'],
    [{preset: 'constructor'}, 'preset must name a supported'],
    [{preset: 'smolvlm'}, 'preset must name a supported'],
    [{preset: 'dinov2'}, 'preset must name a supported'],
    [{resizeMode: 'mirror'}, 'resizeMode must be'],
    [{filter: 'nearest'}, 'filter must be'],
    [{antialias: 1}, 'antialias must be a boolean'],
    [{layout: 'CHW'}, 'layout must be NCHW or NHWC'],
    [{dtype: 'uint8'}, 'dtype must be float32 or float16'],
    [{mean: [0, 0]}, 'mean must have three'],
    [{mean: [NaN, 0, 0]}, 'mean[0]'],
    [{standardDeviation: [1, 1]}, 'standardDeviation must have three'],
    [{standardDeviation: [1, 0, 1]}, 'standardDeviation[1]'],
    [{standardDeviation: [1, 2 ** -17, 1]}, 'standardDeviation[1]'],
    [{mean: [2 ** 127, 0, 0]}, 'mean[0]'],
    [{fillValue: Infinity}, 'fillValue must be a finite']
  ] as const;
  for (const [patch, message] of invalid) {
    expect(() => new GPUVideoFrameTensor({...props, ...patch} as GPUVideoFrameTensorProps)).toThrow(
      message
    );
    expect(() => new GPUVideoFrameTensor({...props, ...patch} as GPUVideoFrameTensorProps)).toThrow(
      /^video-fixture/
    );
  }
  expect(() => getGPUVideoFrameTensorPlan([65, 1], {tensorSize: [2, 1], antialias: true})).toThrow(
    /video-frame-tensor.*sourceCrop.width.*32/
  );
});

it('checks graph membership, texture access, exact packed ports and unsupported status', () => {
  const {graph, props, view} = createFixture();
  const otherGraph = new GPUCommandGraph(graph.device);
  const foreignTexture = otherGraph.importExternalTexture({id: 'other', width: 3, height: 2});
  expect(
    () => new GPUVideoFrameTensor({...props, source: {kind: 'external', texture: foreignTexture}})
  ).toThrow(/video-fixture.*source must belong to the output graph/);
  const wrongFormat = graph.importTexture({
    id: 'srgb',
    width: 3,
    height: 2,
    format: 'rgba8unorm-srgb',
    usage: Texture.SAMPLE
  });
  expect(
    () =>
      new GPUVideoFrameTensor({
        ...props,
        source: {kind: 'texture', view: graph.createTextureView(wrongFormat)}
      })
  ).toThrow(/video-fixture.*source.view.format must be rgba8unorm or bgra8unorm/);
  const withoutSampling = graph.importTexture({
    id: 'without-sampling',
    width: 3,
    height: 2,
    format: 'rgba8unorm',
    usage: Texture.COPY_DST
  });
  expect(
    () =>
      new GPUVideoFrameTensor({
        ...props,
        source: {kind: 'texture', view: graph.createTextureView(withoutSampling)}
      })
  ).toThrow(/video-fixture.*source.view texture usage must include Texture.SAMPLE/);

  const output = props.output;
  expect(
    () => new GPUVideoFrameTensor({...props, output: {...output, tensor: view('uint32', 24)}})
  ).toThrow(/video-fixture.*output.tensor.*float32/);
  expect(
    () => new GPUVideoFrameTensor({...props, output: {...output, validity: view('uint32', 7)}})
  ).toThrow(/video-fixture.*output.validity must have 8 rows/);
  expect(() => new GPUVideoFrameTensor({...props, parameters: view('float32', 6)})).toThrow(
    /video-fixture.*parameters must have 7 rows/
  );
  expect(() => new GPUVideoFrameTensor({...props, cropOrigin: view('uint32', 1)})).toThrow(
    /video-fixture.*cropOrigin must have 2 rows/
  );
  expect(() => new GPUVideoFrameTensor({...props, frameStamp: view('uint32', 4)})).toThrow(
    /video-fixture.*frameStamp and output.frameIdentity must be supplied together/
  );
  expect(
    () =>
      new GPUVideoFrameTensor({
        ...props,
        frameStamp: view('uint32', 3),
        output: {...output, frameIdentity: view('uint32', 20)}
      })
  ).toThrow(/video-fixture.*frameStamp must have 4 rows/);
  expect(
    () =>
      new GPUVideoFrameTensor({
        ...props,
        frameStamp: view('uint32', 4),
        output: {...output, frameIdentity: view('uint32', 19)}
      })
  ).toThrow(/video-fixture.*output.frameIdentity must have 20 rows/);
  const shared = view('uint32', 20);
  expect(
    () =>
      new GPUVideoFrameTensor({
        ...props,
        frameStamp: graph.createDataView(shared.buffer, {format: 'uint32', length: 4}),
        output: {...output, frameIdentity: shared}
      })
  ).toThrow(/video-fixture.*output.frameIdentity conflicts with frameStamp/);
  const statusWithOverflow = {complete: output.status.complete, overflow: view('uint32', 1)};
  expect(
    () => new GPUVideoFrameTensor({...props, output: {...output, status: statusWithOverflow}})
  ).toThrow(/video-fixture.*output.status.overflow/);
  expect(
    () =>
      new GPUVideoFrameTensor({
        ...props,
        output: {...output, status: {complete: view('uint32', 2)}}
      })
  ).toThrow(/video-fixture.*output.status.complete must have 1 rows/);
});

it('captures nested geometry and borrowed output identities, with bounded opaque texture WGSL', () => {
  const {graph, props} = createFixture();
  const renderPass = vi.spyOn(graph, 'addRenderPass');
  const computePass = vi.spyOn(graph, 'addComputePass');
  const copyPass = vi.spyOn(graph, 'addCopyPass');
  const texture = graph.importExternalTexture({id: 'live', width: 3, height: 2});
  const sourceCrop = {left: 1, top: 0, width: 2, height: 2};
  const contributor = new GPUVideoFrameTensor({
    ...props,
    source: {kind: 'external', texture},
    sourceCrop
  });
  sourceCrop.left = 0;
  expect(contributor.getFrameIdentity({frameIndex: 2, timestampMicroseconds: -5})).toEqual({
    frameIndex: 2,
    timestampMicroseconds: -5,
    sourceSize: [3, 2],
    tensorSize: [4, 2],
    cropTransform: {
      pixelOrigin: 'edge-origin',
      sourceCrop: {left: 1, top: 0, width: 2, height: 2},
      tensorContent: {left: 0, top: 0, width: 4, height: 2},
      tensorToSource: [0.5, 1, 1, 0]
    }
  });
  const originalTensor = props.output.tensor;
  props.output.tensor = props.output.validity;
  expect(() => graph.add(contributor)).not.toThrow();
  expect(renderPass).toHaveBeenCalledTimes(1);
  expect(
    renderPass.mock.calls.length + computePass.mock.calls.length + copyPass.mock.calls.length
  ).toBe(contributor.estimatedCommandNodeCount);
  expect(contributor.estimatedCommandNodeCount).toBe(7);
  const render = renderPass.mock.calls[0][0];
  expect(render.resources).toContainEqual({externalTexture: texture, usage: 'sampled'});
  const createPipeline = vi.spyOn(props.device, 'createRenderPipeline');
  const executable = render.compile({device: props.device});
  try {
    expect(createPipeline).toHaveBeenCalledTimes(1);
    const pipeline = createPipeline.mock.results.find(result => result.type === 'return')?.value;
    expect(new WgslReflect(pipeline?.vs?.source).entry.vertex.map(entry => entry.name)).toContain(
      pipeline?.props.vertexEntryPoint
    );
    expect(new WgslReflect(pipeline?.fs?.source).entry.fragment.map(entry => entry.name)).toContain(
      pipeline?.props.fragmentEntryPoint
    );
  } finally {
    executable.destroy?.();
  }
  const staging = render.attachments?.colorAttachments[0];
  expect(staging?.format).toBe('rgba16float');
  const [horizontal, vertical, publish] = computePass.mock.calls.map(([node]) => node);
  expect(horizontal.resources).toContainEqual({texture: staging, usage: 'sampled'});
  expect(horizontal.kernel?.source).toContain('origin + vec2u(sourceTap, row)');
  expect(vertical.resources).toContainEqual({buffer: originalTensor, usage: 'storage-read-write'});
  expect(publish.dependsOn).toEqual([vertical.id]);
  const shader = publish.kernel?.source ?? '';
  expect(shader).toContain('complete[completeOffset] = u32(cropValid');
  const magnitudeGuard = shader.indexOf('any(abs(center) > vec3f(65504.0))');
  expect(magnitudeGuard).toBeGreaterThanOrEqual(0);
  expect(shader.indexOf(' / divisor <=')).toBeGreaterThan(magnitudeGuard);
  expect(() => contributor.getFrameIdentity({frameIndex: -1, timestampMicroseconds: 0})).toThrow(
    /video-fixture.*frameIndex/
  );
  expect(() => contributor.getFrameIdentity({frameIndex: 0, timestampMicroseconds: 0.5})).toThrow(
    /video-fixture.*timestampMicroseconds/
  );
});

it('pins the SAM coefficient rounding case from Pillow byte output', () => {
  const plan = getGPUVideoFrameTensorPlan([2, 1], {preset: 'sam', tensorSize: [12, 6]});
  expect(plan.resizedSize).toEqual([12, 6]);
  expect([plan.filter, plan.antialias, plan.byteResize]).toEqual(['bilinear', true, true]);
  const [horizontal] = getVideoFrameFilters('pillow-tie', plan);
  expect(horizontal.words[3 * horizontal.stride + 3]).toBe(349525);
  const red = Array.from({length: 12}, (_, column) => {
    const start = column * horizontal.stride;
    const first = horizontal.words[start];
    const secondWeight =
      first === 1
        ? horizontal.words[start + 2]
        : horizontal.words[start + 1] === 2
          ? horizontal.words[start + 3]
          : 0;
    return (6 * secondWeight + 2 ** 21) >> 22;
  });
  expect(red).toEqual(SAM_TIE_BYTES);
});

it('maps a replay crop origin in host identity without changing crop extent', () => {
  const {props, view} = createFixture();
  const contributor = new GPUVideoFrameTensor({
    ...props,
    sourceCrop: {left: 0, top: 0, width: 2, height: 2},
    cropOrigin: view('uint32', 2)
  });
  const stamp = {frameIndex: 1, timestampMicroseconds: 1234};
  expect(contributor.getFrameIdentity(stamp, [0, 0]).cropTransform.tensorToSource).toEqual([
    0.5, 1, 0, 0
  ]);
  expect(contributor.getFrameIdentity(stamp, [1, 0]).cropTransform.tensorToSource).toEqual([
    0.5, 1, 1, 0
  ]);
  expect(() => contributor.getFrameIdentity(stamp)).toThrow(
    /video-fixture.*cropOrigin must be supplied/
  );
  expect(() => contributor.getFrameIdentity(stamp, [2, 0])).toThrow(
    /video-fixture.*cropOrigin.left/
  );
});

it('snapshots normalization accessors once before validating and packing their words', () => {
  let meanReads = 0;
  let deviationReads = 0;
  const mean = [0, 0.25, 0.5] as [number, number, number];
  const standardDeviation = [1, 1, 1] as [number, number, number];
  Object.defineProperty(mean, 0, {get: () => (++meanReads <= 2 ? 0 : NaN)});
  Object.defineProperty(standardDeviation, 0, {get: () => (++deviationReads <= 2 ? 1 : 0)});
  const values = getGPUVideoFrameTensorParameterValues({mean, standardDeviation});
  expect([...values]).toEqual([0, 0.25, 0.5, 1, 1, 1, 0]);
  expect([meanReads, deviationReads]).toEqual([1, 1]);
});

it('constructs full-frame patch-aligned raw RGB for the actual DINOv2 dense feature consumer', () => {
  const {graph, props, view} = createFixture();
  const sourceSize = [1280, 720] as const;
  const tensorSize = [448, 252] as const;
  const grid = {width: tensorSize[0], height: tensorSize[1]};
  const pixelCount = grid.width * grid.height;
  const texture = graph.importTexture({
    id: 'full-video',
    width: 1280,
    height: 720,
    format: 'rgba8unorm',
    usage: Texture.SAMPLE
  });
  const tensor = view('float32', 3 * pixelCount);
  const validity = view('uint32', pixelCount);
  const output = {tensor, validity, status: {complete: view('uint32', 1)}};
  const video = new GPUVideoFrameTensor({
    ...props,
    id: 'full-frame-rgb',
    source: {kind: 'texture', view: graph.createTextureView(texture)},
    preset: 'custom',
    antialias: true,
    tensorSize,
    output
  });
  const {cropTransform} = video.getFrameIdentity({frameIndex: 0, timestampMicroseconds: 0});
  expect(cropTransform.sourceCrop).toEqual({
    left: 0,
    top: 0,
    width: sourceSize[0],
    height: sourceSize[1]
  });
  expect(cropTransform.tensorToSource).toEqual([20 / 7, 20 / 7, 0, 0]);

  const model = IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL;
  const layout = getImageDenseFeaturesWeightLayout(model);
  const dense = new GPUImageDenseFeatures({
    device: graph.device,
    grid,
    model,
    image: getGPUVideoFrameRGBBands(graph, output, video.plan),
    weights: {layout, buffers: layout.bufferLengths.map(length => view('float32', length))},
    output: {
      patchEmbeddings: view('float32', 32 * 18 * model.embeddingWidth),
      status: {complete: view('uint32', 1)}
    }
  });
  expect([dense.patchColumns, dense.patchRows]).toEqual([32, 18]);
  expect(() => graph.add([video, dense])).not.toThrow();
});

it('shares the camera stamp ABI across packing, host identity, and replay timestamps', () => {
  const {props} = createFixture();
  const video = new GPUVideoFrameTensor(props);
  const largeStamp = {frameIndex: 9007199254740993n, timestampMicroseconds: -(2n ** 63n)};
  expect([...getGPUVideoFrameStampWords(largeStamp)]).toEqual([1, 0x200000, 0, 0x80000000]);
  expect(getGPUVideoFrameStampWords(largeStamp)).toEqual(packGPUFrameStamp(largeStamp));
  expect(video.getFrameIdentity(largeStamp)).toMatchObject(largeStamp);
  const lastStamp = {frameIndex: 2n ** 64n - 1n, timestampMicroseconds: 2n ** 63n - 1n};
  expect([...getGPUVideoFrameStampWords(lastStamp)]).toEqual([
    0xffffffff, 0xffffffff, 0xffffffff, 0x7fffffff
  ]);
  expect(video.getFrameIdentity(lastStamp)).toMatchObject(lastStamp);
  expect(() => getGPUVideoFrameStampWords({...lastStamp, frameIndex: 2n ** 64n})).toThrow(
    /getGPUVideoFrameStampWords.*frameIndex/
  );
  expect(() =>
    video.getFrameIdentity({...largeStamp, frameIndex: Number(largeStamp.frameIndex)})
  ).toThrow(/video-fixture.*frameIndex/);
  expect(() =>
    video.getFrameIdentity({...largeStamp, timestampMicroseconds: -(2n ** 63n) - 1n})
  ).toThrow(/video-fixture.*timestampMicroseconds/);

  const replay = new VideoFrameReplaySource<string>([
    {source: 'minimum', timestampMicroseconds: largeStamp.timestampMicroseconds},
    {source: 'zero', timestampMicroseconds: 0},
    {source: 'maximum', timestampMicroseconds: lastStamp.timestampMicroseconds}
  ]);
  expect(
    [...replay].map(({frameIndex, timestampMicroseconds}) => [frameIndex, timestampMicroseconds])
  ).toEqual([
    [0, -(2n ** 63n)],
    [1, 0],
    [2, 2n ** 63n - 1n]
  ]);
  expect([...getGPUVideoFrameStampWords(replay.frames[2])]).toEqual([2, 0, 0xffffffff, 0x7fffffff]);
  expect(
    () => new VideoFrameReplaySource([{source: 'beyond', timestampMicroseconds: 2n ** 63n}])
  ).toThrow(/video-frame-replay-source.*frames\[0\].*timestampMicroseconds/);
  expect(
    () =>
      new VideoFrameReplaySource([
        {source: 'later', timestampMicroseconds: 9007199254740993n},
        {source: 'earlier', timestampMicroseconds: 9007199254740992n}
      ])
  ).toThrow(/video-frame-replay-source.*frames\[1\].timestampMicroseconds must be nondecreasing/);
});

it('uses the fixed-point Pillow Lanczos crop axis for SmolVLM single-view', () => {
  const plan = getGPUVideoFrameTensorPlan([4, 1], {
    preset: 'smolvlm-single-view',
    sourceCrop: {left: 1, top: 0, width: 2, height: 1},
    tensorSize: [4, 1]
  });
  const [videoAxis] = getVideoFrameFilters('smolvlm-alpha', plan);
  const axis = getPillowLanczos3Axis('smolvlm-alpha', 'tile', 2, 4);
  expect(videoAxis.stride).toBe(axis.rowWidth);
  expect(videoAxis.words).toEqual(new Uint32Array(axis.table.buffer));
  const composited = [255, 127];
  const pin = Array.from({length: 4}, (_, column) => {
    const row = column * axis.rowWidth;
    const first = axis.table[row];
    const tapCount = axis.table[row + 1];
    let sum = 2 ** 21;
    for (let tap = 0; tap < tapCount; tap++) {
      sum += axis.table[row + 2 + tap] * composited[first + tap];
    }
    return Math.min(255, Math.max(0, sum >> 22));
  });
  expect(pin).toEqual([255, 225, 157, 105]);
});

it('converts a letterboxed edge-origin video identity to the integer-centre pinhole grid', () => {
  const {cropTransform} = getGPUVideoFrameTensorPlan([12, 8], {
    tensorSize: [4, 4],
    sourceCrop: {left: 2, top: 1, width: 8, height: 3},
    resizeMode: 'letterbox'
  });
  expect(VIDEO_FRAME_CROP_PIXEL_ORIGIN).toBe('edge-origin');
  expect(cropTransform.pixelOrigin).toBe('edge-origin');
  expect(cropTransform.tensorContent).toEqual({left: 0, top: 1, width: 4, height: 2});
  expect(cropTransform.tensorToSource).toEqual([2, 1.5, 2, -0.5]);
  expect(mapGPUVideoFrameTensorPixelToSource(cropTransform, [0, 1])).toEqual([2.5, 1.25]);

  const sourceIntrinsics = {fx: 8, fy: 12, cx: 6.5, cy: 2.75};
  const tensorIntrinsics = packGPUPinholeRecord(
    getGPUVideoFrameTensorIntrinsics(cropTransform, sourceIntrinsics)
  );
  expect([...tensorIntrinsics]).toEqual([4, 8, 2, 2]);
  expect(unprojectPinhole([3, 1], 4, tensorIntrinsics)).toEqual([1, -0.5, 4]);
  const sourcePixel = projectPinhole([1, -0.5, 4], packGPUPinholeRecord(sourceIntrinsics));
  expect(sourcePixel).toEqual([8.5, 1.25]);
  expect(mapGPUVideoFrameTensorPixelToSource(cropTransform, [3, 1])).toEqual(sourcePixel);
});

it('plans Florence-2 checkpoint input from an uncropped non-square frame', () => {
  const plan = getGPUVideoFrameTensorPlan([1280, 720], {preset: 'florence-2'});
  expect(plan.inputShape).toEqual([1, 3, 768, 768]);
  expect([plan.dtype, plan.filter, plan.antialias, plan.byteResize]).toEqual([
    'float32',
    'bicubic',
    true,
    true
  ]);
  expect(plan.cropTransform.sourceCrop).toEqual({left: 0, top: 0, width: 1280, height: 720});
  expect(plan.cropTransform.tensorContent).toEqual({left: 0, top: 0, width: 768, height: 768});
  expect(plan.cropTransform.tensorToSource).toEqual([5 / 3, 15 / 16, 0, 0]);
  expect(getGPUVideoFrameTensorParameterValues({preset: 'florence-2'})).toEqual(
    Float32Array.of(0.485, 0.456, 0.406, 0.229, 0.224, 0.225, 0)
  );
});

it('reports caller context from the public planning and parameter APIs', () => {
  expect(() => getGPUVideoFrameTensorPlan([0, 1], {}, 'rig camera 0')).toThrow(
    /^rig camera 0 sourceSize.width/
  );
  expect(() =>
    getGPUVideoFrameTensorParameterValues({fillValue: Infinity}, 'rig camera 0')
  ).toThrow(/^rig camera 0 fillValue/);
});
