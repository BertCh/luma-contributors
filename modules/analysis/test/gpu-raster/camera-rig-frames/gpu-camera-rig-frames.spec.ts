// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type ExternalTexture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUCameraRigFrames,
  getGPUCameraRigFrameStampValues,
  getGPUCameraRigFramesParameterValues,
  replayCameraRigFrames,
  type GPUCameraRigFrame,
  type GPUCameraRigFrameSet
} from '../../../src/raster-analysis/camera-rig-frames/index';
import {
  VideoFrameReplaySource,
  VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT,
  getGPUVideoFrameTensorParameterValues
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {
  alignCameraRigOnCPU,
  makeRigCamera,
  prepareCameraRowsOnCPU
} from './camera-rig-frames-reference';

const CAMERAS = [makeRigCamera('front', 3), makeRigCamera('side', -7), makeRigCamera('rear', 10)];
const TICKS = [0, 3, 20, 40, 70];
const TOLERANCE = 3;
const TEXTURE_USAGE = Texture.SAMPLE | Texture.COPY_DST;
const STAMP_WORD_COUNT = 4 * CAMERAS.length;
const STAMP_GUARD_WORD = 0x12345678;
const MISSING_STAMP = [0xffffffff, 0xffffffff, 0, 0];
const INITIAL_STAMPS = [0, 0, 0xfffffffd, 0xffffffff, 0, 0, 7, 0, 0, 0, 0xfffffff6, 0xffffffff];
const SOURCE_STAMPS = [
  INITIAL_STAMPS,
  INITIAL_STAMPS,
  [1, 0, 17, 0, ...MISSING_STAMP, 1, 0, 10, 0],
  [2, 0, 37, 0, 1, 0, 47, 0, 2, 0, 30, 0],
  [...MISSING_STAMP, ...MISSING_STAMP, ...MISSING_STAMP]
];

function createReplayWindows(packedHalf: boolean) {
  const frontRow = (pixels: Uint8Array) =>
    packedHalf ? Uint8Array.of(...pixels, 0, 0, 255, 255) : pixels;
  const sideRow = (pixels: Uint8Array) =>
    packedHalf ? Uint8Array.of(...pixels, ...pixels, ...pixels) : pixels;
  const front = new VideoFrameReplaySource([
    {
      source: frontRow(Uint8Array.of(255, 0, 255, 255, 0, 255, 255, 255)),
      timestampMicroseconds: -3
    },
    {source: frontRow(Uint8Array.of(255, 255, 0, 255, 255, 0, 0, 255)), timestampMicroseconds: 17},
    {source: frontRow(Uint8Array.of(0, 255, 255, 255, 255, 255, 0, 255)), timestampMicroseconds: 37}
  ]);
  const side = new VideoFrameReplaySource([
    {source: sideRow(Uint8Array.of(255, 255, 0, 255)), timestampMicroseconds: 7},
    {source: sideRow(Uint8Array.of(255, 255, 0, 255)), timestampMicroseconds: 47}
  ]);
  const rear = new VideoFrameReplaySource([
    {source: Uint8Array.of(0, 255, 255, 255), timestampMicroseconds: -10},
    {source: Uint8Array.of(255, 0, 255, 255), timestampMicroseconds: 10},
    {source: Uint8Array.of(255, 255, 0, 255), timestampMicroseconds: 30}
  ]);
  return new Map<string, readonly GPUCameraRigFrame<Uint8Array>[]>([
    ['front', front.frames],
    ['side', side.frames],
    ['rear', rear.frames]
  ]);
}

it.each([
  'float32',
  'float16'
] as const)('batches synchronized replay into %s and clears missing camera slots', async dtype => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const textures = new Map<number, Texture>();
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  let parameters: GPUParameterBuffer<'uint32'> | undefined;
  let frameStamps: GPUParameterBuffer<'uint32'> | undefined;
  let normalization: GPUParameterBuffer<'float32'> | undefined;
  const packedHalf = dtype === 'float16';
  const width = 3;
  const sourceWidths = packedHalf ? [3, 3, 1] : [2, 1, 1];
  // A 1x1 image in a 3x1 letterbox occupies column 1. The other half inputs fill their slot.
  const contentRanges = packedHalf
    ? ([
        [0, 3],
        [0, 3],
        [1, 1]
      ] as const)
    : ([
        [0, 3],
        [0, 3],
        [0, 3]
      ] as const);
  const layout = packedHalf ? 'NHWC' : 'NCHW';
  const defaultMean = packedHalf ? ([0, 0, 0] as const) : ([0.25, 0.5, 0] as const);
  const standardDeviation = [1, 2, 4] as const;
  const fillValue = packedHalf ? 0.125 : 0;
  const valueCount = CAMERAS.length * 3 * width;
  function makeOutput<Format extends 'float32' | 'uint32'>(format: Format, length: number) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, `output-${buffers.length}`, buffer, format, length)
    };
  }
  try {
    const external = packedHalf
      ? undefined
      : graph.importExternalTexture({id: 'side-external', width: 1, height: 1});
    const sources = sourceWidths.map((sourceWidth, cameraIndex) => {
      if (cameraIndex === 1 && external) return {kind: 'external', texture: external} as const;
      const texture = device.createTexture({
        format: 'rgba8unorm',
        width: sourceWidth,
        height: 1,
        usage: TEXTURE_USAGE
      });
      textures.set(cameraIndex, texture);
      const handle = graph.importTexture(
        {
          id: `source-${cameraIndex}`,
          format: 'rgba8unorm',
          width: sourceWidth,
          height: 1,
          usage: TEXTURE_USAGE
        },
        texture
      );
      return {kind: 'texture', view: graph.createTextureView(handle)} as const;
    });
    const tensor = packedHalf
      ? makeOutput('uint32', Math.ceil(valueCount / 2))
      : makeOutput('float32', valueCount);
    const validity = makeOutput('uint32', CAMERAS.length * width);
    const cameraValidity = makeOutput('uint32', CAMERAS.length);
    const publishedStamps = makeOutput('uint32', STAMP_WORD_COUNT + 2);
    publishedStamps.buffer.write(
      Uint32Array.from({length: STAMP_WORD_COUNT + 2}, () => STAMP_GUARD_WORD)
    );
    const complete = makeOutput('uint32', 1);
    parameters = new GPUParameterBuffer(device, {
      id: 'rig-mask',
      format: 'uint32',
      length: CAMERAS.length
    });
    frameStamps = new GPUParameterBuffer(device, {
      id: 'rig-stamps',
      format: 'uint32',
      length: STAMP_WORD_COUNT + 2
    });
    const stampRange = {format: 'uint32', length: STAMP_WORD_COUNT, byteOffset: 4} as const;
    if (!packedHalf) {
      normalization = new GPUParameterBuffer(device, {
        id: 'rig-normalization',
        format: 'float32',
        length: VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT
      });
    }
    const rig = new GPUCameraRigFrames({
      device,
      cameras: CAMERAS,
      sources,
      toleranceMicroseconds: TOLERANCE,
      model: {
        tensorSize: [width, 1],
        resizeMode: packedHalf ? 'letterbox' : 'stretch',
        layout,
        dtype,
        mean: defaultMean,
        standardDeviation,
        fillValue
      },
      parameters: parameters.importToGraph(graph),
      frameStamps: graph.createDataView(frameStamps.importToGraph(graph).buffer, stampRange),
      normalizationParameters: normalization?.importToGraph(graph),
      output: {
        tensor: tensor.view,
        validity: validity.view,
        cameraValidity: cameraValidity.view,
        frameStamps: graph.createDataView(publishedStamps.view.buffer, stampRange),
        status: {complete: complete.view}
      }
    });
    graph.add(rig);
    compiled = graph.compile();
    expect(rig.inputShape).toEqual(packedHalf ? [3, 1, 3, 3] : [3, 3, 1, 3]);

    const windows = createReplayWindows(packedHalf);
    const frameSets = [...replayCameraRigFrames(rig, windows, TICKS)];
    expect(frameSets.map(set => set.referenceTimestampMicroseconds)).toEqual(TICKS);
    let previous: GPUCameraRigFrameSet<Uint8Array> | undefined;
    const submissions = TICKS.flatMap((tick, tickIndex) => {
      const set = frameSets[tickIndex];
      const oracle = alignCameraRigOnCPU(CAMERAS, tick, TOLERANCE, windows, previous);
      expect(set).toEqual(oracle);
      previous = oracle;
      const reuseModes = tick === 3 ? [false, true] : [false];
      return reuseModes.map(reuseStale => ({tickIndex, tick, set, oracle, reuseStale}));
    });
    let frameId = 0;
    for (const {tickIndex, tick, set, oracle, reuseStale} of submissions) {
      // With stale reuse enabled, tick 3 repeats tick 0's frames with a different red mean.
      const mean = !packedHalf && tick === 3 ? ([0.5, 0.5, 0] as const) : defaultMean;
      normalization?.write(
        getGPUVideoFrameTensorParameterValues({dtype, mean, standardDeviation, fillValue})
      );
      const expected = prepareCameraRowsOnCPU(
        oracle,
        width,
        layout,
        mean,
        standardDeviation,
        fillValue,
        contentRanges,
        reuseStale
      );
      for (const [cameraIndex, selection] of set.cameras.entries()) {
        // Leave old nonzero texels in rejected slots to catch accidental reuse.
        if ('frame' in selection) textures.get(cameraIndex)?.writeData(selection.frame.source);
      }
      parameters.write(
        reuseStale
          ? getGPUCameraRigFramesParameterValues(set, {reuseStale: true})
          : getGPUCameraRigFramesParameterValues(set)
      );
      frameStamps.write(getGPUCameraRigFrameStampValues(set), 1);
      let mediaFrame: VideoFrame | undefined;
      let acquired: ExternalTexture | undefined;
      try {
        if (external) {
          const selection = set.cameras[1];
          // A rejected external slot still requires a valid binding. Use nonzero placeholder data.
          const source =
            'frame' in selection ? selection.frame.source : Uint8Array.of(255, 255, 255, 255);
          mediaFrame = new VideoFrame(source, {
            format: 'RGBA',
            codedWidth: 1,
            codedHeight: 1,
            timestamp: tick,
            colorSpace: {
              primaries: 'bt709',
              transfer: 'iec61966-2-1',
              matrix: 'rgb',
              fullRange: true
            }
          });
          acquired = device.createExternalTexture({source: mediaFrame, colorSpace: 'srgb'});
          const encoder = device.createCommandEncoder();
          compiled.encode(encoder, {
            parameters: undefined,
            externalTextures: {[external.id]: {texture: acquired, frameId: ++frameId}}
          });
          device.submit(encoder.finish());
        } else {
          submitGraph(device, compiled);
        }
        expect(await readUint32(validity.buffer)).toEqual(expected.validity);
        expect(await readUint32(cameraValidity.buffer)).toEqual(expected.cameraValidity);
        expect(await readUint32(complete.buffer)).toEqual([expected.complete]);
        expect(await readUint32(publishedStamps.buffer)).toEqual([
          STAMP_GUARD_WORD,
          ...SOURCE_STAMPS[tickIndex],
          STAMP_GUARD_WORD
        ]);
        if (tick === 3) expect(expected.complete).toBe(Number(reuseStale));
        if (packedHalf) {
          const words = await readUint32(tensor.buffer);
          expect(words).toEqual(packFixtureHalves(expected.tensor));
          if (tick === 0) {
            // NHWC starts with RGB of the first pixel. The next low lane starts pixel two.
            expect(words.slice(0, 2)).toEqual([0x00003c00, 0x00003400]);
            // Values 8 and 9 straddle cameras, and value 27 is the unused final high lane.
            expect(words[4]).toBe(0x3c003400);
            expect(words[13] >>> 16).toBe(0);
            expect(await readUint32(validity.buffer)).toEqual([1, 1, 1, 1, 1, 1, 0, 1, 0]);
            expect(await readUint32(complete.buffer)).toEqual([1]);
          }
        } else {
          const values = await readFloat32(tensor.buffer);
          for (const [index, value] of values.entries()) {
            const cameraIndex = Math.floor(index / (3 * width));
            const tolerance = cameraIndex === 1 && expected.cameraValidity[1] ? 2 / 255 : 2e-6;
            expect(Number.isFinite(value)).toBe(true);
            expect(Math.abs(value - expected.tensor[index])).toBeLessThanOrEqual(tolerance);
          }
          if (tick === 0) {
            expect(values.slice(0, 3)).toEqual([0.75, 0.25, -0.25]);
          }
          if (tick === 3 && reuseStale) {
            expect(values.slice(0, 3)).toEqual([0.5, 0, -0.5]);
          }
        }
      } finally {
        acquired?.destroy();
        mediaFrame?.close();
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      parameters?.destroy();
      frameStamps?.destroy();
      normalization?.destroy();
      for (const buffer of buffers) buffer.destroy();
      for (const texture of textures.values()) texture.destroy();
    }
  }
});

/** The fixture's exact half values, independent of the GPU's binary16 rounding and packing. */
function packFixtureHalves(tensor: readonly number[]): number[] {
  const codes = new Map([
    [0, 0],
    [0.125, 0x3000],
    [0.25, 0x3400],
    [0.5, 0x3800],
    [1, 0x3c00]
  ]);
  return Array.from({length: Math.ceil(tensor.length / 2)}, (_, wordIndex) => {
    const lower = codes.get(tensor[2 * wordIndex]);
    const upper = codes.get(tensor[2 * wordIndex + 1] ?? 0);
    expect(lower).toBeDefined();
    expect(upper).toBeDefined();
    return ((lower ?? 0) | ((upper ?? 0) << 16)) >>> 0;
  });
}

it('matches asymmetric camera rows and clears or restores slots over seeded frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const cameras = CAMERAS.slice(0, 2);
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  const allocate = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const sources = [2, 3].map((width, index) => {
      const descriptor = {
        id: `seeded-camera-${index}`,
        width,
        height: 1,
        format: 'rgba8unorm' as const,
        usage: TEXTURE_USAGE
      };
      const texture = device.createTexture(descriptor);
      textures.push(texture);
      return {
        kind: 'texture',
        view: graph.createTextureView(graph.importTexture(descriptor, texture))
      } as const;
    });
    const outputWidth = 4;
    const tensor = allocate('seeded-tensor', 'float32', 24);
    const validity = allocate('seeded-pixels', 'uint32', 8);
    const cameraValidity = allocate('seeded-camera-validity', 'uint32', 2);
    const complete = allocate('seeded-complete', 'uint32', 1);
    const parameters = allocate('seeded-availability', 'uint32', 2);
    const mean = [0.25, 0.5, 0.125] as const;
    const deviation = [0.5, 1, 2] as const;
    graph.add(
      new GPUCameraRigFrames({
        device,
        cameras,
        sources,
        toleranceMicroseconds: 0,
        model: {tensorSize: [outputWidth, 1], layout: 'NHWC', mean, standardDeviation: deviation},
        parameters: parameters.view,
        output: {
          tensor: tensor.view,
          validity: validity.view,
          cameraValidity: cameraValidity.view,
          status: {complete: complete.view}
        }
      })
    );
    compiled = graph.compile();
    const random = createSeededRandom(0xa24191);
    const cases = Array.from({length: 24}, (_, frameIndex) => {
      const sources = [2, 3].map(width =>
        Uint8Array.from({length: width * 4}, (_, component) =>
          component % 4 === 3 ? 255 : Math.floor(random() * 256)
        )
      );
      const mask = frameIndex === 0 ? [1, 1] : [frameIndex % 3, Math.floor(random() * 3)];
      return {sources, mask, frameIndex};
    });
    let firstWords: number[] | undefined;
    for (const {sources, mask, frameIndex} of [...cases, cases[0]]) {
      sources.forEach((source, index) => textures[index].writeData(source));
      parameters.buffer.write(Uint32Array.from(mask));
      submitGraph(device, compiled);
      const tick = 3 * frameIndex; // Deliberately skip two frame indices between writes.
      const checked = prepareCameraRowsOnCPU(
        {
          referenceTimestampMicroseconds: tick,
          cameras: cameras.map(({id: cameraId}, index) =>
            mask[index] === 1
              ? {
                  cameraId,
                  status: 'fresh',
                  frame: {frameIndex: tick, timestampMicroseconds: tick, source: sources[index]},
                  rigTimestampMicroseconds: BigInt(tick),
                  ageMicroseconds: 0n,
                  skewMicroseconds: 0n
                }
              : {cameraId, status: 'dropped'}
          )
        },
        outputWidth,
        'NHWC',
        mean,
        deviation,
        0,
        [
          [0, 4],
          [0, 4]
        ],
        false
      );
      const [words, pixels, camerasWritten, status] = await Promise.all([
        readUint32(tensor.buffer),
        readUint32(validity.buffer),
        readUint32(cameraValidity.buffer),
        readUint32(complete.buffer)
      ]);
      const actual = new Float32Array(Uint32Array.from(words).buffer);
      for (const [index, value] of actual.entries()) {
        // Two convex f32 taps and byte decoding cost < 5 unit roundoffs,
        // then subtract a dyadic mean and scale by at most 2.
        expect(Math.abs(value - checked.tensor[index])).toBeLessThanOrEqual(12 * 2 ** -24);
      }
      expect(pixels).toEqual(checked.validity);
      expect(camerasWritten).toEqual(checked.cameraValidity);
      expect(status).toEqual([checked.complete]);
      if (frameIndex === 0) {
        if (firstWords) expect(words).toEqual(firstWords);
        else firstWords = words;
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
    for (const texture of textures) texture.destroy();
  }
});
