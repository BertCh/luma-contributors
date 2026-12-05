// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  GraphDataView,
  type CompiledGPUCommandGraph
} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getImageGeometryWeightLayout,
  GPUImageGeometryEstimate
} from '../../../src/raster-analysis/image-geometry/index';
import {
  GPUVideoFrameTensor,
  VideoFrameReplaySource,
  getGPUVideoFrameRGBBands,
  getGPUVideoFrameStampWords,
  getGPUVideoFrameTensorParameterValues,
  type GPUVideoFrameFilter,
  type GPUVideoFrameTensorSettings
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  SYNTHETIC_GEOMETRY_MODEL,
  SYNTHETIC_SHARD_BYTES
} from '../image-geometry/image-geometry-test-data';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  prepareVideoFrameOnCPU,
  SAM_TIE_BYTES,
  type VideoFrameReferenceFixture
} from './video-frame-tensor-reference';

const SOURCE_SIZE = [3, 2] as const;
const SOURCE_RGBA = Uint8Array.of(
  0,
  70,
  255,
  255,
  255,
  40,
  12,
  255,
  20,
  165,
  135,
  255,
  190,
  100,
  10,
  255,
  5,
  30,
  200,
  255,
  240,
  20,
  75,
  255
);
const SOURCE_USAGE = Texture.SAMPLE | Texture.COPY_DST | Texture.RENDER;

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  function allocate<Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    format: Format,
    length: number
  ) {
    const componentCount = format === 'float32x2' ? 2 : format === 'float32x3' ? 3 : 1;
    const buffer = createOutputBuffer(device, length * componentCount);
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, `port-${buffers.length}`, buffer, format, length)
    };
  }
  return {
    graph,
    allocate,
    compile: () => (compiled ??= graph.compile()),
    destroy: () => {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

function expectPixels(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value), `element ${index}`).toBe(true);
    expect(Math.abs(value - expected[index]), `element ${index}`).toBeLessThanOrEqual(tolerance);
  }
}

const CROPPED_LETTERBOX_FIXTURE = {
  sourceSize: [3, 2],
  tensorSize: [5, 3],
  sourceCrop: {left: 1, top: 0, width: 2, height: 2},
  tensorContent: {left: 1, top: 0, width: 3, height: 3},
  resizedSize: [3, 3],
  resizedOrigin: [0, 0],
  filter: 'bicubic'
} as const satisfies VideoFrameReferenceFixture;

it('samples a non-square RGB texture into both layouts, with cropped halos, padding and per-frame status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const texture = device.createTexture({
    format: 'rgba8unorm',
    width: SOURCE_SIZE[0],
    height: SOURCE_SIZE[1],
    usage: SOURCE_USAGE
  });
  try {
    texture.writeData(SOURCE_RGBA);
    const source = graph.createTextureView(
      graph.importTexture(
        {
          id: 'video',
          format: 'rgba8unorm',
          width: SOURCE_SIZE[0],
          height: SOURCE_SIZE[1],
          usage: SOURCE_USAGE
        },
        texture
      )
    );
    const frameStamp = allocate('uint32', 4);
    const parameters = allocate('float32', 7);
    const cropOrigin = allocate('uint32', 2);
    cropOrigin.buffer.write(Uint32Array.of(1, 0));
    const initialNormalization = {
      mean: [0.25, 0.5, 0.125],
      standardDeviation: [0.5, 0.25, 0.125],
      fillValue: -2
    } as const;
    parameters.buffer.write(getGPUVideoFrameTensorParameterValues(initialNormalization));
    const stamp = {frameIndex: 2n ** 53n + 9n, timestampMicroseconds: -(2n ** 63n) + 5n};
    frameStamp.buffer.write(getGPUVideoFrameStampWords(stamp));

    const results = (['NCHW', 'NHWC'] as const).map(layout => {
      const options = {
        sourceCrop: {left: 1, top: 0, width: 2, height: 2},
        tensorSize: [5, 3],
        resizeMode: 'letterbox',
        filter: 'bicubic',
        layout
      } as const;
      const tensor = allocate('float32', 45);
      const validity = allocate('uint32', 15);
      const complete = allocate('uint32', 1);
      const frameIdentity = allocate('uint32', 20);
      graph.add(
        new GPUVideoFrameTensor({
          id: `resize-${layout}`,
          device,
          source: {kind: 'texture', view: source},
          ...options,
          parameters: parameters.view,
          cropOrigin: cropOrigin.view,
          frameStamp: frameStamp.view,
          output: {
            tensor: tensor.view,
            validity: validity.view,
            status: {complete: complete.view},
            frameIdentity: frameIdentity.view
          }
        })
      );
      return {tensor, validity, complete, frameIdentity, layout};
    });

    const compiled = fixture.compile();
    submitGraph(device, compiled);
    for (const {tensor, validity, complete, frameIdentity, layout} of results) {
      const expected = prepareVideoFrameOnCPU({
        ...CROPPED_LETTERBOX_FIXTURE,
        layout,
        rgba: SOURCE_RGBA,
        ...initialNormalization
      });
      expectPixels(await readFloat32(tensor.buffer), expected.tensor, 3e-6);
      expect(await readUint32(validity.buffer)).toEqual([
        0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0
      ]);
      expect(await readUint32(complete.buffer)).toEqual([1]);
      const identity = await readUint32(frameIdentity.buffer);
      expect(identity.slice(0, 16)).toEqual([
        9, 0x200000, 5, 0x80000000, 3, 2, 5, 3, 1, 0, 2, 2, 1, 0, 3, 3
      ]);
      expectPixels(
        [...new Float32Array(Uint32Array.from(identity.slice(16)).buffer)],
        [2 / 3, 2 / 3, 1 / 3, 0],
        1e-7
      );
    }

    // Move the same 2x2 crop one pixel left on the same compiled graph.
    cropOrigin.buffer.write(Uint32Array.of(0, 0));
    frameStamp.buffer.write(
      getGPUVideoFrameStampWords({frameIndex: 15, timestampMicroseconds: 56})
    );
    submitGraph(device, compiled);
    for (const {tensor, complete, frameIdentity, layout} of results) {
      const expected = prepareVideoFrameOnCPU({
        ...CROPPED_LETTERBOX_FIXTURE,
        sourceCrop: {left: 0, top: 0, width: 2, height: 2},
        layout,
        rgba: SOURCE_RGBA,
        ...initialNormalization
      });
      expectPixels(await readFloat32(tensor.buffer), expected.tensor, 3e-6);
      expect(await readUint32(complete.buffer)).toEqual([1]);
      const identity = await readUint32(frameIdentity.buffer);
      expect(identity.slice(0, 12)).toEqual([15, 0, 56, 0, 3, 2, 5, 3, 0, 0, 2, 2]);
      expectPixels(
        [...new Float32Array(Uint32Array.from(identity.slice(16)).buffer)],
        [2 / 3, 2 / 3, -2 / 3, 0],
        1e-7
      );
    }

    // Invalid origins are checked before adding a tap index; this value would wrap uint32.
    cropOrigin.buffer.write(Uint32Array.of(0xffffffff, 0));
    submitGraph(device, compiled);
    for (const {tensor, validity, complete, frameIdentity} of results) {
      expect(await readFloat32(tensor.buffer)).toEqual(Array<number>(45).fill(0));
      expect(await readUint32(validity.buffer)).toEqual(Array<number>(15).fill(0));
      expect(await readUint32(complete.buffer)).toEqual([0]);
      const identity = await readUint32(frameIdentity.buffer);
      expect(identity.slice(8, 12)).toEqual([0xffffffff, 0, 2, 2]);
      expect(identity.slice(16)).toEqual([0, 0, 0, 0]);
    }

    // Restore a valid crop and publish a different texture and normalization.
    const second = SOURCE_RGBA.map((value, index) => (index % 4 === 3 ? 255 : 255 - value));
    texture.writeData(second);
    cropOrigin.buffer.write(Uint32Array.of(1, 0));
    parameters.buffer.write(getGPUVideoFrameTensorParameterValues());
    submitGraph(device, compiled);
    for (const {tensor, complete, layout} of results) {
      const expected = prepareVideoFrameOnCPU({...CROPPED_LETTERBOX_FIXTURE, layout, rgba: second});
      expectPixels(await readFloat32(tensor.buffer), expected.tensor, 1e-6);
      expect(await readUint32(complete.buffer)).toEqual([1]);
    }

    // Raw caller writes bypass the host packer. Both invalid frames must clear prior output.
    for (const invalid of [
      new Float32Array([2 ** 127, 0, 0, 0.25, 1, 1, 7]),
      new Float32Array([0, 0, 0, 1, 0, 1, 7])
    ]) {
      parameters.buffer.write(invalid);
      submitGraph(device, compiled);
      for (const {tensor, validity, complete, frameIdentity} of results) {
        expect(await readFloat32(tensor.buffer)).toEqual(Array<number>(45).fill(0));
        expect(await readUint32(validity.buffer)).toEqual(Array<number>(15).fill(0));
        expect(await readUint32(complete.buffer)).toEqual([0]);
        expect((await readUint32(frameIdentity.buffer)).slice(8, 12)).toEqual([1, 0, 2, 2]);
      }
    }
  } finally {
    fixture.destroy();
    texture.destroy();
  }
});

const EFFICIENTTAM_ROWS = Uint8Array.from(
  Array.from({length: 8}, (_, index) => [index % 4 === 1 ? 255 : 0, 0, 0, 255]).flat()
);
const LANCZOS_IMPULSE = Uint8Array.of(
  0,
  255,
  35,
  255,
  255,
  0,
  35,
  255,
  0,
  255,
  35,
  255,
  0,
  255,
  35,
  255,
  255,
  0,
  35,
  255,
  0,
  255,
  35,
  255
);

it.each([
  // The source impulse on both rows distinguishes the widened triangle from the live sampler.
  {preset: 'efficienttam', antialias: true, red: [3 / 7, 1 / 7, 3 / 7, 1 / 7]},
  {preset: 'efficienttam-live', antialias: false, red: [0.5, 0, 0.5, 0]},
  {preset: 'moge-2', antialias: true, red: [3 / 7, 1 / 7, 3 / 7, 1 / 7]}
] as const)('matches the independently derived $preset red impulse', async ({
  preset,
  antialias,
  red
}) => {
  await expectTexturePreset({
    sourceSize: [4, 2],
    sourceBytes: EFFICIENTTAM_ROWS,
    settings: {preset, tensorSize: [2, 2]},
    expectedGeometry: {resizedSize: [2, 2], resizeOrigin: [0, 0], content: [0, 0, 2, 2]},
    expectedFilter: ['bilinear', antialias, false],
    expectedTensor: [
      ...red.map(value => (value - 0.485) / 0.229),
      ...Array<number>(4).fill(-0.456 / 0.224),
      ...Array<number>(4).fill(-0.406 / 0.225)
    ]
  });
});

it('matches pinned SAM byte pixels across the half-byte rounding tie', async () => {
  await expectTexturePreset({
    sourceSize: [2, 1],
    sourceBytes: Uint8Array.of(0, 0, 0, 255, 6, 0, 0, 255),
    settings: {preset: 'sam', tensorSize: [12, 6]},
    expectedGeometry: {resizedSize: [12, 6], resizeOrigin: [0, 0], content: [0, 0, 12, 6]},
    expectedFilter: ['bilinear', true, true],
    expectedTensor: [
      ...Array.from({length: 6}, () =>
        SAM_TIE_BYTES.map(byte => (byte / 255 - 0.485) / 0.229)
      ).flat(),
      ...Array<number>(72).fill(-0.456 / 0.224),
      ...Array<number>(72).fill(-0.406 / 0.225)
    ]
  });
});

it.each([
  'dinov2-classification',
  'florence-2'
] as const)('matches pinned byte bicubic output for %s', async preset => {
  // Pillow a = -0.5 yields horizontally rounded rows [106, 87, 123] and [133, 48, 104]
  // at 3->1. The vertical half-weights round the three half-byte ties upwards.
  await expectTexturePreset({
    sourceSize: [3, 2],
    sourceBytes: SOURCE_RGBA,
    settings: {preset, tensorSize: [1, 1]},
    expectedGeometry: {resizedSize: [1, 1], resizeOrigin: [0, 0], content: [0, 0, 1, 1]},
    expectedFilter: ['bicubic', true, true],
    expectedTensor: [
      (120 / 255 - 0.485) / 0.229,
      (68 / 255 - 0.456) / 0.224,
      (114 / 255 - 0.406) / 0.225
    ]
  });
});

it('matches the pinned SmolVLM single-view byte Lanczos output', async () => {
  // The central Lanczos coefficient at 3->1 is 1/(1+2*sinc(1/3)*sinc(1/9)).
  // This gives byte 97 on the impulse, 158 on its complement, and preserves constant 35.
  await expectTexturePreset({
    sourceSize: [3, 2],
    sourceBytes: LANCZOS_IMPULSE,
    settings: {preset: 'smolvlm-single-view', tensorSize: [1, 1]},
    expectedGeometry: {resizedSize: [1, 1], resizeOrigin: [0, 0], content: [0, 0, 1, 1]},
    expectedFilter: ['lanczos3', true, true],
    expectedTensor: [97 / 255, 158 / 255, 35 / 255].map(value => 2 * value - 1)
  });
});

it('keeps antialiased raw RGB in the dense feature consumer unit interval', async () => {
  await expectTexturePreset({
    sourceSize: [7, 5],
    sourceBytes: new Uint8Array(7 * 5 * 4).fill(255),
    settings: {preset: 'custom', tensorSize: [3, 2], antialias: true},
    expectedGeometry: {resizedSize: [3, 2], resizeOrigin: [0, 0], content: [0, 0, 3, 2]},
    expectedFilter: ['bilinear', true, false],
    expectedTensor: Array<number>(18).fill(1),
    unitRange: true
  });
});

async function expectTexturePreset(options: {
  sourceSize: readonly [number, number];
  sourceBytes: Uint8Array;
  settings: GPUVideoFrameTensorSettings & {tensorSize: readonly [number, number]};
  expectedGeometry: {
    resizedSize: readonly [number, number];
    resizeOrigin: readonly [number, number];
    content: readonly [number, number, number, number];
  };
  expectedFilter: readonly [filter: GPUVideoFrameFilter, antialias: boolean, byteResize: boolean];
  expectedTensor: readonly number[];
  unitRange?: boolean;
}) {
  const {sourceSize, sourceBytes, settings, expectedGeometry, expectedFilter, expectedTensor} =
    options;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const texture = device.createTexture({
    format: 'rgba8unorm',
    width: sourceSize[0],
    height: sourceSize[1],
    usage: SOURCE_USAGE
  });
  try {
    texture.writeData(sourceBytes);
    const source = graph.createTextureView(
      graph.importTexture(
        {
          id: 'video',
          format: 'rgba8unorm',
          width: sourceSize[0],
          height: sourceSize[1],
          usage: SOURCE_USAGE
        },
        texture
      )
    );
    const pixelCount = settings.tensorSize[0] * settings.tensorSize[1];
    const tensor = allocate('float32', 3 * pixelCount);
    const validity = allocate('uint32', pixelCount);
    const complete = allocate('uint32', 1);
    const contributor = new GPUVideoFrameTensor({
      ...settings,
      device,
      source: {kind: 'texture', view: source},
      output: {tensor: tensor.view, validity: validity.view, status: {complete: complete.view}}
    });
    const {left, top, width, height} = contributor.plan.cropTransform.tensorContent;
    expect(contributor.plan.resizedSize).toEqual(expectedGeometry.resizedSize);
    expect(contributor.plan.resizedOrigin).toEqual(expectedGeometry.resizeOrigin);
    expect([left, top, width, height]).toEqual(expectedGeometry.content);
    expect([
      contributor.plan.filter,
      contributor.plan.antialias,
      contributor.plan.byteResize
    ]).toEqual(expectedFilter);
    graph.add(contributor);
    submitGraph(device, fixture.compile());
    const values = await readFloat32(tensor.buffer);
    expectPixels(values, expectedTensor, 2e-6);
    if (options.unitRange) expect(values.every(value => value >= 0 && value <= 1)).toBe(true);
    expect(await readUint32(validity.buffer)).toEqual(Array<number>(pixelCount).fill(1));
    expect(await readUint32(complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
    texture.destroy();
  }
}

const REPLAY = new VideoFrameReplaySource([
  {source: SOURCE_RGBA, timestampMicroseconds: 0},
  {
    source: SOURCE_RGBA.map((value, index) => (index % 4 === 3 ? 255 : 255 - value)),
    timestampMicroseconds: 33333
  }
]);
const REPLAY_SETTINGS = {tensorSize: [3, 3], layout: 'NHWC'} as const;
const REPLAY_REFERENCE = {
  sourceSize: [3, 2],
  tensorSize: [3, 3],
  layout: 'NHWC'
} as const satisfies VideoFrameReferenceFixture;

function createReplayFrame(frame: (typeof REPLAY.frames)[number]): VideoFrame {
  return new VideoFrame(frame.source, {
    format: 'RGBA',
    codedWidth: SOURCE_SIZE[0],
    codedHeight: SOURCE_SIZE[1],
    timestamp: frame.timestampMicroseconds,
    colorSpace: {primaries: 'bt709', transfer: 'iec61966-2-1', matrix: 'rgb', fullRange: true}
  });
}

it('copies replay VideoFrames into a reusable texture and overwrites the final packed half-word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const texture = device.createTexture({
    format: 'rgba8unorm',
    width: SOURCE_SIZE[0],
    height: SOURCE_SIZE[1],
    usage: SOURCE_USAGE
  });
  try {
    const copied = graph.createTextureView(
      graph.importTexture(
        {
          id: 'copied',
          format: 'rgba8unorm',
          width: SOURCE_SIZE[0],
          height: SOURCE_SIZE[1],
          usage: SOURCE_USAGE
        },
        texture
      )
    );
    const tensor = allocate('uint32', 14);
    const complete = allocate('uint32', 1);
    graph.add(
      new GPUVideoFrameTensor({
        ...REPLAY_SETTINGS,
        dtype: 'float16',
        device,
        source: {kind: 'texture', view: copied},
        output: {
          tensor: tensor.view,
          validity: allocate('uint32', 9).view,
          status: {complete: complete.view}
        }
      })
    );
    const compiled = fixture.compile();
    for (const frame of REPLAY) {
      const mediaFrame = createReplayFrame(frame);
      try {
        texture.copyExternalImage({
          image: mediaFrame,
          width: SOURCE_SIZE[0],
          height: SOURCE_SIZE[1],
          colorSpace: 'srgb'
        });
        const seed = new Uint32Array(14);
        seed[13] = 0xabcd0000;
        tensor.buffer.write(seed);
        submitGraph(device, compiled);
        const expected = prepareVideoFrameOnCPU({...REPLAY_REFERENCE, rgba: frame.source});
        const words = await readUint32(tensor.buffer);
        const lanes = new Uint16Array(Uint32Array.from(words).buffer);
        expectPixels(Array.from(lanes.slice(0, 27), decodePositiveHalf), expected.tensor, 2 / 255);
        expect(lanes[27]).toBe(0);
        expect(await readUint32(complete.buffer)).toEqual([1]);
      } finally {
        mediaFrame.close();
      }
    }
  } finally {
    fixture.destroy();
    texture.destroy();
  }
});

it('renders each fresh opaque frame into a sampled texture before running resize', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  try {
    const external = graph.importExternalTexture({
      id: 'external',
      width: SOURCE_SIZE[0],
      height: SOURCE_SIZE[1]
    });
    const tensor = allocate('float32', 27);
    const validity = allocate('uint32', 9);
    const complete = allocate('uint32', 1);
    graph.add(
      new GPUVideoFrameTensor({
        ...REPLAY_SETTINGS,
        device,
        source: {kind: 'external', texture: external},
        output: {tensor: tensor.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    const compiled = fixture.compile();
    for (const frame of REPLAY) {
      const mediaFrame = createReplayFrame(frame);
      try {
        const acquired = device.createExternalTexture({source: mediaFrame, colorSpace: 'srgb'});
        try {
          const encoder = device.createCommandEncoder();
          compiled.encode(encoder, {
            parameters: undefined,
            externalTextures: {[external.id]: {texture: acquired, frameId: frame.frameIndex + 1}}
          });
          device.submit(encoder.finish());
          const expected = prepareVideoFrameOnCPU({...REPLAY_REFERENCE, rgba: frame.source});
          expectPixels(await readFloat32(tensor.buffer), expected.tensor, 2 / 255);
          expect(await readUint32(validity.buffer)).toEqual(expected.validity);
          expect(await readUint32(complete.buffer)).toEqual([1]);
        } finally {
          acquired.destroy();
        }
      } finally {
        mediaFrame.close();
      }
    }
  } finally {
    fixture.destroy();
  }
});

function decodePositiveHalf(word: number): number {
  const exponent = (word >>> 10) & 31;
  const fraction = word & 1023;
  expect(word >>> 15).toBe(0);
  return exponent === 0 ? fraction * 2 ** -24 : (1 + fraction / 1024) * 2 ** (exponent - 15);
}

const ALPHA_CROP_RGBA = Uint8Array.of(
  255,
  0,
  255,
  255,
  255,
  0,
  255,
  255,
  255,
  0,
  255,
  255,
  255,
  0,
  255,
  255,
  0,
  255,
  0,
  255,
  0,
  0,
  0,
  0,
  255,
  0,
  0,
  128,
  0,
  0,
  255,
  255
);
const SMOLVLM_ALPHA_SETTINGS = {
  preset: 'smolvlm-single-view',
  sourceCrop: {left: 1, top: 1, width: 2, height: 1},
  tensorSize: [4, 1]
} as const;
// The red lane stays white. Green and blue composite to [255, 127] before the 2->4 resize.
const SMOLVLM_ALPHA_LANE = [255, 225, 157, 105].map(byte => (2 * byte) / 255 - 1);
const SMOLVLM_ALPHA_TENSOR = [1, 1, 1, 1, ...SMOLVLM_ALPHA_LANE, ...SMOLVLM_ALPHA_LANE];

it('composites straight RGBA crop edges onto white before SmolVLM Lanczos resize', async () => {
  await expectTexturePreset({
    sourceSize: [4, 2],
    sourceBytes: ALPHA_CROP_RGBA,
    settings: SMOLVLM_ALPHA_SETTINGS,
    expectedGeometry: {resizedSize: [4, 1], resizeOrigin: [0, 0], content: [0, 0, 4, 1]},
    expectedFilter: ['lanczos3', true, true],
    expectedTensor: SMOLVLM_ALPHA_TENSOR
  });
});

it('preserves external-frame alpha through staging for the same SmolVLM crop', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const frameBytes = ALPHA_CROP_RGBA.slice();
  // Chromium can premultiply RGB while importing a VideoFrame. Black at alpha 128
  // isolates alpha preservation from that conversion. The texture test covers colored straight RGBA.
  const {left, top} = SMOLVLM_ALPHA_SETTINGS.sourceCrop;
  const sourceWidth = 4;
  frameBytes[(top * sourceWidth + left + 1) * 4] = 0;
  // Every channel composites to [255, 127] before the same 2->4 Lanczos resize.
  const expectedTensor = [...SMOLVLM_ALPHA_LANE, ...SMOLVLM_ALPHA_LANE, ...SMOLVLM_ALPHA_LANE];
  const mediaFrame = new VideoFrame(frameBytes, {
    format: 'RGBA',
    codedWidth: sourceWidth,
    codedHeight: 2,
    timestamp: 0,
    colorSpace: {primaries: 'bt709', transfer: 'iec61966-2-1', matrix: 'rgb', fullRange: true}
  });
  try {
    const external = graph.importExternalTexture({
      id: 'alpha-frame',
      width: sourceWidth,
      height: 2
    });
    const tensor = allocate('float32', 12);
    const validity = allocate('uint32', 4);
    const complete = allocate('uint32', 1);
    graph.add(
      new GPUVideoFrameTensor({
        ...SMOLVLM_ALPHA_SETTINGS,
        device,
        source: {kind: 'external', texture: external},
        output: {tensor: tensor.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    const compiled = fixture.compile();
    const acquired = device.createExternalTexture({source: mediaFrame, colorSpace: 'srgb'});
    try {
      const encoder = device.createCommandEncoder();
      compiled.encode(encoder, {
        parameters: undefined,
        externalTextures: {[external.id]: {texture: acquired, frameId: 1}}
      });
      device.submit(encoder.finish());
      expectPixels(await readFloat32(tensor.buffer), expectedTensor, 2e-6);
      expect(await readUint32(validity.buffer)).toEqual([1, 1, 1, 1]);
      expect(await readUint32(complete.buffer)).toEqual([1]);
    } finally {
      acquired.destroy();
    }
  } finally {
    fixture.destroy();
    mediaFrame.close();
  }
});

it('feeds black and white raw bands into the native MoGe-2 patch input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const width = 28;
  const height = 14;
  const pixelCount = width * height;
  const texture = device.createTexture({format: 'rgba8unorm', width, height, usage: SOURCE_USAGE});
  try {
    const bytes = new Uint8Array(pixelCount * 4);
    for (let index = 0; index < pixelCount; index++) {
      const value = index % width < width / 2 ? 0 : 255;
      bytes.set([value, value, value, 255], index * 4);
    }
    texture.writeData(bytes);
    const textureView = graph.createTextureView(
      graph.importTexture(
        {
          id: 'moge-rgb-frame',
          format: 'rgba8unorm',
          width,
          height,
          usage: SOURCE_USAGE
        },
        texture
      )
    );
    const tensor = allocate('float32', pixelCount * 3);
    const videoValidity = allocate('uint32', pixelCount);
    const videoComplete = allocate('uint32', 1);
    const rawImage = {
      tensor: tensor.view,
      validity: videoValidity.view,
      status: {complete: videoComplete.view}
    };
    const video = new GPUVideoFrameTensor({
      device,
      preset: 'moge-2-raw',
      source: {kind: 'texture', view: textureView},
      output: rawImage
    });
    graph.add(video);
    const model = SYNTHETIC_GEOMETRY_MODEL;
    const weightLayout = getImageGeometryWeightLayout(model, SYNTHETIC_SHARD_BYTES);
    const mean = [0.485, 0.456, 0.406];
    const deviation = [0.229, 0.224, 0.225];
    const weightValues = weightLayout.bufferLengths.map(length => new Float32Array(length));
    const meanPort = weightLayout.tensors['encoder.image_mean'];
    const deviationPort = weightLayout.tensors['encoder.image_std'];
    weightValues[meanPort.buffer].set(mean, meanPort.offset);
    weightValues[deviationPort.buffer].set(deviation, deviationPort.offset);
    const weightViews = weightValues.map(values => {
      const shard = allocate('float32', values.length);
      shard.buffer.write(values);
      return shard.view;
    });
    const native = new GPUImageGeometryEstimate({
      id: 'native-moge',
      device,
      model,
      grid: {width, height},
      tokenBudget: 2,
      maximumIterations: 0,
      image: getGPUVideoFrameRGBBands(graph, rawImage, video.plan),
      weights: {buffers: weightViews, layout: weightLayout},
      output: {
        pointMap: allocate('float32x3', pixelCount).view,
        normals: allocate('float32x3', pixelCount).view,
        depth: allocate('float32', pixelCount).view,
        validity: allocate('uint32', pixelCount).view,
        fieldOfView: allocate('float32x2', 1).view,
        cameraBoundary: allocate('uint32', 1).view,
        status: {
          complete: allocate('uint32', 1).view,
          approximation: allocate('uint32', 1).view,
          converged: allocate('uint32', 1).view,
          iterationLimitReached: allocate('uint32', 1).view,
          iterationCount: allocate('uint32', 1).view
        }
      }
    });
    // Execute the native producer through range checking and checkpoint normalization only.
    const nodes = native.getCommandNodes(graph);
    const patchIndex = nodes.findIndex(node => node.id === 'native-moge-patches');
    expect(patchIndex).toBeGreaterThanOrEqual(0);
    const destination = nodes[patchIndex]?.resources?.find(
      resource => resource.usage === 'storage-read-write'
    );
    if (
      !destination ||
      !('buffer' in destination) ||
      !(destination.buffer instanceof GraphDataView)
    ) {
      throw new Error('native MoGe-2 patches must publish a graph data view');
    }
    const patches = destination.buffer;
    const captured = allocate('float32', patches.length);
    graph.add(nodes.slice(0, patchIndex + 1));
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'capture-moge-patch-input',
        operation: 'capture-moge-patch-input',
        invocationCount: patches.length,
        bindings: [
          getWGSLKernelBinding('patches', patches),
          getWGSLKernelBinding('captured', captured.view, 'read_write')
        ],
        body: 'captured[capturedOffset + index] = patches[patchesOffset + index];'
      })
    );
    submitGraph(device, fixture.compile());

    const raw = await readFloat32(tensor.buffer);
    expect([raw[0], raw[14], raw[pixelCount], raw[pixelCount + 14]]).toEqual([0, 1, 0, 1]);
    expect(await readUint32(videoComplete.buffer)).toEqual([1]);
    const nativeInput = await readFloat32(captured.buffer);
    const patchArea = 14 * 14;
    for (let channel = 0; channel < 3; channel++) {
      expectPixels(
        [nativeInput[channel * patchArea], nativeInput[(3 + channel) * patchArea]],
        [-mean[channel] / deviation[channel], (1 - mean[channel]) / deviation[channel]],
        1e-6
      );
    }
  } finally {
    fixture.destroy();
    texture.destroy();
  }
});
