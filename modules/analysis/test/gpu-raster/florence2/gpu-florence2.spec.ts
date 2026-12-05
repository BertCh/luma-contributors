// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUFlorence2,
  getFlorence2MemoryRowCount,
  getFlorence2WeightLayout
} from '../../../src/raster-analysis/florence2/index';
import {GPUVideoFrameTensor} from '../../../src/raster-analysis/video-frame-tensor/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  makeFlorence2Fixture,
  referenceDecode,
  referenceEncode,
  TINY_IMAGE_SIZE,
  TINY_MODEL
} from './florence2-reference';

function compareFloats(values: number[], expected: number[]) {
  expect(values.length).toBe(expected.length);
  let maximumError = 0;
  values.forEach((value, index) => {
    maximumError = Math.max(
      maximumError,
      Number.isFinite(value) ? Math.abs(value - expected[index]) : Infinity
    );
  });
  expect(maximumError).toBeLessThan(3e-4);
}

it('matches DaViT and BART references with two-layer cache replay and same-position recovery', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The final two vocabulary rows occupy a second shard. The prompt and decoder both consume
  // its last row, distinguishing shard offsets from a first-shard-only gather.
  const model = {...TINY_MODEL, vocabularySize: 8194, positionCount: 13};
  const fixture = makeFlorence2Fixture(model);
  const biasName = 'language_model.final_logits_bias';
  const bias = fixture.weightData[biasName];
  const originalBias = bias.slice();
  bias[8193] = 10;
  // Identical zero rows make a later exact tie independent of arithmetic or model state.
  fixture.weightData['language_model.model.shared.weight.0'].fill(
    0,
    6 * model.width,
    8 * model.width
  );
  const side = TINY_IMAGE_SIZE;
  const pixelCount = side ** 2;
  const textureDescriptor = {
    id: 'florence-video',
    format: 'rgba8unorm' as const,
    width: side + 1,
    height: side,
    usage: Texture.SAMPLE | Texture.COPY_DST
  };
  const rgbBytes = new Uint8Array(4 * textureDescriptor.width * side).fill(255);
  // Identity-size crop of a 6×5 source. Distinct channels and a white guard column catch
  // misplaced crops, layout swaps and normalization using a second set of channel statistics.
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const sourcePixel = Math.floor(pixel / side) * textureDescriptor.width + 1 + (pixel % side);
    for (const [channel, mean, deviation] of [
      [0, 0.485, 0.229],
      [1, 0.456, 0.224],
      [2, 0.406, 0.225]
    ]) {
      const value = (29 + pixel * 7 + channel * 53) % 256;
      rgbBytes[4 * sourcePixel + channel] = value;
      fixture.image[channel * pixelCount + pixel] = (value / 255 - mean) / deviation;
    }
  }
  const memoryReference = referenceEncode(fixture, model);
  const memoryWords =
    getFlorence2MemoryRowCount(TINY_IMAGE_SIZE, fixture.prompt.length, model) * model.width;
  const encoder = new GPUCommandGraph(device);
  const decoder = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const track = (buffer: Buffer) => {
    owned.push(buffer);
    return buffer;
  };
  const view = <Format extends 'float32' | 'uint32'>(
    graph: typeof encoder,
    id: string,
    buffer: Buffer,
    format: Format
  ) =>
    graph.createDataView(
      graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
      {
        format,
        length: buffer.byteLength / 4
      }
    );
  const weightBuffers = Object.fromEntries(
    Object.entries(fixture.weightData).map(([name, values]) => [
      name,
      track(createInputBuffer(device, values))
    ])
  );
  const weights = (graph: typeof encoder, stage: 'encode' | 'decode') =>
    Object.fromEntries(
      Object.keys(getFlorence2WeightLayout(stage, model)).map(name => [
        name,
        view(graph, name, weightBuffers[name], 'float32')
      ])
    );
  const memory = track(createOutputBuffer(device, memoryWords));
  const memoryComplete = track(createOutputBuffer(device, 1));
  const logits = track(createOutputBuffer(device, model.vocabularySize));
  const nextToken = track(createOutputBuffer(device, 1));
  const stepComplete = track(createOutputBuffer(device, 1));
  const tokens = track(createInputBuffer(device, fixture.prompt));
  const token = track(createInputBuffer(device, Uint32Array.of(2)));
  const position = track(createInputBuffer(device, Uint32Array.of(0)));
  const cropOrigin = track(createInputBuffer(device, Uint32Array.of(1, 0)));
  const image = track(createOutputBuffer(device, fixture.image.length));
  const imageValidity = track(createOutputBuffer(device, TINY_IMAGE_SIZE ** 2));
  const videoValidity = track(createOutputBuffer(device, TINY_IMAGE_SIZE ** 2));
  const imageComplete = track(createOutputBuffer(device, 1));
  const consumerComplete = track(createOutputBuffer(device, 1));
  const preparedInputMode = track(createInputBuffer(device, Uint32Array.of(1)));
  const capacity = model.positionCount;
  const crossBuffers = Array.from({length: model.decoderLayerCount}, () => ({
    key: track(createOutputBuffer(device, memoryWords)),
    values: track(createOutputBuffer(device, memoryWords))
  }));
  const crossAttention = (graph: typeof encoder) =>
    crossBuffers.map(({key, values}, layer) => ({
      key: view(graph, `cross-key-${layer}`, key, 'float32'),
      values: view(graph, `cross-value-${layer}`, values, 'float32')
    }));
  const cacheBuffers: {key: Buffer; values: Buffer}[] = [];
  let encodeCommands: ReturnType<typeof encoder.compile> | undefined;
  let decodeCommands: ReturnType<typeof decoder.compile> | undefined;
  const texture = device.createTexture(textureDescriptor);
  try {
    texture.writeData(rgbBytes);
    const preparedImage = view(encoder, 'image', image, 'float32');
    const preparedValidity = view(encoder, 'image-validity', imageValidity, 'uint32');
    const preparedComplete = view(encoder, 'image-complete', imageComplete, 'uint32');
    const certifiedInput = view(encoder, 'consumer-complete', consumerComplete, 'uint32');
    const sourceValidity = view(encoder, 'video-validity', videoValidity, 'uint32');
    encoder.add(
      new GPUVideoFrameTensor({
        device,
        preset: 'florence-2',
        tensorSize: [side, side],
        source: {
          kind: 'texture',
          view: encoder.createTextureView(encoder.importTexture(textureDescriptor, texture))
        },
        sourceCrop: {left: 1, top: 0, width: side, height: side},
        cropOrigin: view(encoder, 'crop-origin', cropOrigin, 'uint32'),
        output: {
          tensor: preparedImage,
          validity: sourceValidity,
          status: {complete: preparedComplete}
        }
      })
    );
    // Override one producer signal at a time to isolate Florence's two input gates.
    encoder.add(
      createWGSLKernelNode(encoder, {
        id: 'select-prepared-input-signals',
        operation: 'select-prepared-input-signals',
        invocationCount: pixelCount,
        bindings: [
          getWGSLKernelBinding('sourceValidity', sourceValidity),
          getWGSLKernelBinding('sourceComplete', preparedComplete),
          getWGSLKernelBinding('validity', preparedValidity, 'read_write'),
          getWGSLKernelBinding('complete', certifiedInput, 'read_write'),
          getWGSLKernelBinding(
            'preparedInputMode',
            view(encoder, 'prepared-input-mode', preparedInputMode, 'uint32')
          )
        ],
        body: `
        let mode = preparedInputMode[preparedInputModeOffset];
        let visible = index != 0u || mode != 0u;
        validity[validityOffset + index] = select(0u, sourceValidity[sourceValidityOffset + index], visible);
        if (index == 0u) {
          complete[completeOffset] = select(sourceComplete[sourceCompleteOffset], 0u, mode == 2u);
        }
      `
      })
    );
    encoder.add(
      new GPUFlorence2({
        device,
        stage: 'encode',
        model,
        imageSize: TINY_IMAGE_SIZE,
        image: {
          tensor: preparedImage,
          validity: preparedValidity,
          status: {complete: certifiedInput}
        },
        promptTokens: view(encoder, 'prompt', tokens, 'uint32'),
        weights: weights(encoder, 'encode'),
        output: {
          memory: view(encoder, 'memory', memory, 'float32'),
          crossAttention: crossAttention(encoder),
          status: {complete: view(encoder, 'memory-complete', memoryComplete, 'uint32')}
        }
      })
    );
    const decode = new GPUFlorence2({
      device,
      stage: 'decode',
      model,
      cacheCapacity: capacity,
      weights: weights(decoder, 'decode'),
      crossAttention: crossAttention(decoder),
      memoryComplete: view(decoder, 'memory-complete', memoryComplete, 'uint32'),
      token: view(decoder, 'input-token', token, 'uint32'),
      position: view(decoder, 'position', position, 'uint32'),
      output: {
        logits: view(decoder, 'logits', logits, 'float32'),
        token: view(decoder, 'next-token', nextToken, 'uint32'),
        status: {complete: view(decoder, 'step-complete', stepComplete, 'uint32')},
        cache: Array.from({length: model.decoderLayerCount}, (_, layer) => {
          const key = track(createOutputBuffer(device, capacity * model.width));
          const values = track(createOutputBuffer(device, capacity * model.width));
          cacheBuffers.push({key, values});
          return {
            key: view(decoder, `key-${layer}`, key, 'float32'),
            values: view(decoder, `values-${layer}`, values, 'float32')
          };
        })
      }
    });
    decoder.add(decode);
    encodeCommands = encoder.compile();
    const replay = decoder.compile();
    decodeCommands = replay;
    submitGraph(device, encodeCommands, undefined);
    compareFloats(await readFloat32(image, fixture.image.length), Array.from(fixture.image));
    const prefix: number[] = [];
    const checkStep = async (inputToken: number) => {
      token.write(Uint32Array.of(inputToken));
      position.write(Uint32Array.of(prefix.length));
      prefix.push(inputToken);
      const expected = referenceDecode(memoryReference, prefix, fixture.weightData, model);
      submitGraph(device, replay, undefined);
      expect(await readUint32(stepComplete, 1)).toEqual([1]);
      expect(await readUint32(nextToken, 1)).toEqual([expected.token]);
      compareFloats(await readFloat32(logits, model.vocabularySize), expected.logits);
      return expected.token;
    };

    const selected = await checkStep(2);
    expect(selected).toBe(8193);
    bias[8193] = originalBias[8193];
    bias[5] = 10;
    weightBuffers[biasName].write(bias);
    const projection = 'language_model.model.decoder.layers.0.encoder_attn.k_proj.weight';
    // Mutating a projection weight affects the next encode, never a decoder replay.
    weightBuffers[projection].write(Float32Array.of(NaN));
    expect(await checkStep(selected)).toBe(5);
    weightBuffers[projection].write(fixture.weightData[projection]);
    expect(await readUint32(memoryComplete, 1)).toEqual([1]);
    compareFloats(await readFloat32(memory, memoryWords), memoryReference.flat());

    const readCache = () =>
      Promise.all(
        cacheBuffers.flatMap(({key, values}) => [
          readFloat32(key, capacity * model.width),
          readFloat32(values, capacity * model.width)
        ])
      );
    const expectFailure = async () => {
      submitGraph(device, replay, undefined);
      expect(await readUint32(stepComplete, 1)).toEqual([0]);
      expect(await readUint32(nextToken, 1)).toEqual([0xffffffff]);
    };
    const cacheBeforeFailure = await readCache();
    position.write(Uint32Array.of(capacity));
    await expectFailure();
    expect(await readCache()).toEqual(cacheBeforeFailure);

    // The memory still contains the finite rows checked above. Change only its certificate.
    const attemptedPosition = prefix.length;
    token.write(Uint32Array.of(5));
    position.write(Uint32Array.of(attemptedPosition));
    memoryComplete.write(Uint32Array.of(0));
    await expectFailure();
    expect(await readCache()).toEqual(cacheBeforeFailure);
    memoryComplete.write(Uint32Array.of(1));

    // The legal-position step reaches the logit epilogue after writing all cache layers.
    weightBuffers[biasName].write(Float32Array.of(NaN));
    await expectFailure();
    const cacheAfterLateFailure = await readCache();
    const headWidth = model.width / model.decoderHeadCount;
    cacheAfterLateFailure.forEach((values, index) => {
      for (let head = 0; head < model.decoderHeadCount; head++) {
        const start = head * capacity * headWidth;
        const attemptedStart = start + attemptedPosition * headWidth;
        expect(values.slice(start, attemptedStart)).toEqual(
          cacheBeforeFailure[index].slice(start, attemptedStart)
        );
        expect(values.slice(attemptedStart, attemptedStart + headWidth)).not.toEqual(
          cacheBeforeFailure[index].slice(attemptedStart, attemptedStart + headWidth)
        );
      }
    });
    bias[5] = originalBias[5];
    bias[6] = 10;
    bias[7] = 10;
    weightBuffers[biasName].write(bias);
    expect(await checkStep(5)).toBe(6);
    const tiedLogits = await readFloat32(logits, model.vocabularySize);
    expect([tiedLogits[6], tiedLogits[7]]).toEqual([10, 10]);

    // Exercise the final learned-position row, after the two reserved BART rows.
    while (prefix.length < model.positionCount) {
      await checkStep(6);
    }

    // The same well-formed texture and mask still reach Florence. Only the certificate changes.
    expect(await readUint32(memoryComplete, 1)).toEqual([1]);
    compareFloats(await readFloat32(memory, memoryWords), memoryReference.flat());
    preparedInputMode.write(Uint32Array.of(2));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(imageComplete, 1)).toEqual([1]);
    expect(await readUint32(consumerComplete, 1)).toEqual([0]);
    expect(await readUint32(imageValidity)).toEqual(Array(pixelCount).fill(1));
    compareFloats(await readFloat32(image, fixture.image.length), Array.from(fixture.image));
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    expect((await readFloat32(memory, memoryWords)).every(Number.isNaN)).toBe(true);
    preparedInputMode.write(Uint32Array.of(1));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(memoryComplete, 1)).toEqual([1]);

    cropOrigin.write(Uint32Array.of(2, 0));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(imageComplete, 1)).toEqual([0]);
    expect(await readFloat32(image, fixture.image.length)).toEqual(
      new Array(fixture.image.length).fill(0)
    );
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    expect((await readFloat32(memory, memoryWords)).every(Number.isNaN)).toBe(true);
    position.write(Uint32Array.of(0));
    await expectFailure();

    cropOrigin.write(Uint32Array.of(1, 0));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(imageComplete, 1)).toEqual([1]);
    expect(await readUint32(memoryComplete, 1)).toEqual([1]);
    compareFloats(await readFloat32(memory, memoryWords), memoryReference.flat());

    preparedInputMode.write(Uint32Array.of(0));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(imageComplete, 1)).toEqual([1]);
    expect(await readUint32(imageValidity, 1)).toEqual([0]);
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    preparedInputMode.write(Uint32Array.of(1));

    weightBuffers[projection].write(Float32Array.of(NaN));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(imageComplete, 1)).toEqual([1]);
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    await expectFailure();
    weightBuffers[projection].write(fixture.weightData[projection]);

    tokens.write(Uint32Array.of(model.vocabularySize), 4);
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    expect((await readFloat32(memory, memoryWords)).every(Number.isNaN)).toBe(true);
    position.write(Uint32Array.of(0));
    await expectFailure();

    tokens.write(fixture.prompt);
    const columns = 'image_pos_embed.column_embeddings.weight';
    weightBuffers[columns].write(
      new Float32Array(fixture.weightData[columns].length).fill(2 ** 127)
    );
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    expect((await readFloat32(memory, memoryWords)).every(Number.isNaN)).toBe(true);
  } finally {
    decodeCommands?.destroy();
    encodeCommands?.destroy();
    texture.destroy();
    for (const buffer of owned.reverse()) buffer.destroy();
  }
}, 240_000);
