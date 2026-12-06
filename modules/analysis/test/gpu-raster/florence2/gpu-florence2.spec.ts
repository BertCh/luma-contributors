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
import {Florence2Nodes} from '../../../src/raster-analysis/florence2/florence2-nodes';
import {windowAttention} from '../../../src/raster-analysis/florence2/florence2-vision';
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
        let visible = mode != 3u && (index != 0u || mode != 0u);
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

    const readCache = () =>
      Promise.all(
        cacheBuffers.flatMap(({key, values}) => [
          readFloat32(key, capacity * model.width),
          readFloat32(values, capacity * model.width)
        ])
      );
    const headWidth = model.width / model.decoderHeadCount;
    const selected = await checkStep(2);
    const freshLogits = await readUint32(logits, model.vocabularySize);
    const freshCache = await readCache();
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
    memoryComplete.write(Uint32Array.of(2));
    await expectFailure();
    expect(await readCache()).toEqual(cacheBeforeFailure);
    memoryComplete.write(Uint32Array.of(1));
    token.write(Uint32Array.of(0xffffffff));
    await expectFailure();
    expect(await readCache()).toEqual(cacheBeforeFailure);
    token.write(Uint32Array.of(5));

    // The legal-position step reaches the logit epilogue after writing all cache layers.
    weightBuffers[biasName].write(Float32Array.of(NaN));
    await expectFailure();
    const cacheAfterLateFailure = await readCache();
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

    // The position is absolute. Resubmitting the last slot directly uses the already
    // committed prefix without playing the intervening commands again.
    const finalWords = await readUint32(logits, model.vocabularySize);
    prefix.pop();
    await checkStep(6);
    expect(await readUint32(logits, model.vocabularySize)).toEqual(finalWords);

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
    preparedInputMode.write(Uint32Array.of(3));
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(imageValidity)).toEqual(Array(pixelCount).fill(0));
    expect(await readUint32(memoryComplete, 1)).toEqual([0]);
    expect((await readFloat32(memory, memoryWords)).every(Number.isNaN)).toBe(true);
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

    // Restore the original input and weights. Every populated tail row gets a distinctive
    // finite value, so reading any old row at reset or clearing the tail is observable.
    weightBuffers[columns].write(fixture.weightData[columns]);
    bias[8193] = 10;
    bias[6] = originalBias[6];
    bias[7] = originalBias[7];
    weightBuffers[biasName].write(bias);
    submitGraph(device, encodeCommands, undefined);
    expect(await readUint32(memoryComplete, 1)).toEqual([1]);
    cacheBuffers
      .flatMap(({key, values}) => [key, values])
      .forEach((buffer, cacheIndex) => {
        buffer.write(
          Float32Array.from(
            {length: capacity * model.width},
            (_, word) => (word + 1) * (cacheIndex + 1) * 0.25
          )
        );
      });
    const populatedCache = await readCache();
    prefix.length = 0;
    expect(await checkStep(2)).toBe(selected);
    expect(await readUint32(logits, model.vocabularySize)).toEqual(freshLogits);
    const resetCache = await readCache();
    resetCache.forEach((words, cacheIndex) => {
      for (let head = 0; head < model.decoderHeadCount; head++) {
        const first = head * capacity * headWidth;
        const next = first + headWidth;
        const end = first + capacity * headWidth;
        expect(words.slice(first, next)).toEqual(freshCache[cacheIndex].slice(first, next));
        expect(words.slice(next, end)).toEqual(populatedCache[cacheIndex].slice(next, end));
      }
    });

    bias.set(originalBias);
    weightBuffers[biasName].write(bias);
    await checkStep(4);
    const firstHistory = await readFloat32(logits, model.vocabularySize);
    prefix.length = 0;
    await checkStep(5);
    await checkStep(4);
    const secondHistory = await readFloat32(logits, model.vocabularySize);
    const left = referenceDecode(memoryReference, [2, 4], fixture.weightData, model).logits;
    const right = referenceDecode(memoryReference, [5, 4], fixture.weightData, model).logits;
    const distinguishingWord = left.reduce(
      (best, value, word) =>
        Math.abs(value - right[word]) > Math.abs(left[best] - right[best]) ? word : best,
      0
    );
    // Both per-history logit vectors use the same existing encoder/decoder float32 bound.
    // A separation greater than twice that bound cannot be explained by the two errors.
    expect(Math.abs(left[distinguishingWord] - right[distinguishingWord])).toBeGreaterThan(
      2 * 3e-4
    );
    expect(Math.sign(firstHistory[distinguishingWord] - secondHistory[distinguishingWord])).toBe(
      Math.sign(left[distinguishingWord] - right[distinguishingWord])
    );

    let state = 0x2b8f35ac;
    const choose = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return 3 + ((state >>> 8) % (model.vocabularySize - 3));
    };
    // Reuse both pipelines with dissimilar encoder prompts and decode inputs. A fixed
    // logit bias separates the argmax while every logit is still tested against BART.
    bias[8193] = 10;
    weightBuffers[biasName].write(bias);
    for (let scene = 0; scene < 20; scene++) {
      const prompt = Uint32Array.of(0, choose(), 2);
      const inputToken = choose();
      tokens.write(prompt);
      const expectedMemory = referenceEncode({...fixture, prompt}, model);
      submitGraph(device, encodeCommands, undefined);
      token.write(Uint32Array.of(inputToken));
      position.write(Uint32Array.of(0));
      submitGraph(device, replay, undefined);
      const expected = referenceDecode(expectedMemory, [inputToken], fixture.weightData, model);
      const [encoderStatus, decoderStatus, selection, actualMemory, actualLogits] =
        await Promise.all([
          readUint32(memoryComplete, 1),
          readUint32(stepComplete, 1),
          readUint32(nextToken, 1),
          readFloat32(memory, memoryWords),
          readFloat32(logits, model.vocabularySize)
        ]);
      expect(encoderStatus).toEqual([1]);
      expect(decoderStatus).toEqual([1]);
      expect(selection).toEqual([expected.token]);
      compareFloats(actualMemory, expectedMemory.flat());
      compareFloats(actualLogits, expected.logits);
    }
  } finally {
    decodeCommands?.destroy();
    encodeCommands?.destroy();
    texture.destroy();
    for (const buffer of owned.reverse()) buffer.destroy();
  }
}, 240_000);

it('partitions and crops every padded window when one window fits each batch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (id: string, values: Float32Array) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    const resource = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(resource, {
      format: 'float32',
      length: values.length
    });
  };
  const source = input('grid', Float32Array.of(1, 2, 4, 8, 16, 32, 64, 128, 256));
  const weights = {
    'window.qkv.weight': input('qkv-weight', Float32Array.of(0, 0, 1)),
    'window.qkv.bias': input('qkv-bias', Float32Array.of(0, 0, 0))
  };
  const output = createOutputBuffer(device, 9);
  owned.push(output);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const builder = new Florence2Nodes(graph, 'one-window-per-batch', weights);
    const attended = windowAttention(
      builder,
      {values: source, rows: 9, width: 1},
      'window',
      3,
      2,
      1,
      1
    );
    const destination = graph.createDataView(
      graph.importBuffer(
        {
          id: 'cropped-grid',
          byteLength: output.byteLength,
          usage: output.usage
        },
        output
      ),
      {format: 'float32', length: 9}
    );
    builder.kernel(
      'read-window-batches',
      9,
      [
        ['attended', attended.values],
        ['output', destination, 'read_write']
      ],
      'output[outputOffset + index] = attended[attendedOffset + index];'
    );
    for (const node of builder.nodes) graph.add(node);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    // Zero Q and K give equal weights, and the exact sums and divisions by four are dyadic.
    // Up to four weighted terms, exp at zero and the final division fit a conservative
    // 16 unit roundoffs per nonnegative result (there is no cancellation).
    const expected = [27 / 4, 27 / 4, 36 / 4, 27 / 4, 27 / 4, 36 / 4, 192 / 4, 192 / 4, 256 / 4];
    const actual = await readFloat32(output, 9);
    for (const [index, value] of expected.entries()) {
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(value * 16 * 2 ** -24);
    }
  } finally {
    compiled?.destroy();
    for (const buffer of owned.reverse()) buffer.destroy();
  }
});
