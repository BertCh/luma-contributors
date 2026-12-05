// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUNeuralTokenSamplingParameterValues} from '../../../src/analysis-core/neural-kernels/decode/index';
import {
  GPUSmolVLM,
  GPUSmolVLMDecodeStep,
  loadSmolVLMWeights,
  SMOLVLM_256M_INSTRUCT,
  type GPUSmolVLMOutput
} from '../../../src/raster-analysis/smolvlm/index';
import {resolveSmolVLMProps} from '../../../src/raster-analysis/smolvlm/gpu-smolvlm';
import {
  createSmolVLMNodes,
  sequenceSmolVLMNodes
} from '../../../src/raster-analysis/smolvlm/smolvlm-nodes';
import {GPUSmolVLMFrameTiles} from '../../../src/raster-analysis/video-frame-tensor/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  createContinuationViews,
  createIdentityTransformerWeights,
  createTinyWeights,
  makeWeightFixture,
  MAXIMUM_NEW_TOKENS,
  referenceImage,
  TINY_MODEL,
  TINY_PROMPT
} from './smolvlm-fixtures';
import {referenceGeneration} from './smolvlm-reference';

function createFixture(device: Device, maximumNewTokens = MAXIMUM_NEW_TOKENS) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let tileCount = 0;
  const captures = new Map<string, Buffer>();
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  function port(name: string, length = 1) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32', length)};
  }
  const tokens = port('tokens', maximumNewTokens);
  const count = port('count');
  const complete = port('complete');
  const converged = port('converged');
  const iterationLimitReached = port('iteration-limit-reached');
  const weightMismatch = port('weight-mismatch');
  const output: GPUSmolVLMOutput = {
    tokenIds: tokens.view,
    status: {
      count: count.view,
      complete: complete.view,
      converged: converged.view,
      iterationLimitReached: iterationLimitReached.view,
      weightMismatch: weightMismatch.view
    }
  };
  return {
    graph,
    output,
    port,
    input(name: string, values: Float32Array) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, 'float32', values.length)};
    },
    capture(stage: string, source: GraphDataView<'float32'>) {
      const buffer = createOutputBuffer(device, source.length);
      buffers.push(buffer);
      captures.set(stage, buffer);
      const destination = importGraphBuffer(
        graph,
        `capture-${stage}`,
        buffer,
        'float32',
        source.length
      );
      return createWGSLKernelNode(graph, {
        id: `capture-${stage}`,
        operation: 'SmolVLMTestCapture',
        invocationCount: source.length,
        bindings: [
          getWGSLKernelBinding('sourceValues', source),
          getWGSLKernelBinding('destination', destination, 'read_write')
        ],
        body: 'destination[destinationOffset + index] = sourceValues[sourceValuesOffset + index];'
      });
    },
    readCapture(stage: string) {
      return readFloat32(captures.get(stage)!);
    },
    tile(values: Float32Array | number) {
      const name = `image-${tileCount++}`;
      const length = typeof values === 'number' ? values : values.length;
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      const tensor = importGraphBuffer(graph, name, buffer, 'float32', length);
      const validity = port(`${name}-validity`, length / 3);
      const complete = port(`${name}-complete`);
      if (typeof values !== 'number') {
        buffer.write(values);
        validity.buffer.write(new Uint32Array(length / 3).fill(1));
        complete.buffer.write(Uint32Array.of(1));
      }
      return {
        tile: {tensor, validity: validity.view, status: {complete: complete.view}},
        buffer,
        validity,
        complete
      };
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    async read() {
      return {
        tokens: await readUint32(tokens.buffer, maximumNewTokens),
        status: await Promise.all(
          [count, complete, converged, iterationLimitReached, weightMismatch].map(
            async ({buffer}) => (await readUint32(buffer, 1))[0]
          )
        )
      };
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

function expectStage(
  stage: string,
  actual: readonly number[],
  expected: readonly number[],
  absoluteTolerance = 3e-4,
  relativeTolerance = 3e-4
) {
  expect(actual.length, stage).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    expect(Math.abs(actual[index] - value), `${stage} value ${index}`).toBeLessThanOrEqual(
      absoluteTolerance + relativeTolerance * Math.abs(value)
    );
  }
}

it('matches float64 full-prefix greedy decoding on two ordered image tiles and a replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, output} = fixture;
  const weights = createTinyWeights(23);
  const head = weights.get('lm_head.weight')!;
  head.fill(0, 0, TINY_MODEL.textWidth);
  // A sign pair ensures the zero EOS row loses whenever either projection is nonzero.
  for (let channel = 0; channel < TINY_MODEL.textWidth; channel++) {
    head[2 * TINY_MODEL.textWidth + channel] = -head[TINY_MODEL.textWidth + channel];
  }
  const uploaded = loadSmolVLMWeights(graph, [makeWeightFixture(weights)], TINY_MODEL);
  const firstImage = referenceImage(3);
  const secondImage = referenceImage(8);
  const first = fixture.tile(firstImage);
  const second = fixture.tile(secondImage);
  try {
    const plan = resolveSmolVLMProps({
      device,
      model: TINY_MODEL,
      tiles: [first.tile, second.tile],
      prompt: TINY_PROMPT,
      weights: uploaded.weights,
      maximumNewTokens: MAXIMUM_NEW_TOKENS,
      output
    });
    graph.add(createSmolVLMNodes(graph, plan, fixture.capture));
    for (const images of [
      [firstImage, secondImage],
      [secondImage, firstImage]
    ]) {
      first.buffer.write(images[0]);
      second.buffer.write(images[1]);
      const referenceStages = new Map<string, number[]>();
      const expected = referenceGeneration(
        TINY_MODEL,
        weights,
        TINY_PROMPT,
        images,
        MAXIMUM_NEW_TOKENS,
        (stage, values) => referenceStages.set(stage, values)
      );
      expect(expected.tokens).toHaveLength(MAXIMUM_NEW_TOKENS);
      expect(Math.min(...expected.margins)).toBeGreaterThan(1e-5);
      fixture.submit();
      const actual = await fixture.read();
      expect(actual.tokens).toEqual(expected.tokens);
      expect(actual.status).toEqual([MAXIMUM_NEW_TOKENS, 0, 0, 1, 0]);
      for (const [stage, values] of referenceStages) {
        expectStage(stage, await fixture.readCapture(stage), values);
      }
    }
  } finally {
    fixture.destroy();
    uploaded.destroy();
  }
}, 60_000);

it('reads prepared NCHW values unchanged and propagates an incomplete certificate or invalid pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 1);
  const {graph, output} = fixture;
  const model = {...TINY_MODEL, imageSize: 1, patchSize: 1, scaleFactor: 1};
  const weights = createIdentityTransformerWeights(model);
  const uploaded = loadSmolVLMWeights(graph, [makeWeightFixture(weights, model)], model);
  try {
    const pixels = Float32Array.of(-0.75, 0.125, 0.375);
    const {tile, validity, complete} = fixture.tile(pixels);
    const plan = resolveSmolVLMProps({
      device,
      model,
      tiles: [tile],
      prompt: Uint32Array.of(model.imageTokenId),
      weights: uploaded.weights,
      output
    });
    graph.add(
      createSmolVLMNodes(graph, plan, (stage, view) =>
        stage.endsWith('-pixels') ? fixture.capture(stage, view) : undefined
      )
    );
    for (const [certified, valid] of [
      [1, 1],
      [0, 1],
      [1, 0],
      [1, 1]
    ]) {
      complete.buffer.write(Uint32Array.of(certified));
      validity.buffer.write(Uint32Array.of(valid));
      fixture.submit();
      expect(await fixture.readCapture('vision-0-pixels')).toEqual(Array.from(pixels));
      const actual = await fixture.read();
      const usable = certified && valid;
      expect(actual.tokens).toEqual([usable ? 0 : 0xffffffff]);
      expect(actual.status).toEqual([usable, usable, usable, 0, 0]);
    }
  } finally {
    fixture.destroy();
    uploaded.destroy();
  }
}, 60_000);

it('matches full-prefix image-conditioned logits through 32 cached tokens and a fresh image replay', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const initialTokenCount = 2;
  const prefill = createFixture(device, initialTokenCount);
  const decode = createFixture(device, 1);
  const buffers = new Map<string, Buffer>();
  const model = {
    ...TINY_MODEL,
    imageSize: 512,
    patchSize: 32,
    scaleFactor: 4,
    visionWidth: 2,
    visionHeadCount: 1,
    visionLayerCount: 1,
    visionIntermediateWidth: 2,
    textWidth: 4,
    queryHeadCount: 1,
    keyValueHeadCount: 1,
    textLayerCount: 1,
    textIntermediateWidth: 4,
    vocabularySize: 6,
    maximumPositionCount: 128,
    imageTokenId: 5
  };
  const weights = createIdentityTransformerWeights(model);
  const vision = 'model.vision_model';
  const visionLayer = `${vision}.encoder.layers.0.self_attn`;
  const patch = weights.get(`${vision}.embeddings.patch_embedding.weight`)!;
  patch[0] = 1;
  patch[3 * model.patchSize ** 2] = -1;
  // Each tile has a distinct first patch. Its first image slot stays positive in a dark frame.
  weights.get(`${vision}.embeddings.position_embedding.weight`)!.set([1.5, -1.5]);
  for (const projection of ['q_proj', 'k_proj', 'v_proj', 'out_proj']) {
    weights.get(`${visionLayer}.${projection}.weight`)!.set([0.25, 0, 0, 0.25]);
  }
  weights.get('model.connector.modality_projection.proj.weight')![0] = 1;
  const embeddings = weights.get('model.text_model.embed_tokens.weight')!;
  embeddings.set([0, 0.6, 0.8, 0], model.textWidth);
  embeddings.set([0, 0.8, 0.6, 0], 2 * model.textWidth);
  embeddings.set([0, 1, 0, 0], 3 * model.textWidth);
  embeddings.set([1, 1, 0, 0], 4 * model.textWidth);
  const attention = 'model.text_model.layers.0.self_attn';
  weights.get(`${attention}.q_proj.weight`)![1] = 0.5;
  const key = weights.get(`${attention}.k_proj.weight`)!;
  key[0] = 0.5;
  key[model.textWidth + 1] = 0.5;
  weights.get(`${attention}.v_proj.weight`)![0] = 1;
  weights.get(`${attention}.o_proj.weight`)![0] = 1;
  // The two generated token embeddings have zero in channel zero. Its sign, supplied by cached
  // values, chooses between tokens 1 and 2. The other logits are zero.
  const head = weights.get('lm_head.weight')!;
  head[model.textWidth] = 1;
  head[2 * model.textWidth] = -1;

  const uploaded = loadSmolVLMWeights(prefill.graph, [makeWeightFixture(weights, model)], model);
  const textureDescriptor = {
    id: 'smolvlm-video',
    format: 'rgba8unorm' as const,
    width: 8,
    height: 2,
    usage: Texture.SAMPLE | Texture.COPY_DST
  };
  const texture = device.createTexture(textureDescriptor);
  const totalNewTokens = 32;
  const tileCount = 5;
  const imageTokenCount = (model.imageSize / model.patchSize / model.scaleFactor) ** 2;
  const prompt = Uint32Array.of(
    4,
    ...Array(tileCount * imageTokenCount).fill(model.imageTokenId),
    3
  );
  const capacity = prompt.length + totalNewTokens - 1;
  function importState(graph: GPUCommandGraph) {
    return createContinuationViews(model, capacity, (name, format, length) => {
      let buffer = buffers.get(name);
      if (!buffer) {
        buffer = createOutputBuffer(device, length);
        buffers.set(name, buffer);
      }
      return importGraphBuffer(graph, name, buffer, format, length);
    });
  }
  try {
    const pixelCount = model.imageSize ** 2;
    const tiles = Array.from({length: tileCount}, () => prefill.tile(3 * pixelCount).tile);
    const availability = prefill.port('availability');
    prefill.graph.add(
      new GPUSmolVLMFrameTiles({
        device,
        availability: availability.view,
        source: {
          kind: 'texture',
          view: prefill.graph.createTextureView(
            prefill.graph.importTexture(textureDescriptor, texture)
          )
        },
        output: {tiles}
      })
    );
    prefill.graph.add(
      new GPUSmolVLM({
        device,
        model,
        prompt,
        tiles,
        weights: uploaded.weights,
        continuation: importState(prefill.graph),
        maximumNewTokens: initialTokenCount,
        output: prefill.output
      })
    );
    const decodeStep = new GPUSmolVLMDecodeStep({
      device,
      model,
      weights: uploaded.importToGraph(decode.graph),
      continuation: importState(decode.graph),
      output: decode.output
    });
    const decodeNodes = decodeStep.getCommandNodes(decode.graph);
    // The packed float32 language-model head overwrites the row in one GPUMatVec dispatch.
    const logitWriter = decodeNodes
      .flatMap(node => node.resources ?? [])
      .find(
        resource =>
          resource.usage === 'storage-write' &&
          'buffer' in resource &&
          resource.buffer instanceof GraphDataView &&
          resource.buffer.buffer.id.endsWith('-internal-logits')
      );
    if (
      !logitWriter ||
      !('buffer' in logitWriter) ||
      !(logitWriter.buffer instanceof GraphDataView) ||
      logitWriter.buffer.format !== 'float32'
    ) {
      throw new Error('the continuation must expose a float32 logit resource for comparison');
    }
    decode.graph.add(decodeNodes);
    decode.graph.add(
      decode.capture('continuation-logits', logitWriter.buffer as GraphDataView<'float32'>)
    );

    for (const [red, token] of [
      [255, 1],
      [0, 2]
    ]) {
      const rgba = Uint8Array.from({length: 8 * 2 * 4}, (_, index) => [red, 0, 0, 255][index % 4]);
      texture.writeData(rgba);
      availability.buffer.write(Uint32Array.of(1));
      // A constant opaque image remains constant in every local and global tile.
      const image = new Float32Array(3 * pixelCount).fill(-1);
      image.fill((2 * red) / 255 - 1, 0, pixelCount);
      const expectedLogits = new Map<string, number[]>();
      const expected = referenceGeneration(
        model,
        weights,
        prompt,
        Array<Float32Array>(tileCount).fill(image),
        totalNewTokens,
        (stage, values) => {
          if (stage.endsWith('-logits')) expectedLogits.set(stage, values);
        }
      );
      expect(expected.tokens).toEqual(Array(totalNewTokens).fill(token));
      prefill.submit();
      expect(await prefill.read()).toEqual({
        tokens: expected.tokens.slice(0, initialTokenCount),
        status: [initialTokenCount, 0, 0, 1, 0]
      });
      expect(await readUint32(buffers.get('continuation-position')!, 1)).toEqual([
        prompt.length + initialTokenCount - 1
      ]);
      for (let tokenIndex = initialTokenCount; tokenIndex < totalNewTokens; tokenIndex++) {
        decode.submit();
        const limitReached = Number(tokenIndex === totalNewTokens - 1);
        expect(await decode.read()).toEqual({
          tokens: [expected.tokens[tokenIndex]],
          status: [1, 0, 0, limitReached, 0]
        });
        expectStage(
          `image red ${red}, cached logit row ${tokenIndex}`,
          await decode.readCapture('continuation-logits'),
          expectedLogits.get(`decode-${tokenIndex}-logits`)!
        );
      }
      expect(await readUint32(buffers.get('count-0')!, 1)).toEqual([capacity]);
      decode.submit();
      expect(await decode.read()).toEqual({tokens: [0xffffffff], status: [0, 0, 0, 1, 0]});

      availability.buffer.write(Uint32Array.of(0));
      prefill.submit();
      expect(await prefill.read()).toEqual({
        tokens: Array(initialTokenCount).fill(0xffffffff),
        status: [0, 0, 0, 0, 0]
      });
      decode.submit();
      expect(await decode.read()).toEqual({tokens: [0xffffffff], status: [0, 0, 0, 0, 0]});
    }
  } finally {
    decode.destroy();
    prefill.destroy();
    uploaded.destroy();
    texture.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}, 120_000);

it.each([
  {patchRow: 0, patchColumn: 1},
  {patchRow: 1, patchColumn: 1}
])('uses the last tile and the selected patch of its last shuffled block %j', async ({
  patchRow,
  patchColumn
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, output} = fixture;
  const weights = createIdentityTransformerWeights();
  const kernel = weights.get('model.vision_model.embeddings.patch_embedding.weight')!;
  kernel[0] = 1;
  kernel[3 * TINY_MODEL.patchSize ** 2] = -1;
  const patchOrdinal = patchRow * TINY_MODEL.scaleFactor + patchColumn;
  weights.get('model.connector.modality_projection.proj.weight')![
    patchOrdinal * TINY_MODEL.visionWidth
  ] = 1;
  const head = weights.get('lm_head.weight')!;
  head[TINY_MODEL.textWidth] = 1;
  head[2 * TINY_MODEL.textWidth] = -1;
  const image = (selectedRed: number) => {
    const side = TINY_MODEL.imageSize;
    const pixels = new Float32Array(3 * side ** 2);
    pixels.fill(-selectedRed, 0, side ** 2);
    // Last block, upper-left red sample of the selected patch. In the asymmetric
    // case the transposed patch has the opposite color.
    const row = 4 + patchRow * TINY_MODEL.patchSize;
    const column = 4 + patchColumn * TINY_MODEL.patchSize;
    pixels[row * side + column] = selectedRed;
    return pixels;
  };
  const dark = image(-1);
  const bright = image(1);
  const first = fixture.tile(dark);
  const second = fixture.tile(bright);
  const uploaded = loadSmolVLMWeights(graph, [makeWeightFixture(weights)], TINY_MODEL);
  try {
    graph.add(
      new GPUSmolVLM({
        device,
        model: TINY_MODEL,
        tiles: [first.tile, second.tile],
        prompt: TINY_PROMPT,
        weights: uploaded.weights,
        maximumNewTokens: MAXIMUM_NEW_TOKENS,
        output
      })
    );
    for (const [images, expectedFirst] of [
      [[dark, bright], 1],
      [[bright, dark], 2]
    ] as const) {
      first.buffer.write(images[0]);
      second.buffer.write(images[1]);
      expect(
        referenceGeneration(TINY_MODEL, weights, TINY_PROMPT, images, MAXIMUM_NEW_TOKENS).tokens
      ).toEqual([expectedFirst, 0]);
      fixture.submit();
      const actual = await fixture.read();
      expect(actual.tokens).toEqual([expectedFirst, 0, 0xffffffff, 0xffffffff]);
      expect(actual.status).toEqual([2, 1, 1, 0, 0]);
    }
  } finally {
    fixture.destroy();
    uploaded.destroy();
  }
}, 60_000);

it('samples two equal non-EOS candidates using both the seed and advancing step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, output} = fixture;
  const weights = createIdentityTransformerWeights();
  const embeddings = weights.get('model.text_model.embed_tokens.weight')!;
  for (const token of [1, 2, 3]) embeddings[token * TINY_MODEL.textWidth] = 1;
  const head = weights.get('lm_head.weight')!;
  head[TINY_MODEL.textWidth] = 1;
  head[2 * TINY_MODEL.textWidth] = 1;
  const loaded = loadSmolVLMWeights(graph, [makeWeightFixture(weights)], TINY_MODEL);
  try {
    const sampling = fixture.port('sampling-parameters', 8);
    graph.add(
      new GPUSmolVLM({
        device,
        model: TINY_MODEL,
        tiles: [],
        prompt: Uint32Array.of(3),
        weights: loaded.weights,
        maximumNewTokens: MAXIMUM_NEW_TOKENS,
        output,
        sampling: {parameters: sampling.view}
      })
    );
    // Philox4x32-10 high-bit decisions derived by unsigned 64-bit multiply for
    // counters (5, step, 3, 0x43525331), steps 9 through 12, and keys (seed, 11).
    // After top-k, each of tokens 1 and 2 receives one unit of probability mass.
    const cases = [
      {seed: 127, words: [0x1647da10, 0x9fbd054d, 0x46b748d9, 0xe0d3032a]},
      {seed: 131, words: [0xffb52c98, 0x3b3dda20, 0x2f480d4c, 0x6103a484]}
    ];
    for (const {seed, words} of [...cases, cases[0]]) {
      sampling.buffer.write(
        getGPUNeuralTokenSamplingParameterValues({
          topK: 2,
          seed,
          scenario: 11,
          cell: 5,
          step: 9,
          draw: 3
        })
      );
      fixture.submit();
      const actual = await fixture.read();
      expect(actual.tokens).toEqual(words.map(word => (word < 0x80000000 ? 1 : 2)));
      expect(actual.status).toEqual([4, 0, 0, 1, 0]);
    }
  } finally {
    fixture.destroy();
    loaded.destroy();
  }
}, 60_000);

it('carries a sampled tail across unrolled decode and continuation, then stops at EOS', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const prefill = createFixture(device, 2);
  const continuation = createFixture(device, 1);
  const model = {...TINY_MODEL, vocabularySize: 259, endTokenIds: [258]};
  const prompt = Uint32Array.of(1);
  const weights = createIdentityTransformerWeights(model);
  const embeddings = weights.get('model.text_model.embed_tokens.weight')!;
  const head = weights.get('lm_head.weight')!;
  for (const [channel, [source, destination]] of [
    [1, 257],
    [257, 2],
    [2, 258]
  ].entries()) {
    embeddings[source * model.textWidth + channel] = 1;
    head[destination * model.textWidth + channel] = 1;
  }
  const uploaded = loadSmolVLMWeights(prefill.graph, [makeWeightFixture(weights, model)], model);
  const persistentBuffers = new Map<string, Buffer>();
  function importState(graph: GPUCommandGraph) {
    return createContinuationViews(model, 5, (name, format, length) => {
      let buffer = persistentBuffers.get(name);
      if (!buffer) {
        buffer = createOutputBuffer(device, length);
        persistentBuffers.set(name, buffer);
      }
      return importGraphBuffer(graph, name, buffer, format, length);
    });
  }
  try {
    const samplingParameters = getGPUNeuralTokenSamplingParameterValues({
      seed: 17,
      scenario: 0,
      cell: 0,
      step: 0,
      draw: 0,
      topK: 1
    });
    const initialSampling = prefill.port('sampling', samplingParameters.length);
    const stepSampling = continuation.port('sampling', samplingParameters.length);
    initialSampling.buffer.write(samplingParameters);
    stepSampling.buffer.write(samplingParameters);
    prefill.graph.add(
      new GPUSmolVLM({
        device,
        model,
        prompt,
        tiles: [],
        weights: uploaded.weights,
        continuation: importState(prefill.graph),
        maximumNewTokens: 2,
        output: prefill.output,
        sampling: {parameters: initialSampling.view}
      })
    );
    const producer = new GPUSmolVLMDecodeStep({
      device,
      model,
      weights: uploaded.importToGraph(continuation.graph),
      continuation: importState(continuation.graph),
      output: continuation.output,
      sampling: {parameters: stepSampling.view}
    });
    const continuationNodes = producer.getCommandNodes(continuation.graph);
    const histogramIndex = continuationNodes.findIndex(node =>
      node.id.endsWith('-radix-digit-0-histogram')
    );
    const histogramUse = continuationNodes[histogramIndex]?.resources?.find(
      resource => resource.usage === 'storage-write'
    );
    if (
      !histogramUse ||
      !('buffer' in histogramUse) ||
      !(histogramUse.buffer instanceof GraphDataView)
    ) {
      throw new Error('the delegated radix histogram must expose its destination view');
    }
    // Fill and capture the actual primitive's destination immediately around that node.
    // Downstream gating cannot hide an accidental histogram dispatch after EOS.
    const histogram = histogramUse.buffer;
    const capturedHistogram = continuation.port('first-radix-histogram', histogram.length);
    const seedHistogram = createWGSLKernelNode(continuation.graph, {
      id: 'seed-radix-histogram',
      operation: 'sampler-histogram-test',
      invocationCount: histogram.length,
      bindings: [getWGSLKernelBinding('histogram', histogram, 'read_write')],
      body: 'histogram[histogramOffset + index] = 0xfefefefeu;'
    });
    const captureHistogram = createWGSLKernelNode(continuation.graph, {
      id: 'capture-radix-histogram',
      operation: 'sampler-histogram-test',
      invocationCount: histogram.length,
      bindings: [
        getWGSLKernelBinding('histogram', histogram),
        getWGSLKernelBinding('capturedHistogram', capturedHistogram.view, 'read_write')
      ],
      body: 'capturedHistogram[capturedHistogramOffset + index] = histogram[histogramOffset + index];'
    });
    continuation.graph.add(
      sequenceSmolVLMNodes([
        ...continuationNodes.slice(0, histogramIndex),
        seedHistogram,
        continuationNodes[histogramIndex],
        captureHistogram,
        ...continuationNodes.slice(histogramIndex + 1)
      ])
    );

    // Top-k of one has the same result as the float64 greedy oracle for these unique maxima.
    const expected = referenceGeneration(model, weights, prompt, [], 3).tokens;
    expect(expected).toEqual([257, 2, 258]);
    for (let replay = 0; replay < 2; replay++) {
      prefill.submit();
      expect(await prefill.read()).toEqual({tokens: expected.slice(0, 2), status: [2, 0, 0, 1, 0]});
      continuation.submit();
      expect(await continuation.read()).toEqual({
        tokens: expected.slice(2),
        status: [1, 1, 1, 0, 0]
      });
      const activeHistogram = await readUint32(capturedHistogram.buffer, histogram.length);
      const blockTotals = [0, 0];
      for (const [index, count] of activeHistogram.entries()) blockTotals[index % 2] += count;
      expect(blockTotals).toEqual([256, 3]);
      continuation.submit();
      expect(await continuation.read()).toEqual({tokens: [0xffffffff], status: [0, 1, 1, 0, 0]});
      expect(await readUint32(capturedHistogram.buffer, histogram.length)).toEqual(
        Array(histogram.length).fill(0xfefefefe)
      );
      expect(await readUint32(persistentBuffers.get('count-0')!, 1)).toEqual([3]);
      expect(await readUint32(persistentBuffers.get('continuation-token')!, 1)).toEqual([258]);
    }
  } finally {
    continuation.destroy();
    prefill.destroy();
    uploaded.destroy();
    for (const buffer of persistentBuffers.values()) buffer.destroy();
  }
}, 60_000);

it('continues through checkpoint padding token 2 and clears the tail on an EOS replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, output} = fixture;
  const model = {
    ...TINY_MODEL,
    vocabularySize: SMOLVLM_256M_INSTRUCT.vocabularySize,
    imageTokenId: SMOLVLM_256M_INSTRUCT.imageTokenId,
    endTokenIds: SMOLVLM_256M_INSTRUCT.endTokenIds
  };
  const [endToken] = model.endTokenIds;
  const weights = createIdentityTransformerWeights(model);
  const embeddings = weights.get('model.text_model.embed_tokens.weight')!;
  embeddings[model.textWidth] = 1;
  embeddings[2 * model.textWidth + 1] = 1;
  embeddings[3 * model.textWidth + 2] = 1;
  const head = weights.get('lm_head.weight')!;
  const writableHead = fixture.input('mutable-lm-head', head);
  const tensors = new Map(
    [...weights].map(
      ([name, data]) =>
        [
          name,
          name === 'lm_head.weight' ? writableHead.view : fixture.input(name, data).view
        ] as const
    )
  );
  try {
    graph.add(
      new GPUSmolVLM({
        device,
        model,
        tiles: [],
        prompt: Uint32Array.of(1),
        weights: {tensors},
        maximumNewTokens: MAXIMUM_NEW_TOKENS,
        output
      })
    );
    for (const [first, second, expectedTokens, expectedStatus] of [
      [2, 3, [2, 3, 3, 3], [4, 0, 0, 1, 0]],
      [endToken, 3, [endToken, 0xffffffff, 0xffffffff, 0xffffffff], [1, 1, 1, 0, 0]],
      [2, endToken, [2, endToken, 0xffffffff, 0xffffffff], [2, 1, 1, 0, 0]]
    ] as const) {
      head.fill(0);
      head[first * model.textWidth] = 1;
      head[second * model.textWidth + 1] = 1;
      head[3 * model.textWidth + 2] = 1;
      writableHead.buffer.write(head);
      fixture.submit();
      const actual = await fixture.read();
      expect(actual.tokens).toEqual(expectedTokens);
      expect(actual.status).toEqual(expectedStatus);
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('publishes weight mismatch without entering the model', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, output} = fixture;
  const loaded = loadSmolVLMWeights(graph, [Uint8Array.of(0)], TINY_MODEL);
  try {
    graph.add(
      new GPUSmolVLM({
        device,
        model: TINY_MODEL,
        tiles: [],
        prompt: Uint32Array.of(1),
        weights: loaded.weights,
        maximumNewTokens: MAXIMUM_NEW_TOKENS,
        output
      })
    );
    fixture.submit();
    const actual = await fixture.read();
    expect(actual.tokens).toEqual([0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff]);
    expect(actual.status).toEqual([0, 0, 0, 0, 1]);
  } finally {
    fixture.destroy();
    loaded.destroy();
  }
});
