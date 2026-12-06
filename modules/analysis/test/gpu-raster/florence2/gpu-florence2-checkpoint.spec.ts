// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  FLORENCE2_BASE_MODEL,
  GPUFlorence2,
  getFlorence2MemoryRowCount,
  getFlorence2WeightLayout,
  readFlorence2WeightData,
  type Florence2Stage
} from '../../../src/raster-analysis/florence2/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  addCheckpointCaptures,
  createCheckpointBuffers,
  expectActivation,
  expectFirstLogits,
  float32DotError,
  openCheckpointDirectory
} from '../language-checkpoint-browser';
import {
  FLORENCE2_REVISION,
  type ActivationSample,
  type CheckpointReference
} from '../language-checkpoint-reference';

const directory = import.meta.env['VITE_FLORENCE2_WEIGHTS'];
const IMAGE_SIZE = 768;
// The longest dot is channel attention over the first stage's 192×192 pixels.
// Allow four gamma(2n) units for preceding operations and CPU vs. GPU reduction order.
const ACTIVATION_RELATIVE_LIMIT = 4 * float32DotError(192 ** 2);
// The pinned CPU prefill gives max(sum(abs(weight * hidden))) = 26.197 rounded
// up, and the logit bias is zero. Use a ceiling of 27 and four gamma(2n) units
// for the 768-wide projection. Two cover dot rounding and two budget upstream error.
const MAXIMUM_LOGIT_ERROR = 4 * float32DotError(FLORENCE2_BASE_MODEL.width) * 27;
const ENCODE_ACTIVATIONS = {
  'vision-patch': 'vision_tower.convs.0.proj.weight',
  'vision-block-0-0': 'vision_tower.blocks.0.0.channel_block.ffn.fn.net.fc2.weight',
  'vision-block-2-4': 'vision_tower.blocks.2.4.channel_block.ffn.fn.net.fc2.weight',
  'vision-block-3-0': 'vision_tower.blocks.3.0.channel_block.ffn.fn.net.fc2.weight',
  projector: 'image_proj_norm.weight',
  'encoder-block-0': 'language_model.model.encoder.layers.0.final_layer_norm.weight',
  'encoder-block-2': 'language_model.model.encoder.layers.2.final_layer_norm.weight'
} as const;

const DECODE_ACTIVATIONS = {
  'decoder-first': 'language_model.model.decoder.layers.0.final_layer_norm.weight',
  'decoder-final': 'language_model.model.decoder.layers.5.final_layer_norm.weight'
} as const;

it.runIf(Boolean(directory))(
  'matches the pinned Florence-2 CPU stages, logits and 16 cached tokens',
  async () => {
    const fixture = openCheckpointDirectory(String(directory));
    const reference = await fixture.json<CheckpointReference>('reference/reference.json');
    const pixels = await fixture.floats('pixels.f32');
    const expectedLogits = await fixture.floats('first-logits.f32');
    const model = FLORENCE2_BASE_MODEL;
    expect(reference.greedyTokenIds).toHaveLength(16);
    expect(reference.decodeSteps).toBe(16);
    expect(reference.pixelShape).toEqual([3, IMAGE_SIZE, IMAGE_SIZE]);
    expect(pixels).toHaveLength(3 * IMAGE_SIZE ** 2);
    expect(reference.firstLogitsShape).toEqual([model.vocabularySize]);
    expect(expectedLogits).toHaveLength(model.vocabularySize);
    expect(reference.decoderStartToken).toBe(2);
    expect(reference.forcedFirstToken).toBe(0);

    let maximumActivationError = 0;
    function checkActivation(stage: string, actual: readonly number[], sample: ActivationSample) {
      expectActivation(stage, actual, sample, ACTIVATION_RELATIVE_LIMIT);
      const difference = sample.values.map((value, index) => actual[index] - value);
      const referenceNorm = Math.max(Math.hypot(...sample.values), Math.sqrt(Number.MIN_VALUE));
      maximumActivationError = Math.max(
        maximumActivationError,
        Math.hypot(...difference) / referenceNorm
      );
    }

    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const encodeGraph = new GPUCommandGraph(device);
    const decodeGraph = new GPUCommandGraph(device);
    const buffers = createCheckpointBuffers(device);
    const weightBuffers = new Map<string, Buffer>();
    let archive: ArrayBuffer | undefined = await fixture.weights(FLORENCE2_REVISION, reference);
    function uploadWeights(graph: GPUCommandGraph, stage: Florence2Stage) {
      const entries = [];
      for (const {name, values} of readFlorence2WeightData(archive!, stage)) {
        let buffer = weightBuffers.get(name);
        if (!buffer) {
          buffer = buffers.input(values);
          weightBuffers.set(name, buffer);
        }
        entries.push([name, buffers.view(graph, name, buffer, 'float32')] as const);
      }
      return Object.fromEntries(entries);
    }

    let encodeCommands: ReturnType<typeof encodeGraph.compile> | undefined;
    let decodeCommands: ReturnType<typeof decodeGraph.compile> | undefined;
    try {
      const encodeWeights = uploadWeights(encodeGraph, 'encode');
      const prompt = Uint32Array.from(reference.promptIds);
      const memoryWords = getFlorence2MemoryRowCount(IMAGE_SIZE, prompt.length) * model.width;
      const memory = buffers.output(memoryWords);
      const memoryComplete = buffers.output();
      const crossBuffers = Array.from({length: model.decoderLayerCount}, () => ({
        key: buffers.output(memoryWords),
        values: buffers.output(memoryWords)
      }));
      const crossAttention = (graph: GPUCommandGraph) =>
        crossBuffers.map(({key, values}, layer) => ({
          key: buffers.view(graph, `cross-key-${layer}`, key, 'float32'),
          values: buffers.view(graph, `cross-values-${layer}`, values, 'float32')
        }));
      const encode = new GPUFlorence2({
        device,
        stage: 'encode',
        imageSize: IMAGE_SIZE,
        weights: encodeWeights,
        image: {
          tensor: buffers.view(encodeGraph, 'pixels', buffers.input(pixels), 'float32'),
          validity: buffers.view(
            encodeGraph,
            'validity',
            buffers.input(new Uint32Array(IMAGE_SIZE ** 2).fill(1)),
            'uint32'
          ),
          status: {
            complete: buffers.view(
              encodeGraph,
              'image-complete',
              buffers.input(Uint32Array.of(1)),
              'uint32'
            )
          }
        },
        promptTokens: buffers.view(encodeGraph, 'prompt', buffers.input(prompt), 'uint32'),
        output: {
          memory: buffers.view(encodeGraph, 'memory', memory, 'float32'),
          crossAttention: crossAttention(encodeGraph),
          status: {
            complete: buffers.view(encodeGraph, 'memory-complete', memoryComplete, 'uint32')
          }
        }
      });
      const encodeCaptures = addCheckpointCaptures(
        encodeGraph,
        encode.getCommandNodes(encodeGraph),
        buffers,
        Object.entries(ENCODE_ACTIVATIONS).map(([stage, name]) => ({
          stage,
          weight: encodeWeights[name],
          sample: reference.activationSamples[stage]
        }))
      );
      encodeCommands = encodeGraph.compile();
      submitGraph(device, encodeCommands, undefined);
      expect(await readUint32(memoryComplete), 'encoder certificate').toEqual([1]);
      for (const {stage, sample, buffer} of encodeCaptures) {
        checkActivation(stage, await readFloat32(buffer), sample);
      }
      const encoderFinal = reference.activationSamples['encoder-final'];
      expect(encoderFinal.shape.reduce((count, axis) => count * axis, 1)).toBe(memoryWords);
      const memoryValues = await readFloat32(memory);
      checkActivation(
        'encoder-final',
        encoderFinal.indices.map(index => memoryValues[index]),
        encoderFinal
      );
      encodeCommands.destroy();
      encodeCommands = undefined;
      // Cross projections and word shards persist. Release encode-only weights before decoder upload.
      const shared = new Set(
        Object.keys(
          // Decode layout is independent of the encode graph and uses different keys except the shards.
          getFlorence2WeightLayout('decode')
        )
      );
      for (const [name, buffer] of weightBuffers) {
        if (!shared.has(name)) {
          buffers.destroyBuffer(buffer);
          weightBuffers.delete(name);
        }
      }

      const decodeWeights = uploadWeights(decodeGraph, 'decode');
      archive = undefined;
      const token = buffers.input(Uint32Array.of(reference.decoderStartToken!));
      const position = buffers.input(Uint32Array.of(0));
      const logits = buffers.output(model.vocabularySize);
      const nextToken = buffers.output();
      const stepComplete = buffers.output();
      const capacity = reference.decodeSteps;
      const decode = new GPUFlorence2({
        device,
        stage: 'decode',
        cacheCapacity: capacity,
        weights: decodeWeights,
        crossAttention: crossAttention(decodeGraph),
        memoryComplete: buffers.view(decodeGraph, 'memory-complete', memoryComplete, 'uint32'),
        token: buffers.view(decodeGraph, 'input-token', token, 'uint32'),
        position: buffers.view(decodeGraph, 'position', position, 'uint32'),
        output: {
          logits: buffers.view(decodeGraph, 'logits', logits, 'float32'),
          token: buffers.view(decodeGraph, 'next-token', nextToken, 'uint32'),
          status: {
            complete: buffers.view(decodeGraph, 'step-complete', stepComplete, 'uint32')
          },
          cache: Array.from({length: model.decoderLayerCount}, (_, layer) => ({
            key: buffers.view(
              decodeGraph,
              `key-${layer}`,
              buffers.output(capacity * model.width),
              'float32'
            ),
            values: buffers.view(
              decodeGraph,
              `values-${layer}`,
              buffers.output(capacity * model.width),
              'float32'
            )
          }))
        }
      });
      const decodeCaptures = addCheckpointCaptures(
        decodeGraph,
        decode.getCommandNodes(decodeGraph),
        buffers,
        Object.entries(DECODE_ACTIVATIONS).map(([stage, name]) => ({
          stage,
          weight: decodeWeights[name],
          sample: reference.activationSamples[stage]
        }))
      );
      decodeCommands = decodeGraph.compile();
      const generated: number[] = [];
      for (let index = 0; index < capacity; index++) {
        position.write(Uint32Array.of(index));
        submitGraph(device, decodeCommands, undefined);
        expect(await readUint32(stepComplete), `decoder certificate at position ${index}`).toEqual([
          1
        ]);
        const [selected] = await readUint32(nextToken);
        if (index === 0) {
          for (const {stage, sample, buffer} of decodeCaptures) {
            checkActivation(stage, await readFloat32(buffer), sample);
          }
          const actualLogits = await readFloat32(logits);
          const maximumLogitError = expectedLogits.reduce(
            (maximum, value, position) =>
              Math.max(maximum, Math.abs(actualLogits[position] - value)),
            0
          );
          console.info(
            `Florence-2 maximum sampled relative L2 error ${maximumActivationError} (limit ${ACTIVATION_RELATIVE_LIMIT}), ` +
              `maximum absolute first-step logit error ${maximumLogitError} (limit ${MAXIMUM_LOGIT_ERROR})`
          );
          expectFirstLogits(actualLogits, expectedLogits, MAXIMUM_LOGIT_ERROR);
        }
        // The checkpoint generation config forces BOS. The comparison above uses raw logits.
        const emitted = index === 0 ? reference.forcedFirstToken! : selected;
        generated.push(emitted);
        if (emitted === 2) break;
        token.write(Uint32Array.of(emitted));
      }
      expect(generated).toEqual(reference.greedyTokenIds);
    } finally {
      decodeCommands?.destroy();
      encodeCommands?.destroy();
      buffers.destroy();
    }
  },
  600_000
);
