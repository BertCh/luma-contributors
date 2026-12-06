// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  BytePairTokenizer,
  getFlorence2BaseAddedTokens,
  type BytePairAddedToken
} from '../../../src/analysis-core/neural-kernels/tokenizer/index';
import {
  decodeFlorence2Boxes,
  FLORENCE2_BASE_MODEL,
  GPUFlorence2,
  getFlorence2MemoryRowCount,
  getFlorence2WeightLayout,
  readFlorence2WeightData,
  selectFlorence2GenerationToken,
  type Florence2Stage
} from '../../../src/raster-analysis/florence2/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {createCheckpointBuffers, openCheckpointDirectory} from '../language-checkpoint-browser';
import {FLORENCE2_REVISION, type CheckpointReference} from '../language-checkpoint-reference';

const directory = import.meta.env['VITE_FLORENCE2_WEIGHTS'];
const IMAGE_SIZE = 768;

// Pinned PyTorch generate() on the staged chart, num_beams=1, no_repeat_ngram_size=3,
// max_new_tokens=16, forced BOS=0 and forced EOS=2. The initial decoder input is omitted.
const EXPECTED_TOKENS = [
  0, 250, 1275, 7922, 50793, 50293, 51011, 50511, 260, 8978, 45140, 50793, 50293, 51010, 50511, 2
];

it.runIf(Boolean(directory))(
  'matches pinned single-beam Florence generation with trigram blocking and final EOS',
  async () => {
    const fixture = openCheckpointDirectory(String(directory));
    const reference = await fixture.json<CheckpointReference>('reference/reference.json');
    const pixels = await fixture.floats('pixels.f32');
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const encoderGraph = new GPUCommandGraph(device);
    const decoderGraph = new GPUCommandGraph(device);
    const buffers = createCheckpointBuffers(device);
    const model = FLORENCE2_BASE_MODEL;
    const weights = new Map<string, Buffer>();
    let archive: ArrayBuffer | undefined = await fixture.weights(FLORENCE2_REVISION, reference);
    function importWeights(graph: GPUCommandGraph, stage: Florence2Stage) {
      return Object.fromEntries(
        Array.from(readFlorence2WeightData(archive!, stage), ({name, values}) => {
          let buffer = weights.get(name);
          if (!buffer) {
            buffer = buffers.input(values);
            weights.set(name, buffer);
          }
          return [name, buffers.view(graph, name, buffer, 'float32')];
        })
      );
    }
    const prompt = Uint32Array.from(reference.promptIds);
    const memoryWords = getFlorence2MemoryRowCount(IMAGE_SIZE, prompt.length) * model.width;
    const memoryComplete = buffers.output();
    const crossBuffers = Array.from({length: model.decoderLayerCount}, () => ({
      key: buffers.output(memoryWords),
      values: buffers.output(memoryWords)
    }));
    const crossAttention = (graph: GPUCommandGraph) =>
      crossBuffers.map(({key, values}, layer) => ({
        key: buffers.view(graph, `cross-key-${layer}`, key, 'float32'),
        values: buffers.view(graph, `cross-value-${layer}`, values, 'float32')
      }));
    let encoderCommands: ReturnType<typeof encoderGraph.compile> | undefined;
    let decoderCommands: ReturnType<typeof decoderGraph.compile> | undefined;
    try {
      encoderGraph.add(
        new GPUFlorence2({
          device,
          stage: 'encode',
          imageSize: IMAGE_SIZE,
          weights: importWeights(encoderGraph, 'encode'),
          image: {
            tensor: buffers.view(encoderGraph, 'pixels', buffers.input(pixels), 'float32'),
            validity: buffers.view(
              encoderGraph,
              'pixel-validity',
              buffers.input(new Uint32Array(IMAGE_SIZE ** 2).fill(1)),
              'uint32'
            ),
            status: {
              complete: buffers.view(
                encoderGraph,
                'image-complete',
                buffers.input(Uint32Array.of(1)),
                'uint32'
              )
            }
          },
          promptTokens: buffers.view(encoderGraph, 'prompt', buffers.input(prompt), 'uint32'),
          output: {
            memory: buffers.view(
              encoderGraph,
              'encoder-memory',
              buffers.output(memoryWords),
              'float32'
            ),
            crossAttention: crossAttention(encoderGraph),
            status: {
              complete: buffers.view(encoderGraph, 'memory-complete', memoryComplete, 'uint32')
            }
          }
        })
      );
      encoderCommands = encoderGraph.compile();
      submitGraph(device, encoderCommands);
      expect(await readUint32(memoryComplete)).toEqual([1]);
      encoderCommands.destroy();
      encoderCommands = undefined;

      // Release encoder-only weights before allocating the decoder. Keep tied word shards.
      const decodeLayout = getFlorence2WeightLayout('decode');
      for (const [name, buffer] of weights) {
        if (!Object.hasOwn(decodeLayout, name)) {
          weights.delete(name);
          buffers.destroyBuffer(buffer);
        }
      }
      const decoderWeights = importWeights(decoderGraph, 'decode');
      archive = undefined;
      const capacity = 16;
      const token = buffers.input(Uint32Array.of(2));
      const position = buffers.input(Uint32Array.of(0));
      const logits = buffers.output(model.vocabularySize);
      const complete = buffers.output();
      const nextToken = buffers.output();
      decoderGraph.add(
        new GPUFlorence2({
          device,
          stage: 'decode',
          cacheCapacity: capacity,
          weights: decoderWeights,
          crossAttention: crossAttention(decoderGraph),
          memoryComplete: buffers.view(decoderGraph, 'memory-complete', memoryComplete, 'uint32'),
          token: buffers.view(decoderGraph, 'token', token, 'uint32'),
          position: buffers.view(decoderGraph, 'position', position, 'uint32'),
          output: {
            logits: buffers.view(decoderGraph, 'logits', logits, 'float32'),
            token: buffers.view(decoderGraph, 'raw-next-token', nextToken, 'uint32'),
            status: {complete: buffers.view(decoderGraph, 'step-complete', complete, 'uint32')},
            cache: Array.from({length: model.decoderLayerCount}, (_, layer) => ({
              key: buffers.view(
                decoderGraph,
                `key-${layer}`,
                buffers.output(capacity * model.width),
                'float32'
              ),
              values: buffers.view(
                decoderGraph,
                `values-${layer}`,
                buffers.output(capacity * model.width),
                'float32'
              )
            }))
          }
        })
      );
      decoderCommands = decoderGraph.compile();
      const prefix = [2];
      const options = {maximumNewTokens: capacity, noRepeatNgramSize: 3, forceEndToken: true};
      for (let step = 0; step < capacity; step++) {
        position.write(Uint32Array.of(step));
        submitGraph(device, decoderCommands);
        expect(await readUint32(complete), `decoder certificate at position ${step}`).toEqual([1]);
        const emitted =
          step === 0
            ? 0
            : selectFlorence2GenerationToken(await readFloat32(logits), prefix, options);
        if (step === 13) expect(await readUint32(nextToken)).toEqual([51011]);
        expect(emitted, `emission at position ${step}`).toBe(EXPECTED_TOKENS[step]);
        prefix.push(emitted);
        if (emitted === 2) break;
        token.write(Uint32Array.of(emitted));
      }
      const emitted = prefix.slice(1);
      expect(emitted).toEqual(EXPECTED_TOKENS);
      const metadata = await fixture.json<
        Record<string, unknown> & {added_tokens?: BytePairAddedToken[]}
      >('tokenizer.json');
      const tokenizer = new BytePairTokenizer({
        ...metadata,
        added_tokens: [...(metadata.added_tokens ?? []), ...getFlorence2BaseAddedTokens()]
      });
      const size = {width: 96, height: 96};
      const constrained = decodeFlorence2Boxes(
        tokenizer,
        '<CAPTION_TO_PHRASE_GROUNDING>',
        emitted,
        size
      );
      const raw = decodeFlorence2Boxes(
        tokenizer,
        '<CAPTION_TO_PHRASE_GROUNDING>',
        reference.greedyTokenIds,
        size
      );
      expect(constrained.status).toEqual({complete: 1, invalidCount: 0});
      expect(raw.status).toEqual({complete: 0, invalidCount: 1});
      // The right coordinate is (bin + 0.5) * 96 / 1000 - 0.5, with bin 741 or 742.
      // Two ULPs at this magnitude cover division, multiplication and subtraction.
      expect(Math.abs(constrained.boxes[1].box[2] - 70.684)).toBeLessThanOrEqual(2 ** -45);
      expect(Math.abs(raw.boxes[1].box[2] - 70.78)).toBeLessThanOrEqual(2 ** -45);
    } finally {
      decoderCommands?.destroy();
      encoderCommands?.destroy();
      buffers.destroy();
    }
  },
  // This real-checkpoint fixture streams the 463 MB archive and compiles the full 768-pixel graph.
  120_000
);
