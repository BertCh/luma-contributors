// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSmolVLM,
  GPUSmolVLMDecodeStep,
  loadSmolVLMWeights,
  SMOLVLM_256M_INSTRUCT,
  type GPUSmolVLMOutput
} from '../../../src/raster-analysis/smolvlm/index';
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
import {SMOLVLM_REVISION, type CheckpointReference} from '../language-checkpoint-reference';
import {createContinuationViews} from './smolvlm-fixtures';

const directory = import.meta.env['VITE_SMOLVLM_WEIGHTS'];

// The longest dot is the 4×4×768 connector projection. Allow four gamma(2n) units
// for upstream block accumulation and the comparison between two float32 implementations.
const ACTIVATION_RELATIVE_LIMIT = 4 * float32DotError(4 * 4 * 768);
// The pinned CPU prefill gives max(sum(abs(weight * hidden))) = 150.101 rounded up.
// Use a ceiling of 151 and four gamma(2n) units for the 576-wide projection. Two
// cover CPU/GPU dot rounding and two budget error from the preceding stages.
const MAXIMUM_LOGIT_ERROR = 4 * float32DotError(SMOLVLM_256M_INSTRUCT.textWidth) * 151;
const ACTIVATIONS = {
  'vision-patch': 'model.vision_model.embeddings.patch_embedding.weight',
  'vision-block-0': 'model.vision_model.encoder.layers.0.mlp.fc2.weight',
  'vision-block-5': 'model.vision_model.encoder.layers.5.mlp.fc2.weight',
  'vision-block-11': 'model.vision_model.encoder.layers.11.mlp.fc2.weight',
  connector: 'model.connector.modality_projection.proj.weight',
  'decoder-first': 'model.text_model.layers.0.mlp.down_proj.weight',
  'decoder-final': 'model.text_model.norm.weight'
} as const;

it.runIf(Boolean(directory))(
  'matches the pinned SmolVLM CPU stages, logits and 16 cached tokens',
  async () => {
    const fixture = openCheckpointDirectory(String(directory));
    const reference = await fixture.json<CheckpointReference>('reference/reference.json');
    const pixels = await fixture.floats('pixels.f32');
    const expectedLogits = await fixture.floats('first-logits.f32');
    const model = SMOLVLM_256M_INSTRUCT;
    expect(reference.greedyTokenIds).toHaveLength(16);
    expect(reference.decodeSteps).toBe(16);
    expect(reference.pixelShape).toEqual([3, model.imageSize, model.imageSize]);
    expect(pixels).toHaveLength(3 * model.imageSize ** 2);
    expect(reference.firstLogitsShape).toEqual([model.vocabularySize]);
    expect(expectedLogits).toHaveLength(model.vocabularySize);

    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const initialGraph = new GPUCommandGraph(device);
    const stepGraph = new GPUCommandGraph(device);
    const buffers = createCheckpointBuffers(device);
    const uploaded = loadSmolVLMWeights(initialGraph, [
      await fixture.weights(SMOLVLM_REVISION, reference)
    ]);
    let initialCommands: ReturnType<typeof initialGraph.compile> | undefined;
    let stepCommands: ReturnType<typeof stepGraph.compile> | undefined;
    try {
      if ('mismatch' in uploaded.weights) throw new Error(uploaded.weights.mismatch.join('\n'));
      const weights = uploaded.weights.tensors;
      const prompt = Uint32Array.from(reference.promptIds);
      const capacity = prompt.length + reference.decodeSteps - 1;
      const state = new Map<string, Buffer>();
      const continuation = (graph: GPUCommandGraph) =>
        createContinuationViews(model, capacity, (name, format, length) => {
          let buffer = state.get(name);
          if (!buffer) {
            buffer = buffers.output(length);
            state.set(name, buffer);
          }
          return buffers.view(graph, name, buffer, format);
        });

      function outputPorts(graph: GPUCommandGraph) {
        const tokenIds = buffers.output();
        const count = buffers.output();
        const output: GPUSmolVLMOutput = {
          tokenIds: buffers.view(graph, 'tokens', tokenIds, 'uint32'),
          status: {
            count: buffers.view(graph, 'count', count, 'uint32'),
            complete: buffers.view(graph, 'complete', buffers.output(), 'uint32'),
            converged: buffers.view(graph, 'converged', buffers.output(), 'uint32'),
            iterationLimitReached: buffers.view(
              graph,
              'iteration-limit',
              buffers.output(),
              'uint32'
            ),
            weightMismatch: buffers.view(graph, 'weight-mismatch', buffers.output(), 'uint32')
          }
        };
        return {output, count, tokenIds};
      }

      const initial = outputPorts(initialGraph);
      const step = outputPorts(stepGraph);
      const prefill = new GPUSmolVLM({
        device,
        prompt,
        tiles: [
          {
            tensor: buffers.view(initialGraph, 'pixels', buffers.input(pixels), 'float32'),
            validity: buffers.view(
              initialGraph,
              'validity',
              buffers.input(new Uint32Array(model.imageSize ** 2).fill(1)),
              'uint32'
            ),
            status: {
              complete: buffers.view(
                initialGraph,
                'image-complete',
                buffers.input(Uint32Array.of(1)),
                'uint32'
              )
            }
          }
        ],
        weights: uploaded.weights,
        continuation: continuation(initialGraph),
        output: initial.output
      });
      const requests = Object.entries(ACTIVATIONS).map(([stage, tensor]) => ({
        stage,
        weight: weights.get(tensor)!,
        sample: reference.activationSamples[stage]
      }));
      const [logits, ...activations] = addCheckpointCaptures(
        initialGraph,
        prefill.getCommandNodes(initialGraph),
        buffers,
        [
          {
            stage: 'first-logits',
            weight: weights.get('lm_head.weight')!,
            sample: {
              shape: reference.firstLogitsShape,
              indices: Array.from(expectedLogits.keys()),
              values: Array.from(expectedLogits)
            }
          },
          ...requests
        ]
      );
      stepGraph.add(
        new GPUSmolVLMDecodeStep({
          device,
          weights: uploaded.importToGraph(stepGraph),
          continuation: continuation(stepGraph),
          output: step.output
        })
      );

      initialCommands = initialGraph.compile();
      submitGraph(device, initialCommands, undefined);
      let maximumActivationError = 0;
      for (const {stage, sample, buffer} of activations) {
        const actual = await readFloat32(buffer);
        expectActivation(stage, actual, sample, ACTIVATION_RELATIVE_LIMIT);
        const difference = sample.values.map((value, index) => actual[index] - value);
        const referenceNorm = Math.max(Math.hypot(...sample.values), Math.sqrt(Number.MIN_VALUE));
        maximumActivationError = Math.max(
          maximumActivationError,
          Math.hypot(...difference) / referenceNorm
        );
      }
      const actualLogits = await readFloat32(logits.buffer);
      const maximumLogitError = expectedLogits.reduce(
        (maximum, value, index) => Math.max(maximum, Math.abs(actualLogits[index] - value)),
        0
      );
      console.info(
        `SmolVLM maximum sampled relative L2 error ${maximumActivationError} (limit ${ACTIVATION_RELATIVE_LIMIT}), ` +
          `maximum absolute first-step logit error ${maximumLogitError} (limit ${MAXIMUM_LOGIT_ERROR})`
      );
      expectFirstLogits(actualLogits, expectedLogits, MAXIMUM_LOGIT_ERROR);
      expect(await readUint32(initial.count), 'prefill emitted one token').toEqual([1]);
      const generated = await readUint32(initial.tokenIds);
      initialCommands.destroy();
      initialCommands = undefined;

      stepCommands = stepGraph.compile();
      for (let position = 1; position < reference.decodeSteps; position++) {
        if (model.endTokenIds.includes(generated[position - 1])) break;
        submitGraph(device, stepCommands, undefined);
        expect(await readUint32(step.count), `cached decode step ${position}`).toEqual([1]);
        generated.push(...(await readUint32(step.tokenIds)));
      }
      expect(generated).toEqual(reference.greedyTokenIds);
    } finally {
      stepCommands?.destroy();
      initialCommands?.destroy();
      uploaded.destroy();
      buffers.destroy();
    }
  },
  300_000
);
