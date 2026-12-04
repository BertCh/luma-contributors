// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUAnalysisModelCapability} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/index';
import {planSAM2Encoder} from '../../../src/raster-analysis/segment-anything-2/sam2-encoder';
import {
  getSAM2CommandNodes,
  SAM2Program
} from '../../../src/raster-analysis/segment-anything-2/sam2-program';
import {planSAM2VideoFrame} from '../../../src/raster-analysis/segment-anything-2/sam2-video-frame';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats} from '../../spatial-test-utils';
import {TEST_GRID, TEST_MODEL} from '../../gpu-raster/segment-anything-2/sam2-fixture';

function isolateKernel(plan: SAM2Program, name: string) {
  const step = plan.steps.find(candidate => candidate.kind === 'kernel' && candidate.name === name);
  if (!step || step.kind !== 'kernel') throw new Error(`Missing SAM 2 kernel ${name}`);
  const program = new SAM2Program();
  program.steps.push(step);
  return {step, program};
}

it('adds the nonzero no-memory vector once when wiring the video encoder to a fresh SAM 2 prompt', async () => {
  const image = getGPUAnalysisModelCapability('GPUImageSegmentAnything2');
  const video = getGPUAnalysisModelCapability({
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPUVideoSegmentAnything2'
  });
  const imageOutput = image?.routes?.['encodeImage'].output.find(port => port.port === 'embedding');
  const videoOutput = image?.routes?.['encodeVideo'].output.find(port => port.port === 'embedding');
  const imageInput = image?.routes?.['decode'].input.find(
    port => port.port === 'features.embedding'
  );
  const videoInput = video?.input.find(port => port.port === 'features.embedding');
  expect(imageOutput?.featureSemantic).toBe('sam2-image-no-memory');
  expect(videoInput?.featureSemantic).toBe('sam2-video-raw');
  expect(imageOutput?.featureSemantic).toBe(imageInput?.featureSemantic);
  expect(videoOutput?.featureSemantic).toBe(videoInput?.featureSemantic);

  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const width = TEST_MODEL.channels;
  const noMemory = Float32Array.from({length: width}, (_, channel) =>
    channel % 2 === 0 ? 0.25 : -0.5
  );
  function noMemoryWeights(plan: SAM2Program) {
    const weight = plan.weights.get('no_mem_embed');
    if (!weight) throw new Error('Missing SAM 2 no-memory tensor');
    const values = new Float32Array(plan.weightTensor(weight).length);
    values.set(noMemory, weight.offset);
    return view('float32', values).view;
  }

  try {
    const videoPrompt = planSAM2VideoFrame(
      TEST_MODEL,
      TEST_GRID,
      {
        stage: 'initialize',
        memoryCapacity: 1,
        pointCount: 1,
        hasBox: false,
        hasMask: false
      },
      4,
      2
    );
    const prompt = isolateKernel(videoPrompt, 'video-initial-embedding');
    const promptWeights = noMemoryWeights(videoPrompt);

    const results = (['video', 'image'] as const).map(mode => {
      const plan = planSAM2Encoder(
        TEST_MODEL,
        TEST_GRID,
        [false, false, false],
        mode === 'image' ? undefined : 'video'
      );
      const encode = isolateKernel(plan, 'initial-image-embedding');
      const coarse = encode.step.reads['coarse'];
      const lateral = encode.step.reads['lateral'];
      const embedding = encode.step.writes['embedding'];
      const encoded = view('float32', new Float32Array(embedding.length));
      const encodeBindings = {
        [coarse.name]: view('float32', new Float32Array(coarse.length)).view,
        [lateral.name]: view('float32', new Float32Array(lateral.length).fill(1)).view,
        [embedding.name]: encoded.view
      };
      if (mode === 'image')
        encodeBindings[encode.step.reads['weights'].name] = noMemoryWeights(plan);
      graph.add(
        getSAM2CommandNodes(graph, `handoff-encode-${mode}`, device, encode.program, encodeBindings)
      );

      const conditioned = prompt.step.writes['conditioned'];
      const result = view('float32', new Float32Array(conditioned.length));
      graph.add(
        getSAM2CommandNodes(graph, `handoff-prompt-${mode}`, device, prompt.program, {
          [prompt.step.reads['vision'].name]: encoded.view,
          [prompt.step.reads['weights'].name]: promptWeights,
          [conditioned.name]: result.view
        })
      );
      return result;
    });

    await fixture.run();
    const rawHandoff = await readFloats(results[0].buffer);
    const imageHandoff = await readFloats(results[1].buffer);
    expect(rawHandoff).toEqual(
      Array.from({length: 64}, (_, index) => (index % 2 === 0 ? 1.25 : 0.5))
    );
    expect(imageHandoff).toEqual(
      Array.from({length: 64}, (_, index) => (index % 2 === 0 ? 1.5 : 0))
    );
  } finally {
    fixture.destroy();
  }
});
