// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  mobileSAMPort,
  type MobileSAMBindings
} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {planSAM2Encoder} from '../../../src/raster-analysis/segment-anything-2/sam2-encoder';
import {
  publishSAM2Completion,
  publishSAM2Tensor
} from '../../../src/raster-analysis/segment-anything-2/sam2-kernels';
import {getSAM2FeatureSizes} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {
  getSAM2CommandNodes,
  preflightSAM2Program,
  SAM2Program
} from '../../../src/raster-analysis/segment-anything-2/sam2-program';
import {planSAM2VideoFrame} from '../../../src/raster-analysis/segment-anything-2/sam2-video-frame';
import {getSAM2VideoFrameParameterValues} from '../../../src/raster-analysis/segment-anything-2/sam2-video-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  getEncoderFixtureWeights,
  packFixtureGroups,
  TEST_GRID,
  TEST_MODEL,
  TEST_RED
} from './sam2-fixture';
import {
  getVideoTestWeights,
  videoFrameReference,
  videoTestEmbedding,
  VIDEO_TEST_CAPACITY,
  VIDEO_TEST_MEMORY_CHANNELS,
  VIDEO_TEST_MEMORY_DEPTH,
  VIDEO_TEST_MODEL,
  VIDEO_TEST_ROWS,
  VIDEO_TEST_SLOT_LENGTH
} from './sam2-video-reference';

function expectClose(actual: readonly number[], expected: readonly number[], tolerance = 0.002) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThan(tolerance);
  }
}

it('propagates two frames from a prompt and commits only valid memory', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers: Buffer[] = [];
  const compiled: ReturnType<GPUCommandGraph['compile']>[] = [];
  const input = (words: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, words);
    buffers.push(buffer);
    return buffer;
  };
  const output = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  try {
    const embeddings = VIDEO_TEST_ROWS.map(videoTestEmbedding);
    const embedding = input(embeddings[0]);
    const parameters = input(getSAM2VideoFrameParameterValues(10, 17, 3));
    const setFrame = (frameIndex: number, objectId: number, totalVideoFrames = 3) =>
      parameters.write(getSAM2VideoFrameParameterValues(frameIndex, objectId, totalVideoFrames));
    const featuresComplete = input(Uint32Array.of(1));
    const coordinates = input(Float32Array.of(0, 0));
    const labels = input(Uint32Array.of(1));
    const memory = output(VIDEO_TEST_CAPACITY * VIDEO_TEST_SLOT_LENGTH);
    memory.write(
      Float32Array.from({length: VIDEO_TEST_CAPACITY * VIDEO_TEST_SLOT_LENGTH}, () => 61)
    );
    const memoryState = output(3);
    memoryState.write(Uint32Array.of(0, 0, 0));
    const lowLogits = output(64);
    const gridLogits = output(6);
    const iou = output(1);
    const objectScore = output(1);
    const complete = output(1);
    const overflow = output(1);
    const inputIncomplete = output(1);
    const pointerAge = output(1);

    const build = (stage: 'initialize' | 'track', pointCount = stage === 'initialize' ? 1 : 0) => {
      const graph = new GPUCommandGraph(device);
      const bind = <Format extends 'float32' | 'uint32'>(
        name: string,
        buffer: Buffer,
        format: Format
      ) =>
        graph.createDataView(
          graph.importBuffer(
            {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
            buffer
          ),
          {format, length: buffer.byteLength / 4}
        );
      const program = planSAM2VideoFrame(
        VIDEO_TEST_MODEL,
        TEST_GRID,
        {
          stage,
          memoryCapacity: VIDEO_TEST_CAPACITY,
          pointCount,
          hasBox: false,
          hasMask: false
        },
        VIDEO_TEST_MEMORY_CHANNELS,
        VIDEO_TEST_MEMORY_DEPTH
      );
      const binding: MobileSAMBindings = {
        'features.embedding': bind('embedding', embedding, 'float32'),
        'features.highResolutionFeatures[0]': bind('fine', input(new Float32Array(128)), 'float32'),
        'features.highResolutionFeatures[1]': bind(
          'middle',
          input(new Float32Array(64)),
          'float32'
        ),
        'features.status.complete': bind('features-complete', featuresComplete, 'uint32'),
        parameters: bind('parameters', parameters, 'uint32'),
        memory: bind('memory', memory, 'float32'),
        memoryState: bind('memory-state', memoryState, 'uint32'),
        'output.lowResolutionLogits': bind('native-logits', lowLogits, 'float32'),
        'output.maskLogits': bind('grid-logits', gridLogits, 'float32'),
        'output.iou': bind('iou', iou, 'float32'),
        'output.objectScoreLogit': bind('object-score', objectScore, 'float32'),
        'output.status.complete': bind('complete', complete, 'uint32'),
        'output.status.overflow': bind('overflow', overflow, 'uint32'),
        'output.status.inputIncomplete': bind('input-incomplete', inputIncomplete, 'uint32')
      };
      if (stage === 'initialize') {
        const pointCoordinates =
          pointCount === 1 ? coordinates : input(Float32Array.of(0, 0, 1, 0));
        const pointLabels = pointCount === 1 ? labels : input(Uint32Array.of(1, 1));
        binding['points.coordinates'] = bind('coordinates', pointCoordinates, 'float32');
        binding['points.labels'] = bind('labels', pointLabels, 'uint32');
      } else {
        const ageTensor = program.scratch.find(tensor => tensor.name === 'pointer-time-sine')!;
        const age = mobileSAMPort('firstPointerAge', 1, 'float32');
        binding['firstPointerAge'] = bind('pointer-age', pointerAge, 'float32');
        program.kernel(
          'observe-pointer-age',
          {ageTensor},
          {age},
          1,
          /* wgsl */ `
          age[ageOffset] = ageTensor[ageTensorOffset];
        `
        );
      }
      const weights = Object.fromEntries(
        Object.entries(packFixtureGroups(program, getVideoTestWeights(stage === 'initialize'))).map(
          ([name, data]) => [name, input(data)]
        )
      );
      for (const [name, buffer] of Object.entries(weights))
        binding[name] = bind(name, buffer, 'float32');
      preflightSAM2Program(stage, device, program, binding);
      const nodes = getSAM2CommandNodes(graph, stage, device, program, binding);
      expect(nodes.length).toBeLessThanOrEqual(program.estimatedCommandNodeCount);
      graph.add({getCommandNodes: () => nodes});
      const executable = graph.compile();
      compiled.push(executable);
      return {
        run: () => submitGraph(device, executable),
        setWeight(name: string, value: number) {
          const weight = program.weights.get(name)!;
          weights[`weights.${weight.group}`].write(Float32Array.of(value), 4 * weight.offset);
        }
      };
    };

    const prompt = build('initialize');
    const propagate = build('track');
    const seed = videoFrameReference(embeddings[0], [], TEST_GRID, {clicked: true});
    const second = videoFrameReference(embeddings[1], [seed.memory], TEST_GRID, {
      totalVideoFrames: 3
    });
    const third = videoFrameReference(embeddings[2], [seed.memory, second.memory], TEST_GRID, {
      totalVideoFrames: 3
    });
    async function readResult() {
      return {
        status: [
          (await readUint32(complete))[0],
          (await readUint32(overflow))[0],
          (await readUint32(inputIncomplete))[0]
        ],
        state: await readUint32(memoryState),
        memory: await readFloat32(memory),
        low: await readFloat32(lowLogits),
        grid: await readFloat32(gridLogits),
        prediction: [(await readFloat32(iou))[0], (await readFloat32(objectScore))[0]]
      };
    }
    function expectFrame(result: Awaited<ReturnType<typeof readResult>>, reference: typeof seed) {
      expect(result.status).toEqual([1, 0, 0]);
      expectClose(result.low, reference.lowLogits);
      expectClose(result.grid, reference.gridLogits);
      expectClose(result.prediction, [reference.iou, reference.objectScore]);
    }
    function expectRefusal(
      result: Awaited<ReturnType<typeof readResult>>,
      committed: Awaited<ReturnType<typeof readResult>>,
      status: number[]
    ) {
      expect(result.status).toEqual(status);
      expect(result.state).toEqual(committed.state);
      expect(result.memory).toEqual(committed.memory);
      expect([...result.low, ...result.grid, ...result.prediction].every(Number.isNaN)).toBe(true);
    }

    propagate.run();
    const empty = await readResult();
    expect(empty.state).toEqual([0, 0, 0]);
    expect(empty.memory).toEqual(Array(96).fill(61));
    expect(empty.status).toEqual([0, 0, 0]);

    prompt.run();
    const firstResult = await readResult();
    expectFrame(firstResult, seed);
    expect(firstResult.state).toEqual([1, 10, 17]);
    expectClose(firstResult.memory.slice(0, 32), seed.packed);
    expect(firstResult.memory.slice(32)).toEqual(Array(64).fill(61));

    embedding.write(embeddings[1]);
    setFrame(12, 17);
    propagate.run();
    expectRefusal(await readResult(), firstResult, [0, 0, 0]);
    setFrame(11, 18);
    propagate.run();
    expectRefusal(await readResult(), firstResult, [0, 0, 0]);
    setFrame(10, 17);
    propagate.run();
    expectRefusal(await readResult(), firstResult, [0, 0, 0]);

    setFrame(11, 17);
    featuresComplete.write(Uint32Array.of(0));
    propagate.run();
    expectRefusal(await readResult(), firstResult, [0, 0, 1]);
    featuresComplete.write(Uint32Array.of(1));
    const memoryBias = 'memory_encoder.out_proj.bias';
    propagate.setWeight(memoryBias, Infinity);
    propagate.run();
    expectRefusal(await readResult(), firstResult, [0, 0, 0]);
    propagate.setWeight(memoryBias, 0);
    propagate.run();
    const secondResult = await readResult();
    expectFrame(secondResult, second);
    expect((await readFloat32(pointerAge))[0]).toBeCloseTo(0.47942554, 6);
    expect(secondResult.state).toEqual([2, 11, 17]);
    expect(secondResult.memory.slice(0, 32)).toEqual(firstResult.memory.slice(0, 32));
    expectClose(secondResult.memory.slice(32, 64), second.packed);
    expect(secondResult.memory.slice(64)).toEqual(Array(32).fill(61));

    embedding.write(embeddings[2]);
    setFrame(12, 17);
    propagate.run();
    const thirdResult = await readResult();
    expectFrame(thirdResult, third);
    expect(thirdResult.state).toEqual([3, 12, 17]);
    expect(thirdResult.memory.slice(0, 64)).toEqual(secondResult.memory.slice(0, 64));
    expectClose(thirdResult.memory.slice(64), third.packed);
    setFrame(13, 17);
    propagate.run();
    expectRefusal(await readResult(), thirdResult, [0, 1, 0]);

    // A malformed prompt leaves even a full bank intact. Successful initialization reuses it.
    setFrame(5, 19);
    labels.write(Uint32Array.of(2));
    prompt.run();
    expectRefusal(await readResult(), thirdResult, [0, 0, 0]);
    labels.write(Uint32Array.of(1));
    prompt.setWeight('mask_decoder.pred_obj_score_head.layers.2.bias', 0);
    prompt.run();
    const reinitialized = await readResult();
    const occluded = videoFrameReference(embeddings[2], [], TEST_GRID, {
      clicked: true,
      objectScore: 0
    });
    expectFrame(reinitialized, occluded);
    expect(reinitialized.state).toEqual([1, 5, 19]);
    expectClose(reinitialized.memory.slice(0, 32), occluded.packed);
    expect(reinitialized.memory.slice(32)).toEqual(thirdResult.memory.slice(32));

    const twoClicks = build('initialize', 2);
    // This gives mask zero values strictly between -0.05 and +0.05. Candidate two wins on IoU.
    twoClicks.setWeight('mask_decoder.output_hypernetworks_mlps.0.layers.2.bias', 0.01);
    setFrame(6, 21, 8);
    twoClicks.run();
    const fallback = await readResult();
    const expectedFallback = videoFrameReference(embeddings[2], [], TEST_GRID, {
      clicked: true,
      pointerToken: 0
    });
    expectFrame(fallback, expectedFallback);
    expect(fallback.state).toEqual([1, 6, 21]);
    expectClose(fallback.memory.slice(0, 32), expectedFallback.packed);
    // Reuse the same three-slot bank for a longer clip. Its pointer divisor is seven.
    setFrame(7, 21, 8);
    propagate.run();
    const trackedLongClip = await readResult();
    expect(trackedLongClip.status).toEqual([1, 0, 0]);
    expect((await readFloat32(pointerAge))[0]).toBeCloseTo(Math.sin(1 / 7), 6);

    // Clearing just the count makes retained history unreachable until initialization.
    memoryState.write(Uint32Array.of(0));
    setFrame(8, 21, 8);
    propagate.run();
    expectRefusal(await readResult(), {...trackedLongClip, state: [0, 7, 21]}, [0, 0, 0]);

    // A known clip length counts from the prompt, even when its frame index is nonzero.
    prompt.setWeight('mask_decoder.pred_obj_score_head.layers.2.bias', 2);
    setFrame(10, 17, 1);
    prompt.run();
    const oneFrame = await readResult();
    expect(oneFrame.status).toEqual([1, 0, 0]);
    expect(oneFrame.state).toEqual([1, 10, 17]);
    const bankWords = await readUint32(memory);
    setFrame(11, 17, 1);
    propagate.run();
    expectRefusal(await readResult(), oneFrame, [0, 0, 0]);
    expect(await readUint32(memory)).toEqual(bankWords);
    expect(await readUint32(memoryState)).toEqual([1, 10, 17]);
    expect((await readFloat32(pointerAge))[0]).toBeCloseTo(0, 6);
  } finally {
    for (const executable of compiled) executable.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 120_000);

it('reduces certificates across masked attention chunks, including a failing tail row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const producers = [true, false].map(validTail => {
      const name = validTail ? 'valid-chunks' : 'invalid-chunks';
      const program = new SAM2Program();
      const values = program.attention(
        'chunked-attention',
        {windowCount: 1, headCount: 1, queryCount: 3, keyCount: 3, headWidth: 1},
        mobileSAMPort('query', 3, 'float32'),
        mobileSAMPort('key', 3, 'float32'),
        mobileSAMPort('values', 3, 'float32'),
        {queryChunkRows: 2, mask: mobileSAMPort('mask', 3, 'float32')}
      );
      const [certificate] = program.attentionCompletes;
      publishSAM2Tensor(program, 'output.values', values, certificate);
      publishSAM2Completion(program, certificate);
      const bindings = {
        query: harness.floats([2, 0, validTail ? -2 : NaN]),
        key: harness.floats([1, 99, -1]),
        values: harness.floats([4, 100, 0]),
        mask: harness.floats([0, -Infinity, 0]),
        'output.values': harness.output(name, 'float32', 3),
        'output.status.complete': harness.output(`${name}-complete`, 'uint32', 1)
      };
      return {
        getCommandNodes: (graph: GPUCommandGraph) =>
          getSAM2CommandNodes(graph, name, device, program, bindings)
      };
    });
    const result = await harness.run(producers);
    expect(result['valid-chunks-complete']).toEqual([1]);
    expectClose(result['valid-chunks'], [4 / (1 + Math.exp(-4)), 2, 4 / (1 + Math.exp(4))]);
    expect(result['invalid-chunks-complete']).toEqual([0]);
    expect(result['invalid-chunks']).toEqual([NaN, NaN, NaN]);
  } finally {
    harness.destroy();
  }
}, 120_000);

it('adds the learned no-memory vector only to the default image embedding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const sizes = getSAM2FeatureSizes(TEST_MODEL);
  try {
    const red = harness.floats(TEST_RED);
    const green = harness.floats([0, 0, 0, 0, 0, 0]);
    const blue = harness.floats([0, 0, 0, 0, 0, 0]);
    const producers = (['image-default', 'video'] as const).map(mode => {
      const program = planSAM2Encoder(
        TEST_MODEL,
        TEST_GRID,
        [false, false, false],
        mode === 'video' ? mode : undefined
      );
      const weights = Object.fromEntries(
        Object.entries(packFixtureGroups(program, getEncoderFixtureWeights())).map(
          ([name, values]) => [name, harness.floats(values)]
        )
      );
      const bindings = {
        ...weights,
        red,
        green,
        blue,
        'output.embedding': harness.output(`${mode}-embedding`, 'float32', sizes.embedding),
        'output.highResolutionFeatures[0]': harness.output(
          `${mode}-fine`,
          'float32',
          sizes.highResolutionFeatures[0]
        ),
        'output.highResolutionFeatures[1]': harness.output(
          `${mode}-middle`,
          'float32',
          sizes.highResolutionFeatures[1]
        ),
        'output.status.complete': harness.output(`${mode}-complete`, 'uint32', 1)
      };
      return {
        getCommandNodes: (graph: GPUCommandGraph) =>
          getSAM2CommandNodes(graph, mode, device, program, bindings)
      };
    });
    const result = await harness.run(producers);
    expect(result['video-complete']).toEqual([1]);
    expect(result['image-default-complete']).toEqual([1]);
    expect(result['video-fine']).toEqual(result['image-default-fine']);
    expect(result['video-middle']).toEqual(result['image-default-middle']);
    expect(
      result['video-embedding'].map((value, index) =>
        index % TEST_MODEL.channels === 0 ? value + 0.25 : value
      )
    ).toEqual(result['image-default-embedding']);
  } finally {
    harness.destroy();
  }
}, 120_000);
