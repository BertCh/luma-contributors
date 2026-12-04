// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getSAM2FeatureSizes} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {
  getSAM2CommandNodes,
  preflightSAM2Program
} from '../../../src/raster-analysis/segment-anything-2/sam2-program';
import {planSAM2VideoFrame} from '../../../src/raster-analysis/segment-anything-2/sam2-video-frame';
import {getSAM2VideoFrameParameterValues} from '../../../src/raster-analysis/segment-anything-2/sam2-video-parameters';
import {
  mobileSAMPort,
  type MobileSAMBindings
} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  BINARY_DECODER_OBJECT_SCORE,
  BINARY_TEST_GRID,
  BINARY_TEST_SIDE,
  binaryMaskFrameReference,
  createBinaryTestMask,
  getBinaryTestWeights
} from './sam2-video-binary-reference';
import {packFixtureGroups} from './sam2-fixture';
import {
  VIDEO_TEST_CAPACITY,
  VIDEO_TEST_MEMORY_CHANNELS,
  VIDEO_TEST_MEMORY_DEPTH,
  VIDEO_TEST_MODEL,
  VIDEO_TEST_ROWS,
  VIDEO_TEST_SLOT_LENGTH,
  videoFrameReference,
  videoTestEmbedding
} from './sam2-video-reference';

function expectClose(actual: number[], expected: number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  expect(actual.every(Number.isFinite)).toBe(true);
  const maximumError = Math.max(...actual.map((value, index) => Math.abs(value - expected[index])));
  expect(maximumError).toBeLessThanOrEqual(tolerance);
}

it('commits a supplied SAM 2 mask and its pointer, propagates from them, and retries without losing the bank', async () => {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice);
  const device = availableDevice;
  const buffers: Buffer[] = [];
  const compiled: ReturnType<GPUCommandGraph['compile']>[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const output = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };

  try {
    const firstEmbedding = videoTestEmbedding(VIDEO_TEST_ROWS[0]);
    const nextEmbedding = videoTestEmbedding(VIDEO_TEST_ROWS[1]);
    const embedding = input(firstEmbedding);
    const binaryMask = input(createBinaryTestMask('empty'));
    const coordinates = input(Float32Array.of(0, 0));
    const labels = input(Uint32Array.of(1));
    const featureSizes = getSAM2FeatureSizes(VIDEO_TEST_MODEL);
    const fine = input(new Float32Array(featureSizes.highResolutionFeatures[0]));
    const middle = input(new Float32Array(featureSizes.highResolutionFeatures[1]));
    const parameters = input(getSAM2VideoFrameParameterValues(10, 17, 3));
    const featuresComplete = input(Uint32Array.of(1));
    const setFrame = (frameIndex: number, objectId: number) =>
      parameters.write(getSAM2VideoFrameParameterValues(frameIndex, objectId, 3));
    const createFrameBuffers = (grid: typeof BINARY_TEST_GRID) => ({
      memory: output(VIDEO_TEST_CAPACITY * VIDEO_TEST_SLOT_LENGTH),
      memoryState: output(3),
      lowLogits: output((BINARY_TEST_SIDE / 4) ** 2),
      gridLogits: output(grid.width * grid.height),
      iou: output(1),
      objectScore: output(1),
      complete: output(1),
      overflow: output(1),
      inputIncomplete: output(1)
    });
    const frameBuffers = createFrameBuffers(BINARY_TEST_GRID);
    const {
      memory,
      memoryState,
      lowLogits,
      gridLogits,
      iou,
      objectScore,
      complete,
      overflow,
      inputIncomplete
    } = frameBuffers;
    memory.write(new Float32Array(VIDEO_TEST_CAPACITY * VIDEO_TEST_SLOT_LENGTH).fill(61));
    const untouchedWords = await readUint32(memory);
    memoryState.write(Uint32Array.of(2, 9, 16));
    const observedCanvas = output(BINARY_TEST_SIDE ** 2);
    const discardedMaskInvalid = output(1);

    function build(
      stage: 'initialize' | 'track',
      inputMode?: 'binary-mask' | 'decoder',
      destinations = frameBuffers,
      grid = BINARY_TEST_GRID,
      coefficients = getBinaryTestWeights(stage)
    ) {
      const graph = new GPUCommandGraph(device);
      const bind = <Format extends 'float32' | 'uint32'>(
        id: string,
        buffer: Buffer,
        format: Format
      ) =>
        graph.createDataView(
          graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
          {format, length: buffer.byteLength / 4}
        );
      const binary = inputMode === 'binary-mask';
      const hasPoint = stage === 'initialize' && !binary;
      const program = planSAM2VideoFrame(
        VIDEO_TEST_MODEL,
        grid,
        {
          stage,
          inputMode,
          memoryCapacity: VIDEO_TEST_CAPACITY,
          pointCount: Number(hasPoint),
          hasBox: false,
          hasMask: false
        },
        VIDEO_TEST_MEMORY_CHANNELS,
        VIDEO_TEST_MEMORY_DEPTH
      );
      const bindings: MobileSAMBindings = {
        'features.embedding': bind('embedding', embedding, 'float32'),
        'features.highResolutionFeatures[0]': bind('fine', fine, 'float32'),
        'features.highResolutionFeatures[1]': bind('middle', middle, 'float32'),
        'features.status.complete': bind('features-complete', featuresComplete, 'uint32'),
        parameters: bind('parameters', parameters, 'uint32'),
        memory: bind('memory', destinations.memory, 'float32'),
        memoryState: bind('memory-state', destinations.memoryState, 'uint32'),
        'output.lowResolutionLogits': bind('native-logits', destinations.lowLogits, 'float32'),
        'output.maskLogits': bind('grid-logits', destinations.gridLogits, 'float32'),
        'output.iou': bind('iou', destinations.iou, 'float32'),
        'output.objectScoreLogit': bind('object-score', destinations.objectScore, 'float32'),
        'output.status.complete': bind('complete', destinations.complete, 'uint32'),
        'output.status.overflow': bind('overflow', destinations.overflow, 'uint32'),
        'output.status.inputIncomplete': bind(
          'input-incomplete',
          destinations.inputIncomplete,
          'uint32'
        )
      };
      if (binary) {
        bindings['binaryMask'] = bind('binary-mask', binaryMask, 'uint32');
        const canvas = program.scratch.find(tensor => tensor.name === 'memory-mask-canvas');
        const invalid = program.scratch.find(tensor => tensor.name === 'all-mask-logits-invalid');
        if (!canvas || !invalid) throw new Error('Missing binary mask diagnostics');
        const observed = mobileSAMPort('observedCanvas', canvas.length, 'float32');
        const discarded = mobileSAMPort('discardedMaskInvalid', 1, 'uint32');
        bindings['observedCanvas'] = bind('observed-canvas', observedCanvas, 'float32');
        bindings['discardedMaskInvalid'] = bind(
          'discarded-mask-invalid',
          discardedMaskInvalid,
          'uint32'
        );
        program.kernel(
          'observe-binary-diagnostics',
          {canvas, invalid},
          {observed, discarded},
          canvas.length,
          /* wgsl */ `
            observed[observedOffset + index] = canvas[canvasOffset + index];
            if (index == 0u) { discarded[discardedOffset] = invalid[invalidOffset]; }
          `
        );
      }
      if (hasPoint) {
        bindings['points.coordinates'] = bind('coordinates', coordinates, 'float32');
        bindings['points.labels'] = bind('labels', labels, 'uint32');
      }
      const weights = Object.fromEntries(
        Object.entries(packFixtureGroups(program, coefficients)).map(([name, values]) => [
          name,
          input(values)
        ])
      );
      for (const [name, buffer] of Object.entries(weights))
        bindings[name] = bind(name, buffer, 'float32');
      const id = `video-mask-${stage}-${inputMode ?? 'default'}`;
      preflightSAM2Program(id, device, program, bindings);
      const nodes = getSAM2CommandNodes(graph, id, device, program, bindings);
      expect(nodes.length).toBeLessThanOrEqual(program.estimatedCommandNodeCount);
      graph.add({getCommandNodes: () => nodes});
      const executable = graph.compile();
      compiled.push(executable);
      return {
        run: () => submitGraph(device, executable),
        setWeight(name: string, value: number) {
          const weight = program.weights.get(name);
          if (!weight) throw new Error(`Missing fixture weight ${name}`);
          weights[`weights.${weight.group}`].write(Float32Array.of(value), 4 * weight.offset);
        }
      };
    }

    async function readOutputs() {
      return {
        lowLogits: await readFloat32(lowLogits),
        gridLogits: await readFloat32(gridLogits),
        iou: (await readFloat32(iou))[0],
        objectScore: (await readFloat32(objectScore))[0]
      };
    }

    async function readBank() {
      return {words: await readUint32(memory), state: await readUint32(memoryState)};
    }

    async function expectStatus(expected: number[]) {
      expect([
        (await readUint32(complete))[0],
        (await readUint32(overflow))[0],
        (await readUint32(inputIncomplete))[0]
      ]).toEqual(expected);
    }

    async function expectBinaryFrame(mask: Uint32Array, decoderObjectScore = 2) {
      const expected = binaryMaskFrameReference(mask, firstEmbedding, decoderObjectScore);
      await expectStatus([1, 0, 0]);
      const actual = await readOutputs();
      expectClose(actual.lowLogits, expected.lowLogits, 0.00001);
      expect(await readUint32(gridLogits)).toEqual(await readUint32(lowLogits));
      expect(actual.iou).toBe(1);
      expect(actual.objectScore).toBe(expected.objectScore);
      const actualCanvas = await readFloat32(observedCanvas);
      expect(actualCanvas).toHaveLength(expected.memoryCanvas.length);
      expect(actualCanvas.every(value => value === -10 || value === 10)).toBe(true);
      // Float32 filtering can round differently from the float64 oracle at the zero threshold.
      const firstMismatch = actualCanvas.findIndex(
        (value, index) =>
          Math.abs(expected.reconstructedLogits[index]) > 0.000003 &&
          value !== expected.memoryCanvas[index]
      );
      expect(firstMismatch).toBe(-1);
      expectClose(
        (await readFloat32(memory)).slice(0, VIDEO_TEST_SLOT_LENGTH),
        expected.packed,
        0.002
      );
      return expected;
    }

    const initialize = build('initialize', 'binary-mask');
    const track = build('track');
    for (const kind of ['empty', 'full', 'isolated', 'asymmetric'] as const) {
      const mask = createBinaryTestMask(kind);
      binaryMask.write(mask);
      initialize.run();
      await expectBinaryFrame(mask);
      if (kind === 'isolated') {
        expect((await readFloat32(lowLogits))[0]).toBe(-8.75);
        expect((await readFloat32(observedCanvas))[BINARY_TEST_SIDE + 1]).toBe(-10);
      }
      const bank = await readBank();
      expect(bank.state).toEqual([1, 10, 17]);
      expect(bank.words.slice(VIDEO_TEST_SLOT_LENGTH)).toEqual(
        untouchedWords.slice(VIDEO_TEST_SLOT_LENGTH)
      );
    }

    const asymmetric = createBinaryTestMask('asymmetric');
    initialize.setWeight(BINARY_DECODER_OBJECT_SCORE, 0);
    initialize.run();
    await expectBinaryFrame(asymmetric, 0);
    initialize.setWeight(BINARY_DECODER_OBJECT_SCORE, 2);
    initialize.run();
    const reference = await expectBinaryFrame(asymmetric);
    const seed = await readBank();

    embedding.write(nextEmbedding);
    setFrame(11, 17);
    track.run();
    const next = videoFrameReference(nextEmbedding, [reference.memory], BINARY_TEST_GRID, {
      totalVideoFrames: 3
    });
    await expectStatus([1, 0, 0]);
    const nextOutput = await readOutputs();
    expectClose(nextOutput.lowLogits, next.lowLogits, 0.002);
    expectClose(nextOutput.gridLogits, next.gridLogits, 0.002);
    expect(nextOutput.iou).toBeCloseTo(next.iou, 5);
    expect(nextOutput.objectScore).toBe(next.objectScore);
    const tracked = await readBank();
    expect(tracked.state).toEqual([2, 11, 17]);
    expect(tracked.words.slice(0, VIDEO_TEST_SLOT_LENGTH)).toEqual(
      seed.words.slice(0, VIDEO_TEST_SLOT_LENGTH)
    );
    expect(tracked.words.slice(2 * VIDEO_TEST_SLOT_LENGTH)).toEqual(
      untouchedWords.slice(2 * VIDEO_TEST_SLOT_LENGTH)
    );
    expectClose(
      (await readFloat32(memory)).slice(VIDEO_TEST_SLOT_LENGTH, 2 * VIDEO_TEST_SLOT_LENGTH),
      next.packed,
      0.002
    );

    async function expectRefusal(inputWasIncomplete: number) {
      await expectStatus([0, 0, inputWasIncomplete]);
      expect(await readBank()).toEqual(tracked);
      const refused = await readOutputs();
      const refusedValues = [
        ...refused.lowLogits,
        ...refused.gridLogits,
        refused.iou,
        refused.objectScore
      ];
      expect(refusedValues.every(Number.isNaN)).toBe(true);
    }

    embedding.write(firstEmbedding);
    setFrame(40, 22);
    const invalidMask = asymmetric.slice();
    invalidMask[invalidMask.length - 1] = 2;
    binaryMask.write(invalidMask);
    initialize.run();
    await expectRefusal(0);
    binaryMask.write(asymmetric);
    featuresComplete.write(Uint32Array.of(0));
    initialize.run();
    await expectRefusal(1);
    featuresComplete.write(Uint32Array.of(1));
    initialize.run();
    await expectBinaryFrame(asymmetric);
    const retried = await readBank();
    expect(retried.state).toEqual([1, 40, 22]);
    expect(retried.words.slice(VIDEO_TEST_SLOT_LENGTH)).toEqual(
      tracked.words.slice(VIDEO_TEST_SLOT_LENGTH)
    );

    // The upscaled 16 and finite 1e38 coefficient make an unused mask logit overflow.
    // Neither value goes into the pointer path or spatial memory.
    expect(await readUint32(discardedMaskInvalid)).toEqual([0]);
    fine.write(new Float32Array(featureSizes.highResolutionFeatures[0]).fill(16));
    initialize.setWeight('mask_decoder.output_hypernetworks_mlps.0.layers.2.bias', 1e38);
    initialize.run();
    expect(await readUint32(discardedMaskInvalid)).toEqual([1]);
    await expectBinaryFrame(asymmetric);
    expect(await readBank()).toEqual(retried);

    // Derive the pre-wave ordinary route exactly. Equal IoUs choose token one; its
    // coefficient is 0.5. GELU rounds to the identity at 16 and above, giving the
    // repeating native tile [8, 16; 24, 32] and a four-way average of 20 on the grid.
    const decoderGrid = {width: 4, height: 4};
    const nativeLogits = Array.from(
      {length: 64},
      (_, pixel) => 8 + 8 * (pixel % 2) + 16 * (Math.floor(pixel / 8) % 2)
    );
    const fineFixture = new Float32Array(featureSizes.highResolutionFeatures[0]);
    for (const [pixel, logit] of nativeLogits.entries()) fineFixture[2 * pixel] = 2 * logit - 16;
    fine.write(fineFixture);
    const decoderWeights = {
      no_mem_embed: [4],
      'mask_decoder.output_upscaling.3.bias': [16],
      [BINARY_DECODER_OBJECT_SCORE]: [2],
      'mask_decoder.output_hypernetworks_mlps.1.layers.2.bias': [0.5],
      'obj_ptr_proj.layers.2.bias': [2, -1, 0.5],
      'memory_encoder.pix_feat_proj.weight': [1],
      'memory_encoder.out_proj.weight': [1]
    };
    // Spatial projections pass through raw feature channel zero. Pointer layers
    // output only the final bias. All remaining slot values are zero.
    const slot = [
      1,
      0,
      0,
      0,
      0.5,
      0,
      0,
      0,
      -0.5,
      0,
      0,
      0,
      2,
      0,
      0,
      0,
      2,
      -1,
      0.5,
      ...Array<number>(13).fill(0)
    ];
    const words = (values: number[]) =>
      Array.from(new Uint32Array(Float32Array.from(values).buffer));
    setFrame(50, 23);
    for (const [inputMode, sentinel] of [
      [undefined, 0x3f400000],
      ['decoder', 0x3fa00000]
    ] as const) {
      const destinations = createFrameBuffers(decoderGrid);
      for (const buffer of Object.values(destinations)) {
        buffer.write(new Uint32Array(buffer.byteLength / 4).fill(sentinel));
      }
      build('initialize', inputMode, destinations, decoderGrid, decoderWeights).run();
      expect(await readUint32(destinations.lowLogits)).toEqual(words(nativeLogits));
      expect(await readUint32(destinations.gridLogits)).toEqual(words(Array<number>(16).fill(20)));
      expect(await readUint32(destinations.iou)).toEqual(words([0.5]));
      expect(await readUint32(destinations.objectScore)).toEqual(words([2]));
      expect(await readUint32(destinations.memory)).toEqual([
        ...words(slot),
        ...Array<number>((VIDEO_TEST_CAPACITY - 1) * VIDEO_TEST_SLOT_LENGTH).fill(sentinel)
      ]);
      expect(await readUint32(destinations.memoryState)).toEqual([1, 50, 23]);
      expect(await readUint32(destinations.complete)).toEqual([1]);
      expect(await readUint32(destinations.overflow)).toEqual([0]);
      expect(await readUint32(destinations.inputIncomplete)).toEqual([0]);
    }
  } finally {
    for (const executable of compiled) executable.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 120_000);
