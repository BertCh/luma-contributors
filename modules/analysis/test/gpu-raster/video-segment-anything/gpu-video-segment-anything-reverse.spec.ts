// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import {GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {getGPUVideoSegmentAnythingOutputSizes} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {prepareEfficientTAMWeights} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {GPUVideoSegmentAnythingOperation} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything-operation';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {
  createFixtureCheckpoint,
  createFixtureRed,
  FIXTURE_CONFIGURATION,
  FIXTURE_GRID
} from './efficienttam-fixture';
import {createFixtureFrameOperationProps} from './efficienttam-operation-fixture';
import {computeFixtureFrame, type FixtureMemory} from './efficienttam-reference';
import {
  createReverseHistoryReference,
  REVERSE_FIXTURE_SPATIAL_EMBEDDINGS
} from './efficienttam-reverse-reference';

type Stage = 'initialize' | 'track';

function expectClose(actual: ArrayLike<number>, expected: readonly number[]) {
  expect(actual.length).toBe(expected.length);
  let maximumError = 0;
  for (let index = 0; index < expected.length; index++) {
    const difference = Math.abs(actual[index] - expected[index]);
    // Float64 scalar oracle versus float32 reductions and a shader GELU approximation.
    const tolerance = 8e-4 + 5e-4 * Math.abs(expected[index]);
    maximumError = Math.max(
      maximumError,
      Number.isFinite(difference) ? difference / tolerance : Infinity
    );
  }
  expect(maximumError).toBeLessThanOrEqual(1);
}

it('propagates a borrowed EfficientTAM bank backward with eviction, transactional refusal and restart', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sizes = getGPUVideoSegmentAnythingOutputSizes(
    FIXTURE_GRID,
    FIXTURE_CONFIGURATION,
    'reverse'
  );
  const reference = createReverseHistoryReference<FixtureMemory>();
  const buffers: Buffer[] = [];
  const vectors: GPUVector[] = [];
  const executions: {destroy(): void}[] = [];
  const bankSentinel = 77;
  const allocate = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    words: Float32Array | Uint32Array
  ) => {
    const length = words.length;
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(words);
    const vector = new GPUVector({type: 'buffer', name, buffer, format, length, ownsBuffer: false});
    vectors.push(vector);
    return {buffer, vector, descriptor: gpuGraph.vector(format, {length})};
  };

  try {
    const initializeProps = createFixtureFrameOperationProps();
    const {image, memory, memoryState, output, points} = initializeProps;
    const frameIndex = allocate('frame-index', 'uint32', Uint32Array.of(0));
    const red = allocate(image[0].values, 'float32', new Float32Array(sizes.maskLogits));
    const redValidity = allocate(
      image[0].validity!,
      'uint32',
      new Uint32Array(sizes.maskLogits).fill(1)
    );
    const green = allocate(
      image[1].values,
      'float32',
      new Float32Array(sizes.maskLogits).fill(0.456)
    );
    const blue = allocate(
      image[2].values,
      'float32',
      new Float32Array(sizes.maskLogits).fill(0.406)
    );
    const coordinates = allocate(points!.coordinates, 'float32', Float32Array.of(2, 3));
    const labels = allocate(points!.labels, 'uint32', Uint32Array.of(1));
    const checkpoint = createFixtureCheckpoint();
    const spatialEmbeddings = checkpoint['maskmem_tpos_enc'].values;
    for (const [row, value] of REVERSE_FIXTURE_SPATIAL_EMBEDDINGS.entries()) {
      spatialEmbeddings[row * FIXTURE_CONFIGURATION.memoryChannels] = value;
    }
    const packed = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
    const weights = Object.fromEntries(
      Object.entries(packed).map(([group, values]) => [
        group,
        allocate(initializeProps.weights[group], 'float32', values)
      ])
    );
    const sources = new Map(
      [
        frameIndex,
        red,
        redValidity,
        green,
        blue,
        coordinates,
        labels,
        ...Object.values(weights)
      ].map(source => [source.vector.name, source] as const)
    );
    const bank = allocate(memory, 'float32', new Float32Array(sizes.memory).fill(bankSentinel));
    const state = allocate(memoryState, 'uint32', new Uint32Array(sizes.memoryState));
    const maskLogits = allocate(output.maskLogits, 'float32', new Float32Array(sizes.maskLogits));
    const lowLogits = allocate(
      output.lowResolutionLogits,
      'float32',
      new Float32Array(sizes.lowResolutionLogits)
    );
    const iou = allocate(output.iou, 'float32', new Float32Array(1));
    const objectScore = allocate(output.objectScoreLogit, 'float32', new Float32Array(1));
    const complete = allocate(output.status.complete, 'uint32', new Uint32Array(1));
    const outputTargets = Object.fromEntries(
      [maskLogits, lowLogits, iou, objectScore, complete].map(({vector}) => [vector.name, vector])
    );

    const prepare = (stage: Stage) => {
      const operation = new GPUVideoSegmentAnythingOperation({
        ...createFixtureFrameOperationProps(stage),
        direction: 'reverse',
        frameIndex: frameIndex.vector.name
      });
      const graph = new GPUGraph();
      graph.addState(memory, bank.descriptor);
      graph.addState(memoryState, state.descriptor);
      const inputs: Record<string, GPUVector> = {};
      for (const use of operation.contract.values) {
        if (use.access !== 'read' || typeof use.value !== 'string') continue;
        const source = sources.get(use.value)!;
        graph.addInput(use.value, source.descriptor);
        inputs[use.value] = source.vector;
      }
      graph.add(operation);
      const execution = graph.compile(device, {outputs: Object.keys(outputTargets)});
      executions.push(execution);
      return () =>
        execution.run({
          inputs,
          state: {[memory]: bank.vector, [memoryState]: state.vector},
          outputTargets
        });
    };
    const submit = {initialize: prepare('initialize'), track: prepare('track')};
    const resetGraph = new GPUGraph();
    resetGraph.addState(memoryState, state.descriptor);
    resetGraph.add(
      new GPUVideoSegmentAnythingOperation({stage: 'reset', direction: 'reverse', memoryState})
    );
    const reset = resetGraph.compile(device);
    executions.push(reset);

    let previousBank = await readUint32(bank.buffer);
    let currentBackgroundScore = 1;
    const floatOutputs = [maskLogits, lowLogits, iou, objectScore];
    const evaluate = async (
      stage: Stage,
      index: number,
      accepted: boolean,
      {
        label = 1,
        invalidImage = false,
        backgroundScore = 1,
        borrowedHeader
      }: {
        label?: number;
        invalidImage?: boolean;
        backgroundScore?: number;
        borrowedHeader?: readonly number[];
      } = {}
    ) => {
      const redWords = createFixtureRed([
        ((index % 9) - 4) / 4,
        index % 2 === 0 ? 0.35 : -0.85,
        ((index % 5) - 2) / 2,
        ((index % 7) - 3) / 3
      ]);
      frameIndex.buffer.write(Uint32Array.of(index));
      red.buffer.write(redWords);
      const validity = new Uint32Array(sizes.maskLogits).fill(1);
      if (invalidImage) validity[31] = 0;
      redValidity.buffer.write(validity);
      labels.buffer.write(Uint32Array.of(label));
      if (backgroundScore !== currentBackgroundScore) {
        checkpoint['sam_mask_decoder.pred_obj_score_head.layers.2.bias'].values[0] =
          backgroundScore;
        const updated = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
        weights['sam_mask_decoder'].buffer.write(updated['sam_mask_decoder']);
        currentBackgroundScore = backgroundScore;
      }
      const history = stage === 'initialize' ? [] : reference.historyFor(index);
      const expected =
        history && !invalidImage && (stage === 'track' || label <= 1)
          ? computeFixtureFrame(
              redWords,
              history,
              stage === 'initialize' ? {labels: [label]} : undefined,
              backgroundScore,
              REVERSE_FIXTURE_SPATIAL_EMBEDDINGS
            )
          : undefined;
      expect(reference.apply(stage, index, expected?.memory)).toBe(accepted);

      if (borrowedHeader) state.buffer.write(Uint32Array.from(borrowedHeader));
      if (!accepted) {
        for (const {buffer, vector} of floatOutputs) {
          buffer.write(new Float32Array(vector.length).fill(123));
        }
        complete.buffer.write(Uint32Array.of(1));
      }
      await submit[stage]();
      const [header, certificate, bankWords, gridMask, nativeMask, scores, presence] =
        await Promise.all([
          readUint32(state.buffer),
          readUint32(complete.buffer),
          readUint32(bank.buffer),
          readFloat32(maskLogits.buffer),
          readFloat32(lowLogits.buffer),
          readFloat32(iou.buffer),
          readFloat32(objectScore.buffer)
        ]);
      expect(header).toEqual(borrowedHeader ?? reference.state);
      expect(certificate).toEqual([Number(accepted)]);
      if (expected) {
        expectClose(gridMask, expected.maskLogits);
        expectClose(nativeMask, expected.lowResolutionLogits);
        expectClose(scores, [expected.iou]);
        expectClose(presence, [expected.objectScoreLogit]);
        const bankExpected = [
          ...reference.spatialSlots.flatMap(slot =>
            slot
              ? slot.spatial.flatMap(value => [value, 0, 0, 0])
              : Array<number>(16).fill(bankSentinel)
          ),
          ...reference.pointerSlots.flatMap(
            slot => slot?.pointer ?? Array<number>(8).fill(bankSentinel)
          )
        ];
        expectClose(new Float32Array(Uint32Array.from(bankWords).buffer), bankExpected);
      } else {
        for (const values of [gridMask, nativeMask, scores, presence]) {
          expect(values.every(Number.isNaN)).toBe(true);
        }
        expect(bankWords).toEqual(previousBank);
      }
      previousBank = bankWords;
    };

    await evaluate('track', 30, false);
    // All bank words are finite. Each header has a consecutive request but too few uint32 indices
    // above its previous frame to account for its minimum number of accepted tracks.
    for (const borrowedHeader of [
      [2, 1, 1, 0xffffffff],
      [2, 15, 15, 0xffffffff - 14],
      [2, 15, 0, 0xffffffff - 29]
    ]) {
      await evaluate('track', borrowedHeader[3] - 1, false, {borrowedHeader});
    }
    await evaluate('initialize', 31, true);
    await evaluate('track', 30, true, {backgroundScore: -1});
    await evaluate('track', 30, false); // Duplicate.
    await evaluate('track', 31, false); // Ascending.
    await evaluate('track', 28, false); // Gap.
    await evaluate('track', 29, false, {invalidImage: true});
    // Frame 15 evicts frame 30's occlusion pointer. Frame 1 wraps the shared cursor.
    for (let index = 29; index >= 0; index--) await evaluate('track', index, true);
    await evaluate('track', 0xffffffff, false); // Zero cannot wrap to the largest uint32.

    await evaluate('initialize', 0xffffffff, false, {label: 2});
    await evaluate('initialize', 0xffffffff, true, {label: 0});
    await evaluate('track', 0xfffffffe, true);
    await evaluate('track', 0xfffffffd, true);
    await reset.run({state: {[memoryState]: state.vector}});
    reference.apply('reset', 0);
    expect(await readUint32(state.buffer)).toEqual(reference.state);
    expect(await readUint32(bank.buffer)).toEqual(previousBank);
    await evaluate('track', 0xfffffffc, false);
    await evaluate('initialize', 1, true);
    await evaluate('track', 0, true);
  } finally {
    for (const execution of executions.reverse()) execution.destroy();
    for (const vector of vectors.reverse()) vector.destroy();
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
}, 180_000);
