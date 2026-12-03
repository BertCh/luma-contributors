// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {mobileSAMPort} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {planEfficientTAMEncoder} from '../../../src/raster-analysis/video-segment-anything/efficienttam-encoder';
import {getGPUVideoSegmentAnythingOutputSizes} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {EfficientTAMProgram} from '../../../src/raster-analysis/video-segment-anything/efficienttam-program';
import {
  prepareEfficientTAMWeights,
  type EfficientTAMCheckpointTensors
} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {GPUVideoSegmentAnything} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  band,
  createFixtureCheckpoint,
  createFixtureRed,
  createUpstreamFixtureCheckpoint,
  createUpstreamFixtureImageChannel,
  FIXTURE_CONFIGURATION,
  FIXTURE_GRID
} from './efficienttam-fixture';
import {computeFixtureFrame, type FixtureMemory} from './efficienttam-reference';
import upstreamFixture from './efficienttam-upstream-fixture.json';

function createFixtureHarness(
  device: Device,
  checkpoint: EfficientTAMCheckpointTensors = createFixtureCheckpoint()
) {
  const sizes = getGPUVideoSegmentAnythingOutputSizes(FIXTURE_GRID, FIXTURE_CONFIGURATION);
  const packed = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
  const buffers: Buffer[] = [];
  const compiled: CompiledGPUCommandGraph[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const output = (size: number) => {
    const buffer = createOutputBuffer(device, size);
    buffers.push(buffer);
    return buffer;
  };
  const memory = output(sizes.memory);
  memory.write(new Float32Array(sizes.memory).fill(77));
  const state = output(sizes.memoryState);
  const red = input(new Float32Array(sizes.maskLogits));
  const green = input(new Float32Array(sizes.maskLogits).fill(0.456));
  const blue = input(new Float32Array(sizes.maskLogits).fill(0.406));
  const points = input(Float32Array.of(2, 3));
  const labels = input(Uint32Array.of(1));
  const box = input(Float32Array.of(1, 2, 9, 24));
  const mask = input(new Uint32Array(sizes.maskLogits));
  const weightBuffers = Object.fromEntries(
    Object.entries(packed).map(([name, values]) => [name, input(values)])
  );
  const results = {
    maskLogits: output(sizes.maskLogits),
    lowResolutionLogits: output(sizes.lowResolutionLogits),
    iou: output(1),
    objectScoreLogit: output(1),
    complete: output(1)
  };
  const bind = <Format extends 'float32' | 'uint32'>(
    graph: GPUCommandGraph,
    id: string,
    buffer: Buffer,
    format: Format
  ) =>
    graph.createDataView(
      graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
      {format, length: buffer.byteLength / 4}
    );

  const prepare = (stage: 'initialize' | 'track', prompt?: 'point' | 'box' | 'mask') => {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'float32' | 'uint32'>(
      id: string,
      buffer: Buffer,
      format: Format
    ) => bind(graph, id, buffer, format);
    graph.add(
      new GPUVideoSegmentAnything({
        stage,
        device,
        grid: FIXTURE_GRID,
        configuration: FIXTURE_CONFIGURATION,
        memory: view('memory', memory, 'float32'),
        memoryState: view('memory-state', state, 'uint32'),
        image: [
          band(view('red', red, 'float32')),
          band(view('green', green, 'float32')),
          band(view('blue', blue, 'float32'))
        ],
        weights: Object.fromEntries(
          Object.entries(weightBuffers).map(([name, buffer]) => [
            name,
            view(`weights-${name}`, buffer, 'float32')
          ])
        ),
        points:
          prompt === 'point'
            ? {
                count: 1,
                coordinates: view('points', points, 'float32'),
                labels: view('labels', labels, 'uint32')
              }
            : undefined,
        box: prompt === 'box' ? view('box', box, 'float32') : undefined,
        maskPrompt: prompt === 'mask' ? view('mask-prompt', mask, 'uint32') : undefined,
        output: {
          maskLogits: view('mask-logits', results.maskLogits, 'float32'),
          lowResolutionLogits: view('low-logits', results.lowResolutionLogits, 'float32'),
          iou: view('iou', results.iou, 'float32'),
          objectScoreLogit: view('object-score', results.objectScoreLogit, 'float32'),
          status: {complete: view('complete', results.complete, 'uint32')}
        }
      })
    );
    const execution = graph.compile();
    compiled.push(execution);
    return () => submitGraph(device, execution);
  };
  return {
    red,
    green,
    blue,
    points,
    labels,
    box,
    mask,
    results,
    memory,
    state,
    prepare,
    async readVision() {
      const graph = new GPUCommandGraph(device);
      const program = new EfficientTAMProgram();
      const {vision} = planEfficientTAMEncoder(program, FIXTURE_CONFIGURATION, FIXTURE_GRID, [
        false,
        false,
        false
      ]);
      const destination = mobileSAMPort('test.vision', vision.length, 'float32');
      const result = output(vision.length);
      program.kernel(
        'capture-vision',
        {vision},
        {destination},
        vision.length,
        /* wgsl */ `
        destination[destinationOffset + index] = vision[visionOffset + index];
      `
      );
      const bindings = Object.fromEntries(
        Array.from(program.weightGroups, ([name, tensor]) => [
          tensor.name,
          bind(graph, tensor.name, weightBuffers[name], 'float32')
        ])
      );
      graph.add(
        program.lower(graph, 'video-fixture-vision', device, {
          ...bindings,
          red: bind(graph, 'red', red, 'float32'),
          green: bind(graph, 'green', green, 'float32'),
          blue: bind(graph, 'blue', blue, 'float32'),
          [destination.name]: bind(graph, destination.name, result, 'float32')
        })
      );
      const execution = graph.compile();
      compiled.push(execution);
      submitGraph(device, execution);
      return readFloat32(result);
    },
    setBackgroundScore(value: number) {
      checkpoint['sam_mask_decoder.pred_obj_score_head.layers.2.bias'].values[0] = value;
      const updated = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
      weightBuffers['sam_mask_decoder'].write(updated['sam_mask_decoder']);
    },
    destroy() {
      for (const graph of compiled.reverse()) graph.destroy();
      for (const buffer of buffers.reverse()) buffer.destroy();
    }
  };
}

function expectValues(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  let largest = 0;
  for (let index = 0; index < actual.length; index++) {
    // The model runs float32 reductions and uses a GPU erf approximation.
    const difference = Math.abs(actual[index] - expected[index]);
    const tolerance = 8e-4 + 5e-4 * Math.abs(expected[index]);
    largest = Math.max(largest, Number.isFinite(difference) ? difference / tolerance : Infinity);
  }
  expect(largest).toBeLessThanOrEqual(1);
}

async function expectFrame(
  harness: ReturnType<typeof createFixtureHarness>,
  expected: ReturnType<typeof computeFixtureFrame>
) {
  const {results} = harness;
  expect(await readUint32(results.complete)).toEqual([1]);
  expectValues(await readFloat32(results.maskLogits), expected.maskLogits);
  expectValues(await readFloat32(results.lowResolutionLogits), expected.lowResolutionLogits);
  expectValues(await readFloat32(results.iou), [expected.iou]);
  expectValues(await readFloat32(results.objectScoreLogit), [expected.objectScoreLogit]);
}

function insertReference(bank: number[], frame: FixtureMemory, previousTrackingFrames?: number) {
  const spatialSlot = previousTrackingFrames === undefined ? 0 : 1 + (previousTrackingFrames % 6);
  const pointerSlot = previousTrackingFrames === undefined ? 0 : 1 + (previousTrackingFrames % 15);
  bank.splice(spatialSlot * 16, 16, ...frame.spatial.flatMap(value => [value, 0, 0, 0]));
  bank.splice(112 + pointerSlot * 8, 8, ...frame.pointer);
}

it('tracks a prompted object across replay, occlusion, invalid frames, and both ring wraps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const initialize = harness.prepare('initialize', 'point');
    const track = harness.prepare('track');
    const history: FixtureMemory[] = [];
    const bank = Array(240).fill(77);
    const assertRejectedFrame = async (state: number[], bankWords: number[]) => {
      expect(await readUint32(harness.results.complete)).toEqual([0]);
      expect((await readFloat32(harness.results.maskLogits)).every(Number.isNaN)).toBe(true);
      expect((await readFloat32(harness.results.lowResolutionLogits)).every(Number.isNaN)).toBe(
        true
      );
      expect((await readFloat32(harness.results.iou)).every(Number.isNaN)).toBe(true);
      expect((await readFloat32(harness.results.objectScoreLogit)).every(Number.isNaN)).toBe(true);
      expect(await readUint32(harness.state)).toEqual(state);
      expect(await readUint32(harness.memory)).toEqual(bankWords);
    };

    const firstRed = createFixtureRed([1.25, -0.75, -0.5, 1]);
    harness.red.write(firstRed);
    const initialBank = await readUint32(harness.memory);
    track();
    await assertRejectedFrame([0, 0, 0], initialBank);

    initialize();
    const anchor = computeFixtureFrame(firstRed, [], {labels: [1]});
    history.push(anchor.memory);
    insertReference(bank, anchor.memory);
    await expectFrame(harness, anchor);
    expectValues(await readFloat32(harness.memory), bank);
    expect(await readUint32(harness.state)).toEqual([1, 0, 0]);

    const badRed = createFixtureRed([-1.25, 0.75, 0.5, -1]);
    badRed[31] = NaN;
    harness.red.write(badRed);
    const bankBeforeInvalid = await readUint32(harness.memory);
    track();
    await assertRejectedFrame([1, 0, 0], bankBeforeInvalid);

    // Include more than six spatial and fifteen pointer writes, and the shared cursor's wrap.
    for (let trackingFrame = 0; trackingFrame < 31; trackingFrame++) {
      const red = createFixtureRed([
        trackingFrame % 2 === 0 ? -0.8 : 0.6,
        0.485,
        trackingFrame % 3 === 0 ? 0.4 : -1,
        0.7
      ]);
      const occluded = trackingFrame === 1;
      if (occluded || trackingFrame === 2) harness.setBackgroundScore(occluded ? -1 : 1);
      harness.red.write(red);
      const reference = computeFixtureFrame(red, history, undefined, occluded ? -1 : 1);
      track();
      history.push(reference.memory);
      insertReference(bank, reference.memory, trackingFrame);
      if ([0, 1, 2, 5, 6, 14, 15, 29, 30].includes(trackingFrame)) {
        await expectFrame(harness, reference);
        expect(await readUint32(harness.state)).toEqual([
          1,
          Math.min(trackingFrame + 1, 15),
          (trackingFrame + 1) % 30
        ]);
        expectValues(await readFloat32(harness.memory), bank);
      }
    }

    // Replay initialization with a background point and verify that the cursor resets.
    harness.labels.write(Uint32Array.of(0));
    harness.red.write(firstRed);
    initialize();
    await expectFrame(harness, computeFixtureFrame(firstRed, [], {labels: [0]}));
    expect(await readUint32(harness.state)).toEqual([1, 0, 0]);
  } finally {
    harness.destroy();
  }
}, 120_000);

it('uses a binary prompt as the mask and encodes its spatial memory with asymmetric borders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const initialize = harness.prepare('initialize', 'mask');
    const red = createFixtureRed([1, -1, -1, 1]);
    const mask = new Uint32Array(1024);
    mask[0] = 1;
    mask[31 + 32] = 1;
    mask[14 + 18 * 32] = 1;
    harness.red.write(red);
    harness.mask.write(mask);
    initialize();
    const expected = computeFixtureFrame(red, [], {mask});
    await expectFrame(harness, expected);
    const bank = Array(240).fill(77);
    insertReference(bank, expected.memory);
    expectValues(await readFloat32(harness.memory), bank);
    expect(await readUint32(harness.state)).toEqual([1, 0, 0]);

    mask[31 + 32] = 2;
    harness.mask.write(mask);
    harness.red.write(createFixtureRed([-1, 1, 1, -1]));
    const bankBeforeInvalid = await readUint32(harness.memory);
    initialize();
    expect(await readUint32(harness.results.complete)).toEqual([0]);
    expect(await readUint32(harness.memory)).toEqual(bankBeforeInvalid);
    expect(await readUint32(harness.state)).toEqual([1, 0, 0]);
  } finally {
    harness.destroy();
  }
}, 60_000);

it('matches upstream vision, decoder logits and projected mask tokens for asymmetric prompts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device, createUpstreamFixtureCheckpoint());
  try {
    const initializePoint = harness.prepare('initialize', 'point');
    const initializeBox = harness.prepare('initialize', 'box');
    harness.red.write(createUpstreamFixtureImageChannel(0));
    harness.green.write(createUpstreamFixtureImageChannel(1));
    harness.blue.write(createUpstreamFixtureImageChannel(2));
    expectValues(await harness.readVision(), upstreamFixture.vision);

    const compare = async (expected: typeof upstreamFixture.box) => {
      expect(await readUint32(harness.results.complete)).toEqual([1]);
      expectValues(await readFloat32(harness.results.lowResolutionLogits), expected.lowLogits);
      expectValues(await readFloat32(harness.results.iou), [expected.iou]);
      expectValues(await readFloat32(harness.results.objectScoreLogit), [
        expected.objectScoreLogit
      ]);
      expectValues((await readFloat32(harness.memory)).slice(112, 120), expected.pointer);
    };
    harness.points.write(Float32Array.from(upstreamFixture.pointCoordinates));
    initializePoint();
    await compare(upstreamFixture.point);
    harness.points.write(Float32Array.from([...upstreamFixture.pointCoordinates].reverse()));
    initializePoint();
    await compare(upstreamFixture.swappedPoint);
    harness.box.write(Float32Array.from(upstreamFixture.boxCoordinates));
    initializeBox();
    await compare(upstreamFixture.box);
  } finally {
    harness.destroy();
  }
}, 60_000);

it('uses the single-mask token for a valid box and refuses inverted corners on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const initialize = harness.prepare('initialize', 'box');
    const red = createFixtureRed([1, -1, 1, -1]);
    harness.red.write(red);
    initialize();
    const expected = computeFixtureFrame(red, [], {box: true});
    await expectFrame(harness, expected);
    harness.box.write(Float32Array.of(9, 2, 1, 24));
    harness.red.write(createFixtureRed([-1, 1, -1, 1]));
    const bankBeforeInvalid = await readUint32(harness.memory);
    initialize();
    expect(await readUint32(harness.results.complete)).toEqual([0]);
    expect(await readUint32(harness.memory)).toEqual(bankBeforeInvalid);
  } finally {
    harness.destroy();
  }
}, 60_000);

it('keeps the first anchor when a new frame attempts a second conditioning prompt', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const initialize = harness.prepare('initialize', 'point');
    const track = harness.prepare('track');
    const firstRed = createFixtureRed([1.25, -0.75, -0.5, 1]);
    harness.red.write(firstRed);
    initialize();
    const anchor = computeFixtureFrame(firstRed, [], {labels: [1]});
    await expectFrame(harness, anchor);

    const secondRed = createFixtureRed([-1.1, 0.4, -0.6, 0.8]);
    harness.red.write(secondRed);
    harness.labels.write(Uint32Array.of(0));
    const bankBeforePrompt = await readUint32(harness.memory);
    expect(() => harness.prepare('track', 'point')).toThrow(
      /stage track requires points, box and maskPrompt to be omitted/
    );
    expect(await readUint32(harness.memory)).toEqual(bankBeforePrompt);
    expect(await readUint32(harness.state)).toEqual([1, 0, 0]);

    const second = computeFixtureFrame(secondRed, [anchor.memory]);
    track();
    await expectFrame(harness, second);

    const thirdRed = createFixtureRed([0.7, -1.2, 1, -0.5]);
    harness.red.write(thirdRed);
    track();
    await expectFrame(harness, computeFixtureFrame(thirdRed, [anchor.memory, second.memory]));
    expect(await readUint32(harness.state)).toEqual([1, 2, 2]);
  } finally {
    harness.destroy();
  }
}, 60_000);
