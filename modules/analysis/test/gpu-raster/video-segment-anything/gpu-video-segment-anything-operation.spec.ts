// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import {GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {getGPUVideoSegmentAnythingOutputSizes} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {prepareEfficientTAMWeights} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {GPUVideoSegmentAnything} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything';
import {GPUVideoSegmentAnythingOperation} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything-operation';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  band,
  createFixtureCheckpoint,
  createFixtureRed,
  FIXTURE_CONFIGURATION,
  FIXTURE_GRID
} from './efficienttam-fixture';
import {createEfficientTAMHistoryReference} from './efficienttam-history-reference';
import {createFixtureFrameOperationProps} from './efficienttam-operation-fixture';
import {computeFixtureFrame} from './efficienttam-reference';

type FrameStage = 'initialize' | 'track';
type FrameRoute = 'point' | 'box' | 'mask' | 'track';
type Format = 'float32' | 'uint32';
type Resource<Scalar extends Format = Format> = {
  buffer: Buffer;
  vector: GPUVector<Scalar>;
  format: Scalar;
};

function createFixtureHarness(device: Device) {
  const sizes = getGPUVideoSegmentAnythingOutputSizes(FIXTURE_GRID, FIXTURE_CONFIGURATION);
  const buffers: Buffer[] = [];
  const vectors: GPUVector[] = [];
  const executions: {destroy(): void}[] = [];
  function allocate<Scalar extends Format>(
    name: string,
    format: Scalar,
    values: Float32Array | Uint32Array
  ): Resource<Scalar> {
    const buffer = createOutputBuffer(device, values.length);
    buffers.push(buffer);
    buffer.write(values);
    return wrap(name, format, buffer, values.length);
  }
  function wrap<Scalar extends Format>(
    name: string,
    format: Scalar,
    buffer: Buffer,
    length: number,
    byteOffset = 0
  ): Resource<Scalar> {
    const vector = new GPUVector<Scalar>({
      type: 'buffer',
      name,
      buffer,
      format,
      length,
      byteOffset,
      ownsBuffer: false
    });
    vectors.push(vector);
    return {buffer, vector, format};
  }
  try {
    const props = createFixtureFrameOperationProps();
    const [redNames, greenNames, blueNames] = props.image;
    const red = allocate(redNames.values, 'float32', new Float32Array(sizes.maskLogits));
    const redValidity = allocate(
      redNames.validity!,
      'uint32',
      new Uint32Array(sizes.maskLogits).fill(1)
    );
    const green = allocate(
      greenNames.values,
      'float32',
      new Float32Array(sizes.maskLogits).fill(0.456)
    );
    const blue = allocate(
      blueNames.values,
      'float32',
      new Float32Array(sizes.maskLogits).fill(0.406)
    );
    const coordinates = allocate(props.points!.coordinates, 'float32', Float32Array.of(2, 3));
    const labels = allocate(props.points!.labels, 'uint32', Uint32Array.of(1));
    const box = allocate('box-corners', 'float32', Float32Array.of(1, 2, 9, 24));
    const binaryMask = new Uint32Array(sizes.maskLogits);
    binaryMask[0] = 1;
    binaryMask[31 + 32] = 1;
    binaryMask[14 + 18 * 32] = 1;
    const mask = allocate('prompt-mask', 'uint32', binaryMask);
    const checkpoint = createFixtureCheckpoint();
    const packed = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
    const weights = Object.fromEntries(
      Object.entries(packed).map(([group, values]) => [
        group,
        allocate(props.weights[group], 'float32', values)
      ])
    );
    const inputResources = new Map(
      [
        red,
        redValidity,
        green,
        blue,
        coordinates,
        labels,
        box,
        mask,
        ...Object.values(weights)
      ].map(resource => [resource.vector.name, resource] as const)
    );
    const allocateOutputs = () => ({
      maskLogits: allocate(props.output.maskLogits, 'float32', new Float32Array(sizes.maskLogits)),
      lowResolutionLogits: allocate(
        props.output.lowResolutionLogits,
        'float32',
        new Float32Array(sizes.lowResolutionLogits)
      ),
      iou: allocate(props.output.iou, 'float32', new Float32Array(1)),
      objectScoreLogit: allocate(props.output.objectScoreLogit, 'float32', new Float32Array(1)),
      complete: allocate(props.output.status.complete, 'uint32', new Uint32Array(1)),
      memory: allocate(props.memory, 'float32', new Float32Array(sizes.memory).fill(77)),
      memoryState: allocate(props.memoryState, 'uint32', new Uint32Array(sizes.memoryState))
    });
    const direct = allocateOutputs();
    const named = allocateOutputs();

    type Outputs = ReturnType<typeof allocateOutputs>;
    const prepareDirect = (route: FrameRoute, output: Outputs = direct) => {
      const graph = new GPUCommandGraph(device);
      const view = <Scalar extends Format>({vector}: Resource<Scalar>) =>
        graph.importGPUVector(vector.name, vector).data[0];
      graph.add(
        new GPUVideoSegmentAnything({
          device,
          stage: route === 'track' ? 'track' : 'initialize',
          grid: FIXTURE_GRID,
          configuration: FIXTURE_CONFIGURATION,
          image: [
            {...band(view(red)), validity: view(redValidity)},
            band(view(green)),
            band(view(blue))
          ],
          weights: Object.fromEntries(
            Object.entries(weights).map(([group, resource]) => [group, view(resource)])
          ),
          memory: view(output.memory),
          memoryState: view(output.memoryState),
          points:
            route === 'point'
              ? {count: 1, coordinates: view(coordinates), labels: view(labels)}
              : undefined,
          box: route === 'box' ? view(box) : undefined,
          maskPrompt: route === 'mask' ? view(mask) : undefined,
          output: {
            maskLogits: view(output.maskLogits),
            lowResolutionLogits: view(output.lowResolutionLogits),
            iou: view(output.iou),
            objectScoreLogit: view(output.objectScoreLogit),
            status: {complete: view(output.complete)}
          }
        })
      );
      const execution = graph.compile();
      executions.push(execution);
      return () => submitGraph(device, execution);
    };

    const prepareNamed = (route: FrameRoute) => {
      const frameProps = createFixtureFrameOperationProps(
        route === 'track' ? 'track' : 'initialize'
      );
      const operation = new GPUVideoSegmentAnythingOperation({
        ...frameProps,
        points: route === 'point' ? frameProps.points : undefined,
        box: route === 'box' ? box.vector.name : undefined,
        maskPrompt: route === 'mask' ? mask.vector.name : undefined
      });
      const graph = new GPUGraph();
      graph.addState(props.memory, gpuGraph.vector('float32', {length: sizes.memory}));
      graph.addState(props.memoryState, gpuGraph.vector('uint32', {length: sizes.memoryState}));
      const inputs: Record<string, GPUVector> = {};
      for (const use of operation.contract.values) {
        if (use.access !== 'read' || typeof use.value !== 'string') continue;
        const resource = inputResources.get(use.value)!;
        graph.addInput(
          use.value,
          gpuGraph.vector(resource.format, {length: resource.vector.length})
        );
        inputs[use.value] = resource.vector;
      }
      graph.add(operation);
      const {status, ...logitsAndScores} = props.output;
      const execution = graph.compile(device, {
        outputs: [...Object.values(logitsAndScores), status.complete]
      });
      executions.push(execution);
      return async (output: Outputs = named) => {
        const state = {
          [props.memory]: output.memory.vector,
          [props.memoryState]: output.memoryState.vector
        };
        const outputTargets = {
          [props.output.maskLogits]: output.maskLogits.vector,
          [props.output.lowResolutionLogits]: output.lowResolutionLogits.vector,
          [props.output.iou]: output.iou.vector,
          [props.output.objectScoreLogit]: output.objectScoreLogit.vector,
          [props.output.status.complete]: output.complete.vector
        };
        const outputs = await execution.run({inputs, state, outputTargets});
        for (const [name, target] of Object.entries(outputTargets))
          expect(outputs[name]).toBe(target);
      };
    };

    const resetGraph = new GPUGraph();
    resetGraph.addState(props.memoryState, gpuGraph.vector('uint32', {length: sizes.memoryState}));
    resetGraph.add(
      new GPUVideoSegmentAnythingOperation({stage: 'reset', memoryState: props.memoryState})
    );
    const reset = resetGraph.compile(device);
    executions.push(reset);
    return {
      direct,
      named,
      allocateOutputs,
      prepareDirect,
      prepareNamed,
      binaryMask,
      shareMaskBuffer(output: Outputs): Outputs {
        const buffer = createOutputBuffer(device, sizes.maskLogits + sizes.lowResolutionLogits);
        buffers.push(buffer);
        return {
          ...output,
          maskLogits: wrap(props.output.maskLogits, 'float32', buffer, sizes.maskLogits),
          lowResolutionLogits: wrap(
            props.output.lowResolutionLogits,
            'float32',
            buffer,
            sizes.lowResolutionLogits,
            sizes.maskLogits * Float32Array.BYTES_PER_ELEMENT
          )
        };
      },
      setBackgroundScore(value: number) {
        checkpoint['sam_mask_decoder.pred_obj_score_head.layers.2.bias'].values[0] = value;
        const updated = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
        weights['sam_mask_decoder'].buffer.write(updated['sam_mask_decoder']);
      },
      setInputs(redValues: Float32Array, label: number, invalidImage: boolean) {
        const validity = new Uint32Array(sizes.maskLogits).fill(1);
        if (invalidImage) validity[31] = 0;
        red.buffer.write(redValues);
        redValidity.buffer.write(validity);
        labels.buffer.write(Uint32Array.of(label));
      },
      async reset() {
        direct.memoryState.buffer.write(Uint32Array.of(0, 0, 0));
        expect(await reset.run({state: {[props.memoryState]: named.memoryState.vector}})).toEqual(
          {}
        );
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }

  function destroy() {
    for (const execution of executions.reverse()) execution.destroy();
    for (const vector of vectors.reverse()) vector.destroy();
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
}

async function readWords<Outputs extends Record<string, Resource>>(outputs: Outputs) {
  return Object.fromEntries(
    await Promise.all(
      Object.entries(outputs).map(async ([name, {buffer}]) => [name, await readUint32(buffer)])
    )
  ) as Record<keyof Outputs, number[]>;
}

function asFloats(words: readonly number[]) {
  return new Float32Array(Uint32Array.from(words).buffer);
}

function expectClose(words: readonly number[], expected: readonly number[]) {
  const actual = asFloats(words);
  expect(actual).toHaveLength(expected.length);
  let maximumError = 0;
  for (let index = 0; index < actual.length; index++) {
    const difference = Math.abs(actual[index] - expected[index]);
    const tolerance = 8e-4 + 5e-4 * Math.abs(expected[index]);
    maximumError = Math.max(
      maximumError,
      Number.isFinite(difference) ? difference / tolerance : Infinity
    );
  }
  expect(maximumError).toBeLessThanOrEqual(1);
}

type FrameResources = ReturnType<ReturnType<typeof createFixtureHarness>['allocateOutputs']>;
type FrameWords = Record<keyof FrameResources, number[]>;

function expectAcceptedFrame(frame: FrameWords, expected: ReturnType<typeof computeFixtureFrame>) {
  expect(frame.complete).toEqual([1]);
  expectClose(frame.maskLogits, expected.maskLogits);
  expectClose(frame.lowResolutionLogits, expected.lowResolutionLogits);
  expectClose(frame.iou, [expected.iou]);
  expectClose(frame.objectScoreLogit, [expected.objectScoreLogit]);
}

it('replays named EfficientTAM frames bit for bit with direct calls through rejection, reprompt and reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  const reference = createEfficientTAMHistoryReference();
  try {
    const directSteps = {
      initialize: harness.prepareDirect('point'),
      track: harness.prepareDirect('track')
    };
    const namedSteps = {
      initialize: harness.prepareNamed('point'),
      track: harness.prepareNamed('track')
    };
    let previousBank = await readUint32(harness.named.memory.buffer);
    const frame = async (
      stage: FrameStage,
      red: Float32Array,
      label = 1,
      invalidImage = false,
      backgroundScore = 1
    ) => {
      harness.setInputs(red, label, invalidImage);
      const hasAnchor = reference.history.length !== 0;
      const accepted = !invalidImage && (stage === 'initialize' ? label <= 1 : hasAnchor);
      const expected = accepted
        ? computeFixtureFrame(
            red,
            stage === 'track' ? reference.history : [],
            stage === 'initialize' ? {labels: [label]} : undefined,
            backgroundScore
          )
        : undefined;
      expect(reference.apply(stage, expected?.memory)).toBe(accepted);
      directSteps[stage]();
      await namedSteps[stage]();
      const actual = await readWords(harness.named);
      expect(actual).toEqual(await readWords(harness.direct));
      expect(actual.memoryState).toEqual(reference.state);
      expect(actual.complete).toEqual([Number(accepted)]);
      if (expected) {
        expectAcceptedFrame(actual, expected);
        expectClose(actual.memory, reference.bank);
      } else {
        const frameOutputs = [
          actual.maskLogits,
          actual.lowResolutionLogits,
          actual.iou,
          actual.objectScoreLogit
        ];
        for (const words of frameOutputs) {
          expect(asFloats(words).every(Number.isNaN)).toBe(true);
        }
        expect(actual.memory).toEqual(previousBank);
      }
      previousBank = actual.memory;
    };

    const anchor = createFixtureRed([1.25, -0.75, -0.5, 1]);
    const reprompt = createFixtureRed([-1.1, 0.4, -0.6, 0.8]);
    await frame('track', anchor);
    await frame('initialize', anchor);
    await frame('track', reprompt, 1, true);
    // The seventh valid tracking frame replaces the oldest spatial slot, leaving its pointer live.
    for (let index = 0; index < 7; index++) {
      const occluded = index === 0;
      if (index <= 1) harness.setBackgroundScore(occluded ? -1 : 1);
      await frame(
        'track',
        createFixtureRed([0.15 * index - 0.6, 0.485, index % 2 ? -0.9 : 0.4, 0.7]),
        1,
        false,
        occluded ? -1 : 1
      );
    }
    await frame('initialize', reprompt, 2);
    await frame('initialize', reprompt, 0);
    await frame('track', anchor);

    await harness.reset();
    reference.apply('reset');
    expect(await readUint32(harness.named.memoryState.buffer)).toEqual([0, 0, 0]);
    expect(await readUint32(harness.named.memory.buffer)).toEqual(previousBank);
    await frame('track', anchor);
    await frame('initialize', anchor);
  } finally {
    harness.destroy();
  }
}, 120_000);

it('reads a marked historical pointer before overwriting its slot at cursor 15 and at the wrap to zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const directTrack = harness.prepareDirect('track');
    const namedTrack = harness.prepareNamed('track');
    // The small negative vision signal requires the marked pointer to flip the mask response.
    // After the write, the new spatial memory alone cannot keep that response positive.
    const red = createFixtureRed([-2e-6, -2e-6, -2e-6, -2e-6]);
    harness.setInputs(red, 1, false);
    const marker = 8;
    const pointerBase = 112;
    const pointerWidth = 8;
    for (const trackingCount of [15, 29]) {
      const reference = createEfficientTAMHistoryReference();
      const seedFrame = (ordinal: number, value: number) => ({
        spatial: [0, 0, 0, 0],
        pointer: [value, 0, 0, 0, -1 - ordinal / 64, 0, 0, 0]
      });
      const markedOrdinal = trackingCount - 14;
      reference.apply('initialize', seedFrame(0, -1));
      for (let ordinal = 1; ordinal <= trackingCount; ordinal++) {
        const value = ordinal === markedOrdinal ? marker : -1 - ordinal / 32;
        reference.apply('track', seedFrame(ordinal, value));
      }
      for (const output of [harness.named, harness.direct]) {
        output.memory.buffer.write(Float32Array.from(reference.bank));
        output.memoryState.buffer.write(Uint32Array.from(reference.state));
      }
      const markedOffset = pointerBase + pointerWidth * (trackingCount === 15 ? 1 : 15);
      expect(reference.bank[markedOffset]).toBe(marker);
      const seeded = asFloats(await readUint32(harness.named.memory.buffer));
      expect(seeded[markedOffset]).toBe(marker);
      expect(reference.state).toEqual([1, 15, trackingCount]);

      const live = computeFixtureFrame(red, reference.history);
      const history = reference.history;
      const repeatedAnchor = computeFixtureFrame(
        red,
        history.map(memory => ({...memory, pointer: history[0].pointer}))
      );
      expect(live.lowResolutionLogits[0]).toBeGreaterThan(
        repeatedAnchor.lowResolutionLogits[0] + 0.05
      );

      for (let step = 0; step < 2; step++) {
        const expected = computeFixtureFrame(red, reference.history);
        if (step === 1) {
          expect(live.lowResolutionLogits[0]).toBeGreaterThan(
            expected.lowResolutionLogits[0] + 0.05
          );
        }
        reference.apply('track', expected.memory);
        directTrack();
        await namedTrack();
        const actual = await readWords(harness.named);
        expect(actual).toEqual(await readWords(harness.direct));
        expectAcceptedFrame(actual, expected);
        expect(actual.memoryState).toEqual([1, 15, (trackingCount + step + 1) % 30]);
        expectClose(actual.memory, reference.bank);
        expectClose(
          actual.memory.slice(markedOffset, markedOffset + pointerWidth),
          [0.5, 0, 0, 0, -0.25, 0, 0, 0]
        );
      }
    }
  } finally {
    harness.destroy();
  }
}, 60_000);

it('tracks box and binary-mask anchors while rebinding one named tracker between two streams', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const namedTrack = harness.prepareNamed('track');
    const streams = (
      [
        {route: 'box', direct: harness.direct, named: harness.named, prompt: {box: true}},
        {
          route: 'mask',
          direct: harness.allocateOutputs(),
          named: harness.allocateOutputs(),
          prompt: {mask: harness.binaryMask}
        }
      ] as const
    ).map(stream => ({
      ...stream,
      reference: createEfficientTAMHistoryReference(),
      // The stage is shared on the named path. Each direct graph resolves physical views once.
      directTrack: harness.prepareDirect('track', stream.direct)
    }));
    for (const [index, stream] of streams.entries()) {
      const red = createFixtureRed(index === 0 ? [1, -1, 1, -1] : [-1, 1, 1, -1]);
      const expected = computeFixtureFrame(red, [], stream.prompt);
      stream.reference.apply('initialize', expected.memory);
      harness.setInputs(red, 1, false);
      harness.prepareDirect(stream.route, stream.direct)();
      await harness.prepareNamed(stream.route)(stream.named);
      const actual = await readWords(stream.named);
      expect(actual).toEqual(await readWords(stream.direct));
      expectAcceptedFrame(actual, expected);
      expect(actual.memoryState).toEqual([1, 0, 0]);
      expectClose(actual.memory, stream.reference.bank);
    }

    for (const [index, activeIndex] of [0, 1, 0, 1].entries()) {
      const active = streams[activeIndex];
      const inactive = streams[1 - activeIndex];
      const inactiveBefore = await readWords(inactive.named);
      const red = createFixtureRed([0.2 * index - 0.6, 0.3, index % 2 ? -0.4 : 1, -0.7]);
      const expected = computeFixtureFrame(red, active.reference.history);
      active.reference.apply('track', expected.memory);
      harness.setInputs(red, 1, false);
      active.directTrack();
      await namedTrack(active.named);
      const actual = await readWords(active.named);
      expect(actual).toEqual(await readWords(active.direct));
      expectAcceptedFrame(actual, expected);
      expect(actual.memoryState).toEqual(active.reference.state);
      expectClose(actual.memory, active.reference.bank);
      expect(await readWords(inactive.named)).toEqual(inactiveBefore);
    }
  } finally {
    harness.destroy();
  }
}, 90_000);

it('requires separate named output buffers where direct views can occupy disjoint aligned ranges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createFixtureHarness(device);
  try {
    const packed = harness.shareMaskBuffer(harness.direct);
    const red = createFixtureRed([1.25, -0.75, -0.5, 1]);
    harness.setInputs(red, 1, false);
    harness.prepareDirect('point', packed)();
    expect(await readUint32(packed.complete.buffer)).toEqual([1]);
    const expected = computeFixtureFrame(red, [], {labels: [1]});
    const masks = await readUint32(packed.maskLogits.buffer);
    expectClose(masks.slice(0, 1024), expected.maskLogits);
    expectClose(masks.slice(1024), expected.lowResolutionLogits);

    const named = harness.prepareNamed('point');
    await expect(named(harness.shareMaskBuffer(harness.named))).rejects.toThrow(
      'Expression output targets must not alias inputs or earlier outputs'
    );
    expect(await readUint32(harness.named.memoryState.buffer)).toEqual([0, 0, 0]);
  } finally {
    harness.destroy();
  }
}, 60_000);
