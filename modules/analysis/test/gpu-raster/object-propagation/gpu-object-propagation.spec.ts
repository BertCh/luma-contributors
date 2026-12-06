// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUObjectPropagation} from '../../../src/raster-analysis/object-propagation/index';
import type {GPURasterMaskWarpOutput} from '../../../src/raster-analysis/optical-flow/mask-warp/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  competingDisplacementsFrame,
  composeObjectFlowReference,
  float32DriftBoundaryFrame,
  fourTapObjectFlow,
  fullFrameObject,
  halfPixelOriginFrame,
  independentlyOrderedAxesFrame,
  integerCentreMembershipFrame,
  propagateObjectsReference,
  quarterPixelFrame,
  repeatedMatchesFrame,
  seededObjectFrames,
  translatedObjectsFrame,
  zeroBasedObjectsFrame,
  type FlowHistory,
  type ObjectPropagationFrame
} from './object-propagation-reference';

it('replays box and mask propagation across translation, fresh data, and invalid input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = translatedObjectsFrame();
  const pixelCount = frame.labels.length;
  const identity = {
    ...frame,
    horizontal: new Float32Array(pixelCount),
    vertical: new Float32Array(pixelCount),
    flowValidity: new Uint32Array(pixelCount).fill(1),
    visibility: new Uint32Array(pixelCount).fill(1)
  };
  const invalidBoxes = frame.boxes.slice();
  invalidBoxes[0] = NaN;
  expect(propagateObjectsReference(identity).complete).toBe(1);
  await compareFrames(device, [
    frame,
    identity,
    {...identity, flowComplete: 0},
    {...identity, inputComplete: 0},
    {...identity, objectIds: Uint32Array.of(7, 7, 0xffffffff)},
    {...identity, objectIds: Uint32Array.of(0xffffffff, 7, 0xffffffff)},
    {...identity, objectIds: Uint32Array.of(0xffffffff, 0xffffffff, 0xffffffff)},
    {...identity, boxes: invalidBoxes},
    {...identity, driftThreshold: NaN},
    frame
  ]);
});

it('matches competing samples, independent flow ranks and the one-pixel boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const repeated = repeatedMatchesFrame();
  await compareFrames(device, [repeated, {...repeated, driftThreshold: 5.5}, repeated]);
  await compareFrames(device, [competingDisplacementsFrame()]);
  await compareFrames(device, [float32DriftBoundaryFrame()]);
  await compareFrames(device, [independentlyOrderedAxesFrame()]);
  await compareFrames(device, [halfPixelOriginFrame()]);
});

it('propagates dense labels starting at zero and rewrites ages when the source gap changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = zeroBasedObjectsFrame();
  // The first labeled object's supplied age is 7, with a skipped-frame gap of four.
  await compareFrames(device, [
    {...frame, frameGap: 1},
    frame,
    {...frame, flowComplete: 0},
    {...frame, frameGap: 0}
  ]);
});

it('selects support by integer pixel centres at half-open box bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = integerCentreMembershipFrame();
  await compareFrames(device, [frame, {...frame, boxes: Float32Array.of(0, -0.5, 1, 0.5)}]);
});

it.each([
  {name: 'uniform history', firstTailFlow: -0.25, secondTailFlow: -0.5},
  {name: 'varying history', firstTailFlow: -0.75, secondTailFlow: -0.875}
])('chains four subpixel steps on the GPU with $name', async ({firstTailFlow, secondTailFlow}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = quarterPixelFrame();
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const makePort = createPortFactory(device, graph, buffers);
  const pixelCount = frame.labels.length;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const labels = makePort('reference-labels', 'uint32', pixelCount);
    labels.write(frame.labels);
    const boxes = makePort('reference-boxes', 'float32x4', 1);
    boxes.write(frame.boxes);
    const initialIds = makePort('reference-ids', 'uint32', 1);
    initialIds.write(frame.objectIds);
    const initialAge = makePort('initial-age', 'uint32', 1);
    initialAge.write(frame.age);
    const horizontal = makePort('step-horizontal', 'float32', pixelCount);
    horizontal.write(frame.horizontal);
    const firstHorizontal = makePort('first-horizontal', 'float32', pixelCount);
    const initialDisplacement = frame.horizontal.slice();
    initialDisplacement[pixelCount - 1] = firstTailFlow;
    firstHorizontal.write(initialDisplacement);
    const vertical = makePort('step-vertical', 'float32', pixelCount);
    vertical.write(frame.vertical);
    const visibility = makePort('visibility', 'uint32', pixelCount);
    visibility.write(frame.visibility);
    const parameters = makePort('parameters', 'float32', 1);
    parameters.write(Float32Array.of(frame.driftThreshold));

    const steps = Array.from({length: 4}, (_, step) => ({
      boxes: makePort(`boxes-${step}`, 'float32x4', 1),
      objectIds: makePort(`ids-${step}`, 'uint32', 1),
      age: makePort(`age-${step}`, 'uint32', 1),
      fraction: makePort(`fraction-${step}`, 'float32', 1),
      validity: makePort(`validity-${step}`, 'uint32', 1),
      drift: makePort(`drift-${step}`, 'uint32', 1),
      labels: makePort(`labels-${step}`, 'uint32', pixelCount),
      maskValidity: makePort(`mask-validity-${step}`, 'uint32', pixelCount),
      coverage: makePort(`coverage-${step}`, 'uint32', pixelCount),
      horizontal: makePort(`propagated-horizontal-${step}`, 'float32', pixelCount),
      vertical: makePort(`propagated-vertical-${step}`, 'float32', pixelCount),
      complete: makePort(`complete-${step}`, 'uint32', 1),
      unresolvedCount: makePort(`unresolved-${step}`, 'uint32', 1)
    }));
    for (const [index, step] of steps.entries()) {
      const previous = steps[index - 1];
      graph.add(
        new GPUObjectPropagation({
          id: `quarter-pixel-step-${index}`,
          grid: frame.grid,
          objectCount: 1,
          objects: {
            boxes: boxes.view,
            objectIds: previous?.objectIds.view ?? initialIds.view,
            age: previous?.age.view ?? initialAge.view
          },
          input: {
            id: 'fresh-labels',
            format: 'uint32',
            storage: {kind: 'buffer', values: labels.view}
          },
          flow: {u: index === 0 ? firstHorizontal.view : horizontal.view, v: vertical.view},
          previousToReference: previous && {u: previous.horizontal.view, v: previous.vertical.view},
          visibility: visibility.view,
          parameters: parameters.view,
          output: {
            boxes: step.boxes.view,
            objectIds: step.objectIds.view,
            age: step.age.view,
            propagatedFraction: step.fraction.view,
            validity: step.validity.view,
            drift: step.drift.view,
            mask: {
              values: step.labels.view,
              validity: step.maskValidity.view,
              coverage: step.coverage.view
            },
            currentToReference: {u: step.horizontal.view, v: step.vertical.view},
            status: {complete: step.complete.view, unresolvedCount: step.unresolvedCount.view}
          }
        })
      );
    }

    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    submitGraph(device, compiledGraph);
    const expectedAge = [8, 9, 10, 11];
    const expectedLeft = [1.75, 2, 2.25, 2.5];
    for (const [index, step] of steps.entries()) {
      expect(await step.age.read()).toEqual([expectedAge[index]]);
      expect(await step.boxes.read()).toEqual([
        expectedLeft[index],
        -0.5,
        expectedLeft[index] + 1,
        0.5
      ]);
      const expectedLabels = new Array<number>(pixelCount).fill(0xffffffff);
      expectedLabels[index < 2 ? 2 : 3] = 7;
      expect(await step.labels.read()).toEqual(expectedLabels);
      expect((await step.horizontal.read())[3]).toBe(-0.25 * (index + 1));
      expect(await step.fraction.read()).toEqual([1]);
      expect(await step.drift.read()).toEqual([0]);
      expect(await step.validity.read()).toEqual([1]);
      expect(await step.complete.read()).toEqual([1]);
      expect(await step.unresolvedCount.read()).toEqual([0]);
    }
    // At the tail, step two samples step one at 4.75. Same-index addition would give -1
    // for the varying fixture; bilinear transport gives -0.25 + (0.25 * -0.25 + 0.75 * -0.75).
    expect((await steps[1].horizontal.read())[pixelCount - 1]).toBe(secondTailFlow);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

type HistoryCheck = {
  initial: FlowHistory;
  feedback?: boolean;
  taps: readonly (readonly [number, number])[];
  inputs?: readonly (FlowHistory | undefined)[];
  certified?: readonly number[];
};

async function compareFrames(
  device: Device,
  frames: readonly ObjectPropagationFrame[],
  history?: HistoryCheck,
  expectedFrames?: readonly ReturnType<typeof propagateObjectsReference>[]
) {
  const first = frames[0];
  const pixelCount = first.labels.length;
  const objectCount = first.objectIds.length;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const makePort = createPortFactory(device, graph, buffers);
  let compiled: ReturnType<typeof graph.compile> | undefined;

  try {
    const objectIds = makePort('object-ids', 'uint32', objectCount);
    const boxes = makePort('boxes', 'float32x4', objectCount);
    const age = makePort('age', 'uint32', objectCount);
    const labels = makePort('labels', 'uint32', pixelCount);
    const sourceValidity = makePort('source-validity', 'uint32', pixelCount);
    const horizontal = makePort('horizontal', 'float32', pixelCount);
    const vertical = makePort('vertical', 'float32', pixelCount);
    const flowValidity = makePort('flow-validity', 'uint32', pixelCount);
    const visibility = makePort('visibility', 'uint32', pixelCount);
    const inputComplete = makePort('input-complete', 'uint32', 1);
    const flowComplete = makePort('flow-complete', 'uint32', 1);
    const frameGap = makePort('frame-gap', 'uint32', 1);
    const parameters = makePort('parameters', 'float32', 1);
    const makeFlowPorts = (id: string) => ({
      u: makePort(`${id}-u`, 'float32', pixelCount),
      v: makePort(`${id}-v`, 'float32', pixelCount)
    });
    const priorFlow = history && makeFlowPorts('prior-flow');
    const nextFlow = history && makeFlowPorts('next-flow');

    const output = {
      boxes: makePort('next-boxes', 'float32x4', objectCount),
      objectIds: makePort('next-ids', 'uint32', objectCount),
      age: makePort('next-age', 'uint32', objectCount),
      propagatedFraction: makePort('fraction', 'float32', objectCount),
      validity: makePort('box-validity', 'uint32', objectCount),
      drift: makePort('drift', 'uint32', objectCount),
      labels: makePort('next-labels', 'uint32', pixelCount),
      maskValidity: makePort('mask-validity', 'uint32', pixelCount),
      coverage: makePort('coverage', 'uint32', pixelCount),
      maskComplete: makePort('mask-complete', 'uint32', 1),
      maskUnresolvedCount: makePort('mask-unresolved-count', 'uint32', 1),
      complete: makePort('complete', 'uint32', 1),
      unresolvedCount: makePort('unresolved-count', 'uint32', 1)
    };
    const mask: GPURasterMaskWarpOutput<'uint32'> = {
      values: output.labels.view,
      validity: output.maskValidity.view,
      coverage: output.coverage.view,
      status: {complete: output.maskComplete.view, unresolvedCount: output.maskUnresolvedCount.view}
    };

    graph.add(
      new GPUObjectPropagation({
        grid: first.grid,
        objectCount,
        objects: {boxes: boxes.view, objectIds: objectIds.view, age: age.view},
        input: {
          id: 'previous-labels',
          format: 'uint32',
          storage: {kind: 'buffer', values: labels.view},
          validity: sourceValidity.view
        },
        flow: {u: horizontal.view, v: vertical.view},
        previousToReference: priorFlow && {
          u: priorFlow.u.view,
          v: priorFlow.v.view
        },
        flowValidity: flowValidity.view,
        visibility: visibility.view,
        inputComplete: inputComplete.view,
        flowComplete: flowComplete.view,
        frameGap: frameGap.view,
        parameters: parameters.view,
        output: {
          boxes: output.boxes.view,
          objectIds: output.objectIds.view,
          age: output.age.view,
          propagatedFraction: output.propagatedFraction.view,
          validity: output.validity.view,
          drift: output.drift.view,
          mask,
          currentToReference: nextFlow && {
            u: nextFlow.u.view,
            v: nextFlow.v.view
          },
          status: {
            complete: output.complete.view,
            unresolvedCount: output.unresolvedCount.view
          }
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    let firstOutput: Awaited<ReturnType<typeof readOutputs>> | undefined;
    const readOutputs = () => Promise.all(Object.values(output).map(port => port.readWords()));
    let referenceHistory = history?.initial;
    let replayHistory = history?.initial;
    for (const [index, frame] of frames.entries()) {
      const inputHistory = history?.inputs?.[index] ?? replayHistory;
      if (inputHistory && priorFlow) {
        priorFlow.u.write(inputHistory.horizontal);
        priorFlow.v.write(inputHistory.vertical);
      }
      objectIds.write(frame.objectIds);
      boxes.write(frame.boxes);
      age.write(frame.age);
      labels.write(frame.labels);
      sourceValidity.write(frame.sourceValidity);
      horizontal.write(frame.horizontal);
      vertical.write(frame.vertical);
      flowValidity.write(frame.flowValidity);
      visibility.write(frame.visibility);
      inputComplete.write(Uint32Array.of(frame.inputComplete));
      flowComplete.write(Uint32Array.of(frame.flowComplete));
      frameGap.write(Uint32Array.of(frame.frameGap ?? 1));
      parameters.write(Float32Array.of(frame.driftThreshold));
      output.maskComplete.write(Uint32Array.of(1));
      output.maskUnresolvedCount.write(Uint32Array.of(123));
      submitGraph(device, compiledGraph);

      const prior = history?.inputs?.[index] ?? referenceHistory;
      const composed = prior && composeObjectFlowReference(frame, prior);
      if (history && nextFlow && composed) {
        const [horizontal, vertical] = await Promise.all([nextFlow.u.read(), nextFlow.v.read()]);
        // All input and weight products in these fixtures are small dyadic fractions.
        expect(horizontal).toEqual(Array.from(composed.horizontal));
        expect(vertical).toEqual(Array.from(composed.vertical));
        expect([horizontal[0], vertical[0]]).toEqual(history.taps[index]);
        if (history.feedback) {
          replayHistory = {
            horizontal: Float32Array.from(horizontal),
            vertical: Float32Array.from(vertical)
          };
          referenceHistory = composed;
        }
      }
      const expected =
        expectedFrames?.[index] ?? propagateObjectsReference({...frame, ...composed});
      if (expectedFrames && index === 0) firstOutput = await readOutputs();
      if (expectedFrames && index > 0 && frame === first) {
        expect(await readOutputs()).toEqual(firstOutput);
      }
      for (const name of [
        'objectIds',
        'age',
        'validity',
        'drift',
        'labels',
        'maskValidity',
        'coverage'
      ] as const) {
        expect(await output[name].read(), name).toEqual(expected[name]);
      }
      expect(await output.complete.read()).toEqual([expected.complete]);
      if (frame.frameGap === 0) {
        expect(await output.age.read()).toEqual(
          Array.from(frame.age, (age, row) => (frame.objectIds[row] === 0xffffffff ? 0 : age))
        );
        expect(await output.complete.read()).toEqual([0]);
      }
      const certified = history?.certified?.[index];
      if (certified !== undefined) {
        expect(await output.maskValidity.read()).toEqual([certified]);
        expect(await output.propagatedFraction.read()).toEqual([certified]);
        expect(await output.complete.read()).toEqual([certified]);
      }
      if (history?.feedback && index === 2 && !history.certified) {
        expect(await output.maskValidity.read()).toEqual([0]);
        expect(await output.propagatedFraction.read()).toEqual([0]);
        expect(await output.complete.read()).toEqual([0]);
      }
      expect(await output.unresolvedCount.read()).toEqual([expected.unresolvedCount]);
      const unavailable = expected.maskValidity.filter(value => value === 0).length;
      expect(await output.maskComplete.read()).toEqual([Number(unavailable === 0)]);
      expect(await output.maskUnresolvedCount.read()).toEqual([unavailable]);
      // Allow one float32 rounding step for the grouped median and 1e-7 for fraction division.
      for (const [word, coordinate] of (await output.boxes.read()).entries()) {
        expect(Math.abs(coordinate - expected.boxes[word])).toBeLessThanOrEqual(1e-6);
      }
      for (const [row, fraction] of (await output.propagatedFraction.read()).entries()) {
        expect(Number.isFinite(fraction)).toBe(true);
        expect(Math.abs(fraction - expected.propagatedFraction[row])).toBeLessThanOrEqual(1e-7);
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}

function createPortFactory(device: Device, graph: GPUCommandGraph, buffers: Buffer[]) {
  return function makePort<Format extends 'uint32' | 'float32' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) {
    const guard = 0x4f123456;
    const byteOffset = Uint32Array.BYTES_PER_ELEMENT;
    const wordCount = length * (format === 'float32x4' ? 4 : 1);
    const buffer = createOutputBuffer(device, wordCount + 2);
    buffers.push(buffer);
    buffer.write(new Uint32Array(wordCount + 2).fill(guard));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      view: graph.createDataView(handle, {format, length, byteOffset}),
      write(values: Float32Array | Uint32Array) {
        buffer.write(values, byteOffset);
      },
      async readWords() {
        return (await readUint32(buffer)).slice(1, -1);
      },
      async read() {
        const words = await readUint32(buffer);
        expect(words).toHaveLength(wordCount + 2);
        expect(words[0]).toBe(guard);
        expect(words[wordCount + 1]).toBe(guard);
        const content = Uint32Array.from(words.slice(1, -1));
        return Array.from(format === 'uint32' ? content : new Float32Array(content.buffer));
      }
    };
  };
}

it('cannot recover a one-pixel object from an out-of-image composed history', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = fullFrameObject(1, 1);
  await compareFrames(
    device,
    [-3 / 8, -3 / 8, 3 / 8].map(movement => ({
      ...frame,
      horizontal: Float32Array.of(movement)
    })),
    {
      initial: {horizontal: Float32Array.of(0), vertical: Float32Array.of(0)},
      feedback: true,
      taps: [
        [-3 / 8, 0],
        [NaN, NaN],
        [NaN, NaN]
      ]
    }
  );
});

it('uses all four history taps and ignores a missing tap only at zero weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {frame, history} = fourTapObjectFlow();
  const invalid = {...history, horizontal: history.horizontal.slice()};
  invalid.horizontal[2] = NaN;
  const centered = {
    ...frame,
    horizontal: new Float32Array(4),
    vertical: new Float32Array(4)
  };
  // Tap weights (3,1,9,3)/16 give added flow (-1/64,-5/32).
  await compareFrames(device, [frame, frame, centered], {
    initial: history,
    inputs: [history, invalid, invalid],
    taps: [
      [15 / 64, 19 / 32],
      [NaN, NaN],
      [0, 0]
    ]
  });
});

it('replays 24 seeded asymmetric object masks with invalid flows and bit-identical output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = seededObjectFrames();
  const replay = [...cases, cases[0]];
  await compareFrames(
    device,
    replay.map(sample => sample.frame),
    undefined,
    replay.map(sample => sample.expected)
  );
}, 30_000);

it('rejects a composed point strictly below the included left edge and accepts the exact edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = fullFrameObject(1, 1);
  const initial = {horizontal: Float32Array.of(0), vertical: Float32Array.of(0)};
  await compareFrames(
    device,
    [-(2 ** -26), -0.5, 0, -0.5].map(movement => ({
      ...frame,
      horizontal: Float32Array.of(movement)
    })),
    {
      initial,
      feedback: true,
      inputs: [initial, undefined, initial, undefined],
      taps: [
        [-(2 ** -26), 0],
        [NaN, NaN],
        [0, 0],
        [-0.5, 0]
      ],
      certified: [1, 0, 1, 1]
    }
  );
});
