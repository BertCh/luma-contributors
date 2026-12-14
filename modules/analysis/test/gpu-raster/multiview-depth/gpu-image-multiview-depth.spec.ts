// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  resolveMultiviewDepthProps,
  type GPUImageMultiviewDepthImage,
  type GPUImageMultiviewDepthProps
} from '../../../src/raster-analysis/multiview-depth/gpu-image-multiview-depth';
import {createMultiviewDepthNodes} from '../../../src/raster-analysis/multiview-depth/multiview-depth-nodes';
import {planMultiviewDepthWeights} from '../../../src/raster-analysis/multiview-depth/multiview-depth-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeMultiviewDepthReference,
  FIXTURE_ATTENTION_SUMMARY_BYTES,
  FIXTURE_BACKBONE,
  FIXTURE_HEIGHT,
  FIXTURE_MAXIMUM_SHARD_BYTES,
  FIXTURE_MODEL,
  FIXTURE_VIEW_COUNT,
  FIXTURE_WIDTH,
  makeDepthFixture,
  perturbDepthFixtureView
} from './multiview-depth-reference';

function expectClose(name: string, actual: number[], expected: number[]) {
  expect(actual.length, name).toBe(expected.length);
  const absoluteTolerance = 4e-4;
  const relativeTolerance = 1e-3;
  let worst = 0;
  let indexOfWorst = 0;
  for (const [index, value] of expected.entries()) {
    const difference = Math.abs(actual[index] - value);
    const bound = absoluteTolerance + relativeTolerance * Math.abs(value);
    const ratio = Number.isFinite(difference) ? difference / bound : Infinity;
    if (ratio > worst) {
      worst = ratio;
      indexOfWorst = index;
    }
  }
  expect(
    worst,
    `${name}[${indexOfWorst}] GPU ${actual[indexOfWorst]} CPU ${expected[indexOfWorst]}`
  ).toBeLessThanOrEqual(1);
}

it.each([
  'saddle-balanced',
  'first'
] as const)('matches the three-view float64 oracle with %s reference selection and replay', async referenceViewStrategy => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  let serial = 0;
  function importBuffer<Format extends 'float32' | 'uint32'>(buffer: Buffer, format: Format) {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `multiview-fixture-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length: buffer.byteLength / 4})};
  }
  const upload = (values: Float32Array) =>
    importBuffer(createInputBuffer(device, values), 'float32').view;
  const output = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    importBuffer(createOutputBuffer(device, length), format);
  function band(
    name: string,
    values: GraphDataView<'float32'>,
    validity?: GraphDataView<'uint32'>
  ): GPUImageMultiviewDepthImage[number] {
    return {id: name, format: 'float32', storage: {kind: 'buffer', values}, validity};
  }

  try {
    const {width, height, viewCount} = {
      width: FIXTURE_WIDTH,
      height: FIXTURE_HEIGHT,
      viewCount: FIXTURE_VIEW_COUNT
    };
    const maximumShardBytes = FIXTURE_MAXIMUM_SHARD_BYTES;
    const layout = planMultiviewDepthWeights('multiview-fixture', FIXTURE_MODEL, maximumShardBytes);
    const fixture = makeDepthFixture(layout, referenceViewStrategy);
    const expected = computeMultiviewDepthReference(
      fixture.tensors,
      fixture.colorBands,
      referenceViewStrategy
    );
    const pixelCount = width * height * viewCount;
    const mask = new Uint32Array(pixelCount).fill(1);
    const redValidity = importBuffer(createInputBuffer(device, mask), 'uint32');
    const depth = output('float32', pixelCount);
    const confidence = output('float32', pixelCount);
    const cameraWords = 2 + viewCount * (12 + 9);
    const camera = output('float32', cameraWords);
    camera.buffer.write(
      Float32Array.from({length: cameraWords}, (_, index) =>
        index === 0 ? 314 : index === cameraWords - 1 ? -271 : 0
      )
    );
    const extrinsics = graph.createDataView(camera.view.buffer, {
      format: 'float32',
      length: viewCount * 12,
      byteOffset: 4
    });
    const intrinsics = graph.createDataView(camera.view.buffer, {
      format: 'float32',
      length: viewCount * 9,
      byteOffset: 4 + viewCount * 12 * 4
    });
    const validity = output('uint32', pixelCount);
    const complete = output('uint32', 1);
    const red = importBuffer(createInputBuffer(device, fixture.colorBands[0]), 'float32');
    const shards = fixture.shards.map(shard =>
      importBuffer(createInputBuffer(device, shard), 'float32')
    );
    const props: GPUImageMultiviewDepthProps = {
      id: 'multiview-fixture',
      device,
      grid: {width, height},
      viewCount,
      referenceViewStrategy: referenceViewStrategy === 'first' ? 'first' : undefined,
      image: [
        band('red', red.view, redValidity.view),
        band('green', upload(fixture.colorBands[1])),
        band('blue', upload(fixture.colorBands[2]))
      ],
      weights: {buffers: shards.map(shard => shard.view), maximumShardBytes},
      output: {
        depth: depth.view,
        confidence: confidence.view,
        extrinsics,
        intrinsics,
        validity: validity.view,
        status: {complete: complete.view}
      }
    };

    const resolved = resolveMultiviewDepthProps(
      props,
      FIXTURE_MODEL,
      FIXTURE_ATTENTION_SUMMARY_BYTES
    );
    expect(
      resolved.plan.steps.flatMap(step =>
        step.kind === 'attention' && step.name.startsWith('block-5-') ? [step.shape.queryCount] : []
      )
    ).toEqual([9, 9, 3]);
    const captured = new Map<string, Buffer>();
    // Reuse exactly the production schedule with narrower random-weight tensors. Keep
    // observations in caller-owned buffers so later transient reuse cannot alter a tap.
    for (const node of createMultiviewDepthNodes(graph, resolved, (stage, view) => {
      const snapshot = output('float32', view.length);
      captured.set(stage, snapshot.buffer);
      return [
        createWGSLKernelNode(graph, {
          id: `capture-${stage}`,
          operation: 'ObserveImageMultiviewDepth',
          invocationCount: view.length,
          bindings: [
            {name: 'source', view, type: 'f32', access: 'read'},
            {name: 'destination', view: snapshot.view, type: 'f32', access: 'read_write'}
          ],
          body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
        })
      ];
    }))
      graph.add(node);
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(await readUint32(validity.buffer)).toEqual(new Array(pixelCount).fill(1));
    expect([...captured.keys()].sort()).toEqual(Object.keys(expected.stages).sort());
    const actualStages = new Map<string, number[]>();
    for (const [stage, buffer] of captured) {
      const actual = await readFloat32(buffer);
      actualStages.set(stage, actual);
      // Includes all rows and both heads after the global gathers and joins.
      expectClose(stage, actual, expected.stages[stage]);
    }
    const beforeDepth = await readFloat32(depth.buffer);
    expectClose('depth', beforeDepth, expected.depth);
    expectClose('confidence', await readFloat32(confidence.buffer), expected.confidence);

    async function readCamera() {
      const words = await readFloat32(camera.buffer);
      expect(words[0]).toBe(314);
      expect(words[cameraWords - 1]).toBe(-271);
      return {
        extrinsics: words.slice(1, 1 + viewCount * 12),
        intrinsics: words.slice(1 + viewCount * 12, -1)
      };
    }
    const cameraResults = await readCamera();
    expectClose('extrinsics', cameraResults.extrinsics, expected.extrinsics);
    expectClose('intrinsics', cameraResults.intrinsics, expected.intrinsics);

    // Tail patch (x=2, y=1, zero-based) has horizontal coordinate 3. Unlike the first pair,
    // the second pair in an eight-channel head rotates by 3 / sqrt(100).
    const raw = actualStages.get('block-4-query-norm')!;
    const rotated = actualStages.get('block-4-rotary-query')!;
    const headWidth = FIXTURE_MODEL.width / FIXTURE_MODEL.headCount;
    const patchHead = 6 * headWidth;
    const real = raw[patchHead + 5];
    const imaginary = raw[patchHead + 7];
    expectClose('unrotated second pair', [real, imaginary], [1, 0]);
    expectClose(
      'second horizontal rotary pair',
      [rotated[patchHead + 5], rotated[patchHead + 7]],
      [
        real * Math.cos(0.3) - imaginary * Math.sin(0.3),
        imaginary * Math.cos(0.3) + real * Math.sin(0.3)
      ]
    );

    function replaceWeight(name: string, values: Float32Array) {
      const tensor = layout.tensors.find(entry => entry.name === `${FIXTURE_BACKBONE}.${name}`)!;
      shards[tensor.shard].buffer.write(values, tensor.offset * 4);
    }

    function writeClassTokens(value: number) {
      const classToken = new Float32Array(FIXTURE_MODEL.width);
      replaceWeight('blocks.0.ls1.gamma', classToken);
      classToken[0] = value;
      replaceWeight('cls_token', classToken);
    }

    if (referenceViewStrategy === 'first') {
      const changed = perturbDepthFixtureView(fixture.colorBands);
      const after = computeMultiviewDepthReference(fixture.tensors, changed, 'first');
      const plane = width * height;
      expect(
        beforeDepth
          .slice(0, plane)
          .some((value, pixel) => Math.abs(value - beforeDepth[plane + pixel]) > 1e-6)
      ).toBe(true);
      // Only replace B's red plane. A and C stay byte-identical.
      red.buffer.write(changed[0].subarray(plane, 2 * plane), plane * 4);
      submitGraph(device, compiled);
      expect(await readUint32(complete.buffer)).toEqual([1]);
      const viewWords = 7 * FIXTURE_MODEL.width;
      const local = await readFloat32(captured.get('block-4-attended')!);
      expectClose(
        'unchanged local rows for A',
        local.slice(0, viewWords),
        actualStages.get('block-4-attended')!.slice(0, viewWords)
      );
      const global = await readFloat32(captured.get('block-5-attended')!);
      expectClose(
        'striped global attention after perturbing B',
        global,
        after.stages['block-5-attended']
      );
      expect(global[0] - actualStages.get('block-5-attended')![0]).toBeGreaterThan(2);
      const afterDepth = await readFloat32(depth.buffer);
      expectClose('depth after perturbing B', afterDepth, after.depth);
      expect(
        beforeDepth
          .slice(0, plane)
          .some((value, pixel) => Math.abs(value - afterDepth[pixel]) > 1e-6)
      ).toBe(true);

      // The same inputs remain usable when reference scoring is bypassed.
      for (const classValue of [0, 1e20]) {
        writeClassTokens(classValue);
        submitGraph(device, compiled);
        expect(await readUint32(complete.buffer)).toEqual([1]);
      }
    } else {
      expect(expected.reference).toBe(1);
      expect(expected.referenceAfterBlock3).toBe(2);
      const weights = fixture.tensors.get(`${FIXTURE_BACKBONE}.camera_token`)!;
      const injection = actualStages.get('camera-token-injection')!;
      const channels = FIXTURE_MODEL.width;
      for (const [viewIndex, token] of [1, 0, 1].entries()) {
        const start = viewIndex * 7 * channels;
        expect(injection.slice(start, start + channels)).toEqual(
          Array.from(weights.subarray(token * channels, (token + 1) * channels))
        );
      }

      async function expectCleared() {
        expect(await readUint32(complete.buffer)).toEqual([0]);
        expect(await readUint32(validity.buffer)).toEqual(new Array(pixelCount).fill(0));
        expect((await readFloat32(depth.buffer)).every(Number.isNaN)).toBe(true);
        expect((await readFloat32(confidence.buffer)).every(Number.isNaN)).toBe(true);
        const cleared = await readCamera();
        expect(cleared.extrinsics.every(Number.isNaN)).toBe(true);
        expect(cleared.intrinsics.every(Number.isNaN)).toBe(true);
      }
      for (const classValue of [0, 1e20]) {
        writeClassTokens(classValue);
        // Position row zero and the first three blocks’ residual updates are zero.
        // Both otherwise valid scenes therefore have unusable reference metrics.
        submitGraph(device, compiled);
        await expectCleared();

        // Restore usable results so the next refusal must clear a complete submission.
        replaceWeight('cls_token', fixture.tensors.get(`${FIXTURE_BACKBONE}.cls_token`)!);
        replaceWeight(
          'blocks.0.ls1.gamma',
          fixture.tensors.get(`${FIXTURE_BACKBONE}.blocks.0.ls1.gamma`)!
        );
        submitGraph(device, compiled);
        expect(await readUint32(complete.buffer)).toEqual([1]);
      }
      redValidity.buffer.write(Uint32Array.of(0), (pixelCount - 1) * 4);
      submitGraph(device, compiled);
      await expectCleared();
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}, 120_000);
