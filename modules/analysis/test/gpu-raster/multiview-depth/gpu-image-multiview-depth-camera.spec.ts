// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {refineSparseReconstructionOnGPU, type SparseReconstruction} from '@luma.gl/graph/gpu-sfm';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  resolveMultiviewDepthProps,
  type GPUImageMultiviewDepthImage
} from '../../../src/raster-analysis/multiview-depth/gpu-image-multiview-depth';
import {
  packMultiviewDepthCameraPoses,
  type MultiviewDepthCameraConditioning
} from '../../../src/raster-analysis/multiview-depth/multiview-depth-camera-conditioning';
import {createMultiviewDepthNodes} from '../../../src/raster-analysis/multiview-depth/multiview-depth-nodes';
import {prepareMultiviewDepthCameras} from '../../../src/raster-analysis/multiview-depth/sparse-reconstruction-cameras';
import {
  planMultiviewDepthWeights,
  type MultiviewDepthWeightLayout
} from '../../../src/raster-analysis/multiview-depth/multiview-depth-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {makeDepthCameraFixture} from './multiview-depth-camera-fixture';
import {getImageOnlyBaselinePlan} from './multiview-depth-image-only-baseline';
import {
  CAMERA_FIXTURE_MAXIMUM_SHARD_BYTES,
  CAMERA_FIXTURE_MODEL,
  computeMultiviewDepthReference,
  encodeKnownDepthCamerasReference,
  FIXTURE_ATTENTION_SUMMARY_BYTES,
  FIXTURE_HEIGHT,
  FIXTURE_MAXIMUM_SHARD_BYTES,
  FIXTURE_MODEL,
  FIXTURE_VIEW_COUNT,
  FIXTURE_WIDTH,
  makeConditionedDepthFixture,
  makeDepthFixture
} from './multiview-depth-reference';

const ID = 'multiview-camera-fixture';
const OBSERVED_STAGES = [
  'camera-token-norm',
  'camera-encoder-block-0-join',
  'camera-encoder-tokens',
  'camera-token-injection',
  'block-5-attended',
  'camera-features'
];

function expectClose(name: string, actual: ArrayLike<number>, expected: number[]) {
  const tolerance = 4e-4;
  const relativeTolerance = 1e-3;
  expect(actual.length, name).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    const difference = Math.abs(actual[index] - value);
    expect(Number.isFinite(difference), `${name}[${index}]`).toBe(true);
    expect(difference, `${name}[${index}]`).toBeLessThanOrEqual(
      tolerance + relativeTolerance * Math.abs(value)
    );
  }
}

function makeLayout(includeCameraEncoder: boolean, wideCameraFixture = false) {
  return planMultiviewDepthWeights(
    ID,
    wideCameraFixture ? CAMERA_FIXTURE_MODEL : FIXTURE_MODEL,
    wideCameraFixture ? CAMERA_FIXTURE_MAXIMUM_SHARD_BYTES : FIXTURE_MAXIMUM_SHARD_BYTES,
    includeCameraEncoder
  );
}

type FixtureOptions = {
  cameraConditioning?: MultiviewDepthCameraConditioning;
  replayCamera?: MultiviewDepthCameraConditioning;
  legacyImageOnly?: boolean;
};

async function runFixture(
  device: Device,
  layout: MultiviewDepthWeightLayout,
  fixture: ReturnType<typeof makeDepthFixture>,
  {cameraConditioning, replayCamera, legacyImageOnly}: FixtureOptions = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function importBuffer<Format extends 'float32' | 'uint32'>(buffer: Buffer, format: Format) {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `${ID}-buffer-${buffers.length}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length: buffer.byteLength / 4})};
  }
  const input = (values: Float32Array) =>
    importBuffer(createInputBuffer(device, values), 'float32');
  const allocate = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    importBuffer(createOutputBuffer(device, length), format);
  function band(id: string, index: number): GPUImageMultiviewDepthImage[number] {
    return {
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: input(fixture.colorBands[index]).view}
    };
  }

  try {
    const width = FIXTURE_WIDTH;
    const height = FIXTURE_HEIGHT;
    const viewCount = FIXTURE_VIEW_COUNT;
    const grid = {width, height};
    const pixelCount = width * height * viewCount;
    const shards = fixture.shards.slice(0, layout.shardLengths.length).map(input);
    const depth = allocate('float32', pixelCount);
    const confidence = allocate('float32', pixelCount);
    const validity = allocate('uint32', pixelCount);
    const extrinsics = allocate('float32', viewCount * 12);
    const intrinsics = allocate('float32', viewCount * 9);
    const complete = allocate('uint32', 1);
    const poseInput =
      cameraConditioning && replayCamera
        ? input(packMultiviewDepthCameraPoses(cameraConditioning, grid, viewCount))
        : undefined;
    const resolved = resolveMultiviewDepthProps(
      {
        id: ID,
        device,
        grid,
        viewCount,
        cameraConditioning,
        cameraPoseParameters: poseInput?.view,
        image: [band('red', 0), band('green', 1), band('blue', 2)],
        weights: {
          buffers: shards.map(shard => shard.view),
          maximumShardBytes: replayCamera
            ? CAMERA_FIXTURE_MAXIMUM_SHARD_BYTES
            : FIXTURE_MAXIMUM_SHARD_BYTES
        },
        output: {
          depth: depth.view,
          confidence: confidence.view,
          extrinsics: extrinsics.view,
          intrinsics: intrinsics.view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      },
      replayCamera ? CAMERA_FIXTURE_MODEL : FIXTURE_MODEL,
      FIXTURE_ATTENTION_SUMMARY_BYTES
    );
    const captures = new Map<string, Buffer>();
    const scheduled = legacyImageOnly
      ? {...resolved, plan: getImageOnlyBaselinePlan(resolved.plan)}
      : resolved;
    for (const node of createMultiviewDepthNodes(graph, scheduled, (stage, view) => {
      if (!OBSERVED_STAGES.includes(stage)) return [];
      const copy = allocate('float32', view.length);
      captures.set(stage, copy.buffer);
      return [
        createWGSLKernelNode(graph, {
          id: `capture-${stage}`,
          operation: 'ObserveImageMultiviewDepth',
          invocationCount: view.length,
          bindings: [
            {name: 'source', view, type: 'f32', access: 'read'},
            {name: 'destination', view: copy.view, type: 'f32', access: 'read_write'}
          ],
          body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
        })
      ];
    }))
      graph.add(node);
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    const words = {
      depth: await readUint32(depth.buffer),
      confidence: await readUint32(confidence.buffer),
      validity: await readUint32(validity.buffer),
      extrinsics: await readUint32(extrinsics.buffer),
      intrinsics: await readUint32(intrinsics.buffer),
      complete: await readUint32(complete.buffer)
    };
    expect(words.validity).toEqual(new Array(pixelCount).fill(1));
    const stages = new Map<string, number[]>();
    for (const [stage, buffer] of captures) stages.set(stage, await readFloat32(buffer));

    const replayStages = new Map<string, number[]>();
    if (replayCamera && poseInput && cameraConditioning) {
      poseInput.buffer.write(packMultiviewDepthCameraPoses(replayCamera, grid, viewCount));
      submitGraph(device, compiled);
      expect(await readUint32(complete.buffer)).toEqual([1]);
      for (const [stage, buffer] of captures) replayStages.set(stage, await readFloat32(buffer));
      poseInput.buffer.write(packMultiviewDepthCameraPoses(cameraConditioning, grid, viewCount));

      const weight = layout.tensors.find(
        tensor => tensor.name === 'model.cam_enc.trunk_norm.bias'
      )!;
      const buffer = shards[weight.shard].buffer;
      buffer.write(Float32Array.of(NaN), weight.offset * 4);
      submitGraph(device, compiled);
      expect(await readUint32(complete.buffer)).toEqual([0]);
      expect(await readUint32(validity.buffer)).toEqual(new Array(pixelCount).fill(0));
      for (const result of [depth, confidence, extrinsics, intrinsics]) {
        expect((await readFloat32(result.buffer)).every(Number.isNaN)).toBe(true);
      }
      buffer.write(fixture.tensors.get(weight.name)!, weight.offset * 4);
      submitGraph(device, compiled);
      expect(await readUint32(complete.buffer)).toEqual([1]);
      expect(await readUint32(extrinsics.buffer)).toEqual(words.extrinsics);
    }
    return {words, stages, replayStages};
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}

it('uses the known-camera tokens in multiview depth and extrinsics and clears invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const layout = makeLayout(true, true);
  const fixture = makeConditionedDepthFixture(layout);
  const {cameraConditioning, expectedPoses} = makeDepthCameraFixture();
  const {normalizedTokens, joinedAttention, encodedTokens} = encodeKnownDepthCamerasReference(
    fixture.tensors,
    expectedPoses,
    CAMERA_FIXTURE_MODEL
  );
  const expected = computeMultiviewDepthReference(
    fixture.tensors,
    fixture.colorBands,
    'first',
    [encodedTokens[0], undefined, encodedTokens[1]],
    CAMERA_FIXTURE_MODEL
  );
  // For the first camera only, world-to-camera translation y equals center x.
  const replayExtrinsics = cameraConditioning.extrinsics.slice();
  replayExtrinsics[7] = -2;
  const replayCamera = {...cameraConditioning, extrinsics: replayExtrinsics};
  const {words, stages, replayStages} = await runFixture(device, layout, fixture, {
    cameraConditioning,
    replayCamera
  });
  expectClose('camera-token-norm', stages.get('camera-token-norm')!, normalizedTokens.flat());
  expectClose(
    'camera-encoder-block-0-join',
    stages.get('camera-encoder-block-0-join')!,
    joinedAttention.flat()
  );
  expectClose('camera-encoder-tokens', stages.get('camera-encoder-tokens')!, encodedTokens.flat());
  for (const stage of OBSERVED_STAGES.slice(3)) {
    expectClose(stage, stages.get(stage)!, expected.stages[stage]);
  }
  for (const key of ['depth', 'confidence', 'extrinsics', 'intrinsics'] as const) {
    expectClose(key, new Float32Array(Uint32Array.from(words[key]).buffer), expected[key]);
  }
  const changedPose = [-2, ...expectedPoses[0].slice(1)];
  const changed = encodeKnownDepthCamerasReference(
    fixture.tensors,
    [changedPose, expectedPoses[1]],
    CAMERA_FIXTURE_MODEL
  );
  expectClose(
    'replayed camera-token-norm',
    replayStages.get('camera-token-norm')!,
    changed.normalizedTokens.flat()
  );
  expectClose(
    'replayed camera encoder',
    replayStages.get('camera-encoder-tokens')!,
    changed.encodedTokens.flat()
  );
  const before = stages.get('camera-token-norm')!;
  const after = replayStages.get('camera-token-norm')!;
  expect(before[0] - after[0]).toBeGreaterThan(10);
  expect(after.slice(CAMERA_FIXTURE_MODEL.width)).toEqual(before.slice(CAMERA_FIXTURE_MODEL.width));
}, 120_000);

it('conditions multiview depth on upstream hybrid bundle adjustment in RGB order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Unit baseline. Observations use the true landmarks, the initial map has an X error.
  const seed: SparseReconstruction = {
    cameras: ['left', 'right'].map((imageId, index) => ({
      imageId,
      intrinsics: [21, 14, 21, 14],
      worldToCamera: [1, 0, 0, -index, 0, 1, 0, 0, 0, 0, 1, 0]
    })),
    points: Array.from({length: 24}, (_, row) => {
      const x = Math.sin(row);
      const y = Math.cos(1.3 * row);
      const z = 4 + Math.cos(0.7 * row);
      return {
        position: [x + 0.05, y, z],
        observations: ['left', 'right'].map((imageId, index) => ({
          imageId,
          pixel: [21 + (21 * (x - index)) / z, 14 + (14 * y) / z]
        }))
      };
    })
  };
  const {reconstruction, initialCost, finalCost} = await refineSparseReconstructionOnGPU(
    device,
    seed,
    {iterations: 6}
  );
  expect(finalCost).toBeLessThan(initialCost * 0.001);
  const {cameraConditioning} = prepareMultiviewDepthCameras(
    {...reconstruction, unregisteredImageIds: ['missing']},
    ['right', 'missing', 'left'],
    {width: FIXTURE_WIDTH, height: FIXTURE_HEIGHT},
    2
  );
  const layout = makeLayout(true);
  const fixture = makeDepthFixture(layout, 'first');
  const {stages} = await runFixture(device, layout, fixture, {cameraConditioning});
  const expected = encodeKnownDepthCamerasReference(
    fixture.tensors,
    [2, 0].map(center => [center, 0, 0, 0, 0, 0, 1, Math.PI / 2, Math.PI / 2])
  );
  expectClose(
    'refined camera tokens',
    stages.get('camera-encoder-tokens')!,
    expected.encodedTokens.flat()
  );
}, 120_000);

it('keeps every image-only output word with an all-zero camera mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const layout = makeLayout(true);
  const fixture = makeDepthFixture(layout);
  const {cameraConditioning} = makeDepthCameraFixture();
  const imageOnly = await runFixture(device, makeLayout(false), fixture);
  const masked = await runFixture(device, layout, fixture, {
    cameraConditioning: {...cameraConditioning, mask: [0, 0, 0]}
  });
  expect(masked.words).toEqual(imageOnly.words);
  expect(masked.stages).toEqual(imageOnly.stages);
  expect(masked.stages.has('camera-encoder-tokens')).toBe(false);
}, 120_000);

it('matches all pre-change image-only output words on the same adapter', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const layout = makeLayout(false);
  const fixture = makeDepthFixture(layout);
  const legacy = await runFixture(device, layout, fixture, {legacyImageOnly: true});
  const candidate = await runFixture(device, layout, fixture);
  expect(candidate.words).toEqual(legacy.words);
}, 120_000);
