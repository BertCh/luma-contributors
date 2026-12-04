// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {
  GPUVideoSegmentAnything2,
  getSAM2VideoFrameParameterValues,
  getSAM2VideoMemorySizes,
  getSAM2VideoWeightLayout,
  prepareSAM2VideoWeights,
  type GPUVideoSegmentAnything2Props
} from '../../../src/raster-analysis/segment-anything-2/video/index';
import {planSAM2Encoder} from '../../../src/raster-analysis/segment-anything-2/sam2-encoder';
import {getSAM2OutputSizes} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {planSAM2VideoFrame} from '../../../src/raster-analysis/segment-anything-2/sam2-video-frame';
import {getSAM2WeightLayout} from '../../../src/raster-analysis/segment-anything-2/sam2-weights';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {TEST_GRID, TEST_MODEL} from './sam2-fixture';
import {
  pointerAgeSineReference,
  videoFrameReference,
  videoTestEmbedding,
  VIDEO_TEST_MEMORY_CHANNELS,
  VIDEO_TEST_MODEL,
  VIDEO_TEST_ROWS
} from './sam2-video-reference';

type Context = ReturnType<typeof createKernelAuditContext>;

function persistentView<Format extends 'float32' | 'uint32'>(
  context: Context,
  id: string,
  format: Format,
  length: number
) {
  const buffer = context.graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE});
  return context.graph.createDataView(buffer, {format, length});
}

function getWeightViews(context: Context, stage: GPUVideoSegmentAnything2Props['stage']) {
  return Object.fromEntries(
    Object.entries(getSAM2VideoWeightLayout(stage).groupLengths).map(([name, length]) => [
      name,
      context.view('float32', length)
    ])
  );
}

function getInitializeProps(
  context: Context
): Extract<GPUVideoSegmentAnything2Props, {stage: 'initialize'}> {
  const sizes = getSAM2OutputSizes(TEST_GRID, false);
  const capacity = 3;
  const memory = getSAM2VideoMemorySizes(capacity);
  return {
    stage: 'initialize',
    grid: TEST_GRID,
    device: context.device,
    memoryCapacity: capacity,
    features: {
      embedding: context.view('float32', sizes.embedding),
      highResolutionFeatures: [
        context.view('float32', sizes.highResolutionFeatures[0]),
        context.view('float32', sizes.highResolutionFeatures[1])
      ],
      status: {complete: context.view('uint32', 1)}
    },
    points: {count: 1, coordinates: context.view('float32', 2), labels: context.view('uint32', 1)},
    parameters: context.view('uint32', 3),
    memory: persistentView(context, 'memory', 'float32', memory.memory),
    memoryState: persistentView(context, 'memory-state', 'uint32', memory.memoryState),
    weights: getWeightViews(context, 'initialize'),
    output: {
      lowResolutionLogits: context.view('float32', sizes.lowResolutionLogits),
      maskLogits: context.view('float32', sizes.maskLogits),
      iou: context.view('float32', 1),
      objectScoreLogit: context.view('float32', 1),
      status: {
        complete: context.view('uint32', 1),
        overflow: context.view('uint32', 1),
        inputIncomplete: context.view('uint32', 1)
      }
    }
  };
}

it('refuses malformed views, state capacity, prompts, and unsupported status fields at construction', () => {
  const context = createKernelAuditContext('sam2-video-refusals');
  try {
    const props = getInitializeProps(context);
    const {output, features} = props;
    const noStorage = context.graph.createTransientBuffer({
      id: 'video-copy-only',
      byteLength: 12,
      usage: Buffer.COPY_SRC
    });
    const stageError = "stage must be 'initialize' or 'track'";
    const cases: [object, string][] = [
      [{stage: 'prompt'}, stageError],
      [{stage: 'propagate'}, stageError],
      [{stage: 'reset'}, stageError],
      [{grid: {width: 0, height: 1}}, 'grid.width must be an integer in [1, 4096]'],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        'does not support longitude-latitude coordinates'
      ],
      [{memoryCapacity: 0}, 'memoryCapacity must be an integer in [1, 7]'],
      [{memoryCapacity: 8}, 'memoryCapacity must be an integer in [1, 7]'],
      [{points: null}, 'points must supply count, coordinates and labels'],
      [{points: undefined}, 'stage initialize requires points, box or maskPrompt'],
      [{stage: 'track'}, 'stage track requires points, box and maskPrompt to be omitted'],
      [{points: {...props.points, count: 65}}, 'points.count must be an integer in [1, 64]'],
      [
        {points: {...props.points, coordinates: context.view('float32', 1)}},
        'points.coordinates must have 2 rows'
      ],
      [
        {points: {...props.points, labels: context.view('float32', 1)}},
        'points.labels must be packed, uint32-aligned uint32 GPU data'
      ],
      [{box: context.view('float32', 3)}, 'box must have 4 rows'],
      [{maskPrompt: context.view('float32', 4)}, 'maskPrompt must have 65536 rows'],
      [{features: undefined}, 'features must supply embedding'],
      [
        {features: {...features, embedding: context.view('float32', 8)}},
        'features.embedding must have 1048576 rows'
      ],
      [
        {features: {...features, highResolutionFeatures: []}},
        'features.highResolutionFeatures must contain exactly two feature maps'
      ],
      [
        {features: {...features, status: {complete: context.view('uint32', 2)}}},
        'features.status.complete must have 1 rows'
      ],
      [
        {parameters: context.view('float32', 3)},
        'parameters must be packed, uint32-aligned uint32 GPU data'
      ],
      [{parameters: context.view('uint32', 2)}, 'parameters must have 3 rows'],
      [
        {parameters: context.graph.createDataView(noStorage, {format: 'uint32', length: 3})},
        'parameters buffer must have STORAGE usage'
      ],
      [{memory: context.view('float32', 1)}, 'memory must have 787200 rows'],
      [{memoryState: context.view('uint32', 1)}, 'memoryState must have 3 rows'],
      [{memory: context.view('float32', 787200)}, 'memory must use an imported persistent buffer'],
      [
        {memoryState: context.view('uint32', 3)},
        'memoryState must use an imported persistent buffer'
      ],
      [{output: undefined}, 'output must supply logits, scores and status'],
      [
        {output: {...output, status: undefined}},
        'output.status must supply complete, overflow and inputIncomplete'
      ],
      [
        {output: {...output, status: {...output.status, count: context.view('uint32', 1)}}},
        'output.status.count'
      ],
      [
        {output: {...output, status: {...output.status, overflow: context.view('uint32', 2)}}},
        'output.status.overflow must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, inputIncomplete: undefined}}},
        'output.status.inputIncomplete must be a packed uint32 view with 1 rows'
      ],
      [
        {output: {...output, maskLogits: context.view('float32', 1)}},
        'output.maskLogits must have 6 rows'
      ],
      [
        {output: {...output, objectScoreLogit: output.iou}},
        'output.iou chunk 0 and output.objectScoreLogit chunk 0 aligned binding byte ranges must not overlap'
      ],
      [
        {output: {...output, status: {...output.status, complete: features.status.complete}}},
        'outputs must not share buffers with inputs'
      ],
      [{weights: undefined}, 'weights must supply the required packed groups'],
      [{weights: {}}, 'weights.no_mem_embed must be a packed float32 view with 256 rows']
    ];
    const before = getAuditResourceCounts(context);
    for (const [overrides, error] of cases) {
      expect(() => new GPUVideoSegmentAnything2({...props, ...overrides})).toThrow(
        `video-segment-anything-2 ${error}`
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    const valid = new GPUVideoSegmentAnything2(props);
    expect(valid.estimatedCommandNodeCount).toBeGreaterThan(100);
    const trackProps = {
      stage: 'track',
      device: props.device,
      grid: props.grid,
      features,
      parameters: props.parameters,
      memoryCapacity: 7,
      memory: persistentView(context, 'max-memory', 'float32', getSAM2VideoMemorySizes().memory),
      memoryState: props.memoryState,
      weights: getWeightViews(context, 'track'),
      output
    } satisfies Extract<GPUVideoSegmentAnything2Props, {stage: 'track'}>;
    const tracker = new GPUVideoSegmentAnything2(trackProps);
    expect(tracker.estimatedCommandNodeCount).toBeLessThanOrEqual(32768);
    const shared = context.graph.importBuffer({
      id: 'overflow-and-state',
      byteLength: 260,
      usage: Buffer.STORAGE
    });
    const sharedState = context.graph.createDataView(shared, {format: 'uint32', length: 3});
    const sharedOverflow = context.graph.createDataView(shared, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUVideoSegmentAnything2({
          ...trackProps,
          memoryState: sharedState,
          output: {...output, status: {...output.status, overflow: sharedOverflow}}
        })
    ).toThrow(
      'video-segment-anything-2 output.status.overflow must not share a buffer with read-only memoryState'
    );
  } finally {
    context.device.destroy();
  }
});

it('preserves the default encoder plan and exposes the checkpoint layout of each video stage', () => {
  const ordinary = planSAM2Encoder(TEST_MODEL, TEST_GRID, [false, false, false]);
  const explicit = planSAM2Encoder(TEST_MODEL, TEST_GRID, [false, false, false], 'image');
  const raw = planSAM2Encoder(TEST_MODEL, TEST_GRID, [false, false, false], 'video');
  expect(ordinary.steps).toEqual(explicit.steps);
  expect(raw.weights).toEqual(ordinary.weights);
  const embedding = raw.steps.find(
    step => step.kind === 'kernel' && step.name === 'initial-image-embedding'
  );
  expect(embedding?.kind).toBe('kernel');
  if (embedding?.kind === 'kernel') expect(embedding.reads).not.toHaveProperty('weights');

  const initialize = getSAM2VideoWeightLayout('initialize');
  const track = getSAM2VideoWeightLayout('track');
  const decoder = getSAM2WeightLayout('decode');
  const includes = (name: string, shape: number[]) =>
    expect(track.tensors).toContainEqual(expect.objectContaining({name, shape}));
  includes('memory_attention.layers.3.cross_attn_image.k_proj.weight', [256, 64]);
  includes('memory_encoder.mask_downsampler.encoder.9.weight', [256, 64, 3, 3]);
  includes('memory_encoder.fuser.layers.1.dwconv.weight', [256, 1, 7, 7]);
  includes('maskmem_tpos_enc', [7, 1, 1, 64]);
  includes('no_obj_embed_spatial', [1, 64]);
  for (const tensor of decoder.tensors) {
    expect(initialize.tensors).toContainEqual(tensor);
    expect(track.tensors).toContainEqual(tensor);
  }
  expect(getSAM2VideoMemorySizes(1)).toEqual({memory: 262400, memoryState: 3});
  expect(() => getSAM2VideoMemorySizes(8)).toThrow(
    'video-segment-anything-2 memoryCapacity must be an integer in [1, 7]'
  );
  for (const stage of ['prompt', 'propagate', 'reset', 'decode']) {
    const error = "video-segment-anything-2 stage must be 'initialize' or 'track'";
    expect(() => getSAM2VideoWeightLayout(stage as never)).toThrow(error);
    expect(() => prepareSAM2VideoWeights({}, stage as never)).toThrow(error);
  }
  expect(() => prepareSAM2VideoWeights({})).toThrow(
    'video-segment-anything-2 checkpoint no_mem_embed.shape'
  );
});

it('encodes explicit admission and conditional publication in the GPU plan', () => {
  const plan = planSAM2VideoFrame(
    VIDEO_TEST_MODEL,
    TEST_GRID,
    {
      stage: 'track',
      memoryCapacity: 3,
      hasBox: false,
      hasMask: false,
      pointCount: 0
    },
    VIDEO_TEST_MEMORY_CHANNELS,
    1
  );
  const commit = plan.steps.find(
    step => step.kind === 'kernel' && step.name === 'commit-video-memory'
  );
  expect(commit?.kind).toBe('kernel');
  if (commit?.kind !== 'kernel') throw new Error('missing commit kernel');
  expect(Object.keys(commit.reads)).not.toContain('memoryState');
  const guard = commit.body.indexOf('if (success != 1u) { return; }');
  const store = commit.body.indexOf('memory[base + index] =');
  expect(guard).toBeGreaterThanOrEqual(0);
  expect(store).toBeGreaterThanOrEqual(0);
  expect(guard).toBeLessThan(store);
  expect(Object.keys(commit.reads).length + Object.keys(commit.writes).length).toBe(8);
  const gather = plan.steps.find(
    step => step.kind === 'kernel' && step.name === 'gather-video-memory'
  );
  expect(gather?.kind).toBe('kernel');
  if (gather?.kind !== 'kernel') throw new Error('missing memory gather kernel');
  expect(gather.body).toContain('if (slot < live)');
  expect(gather.body).toContain('0xff800000u');
});

it('validates frame parameters before uint32 conversion', () => {
  expect(getSAM2VideoFrameParameterValues(0, 0)).toEqual(Uint32Array.of(0, 0, 0));
  expect(getSAM2VideoFrameParameterValues(0xffffffff, 0xfffffffe, 3)).toEqual(
    Uint32Array.of(0xffffffff, 0xfffffffe, 3)
  );
  expect(() => getSAM2VideoFrameParameterValues(10, 0xffffffff)).toThrow(
    'video-segment-anything-2 objectId must be an integer in [0, 4294967294]'
  );
  expect(() => getSAM2VideoFrameParameterValues(10, 2 ** 32)).toThrow(
    'video-segment-anything-2 objectId'
  );
  expect(() => getSAM2VideoFrameParameterValues(-1, 0)).toThrow(
    'video-segment-anything-2 frameIndex'
  );
  expect(() => getSAM2VideoFrameParameterValues(0, 0, 0.5)).toThrow(
    'video-segment-anything-2 totalVideoFrames'
  );
});

it('checks the independent oracle against hand-checkable memory, occlusion and history effects', () => {
  const embeddings = VIDEO_TEST_ROWS.map(videoTestEmbedding);
  const first = videoFrameReference(embeddings[0], [], TEST_GRID, {clicked: true});
  expect(first.packed.slice(0, 1)).toEqual([1]);
  expect(first.packed.slice(17, 20)).toEqual([-0.5, 0, 0]);
  expect(first.lowLogits[32]).toBeLessThan(0);
  expect(first.lowLogits[0]).toBeGreaterThan(1);
  expect(first.iou).toBeCloseTo(0.88079707798, 10);
  const occluded = videoFrameReference(embeddings[0], [], TEST_GRID, {
    clicked: true,
    objectScore: 0
  });
  expect(occluded.lowLogits).toEqual(Array(64).fill(-1024));
  expect(occluded.packed[0]).toBe(3);
  expect(occluded.packed[16]).toBe(4);

  expect(pointerAgeSineReference(1, 3)).toBeCloseTo(0.47942554, 8);
  expect(pointerAgeSineReference(1, 0)).toBeCloseTo(0.066617295, 8);
  const shortVideo = {totalVideoFrames: 3};
  const second = videoFrameReference(embeddings[1], [first.memory], TEST_GRID, shortVideo);
  const reset = videoFrameReference(embeddings[1], [], TEST_GRID);
  const difference = (left: number[], right: number[]) =>
    Math.max(...left.map((value, index) => Math.abs(value - right[index])));
  expect(difference(second.lowLogits, reset.lowLogits)).toBeGreaterThan(0.01);
  const wrongPointer = videoFrameReference(embeddings[0], [], TEST_GRID, {
    clicked: true,
    pointerToken: 0
  });
  expect(Math.abs(wrongPointer.memory.pointer[0] - first.memory.pointer[0])).toBeGreaterThan(1);
  const swapped = videoFrameReference(embeddings[1], [wrongPointer.memory], TEST_GRID, shortVideo);
  expect(difference(second.lowLogits, swapped.lowLogits)).toBeGreaterThan(0.003);

  const history = [first.memory, second.memory];
  // In the second image token, leave the first channel to memory attention and retain a
  // nonzero second channel so normalization does not saturate the decoder's response.
  const thirdEmbedding = videoTestEmbedding(
    VIDEO_TEST_ROWS[2].map((row, index) => (index === 1 ? [0, 0.75] : row))
  );
  const third = videoFrameReference(thirdEmbedding, history, TEST_GRID, shortVideo);
  const latestOnly = videoFrameReference(thirdEmbedding, [second.memory], TEST_GRID, shortVideo);
  expect(difference(third.lowLogits, latestOnly.lowLogits)).toBeGreaterThan(0.003);
  for (const removed of [{memoryDepth: 1}, {skipSelfAttention: true}, {skipFeedForward: true}]) {
    const result = videoFrameReference(thirdEmbedding, history, TEST_GRID, {
      ...shortVideo,
      ...removed
    });
    expect(difference(third.lowLogits, result.lowLogits)).toBeGreaterThan(0.003);
  }
});
