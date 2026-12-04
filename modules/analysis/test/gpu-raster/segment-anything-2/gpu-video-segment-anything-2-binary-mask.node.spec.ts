// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {
  GPUVideoSegmentAnything2,
  type GPUVideoSegmentAnything2Props
} from '../../../src/raster-analysis/segment-anything-2/gpu-video-segment-anything-2';
import {getSAM2OutputSizes} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {planSAM2VideoFrame} from '../../../src/raster-analysis/segment-anything-2/sam2-video-frame';
import {getSAM2VideoMemorySizes} from '../../../src/raster-analysis/segment-anything-2/sam2-video-parameters';
import {
  getSAM2VideoWeightLayout,
  prepareSAM2VideoWeights
} from '../../../src/raster-analysis/segment-anything-2/sam2-video-weights';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  BINARY_TEST_GRID,
  binaryMaskFrameReference,
  createBinaryTestMask
} from './sam2-video-binary-reference';
import {
  VIDEO_TEST_MEMORY_CHANNELS,
  VIDEO_TEST_MODEL,
  VIDEO_TEST_ROWS,
  videoTestEmbedding
} from './sam2-video-reference';

const MODEL_MASK_LENGTH = 1024 ** 2;

it('validates the explicit binary input and snapshots its binding before graph declaration', () => {
  const context = createKernelAuditContext('sam2-binary-construction');
  const {device, graph, view} = context;
  try {
    const sizes = getSAM2OutputSizes(BINARY_TEST_GRID, false);
    const memorySizes = getSAM2VideoMemorySizes(2);
    const persistent = <Format extends 'float32' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) =>
      graph.createDataView(
        graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}),
        {
          format,
          length
        }
      );
    const binaryMask = view('uint32', MODEL_MASK_LENGTH, 'caller-binary-mask');
    const weights = Object.fromEntries(
      Object.entries(getSAM2VideoWeightLayout('initialize', 'binary-mask').groupLengths).map(
        ([name, length]) => [name, view('float32', length)]
      )
    );
    const props: Extract<GPUVideoSegmentAnything2Props, {inputMode: 'binary-mask'}> = {
      stage: 'initialize',
      inputMode: 'binary-mask',
      binaryMask,
      device,
      grid: BINARY_TEST_GRID,
      features: {
        embedding: view('float32', sizes.embedding),
        highResolutionFeatures: [
          view('float32', sizes.highResolutionFeatures[0]),
          view('float32', sizes.highResolutionFeatures[1])
        ],
        status: {complete: view('uint32', 1)}
      },
      memoryCapacity: 2,
      parameters: view('uint32', 3),
      memory: persistent('history', 'float32', memorySizes.memory),
      memoryState: persistent('state', 'uint32', memorySizes.memoryState),
      weights,
      output: {
        lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
        maskLogits: view('float32', sizes.maskLogits),
        iou: view('float32', 1),
        objectScoreLogit: view('float32', 1),
        status: {
          complete: view('uint32', 1),
          overflow: view('uint32', 1),
          inputIncomplete: view('uint32', 1)
        }
      }
    };
    const copyOnly = graph.createTransientBuffer({
      id: 'binary-copy-only',
      byteLength: MODEL_MASK_LENGTH * 4,
      usage: Buffer.COPY_SRC
    });
    const {output} = props;
    const sharedStatus = graph.createDataView(binaryMask.buffer, {format: 'uint32', length: 1});
    const exclusivePromptError =
      'inputMode binary-mask requires points, box and maskPrompt to be omitted';
    const cases: [object, string][] = [
      [{inputMode: 'binary'}, "inputMode must be 'decoder' or 'binary-mask'"],
      [{stage: 'track'}, 'inputMode binary-mask requires stage initialize'],
      [{inputMode: undefined}, 'binaryMask requires inputMode binary-mask'],
      [{inputMode: 'decoder'}, 'binaryMask requires inputMode binary-mask'],
      [
        {points: {count: 1, coordinates: view('float32', 2), labels: view('uint32', 1)}},
        exclusivePromptError
      ],
      [{box: view('float32', 4)}, exclusivePromptError],
      [{maskPrompt: view('float32', sizes.lowResolutionLogits)}, exclusivePromptError],
      [{binaryMask: undefined}, 'binaryMask must be a packed uint32 view with 1048576 rows'],
      [
        {binaryMask: view('float32', MODEL_MASK_LENGTH)},
        'binaryMask must be packed, uint32-aligned uint32 GPU data'
      ],
      [
        {binaryMask: view('uint32', sizes.lowResolutionLogits)},
        'binaryMask must have 1048576 rows'
      ],
      [
        {binaryMask: graph.createDataView(copyOnly, {format: 'uint32', length: MODEL_MASK_LENGTH})},
        'binaryMask buffer must have STORAGE usage'
      ],
      [
        {output: {...output, status: {...output.status, complete: sharedStatus}}},
        'outputs must not share buffers with inputs: output.status.complete conflicts with binaryMask'
      ],
      [
        {weights: {...weights, mask_downsample: undefined}},
        'weights.mask_downsample must be a packed float32 view with 17 rows'
      ]
    ];
    const before = getAuditResourceCounts(context);
    for (const [overrides, error] of cases) {
      expect(() => new GPUVideoSegmentAnything2({...props, ...overrides})).toThrow(
        `video-segment-anything-2 ${error}`
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    }

    const contributor = new GPUVideoSegmentAnything2(props);
    props.binaryMask = view('uint32', MODEL_MASK_LENGTH, 'replacement-binary-mask');
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const classify = nodes.find(node => node.id?.endsWith('-classify-video-binary-mask'));
    if (classify?.type !== 'compute')
      throw new Error('Missing the binary-mask classification kernel');
    const binding = classify.kernel?.bindings.findIndex(({name}) => name === 'binaryMask');
    const resource = classify.resources?.[binding ?? -1];
    expect(resource && 'buffer' in resource ? resource.buffer : undefined).toBe(binaryMask);
  } finally {
    device.destroy();
  }
});

it('keeps decoder weight offsets and declares learned stride-four mask weights only for the bypass', () => {
  const ordinary = getSAM2VideoWeightLayout('initialize');
  expect(getSAM2VideoWeightLayout('initialize', 'decoder')).toEqual(ordinary);
  const binary = getSAM2VideoWeightLayout('initialize', 'binary-mask');
  expect(binary.groupLengths['mask_downsample']).toBe(17);
  expect(binary.tensors.filter(tensor => tensor.group === 'mask_downsample')).toEqual([
    {
      name: 'mask_downsample.weight',
      shape: [1, 1, 4, 4],
      group: 'mask_downsample',
      offset: 0,
      length: 16,
      transpose: true
    },
    {
      name: 'mask_downsample.bias',
      shape: [1],
      group: 'mask_downsample',
      offset: 16,
      length: 1,
      transpose: false
    }
  ]);
  expect(binary.tensors.filter(tensor => tensor.group !== 'mask_downsample')).toEqual(
    ordinary.tensors.filter(tensor => tensor.name !== 'no_mem_embed')
  );
  expect(() => getSAM2VideoWeightLayout('track', 'binary-mask')).toThrow(
    'video-segment-anything-2 inputMode binary-mask requires stage initialize'
  );
  expect(() => prepareSAM2VideoWeights({}, 'track', 'binary-mask')).toThrow(
    'video-segment-anything-2 inputMode binary-mask requires stage initialize'
  );
});

it('feeds the learned prompt into token zero and reconstructs the native logits for spatial memory', () => {
  const plan = planSAM2VideoFrame(
    VIDEO_TEST_MODEL,
    BINARY_TEST_GRID,
    {
      stage: 'initialize',
      inputMode: 'binary-mask',
      pointCount: 0,
      hasBox: false,
      hasMask: false,
      memoryCapacity: 2
    },
    VIDEO_TEST_MEMORY_CHANNELS,
    1
  );
  function kernel(name: string) {
    const step = plan.steps.find(
      candidate => candidate.kind === 'kernel' && candidate.name === name
    );
    if (step?.kind !== 'kernel') throw new Error(`Missing kernel ${name}`);
    return step;
  }
  expect(plan.weights.has('no_mem_embed')).toBe(false);
  expect(kernel('decoder-initial-image').reads['image'].name).toBe('features.embedding');
  expect(kernel('sam_prompt_encoder.mask_downscaling.0-patches').reads['source'].name).toBe(
    'mask_downsample.weight-matmul'
  );
  expect(kernel('video-object-mask-token').body).toContain('let row = 2u;');
  expect(kernel('video-object-pointer').reads['decoderObjectScore']).toBeDefined();
  expect(kernel('video-grid-logits').reads['lowLogits'].name).toBe('video-binary-native-logits');
  expect(kernel('video-clicked-memory-logits').reads['lowLogits'].name).toBe(
    'video-binary-native-logits'
  );
  expect(kernel('memory-mask-canvas').reads['highLogits'].name).toBe('video-clicked-memory-logits');
  expect(kernel('commit-video-memory').body).toContain('if (success != 1u) { return; }');
});

it('derives closed-form border and interior cases for the independent supplied-mask oracle', () => {
  const embedding = videoTestEmbedding(VIDEO_TEST_ROWS[0]);
  const empty = binaryMaskFrameReference(createBinaryTestMask('empty'), embedding);
  expect(empty.lowLogits).toEqual(Array(64).fill(-10));
  expect(empty.gridLogits).toEqual(empty.lowLogits);
  expect(empty.objectScore).toBe(-10);
  expect(empty.memory.pointer).toEqual([4, ...Array(15).fill(0)]);
  expect(empty.memory.spatial[0][0]).toBe(3);
  expect(empty.memoryCanvas[0]).toBe(-10);

  const full = binaryMaskFrameReference(createBinaryTestMask('full'), embedding);
  expect(full.lowLogits).toEqual(Array(64).fill(10));
  expect(full.gridLogits).toEqual(full.lowLogits);
  expect(full.objectScore).toBe(10);
  expect(full.memory.spatial[0][0]).toBe(1);
  expect(full.memoryCanvas[0]).toBe(10);

  const isolated = binaryMaskFrameReference(createBinaryTestMask('isolated'), embedding);
  // An isolated tap contributes at most (7×7)/(28×28). Even the strongest
  // native sample is -8.75, so its bilinear reconstruction has no positives.
  expect(Math.max(...isolated.lowLogits)).toBe(-8.75);
  expect(isolated.lowLogits[0]).toBe(-8.75);
  expect(isolated.gridLogits).toEqual(isolated.lowLogits);
  expect(isolated.memoryCanvas).toEqual(Array(32 ** 2).fill(-10));
  expect(isolated.objectScore).toBe(10);

  const input = createBinaryTestMask('asymmetric');
  const asymmetric = binaryMaskFrameReference(input, embedding);
  // Top-left native kernel: foreground numerators 7×5 and 7×7, denominator 28×28.
  expect(asymmetric.lowLogits[0]).toBeCloseTo(-55 / 7, 12);
  expect(asymmetric.lowLogits[63]).toBe(-10);
  expect(asymmetric.gridLogits).toEqual(asymmetric.lowLogits);
  expect(asymmetric.memory.spatial.map(row => row[1] > 0)).toEqual([false, false, false, true]);
  expect(Math.abs(asymmetric.memory.pointer[0] - full.memory.pointer[0])).toBeGreaterThan(0.1);
  const transposedTaps = input.slice();
  transposedTaps[32 + 18] = 0;
  transposedTaps[17 * 32 + 2] = 1;
  const transposedPointer = binaryMaskFrameReference(transposedTaps, embedding).memory.pointer;
  expect(Math.abs(asymmetric.memory.pointer[0] - transposedPointer[0])).toBeGreaterThan(0.1);
  const decoderOccluded = binaryMaskFrameReference(input, embedding, 0);
  expect(decoderOccluded.memory.pointer).toEqual(empty.memory.pointer);
  expect(decoderOccluded.memory.spatial).toEqual(asymmetric.memory.spatial);
  expect(decoderOccluded.objectScore).toBe(10);
});
