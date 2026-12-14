// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {mobileSAMPort} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {getGPUVideoSegmentAnythingOutputSizes} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {EfficientTAMProgram} from '../../../src/raster-analysis/video-segment-anything/efficienttam-program';
import {
  getEfficientTAMCheckpointLayout,
  prepareEfficientTAMWeights
} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {
  GPUVideoSegmentAnything,
  type GPUVideoSegmentAnythingProps
} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  getDeclaredNodes
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  findConstantNonFiniteBitcasts,
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  band,
  createFixtureCheckpoint,
  createFixtureRed,
  createUpstreamFixtureCheckpoint,
  FIXTURE_CONFIGURATION,
  FIXTURE_GRID
} from './efficienttam-fixture';
import {computeFixtureFrame} from './efficienttam-reference';
import upstreamFixture from './efficienttam-upstream-fixture.json';

function createVideoAuditContext(id: string) {
  const context = createKernelAuditContext(id);
  Object.assign(context.device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  return context;
}

function createProps(
  context: ReturnType<typeof createKernelAuditContext>
): GPUVideoSegmentAnythingProps {
  const sizes = getGPUVideoSegmentAnythingOutputSizes(FIXTURE_GRID, FIXTURE_CONFIGURATION);
  const {groups} = getEfficientTAMCheckpointLayout(FIXTURE_CONFIGURATION);
  const values = () => band(context.view('float32', sizes.maskLogits));
  return {
    device: context.device,
    stage: 'initialize',
    grid: {...FIXTURE_GRID},
    configuration: FIXTURE_CONFIGURATION,
    image: [values(), values(), values()],
    weights: Object.fromEntries(
      Array.from(groups, ([name, size]) => [name, context.view('float32', size)])
    ),
    memory: context.view('float32', sizes.memory),
    memoryState: context.view('uint32', sizes.memoryState),
    points: {count: 1, coordinates: context.view('float32', 2), labels: context.view('uint32', 1)},
    output: {
      maskLogits: context.view('float32', sizes.maskLogits),
      lowResolutionLogits: context.view('float32', sizes.lowResolutionLogits),
      iou: context.view('float32', 1),
      objectScoreLogit: context.view('float32', 1),
      status: {complete: context.view('uint32', 1)}
    }
  };
}

type AuditContext = ReturnType<typeof createKernelAuditContext>;
type Refusal = [
  RegExp,
  (
    props: GPUVideoSegmentAnythingProps,
    context: AuditContext
  ) => Partial<GPUVideoSegmentAnythingProps>
];

const refusals: Refusal[] = [
  [/stage must be 'initialize' or 'track'/, () => ({stage: 'encode' as never})],
  [/grid must specify width and height/, () => ({grid: undefined})],
  [/grid.width must be an integer in \[1, 1024\]/, () => ({grid: {width: 0, height: 2}})],
  [/grid.height must be an integer in \[1, 1024\]/, () => ({grid: {width: 2, height: 1025}})],
  [
    /configuration.imageSize must be divisible by 16/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, imageSize: 20}})
  ],
  [
    /configuration.encoderChannels must be divisible by encoderHeads/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, encoderChannels: 5, encoderHeads: 2}})
  ],
  [
    /configuration.windowLayers index must be an integer in \[0, 0\]/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, windowLayers: [1]}})
  ],
  [
    /configuration.windowLayers indices must be unique/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, windowLayers: [0, 0]}})
  ],
  [
    /configuration.embeddingChannels must be divisible by 8/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, embeddingChannels: 12}})
  ],
  [
    /configuration.memoryChannels must be divisible by 4 and a proper divisor/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, memoryChannels: 8}})
  ],
  [
    /configuration.memoryDepth must be an integer in \[1, 4\]/,
    () => ({configuration: {...FIXTURE_CONFIGURATION, memoryDepth: 0}})
  ],
  [
    /does not support longitude-latitude coordinates/,
    () => ({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}})
  ],
  [/points must supply count, coordinates and labels/, () => ({points: null as never})],
  [/stage initialize requires points, box or maskPrompt/, () => ({points: undefined})],
  [/stage track requires points, box and maskPrompt to be omitted/, () => ({stage: 'track'})],
  [
    /stage track requires points, box and maskPrompt to be omitted/,
    (_, context) => ({stage: 'track', points: undefined, box: context.view('float32', 4)})
  ],
  [
    /stage track requires points, box and maskPrompt to be omitted/,
    (_, context) => ({stage: 'track', points: undefined, maskPrompt: context.view('uint32', 1024)})
  ],
  [
    /maskPrompt must be supplied without points or box/,
    (_, context) => ({maskPrompt: context.view('uint32', 1024)})
  ],
  [/image must contain exactly three planar RGB bands/, () => ({image: [] as never})],
  [
    /image\[0\].noDataValue must be undefined/,
    ({image}) => ({image: [{...image[0], noDataValue: 0}, image[1], image[2]]})
  ],
  [
    /image\[0\].scale and offset must be 1 and 0/,
    ({image}) => ({image: [{...image[0], scale: 255}, image[1], image[2]]})
  ],
  [
    /points.count must be an integer in \[1, 32\]/,
    ({points}) => ({points: {...points!, count: 33}})
  ],
  [
    /points.labels must be packed, uint32-aligned uint32 GPU data/,
    ({points}, context) => ({
      points: {...points!, labels: context.view('float32', 1) as unknown as GraphDataView<'uint32'>}
    })
  ],
  [/box must have 4 rows/, (_, context) => ({box: context.view('float32', 3)})],
  [
    /maskPrompt must have 1024 rows/,
    (_, context) => ({points: undefined, maskPrompt: context.view('uint32', 5)})
  ],
  [
    /output must supply maskLogits, lowResolutionLogits, iou, objectScoreLogit and status.complete/,
    () => ({output: undefined})
  ],
  [
    /output.status must supply complete/,
    ({output}) => ({output: {...output, status: undefined as never}})
  ],
  [
    /output.status.overflow has no writer; supported fields: complete/,
    ({output}, context) => ({
      output: {
        ...output,
        status: Object.defineProperty({...output.status}, 'overflow', {
          value: context.view('uint32', 1),
          enumerable: false
        })
      }
    })
  ],
  [
    /output.status.overflow has no writer; supported fields: complete/,
    ({output}, context) => ({
      output: {
        ...output,
        status: Object.assign(Object.create({overflow: context.view('uint32', 1)}), output.status)
      }
    })
  ],
  [
    /output.status.complete buffer must have STORAGE usage/,
    ({output}, context) => {
      const buffer = context.graph.createTransientBuffer({
        id: 'no-storage',
        byteLength: 4,
        usage: Buffer.COPY_SRC
      });
      const complete = context.graph.createDataView(buffer, {format: 'uint32', length: 1});
      return {output: {...output, status: {complete}}};
    }
  ],
  [
    /output.iou.*output.objectScoreLogit.*aligned binding byte ranges must not overlap/,
    ({output}) => ({output: {...output, iou: output.objectScoreLogit}})
  ],
  [
    /outputs must not share buffers with inputs: output\.maskLogits conflicts with red/,
    ({output, image}) => ({output: {...output, maskLogits: image[0].storage.values}})
  ],
  [
    /output.iou must not share a buffer with read-only output.status.complete in one dispatch/,
    ({output}, context) => {
      const buffer = context.buffer(260);
      return {
        output: {
          ...output,
          status: {complete: context.graph.createDataView(buffer, {format: 'uint32', length: 1})},
          iou: context.graph.createDataView(buffer, {format: 'float32', length: 1, byteOffset: 256})
        }
      };
    }
  ],
  [
    /memory must not share a buffer with read-only memoryState in one dispatch/,
    (_, context) => {
      const buffer = context.buffer(1036);
      return {
        stage: 'track',
        points: undefined,
        memory: context.graph.createDataView(buffer, {format: 'float32', length: 240}),
        memoryState: context.graph.createDataView(buffer, {
          format: 'uint32',
          length: 3,
          byteOffset: 1024
        })
      };
    }
  ],
  [/memory must have 240 rows/, (_, context) => ({memory: context.view('float32', 1)})],
  [/memoryState must have 3 rows/, (_, context) => ({memoryState: context.view('uint32', 2)})],
  [
    /weights.image_encoder.trunk must be a packed float32 view with at least /,
    () => ({weights: {}})
  ],
  [
    /weights.image_encoder.trunk must have at least /,
    ({weights}, context) => ({
      weights: {...weights, 'image_encoder.trunk': context.view('float32', 1)}
    })
  ]
];

it.each(
  refusals
)('refuses %s at construction without declaring resources', (message, makePatch) => {
  const context = createKernelAuditContext('video-segment-anything-refusal');
  try {
    const props = createProps(context);
    const patch = makePatch(props, context);
    const before = getAuditResourceCounts(context);
    expect(() => new GPUVideoSegmentAnything({...props, ...patch})).toThrow(
      new RegExp(`^video-segment-anything (?:${message.source})`)
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('accepts status metadata and separated writable scores in one buffer', () => {
  const context = createKernelAuditContext('video-segment-anything-legal-packing');
  try {
    const props = createProps(context);
    const buffer = context.buffer(260);
    const status = {...props.output.status, label: 'completed frame'};
    const score = (byteOffset: number) =>
      context.graph.createDataView(buffer, {format: 'float32', length: 1, byteOffset});
    expect(
      () =>
        new GPUVideoSegmentAnything({
          ...props,
          output: {
            ...props.output,
            status,
            iou: score(0),
            objectScoreLogit: score(256)
          }
        })
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('packs convolution output channels as matrix columns and rejects malformed tensors', () => {
  const checkpoint = createFixtureCheckpoint();
  const name = 'image_encoder.trunk.patch_embed.proj.weight';
  const {weights} = getEfficientTAMCheckpointLayout(FIXTURE_CONFIGURATION);
  const tensor = weights.get(name)!;
  const packed = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
  expect(Array.from(packed[tensor.group].subarray(tensor.offset, tensor.offset + 4))).toEqual([
    1, -1, 0, 0
  ]);
  expect(() =>
    prepareEfficientTAMWeights(
      {...checkpoint, [name]: {...checkpoint[name], shape: [4, 768]}},
      FIXTURE_CONFIGURATION
    )
  ).toThrow(/^video-segment-anything checkpoint .*\.shape must equal \[4, 3, 16, 16\]/);
  expect(() =>
    prepareEfficientTAMWeights(
      {...checkpoint, [name]: {...checkpoint[name], values: Float32Array.of(1)}},
      FIXTURE_CONFIGURATION
    )
  ).toThrow(/^video-segment-anything checkpoint .*\.values must be Float32Array with 3072 rows/);
  checkpoint[name].values[0] = Infinity;
  expect(() => prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION)).toThrow(
    /^video-segment-anything checkpoint .*\.values must be finite/
  );
});

it('plans the published 512 Tiny checkpoint shapes without loading model data', () => {
  const {weights} = getEfficientTAMCheckpointLayout();
  expect(weights.get('image_encoder.trunk.patch_embed.proj.weight')?.shape).toEqual([
    192, 3, 16, 16
  ]);
  expect(weights.get('image_encoder.trunk.pos_embed')?.shape).toEqual([1, 197, 192]);
  expect(weights.get('memory_attention.layers.3.cross_attn_image.k_proj.weight')?.shape).toEqual([
    256, 64
  ]);
  expect(weights.get('memory_encoder.mask_downsampler.encoder.9.weight')?.shape).toEqual([
    256, 64, 3, 3
  ]);
  expect(weights.get('sam_mask_decoder.output_upscaling.3.weight')?.shape).toEqual([64, 32, 2, 2]);
  expect(getGPUVideoSegmentAnythingOutputSizes({width: 3, height: 2})).toEqual({
    memory: 462848,
    memoryState: 3,
    maskLogits: 6,
    lowResolutionLogits: 16384,
    iou: 1,
    objectScoreLogit: 1,
    complete: 1
  });
});

it('compiles the Ti-512 cross-attention shape within a 16 MiB transient budget', () => {
  const {device, graph} = createVideoAuditContext('video-segment-anything-attention-budget');
  try {
    expect(device.limits.maxComputeWorkgroupStorageSize).toBe(16 * 1024);
    const queryCount = 1024;
    const keyCount = 7 * queryCount + 16 * 4;
    const width = 256;
    const query = mobileSAMPort('query', queryCount * width, 'float32');
    const key = mobileSAMPort('key', keyCount * width, 'float32');
    const value = mobileSAMPort('value', keyCount * width, 'float32');
    const mask = mobileSAMPort('mask', keyCount, 'float32');
    const program = new EfficientTAMProgram();
    program.attend('memory-cross', query, key, value, queryCount, keyCount, width, 1, 1, mask);
    const bindings = Object.fromEntries(
      [query, key, value, mask].map(port => [
        port.name,
        graph.createDataView(
          graph.importBuffer({id: port.name, byteLength: port.length * 4, usage: Buffer.STORAGE}),
          {format: port.format, length: port.length}
        )
      ])
    );
    // Preserve graph resources and dependencies while leaving shader execution to the browser.
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = props => createBuffer({...props, byteLength: 4});
    const nodes = program.lower(graph, 'video-budget', device, bindings);
    for (const node of nodes) graph.add({...node, compile: () => ({encode: () => {}})});
    const compiled = graph.compile();
    try {
      const order = compiled.stats.nodeOrder;
      const compute = order.filter(id => id.endsWith('-compute') && id.includes('-memory-cross-'));
      expect(compute.length).toBeGreaterThan(1);
      for (const [index, id] of compute.slice(1).entries()) {
        const earlierStatus = compute[index].replace(/-compute$/, '-publish-status');
        expect(order.indexOf(earlierStatus)).toBeGreaterThan(order.indexOf(compute[index]));
        expect(order.indexOf(earlierStatus)).toBeLessThan(order.indexOf(id));
      }
      expect(compiled.stats.physicalTransientBytes).toBeLessThanOrEqual(16 * 1024 ** 2);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('uses independent checkpoint keys and preserves the upstream fixture discriminants', () => {
  const checkpoint = createUpstreamFixtureCheckpoint();
  const weights = prepareEfficientTAMWeights(checkpoint, FIXTURE_CONFIGURATION);
  expect(weights['image_encoder.trunk'].length).toBeGreaterThan(0);
  const maximumDifference = (expected: readonly number[], alternate: readonly number[]) =>
    Math.max(...expected.map((value, index) => Math.abs(value - alternate[index])));
  expect(
    maximumDifference(upstreamFixture.vision, upstreamFixture.visionWithoutAttention)
  ).toBeGreaterThan(1);
  expect(
    maximumDifference(upstreamFixture.point.lowLogits, upstreamFixture.swappedPoint.lowLogits)
  ).toBeGreaterThan(0.05);
  expect(upstreamFixture.point.selectedCandidate).toBe(1);
  expect(
    maximumDifference(upstreamFixture.point.pointer, upstreamFixture.point.firstCandidatePointer)
  ).toBeGreaterThan(0.02);
});

it('declares bounded kernels for tracking and reads historical tokens before committing', () => {
  const context = createVideoAuditContext('video-segment-anything-tracking');
  try {
    const props = createProps(context);
    const contributor = new GPUVideoSegmentAnything({...props, stage: 'track', points: undefined});
    props.grid.width = 9;
    context.graph.add(contributor);
    const nodes = getDeclaredNodes(context);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const source = (name: string) => kernels.find(kernel => kernel.id.includes(name))?.source ?? '';
    const maskSource = stripWGSLComments(source('mask-unused-history'));
    expect(maskSource).toContain('bitcast<f32>(maskBits)');
    expect(findConstantNonFiniteBitcasts(maskSource)).toEqual([]);
    expect(source('gather-live-history')).toContain('% 15u');
    expect(source('commit-memory')).toContain('if (complete[completeOffset] == 0u)');
    expect(source('resample-grid-mask')).toContain('vec2u(32u, 32u)');
    expect(kernels.findIndex(kernel => kernel.id.includes('gather-live-history'))).toBeLessThan(
      kernels.findIndex(kernel => kernel.id.includes('commit-memory'))
    );
    for (const kernel of kernels.filter(kernel => kernel.operation === 'image-segment-anything')) {
      const shader = stripWGSLComments(kernel.source);
      expect(findReservedIdentifiers(shader), kernel.id).toEqual([]);
      expect(findConstantNonFiniteBitcasts(shader), kernel.id).toEqual([]);
      expect(new WgslReflect(kernel.source).entry.compute.length, kernel.id).toBeGreaterThan(0);
    }
  } finally {
    context.device.destroy();
  }
});

it('gives distinct hand-checkable point, history, and antialiased binary-mask results', () => {
  const red = createFixtureRed([1, -1, 1, -1]);
  const anchor = computeFixtureFrame(red, [], {labels: [1]});
  expect(anchor.iou).toBeCloseTo(0.73105858, 7);
  expect(anchor.objectScoreLogit).toBeCloseTo(3.6457, 3);
  expect(anchor.lowResolutionLogits[1]).toBeGreaterThan(anchor.lowResolutionLogits[0]);
  expect(anchor.lowResolutionLogits[0]).toBeGreaterThan(1.5);
  expect(anchor.lowResolutionLogits[4]).toBeLessThan(0);
  const negative = computeFixtureFrame(red, [], {labels: [0]});
  expect(negative.objectScoreLogit).toBe(1);

  const blank = createFixtureRed([0, 0, 0, 0]);
  const memoryWithPointer = (value: number) => [
    {
      spatial: [0, 0, 0, 0],
      pointer: [value, 0, 0, 0, value, 0, 0, 0]
    }
  ];
  expect(computeFixtureFrame(blank, memoryWithPointer(4)).lowResolutionLogits[0]).toBeGreaterThan(
    0
  );
  expect(computeFixtureFrame(blank, memoryWithPointer(-4)).lowResolutionLogits[0]).toBeLessThan(0);

  const mask = new Uint32Array(1024);
  mask[0] = 1;
  const masked = computeFixtureFrame(red, [], {mask});
  expect(masked.iou).toBe(1);
  expect(masked.objectScoreLogit).toBe(10);
  expect(masked.maskLogits.slice(0, 3)).toEqual([10, -10, -10]);
  expect(masked.lowResolutionLogits[0]).toBeCloseTo(-10 + 20 * (0.625 / 3.5) ** 2, 10);
  expect(masked.lowResolutionLogits[63]).toBe(-10);
});
