// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it, vi} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUImageDenseFeatures,
  GPUImageDenseFeaturesOperation,
  IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL,
  IMAGE_DENSE_FEATURES_SMALL_MODEL,
  getImageDenseFeaturesWeightLayout,
  type GPUImageDenseFeaturesProps,
  type ImageDenseFeaturesModel
} from '../../../src/raster-analysis/image-dense-features';
import {getImageDenseFeaturesAntialiasBody} from '../../../src/raster-analysis/image-dense-features/image-dense-features-kernels';
import {resolveImageDenseFeaturesModel} from '../../../src/raster-analysis/image-dense-features/image-dense-features-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import checkpoint from './checkpoint-expected.json';
import {
  SYNTHETIC_WEIGHT_SHARD_BYTES,
  band,
  decodeFloat64,
  randomWeightShards
} from './image-dense-features-test-data';
import synthetic from './synthetic-expected.json';

type AuditContext = ReturnType<typeof createKernelAuditContext>;
const devices: AuditContext['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture({
  model,
  width,
  height,
  pixels = true,
  weightBytes = SYNTHETIC_WEIGHT_SHARD_BYTES
}: {
  model?: ImageDenseFeaturesModel;
  width?: number;
  height?: number;
  pixels?: boolean;
  weightBytes?: number;
} = {}) {
  model ??= {...synthetic.rotary.model, variant: 'dinov3'};
  width ??= synthetic.rotary.width;
  height ??= synthetic.rotary.height;
  const context = createKernelAuditContext('image-dense-features');
  const {device, view} = context;
  devices.push(device);
  const patchSize = model.patchSize ?? IMAGE_DENSE_FEATURES_SMALL_MODEL.patchSize;
  const embeddingWidth = model.embeddingWidth ?? IMAGE_DENSE_FEATURES_SMALL_MODEL.embeddingWidth;
  const pixelCount = width * height;
  const patchCount = pixelCount / patchSize ** 2;
  const layout = getImageDenseFeaturesWeightLayout(model, weightBytes);
  const props = {
    id: 'image-test',
    grid: {width, height},
    device,
    model,
    image: [
      band(view('float32', pixelCount), view('uint32', pixelCount)),
      band(view('float32', pixelCount)),
      band(view('float32', pixelCount))
    ] as const,
    weights: {layout, buffers: layout.bufferLengths.map(length => view('float32', length))},
    output: {
      patchEmbeddings: view('float32', patchCount * embeddingWidth),
      patchValidity: view('uint32', patchCount),
      pixelEmbeddings: pixels ? view('float32', pixelCount * embeddingWidth) : undefined,
      pixelValidity: pixels ? view('uint32', pixelCount) : undefined,
      status: {complete: view('uint32', 1)}
    }
  } satisfies GPUImageDenseFeaturesProps;
  return {...context, props, layout};
}

function refusal(props: GPUImageDenseFeaturesProps, message: RegExp) {
  expect(() => new GPUImageDenseFeatures(props)).toThrow(
    new RegExp(`^image-test.*${message.source}`)
  );
}

it('checks the float64 reference on hand-derived attention, RoPE, LayerNorm, GELU and patch-centred bilinear interpolation', () => {
  const {
    attention,
    attentionCommonKey,
    rotation,
    normalization,
    gelu,
    geluTailScaled,
    interpolation
  } = synthetic.handChecks;
  expect(attention).toEqual([4, 6, 4, 6]);
  expect(interpolation).toEqual([1, 2, 4, 5, 1, 2, 4, 5]);
  [-3, 2, 1, 4].forEach((value, index) => expect(rotation[index]).toBeCloseTo(value, 14));
  expect(normalization[0]).toBeCloseTo(1 / Math.sqrt(1.000001), 14);
  expect(normalization[1]).toBeCloseTo(-1 / Math.sqrt(1.000001), 14);
  expect(gelu[0]).toBeCloseTo(-0.15865525393145707, 14);
  expect(gelu[1]).toBe(0);
  expect(gelu[2]).toBeCloseTo(0.8413447460685429, 14);
  expect(geluTailScaled).toBeCloseTo(-1.0157295653584582, 12);
  expect(attentionCommonKey).toBeCloseTo(Math.E / (1 + Math.E), 14);
  expect(synthetic.lastKey.attentionFirstPatch[0]).toBeCloseTo(Math.sqrt(3), 5);
  expect(synthetic.registerImpulse.ordinaryDifference).toBeGreaterThan(0.17);
  expect(Array.from(decodeFloat64(synthetic.rotary.patches)).every(Number.isFinite)).toBe(true);
});

it('plans real ViT-S/16 defaults and allocates no graph resources in construction', () => {
  const {props, graph, device, layout} = fixture({
    model: IMAGE_DENSE_FEATURES_SMALL_MODEL,
    width: 512,
    height: 512,
    pixels: false,
    weightBytes: 32 * 1024 * 1024
  });
  expect(layout.bufferLengths.length).toBeGreaterThan(2);
  expect(layout.tensors['patch_embed.proj.weight'].shape).toEqual([768, 384]);
  expect(layout.tensors['register_tokens'].shape).toEqual([4, 384]);
  expect(layout.tensors['blocks.11.mlp.fc1.weight'].shape).toEqual([384, 1536]);
  expect(layout.tensors).not.toHaveProperty('pos_embed');
  expect(Object.values(layout.tensors).every(tensor => tensor.offset % 64 === 0)).toBe(true);
  const before = getAuditResourceCounts({graph, device});
  const contributor = new GPUImageDenseFeatures({...props, model: undefined});
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
  expect([contributor.patchColumns, contributor.patchRows, contributor.embeddingWidth]).toEqual([
    32, 32, 384
  ]);
  expect(contributor.estimatedCommandNodeCount).toBe(142);
  expect(contributor.weightByteLength).toBe(
    4 * layout.bufferLengths.reduce((sum, length) => sum + length, 0)
  );
  expect(contributor.peakActivationByteLength).toBeGreaterThan(
    contributor.largestStorageBindingByteLength
  );
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
});

it('ties each bounded checkpoint segment to the layout and covers all twelve blocks', () => {
  expect(checkpoint.model.blockCount).toBe(12);
  expect(checkpoint.segments.map(({firstBlock, blockCount}) => [firstBlock, blockCount])).toEqual([
    [0, 8],
    [8, 4]
  ]);
  for (const segment of checkpoint.segments) {
    const layout = getImageDenseFeaturesWeightLayout({
      ...IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL,
      blockCount: segment.blockCount
    });
    expect(layout.bufferLengths).toEqual(segment.bufferLengths);
    expect(layout.tensors['patch_embed.proj.weight'].shape).toEqual([588, 384]);
    expect(layout.tensors['pos_embed'].shape).toEqual([1370, 384]);
    expect(layout.tensors[`blocks.${segment.blockCount - 1}.attn.qkv.weight`].shape).toEqual([
      384, 1152
    ]);
    expect(4 * layout.bufferLengths.reduce((sum, length) => sum + length, 0)).toBeLessThan(
      60 * 1024 ** 2
    );
  }
  expect(decodeFloat64(checkpoint.splitTokens)).toHaveLength(7 * 384);
  expect(decodeFloat64(checkpoint.patches)).toHaveLength(6 * 384);
});

it('rejects an oversized pixel binding in both public constructors without lowering', () => {
  const {props, view, graph, device, layout} = fixture({
    model: IMAGE_DENSE_FEATURES_SMALL_MODEL,
    width: 512,
    height: 512,
    pixels: false,
    weightBytes: 32 * 1024 * 1024
  });
  // Give the fake device room for the backing allocation while keeping its 128 MiB binding limit.
  Object.defineProperty(device.limits, 'maxBufferSize', {value: 512 * 1024 ** 2});
  const pixelEmbeddings = view('float32', 512 * 512 * 384);
  const before = getAuditResourceCounts({device, graph});
  const message = /output.pixelEmbeddings needs 402653184 bytes in one binding \(limit 134217728\)/;
  refusal({...props, output: {...props.output, pixelEmbeddings}}, message);
  const operation = {
    id: 'image-test',
    device,
    grid: props.grid,
    image: [{values: 'red'}, {values: 'green'}, {values: 'blue'}] as const,
    weights: {layout, buffers: layout.bufferLengths.map((_, index) => `shard-${index}`)},
    output: {patchEmbeddings: 'patches', status: {complete: 'complete'}}
  };
  expect(
    () =>
      new GPUImageDenseFeaturesOperation({
        ...operation,
        output: {...operation.output, pixelEmbeddings: 'pixels'}
      })
  ).toThrow(new RegExp(`^image-test.*${message.source}`));
  expect(() => new GPUImageDenseFeaturesOperation(operation)).not.toThrow();
  expect(getAuditResourceCounts({device, graph})).toEqual(before);
});

it('accepts disjoint writable views of one import and rejects duplicate handles for that buffer', () => {
  const {props, graph, device} = fixture();
  const shared = device.createBuffer({byteLength: 516, usage: Buffer.STORAGE});
  try {
    const first = graph.importBuffer({id: 'first', byteLength: 516, usage: Buffer.STORAGE}, shared);
    const second = graph.importBuffer(
      {id: 'second', byteLength: 516, usage: Buffer.STORAGE},
      shared
    );
    const patchEmbeddings = graph.createDataView(first, {format: 'float32', length: 96});
    const complete = (handle: typeof first) =>
      graph.createDataView(handle, {format: 'uint32', byteOffset: 512, length: 1});
    const output = {...props.output, patchEmbeddings, status: {complete: complete(first)}};
    expect(() => new GPUImageDenseFeatures({...props, output})).not.toThrow();
    refusal(
      {...props, output: {...output, status: {complete: complete(second)}}},
      /output.status.complete and output.patchEmbeddings must use one graph handle/
    );
  } finally {
    shared.destroy();
  }
});

it('names each grid, model and command-budget refusal', () => {
  const {props} = fixture();
  refusal({...props, device: undefined as never}, /device must support WebGPU/);
  refusal({...props, grid: undefined as never}, /grid must supply width and height/);
  refusal({...props, maximumInputSize: 1}, /maximumInputSize.*\[2, 65535\]/);
  refusal({...props, grid: {width: 513, height: 4}}, /grid.width.*\[2, 512\]/);
  refusal({...props, grid: {width: 6, height: 0}}, /grid.height.*\[2, 512\]/);
  refusal({...props, grid: {width: 7, height: 4}}, /grid.width must be a multiple.*2/);
  refusal({...props, grid: {width: 6, height: 3}}, /grid.height must be a multiple.*2/);
  refusal(
    {...props, model: {...props.model, variant: 'other'} as never},
    /model.variant.*dinov2.*dinov3/
  );
  refusal({...props, model: {...props.model, patchSize: 0}}, /model.patchSize must be an integer/);
  refusal(
    {...props, model: {...props.model, embeddingWidth: 0}},
    /model.embeddingWidth must be an integer/
  );
  refusal({...props, model: {...props.model, headCount: 0}}, /model.headCount.*\[1, 16\]/);
  refusal(
    {...props, model: {...props.model, embeddingWidth: 15}},
    /model.embeddingWidth must be divisible/
  );
  refusal(
    {...props, model: {...props.model, embeddingWidth: 12}},
    /model.embeddingWidth.*multiple of 4/
  );
  refusal({...props, model: {...props.model, registerCount: -1}}, /model.registerCount.*\[0,/);
  refusal(
    {...props, model: {...props.model, blockCount: 0}},
    /model.blockCount must be an integer/
  );
  refusal(
    {...props, model: {...props.model, blockCount: 4000}},
    /estimated command node count.*32768/
  );
  refusal(
    {...props, model: {...props.model, variant: 'dinov2', positionGridSize: 0}},
    /model.positionGridSize must be an integer/
  );
  refusal(
    {...props, model: {...props.model, variant: 'dinov2', positionInterpolation: 'other'} as never},
    /model.positionInterpolation.*legacy.*bicubic/
  );
});

it('names malformed raster, weight and output bindings and rejects aliases', () => {
  const {props, view, graph, buffer, layout} = fixture();
  const {
    image: [red, green, blue],
    output,
    weights
  } = props;
  refusal({...props, image: [] as never}, /image must have three/);
  refusal({...props, image: [red, green, undefined as never]}, /image\[2\] must supply a float32/);
  refusal(
    {...props, image: [red, green, {...blue, format: 'uint32'} as never]},
    /image\[2\] must be a float32/
  );
  refusal(
    {...props, image: [{...red, noDataValue: -1}, green, blue]},
    /noDataValue must be undefined/
  );
  refusal(
    {...props, image: [{...red, scale: 2}, green, blue]},
    /scale and offset must be identity/
  );
  refusal(
    {...props, image: [{...red, validity: view('uint32', 1)}, green, blue]},
    /image\[0\].validity must have 24 rows/
  );
  refusal({...props, output: undefined as never}, /output must supply patchEmbeddings/);
  refusal(
    {...props, output: {...output, status: {} as never}},
    /output.status must supply complete/
  );
  refusal(
    {...props, output: {...output, status: 1 as never}},
    /output.status must supply complete/
  );
  refusal(
    {
      ...props,
      output: {...output, status: {...output.status, overflow: output.status.complete} as never}
    },
    /output.status\.overflow has no writer/
  );
  refusal(
    {...props, output: {...output, pixelEmbeddings: undefined}},
    /pixelValidity requires output.pixelEmbeddings/
  );
  refusal(
    {
      ...props,
      output: {
        ...output,
        patchEmbeddings: view('uint32', 96) as unknown as GraphDataView<'float32'>
      }
    },
    /patchEmbeddings must be packed.*float32/
  );
  refusal(
    {...props, output: {...output, status: {complete: view('uint32', 2)}}},
    /output.status.complete must have 1 rows/
  );
  const alias = graph.createDataView(output.patchValidity.buffer, {format: 'uint32', length: 1});
  refusal(
    {...props, output: {...output, status: {complete: alias}}},
    /output.patchValidity.*output.status.complete|output.status.complete.*output.patchValidity/
  );
  if (!output.pixelEmbeddings) throw new Error('Expected the pixel fixture');
  const inputAlias = graph.createDataView(output.pixelEmbeddings.buffer, {
    format: 'float32',
    length: 24
  });
  refusal(
    {...props, image: [band(inputAlias), green, blue]},
    /output.pixelEmbeddings conflicts with red/
  );
  const copyOnly = graph.createTransientBuffer({
    id: 'copy-only',
    usage: Buffer.COPY_DST,
    byteLength: 96
  });
  refusal(
    {
      ...props,
      image: [band(graph.createDataView(copyOnly, {format: 'float32', length: 24})), green, blue]
    },
    /image\[0\].storage.values buffer usage must include Buffer.STORAGE/
  );

  refusal({...props, weights: {} as never}, /weights.buffers must be an array/);
  refusal(
    {...props, weights: {...weights, layout: undefined as never}},
    /weights.layout must supply/
  );
  refusal(
    {...props, weights: {...weights, layout: {...layout, maximumBufferBytes: 0}}},
    /weights.layout.maximumBufferBytes.*\[4,/
  );
  refusal(
    {...props, weights: {...weights, layout: {...layout, maximumBufferBytes: 4}}},
    /weights.layout.tensors.cls_token bytes.*at most 4/
  );
  refusal(
    {...props, weights: {...weights, layout: {...layout, bufferLengths: []}}},
    /weights.layout.bufferLengths must have/
  );
  refusal(
    {
      ...props,
      weights: {
        ...weights,
        layout: {...layout, bufferLengths: [1, ...layout.bufferLengths.slice(1)]}
      }
    },
    /bufferLengths\[0\].*float32 words/
  );
  refusal(
    {
      ...props,
      weights: {
        ...weights,
        layout: {
          ...layout,
          tensors: {...layout.tensors, cls_token: {buffer: 0, offset: 4, shape: [1, 16]}}
        }
      }
    },
    /tensors.cls_token.*offset 0.*shape/
  );
  refusal(
    {
      ...props,
      weights: {
        ...weights,
        layout: {...layout, tensors: {...layout.tensors, extra: {buffer: 0, offset: 0, shape: [1]}}}
      }
    },
    /tensors names must have/
  );
  refusal({...props, weights: {...weights, buffers: []}}, /weights.buffers must have/);
  refusal(
    {...props, weights: {...weights, buffers: [view('float32', 1), ...weights.buffers.slice(1)]}},
    /weights.buffers\[0\] must have/
  );
  const length = layout.bufferLengths[0];
  const unaligned = graph.createDataView(buffer(length * 4 + 4), {
    format: 'float32',
    byteOffset: 4,
    length
  });
  refusal(
    {...props, weights: {...weights, buffers: [unaligned, ...weights.buffers.slice(1)]}},
    /weights.buffers\[0\].byteOffset must be 256-byte aligned/
  );
});

it('checks binding ranges, dispatch, workgroup storage, and peak live activations during construction', () => {
  const {props, device, graph} = fixture({width: 96, height: 64, pixels: false});
  const limits = device.limits;
  const before = getAuditResourceCounts({device, graph});
  const contributor = new GPUImageDenseFeatures(props);
  const largestBinding = contributor.largestStorageBindingByteLength;
  const check = (name: keyof typeof limits, limit: number, message: RegExp) => {
    const previous = limits[name];
    Object.defineProperty(limits, name, {value: limit, configurable: true});
    try {
      refusal(props, message);
      expect(getAuditResourceCounts({device, graph})).toEqual(before);
    } finally {
      Object.defineProperty(limits, name, {value: previous, configurable: true});
    }
  };
  const small = fixture({pixels: false});
  Object.defineProperty(small.device.limits, 'maxStorageBufferBindingSize', {value: 1000});
  refusal(small.props, /weights.layout.tensors.*bytes must be at most 1000/);
  check('maxStorageBufferBindingSize', 1000, /image\[0\].storage.values.*limit 1000/);
  check(
    'maxStorageBufferBindingSize',
    largestBinding - 4,
    /activation needs.*bytes in one binding/
  );
  check('maxBufferSize', 100, /image\[0\].storage.values buffer byteLength.*at most 100/);
  check(
    'maxBufferSize',
    contributor.peakActivationByteLength - 4,
    /peak activation bytes must be at most/
  );
  check('maxStorageBuffersPerShaderStage', 3, /patch-input storage bindings must be at most 3/);
  check('maxComputeInvocationsPerWorkgroup', 128, /kernel workgroup invocations.*128/);
  check('maxComputeWorkgroupSizeX', 32, /kernel workgroup width.*32/);
  check('maxComputeWorkgroupSizeY', 8, /matrix tile height.*8/);
  check('maxComputeWorkgroupStorageSize', 1024, /matrix workgroup storage bytes.*1024/);
  check('maxComputeWorkgroupStorageSize', 4096, /attention workgroup storage bytes.*4096/);
  check('maxComputeWorkgroupsPerDimension', 1, /patch-input dispatch workgroups.*at most 1/);
});

it('checks the largest planned binding before declaring any graph resources', () => {
  const {props, device, graph} = fixture();
  const contributor = new GPUImageDenseFeatures(props);
  const {largestStorageBindingByteLength} = contributor;
  const before = getAuditResourceCounts({device, graph});
  const limits = device.limits;
  const originalLimit = limits.maxStorageBufferBindingSize;
  try {
    Object.defineProperty(limits, 'maxStorageBufferBindingSize', {
      value: largestStorageBindingByteLength - 4,
      configurable: true
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      new RegExp(
        `^image-test.*largest planned storage binding needs ${largestStorageBindingByteLength} bytes`
      )
    );
    expect(getAuditResourceCounts({device, graph})).toEqual(before);

    Object.defineProperty(limits, 'maxStorageBufferBindingSize', {
      value: largestStorageBindingByteLength
    });
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  } finally {
    Object.defineProperty(limits, 'maxStorageBufferBindingSize', {value: originalLimit});
  }
});

it('snapshots layout and live bindings, declares the exact command count, and emits parseable WGSL', () => {
  const {props, graph} = fixture();
  const contributor = new GPUImageDenseFeatures(props);
  props.grid.width = 8;
  props.weights.buffers.splice(0);
  props.weights.layout = {...props.weights.layout, tensors: {}};
  props.output.status.complete = props.output.patchValidity;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(kernels).toHaveLength(nodes.length);
  for (const {id, source, constants} of kernels) {
    expect(() => new WgslReflect(source), id).not.toThrow();
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const sources = kernels.map(kernel => kernel.source);
  expect(sources.some(source => source.includes('sqrt(1e-5)'))).toBe(true);
  expect(
    sources.some(
      source => source.includes('workgroupBarrier()') && source.includes('TOKEN_CAPACITY = 9u')
    )
  ).toBe(true);
  expect(
    sources.some(source => source.includes('projection == 1u') && source.includes('token <= 2u'))
  ).toBe(true);
  expect(
    sources.some(source => source.includes('sampleAlignCorners') && source.includes('2u * pixel'))
  ).toBe(true);
  expect(sources.filter(source => source.includes('leftTile'))).toHaveLength(9);
});

it('reuses inspected commands when the same contributor is added to the graph', () => {
  const {props, device, graph} = fixture();
  const contributor = new GPUImageDenseFeatures(props);
  const nodes = contributor.getCommandNodes(graph);
  const before = getAuditResourceCounts({device, graph});
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  graph.add(contributor);
  expect(getAuditResourceCounts({device, graph})).toEqual({
    ...before,
    nodes: before.nodes + nodes.length
  });
});

it('audits both WGSL passes for the DINOv2 register checkpoint position filter', () => {
  const {props, graph} = fixture({
    model: {
      ...synthetic.registerImpulse.model,
      variant: 'dinov2',
      positionInterpolation: 'antialiased'
    },
    width: 224,
    height: 224,
    pixels: false,
    weightBytes: 32 * 1024 * 1024
  });
  const contributor = new GPUImageDenseFeatures(props);
  const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).filter(
    kernel => /position-(columns|rows)$/.test(kernel.id)
  );
  expect(kernels).toHaveLength(2);
  for (const {source, constants} of kernels) {
    expect(source).toContain('2.0 * stretch');
    expect(() => new WgslReflect(source)).not.toThrow();
    expect(auditWGSLModule(source, constants)).toEqual([]);
  }
});

it('preserves large constant channels and interpolates varying channels across both position passes', () => {
  const source = new Float32Array((1 + 4 * 4) * 2);
  source.set([NaN, NaN]); // The patch filter must skip the class position.
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      source.set([2e38, (row === column ? 1 : 2) * 1e38], (1 + row * 4 + column) * 2);
    }
  }
  const horizontal = new Float32Array(4 * 2);
  const resized = new Float32Array(2);
  for (const [axis, input, destination] of [
    ['columns', source, horizontal],
    ['rows', horizontal, resized]
  ] as const) {
    const body = getImageDenseFeaturesAntialiasBody(4, 1, 2, axis, axis === 'columns');
    const shader = /* wgsl */ `
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> destination: array<f32>;
const sourceOffset = 0u;
const destinationOffset = 0u;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) invocation: vec3u) {
  let index = invocation.x;
  ${body}
}
`;
    const executor = new WgslExec(new WgslParser().parse(shader));
    executor.dispatchWorkgroups('main', destination.length, {0: [input, destination]});
  }
  expect(resized[0]).toBe(Math.fround(2e38));
  // The inner and outer Keys taps at distances 1/8 and 3/8 have these exact weights.
  const weights = [0.7275390625, 0.9638671875, 0.9638671875, 0.7275390625];
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const diagonalFraction = weights.reduce((sum, weight) => sum + weight ** 2, 0) / total ** 2;
  expect(resized[1] / 1e38).toBeCloseTo(2 - diagonalFraction, 6);
});

it('uses one model variant read for validation and both position settings', () => {
  let reads = 0;
  const model: ImageDenseFeaturesModel = {
    ...synthetic.rotary.model,
    variant: 'dinov2',
    positionGridSize: 4,
    positionInterpolation: 'antialiased'
  };
  Object.defineProperty(model, 'variant', {
    get: () => (++reads === 1 ? 'dinov2' : 'dinov3')
  });
  expect(resolveImageDenseFeaturesModel('image-test', model)).toMatchObject({
    variant: 'dinov2',
    positionGridSize: 4,
    positionInterpolation: 'antialiased'
  });
  expect(reads).toBe(1);
});

it('checks a deliberately non-symmetric deterministic projection fixture', () => {
  const {layout} = fixture();
  const shards = randomWeightShards(layout);
  const {buffer, offset} = layout.tensors['blocks.0.attn.proj.weight'];
  expect(shards[buffer][offset + 1]).not.toBe(shards[buffer][offset + 16]);
  const repeated = randomWeightShards(layout);
  expect(repeated).toEqual(shards);
});

function operationProps({props, layout}: ReturnType<typeof fixture>) {
  return {
    id: 'image-test',
    device: props.device,
    grid: props.grid,
    model: props.model,
    image: [{values: 'red'}, {values: 'green'}, {values: 'blue'}] as const,
    weights: {layout, buffers: layout.bufferLengths.map((_, index) => `shard-${index}`)},
    output: {patchEmbeddings: 'patches', patchValidity: 'validity', status: {complete: 'complete'}}
  };
}

it('rejects unsupported non-enumerable and inherited status destinations before capture', () => {
  const data = fixture();
  const {props} = data;
  const operation = operationProps(data);
  const completeGetter = vi.fn(() => props.output.status.complete);
  const resourceGetter = vi.fn(() => operation.output.status.complete);
  for (const inherited of [false, true]) {
    const makeStatus = <Value>(overflow: Value, complete: () => Value) => {
      const owner = Object.defineProperty({}, 'overflow', {value: overflow});
      const status = inherited ? Object.create(owner) : owner;
      return Object.defineProperty(status, 'complete', {get: complete}) as {complete: Value};
    };
    refusal(
      {
        ...props,
        output: {...props.output, status: makeStatus(props.output.status.complete, completeGetter)}
      },
      /output.status\.overflow has no writer/
    );
    expect(
      () =>
        new GPUImageDenseFeaturesOperation({
          ...operation,
          output: {...operation.output, status: makeStatus('overflow', resourceGetter)}
        })
    ).toThrow(/^image-test.*output.status\.overflow has no writer/);
  }
  expect(completeGetter).not.toHaveBeenCalled();
  expect(resourceGetter).not.toHaveBeenCalled();
});

it('validates operation names and shape before lowering graph ports', () => {
  const options = operationProps(fixture());
  expect(() => new GPUImageDenseFeaturesOperation(options)).not.toThrow();
  expect(
    () =>
      new GPUImageDenseFeaturesOperation({
        ...options,
        output: {...options.output, patchEmbeddings: ''}
      })
  ).toThrow(/^image-test.*patchEmbeddings/);
  expect(
    () =>
      new GPUImageDenseFeaturesOperation({
        ...options,
        output: {...options.output, pixelValidity: 'pixels'}
      })
  ).toThrow(/^image-test.*pixelValidity requires output.pixelEmbeddings/);
  const sparseImage = new Array(3) as unknown as typeof options.image;
  Object.assign(sparseImage, {0: options.image[0], 2: options.image[2]});
  expect(() => new GPUImageDenseFeaturesOperation({...options, image: sparseImage})).toThrow(
    /^image-test.*image\[1\] must supply a graph name/
  );
  const sparseWeights = options.weights.buffers.slice();
  delete sparseWeights[0];
  expect(
    () =>
      new GPUImageDenseFeaturesOperation({
        ...options,
        weights: {...options.weights, buffers: sparseWeights}
      })
  ).toThrow(/^image-test.*weights.buffers\[0\] must be a non-empty graph value name/);
});
