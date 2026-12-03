// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {Buffer, type Device} from '@luma.gl/core';
import {
  GraphVectorView,
  type GPUGraphVectorFormat,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPUImageMultiviewDepth,
  GPUImageMultiviewDepthOperation,
  getMultiviewDepthWeightLayout,
  packMultiviewDepthSafetensors,
  type GPUImageMultiviewDepthImage,
  type GPUImageMultiviewDepthProps
} from '../../../src/raster-analysis/multiview-depth/index';
import {resolveMultiviewDepthProps} from '../../../src/raster-analysis/multiview-depth/gpu-image-multiview-depth';
import {createMultiviewDepthNodes} from '../../../src/raster-analysis/multiview-depth/multiview-depth-nodes';
import {
  packMultiviewDepthWeightLayout,
  planMultiviewDepthWeights,
  type MultiviewDepthWeightLayout
} from '../../../src/raster-analysis/multiview-depth/multiview-depth-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  addDepthUvReference,
  attendDepthHead,
  computeMultiviewDepthReference,
  depthCameraReference,
  FIXTURE_HEIGHT,
  FIXTURE_MAXIMUM_SHARD_BYTES,
  FIXTURE_MODEL,
  FIXTURE_VIEW_COUNT,
  FIXTURE_WIDTH,
  makeDepthFixture,
  perturbDepthFixtureView,
  positionalDepthReference,
  resizeDepthReference,
  rotateDepthHead,
  selectDepthReference,
  transposeDepthReference
} from './multiview-depth-reference';

const devices: Device[] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(
  width = 14,
  height = 14,
  viewCount = 2,
  weights = getMultiviewDepthWeightLayout()
) {
  const context = createKernelAuditContext('multiview-depth');
  devices.push(context.device);
  const {view, device} = context;
  // NullDevice otherwise reports WebGL bind group and alignment limits.
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const pixels = width * height * viewCount;
  function band(id: string, values: GraphDataView<'float32'>): GPUImageMultiviewDepthImage[number] {
    return {id, format: 'float32', storage: {kind: 'buffer', values}};
  }
  const props = {
    id: 'scene-test',
    device,
    grid: {width, height},
    viewCount,
    image: [
      band('red', view('float32', pixels)),
      band('green', view('float32', pixels)),
      band('blue', view('float32', pixels))
    ] as const,
    weights: {buffers: weights.shardLengths.map(length => view('float32', length))},
    output: {
      depth: view('float32', pixels),
      confidence: view('float32', pixels),
      validity: view('uint32', pixels),
      extrinsics: view('float32', viewCount * 12),
      intrinsics: view('float32', viewCount * 9),
      status: {complete: view('uint32', 1)}
    }
  };
  return {...context, props};
}

it('refuses invalid construction ports before declaring resources', () => {
  const context = fixture();
  const {props, graph, view} = context;
  const refusal = (override: Partial<GPUImageMultiviewDepthProps>, message: string) => {
    const malformed = {...props, ...override};
    const before = getAuditResourceCounts(context);
    expect(() => new GPUImageMultiviewDepth(malformed)).toThrowError(
      new RegExp(`^scene-test.*${message}`)
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  };
  const [red, green, blue] = props.image;
  refusal({device: undefined}, 'device must support WebGPU compute');
  refusal({viewCount: 0}, 'viewCount');
  refusal({viewCount: 9}, 'viewCount');
  refusal({grid: undefined}, 'grid must supply width and height');
  refusal({grid: {width: 519, height: 14}}, 'grid.width');
  refusal({grid: {width: 14, height: 15}}, 'grid.height must be a multiple of 14');
  refusal(
    {referenceViewStrategy: 'middle' as 'first'},
    'referenceViewStrategy must be first or saddle-balanced'
  );
  refusal({image: undefined}, 'image must contain three RGB');
  refusal({image: [undefined!, green, blue]}, 'image\\[0\\] must be a float32 buffer band');
  refusal(
    {image: [{...red, format: 'sint32' as 'float32'}, green, blue]},
    'image\\[0\\] must be a float32 buffer band'
  );
  refusal({image: [{...red, noDataValue: -1}, green, blue]}, 'image\\[0\\].noDataValue');
  refusal({image: [{...red, scale: 2}, green, blue]}, 'image\\[0\\].scale and offset');
  refusal(
    {image: [{...red, validity: view('uint32', 1)}, green, blue]},
    'image\\[0\\].validity must have 392 rows'
  );
  refusal({output: undefined}, 'output must supply depth');
  refusal(
    {output: {...props.output, validity: undefined, status: undefined!}},
    'output.status must supply only complete'
  );
  refusal({output: {...props.output, status: {complete: undefined!}}}, 'output.status.complete');
  refusal(
    {output: {...props.output, status: {complete: view('uint32', 2)}}},
    'output.status.complete must have 1 rows'
  );
  refusal(
    {
      output: {...props.output, depth: props.output.validity as unknown as GraphDataView<'float32'>}
    },
    'output.depth.*float32'
  );
  refusal(
    {output: {...props.output, extrinsics: props.output.intrinsics}},
    'output.extrinsics must have 24 rows'
  );
  refusal(
    {output: {...props.output, intrinsics: props.output.depth}},
    'output.intrinsics must have 18 rows'
  );
  refusal({output: {...props.output, confidence: props.output.depth}}, 'output.*overlap');
  refusal(
    {output: {...props.output, depth: red.storage.values}},
    'output.depth conflicts with red'
  );
  const nonStorage = graph.createTransientBuffer({
    id: 'non-storage',
    byteLength: 1568,
    usage: Buffer.COPY_SRC
  });
  refusal(
    {
      output: {
        ...props.output,
        depth: graph.createDataView(nonStorage, {format: 'float32', length: 392})
      }
    },
    'output.depth buffer usage must include Buffer.STORAGE'
  );
  refusal({weights: undefined}, 'weights.buffers must be an array');
  refusal(
    {weights: {buffers: [], maximumShardBytes: 257}},
    'maximumShardBytes must be a multiple of 256'
  );
  refusal({weights: {buffers: [], maximumShardBytes: 256}}, 'weights tensor .* byteLength');
  refusal({weights: {buffers: []}}, 'weights.buffers must have');
  refusal(
    {weights: {buffers: [view('float32', 1), ...props.weights.buffers.slice(1)]}},
    'weights.buffers\\[0\\] must have'
  );
  const first = props.weights.buffers[0];
  const offset = graph.createDataView(context.buffer(first.buffer.byteLength + 4), {
    format: 'float32',
    length: first.length,
    byteOffset: 4
  });
  refusal(
    {weights: {buffers: [offset, ...props.weights.buffers.slice(1)]}},
    'weights.buffers\\[0\\].byteOffset must be 256-byte aligned'
  );
  const workgroupStorage = props.device.limits.maxComputeWorkgroupStorageSize;
  Object.assign(props.device.limits, {maxComputeWorkgroupStorageSize: 8192});
  refusal({}, 'workgroup storage bytes.*8192');
  Object.assign(props.device.limits, {maxComputeWorkgroupStorageSize: workgroupStorage});
  const maximumBinding = props.device.limits.maxStorageBufferBindingSize;
  Object.assign(props.device.limits, {maxStorageBufferBindingSize: 4096});
  refusal({}, 'weights tensor .*in one binding');
  Object.assign(props.device.limits, {maxStorageBufferBindingSize: maximumBinding});
});

it('declares bounded native stages from the captured topology', () => {
  const layout = planMultiviewDepthWeights(
    'scene-test',
    FIXTURE_MODEL,
    FIXTURE_MAXIMUM_SHARD_BYTES
  );
  const {props, graph} = fixture(FIXTURE_WIDTH, FIXTURE_HEIGHT, FIXTURE_VIEW_COUNT, layout);
  const resolved = resolveMultiviewDepthProps(
    {
      ...props,
      weights: {...props.weights, maximumShardBytes: FIXTURE_MAXIMUM_SHARD_BYTES}
    },
    FIXTURE_MODEL
  );
  props.grid.width = 1;
  props.weights.buffers.length = 0;
  props.output.status.complete = props.output.validity;
  const nodes = createMultiviewDepthNodes(graph, resolved);
  expect(nodes.length).toBeLessThanOrEqual(resolved.estimatedCommandNodeCount);
  expect(nodes.filter(node => /decode|refinenet/.test(node.id))).toHaveLength(0);
  const stepNames = resolved.plan.steps.map(step => step.name);
  const metrics = resolved.plan.steps.find(step => step.name === 'reference-metrics');
  expect(metrics).toMatchObject({
    kind: 'kernel',
    bindings: expect.arrayContaining([
      ['source', 'block-2-output'],
      ['invalid', 'invalid', 'atomic']
    ])
  });
  expect(stepNames.indexOf('reference-index')).toBeLessThan(stepNames.indexOf('block-3-norm1'));
  expect(stepNames.indexOf('camera-token-injection')).toBeGreaterThan(
    stepNames.indexOf('block-3-output')
  );
  expect(
    resolved.plan.steps
      .filter(step => step.kind === 'attention')
      .map(step => (step.kind === 'attention' ? [step.shape.batchSize, step.shape.keyCount] : []))
  ).toEqual([
    [3, 7],
    [3, 7],
    [3, 7],
    [3, 7],
    [3, 7],
    [1, 21],
    [3, 7],
    [1, 21],
    [3, 7],
    [1, 21],
    [3, 7],
    [1, 21]
  ]);
  const sources = getGPUCommandNodeKernelSources(nodes);
  const generated = sources.filter(source =>
    /(?:input-tokens|rotary-query|reference-index|camera-calibration|reassemble-0-transpose)$/.test(
      source.id
    )
  );
  expect(generated).toHaveLength(12);
  for (const {id, source} of generated) {
    expect(source, id).not.toContain('${');
    expect(() => new WgslReflect(source), id).not.toThrow();
  }
  const second = fixture();
  const publicContributor = new GPUImageMultiviewDepth(second.props);
  expect(publicContributor.estimatedCommandNodeCount).toBeGreaterThan(400);
  expect(() => publicContributor.getCommandNodes(graph)).toThrow(/^scene-test.*device must match/);
});

it('stripes a large global query axis without shortening its key sequence', () => {
  const maximumShardBytes = FIXTURE_MAXIMUM_SHARD_BYTES;
  const layout = planMultiviewDepthWeights('scene-test', FIXTURE_MODEL, maximumShardBytes);
  const {props} = fixture(448, 448, 4, layout);
  const resolved = resolveMultiviewDepthProps(
    {
      ...props,
      weights: {...props.weights, maximumShardBytes}
    },
    FIXTURE_MODEL
  );
  const firstGlobal = resolved.plan.steps.flatMap(step =>
    step.kind === 'attention' && step.name.startsWith('block-5-') ? [step.shape] : []
  );
  // 32 × 32 patches plus one camera token, four views and 257 key tiles.
  expect(firstGlobal.map(shape => shape.keyCount)).toEqual([4100, 4100, 4100, 4100]);
  expect(firstGlobal.map(shape => shape.queryCount)).toEqual([1360, 1360, 1360, 20]);
  expect(resolved.plan.steps.some(step => step.name === 'block-5-attention-4080-queries')).toBe(
    true
  );
});

it('checks rotary axes, scaled softmax, reference choice and W2C inversion against hand values', () => {
  const rotated = rotateDepthHead([1, 0, 0, 2], Math.PI / 2, Math.PI);
  [0, 1, 0, -2].forEach((value, index) => expect(rotated[index]).toBeCloseTo(value, 12));
  const secondPairs = rotateDepthHead([0, 1, 0, 0, 0, 2, 0, 0], 2, 3);
  [0, Math.cos(0.2), 0, Math.sin(0.2), 0, 2 * Math.cos(0.3), 0, 2 * Math.sin(0.3)].forEach(
    (value, index) => expect(secondPairs[index]).toBeCloseTo(value, 12)
  );
  const [attention] = attendDepthHead(
    [1, 0, 0, 0],
    [
      [0, 0, 0, 0],
      [2, 0, 0, 0]
    ],
    [[10], [20]]
  );
  expect(attention).toBeCloseTo(10 + (10 * Math.E) / (1 + Math.E), 12);
  expect(
    selectDepthReference([
      [1, 0],
      [0, 2],
      [0, 4]
    ])
  ).toBe(1);
  expect(
    selectDepthReference([
      [0, 0],
      [1, 0],
      [2, 0]
    ])
  ).toBeUndefined();
  expect(
    selectDepthReference([
      [1e20, 0],
      [1, 0],
      [2, 0]
    ])
  ).toBeUndefined();
  const camera = depthCameraReference(
    [1, 2, 3],
    [0, 0, 2, 2],
    [Math.PI / 2, 2 * Math.atan(0.5)],
    42,
    28
  );
  [0, 1, 0, -2, -1, 0, 0, 1, 0, 0, 1, -3].forEach((value, index) =>
    expect(camera.extrinsics[index]).toBeCloseTo(value, 12)
  );
  [42, 0, 21, 0, 14, 14, 0, 0, 1].forEach((value, index) =>
    expect(camera.intrinsics[index]).toBeCloseTo(value, 12)
  );
});

it('checks spatial reassembly, singleton resizing, positional grid edges and UV ordering', () => {
  expect(
    transposeDepthReference({width: 1, height: 1, channels: 1, data: [3]}, 2, [1, 2, 3, 4], [2])
      .data
  ).toEqual([5, 8, 11, 14]);
  const source = {width: 2, height: 2, channels: 1, data: [2, 6, 8, 12]};
  expect(resizeDepthReference(source, 1, 1).data).toEqual([2]);
  expect(resizeDepthReference(source, 3, 3).data).toEqual([2, 4, 6, 5, 7, 9, 8, 10, 12]);
  expect(positionalDepthReference([9, 1, 2, 3, 4], 2, 2, 2, 1, 0, 1, 0)).toBe(3);
  expect(positionalDepthReference([9, 2, 2, 2, 2], 2, 3, 1, 1, 2, 0, 0)).toBeCloseTo(2, 12);
  const encodedGrid = addDepthUvReference(
    {width: 2, height: 1, channels: 4, data: new Array(8).fill(0)},
    4,
    3
  ).data;
  [Math.sin(-0.4), Math.cos(-0.4), 0, 1, Math.sin(0.4), Math.cos(0.4), 0, 1].forEach(
    (value, index) => expect(encodedGrid[index]).toBeCloseTo(value * 0.1, 12)
  );
});

it('pins the reference winner before block 3 even when block 3 changes it', () => {
  const layout = planMultiviewDepthWeights(
    'scene-test',
    FIXTURE_MODEL,
    FIXTURE_MAXIMUM_SHARD_BYTES
  );
  const {tensors, colorBands} = makeDepthFixture(layout);
  const result = computeMultiviewDepthReference(tensors, colorBands);
  expect(result.reference).toBe(1);
  expect(result.referenceAfterBlock3).toBe(2);
  expect(result.depth).toHaveLength(FIXTURE_VIEW_COUNT * FIXTURE_WIDTH * FIXTURE_HEIGHT);
  expect(result.depth.every(value => Number.isFinite(value) && value > 0)).toBe(true);
  expect(result.confidence.every(value => Number.isFinite(value) && value > 1)).toBe(true);
  expect(result.stages['tap-11']).toHaveLength(3 * 6 * 2 * FIXTURE_MODEL.width);
});

it('moves A’s global attention and depth when only view B changes', () => {
  const layout = planMultiviewDepthWeights(
    'scene-test',
    FIXTURE_MODEL,
    FIXTURE_MAXIMUM_SHARD_BYTES
  );
  const {tensors, colorBands} = makeDepthFixture(layout, 'first');
  const before = computeMultiviewDepthReference(tensors, colorBands, 'first');
  const after = computeMultiviewDepthReference(
    tensors,
    perturbDepthFixtureView(colorBands),
    'first'
  );
  const viewWords = 7 * FIXTURE_MODEL.width;
  expect(before.stages['block-4-attended'].slice(0, viewWords)).toEqual(
    after.stages['block-4-attended'].slice(0, viewWords)
  );
  const change = after.stages['block-5-attended'][0] - before.stages['block-5-attended'][0];
  // B’s six patch values change from about -3.8 to +3.8 and contribute 6/21 of the mean.
  expect(change).toBeGreaterThan(2);
  expect(change).toBeLessThan(2.3);
  const plane = FIXTURE_WIDTH * FIXTURE_HEIGHT;
  expect(
    before.depth
      .slice(0, plane)
      .some((value, pixel) => Math.abs(value - before.depth[plane + pixel]) > 1e-6)
  ).toBe(true);
  expect(
    before.depth.slice(0, plane).some((value, pixel) => Math.abs(value - after.depth[pixel]) > 1e-6)
  ).toBe(true);
});

it('allows disjoint camera slices and refuses overlapping logical or simultaneous binding ranges', () => {
  const {props, graph, buffer} = fixture(14, 14, 1);
  const cameras = buffer(88);
  const extrinsics = graph.createDataView(cameras, {format: 'float32', length: 12, byteOffset: 4});
  const intrinsics = graph.createDataView(cameras, {format: 'float32', length: 9, byteOffset: 52});
  expect(
    () => new GPUImageMultiviewDepth({...props, output: {...props.output, extrinsics, intrinsics}})
  ).not.toThrow();
  const overlapping = graph.createDataView(cameras, {format: 'float32', length: 9, byteOffset: 48});
  expect(
    () =>
      new GPUImageMultiviewDepth({
        ...props,
        output: {...props.output, extrinsics, intrinsics: overlapping}
      })
  ).toThrow(/^scene-test.*logical byte ranges must not overlap/);

  const raster = buffer(196 * 8);
  const depth = graph.createDataView(raster, {format: 'float32', length: 196});
  const confidence = graph.createDataView(raster, {
    format: 'float32',
    length: 196,
    byteOffset: 784
  });
  expect(
    () =>
      new GPUImageMultiviewDepth({
        ...props,
        output: {...props.output, depth, confidence}
      })
  ).toThrow(/^scene-test.*aligned binding byte ranges must not overlap/);
});

it('lowers named DA3 ports with exact formats and lengths, including caller-owned completeness', () => {
  const {props, graph, view} = fixture();
  const operationProps = {
    id: props.id,
    device: props.device,
    grid: props.grid,
    viewCount: props.viewCount,
    image: [
      {values: 'imageRed', validity: 'redValid'},
      {values: 'imageGreen'},
      {values: 'imageBlue'}
    ] as const,
    weights: {buffers: props.weights.buffers.map((_, index) => `shard-${index}`)},
    output: {
      depth: 'depthMap',
      confidence: 'depthConfidence',
      validity: 'outputValid',
      extrinsics: 'cameraExtrinsics',
      intrinsics: 'cameraIntrinsics',
      status: {complete: 'sceneComplete'}
    }
  };
  const operation = new GPUImageMultiviewDepthOperation(operationProps);
  expect(operation.getOutput('complete')).toEqual({
    value: 'sceneComplete',
    format: 'uint32',
    length: 1
  });
  expect(operation.getOutput('depth')).toEqual({value: 'depthMap', format: 'float32', length: 392});
  expect(operation.getOutput('intrinsics')?.length).toBe(18);
  expect(
    () =>
      new GPUImageMultiviewDepthOperation({
        ...operationProps,
        output: {...operationProps.output, status: {complete: 'imageRed'}}
      })
  ).toThrow(/^scene-test.*outputs.complete.*no other port uses/);
  expect(
    () =>
      new GPUImageMultiviewDepthOperation({
        ...operationProps,
        output: {...operationProps.output, status: {complete: ''}}
      })
  ).toThrow(/^scene-test.*outputs.complete.value must be a non-empty graph value name/);

  const ports: Record<string, GraphDataView> = {
    red: props.image[0].storage.values,
    redMask: view('uint32', 392),
    green: props.image[1].storage.values,
    blue: props.image[2].storage.values,
    depth: props.output.depth,
    confidence: props.output.confidence,
    validity: props.output.validity,
    extrinsics: props.output.extrinsics,
    intrinsics: props.output.intrinsics,
    complete: props.output.status.complete,
    ...Object.fromEntries(props.weights.buffers.map((shard, index) => [`weights${index}`, shard]))
  };
  function lower(override: Record<string, GraphDataView> = {}) {
    const unused = () => {
      throw new Error('DA3 reads and writes packed vector ports');
    };
    return operation.createNodes({
      graph,
      resolveScalar: unused,
      resolveTexture: unused,
      resolveTextureView: unused,
      resolveVector<Format extends GPUGraphVectorFormat>(port: string) {
        const data = (override[port] ?? ports[port]) as GraphDataView<Format>;
        return new GraphVectorView({
          id: port,
          name: port,
          format: data.format,
          length: data.length,
          valueLength: data.length,
          stride: 1,
          byteStride: data.byteStride,
          rowByteLength: data.rowByteLength,
          data: [data]
        });
      }
    });
  }
  expect(lower()).toBeInstanceOf(GPUImageMultiviewDepth);
  expect(() => lower({red: view('uint32', 392)})).toThrow(/^scene-test.*red.*format float32/);
  expect(() => lower({redMask: view('float32', 392)})).toThrow(
    /^scene-test.*redMask.*format uint32/
  );
  expect(() => lower({red: view('float32', 391)})).toThrow(
    /^scene-test.*image\[0\].storage.values must have 392 rows/
  );
  expect(() => lower({weights0: view('float32', 1)})).toThrow(
    /^scene-test.*weights.buffers\[0\] must have/
  );
  expect(() => lower({complete: view('float32', 1)})).toThrow(
    /^scene-test.*complete.*format uint32/
  );
  expect(() => lower({complete: view('uint32', 2)})).toThrow(
    /^scene-test.*output.status.complete must have 1 rows/
  );
});

function checkpoint(name: string, shape: number[], dtype: 'F32' | 'I32', values: number[]) {
  const header = new TextEncoder().encode(
    JSON.stringify({
      [name]: {shape, dtype, data_offsets: [0, values.length * 4]}
    })
  );
  const bytes = new Uint8Array(8 + header.length + values.length * 4);
  bytes.set(header, 8);
  const data = new DataView(bytes.buffer);
  data.setBigUint64(0, BigInt(header.length), true);
  for (const [index, value] of values.entries())
    data.setFloat32(8 + header.length + index * 4, value, true);
  return bytes;
}

it('matches the Small checkpoint names and rejects missing, mis-shaped and non-floating tensors', () => {
  const layout = getMultiviewDepthWeightLayout();
  const names = new Map(layout.tensors.map(({name, shape}) => [name, shape]));
  expect(names.get('model.backbone.pretrained.patch_embed.proj.weight')).toEqual([384, 3, 14, 14]);
  expect(names.get('model.backbone.pretrained.pos_embed')).toEqual([1, 1370, 384]);
  expect(names.get('model.backbone.pretrained.blocks.4.attn.q_norm.weight')).toEqual([64]);
  expect(names.has('model.backbone.pretrained.blocks.3.attn.q_norm.weight')).toBe(false);
  expect(names.has('model.head.scratch.refinenet4.resConfUnit1.conv1.weight')).toBe(false);
  expect(names.get('model.cam_dec.backbone.0.weight')).toEqual([768, 768]);
  expect(() => packMultiviewDepthSafetensors(checkpoint('unrelated', [1], 'F32', [5]))).toThrow(
    /^image-multiview-depth.*weights must include tensor model.backbone.pretrained.patch_embed.proj.weight/
  );
  const testing: MultiviewDepthWeightLayout = {
    tensors: [{name: 'example', shape: [2], shard: 0, offset: 64, length: 2}],
    shardLengths: [66]
  };
  expect(() =>
    packMultiviewDepthWeightLayout(checkpoint('example', [1, 2], 'F32', [5, 12]), testing)
  ).toThrow(/^image-multiview-depth.*weights tensor example must have shape/);
  expect(() =>
    packMultiviewDepthWeightLayout(checkpoint('example', [2], 'I32', [5, 12]), testing)
  ).toThrow(/^image-multiview-depth.*weights tensor example dtype must be/);
  const [packed] = packMultiviewDepthWeightLayout(
    checkpoint('example', [2], 'F32', [5, 12]),
    testing
  );
  expect([...packed.slice(63)]).toEqual([0, 5, 12]);
});
