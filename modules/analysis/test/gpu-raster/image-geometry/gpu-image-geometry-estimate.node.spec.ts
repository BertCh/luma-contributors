// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getImageGeometryWeightLayout,
  GPUImageGeometryEstimate,
  GPUImageGeometryEstimateOperation,
  IMAGE_GEOMETRY_SMALL_MODEL,
  type GPUImageGeometryEstimateProps,
  type ImageGeometryWeightLayout
} from '../../../src/raster-analysis/image-geometry';
import {resolveImageGeometryProps} from '../../../src/raster-analysis/image-geometry/gpu-image-geometry-estimate';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import checkpoint from './checkpoint-expected.json';
import synthetic from './synthetic-expected.json';
import {
  band,
  decodeFloats,
  SYNTHETIC_GEOMETRY_MODEL,
  SYNTHETIC_SHARD_BYTES
} from './image-geometry-test-data';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(real = false) {
  const context = createKernelAuditContext('image-geometry');
  const {device, view} = context;
  devices.push(device);
  const width = real ? 518 : synthetic.width;
  const height = real ? 518 : synthetic.height;
  const pixels = width * height;
  const layout = real
    ? getImageGeometryWeightLayout()
    : getImageGeometryWeightLayout(SYNTHETIC_GEOMETRY_MODEL, SYNTHETIC_SHARD_BYTES);
  const props: GPUImageGeometryEstimateProps = {
    device,
    grid: {width, height},
    tokenBudget: real ? undefined : synthetic.tokenBudget,
    model: real ? undefined : SYNTHETIC_GEOMETRY_MODEL,
    image: [
      band(view('float32', pixels), view('uint32', pixels)),
      band(view('float32', pixels), view('uint32', pixels)),
      band(view('float32', pixels), view('uint32', pixels))
    ],
    weights: {layout, buffers: layout.bufferLengths.map(length => view('float32', length))},
    output: {
      pointMap: view('float32x3', pixels),
      normals: view('float32x3', pixels),
      depth: view('float32', pixels),
      validity: view('uint32', pixels),
      fieldOfView: view('float32x2', 1),
      cameraBoundary: view('uint32', 1),
      status: {
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        iterationCount: view('uint32', 1)
      }
    }
  };
  return {...context, props, layout, pixels};
}

function refusal(props: GPUImageGeometryEstimateProps, message: RegExp): void {
  expect(() => new GPUImageGeometryEstimate({...props, id: 'moge-test'})).toThrow(
    new RegExp(`^moge-test.*${message.source}`)
  );
}

it('checks the NumPy oracle against closed-form pinhole recovery, replicate padding and transposed convolution', () => {
  const {camera, constantDepthCamera, transpose, replicate} = synthetic.handChecks;
  expect(camera[0]).toBeCloseTo(1.4, 8);
  expect(camera[6] - camera[1]).toBeCloseTo(0.75, 8);
  expect(camera.slice(2, 6)).toEqual([1, 0, 0, 24]);
  expect(constantDepthCamera).toEqual([0, 0, 0, 0, 0, 0, 0]);
  expect(transpose).toEqual([18, 23, 28, 33]);
  expect(replicate).toEqual([83, 185, 269]);
  expect(synthetic.outputs.validity.filter(Boolean)).toHaveLength(538);
  expect(synthetic.outputs.validity).toContain(0);
  expect(synthetic.outputs.complete).toEqual([1]);
  const depth = decodeFloats(synthetic.outputs.depth).filter(Number.isFinite);
  expect(Math.max(...depth) - Math.min(...depth)).toBeGreaterThan(0.4);
  expect(decodeFloats(checkpoint.outputs.fieldOfView)[0]).toBeGreaterThan(0);
});

it('preserves the negative GELU tail through the following projection in the oracle', () => {
  expect(synthetic.handChecks.geluTailProjection).toBeCloseTo(-1.01572955, 7);
});

it('checks camera sampling, rank and stopping diagnostics against the pinhole equation', () => {
  const {
    alternatingCamera,
    rankDeficientCamera,
    nearDepthCamera,
    interiorCamera,
    boundaryCamera,
    exhaustedCamera,
    boundaryMask
  } = synthetic.handChecks;
  expect(alternatingCamera[0]).toBeCloseTo(1.4, 8);
  expect(alternatingCamera[6] - alternatingCamera[1]).toBeCloseTo(0.75, 8);
  expect(rankDeficientCamera.slice(0, 5)).toEqual([0, 0, 0, 0, 0]);
  expect(nearDepthCamera[0]).toBeCloseTo(1, 8);
  expect(nearDepthCamera[1]).toBe(1 + 2 ** -18);
  expect(nearDepthCamera[6]).toBeCloseTo(2 ** -18, 10);
  expect(nearDepthCamera.slice(2, 6)).toEqual([1, 0, 0, 24]);
  expect(interiorCamera.slice(2, 6)).toEqual([1, 0, 0, 19]);
  expect(interiorCamera[6] / 2).toBeGreaterThan(0.3);
  expect(interiorCamera[6] / 2).toBeLessThan(0.5);
  expect(boundaryCamera[6]).toBeCloseTo(128 * 2.8, 8);
  expect(boundaryCamera.slice(2, 6)).toEqual([1, 0, 1, 23]);
  expect(exhaustedCamera.slice(2, 6)).toEqual([1, 1, 0, 3]);
  expect(boundaryMask).toEqual([false, false, false, true, true]);
});

it('declares the default model with the pinned 337-tensor layout and bounded transient storage', () => {
  const {props, graph, layout} = fixture(true);
  expect(layout.bufferLengths).toEqual(checkpoint.bufferLengths);
  expect(Object.keys(layout.tensors)).toHaveLength(337);
  expect(
    Object.values(layout.tensors).reduce(
      (total, tensor) => total + tensor.shape.reduce((size, axis) => size * axis, 1),
      0
    )
  ).toBe(35_103_662);
  expect(layout.tensors['encoder.backbone.patch_embed.proj.weight'].shape).toEqual([588, 384]);
  expect(layout.tensors['neck.resamplers.0.0.weight'].shape).toEqual([384, 256, 2, 2]);
  const contributor = new GPUImageGeometryEstimate(props);
  expect(contributor.weightByteLength).toBe(
    checkpoint.bufferLengths.reduce((total, length) => total + length * 4, 0)
  );
  expect(contributor.peakActivationByteLength).toBeGreaterThan(
    contributor.largestStorageBindingByteLength
  );
  expect(contributor.peakActivationByteLength).toBeLessThan(props.device.limits.maxBufferSize);
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
});

it('checks construction topology, image and output contracts with named refusals', () => {
  const {device, graph, view, props, pixels} = fixture();
  const before = getAuditResourceCounts({device, graph});
  refusal(
    {...props, device: {...device, type: 'webgl'} as typeof device},
    /device must support WebGPU/
  );
  refusal({...props, grid: {width: 1025, height: 2}}, /grid\.width.*1024/);
  refusal({...props, grid: {width: 2, height: 0}}, /grid\.height.*1024/);
  refusal({...props, tokenBudget: 3601}, /tokenBudget.*3600/);
  refusal(
    {...props, executionMode: 'half' as never},
    /executionMode must be reference or optimized/
  );
  refusal({...props, maximumIterations: -1}, /maximumIterations.*64/);
  refusal({...props, maximumIterations: 65}, /maximumIterations.*64/);
  expect(() => new GPUImageGeometryEstimate({...props, maximumIterations: 0})).not.toThrow();
  refusal(
    {...props, grid: {width: 1, height: 575}, tokenBudget: 3600},
    /rounded patch count.*4096/
  );
  refusal(
    {...props, model: {...SYNTHETIC_GEOMETRY_MODEL, headCount: 3}},
    /headCount must divide model\.embeddingWidth/
  );
  refusal({...props, model: {...SYNTHETIC_GEOMETRY_MODEL, blockCount: 1}}, /blockCount.*48/);
  refusal(
    {...props, model: {...SYNTHETIC_GEOMETRY_MODEL, featureBlocks: [0, 0]}},
    /featureBlocks\[1\]/
  );
  refusal(
    {...props, model: {...SYNTHETIC_GEOMETRY_MODEL, decoderWidths: [6, 5, 4, 3, 0]}},
    /decoderWidths\[4\].*1024/
  );
  const [red, green, blue] = props.image;
  refusal(
    {...props, image: [red, green] as unknown as typeof props.image},
    /image must supply three RGB/
  );
  refusal(
    {...props, image: [{...red, format: 'uint32'} as unknown as typeof red, green, blue]},
    /image\[0\].*float32 buffer/
  );
  refusal({...props, image: [{...red, scale: 2}, green, blue]}, /image\[0\].*scale 1/);
  refusal(
    {...props, image: [{...red, noDataValue: 0}, green, blue]},
    /image\[0\].*no-data through validity/
  );
  refusal(
    {...props, image: [{...red, validity: props.output.status.complete}, green, blue]},
    new RegExp(`image\\[0\\]\\.validity.*${pixels} rows`)
  );
  refusal(
    {
      ...props,
      output: {
        ...props.output,
        fieldOfView: props.output.depth as unknown as GraphDataView<'float32x2'>
      }
    },
    /output\.fieldOfView.*float32x2/
  );
  refusal(
    {...props, output: {...props.output, normals: props.output.pointMap}},
    /(?:pointMap.*normals|normals.*pointMap).*aligned binding/
  );
  refusal(
    {...props, output: {...props.output, depth: red.storage.values}},
    /depth conflicts with red/
  );
  refusal(
    {
      ...props,
      output: {...props.output, status: {...props.output.status, complete: undefined as never}}
    },
    /output\.status\.complete must be supplied/
  );
  refusal(
    {
      ...props,
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          unknownField: props.output.status.complete
        } as typeof props.output.status
      }
    },
    /output\.status\.unknownField must be one of/
  );
  expect(getAuditResourceCounts({device, graph})).toEqual(before);

  const shortDepth = view('float32', 1);
  refusal({...props, output: {...props.output, depth: shortDepth}}, /output\.depth.*rows/);
});

it('names required topology fields and the remaining encoder and decoder bounds', () => {
  const {props} = fixture();
  const model = SYNTHETIC_GEOMETRY_MODEL;
  refusal({...props, grid: undefined as never}, /grid must supply width and height/);
  refusal({...props, output: undefined as never}, /output must supply pointMap/);
  refusal({...props, weights: undefined as never}, /weights.buffers must supply an array/);
  refusal(
    {...props, output: {...props.output, status: undefined as never}},
    /output.status must supply complete/
  );
  refusal(
    {...props, weights: {...props.weights, layout: undefined as never}},
    /weights.layout must supply bufferLengths and tensors/
  );
  refusal(
    {...props, model: null as never},
    /model must supply encoder, decoder and scale dimensions/
  );
  refusal({...props, model: {...model, embeddingWidth: 2049}}, /embeddingWidth.*2048/);
  refusal({...props, model: {...model, headCount: 9}}, /headCount.*8/);
  refusal({...props, model: {...model, feedForwardWidth: 0}}, /feedForwardWidth.*8192/);
  refusal({...props, model: {...model, positionGridSize: 129}}, /positionGridSize.*128/);
  refusal({...props, model: {...model, scaleHiddenWidth: 2049}}, /scaleHiddenWidth.*2048/);
  refusal(
    {...props, model: {...model, featureBlocks: [0] as never}},
    /featureBlocks must contain two/
  );
  refusal({...props, model: {...model, featureBlocks: [-1, 1]}}, /featureBlocks\[0\]/);
  refusal(
    {...props, model: {...model, decoderWidths: [4] as never}},
    /decoderWidths must contain five/
  );
});

it('rejects malformed, out-of-bounds, overlapping and unaligned tensor ranges', () => {
  const {props, graph, view, layout} = fixture();
  const key = 'encoder.backbone.patch_embed.proj.weight';
  const tensor = layout.tensors[key];
  const withLayout = (replacement: ImageGeometryWeightLayout) => ({
    ...props,
    weights: {...props.weights, layout: replacement}
  });
  const withTensor = (replacement: typeof tensor) =>
    withLayout({
      ...layout,
      tensors: {...layout.tensors, [key]: replacement}
    });
  refusal({...props, weights: {...props.weights, buffers: []}}, /weights\.buffers.*rows/);
  refusal(withLayout({...layout, bufferLengths: []}), /bufferLengths must contain at least one/);
  refusal(
    withLayout({...layout, bufferLengths: [0, ...layout.bufferLengths.slice(1)]}),
    /bufferLengths\[0\]/
  );
  refusal(
    withLayout({...layout, bufferLengths: [...layout.bufferLengths, 1]}),
    /must describe a used shard/
  );
  refusal(withLayout({...layout, tensors: {}}), /tensors must contain exactly/);
  const {[key]: removed, ...remaining} = layout.tensors;
  refusal(
    withLayout({...layout, tensors: {...remaining, missing: removed}}),
    /proj\.weight must be supplied/
  );
  refusal(withTensor({...tensor, shape: [8, 588]}), /proj\.weight\.shape must equal.*588, 8/);
  refusal(withTensor({...tensor, buffer: layout.bufferLengths.length}), /proj\.weight\.buffer/);
  refusal(
    withTensor({...tensor, offset: layout.bufferLengths[tensor.buffer]}),
    /proj\.weight\.offset/
  );
  refusal(
    withTensor({...tensor, offset: tensor.offset + 1}),
    /proj\.weight\.offset must start at a 256-byte boundary/
  );
  const overlapKey = 'encoder.backbone.patch_embed.proj.bias';
  const overlap = layout.tensors[overlapKey];
  refusal(
    withLayout({
      ...layout,
      tensors: {
        ...layout.tensors,
        [overlapKey]: {...overlap, buffer: tensor.buffer, offset: tensor.offset}
      }
    }),
    /offset must follow the previous tensor range/
  );
  const [first, ...rest] = props.weights.buffers;
  const otherShard = graph.createDataView(
    view('float32', Math.max(first.length, rest[0].length)).buffer,
    {
      format: 'float32',
      length: first.length
    }
  );
  const overlappingShard = graph.createDataView(otherShard.buffer, {
    format: 'float32',
    length: rest[0].length
  });
  refusal(
    {...props, weights: {layout, buffers: [otherShard, overlappingShard, ...rest.slice(1)]}},
    /weights.buffers\[0\].*weights.buffers\[1\].*aligned binding.*must not overlap/
  );
  const short = view('float32', first.length - 1);
  refusal({...props, weights: {layout, buffers: [short, ...rest]}}, /weights\.buffers\[0\].*rows/);
  const shifted = graph.createDataView(view('float32', first.length + 1).buffer, {
    format: 'float32',
    byteOffset: 4,
    length: first.length
  });
  refusal(
    {...props, weights: {layout, buffers: [shifted, ...rest]}},
    /weights\.buffers\[0\]\.byteOffset must be 256-byte aligned/
  );
});

it('preflights storage binding, workgroup, dispatch and activation limits before declaring work', () => {
  const {props, device, graph, pixels} = fixture();
  const limits = {...device.limits};
  const setLimit = (overrides: Partial<typeof limits>) =>
    Object.defineProperty(device, 'limits', {configurable: true, value: {...limits, ...overrides}});
  const before = getAuditResourceCounts({device, graph});
  setLimit({maxStorageBufferBindingSize: pixels * 4 - 4});
  refusal(props, /red needs 3268 bytes in one binding \(limit 3264\)/);
  setLimit({maxBufferSize: 512});
  refusal(props, /red buffer bytes must be at most 512/);
  setLimit({
    maxComputeInvocationsPerWorkgroup: 64,
    maxComputeWorkgroupSizeX: 64,
    maxComputeWorkgroupSizeY: 1,
    maxComputeWorkgroupStorageSize: 4096
  });
  expect(() => new GPUImageGeometryEstimate(props)).not.toThrow();
  setLimit({maxComputeInvocationsPerWorkgroup: 63});
  refusal(props, /kernel workgroup invocations must be at most 63/);
  setLimit({maxComputeWorkgroupSizeX: 32});
  refusal(props, /kernel workgroup size X must be at most 32/);
  setLimit({maxComputeWorkgroupStorageSize: 4095});
  refusal(props, /matrix and convolution workgroup bytes must be at most 4095/);
  setLimit({maxComputeWorkgroupsPerDimension: 1});
  refusal(props, /dispatch workgroups must be at most 1/);
  setLimit({maxStorageBuffersPerShaderStage: 7});
  refusal(props, /rgb storage bindings must be at most 7/);
  setLimit({maxBufferSize: 30_000});
  refusal(props, /(?:peak logical )?activation bytes must be at most 30000/);
  expect(getAuditResourceCounts({device, graph})).toEqual(before);
});

it('omits all normal decoder work and scratch storage without a normals destination', () => {
  const {props, graph} = fixture();
  const output = {...props.output};
  delete output.normals;
  const withoutNormals = {...props, output};
  const fullPlan = resolveImageGeometryProps(props);
  const plan = resolveImageGeometryProps(withoutNormals);
  const keep = ({name}: {name: string}) => !/normal_head|publish-normals|^availability$/.test(name);
  expect(plan.steps.map(step => step.name)).toEqual(
    fullPlan.steps.filter(keep).map(step => step.name)
  );
  expect(plan.activations.map(activation => activation.name)).toEqual(
    fullPlan.activations.filter(keep).map(activation => activation.name)
  );
  const contributor = new GPUImageGeometryEstimate(withoutNormals);
  expect(contributor.weightByteLength).toBe(fullPlan.weightByteLength);
  expect(contributor.getCommandNodes(graph)).toHaveLength(plan.steps.length);
  const publication = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).find(
    ({id}) => id.endsWith('-publish-points')
  );
  if (!publication) throw new Error('Missing point publication kernel');
  expect(publication.source).not.toContain('normalLogits');
  expect(publication.source).toContain('atomicOr(&flags');
  expect(auditWGSLModule(publication.source, publication.constants)).toEqual([]);
});

it('keeps the default pipeline and uses transformed and composed filters only in optimized mode', () => {
  const {props, graph} = fixture(true);
  const output = {...props.output};
  delete output.normals;
  const input = {...props, output, tokenBudget: 300};
  const legacy = resolveImageGeometryProps(input);
  const reference = resolveImageGeometryProps({...input, executionMode: 'reference'});
  const optimizedProps = {...input, executionMode: 'optimized'} as const;
  const optimized = resolveImageGeometryProps(optimizedProps);
  expect(reference.steps).toEqual(legacy.steps);
  expect(reference.steps.map(step => step.name)).toContain('block-0-qkv-product');
  const names = optimized.steps.map(step => step.name);
  expect(names).toContain('block-0-qkv');
  expect(names).not.toContain('block-0-qkv-product');
  expect(names).toContain('neck-level-1-residual-0-winograd-product');
  expect(
    optimized.steps.find(({name}) => name === 'block-0-attention')?.kernel.declarations
  ).toContain('queryTile');
  expect(
    reference.steps.find(({name}) => name === 'block-0-attention')?.kernel.declarations
  ).not.toContain('queryTile');
  expect(names).toContain('points_head-level-4-project-compose');
  expect(names).toContain('mask_head-level-4-upsample-compose');
  expect(names).not.toContain('points_head-level-4-fuse');
  expect(names.some(name => name.includes('normal_head'))).toBe(false);
  expect(optimized.weightByteLength).toBe(reference.weightByteLength);

  const nodes = new GPUImageGeometryEstimate(optimizedProps).getCommandNodes(graph);
  expect(nodes).toHaveLength(names.length);
  for (const {id, source, constants} of getGPUCommandNodeKernelSources(nodes)) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('snapshots model, layout and ports and declares bounded kernels for all stages', () => {
  const {props, graph} = fixture();
  const {device: otherDevice, graph: foreignGraph} = fixture();
  const model = {...SYNTHETIC_GEOMETRY_MODEL};
  const mutable = {
    bufferLengths: [...props.weights.layout.bufferLengths],
    tensors: {...props.weights.layout.tensors}
  };
  const output = {...props.output, status: {...props.output.status}};
  const contributor = new GPUImageGeometryEstimate({
    ...props,
    output,
    model,
    weights: {...props.weights, layout: mutable}
  });
  mutable.bufferLengths[0] = 1;
  mutable.tensors['encoder.image_mean'] = {buffer: 99, offset: 0, shape: [3]};
  model.embeddingWidth = 11;
  output.pointMap = undefined as never;
  output.status.complete = undefined as never;
  expect(() => contributor.getCommandNodes(foreignGraph)).toThrow(
    /device must match the target graph/
  );
  expect(otherDevice).not.toBe(props.device);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  expect(() => graph.add(contributor)).not.toThrow();
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.length).toBeGreaterThan(40);
  const joined = sources.map(kernel => kernel.source).join('\n');
  expect(joined).toMatch(/workgroupUniformLoad\(&partial\[0\]\)/);
  expect(joined).toMatch(/const SAMPLE_AXIS = 64u/);
  expect(joined).toMatch(/column \* IMAGE_SIZE\.x \/ SAMPLE_AXIS/);
  expect(joined).toMatch(/cameraHasRank\(/);
  expect(joined).toMatch(/const REFINEMENT_ROUNDS = 28u/);
  expect(joined).toMatch(/0x33c00001u/);
  expect(joined).toMatch(/const TOKEN_CAPACITY = 3u/);
  expect(joined).toMatch(/sampleBicubic\(/);
  expect(joined).toMatch(/triangleWeight\(/);
  expect(joined).toMatch(/filters\[row \+ channelLane \+ 0u\]/);
  expect(joined).toMatch(/rightTile\[base \+ columnLane \+ 0u\]/);
  expect(joined).toMatch(/metricDepth/);
  for (const {source, constants, id} of sources) {
    expect(() => new WgslReflect(source), id).not.toThrow();
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('validates graph-name construction and one-row status shapes in the operation form', () => {
  const {device, props} = fixture();
  const output = {
    pointMap: 'xyz',
    depth: 'depth',
    validity: 'mask',
    normals: 'normals',
    fieldOfView: 'fov',
    cameraBoundary: 'cameraBoundary',
    status: {
      complete: 'complete',
      approximation: 'approximation',
      converged: 'converged',
      iterationLimitReached: 'limit',
      iterationCount: 'iterationCount'
    }
  };
  const operation = {
    id: 'moge-operation',
    device,
    grid: props.grid,
    model: SYNTHETIC_GEOMETRY_MODEL,
    tokenBudget: synthetic.tokenBudget,
    image: [{values: 'red'}, {values: 'green', validity: 'inputMask'}, {values: 'blue'}] as const,
    weights: {
      layout: props.weights.layout,
      buffers: props.weights.buffers.map((_, index) => `shard-${index}`)
    },
    output
  };
  expect(new GPUImageGeometryEstimateOperation(operation).id).toBe('moge-operation');
  for (const index of [0, 1, 2]) {
    const image = [...operation.image];
    delete image[index];
    expect(
      () =>
        new GPUImageGeometryEstimateOperation({
          ...operation,
          image: image as unknown as typeof operation.image
        })
    ).toThrow(new RegExp(`^moge-operation.*image\\[${index}\\] must supply a graph port`));
  }
  expect(
    () => new GPUImageGeometryEstimateOperation({...operation, output: {...output, depth: ''}})
  ).toThrow(/depth/);
  expect(
    () =>
      new GPUImageGeometryEstimateOperation({
        ...operation,
        image: [{values: 'red'}, {values: ''}, {values: 'blue'}]
      })
  ).toThrow(/image1|empty/);
  expect(() => getImageGeometryWeightLayout(IMAGE_GEOMETRY_SMALL_MODEL, 128)).toThrow(
    /maximumShardBytes.*256/
  );
  expect(() => getImageGeometryWeightLayout(IMAGE_GEOMETRY_SMALL_MODEL, 256)).toThrow(
    /weights\.layout\.tensors\..*byteLength.*256/
  );
});

it('refuses an imported non-storage buffer at construction', () => {
  const {props, graph, device, pixels} = fixture();
  const buffer = device.createBuffer({byteLength: pixels * 4, usage: Buffer.COPY_DST});
  const handle = graph.importBuffer(
    {id: 'not-storage', byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  const nonStorage = graph.createDataView(handle, {format: 'float32', length: pixels});
  refusal(
    {...props, image: [band(nonStorage), props.image[1], props.image[2]]},
    /red buffer usage must include Buffer\.STORAGE/
  );
});
