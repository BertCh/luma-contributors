// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it} from 'vitest';
import {BinaryOperator, ScalarData, WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPURasterMonocularDepth,
  GPURasterMonocularDepthOperation,
  MONOCULAR_DEPTH_SMALL_MODEL,
  getMonocularDepthWeightLayout,
  type GPURasterMonocularDepthProps
} from '../../../src/raster-analysis/monocular-depth';
import {
  getDepthLayerNormBody,
  getDepthTransposeConvolutionBody
} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import checkpoint from './fixtures/checkpoint-expected.json';
import synthetic from './fixtures/synthetic-expected.json';
import {band, decodeDepthFloats, SYNTHETIC_DEPTH_MODEL} from './monocular-depth-test-data';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(
  width = synthetic.width,
  height = synthetic.height,
  model = SYNTHETIC_DEPTH_MODEL,
  weightBufferBytes?: number
) {
  const context = createKernelAuditContext('monocular-depth');
  const {device, view} = context;
  devices.push(device);
  const pixels = width * height;
  const layout = getMonocularDepthWeightLayout(model, weightBufferBytes);
  const props = {
    id: 'depth-test',
    device,
    grid: {width, height},
    model,
    image: [0, 1, 2].map(() =>
      band(view('float32', pixels))
    ) as unknown as GPURasterMonocularDepthProps['image'],
    weights: {
      buffers: layout.bufferLengths.map(length => view('float32', length)),
      maximumBufferBytes: weightBufferBytes
    },
    output: {
      depth: view('float32', pixels),
      validity: view('uint32', pixels),
      status: {complete: view('uint32', 1)}
    }
  } satisfies GPURasterMonocularDepthProps;
  return {...context, props, layout};
}

function refusal(props: GPURasterMonocularDepthProps, text: RegExp) {
  expect(() => new GPURasterMonocularDepth(props)).toThrow(
    new RegExp(`^depth-test.*${text.source}`)
  );
}

function createKernelExecutor(body: string, bindingNames: string[]) {
  const declarations = bindingNames.map(
    (name, binding) => /* wgsl */ `
@group(0) @binding(${binding}) var<storage, ${name === 'destination' ? 'read_write' : 'read'}> ${name}: array<f32>;
const ${name}Offset: u32 = 0u;
`
  );
  const source = /* wgsl */ `
${declarations.join('\n')}
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) invocation: vec3u) {
  let index = invocation.x;
  ${body}
}
`;
  return new WgslExec(new WgslParser().parse(source));
}

it('checks the float64 oracle on hand-derived attention, transposed convolution, resize, norm and GELU', () => {
  const {attention, transpose, bilinear, normalized, gelu, stridePadding} = synthetic.handChecks;
  expect(attention).toEqual([4, 4]);
  expect(transpose).toEqual([5, 8, 11, 14]);
  expect(bilinear).toEqual([2, 4, 6]);
  expect(stridePadding).toEqual([8]);
  expect(normalized[0]).toBeCloseTo(1 / Math.sqrt(1.000001), 14);
  expect(normalized[1]).toBeCloseTo(-1 / Math.sqrt(1.000001), 14);
  expect(gelu[0]).toBeCloseTo(-0.15865525393145707, 14);
  expect(gelu[1]).toBe(0);
  expect(gelu[2]).toBeCloseTo(0.8413447460685429, 14);
  const depth = decodeDepthFloats(synthetic.depth);
  expect(Math.max(...depth) - Math.min(...depth)).toBeGreaterThan(0.4);
});

it('normalizes extreme rows under reciprocal flushing and reassociation of a half-scale subtraction', () => {
  const extreme = 1.5 * 2 ** 127;
  const maximum = Math.fround((2 - 2 ** -23) * 2 ** 127);
  const source = Float32Array.of(
    extreme,
    -extreme,
    1e-3,
    -1e-3,
    maximum,
    -maximum,
    maximum,
    maximum
  );
  const gain = Float32Array.of(1, 1);
  const shift = Float32Array.of(0, 0);
  const destination = new Float32Array(source.length);
  const executor = createKernelExecutor(getDepthLayerNormBody(2, 0), [
    'source',
    'gain',
    'shift',
    'destination'
  ]);
  // Model reciprocal flushing and extracting a common half scale from a float subtraction.
  const minimumNormal = 2 ** -126;
  const evaluateBinary = executor._evalBinaryOp.bind(executor);
  executor._evalBinaryOp = (node, context) => {
    const result = evaluateBinary(node, context);
    if (!(result instanceof ScalarData) || result.typeInfo.name !== 'f32') return result;
    if (node.operator === '/') {
      const numerator = executor.evalExpression(node.left, context);
      const denominator = executor.evalExpression(node.right, context);
      if (numerator instanceof ScalarData && denominator instanceof ScalarData) {
        const reciprocal = Math.fround(1 / denominator.value);
        result.value = Math.fround(
          numerator.value * (Math.abs(reciprocal) < minimumNormal ? 0 : reciprocal)
        );
      }
    }
    if (
      node.operator === '-' &&
      node.left instanceof BinaryOperator &&
      node.left.operator === '*'
    ) {
      const factor = executor.evalExpression(node.left.left, context);
      const unscaled = executor.evalExpression(node.left.right, context);
      const subtrahend = executor.evalExpression(node.right, context);
      if (
        factor instanceof ScalarData &&
        factor.value === 0.5 &&
        unscaled instanceof ScalarData &&
        subtrahend instanceof ScalarData
      ) {
        result.value = Math.fround(0.5 * Math.fround(unscaled.value - 2 * subtrahend.value));
      }
    }
    return result;
  };
  executor.dispatchWorkgroups('main', source.length / 2, {0: [source, gain, shift, destination]});
  expect(destination[0]).toBeCloseTo(1, 6);
  expect(destination[1]).toBeCloseTo(-1, 6);
  expect(destination[2]).toBeCloseTo(Math.SQRT1_2, 6);
  expect(destination[3]).toBeCloseTo(-Math.SQRT1_2, 6);
  expect([...destination.slice(4)]).toEqual([1, -1, 0, 0]);
});

it('preserves the transposed convolution bias after opposing products cancel', () => {
  const source = Float32Array.of(1, 1);
  const weights = new Float32Array(18);
  weights.fill(2 ** 25, 0, 8);
  weights.fill(-(2 ** 25), 8, 16);
  weights.set([1, -1], 16);
  const destination = new Float32Array(8);
  const executor = createKernelExecutor(getDepthTransposeConvolutionBody(1, 2, 2, 16), [
    'source',
    'weights',
    'destination'
  ]);
  executor.dispatchWorkgroups('main', destination.length, {0: [source, weights, destination]});
  expect([...destination]).toEqual([1, -1, 1, -1, 1, -1, 1, -1]);
});

it('packs the pinned Small checkpoint layout and reports measured logical buffer sizes', () => {
  const {props, layout, graph} = fixture(518, 518, MONOCULAR_DEPTH_SMALL_MODEL);
  expect(layout.parameterCount).toBe(24_785_089);
  expect(layout.bufferLengths).toEqual(checkpoint.bufferLengths);
  expect(Object.keys(layout.tensors)).toHaveLength(243);
  expect(layout.tensors['pretrained.patch_embed.proj.weight'].shape).toEqual([588, 384]);
  expect(layout.tensors['pretrained.blocks.11.attn.qkv.weight'].shape).toEqual([384, 1152]);
  expect(layout.tensors['depth_head.resize_layers.0.weight'].shape).toEqual([48, 48, 4, 4]);
  const contributor = new GPURasterMonocularDepth({...props, model: undefined});
  expect(contributor.weightByteLength).toBe(99_142_144);
  expect(contributor.peakActivationByteLength).toBe(68_690_948);
  expect(contributor.largestStorageBindingByteLength).toBe(34_345_472);
  expect(contributor.estimatedCommandNodeCount).toBe(207);
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
});

it('validates the input size, model topology and command budget at construction', () => {
  const {props} = fixture();
  refusal({...props, device: undefined as never}, /device must support WebGPU/);
  refusal({...props, maximumInputSize: 517}, /maximumInputSize must be a multiple of 14/);
  refusal({...props, maximumInputSize: 0}, /maximumInputSize.*14/);
  refusal({...props, grid: undefined as never}, /grid must supply width and height/);
  refusal({...props, grid: {...props.grid, height: 0}}, /grid.height.*\[1, 518\]/);
  refusal({...props, grid: {...props.grid, width: 519}}, /grid.width.*\[1, 518\]/);
  refusal({...props, model: {...props.model, blockCount: 0}}, /model.blockCount.*\[1,/);
  refusal(
    {...props, model: {...props.model, blockCount: 4000}},
    /estimated command node count.*32768/
  );
  refusal(
    {...props, model: {...props.model, embeddingWidth: 63}},
    /model.embeddingWidth must be divisible/
  );
  refusal({...props, model: {...props.model, headCount: 0}}, /model.headCount.*\[1, 64\]/);
  refusal({...props, model: {...props.model, positionGridSize: 0}}, /model.positionGridSize.*\[1,/);
  refusal(
    {...props, model: {...props.model, fusionChannels: 3}},
    /model.fusionChannels must be even/
  );
  refusal({...props, model: {...props.model, headChannels: 0}}, /model.headChannels.*\[1,/);
  refusal(
    {...props, model: {...props.model, reassemblyChannels: [1] as never}},
    /model.reassemblyChannels must have four/
  );
  refusal(
    {...props, model: {...props.model, reassemblyChannels: [1, 1, 0, 1]}},
    /model.reassemblyChannels\[2\].*\[1,/
  );
});

it('refuses malformed band, weight and output views and aliases at construction', () => {
  const {props, graph, view, buffer, layout} = fixture();
  const [red, green, blue] = props.image;
  const {output} = props;
  const pixels = props.grid.width * props.grid.height;
  const wrongFormat = view('uint32', pixels) as unknown as GraphDataView<'float32'>;
  refusal({...props, image: [red] as never}, /image must have three/);
  refusal(
    {...props, image: [red, green, undefined as never]},
    /image\[2\] must be a float32 buffer band/
  );
  refusal(
    {...props, image: [{...red, format: 'uint32'} as never, green, blue]},
    /image\[0\] must be a float32 buffer band/
  );
  refusal(
    {...props, image: [{...red, noDataValue: -99}, green, blue]},
    /image\[0\].noDataValue must be undefined/
  );
  refusal(
    {...props, image: [{...red, offset: 2}, green, blue]},
    /image\[0\].scale and offset must be identity/
  );
  refusal(
    {...props, image: [band(wrongFormat), green, blue]},
    /image\[0\].storage.values must be packed.*float32/
  );
  refusal(
    {...props, image: [band(red.storage.values, view('uint32', 1)), green, blue]},
    /image\[0\].validity must have 1014 rows/
  );
  refusal({...props, weights: {} as never}, /weights.buffers must be an array/);
  refusal(
    {...props, weights: {...props.weights, maximumBufferBytes: 0}},
    /weights.maximumBufferBytes.*\[4,/
  );
  refusal(
    {...props, weights: {...props.weights, maximumBufferBytes: 4}},
    /weights.*group bytes must be at most 4/
  );
  refusal({...props, weights: {buffers: []}}, /weights.buffers must have 1 rows/);
  refusal(
    {...props, weights: {buffers: [view('float32', 1)]}},
    /weights.buffers\[0\] must have \d+ rows/
  );
  const unaligned = graph.createDataView(buffer(layout.bufferLengths[0] * 4 + 4), {
    format: 'float32',
    length: layout.bufferLengths[0],
    byteOffset: 4
  });
  refusal(
    {...props, weights: {buffers: [unaligned]}},
    /weights.buffers\[0\].byteOffset must be 256-byte aligned/
  );
  refusal({...props, output: undefined as never}, /output must supply depth and status.complete/);
  refusal(
    {...props, output: {...output, status: {} as never}},
    /output.status must supply complete/
  );
  refusal(
    {
      ...props,
      output: {...output, status: {...output.status, overflow: output.status.complete} as never}
    },
    /output.status.overflow must be complete/
  );
  refusal(
    {...props, output: {...output, depth: wrongFormat}},
    /output.depth must be packed.*float32/
  );
  refusal(
    {...props, output: {...output, depth: red.storage.values}},
    /output.depth conflicts with red/
  );
  refusal(
    {...props, output: {...output, status: {complete: view('uint32', 2)}}},
    /output.status.complete must have 1 rows/
  );
  const overlapping = graph.createDataView(output.validity.buffer, {format: 'uint32', length: 1});
  refusal(
    {...props, output: {...output, status: {complete: overlapping}}},
    /output.validity.*output.status.complete.*must not overlap|output.status.complete.*output.validity.*must not overlap/
  );
});

it('checks individual storage, workgroup storage and binding count before declaring resources', () => {
  const {props, graph, device} = fixture(518, 518, MONOCULAR_DEPTH_SMALL_MODEL);
  const before = getAuditResourceCounts({graph, device});
  const limits = device.limits;
  const preflight = (name: keyof typeof limits, limit: number, message: RegExp) => {
    const current = Reflect.get(limits, name);
    Object.defineProperty(limits, name, {value: limit, configurable: true});
    try {
      refusal(props, message);
      expect(getAuditResourceCounts({graph, device})).toEqual(before);
    } finally {
      Object.defineProperty(limits, name, {value: current, configurable: true});
    }
  };
  preflight('maxBufferSize', 32_000_000, /weights.buffers\[0\] buffer byteLength.*32000000/);
  preflight(
    'maxStorageBufferBindingSize',
    2_000_000,
    /rgb activation needs 3219888 bytes.*2000000/
  );
  preflight('maxComputeWorkgroupStorageSize', 5000, /attention workgroup storage bytes.*5000/);
  preflight('maxComputeWorkgroupStorageSize', 1000, /tiled matrix workgroup storage bytes.*1000/);
  preflight('maxComputeInvocationsPerWorkgroup', 128, /tiled matrix workgroup invocations.*128/);
  preflight('maxComputeWorkgroupSizeX', 32, /kernel workgroup size X.*32/);
  preflight('maxComputeWorkgroupSizeY', 8, /tiled matrix workgroup size Y.*8/);
  preflight('maxComputeWorkgroupsPerDimension', 1, /rgb dispatch workgroups.*at most 1/);
  preflight('maxStorageBuffersPerShaderStage', 3, /rgb storage bindings.*3/);
  preflight('maxBufferSize', 34_345_468, /activation bytes.*34345468/);
});

it('reports a peak above the per-buffer limit when each activation fits', () => {
  const {props, graph, device} = fixture(1036, 1036, MONOCULAR_DEPTH_SMALL_MODEL);
  const maximumBufferBytes = 256 * 1024 ** 2;
  Object.defineProperties(device.limits, {
    maxBufferSize: {value: maximumBufferBytes},
    maxStorageBufferBindingSize: {value: maximumBufferBytes},
    maxComputeWorkgroupStorageSize: {value: 32 * 1024}
  });
  const before = getAuditResourceCounts({graph, device});
  const contributor = new GPURasterMonocularDepth({...props, maximumInputSize: 1036});
  expect(contributor.largestStorageBindingByteLength).toBe(137_381_888);
  expect(contributor.peakActivationByteLength).toBe(274_763_780);
  expect(contributor.peakActivationByteLength).toBeGreaterThan(maximumBufferBytes);
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it('rounds each attention workgroup array to 16 bytes for a 4097-token grid', () => {
  const {props, graph, device} = fixture(896, 896);
  const before = getAuditResourceCounts({graph, device});
  const largeRaster = {...props, maximumInputSize: 896};
  Object.defineProperty(device.limits, 'maxComputeWorkgroupStorageSize', {
    value: 16_911,
    configurable: true
  });
  refusal(largeRaster, /attention workgroup storage bytes must be at most 16911/);
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
  Object.defineProperty(device.limits, 'maxComputeWorkgroupStorageSize', {value: 16_912});
  expect(() => new GPURasterMonocularDepth(largeRaster)).not.toThrow();
});

it('preflights the largest planned binding before graph allocation and binds only slices of each shard', () => {
  const {props, graph, device} = fixture();
  const contributor = new GPURasterMonocularDepth(props);
  const largestBinding = contributor.largestStorageBindingByteLength;
  expect(props.weights.buffers[0].buffer.byteLength).toBeGreaterThan(largestBinding);
  const before = getAuditResourceCounts({graph, device});
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {
    value: largestBinding - 4,
    configurable: true
  });
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    new RegExp(`^depth-test.*largest planned storage binding needs ${largestBinding} bytes`)
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);

  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: largestBinding});
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
});

it('snapshots caller topology, declares each stage once and emits parseable native WGSL', () => {
  const {props, graph} = fixture(synthetic.width, synthetic.height, SYNTHETIC_DEPTH_MODEL, 180_000);
  expect(props.weights.buffers.length).toBeGreaterThan(1);
  const contributor = new GPURasterMonocularDepth(props);
  props.grid.width = 1;
  props.weights.buffers.length = 0;
  props.output.status.complete = props.output.validity;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => /block-\d+-attention$/.test(node.id))).toHaveLength(2);
  expect(nodes.filter(node => /reassemble-\d+$/.test(node.id))).toHaveLength(4);
  expect(nodes.filter(node => /fusion-\d+$/.test(node.id))).toHaveLength(4);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  for (const source of new Set(kernels.map(kernel => kernel.source))) {
    expect(source).not.toContain('${');
    expect(() => new WgslReflect(source)).not.toThrow();
  }
  for (const {id, source, constants} of kernels) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  expect(kernels.find(kernel => kernel.id.endsWith('-block-0-attention'))?.source).toContain(
    'workgroupBarrier()'
  );
  expect(kernels.find(kernel => kernel.id.endsWith('-tokens'))?.source).toContain('sampleBicubic');
  expect(kernels.find(kernel => kernel.id.endsWith('-block-0-norm1'))?.source).toContain('1e-6');
  for (const node of nodes) graph.add(node);
  expect(getAuditResourceCounts({graph, device: props.device}).nodes).toBe(
    contributor.estimatedCommandNodeCount
  );
});

it('checks named operation ports before graph lowering', () => {
  const {device, props} = fixture();
  const operation = {
    id: props.id,
    device,
    grid: props.grid,
    model: props.model,
    image: [{values: 'red'}, {values: 'green'}, {values: 'blue'}],
    weights: {buffers: ['weights']},
    output: {depth: 'depth', status: {complete: 'complete'}}
  } as const;
  expect(() => new GPURasterMonocularDepthOperation(operation)).not.toThrow();
  expect(
    () =>
      new GPURasterMonocularDepthOperation({
        ...operation,
        output: {...operation.output, depth: 'red'}
      })
  ).toThrow(/^depth-test.*outputs.depth.*no other port uses/);
});

it('captures getter-backed weight shards and completion ports once in both forms', () => {
  const {props, graph, view} = fixture();
  const wrongLength = view('uint32', 2);
  let shardReads = 0;
  let completionReads = 0;
  const contributor = new GPURasterMonocularDepth({
    ...props,
    weights: {
      get buffers() {
        return ++shardReads === 1 ? props.weights.buffers : (undefined as never);
      }
    },
    output: {
      ...props.output,
      status: {
        get complete() {
          return ++completionReads === 1 ? props.output.status.complete : wrongLength;
        }
      }
    }
  });
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  expect([shardReads, completionReads]).toEqual([1, 1]);

  shardReads = 0;
  completionReads = 0;
  const operation = new GPURasterMonocularDepthOperation({
    device: props.device,
    grid: props.grid,
    model: props.model,
    image: [{values: 'red'}, {values: 'green'}, {values: 'blue'}],
    weights: {
      get buffers() {
        return ++shardReads === 1 ? ['weights'] : (undefined as never);
      }
    },
    output: {
      depth: 'depth',
      status: {
        get complete() {
          return ++completionReads === 1 ? 'complete' : 'depth';
        }
      }
    }
  });
  expect(operation.inputs['weights0']).toBe('weights');
  expect(operation.outputs['complete'].value).toBe('complete');
  expect([shardReads, completionReads]).toEqual([1, 1]);
});
