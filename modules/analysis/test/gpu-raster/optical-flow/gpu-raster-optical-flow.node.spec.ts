// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {Buffer} from '@luma.gl/core';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPURasterOpticalFlow,
  GPURasterOpticalFlowOperation,
  getRaftSmallWeightLayout,
  type GPURasterOpticalFlowProps
} from '../../../src/raster-analysis/optical-flow';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import checkpoint from './fixtures/checkpoint-expected.json';
import expected from './fixtures/synthetic-expected.json';
import {band, translatedImage} from './raft-small-test-data';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(width = 72, height = 64, maximumIterations: number | undefined = 3) {
  const context = createKernelAuditContext('raft');
  const {device, view} = context;
  devices.push(device);
  const pixelCount = width * height;
  const layout = getRaftSmallWeightLayout();
  const props = {
    id: 'raft-node',
    grid: {width, height},
    first: [band(view('float32', pixelCount))],
    second: [band(view('float32', pixelCount))],
    normalization: 'zero-to-one',
    weights: {values: view('float32', layout.elementCount), layout},
    maximumIterations,
    output: {
      flow: {u: view('float32', pixelCount), v: view('float32', pixelCount)},
      validity: view('uint32', pixelCount),
      status: {
        complete: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  } satisfies GPURasterOpticalFlowProps;
  return {...context, props};
}

function expectHandChecks(values: typeof expected.handChecks): void {
  const {resetBeforeCandidate, ...checks} = values;
  expect(checks).toEqual({
    convolution: [7, 7, 7, 7],
    firstPairRow: [2, 4, 6, 8],
    firstPooled: 5,
    zeroPaddedFirstLookup: 0.5,
    centerUpsample: 20,
    instanceNormalization: [-1, 1]
  });
  expect(resetBeforeCandidate).toBeCloseTo(0.5 + 0.5 * Math.tanh(0.5), 14);
}

it('checks the committed oracle values against hand-derived results', () => {
  expectHandChecks(expected.handChecks);
});

it('checks fresh NumPy oracle output without a checkpoint', context => {
  const interpreter = process.env['LUMA_RAFT_NUMPY_PYTHON'];
  const script = fileURLToPath(new URL('./raft-small-reference.py', import.meta.url));
  const {error, status, stderr, stdout} = spawnSync(
    interpreter ?? 'python3',
    ['-I', script, '--hand-checks'],
    {encoding: 'utf8', timeout: 10_000}
  );
  const missingInterpreter = error && 'code' in error && error.code === 'ENOENT';
  if (!interpreter && (missingInterpreter || stderr?.includes("No module named 'numpy'"))) {
    context.skip('NumPy is unavailable. Set LUMA_RAFT_NUMPY_PYTHON to a Python with NumPy.');
    return;
  }
  if (error) throw error;
  expect(status, stderr).toBe(0);
  expectHandChecks(JSON.parse(stdout));
});

it('generates both checkpoint frames in their declared normalized range', () => {
  const {width, height, translation} = checkpoint;
  const first = translatedImage(width, height, 0, 0);
  const second = translatedImage(width, height, translation[0], translation[1]);
  for (const channel of [...first, ...second]) {
    expect(channel.length).toBe(width * height);
    expect(channel.every(value => Number.isFinite(value) && value >= -1 && value <= 1)).toBe(true);
  }
  expect(first[0][55]).toBe(Math.fround((2 * 1059) / 1147 - 1));
});

it('exposes the torchvision RAFT Small convolution tensor names, shapes and parameter count', () => {
  const {elementCount, tensors} = getRaftSmallWeightLayout();
  expect(elementCount).toBe(990_162);
  expect(Object.keys(tensors)).toHaveLength(106);
  expect(tensors['feature_encoder.convnormrelu.0.weight'].shape).toEqual([32, 3, 7, 7]);
  expect(tensors['context_encoder.conv.weight'].shape).toEqual([160, 96, 1, 1]);
  expect(tensors['update_block.motion_encoder.convcorr1.0.weight'].shape).toEqual([96, 196, 1, 1]);
  expect(tensors['update_block.recurrent_block.convgru1.convq.weight'].shape).toEqual([
    96, 242, 3, 3
  ]);
  expect(tensors['update_block.flow_head.conv2.weight'].shape).toEqual([2, 128, 3, 3]);
});

it.each([
  [{width: 56, height: 64}, /grid.width.*64.*512/],
  [{width: 64, height: 520}, /grid.height.*64.*512/],
  [{width: 65, height: 64}, /grid.width must be a multiple of 8/],
  [{width: 512, height: 512}, /grid pixel count.*65536/]
] as const)('refuses unsupported raster dimensions %j', (grid, message) => {
  const {props} = fixture();
  expect(() => new GPURasterOpticalFlow({...props, grid})).toThrow(
    new RegExp(`^raft-node.*${message.source}`)
  );
});

it.each([0, 25, 1.5])('refuses invalid iteration count %s', maximumIterations => {
  const {props} = fixture();
  expect(() => new GPURasterOpticalFlow({...props, maximumIterations})).toThrow(
    /^raft-node.*maximumIterations.*1.*24/
  );
});

it('refuses invalid normalization and band data, format, dimensions and calibration', () => {
  const {props, view} = fixture();
  const refusal = (override: Partial<GPURasterOpticalFlowProps>, message: RegExp) =>
    expect(() => new GPURasterOpticalFlow({...props, ...override})).toThrow(message);
  refusal(
    {normalization: 'arbitrary' as 'zero-to-one'},
    /^raft-node.*normalization.*zero-to-one.*minus-one-to-one/
  );
  refusal(
    {first: [] as unknown as GPURasterOpticalFlowProps['first']},
    /^raft-node.*first must have one or three bands/
  );
  refusal(
    {first: [{...props.first[0], format: 'uint32' as 'float32'}]},
    /^raft-node.*first\[0\] must be a float32 buffer band/
  );
  refusal(
    {first: [{...props.first[0], noDataValue: -9999}]},
    /^raft-node.*first\[0\].noDataValue.*validity view/
  );
  refusal(
    {first: [{...props.first[0], scale: 2}]},
    /^raft-node.*first\[0\].scale and offset must be identity/
  );
  refusal(
    {first: [band(view('float32', 1))]},
    /^raft-node.*first\[0\].storage.values must have 4608 rows/
  );
  const badFloat = view('uint32', 4608) as unknown as GraphDataView<'float32'>;
  refusal({first: [band(badFloat)]}, /^raft-node.*first\[0\].storage.values.*packed.*float32/);
  refusal(
    {first: [band(props.first[0].storage.values, view('uint32', 1))]},
    /^raft-node.*first\[0\].validity must have 4608 rows/
  );
});

it('refuses incorrect parameter counts, tensor names, shapes, overlaps and view sizes', () => {
  const {props, view} = fixture();
  const {weights} = props;
  const {layout} = weights;
  const tensors = {...layout.tensors};
  const key = 'feature_encoder.convnormrelu.0.weight';
  const weightsWith = (change: Partial<typeof layout>) => ({
    weights: {...weights, layout: {...layout, ...change}}
  });
  const refusal = (override: Partial<GPURasterOpticalFlowProps>, message: RegExp) =>
    expect(() => new GPURasterOpticalFlow({...props, ...override})).toThrow(message);
  refusal(
    weightsWith({elementCount: 1}),
    /^raft-node.*weights.layout.elementCount must equal 990162/
  );
  refusal(
    weightsWith({tensors: {}}),
    /^raft-node.*weights.layout.tensors must contain exactly 106/
  );
  const {[key]: firstKernel, ...remaining} = tensors;
  refusal(
    weightsWith({tensors: {...remaining, unexpected: firstKernel}}),
    /^raft-node.*feature_encoder.convnormrelu.0.weight\] must exist/
  );
  refusal(
    weightsWith({tensors: {...tensors, [key]: {...firstKernel, shape: [32, 147]}}}),
    /^raft-node.*convnormrelu.0.weight\].shape must be \[32, 3, 7, 7\]/
  );
  refusal(
    weightsWith({tensors: {...tensors, [key]: {...firstKernel, offset: -1}}}),
    /^raft-node.*convnormrelu.0.weight\].offset.*0/
  );
  const biasKey = 'feature_encoder.convnormrelu.0.bias';
  refusal(
    weightsWith({tensors: {...tensors, [biasKey]: {...tensors[biasKey], offset: 1}}}),
    /^raft-node.*convnormrelu.0.bias\].offset must equal 4704/
  );
  refusal(
    {weights: {...weights, values: view('float32', 1)}},
    /^raft-node.*weights.values must have 990162 rows/
  );
});

it('refuses invalid output lengths, unsupported status and writable buffer aliasing', () => {
  const {props, view} = fixture();
  const {output} = props;
  const refusal = (override: Partial<GPURasterOpticalFlowProps['output']>, message: RegExp) =>
    expect(() => new GPURasterOpticalFlow({...props, output: {...output, ...override}})).toThrow(
      message
    );
  refusal(
    {flow: {u: view('float32', 1), v: output.flow.v}},
    /^raft-node.*output.flow.u must have 4608 rows/
  );
  refusal({perIteration: output.flow}, /^raft-node.*output.perIteration.u must have 13824 rows/);
  refusal({validity: view('uint32', 1)}, /^raft-node.*output.validity must have 4608 rows/);
  refusal(
    {status: {complete: view('uint32', 2)}},
    /^raft-node.*output.status.complete must have 1 rows/
  );
  refusal(
    {
      status: {
        ...output.status,
        extra: view('uint32', 1)
      } as typeof output.status
    },
    /^raft-node.*output.status.extra/
  );
  refusal({flow: {u: output.flow.u, v: output.flow.u}}, /^raft-node.*output.flow.u.*output.flow.v/);
  refusal(
    {flow: {u: props.first[0].storage.values, v: output.flow.v}},
    /^raft-node.*output.flow.u conflicts with first\[0\].storage.values/
  );
});

it('preflights correlation storage before allocating scratch', () => {
  const {graph, device, props} = fixture(256, 256, 1);
  const contributor = new GPURasterOpticalFlow(props);
  const before = getAuditResourceCounts({graph, device});
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 4_000_000});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^raft-node.*level-zero correlation volume needs 4194304 bytes in one binding \(limit 4000000\)/
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it('refuses a correctly packed output over a COPY_DST-only buffer at construction', () => {
  const {graph, device, props} = fixture();
  const length = props.grid.width * props.grid.height;
  const buffer = graph.createTransientBuffer({
    id: 'copy-only-flow',
    byteLength: length * Float32Array.BYTES_PER_ELEMENT,
    usage: Buffer.COPY_DST
  });
  const horizontal = graph.createDataView(buffer, {format: 'float32', length});
  const before = getAuditResourceCounts({graph, device});
  expect(
    () =>
      new GPURasterOpticalFlow({
        ...props,
        output: {...props.output, flow: {...props.output.flow, u: horizontal}}
      })
  ).toThrow(/^raft-node output.flow.u buffer usage must include Buffer.STORAGE/);
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it.each([
  ['maxComputeWorkgroupSizeX', 128, 256],
  ['maxComputeWorkgroupSizeY', 8, 16],
  ['maxComputeWorkgroupSizeZ', 0, 1],
  ['maxComputeInvocationsPerWorkgroup', 128, 256],
  ['maxComputeWorkgroupStorageSize', 1024, 2048]
] as const)('preflights device.%s before declaring scratch', (limit, available, required) => {
  const {graph, device, props} = fixture();
  const contributor = new GPURasterOpticalFlow(props);
  const before = getAuditResourceCounts({graph, device});
  Object.defineProperty(device.limits, limit, {value: available});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    new RegExp(`^raft-node device.${limit} must be at least ${required}; received ${available}`)
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it('preflights the WebGPU backend before declaring scratch', () => {
  const {graph, device, props} = fixture();
  const contributor = new GPURasterOpticalFlow(props);
  const before = getAuditResourceCounts({graph, device});
  Object.defineProperty(device, 'type', {value: 'webgl'});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^raft-node device must support WebGPU compute/
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it('snapshots caller shape and layout, bounds command count, and declares parseable native kernels', () => {
  const {graph, props, view} = fixture();
  const output = {
    ...props.output,
    perIteration: {u: view('float32', 3 * 72 * 64), v: view('float32', 3 * 72 * 64)}
  };
  const contributor = new GPURasterOpticalFlow({...props, output});
  props.grid.width = 512;
  const key = 'feature_encoder.convnormrelu.0.weight';
  props.weights.layout.tensors[key].offset = 500;
  output.flow.u = output.flow.v;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.length).toBeGreaterThanOrEqual(contributor.estimatedCommandNodeCount - 2);
  expect(nodes.some(node => node.id.includes('correlation-matmul'))).toBe(true);
  expect(nodes.find(node => node.id.includes('correlation-transpose'))).toMatchObject({
    workload: {operation: 'GPUTranspose'}
  });
  expect(nodes.some(node => node.id.endsWith('correlation-scale'))).toBe(true);
  expect(nodes.filter(node => node.id.includes('advance-coordinates'))).toHaveLength(3);
  expect(nodes.filter(node => /refinement-\d+-publish$/.test(node.id))).toHaveLength(3);
  for (const node of nodes.filter(node => /refinement-\d+-(?!publish$)/.test(node.id))) {
    expect(node).toMatchObject({condition: {source: 'gpu', mode: 'indirect'}});
  }
  const sources = getGPUCommandNodeKernelSources(nodes);
  for (const source of new Set(sources.map(kernel => kernel.source))) {
    expect(source.includes('${')).toBe(false);
    expect(() => new WgslReflect(source)).not.toThrow();
  }
  expect(sources.some(kernel => kernel.source.includes('workgroupBarrier()'))).toBe(true);
  const projected = sources.find(kernel =>
    kernel.id.endsWith('block-2-shortcut-normalize')
  )?.source;
  expect(projected).toContain('= normalized;');
});

it('executes the emitted correlation pooling shader across odd-width query planes', () => {
  const {graph, props} = fixture(72, 64, 1);
  const nodes = new GPURasterOpticalFlow(props).getCommandNodes(graph);
  const pool = getGPUCommandNodeKernelSources(nodes).find(kernel =>
    kernel.id.endsWith('-correlation-pool-1')
  );
  if (!pool) throw new Error('missing first RAFT correlation pooling kernel');

  // Two 9x8 target planes. Pool to 4x4 per query, discarding the marked ninth column.
  const source = Float32Array.from({length: 144}, (_, index) => (index % 9 === 8 ? 1000 : index));
  const destination = new Float32Array(32).fill(-1);
  new WgslExec(new WgslParser().parse(pool.source)).dispatchWorkgroups(
    pool.entryPoint,
    [1, 1, 1],
    {0: {0: source, 1: destination, 2: new Uint32Array(4)}},
    {constants: {...pool.constants, INVOCATION_COUNT: destination.length}}
  );

  const firstPlane = [5, 7, 9, 11, 23, 25, 27, 29, 41, 43, 45, 47, 59, 61, 63, 65];
  expect(Array.from(destination)).toEqual([...firstPlane, ...firstPlane.map(value => value + 72)]);
});

it('averages a constant correlation plane whose unscaled sum overflows float32', () => {
  const {graph, props} = fixture(64, 64, 1);
  const nodes = new GPURasterOpticalFlow(props).getCommandNodes(graph);
  const pool = getGPUCommandNodeKernelSources(nodes).find(kernel =>
    kernel.id.endsWith('-correlation-pool-1')
  );
  if (!pool) throw new Error('missing first RAFT correlation pooling kernel');

  const value = Math.fround(2 ** 130 / Math.sqrt(128));
  expect(Math.fround(4 * value)).toBe(Infinity);
  const source = new Float32Array(64).fill(value);
  const destination = new Float32Array(16);
  expect(pool.source).toContain('bitcast<u32>(value) ^ runtimeZero');
  expect(pool.source.match(/getRaftRoundedValue\(0\.25 \* sourceVolume\[/g)).toHaveLength(4);
  new WgslExec(new WgslParser().parse(pool.source)).dispatchWorkgroups(
    pool.entryPoint,
    [1, 1, 1],
    {0: {0: source, 1: destination, 2: new Uint32Array(4)}},
    {constants: {...pool.constants, INVOCATION_COUNT: destination.length}}
  );
  expect(Array.from(destination)).toEqual(new Array(16).fill(value));
});

it('subtracts the mean in anchor-relative float32 coordinates', () => {
  const {graph, props} = fixture(64, 64, 1);
  const nodes = new GPURasterOpticalFlow(props).getCommandNodes(graph);
  const normalize = getGPUCommandNodeKernelSources(nodes).find(kernel =>
    kernel.id.endsWith('-first-feature-stem-normalize')
  );
  if (!normalize) throw new Error('missing RAFT feature stem normalization kernel');

  const source = Float32Array.of(2 ** 24, 2 ** 24 + 2);
  const inverseStandardDeviation = Math.fround(1 / Math.sqrt(1 + 1e-5));
  const moments = Float32Array.of(1, inverseStandardDeviation);
  const destination = new Float32Array(2);
  expect(normalize.source).toContain('bitcast<u32>(value) ^ runtimeZero');
  expect(normalize.source).toMatch(
    /getRaftRoundedValue\(\s*source\[sourceOffset \+ index\] - source\[sourceOffset \+ channel\],\s*frameState\[frameStateOffset \+ 3u\]/
  );
  new WgslExec(new WgslParser().parse(normalize.source)).dispatchWorkgroups(
    normalize.entryPoint,
    [1, 1, 1],
    {0: {0: source, 1: moments, 2: destination, 3: new Uint32Array(4)}},
    {constants: {...normalize.constants, CHANNELS: 1, INVOCATION_COUNT: destination.length}}
  );
  expect(Array.from(destination)).toEqual([0, inverseStandardDeviation]);
});

it('uses a nonpositive exponential argument in both emitted ConvGRU gates', () => {
  const {graph, props} = fixture(64, 64, 1);
  const nodes = new GPURasterOpticalFlow(props).getCommandNodes(graph);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  for (const gate of ['update', 'reset']) {
    const kernel = kernels.find(entry => entry.id.endsWith(`-refinement-0-${gate}-gate`));
    expect(kernel?.source).toContain('exp(-abs(sum))');
  }
});

it('preserves the flow-head bias after cancelling large convolution products', () => {
  const {graph, props} = fixture(64, 64, 1);
  const nodes = new GPURasterOpticalFlow(props).getCommandNodes(graph);
  const delta = getGPUCommandNodeKernelSources(nodes).find(kernel =>
    kernel.id.endsWith('-refinement-0-flow-delta')
  );
  if (!delta) throw new Error('missing RAFT flow-head convolution kernel');

  const {elementCount, tensors} = props.weights.layout;
  const weights = new Float32Array(elementCount);
  const window = tensors['update_block.flow_head.conv2.weight'].offset;
  weights[window + 4] = 2 ** 25;
  weights[window + 9 + 4] = -(2 ** 25);
  weights[tensors['update_block.flow_head.conv2.bias'].offset] = 1;
  const feature = new Float32Array(128);
  feature[0] = feature[1] = 1;
  const flow = new Float32Array(2);
  new WgslExec(new WgslParser().parse(delta.source)).dispatchWorkgroups(
    delta.entryPoint,
    [1, 1, 1],
    {0: {0: feature, 1: weights, 2: flow}},
    {
      constants: {
        ...delta.constants,
        INPUT_WIDTH: 1,
        INPUT_HEIGHT: 1,
        OUTPUT_WIDTH: 1,
        INVOCATION_COUNT: 2
      }
    }
  );
  expect(Array.from(flow)).toEqual([1, 0]);
});

it('declares the default twelve refinements', () => {
  const {props, graph} = fixture();
  const contributor = new GPURasterOpticalFlow({...props, maximumIterations: undefined});
  expect(
    contributor.getCommandNodes(graph).filter(node => node.id.includes('advance-coordinates'))
  ).toHaveLength(12);
});

it('validates logical output names through the operation form', () => {
  const props = {
    id: 'raft-operation',
    grid: {width: 64, height: 64},
    normalization: 'minus-one-to-one',
    first: [{values: 'first-image'}],
    second: [{values: 'second-image'}],
    weights: {values: 'raft-weights', layout: getRaftSmallWeightLayout()},
    output: {flow: {u: 'horizontal', v: 'vertical'}}
  } as const;
  expect(() => new GPURasterOpticalFlowOperation(props)).not.toThrow();
  expect(
    () =>
      new GPURasterOpticalFlowOperation({
        ...props,
        output: {flow: {...props.output.flow, v: 'first-image'}}
      })
  ).toThrow(/^raft-operation.*outputs.flowV.*no other port uses/);
});

it('preflights the eight storage bindings of a fully masked RGB image', () => {
  const {graph, device, props, view} = fixture();
  const mask = view('uint32', 72 * 64);
  const masked = band(props.first[0].storage.values, mask);
  const contributor = new GPURasterOpticalFlow({...props, first: [masked, masked, masked]});
  const before = getAuditResourceCounts({graph, device});
  Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^raft-node.*storage buffer bindings require 8; device limit is 7/
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it('reports incomplete prop maps with the contributor ID and the missing port', () => {
  const {props} = fixture();
  const malformed = (override: Record<string, unknown>, message: RegExp) =>
    expect(() => new GPURasterOpticalFlow({...props, ...override})).toThrow(message);
  malformed({grid: undefined}, /^raft-node.*grid must declare width and height/);
  malformed({first: [undefined]}, /^raft-node.*first\[0\] must be a float32 buffer band/);
  malformed({weights: undefined}, /^raft-node.*weights must supply values and layout/);
  malformed(
    {weights: {...props.weights, layout: undefined}},
    /^raft-node.*weights.layout must declare elementCount and tensors/
  );
  malformed({output: {}}, /^raft-node.*output.flow must supply u and v views/);
  malformed(
    {output: {...props.output, status: null}},
    /^raft-node.*output.status must map supported names/
  );
});

it('refuses target-graph mismatches before declaring scratch', () => {
  const {graph, device} = fixture();
  const {props} = fixture();
  const contributor = new GPURasterOpticalFlow(props);
  const before = getAuditResourceCounts({graph, device});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^raft-node.*views must belong to the target graph/
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});
