// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import type {
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUImageSkySegmentation,
  GPURasterGuidedFilter,
  getGPURasterGuidedFilterParameterValues,
  type GPUImageSkySegmentationProps,
  type GPURasterGuidedFilterProps
} from '../../../src/raster-analysis/sky-segmentation';
import {GUIDED_SUM_WORD_COUNT} from '../../../src/raster-analysis/sky-segmentation/guided-window-kernels';
import {
  createGuidedWindowMeans,
  resolveGuidedWindows
} from '../../../src/raster-analysis/sky-segmentation/guided-window-nodes';
import {
  resizeSkyPlanes,
  resolveSkyResize
} from '../../../src/raster-analysis/sky-segmentation/sky-resize';
import {readSkyWeightFile} from '../../../src/raster-analysis/sky-segmentation/u2netp-safetensors';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getMaximumAbsoluteDifference} from '../raster-time-series/raster-time-series-test-utils';
import {
  getGPUCommandNodeKernelSources,
  type RecordedGPUKernelSource
} from '../../utils/gpu-contributor-test-utils';
import {guidedFilterOnCPU} from './guided-filter-reference';
import {skySegmentationOnCPU, skylineOnCPU} from './sky-segmentation-reference';
import {
  blueSkyWeights,
  cancellingHalfWeights,
  encodeTestWeights,
  halfTileWeights,
  RANDOM_PROGRAM,
  randomWeights,
  rgba,
  skyBand
} from './sky-test-data';
import {networkOnCPU} from './u2netp-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture() {
  const context = createKernelAuditContext('sky-segmentation');
  const {device, view} = context;
  devices.push(device);
  const grid = {width: 9, height: 7};
  const length = grid.width * grid.height;
  const weights = randomWeights();
  const segmentation: GPUImageSkySegmentationProps = {
    id: 'sky-test',
    device,
    grid,
    modelSize: {width: 6, height: 4},
    image: skyBand(view('uint32', length), view('uint32', length)),
    weights: weights.bytes,
    output: {
      skyProbability: view('float32', length),
      rawSkyProbability: view('float32', length),
      skyMask: view('uint32', length),
      validity: view('uint32', length),
      skylineRow: view('float32', grid.width),
      skylineValidity: view('uint32', grid.width),
      status: {complete: view('uint32', 1)}
    }
  };
  const band = () => skyBand(view('float32', length), view('uint32', length));
  const guided: GPURasterGuidedFilterProps = {
    id: 'guided-test',
    device,
    grid,
    source: band(),
    guide: [band(), band(), band()],
    radius: 2,
    output: {
      values: view('float32', length),
      validity: view('uint32', length),
      status: {complete: view('uint32', 1)}
    }
  };
  return {...context, segmentation, guided, weights};
}

it('checks the CPU references on known box means, grayscale covariances and fractional crossings', () => {
  const grid = {width: 3, height: 1};
  const signal = Float64Array.of(0, 0, 18);
  expect(Array.from(guidedFilterOnCPU(grid, [Float64Array.of(1, 1, 1)], signal, 1, 0.01))).toEqual([
    3, 5, 7.5
  ]);

  // A two-cell guide with variance 1/4. Epsilon 1/4 halves the slope from 2 to 1.
  const paired = guidedFilterOnCPU(
    {width: 2, height: 1},
    [Float64Array.of(0, 1)],
    Float64Array.of(3, 5),
    1,
    0.25
  );
  expect(Array.from(paired)).toEqual([3.5, 4.5]);

  const skyline = skylineOnCPU(
    {width: 2, height: 4},
    Float64Array.of(0.75, 0.25, 0, 0.75, 1, 0.75, 0, 1)
  );
  expect(skyline[0]).toBeCloseTo(5 / 6, 14);
  expect(Number.isNaN(skyline[1])).toBe(true);
});

it('excludes an unmasked out-of-range or nonfinite guide from fitting and publication', () => {
  const grid = {width: 3, height: 1};
  const source = Float64Array.of(0, 100, 0);
  for (const invalid of [2, NaN]) {
    expect(
      Array.from(guidedFilterOnCPU(grid, [Float64Array.of(0, invalid, 0)], source, 1, 0.001))
    ).toEqual([0, NaN, 0]);
  }
});

it('decodes independently specified float16 weights including signed subnormals', () => {
  const {bytes, tensors} = halfTileWeights();
  const decoded = readSkyWeightFile('sky-test-half', bytes).tensors;
  for (const [name, {shape, values}] of Object.entries(tensors)) {
    const tensor = decoded.get(name)!;
    expect(tensor.shape).toEqual(shape);
    expect(Array.from(values, (_, index) => tensor.read(index))).toEqual(Array.from(values));
  }
});

it('checks the CPU convolution and sigmoid against known packed-blue logits', () => {
  const {model} = blueSkyWeights();
  const grid = {width: 2, height: 1};
  const refined = skySegmentationOnCPU(
    model,
    grid,
    grid,
    Uint32Array.of(rgba(120, 60, 255, 0), rgba(240, 60, 0)),
    0,
    0.002
  );
  expect(refined.raw[0]).toBeCloseTo(1 / (1 + Math.exp(-2)), 7);
  expect(refined.raw[1]).toBeCloseTo(1 / (1 + Math.exp(2)), 7);
  expect(Array.from(refined.mask)).toEqual([1, 0]);

  const {model: random} = randomWeights();
  const input = [
    Float64Array.of(0, 0.25, 0.5, 1),
    Float64Array.of(1, -1, 0, 0.5),
    Float64Array.of(0, 1, 2, -1)
  ];
  const shape = {width: 2, height: 2};
  const dilated = networkOnCPU(random, shape, input);
  const ordinary = networkOnCPU(
    {
      ...random,
      operations: [['conv', 'early', 'input', 'encoder', 1, 1], ...RANDOM_PROGRAM.slice(1)]
    },
    shape,
    input
  );
  expect(dilated.every(Number.isFinite)).toBe(true);
  expect(getMaximumAbsoluteDifference(dilated, ordinary)).toBeGreaterThan(1e-4);
});

it('rejects incompatible image, dimensions, output lengths, formats and aliases before declaring any nodes', () => {
  const context = fixture();
  const {segmentation, view} = context;
  const baseline = getAuditResourceCounts(context);
  const refusal = (changes: Partial<GPUImageSkySegmentationProps>, message: string) => {
    const before = getAuditResourceCounts(context);
    expect(() => new GPUImageSkySegmentation({...segmentation, ...changes})).toThrow(
      new RegExp(`^sky-test .*${message}`)
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  };
  refusal({device: undefined as never}, 'device must support WebGPU');
  refusal({grid: {width: 0, height: 7}}, 'grid.width must be');
  refusal({modelSize: {width: 6, height: 1}}, 'pool requires.*at least 2');
  refusal({image: {...segmentation.image, scale: 2}}, 'image.scale must be 1 or omitted');
  refusal({image: {...segmentation.image, offset: 1}}, 'image.offset must be 0 or omitted');
  refusal({image: {...segmentation.image, noDataValue: 42}}, 'image.noDataValue must be omitted');
  refusal(
    {
      image: {
        ...segmentation.image,
        validity: segmentation.output.skyProbability as unknown as GraphDataView<'uint32'>
      }
    },
    'image.validity must be packed'
  );
  refusal(
    {
      output: {
        ...segmentation.output,
        skyMask: segmentation.output.skyProbability as unknown as GraphDataView<'uint32'>
      }
    },
    'output.skyMask must be packed'
  );
  refusal(
    {
      output: {
        ...segmentation.output,
        skylineRow: segmentation.output.status!.complete as unknown as GraphDataView<'float32'>
      }
    },
    'output.skylineRow must be packed'
  );
  refusal(
    {output: {...segmentation.output, skyMask: segmentation.output.skylineValidity}},
    'output.skyMask must have 63 rows'
  );
  refusal(
    {output: {...segmentation.output, rawSkyProbability: segmentation.output.skyProbability}},
    'overlap'
  );
  refusal(
    {output: {...segmentation.output, skyMask: segmentation.image.storage.values}},
    'output.skyMask conflicts with image.storage.values'
  );
  refusal(
    {output: {...segmentation.output, status: {unknown: view('uint32', 1)} as never}},
    'output.status.unknown has no writer'
  );
  refusal(
    {output: {...segmentation.output, status: {complete: segmentation.output.skylineValidity}}},
    'output.status.complete must have 1 rows'
  );
  refusal({grid: {width: 8192, height: 8192}}, 'grid RGB and validity scratch.*bytes');
  expect(getAuditResourceCounts(context).nodes).toBe(baseline.nodes);

  const contributor = new GPUImageSkySegmentation(segmentation);
  const foreign = createKernelAuditContext('foreign-sky');
  devices.push(foreign.device);
  expect(() => contributor.getCommandNodes(foreign.graph)).toThrow(/^sky-test device must match/);
});

it('rejects inherited and non-enumerable status destinations for both contributors', () => {
  const {segmentation, guided, view} = fixture();
  const overflow = view('uint32', 1);
  for (const {id, build, complete} of [
    {
      id: 'sky-test',
      build: (status: GPUImageSkySegmentationProps['output']['status']) =>
        new GPUImageSkySegmentation({...segmentation, output: {...segmentation.output, status}}),
      complete: segmentation.output.status!.complete
    },
    {
      id: 'guided-test',
      build: (status: GPURasterGuidedFilterProps['output']['status']) =>
        new GPURasterGuidedFilter({...guided, output: {...guided.output, status}}),
      complete: guided.output.status!.complete
    }
  ]) {
    const inherited = Object.assign(Object.create({overflow}), {complete});
    const hidden = Object.defineProperty({complete}, 'overflow', {value: overflow});
    for (const status of [inherited, hidden]) {
      expect(() => build(status)).toThrow(`${id} output.status.overflow has no writer`);
    }
  }
});

it('rejects invalid guided-filter configurations and supports a single scalar guide', () => {
  const context = fixture();
  const {guided, graph, view} = context;
  const refusal = (changes: Partial<GPURasterGuidedFilterProps>, message: string) =>
    expect(() => new GPURasterGuidedFilter({...guided, ...changes})).toThrow(
      new RegExp(`^guided-test .*${message}`)
    );
  refusal(
    {guide: [guided.source, guided.source] as never},
    'guide must supply one scalar band or exactly three'
  );
  refusal({radius: -1}, 'radius must be');
  refusal({radius: 9}, 'radius must be');
  refusal({epsilon: 1e-10}, 'epsilon must be');
  refusal({epsilon: NaN}, 'epsilon must be');
  refusal(
    {epsilon: 0.1, parameters: view('float32', 1)},
    'parameters and epsilon are mutually exclusive'
  );
  refusal(
    {parameters: view('uint32', 1) as unknown as GraphDataView<'float32'>},
    'parameters must be packed'
  );
  refusal(
    {output: {...guided.output, validity: view('uint32', 2)}},
    'output.validity must have 63 rows'
  );
  expect(getGPURasterGuidedFilterParameterValues(1e-6)[0]).toBe(Math.fround(1e-6));
  expect(getGPURasterGuidedFilterParameterValues(1e6)[0]).toBe(1e6);
  expect(() => getGPURasterGuidedFilterParameterValues(Infinity)).toThrow(
    /^raster-guided-filter epsilon/
  );
  const contributor = new GPURasterGuidedFilter({...guided, guide: guided.source, radius: 0});
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

it('validates safetensors header, program dependencies, model shape, and finite weights', () => {
  const {segmentation, weights} = fixture();
  const reject = (bytes: Uint8Array, message: string) =>
    expect(() => new GPUImageSkySegmentation({...segmentation, weights: bytes})).toThrow(
      new RegExp(`^sky-test .*${message}`)
    );
  reject(new Uint8Array(7), 'source byteLength must be an integer');
  reject(weights.bytes.subarray(0, 15), 'header byteLength must be an integer');
  reject(
    encodeTestWeights(RANDOM_PROGRAM, weights.tensors, {layout: 'unknown'}),
    'layout must be rigi-u2netp-1'
  );
  reject(
    encodeTestWeights(RANDOM_PROGRAM, weights.tensors, {program: '{'}),
    'program must contain valid JSON'
  );
  reject(
    encodeTestWeights(
      [['conv', 'early', 'missing', 'encoder', 2, 2], ...RANDOM_PROGRAM.slice(1)],
      weights.tensors
    ),
    'source must name an earlier tensor'
  );
  reject(
    encodeTestWeights(
      [['conv', 'early', 'input', 'encoder', 2, 1], ...RANDOM_PROGRAM.slice(1)],
      weights.tensors
    ),
    'padding must center'
  );
  reject(
    encodeTestWeights(RANDOM_PROGRAM, weights.tensors, {output: 'early'}),
    'output must be the final one-channel sigmoid'
  );
  reject(
    encodeTestWeights(RANDOM_PROGRAM, {
      ...weights.tensors,
      'encoder.b': {shape: [3], values: Float32Array.of(0, Infinity, 0)}
    }),
    'weights and bias must contain only finite values'
  );
  expect(readSkyWeightFile('sky-test', weights.bytes).tensors.get('encoder.w')?.shape).toEqual([
    3, 3, 3, 3
  ]);
});

it('snapshots construction fields and audits every generated WGSL configuration', () => {
  const {graph, segmentation, guided} = fixture();
  const contributor = new GPUImageSkySegmentation(segmentation);
  // Mutation would ruin both graph shape and the safetensors header if they were reread.
  segmentation.modelSize!.width = 99;
  (segmentation.weights as Uint8Array).fill(0);
  segmentation.weights = new Uint8Array(0);
  segmentation.output.rawSkyProbability = undefined;
  const guidedFilter = new GPURasterGuidedFilter(guided);
  const skyNodes = contributor.getCommandNodes(graph);
  const guidedNodes = guidedFilter.getCommandNodes(graph);
  expect(skyNodes.map(node => node.id)).toContain('sky-test-publish-raw');
  expect(skyNodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(guidedNodes.length).toBeLessThanOrEqual(guidedFilter.estimatedCommandNodeCount);
  const kernels = getGPUCommandNodeKernelSources([...skyNodes, ...guidedNodes]);
  expect(
    kernels.some(
      kernel => kernel.constants['DILATION'] === 2 && kernel.source.includes('workgroupBarrier')
    )
  ).toBe(true);
  expect(kernels.some(kernel => kernel.id.includes('first-crossing-per-column'))).toBe(true);
  expect(
    kernels.some(
      kernel => kernel.id.includes('model-guide-columns') && kernel.constants['OUTPUT_WIDTH'] === 6
    )
  ).toBe(true);
  for (const kernel of kernels) {
    expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
    expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
  }
});

it('applies the F16 head bias in a separate dispatch before the sigmoid reads the logits', () => {
  const {graph, segmentation} = fixture();
  const weights = cancellingHalfWeights();
  const nodes = new GPUImageSkySegmentation({...segmentation, weights}).getCommandNodes(graph);
  const dotIndex = nodes.findIndex(node => node.id.endsWith('-network-1-conv'));
  expect(dotIndex).toBeGreaterThanOrEqual(0);
  const [dotNode, biasNode, sigmoidNode] = nodes.slice(dotIndex, dotIndex + 3);
  expect(biasNode.id).toBe(`${dotNode.id}-bias`);
  expect(sigmoidNode.id).toMatch(/-network-2-sigmoid$/);
  expect(biasNode.resources?.[1]).toEqual(dotNode.resources?.[2]);
  expect(sigmoidNode.resources?.[0]).toEqual({...biasNode.resources?.[1], usage: 'storage-read'});

  const [biasKernel] = getGPUCommandNodeKernelSources([biasNode]);
  const logits = new Float32Array(biasKernel.constants['PIXEL_COUNT']);
  interpretIndependentLanes(biasKernel, logits.length, {
    weights: Float32Array.of(8192, -8192, -1),
    result: logits
  });
  expect(Array.from(logits)).toEqual(Array(logits.length).fill(-1));
});

const checkpointPath = process.env['RIGI_SKYSEG_NODE_WEIGHTS'];
it.runIf(Boolean(checkpointPath))(
  'decodes and plans the 119 convolutions in the original F16 checkpoint',
  () => {
    const context = fixture();
    const {device, graph, view} = context;
    const weights = readFileSync(checkpointPath!);
    const checkpoint = readSkyWeightFile('real-sky-test', weights);
    expect(
      checkpoint.operations.filter(operation => Array.isArray(operation) && operation[0] === 'conv')
    ).toHaveLength(119);
    const grid = {width: 32, height: 32};
    const length = grid.width * grid.height;
    const contributor = new GPUImageSkySegmentation({
      device,
      grid,
      modelSize: grid,
      weights,
      image: skyBand(view('uint32', length)),
      output: {
        skyProbability: view('float32', length),
        skyMask: view('uint32', length),
        validity: view('uint32', length),
        skylineRow: view('float32', grid.width),
        skylineValidity: view('uint32', grid.width)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.endsWith('-conv'))).toHaveLength(119);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    // The null device checks graph allocation and lifetime planning without running shaders.
    graph.add(nodes);
    Object.defineProperty(device, 'props', {
      value: {...device.props, _cacheShaders: false, _cachePipelines: false}
    });
    Object.defineProperty(device, 'createComputePipeline', {
      value: (props: {id?: string}) => ({id: props.id ?? '', hash: '', destroy() {}})
    });
    const compiled = graph.compile();
    try {
      // The F16 checkpoint's packed float32 weights are less than twice the file size.
      expect(
        compiled.stats.importedBufferBytes +
          compiled.stats.physicalTransientBytes +
          2 * weights.byteLength
      ).toBeLessThan(64 * 1024 * 1024);
    } finally {
      compiled.destroy();
    }
    const image = Uint32Array.from({length}, (_, pixel) =>
      Math.floor(pixel / grid.width) < 12 ? rgba(75, 155, 235) : rgba(78, 104, 51)
    );
    const reference = skySegmentationOnCPU(checkpoint, grid, grid, image, 3, 0.002);
    expect(reference.raw.every(value => Number.isFinite(value) && value >= 0 && value <= 1)).toBe(
      true
    );
    expect(Math.max(...reference.raw) - Math.min(...reference.raw)).toBeGreaterThan(0.1);
  }
);

it.runIf(Boolean(checkpointPath))(
  'constructs the published checkpoint at 512 by 288 for a 1920 by 1080 photograph',
  () => {
    const {device, graph, view} = fixture();
    const grid = {width: 1920, height: 1080};
    const pixelCount = grid.width * grid.height;
    const contributor = new GPUImageSkySegmentation({
      device,
      grid,
      weights: readFileSync(checkpointPath!),
      image: skyBand(view('uint32', pixelCount)),
      output: {
        skyProbability: view('float32', pixelCount),
        skyMask: view('uint32', pixelCount),
        validity: view('uint32', pixelCount),
        skylineRow: view('float32', grid.width),
        skylineValidity: view('uint32', grid.width)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const firstConvolution = nodes.find(node => node.id.endsWith('-network-0-conv'));
    expect(firstConvolution).toBeDefined();
    const [shader] = getGPUCommandNodeKernelSources([firstConvolution]);
    expect(shader.constants).toMatchObject({WIDTH: 512, HEIGHT: 288, OUTPUT_CHANNELS: 64});
    expect(firstConvolution?.workload?.writeByteLength).toBe(36 * 1024 * 1024);
  }
);

it('refuses unsafe binary and tensor layouts at the named weights fields', () => {
  const bytes = randomWeights().bytes;
  const headerLength = Number(new DataView(bytes.buffer).getBigUint64(0, true));
  const header = new TextDecoder().decode(bytes.subarray(8, 8 + headerLength));
  const payload = bytes.subarray(8 + headerLength);
  function withHeader(text: string | Uint8Array, body = payload) {
    const encoded = typeof text === 'string' ? new TextEncoder().encode(text) : text;
    const result = new Uint8Array(8 + encoded.length + body.length);
    new DataView(result.buffer).setBigUint64(0, BigInt(encoded.length), true);
    result.set(encoded, 8);
    result.set(body, 8 + encoded.length);
    return result;
  }
  const refuse = (weightBytes: Uint8Array, message: string) =>
    expect(() => readSkyWeightFile('sky-test', weightBytes)).toThrow(
      new RegExp(`^sky-test weights.*${message}`)
    );
  refuse(undefined as never, 'must be an ArrayBuffer or Uint8Array');
  refuse(withHeader(Uint8Array.of(123, 255)), 'header must be valid UTF-8');
  refuse(withHeader('{bad'), 'header must be valid JSON');
  refuse(withHeader('[]'), 'header must start with a JSON object');
  refuse(withHeader(header.replace('"input":"input"', '"input":false')), 'must be a string');
  refuse(encodeTestWeights([], {}), 'program must supply at least one operation');
  refuse(withHeader(header.replace('"dtype":"F32"', '"dtype":"I32"')), 'dtype must be F16 or F32');
  refuse(
    encodeTestWeights(RANDOM_PROGRAM, {empty: {shape: [0], values: new Float32Array()}}),
    'shape must contain positive integer'
  );
  refuse(
    withHeader(header.replace('"data_offsets":[0,324]', '"data_offsets":[-4,324]')),
    'data_offsets\\[0\\] must be an integer'
  );
  refuse(
    withHeader(header.replace('"data_offsets":[0,324]', '"data_offsets":[0,320]')),
    'data_offsets must span 324 bytes'
  );
  refuse(
    withHeader(header.replace('"data_offsets":[324,336]', '"data_offsets":[320,332]')),
    'without overlap or gaps'
  );
  const trailing = new Uint8Array(payload.length + 1);
  trailing.set(payload);
  refuse(withHeader(header, trailing), 'payload must be fully covered by data_offsets');
  // JSON.parse keeps the final descriptor. The original file must still be rejected.
  refuse(
    withHeader(header.replace('"encoder.w":', '"encoder.w":null,"encoder.w":')),
    'duplicate "encoder.w"'
  );
});

it('rejects incompatible operations, resource limits and excessive graph topology at construction', () => {
  const {device, weights, segmentation} = fixture();
  function refuseOperation(index: number, record: unknown, message: RegExp) {
    const operations: unknown[] = [...RANDOM_PROGRAM];
    operations[index] = record;
    expect(
      () =>
        new GPUImageSkySegmentation({
          ...segmentation,
          weights: encodeTestWeights(operations, weights.tensors)
        })
    ).toThrow(message);
  }
  refuseOperation(
    0,
    ['conv', '', 'input', 'encoder', 2, 2],
    /^sky-test weights program\[0\] must contain/
  );
  refuseOperation(
    0,
    ['conv', 'input', 'input', 'encoder', 2, 2],
    /^sky-test weights program\[0\] destination/
  );
  refuseOperation(
    0,
    ['conv', 'early', 'input', 'missing', 2, 2],
    /^sky-test weights program\[0\] conv must have tensors/
  );
  refuseOperation(
    0,
    ['conv', 'early', 'input', 'encoder', 0, 0],
    /^sky-test weights program\[0\] dilation/
  );
  refuseOperation(
    3,
    ['conv', 'low', 'pooled', 'decoder', 1, 0],
    /^sky-test weights program\[3\] conv requires OIHW/
  );
  refuseOperation(4, ['up', 'upsampled', 'low'], /^sky-test weights program\[4\] up must supply/);
  refuseOperation(
    5,
    ['cat', 'joined', ['nonlinear']],
    /^sky-test weights program\[5\] cat must supply/
  );
  refuseOperation(
    5,
    ['cat', 'joined', Array(8).fill('nonlinear')],
    /^sky-test weights program\[5\] storage bindings/
  );
  refuseOperation(
    5,
    ['cat', 'joined', ['low', 'nonlinear']],
    /^sky-test weights program\[5\] cat sources must have matching/
  );
  refuseOperation(
    8,
    ['add', 'logit', 'mixed', 'input'],
    /^sky-test weights program\[8\] add requires identical/
  );
  refuseOperation(
    9,
    ['sigmoid', 'output', 'logit', 'input'],
    /^sky-test weights program\[9\] sigmoid requires one/
  );
  refuseOperation(
    9,
    ['unknown', 'output', 'logit'],
    /^sky-test weights program\[9\] operation must be/
  );
  expect(
    () =>
      new GPUImageSkySegmentation({
        ...segmentation,
        weights: encodeTestWeights(Array(32769).fill(RANDOM_PROGRAM[0]), weights.tensors)
      })
  ).toThrow(/^sky-test estimated command node count/);

  const limits = device.limits;
  for (const [name, value, message] of [
    ['maxComputeWorkgroupSizeX', 128, /workgroup size must be at most 128/],
    ['maxStorageBuffersPerShaderStage', 7, /storage bindings per pass must be at most 7/],
    ['maxComputeWorkgroupStorageSize', 512, /workgroup scratch bytes must be at most 512/],
    [
      'maxComputeWorkgroupsPerDimension',
      1,
      /grid skyline segments dispatch workgroups must be at most 1/
    ],
    ['maxBufferSize', 1024, /buffer bytes must be at most 1024/]
  ] as const) {
    Object.defineProperty(device, 'limits', {
      value: {...limits, [name]: value},
      configurable: true
    });
    expect(() => new GPUImageSkySegmentation(segmentation)).toThrow(
      new RegExp(`^sky-test .*${message.source}`)
    );
  }
});

it('checks aligned graph bindings before either contributor declares resources', () => {
  const context = fixture();
  const {device, graph, buffer, segmentation, guided} = context;
  const length = segmentation.grid.width * segmentation.grid.height;
  const byteLength = length * Uint32Array.BYTES_PER_ELEMENT;
  const byteOffset = Uint32Array.BYTES_PER_ELEMENT;
  const image = graph.createDataView(buffer(byteLength + byteOffset, 'offset-image'), {
    format: 'uint32',
    length,
    byteOffset
  });
  const source = graph.createDataView(buffer(byteLength + byteOffset, 'offset-source'), {
    format: 'float32',
    length,
    byteOffset
  });
  const sky = new GPUImageSkySegmentation({...segmentation, image: skyBand(image)});
  const filter = new GPURasterGuidedFilter({...guided, source: skyBand(source)});

  // The declaration device allows the logical row bytes but cannot bind the alignment prefix.
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: byteLength},
    configurable: true
  });
  const before = getAuditResourceCounts(context);
  expect(() => graph.add(sky)).toThrow(
    /^sky-test image\.storage\.values chunk 0 needs 256 bytes in one binding \(limit 252\)/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  expect(() => graph.add(filter)).toThrow(
    /^guided-test source\.storage\.values chunk 0 needs 256 bytes in one binding \(limit 252\)/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('interprets the range-safe WGSL accumulator, including prefix subtraction and division', () => {
  const {device, graph, view} = fixture();
  const cancel = Float32Array.of(2 ** 26, 1, -(2 ** 26));
  const overflow = Float32Array.of(2e38, 2e38);
  const scanned = new Float32Array(14);
  scanned[0] = 30;
  scanned[13] = -30;
  const subnormal = Float32Array.of(2 ** -149, 2 ** -149, 0, 0);
  const cases = [
    {source: cancel, radius: 2, expected: [1 / 3, 1 / 3, 1 / 3]},
    {source: overflow, radius: 1, expected: [2e38, 2e38]},
    {source: subnormal, radius: 3, expected: [0, 0, 0, 0]},
    {
      source: scanned,
      radius: 9,
      expected: Array.from(scanned, (_, column) => {
        const first = Math.max(0, column - 9);
        const end = Math.min(scanned.length, column + 10);
        return (
          (first === 0 ? 30 : 0) / (end - first) - (end === scanned.length ? 30 : 0) / (end - first)
        );
      })
    }
  ];
  for (const [caseIndex, {source, radius, expected}] of cases.entries()) {
    const grid = {width: source.length, height: 1};
    const plan = resolveGuidedWindows('guided-oracle', device, grid, radius, 1);
    const nodes: GPUCommandNode[] = [];
    createGuidedWindowMeans(
      graph,
      `guided-oracle-${caseIndex}`,
      plan,
      view('float32', source.length),
      nodes
    );
    expect(nodes).toHaveLength(plan.commandNodeCount);

    let current: Float32Array | Uint32Array = source;
    for (const kernel of getGPUCommandNodeKernelSources(nodes)) {
      const destination = kernel.id.endsWith('-divide')
        ? new Float32Array(source.length)
        : new Uint32Array(source.length * GUIDED_SUM_WORD_COUNT);
      interpretIndependentLanes(kernel, source.length, {source: current, result: destination});
      if (radius === 9 && destination instanceof Uint32Array) {
        const counts = Array.from(
          {length: source.length},
          (_, index) => destination[index * GUIDED_SUM_WORD_COUNT + GUIDED_SUM_WORD_COUNT - 1]
        );
        if (kernel.id.includes('-prefix-')) {
          const distance = kernel.constants['DISTANCE'];
          expect(counts, kernel.id).toEqual(
            Array.from(source, (_, index) => Math.min(index + 1, 2 * distance))
          );
        } else if (kernel.id.endsWith('-encode')) {
          expect(counts, kernel.id).toEqual(Array(source.length).fill(1));
        } else {
          expect(counts, kernel.id).toEqual(
            Array.from(
              source,
              (_, index) => Math.min(source.length, index + 10) - Math.max(0, index - 9)
            )
          );
        }
      }
      current = destination;
    }
    expect(Array.from(current)).toEqual(expected.map(Math.fround));
  }
});

type ShaderMemory = Record<string, Float32Array | Uint32Array>;

function interpretIndependentLanes(
  kernel: RecordedGPUKernelSource,
  invocationCount: number,
  memory: ShaderMemory,
  firstIndex = 0
) {
  // The interpreter handles at most four local lanes. Map each logical lane to one workgroup.
  // These kernels do not use barriers or cross-workgroup state.
  const body = kernel.source
    .replace(/^\s*_\s*=[^;]*;/gm, '')
    .replace('@workgroup_size(256)', '@workgroup_size(1)')
    .replace('workgroupIndex * 256u + localInvocationIndex', `workgroupIndex + ${firstIndex}u`);
  const bindings: Record<number, Record<number, Float32Array | Uint32Array>> = {0: {}};
  for (const {group, binding, name} of new WgslReflect(body).storage) {
    expect(memory[name], `${kernel.id} binding ${name}`).toBeDefined();
    bindings[group][binding] = memory[name];
  }
  new WgslExec(new WgslParser().parse(body)).dispatchWorkgroups(
    kernel.entryPoint,
    [invocationCount, 1, 1],
    bindings,
    {constants: kernel.constants}
  );
}

it('reduces fractional area endpoints across two partial levels without mixing output samples', () => {
  const {device, graph, view} = fixture();
  const sourceGrid = {width: 2051, height: 1};
  const targetGrid = {width: 2, height: 1};
  const source = new Float32Array(sourceGrid.width).fill(1);
  source.fill(2, 0, 1025);
  source[1025] = 10;
  const id = 'sky-area-oracle';
  const plan = resolveSkyResize(id, device, 'guide', 1, sourceGrid, targetGrid);
  const nodes: GPUCommandNode[] = [];
  resizeSkyPlanes(graph, id, 'guide', plan, view('float32', source.length), nodes);
  expect(nodes).toHaveLength(3);
  expect(nodes).toHaveLength(plan.commandNodeCount);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  const resize = (input: Float32Array) => {
    const anchors = new Float32Array(targetGrid.width);
    return kernels.reduce((current, kernel) => {
      const invocations = kernel.constants['INVOCATION_COUNT'];
      expect(kernel.constants['TILE_TAPS']).toBe(32);
      const result = new Float32Array(invocations);
      interpretIndependentLanes(kernel, invocations, {
        source: current,
        result,
        anchors
      });
      return result;
    }, input);
  };
  // Both output samples include half of the center input cell.
  expect(
    getMaximumAbsoluteDifference(resize(source), [(2050 + 5) / 1025.5, (1025 + 5) / 1025.5])
  ).toBeLessThanOrEqual(1e-6);
  const constant = Math.fround(0.3);
  expect(Array.from(resize(source.fill(constant)))).toEqual([constant, constant]);
});

it('uses exact area endpoints at the far side of a wide raster', () => {
  const {device, graph, view} = fixture();
  const column = 950_271;
  const targetWidth = 1_000_000;
  for (const sourceWidth of [1_000_001, 1_010_007]) {
    const sourceGrid = {width: sourceWidth, height: 1};
    const targetGrid = {width: targetWidth, height: 1};
    const plan = resolveSkyResize('wide-resize', device, 'guide', 1, sourceGrid, targetGrid);
    const source = new Float32Array(sourceWidth);
    const start = column * sourceWidth;
    const end = start + sourceWidth;
    const impulse = Math.floor(start / targetWidth) + 1;
    const expected =
      (Math.min(end, (impulse + 1) * targetWidth) - impulse * targetWidth) / sourceWidth;
    source[impulse] = 1;
    const nodes: GPUCommandNode[] = [];
    resizeSkyPlanes(
      graph,
      `wide-${sourceWidth}`,
      'guide',
      plan,
      view('float32', sourceWidth),
      nodes
    );
    expect(nodes).toHaveLength(1);
    const [kernel] = getGPUCommandNodeKernelSources(nodes);
    const result = new Float32Array(targetWidth);
    interpretIndependentLanes(kernel, 1, {source, result}, column);
    expect(result[column]).toBe(Math.fround(expected));
  }
});

it.each([
  {
    guideValues: [0.8, 0.8, 0.8, 0.8],
    sourceValues: [2 ** 40, 1.5 * 2 ** 40, -2.5 * 2 ** 40, 4],
    epsilon: 1e-6,
    expected: [1, 1, 1, 1],
    scaleFlag: 0
  },
  {
    guideValues: [0, 1],
    sourceValues: [-2e38, 2e38],
    epsilon: 1e-3,
    expected: [-2e38 / 1.004, 2e38 / 1.004],
    scaleFlag: 1
  }
])('interprets finite guided predictions for $guideValues', ({
  guideValues,
  sourceValues,
  epsilon,
  expected,
  scaleFlag
}) => {
  const {device, graph, view} = fixture();
  const pixels = sourceValues.length;
  const contributor = new GPURasterGuidedFilter({
    id: 'guided-oracle',
    device,
    grid: {width: pixels, height: 1},
    source: skyBand(view('float32', pixels)),
    guide: skyBand(view('float32', pixels)),
    radius: pixels - 1,
    epsilon,
    output: {values: view('float32', pixels), validity: view('uint32', pixels)}
  });
  const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  function run(name: string, memory: ShaderMemory) {
    const kernel = kernels.find(candidate => candidate.id === `guided-oracle-${name}`)!;
    interpretIndependentLanes(kernel, kernel.constants['INVOCATION_COUNT'], memory);
  }

  const guide = new Float32Array(4 * pixels);
  run('pack-guide', {guideChannel0: Float32Array.from(guideValues), guide});
  const source = Float32Array.from(sourceValues);
  const flags = new Uint32Array(pixels);
  run('flag-large-signals', {source, guide, flags});
  const signalScale = Uint32Array.of(Math.max(...flags));
  expect(signalScale[0]).toBe(scaleFlag);
  const moments = new Float32Array(13 * pixels);
  run('pack-moments', {source, guide, signalScale, moments});

  let ranges = new Float32Array(6 * pixels);
  run('pack-ranges', {moments, result: ranges});
  for (const kernel of kernels.filter(candidate => candidate.id.includes('-expand-range-'))) {
    const result = new Float32Array(ranges.length);
    interpretIndependentLanes(kernel, 3 * pixels, {source: ranges, result});
    ranges = result;
  }

  // These fixtures use whole-grid windows, so every fit receives the same moments and
  // smoothing identical fitted coefficients leaves them unchanged.
  for (let offset = 0; offset < moments.length; offset += pixels) {
    const sum = moments
      .subarray(offset, offset + pixels)
      .reduce((total, value) => total + value, 0);
    moments.fill(sum / pixels, offset, offset + pixels);
  }
  const coefficients = new Float32Array(4 * pixels);
  run('solve-coefficients', {moments, parameters: Float32Array.of(epsilon), ranges, coefficients});
  const values = new Float32Array(pixels);
  const validity = new Uint32Array(pixels);
  run('evaluate', {source, guide, signalScale, coefficients, values, validity});
  expect(Array.from(validity)).toEqual(Array(pixels).fill(1));
  if (scaleFlag === 0) expect(Array.from(values)).toEqual(expected);
  else
    for (const [index, value] of values.entries())
      expect(value / expected[index]).toBeCloseTo(1, 6);
});
