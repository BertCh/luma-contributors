// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spyOnGraphEntries} from '../../../../../test/utils/graph-entry-spy';
import {readFileSync} from 'node:fs';
import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {afterEach, expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  createEmptyStorageBuffer,
  createStorageBuffer,
  importBufferView
} from '../../../../../website/src/gpu/demos/kit';
import {
  defineOperationRun,
  type RunBuilder,
  type RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import {
  GPUImageSegmentAnything,
  GPUImageSegmentAnythingOperation,
  getMobileSAMOutputSizes,
  getMobileSAMPackedWeightByteLengths,
  MOBILE_SAM_CONFIGURATION,
  prepareMobileSAMWeights,
  type GPUImageSegmentAnythingDecodeProps,
  type GPUImageSegmentAnythingEncodeProps,
  type GPUImageSegmentAnythingOperationProps,
  type MobileSAMCheckpointLayout
} from '../../../src/raster-analysis/segment-anything/index';
import {planMobileSAMDecoder} from '../../../src/raster-analysis/segment-anything/mobile-sam-decoder';
import {planMobileSAMEncoder} from '../../../src/raster-analysis/segment-anything/mobile-sam-encoder';
import {resolveMobileSAMGrid} from '../../../src/raster-analysis/segment-anything/mobile-sam-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  getDeclaredNodes
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  band,
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from './mobile-sam-test-data';
import reference from './synthetic-mobile-sam.json';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: vi.fn()
}));

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

it('encodes once per preview build and decodes point edits using source pixel indices', async () => {
  await import(
    '../../../../../website/src/gpu/runs/entries/raster-embeddings-flow/image-segment-anything'
  );
  const [specification] = vi.mocked(defineOperationRun).mock.calls[0];
  const context = createKernelAuditContext('mobile-sam-website');
  const {device, graph} = context;
  devices.push(device);
  const encode = vi.fn();
  const destroy = vi.fn();
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockReturnValue({
    encode,
    destroy
  } as unknown as CompiledGPUCommandGraph);
  const imports = vi.spyOn(GPUCommandGraph.prototype, 'importBuffer');
  const submit = vi.spyOn(device, 'submit');
  const decoderAdd = spyOnGraphEntries(graph);
  const resources: {destroy(): void}[] = [];
  const buffers = new Map<string, Buffer>();
  const wrap = <Format extends RunFormat>(
    id: string,
    format: Format,
    length: number,
    buffer: Buffer
  ) => {
    resources.push(buffer);
    buffers.set(id, buffer);
    return {
      id,
      format,
      length,
      buffer,
      view: importBufferView(graph, id, buffer, format, length),
      write: (data: Float32Array | Uint32Array | Int32Array) => buffer.write(data)
    };
  };
  const builder: RunBuilder = {
    device,
    graph,
    upload: (id, format, data) =>
      wrap(
        id,
        format,
        data.length / (format === 'float32x4' ? 4 : 1),
        createStorageBuffer(device, data)
      ),
    allocate: (id, format, length) =>
      wrap(id, format, length, createEmptyStorageBuffer(device, length)),
    own(resource) {
      resources.push(resource);
      return resource;
    }
  };
  try {
    const world = {width: 2, height: 1};
    const inputs = specification.createInputs({seed: 0, random: () => 0, world, aspect: 2});
    const values = {'configuration.imageSize': 32, 'points.labels': 1};
    expect(specification.rebuildOn).toEqual(['configuration.imageSize']);
    const build = specification.build(builder, inputs, values);
    // luma.gl 10.0.4 expands a producer through graph.add, so count the top-level producer only.
    expect(decoderAdd.mock.calls.filter(([entry]) => 'getCommandNodes' in entry)).toHaveLength(1);
    expect(compile).toHaveBeenCalledTimes(1);
    const encoderGraph = compile.mock.contexts[0];
    expect(encoderGraph).not.toBe(graph);
    for (const id of ['embedding', 'encoder-complete']) {
      const registrations = imports.mock.calls.flatMap(([descriptor, buffer], index) =>
        descriptor.id === id ? [{graph: imports.mock.contexts[index], buffer}] : []
      );
      expect(registrations.map(registration => registration.graph)).toEqual([graph, encoderGraph]);
      expect(registrations.map(registration => registration.buffer === buffers.get(id))).toEqual([
        true,
        true
      ]);
    }

    const update = build.update!;
    const coordinates = async () =>
      new Float32Array((await buffers.get('coordinates')!.readAsync()).buffer);
    update(values);
    expect(submit).toHaveBeenCalledTimes(1);
    expect(await coordinates()).toEqual(Float32Array.of(8, 4));
    const interaction = specification.interaction!.resolve(
      {x: 0, y: 1, unitX: 0, unitY: 0},
      {
        inputs,
        outputs: build.outputs,
        values,
        world,
        pixelSize: 0.01,
        toUnit: point => point,
        peek: () => null,
        build: 0
      }
    );
    expect(interaction).toMatchObject({
      rerun: true,
      readout: 'points.coordinates (0, 0)',
      glyphs: [{shape: 'crosshair', at: [1 / 19, 1 - 0.5 / 11]}]
    });
    update(values);
    expect(await coordinates()).toEqual(Float32Array.of(0, 0));
    update({...values, 'points.labels': 0});
    expect(new Uint32Array((await buffers.get('labels')!.readAsync()).buffer)).toEqual(
      Uint32Array.of(0)
    );
    expect(encode).toHaveBeenCalledTimes(1);
    expect(submit).toHaveBeenCalledTimes(1);
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
    compile.mockRestore();
    imports.mockRestore();
    submit.mockRestore();
    decoderAdd.mockRestore();
  }
  expect(destroy).toHaveBeenCalledTimes(1);
});

function fixture() {
  const context = createKernelAuditContext('mobile-sam');
  const {device, view} = context;
  devices.push(device);
  const configuration = SYNTHETIC_MOBILE_SAM_CONFIGURATION;
  const grid = {...reference.grid};
  const pixels = grid.width * grid.height;
  const sizes = getMobileSAMOutputSizes(grid, 2, true, true, configuration);
  const {groups} = getSyntheticMobileSAMWeights();
  const weights = Object.fromEntries(
    Object.entries(groups).map(([name, values]) => [name, view('float32', values.length, name)])
  );
  const encode = {
    id: 'mobile-sam-node',
    stage: 'encode',
    device,
    grid,
    configuration,
    weights,
    image: [
      band(view('float32', pixels)),
      band(view('float32', pixels)),
      band(view('float32', pixels))
    ],
    output: {embedding: view('float32', sizes.embedding), status: {complete: view('uint32', 1)}}
  } satisfies GPUImageSegmentAnythingEncodeProps;
  const decode = {
    id: 'mobile-sam-node',
    stage: 'decode',
    device,
    grid,
    configuration,
    weights,
    embedding: encode.output.embedding,
    points: {count: 2, coordinates: view('float32', 4), labels: view('uint32', 2)},
    box: view('float32', 4),
    multimask: true,
    inputStatus: encode.output.status,
    output: {
      lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
      maskLogits: view('float32', sizes.maskLogits),
      iou: view('float32', sizes.iou),
      promptEmbedding: view('float32', sizes.promptEmbedding),
      status: {complete: view('uint32', 1)}
    }
  } satisfies GPUImageSegmentAnythingDecodeProps;
  return {...context, encode, decode};
}

it('checks NumPy hand cases and distinguishes alternate mask tokens', () => {
  expect(reference.hand.fourierAtCenter).toEqual([0, 0, 1, 1]);
  expect(reference.hand.attentionMean).toBe(4);
  expect(reference.hand.asymmetricResize).toEqual([0, 4, 12, 16]);
  const [pointsAndBox, pointOnly, boxOnly] = reference.cases;
  expect(pointsAndBox.outputs.iou).toHaveLength(3);
  expect(pointOnly.outputs.iou).toHaveLength(1);
  expect(new Set(pointsAndBox.outputs.iou).size).toBe(3);
  expect(pointOnly.outputs.maskLogits).not.toEqual(boxOnly.outputs.maskLogits);
  const promptWidth = reference.configuration.embeddingChannels;
  expect(pointOnly.outputs.promptEmbedding).toHaveLength(7 * promptWidth);
  expect(boxOnly.outputs.promptEmbedding).toHaveLength(7 * promptWidth);
  expect(pointOnly.outputs.promptEmbedding.slice(0, 5 * promptWidth)).toEqual(
    boxOnly.outputs.promptEmbedding.slice(0, 5 * promptWidth)
  );
  expect(pointOnly.outputs.promptEmbedding.slice(5 * promptWidth)).not.toEqual(
    boxOnly.outputs.promptEmbedding.slice(5 * promptWidth)
  );
});

it('refuses invalid stage, image sizes, configuration shapes, bands and output layouts', () => {
  const {encode, view} = fixture();
  const refuse = (override: Partial<GPUImageSegmentAnythingEncodeProps>, message: RegExp) =>
    expect(() => new GPUImageSegmentAnything({...encode, ...override})).toThrow(message);
  refuse({stage: 'predict' as 'encode'}, /^mobile-sam-node stage.*encode.*decode/);
  refuse({grid: {width: 1025, height: 11}}, /^mobile-sam-node.*grid.width.*1024/);
  refuse({grid: {width: 1, height: 0}}, /^mobile-sam-node.*grid.height.*1024/);
  refuse(
    {configuration: {...encode.configuration, imageSize: 30}},
    /^mobile-sam-node.*imageSize.*multiple of 16/
  );
  refuse(
    {
      configuration: {
        ...encode.configuration,
        stages: [] as unknown as typeof encode.configuration.stages
      }
    },
    /^mobile-sam-node.*stages.*four/
  );
  refuse(
    {configuration: {...encode.configuration, decoderHeads: 3}},
    /^mobile-sam-node.*decoderHeads.*divide/
  );
  refuse(
    {configuration: {...encode.configuration, embeddingChannels: 10}},
    /^mobile-sam-node.*embeddingChannels.*multiple of 8/
  );
  refuse(
    {configuration: {...encode.configuration, decoderDepth: 0}},
    /^mobile-sam-node.*decoderDepth.*32/
  );
  refuse({image: [] as unknown as typeof encode.image}, /^mobile-sam-node image.*three.*RGB/);
  refuse(
    {image: [{...encode.image[0], noDataValue: -1}, encode.image[1], encode.image[2]]},
    /^mobile-sam-node.*image\[0\].noDataValue.*validity/
  );
  refuse(
    {image: [{...encode.image[0], scale: 2}, encode.image[1], encode.image[2]]},
    /^mobile-sam-node.*image\[0\].scale.*1 and 0/
  );
  refuse(
    {image: [band(view('float32', 1)), encode.image[1], encode.image[2]]},
    /^mobile-sam-node.*image\[0\].storage.values.*209 rows/
  );
  refuse(
    {
      image: [
        band(encode.image[0].storage.values, view('uint32', 1)),
        encode.image[1],
        encode.image[2]
      ]
    },
    /^mobile-sam-node.*image\[0\].validity.*209 rows/
  );
  refuse(
    {output: {...encode.output, embedding: view('float32', 1)}},
    /^mobile-sam-node.*output.embedding.*64 rows/
  );
  refuse({weights: {}}, /^mobile-sam-node.*weights.image_encoder.patch_embed.*packed float32/);
});

it('refuses invalid prompts, unsupported context, output aliases and malformed certificates', () => {
  const {decode, view} = fixture();
  const refuse = (override: Partial<GPUImageSegmentAnythingDecodeProps>, message: RegExp) =>
    expect(() => new GPUImageSegmentAnything({...decode, ...override})).toThrow(message);
  refuse({points: undefined, box: undefined}, /^mobile-sam-node.*points or box.*one prompt/);
  refuse({points: {...decode.points, count: 33}}, /^mobile-sam-node.*points.count.*32/);
  refuse(
    {points: {...decode.points, coordinates: view('float32', 1)}},
    /^mobile-sam-node.*points.coordinates.*4 rows/
  );
  refuse(
    {points: {...decode.points, labels: view('uint32', 3)}},
    /^mobile-sam-node.*points.labels.*2 rows/
  );
  refuse({box: view('float32', 3)}, /^mobile-sam-node box.*4 rows/);
  refuse({multimask: 1 as unknown as boolean}, /^mobile-sam-node multimask.*boolean/);
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
    /^mobile-sam-node.*longitude-latitude/
  );
  refuse(
    {output: {...decode.output, iou: view('float32', 1)}},
    /^mobile-sam-node.*output.iou.*3 rows/
  );
  refuse(
    {output: {...decode.output, lowResolutionLogits: view('float32', 1)}},
    /^mobile-sam-node.*output.lowResolutionLogits.*192 rows/
  );
  refuse(
    {output: {...decode.output, maskLogits: view('float32', 1)}},
    /^mobile-sam-node.*output.maskLogits.*627 rows/
  );
  refuse(
    {output: {...decode.output, promptEmbedding: view('float32', 1)}},
    /^mobile-sam-node.*output.promptEmbedding.*144 rows/
  );
  refuse(
    {inputStatus: {complete: view('uint32', 2)}},
    /^mobile-sam-node.*inputStatus.complete.*1 rows/
  );
  refuse(
    {
      output: {
        ...decode.output,
        status: {
          ...decode.output.status,
          overflow: view('uint32', 1)
        } as typeof decode.output.status
      }
    },
    /^mobile-sam-node.*output.status.overflow.*complete/
  );
  refuse(
    {output: {...decode.output, status: decode.inputStatus}},
    /^mobile-sam-node.*output.status.complete.*inputStatus.complete/
  );
});

it('preflights storage limits at construction before adding scratch or nodes', () => {
  const context = fixture();
  Object.defineProperty(context.device.limits, 'maxStorageBufferBindingSize', {value: 2048});
  const before = getAuditResourceCounts(context);
  expect(() => new GPUImageSegmentAnything(context.encode)).toThrow(
    /^mobile-sam-node.*preprocessed.*one binding.*limit 2048/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('includes luma.gl storage-binding prefixes at construction on 64-byte-aligned devices', () => {
  const {decode, device, graph, buffer} = fixture();
  const [name, weight] = Object.entries(decode.weights)
    .filter(([group]) => group.startsWith('mask_decoder') || group === 'prompt_encoder')
    .sort(([, left], [, right]) => right.length - left.length)[0];
  const length = weight.length;
  const payload = length * 4;
  const prefix = 64;
  const shifted = graph.createDataView(buffer(payload + prefix), {
    format: 'float32',
    length,
    byteOffset: prefix
  });
  const options = {...decode, weights: {...decode.weights, [name]: shifted}};
  Object.defineProperty(device.limits, 'minStorageBufferOffsetAlignment', {value: prefix});
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: payload + prefix});
  expect(() => new GPUImageSegmentAnything(options)).not.toThrow();
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: payload});
  expect(() => new GPUImageSegmentAnything(options)).toThrow(
    `mobile-sam-node weights.${name} needs ${payload + prefix} bytes in one binding (limit ${payload})`
  );
});

it.each([
  {},
  {complete: undefined},
  {complete: '  '}
])('rejects a supplied logical certificate without a graph value name (%j)', inputStatus => {
  const {decode} = fixture();
  const options = {
    id: decode.id,
    stage: 'decode',
    device: decode.device,
    grid: decode.grid,
    configuration: decode.configuration,
    embedding: 'embedding',
    box: 'box',
    weights: Object.fromEntries(Object.keys(decode.weights).map(name => [name, name])),
    inputStatus: inputStatus as {complete: string},
    output: {
      lowResolutionLogits: 'low',
      maskLogits: 'masks',
      iou: 'iou',
      status: {complete: 'complete'}
    }
  } satisfies GPUImageSegmentAnythingOperationProps;
  expect(() => new GPUImageSegmentAnythingOperation(options)).toThrow(
    /^mobile-sam-node inputStatus.complete must name a nonempty uint32 graph value/
  );
  expect(
    () =>
      new GPUImageSegmentAnythingOperation({...options, inputStatus: {complete: 'sourceComplete'}})
  ).not.toThrow();
});

it('lowers both stages to bounded parseable WGSL and public MatMul and reductions', () => {
  const {graph, encode, decode} = fixture();
  const first = new GPUImageSegmentAnything(encode);
  const second = new GPUImageSegmentAnything(decode);
  const encodeNodes = first.getCommandNodes(graph);
  const decodeNodes = second.getCommandNodes(graph);
  expect(encodeNodes.length).toBeLessThanOrEqual(first.estimatedCommandNodeCount);
  expect(decodeNodes.length).toBeLessThanOrEqual(second.estimatedCommandNodeCount);
  const kernels = getGPUCommandNodeKernelSources([...encodeNodes, ...decodeNodes]);
  const shaders = kernels.map(kernel => kernel.source);
  expect(kernels.some(kernel => kernel.operation === 'GPUMatMul')).toBe(true);
  expect(kernels.some(kernel => kernel.operation === 'GPUElementwise')).toBe(true);
  expect(kernels.some(kernel => kernel.id.includes('-invalid-image-level-'))).toBe(true);
  expect(shaders.length).toBeGreaterThan(100);
  for (const {id, source} of kernels) {
    expect(new WgslReflect(source).entry.compute).toHaveLength(1);
    expect(findReservedIdentifiers(stripWGSLComments(source)), id).toEqual([]);
  }
  expect(shaders.some(shader => shader.includes('rowDistance') && shader.includes('softmax'))).toBe(
    true
  );
  expect(
    shaders.some(shader => shader.includes('positionalValue') && shader.includes('hasPosition'))
  ).toBe(true);
  expect(new Set([...encodeNodes, ...decodeNodes].map(node => node.id)).size).toBe(
    encodeNodes.length + decodeNodes.length
  );
});

it('preflights and declares every published checkpoint encoder pass at default dimensions', () => {
  const context = createKernelAuditContext('mobile-sam-default');
  const {device, graph, view} = context;
  devices.push(device);
  const configuration = MOBILE_SAM_CONFIGURATION;
  const grid = {width: 1024, height: 1024};
  const program = planMobileSAMEncoder(
    configuration,
    resolveMobileSAMGrid('test', 1024, 1024, 1024),
    [true, true, true]
  );
  const weights = Object.fromEntries(
    [...program.weightGroups].map(([name, tensor]) => [name, view('float32', tensor.length)])
  );
  const pixels = grid.width * grid.height;
  const model = new GPUImageSegmentAnything({
    stage: 'encode',
    device,
    grid,
    weights,
    image: [
      band(view('float32', pixels), view('uint32', pixels)),
      band(view('float32', pixels), view('uint32', pixels)),
      band(view('float32', pixels), view('uint32', pixels))
    ],
    output: {embedding: view('float32', 64 * 64 * 256), status: {complete: view('uint32', 1)}}
  });
  const nodes = model.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(model.estimatedCommandNodeCount);
  expect(nodes.length).toBeGreaterThan(150);
  expect(
    [...program.weightGroups.values()].every(tensor => tensor.length * 4 < 16 * 1024 * 1024)
  ).toBe(true);
});

it.each([
  1024, 64
])('keeps the checkpoint test on canvas %i within the GPU buffer budget', imageSize => {
  const context = createKernelAuditContext('mobile-sam-decode-default');
  const {graph, device} = context;
  devices.push(device);
  const fullCanvas = imageSize === 1024;
  const axis = fullCanvas ? 64 : 48;
  const grid = {width: axis, height: axis};
  const model = {...MOBILE_SAM_CONFIGURATION, imageSize};
  const geometry = resolveMobileSAMGrid('test', axis, axis, imageSize);
  const encoder = fullCanvas
    ? undefined
    : planMobileSAMEncoder(model, geometry, [false, false, false]);
  const program = planMobileSAMDecoder(model, geometry, {
    pointCount: 1,
    box: false,
    multimask: true,
    inputComplete: !fullCanvas,
    promptEmbedding: true
  });
  let serial = 0;
  const port = <Format extends 'float32' | 'uint32'>(format: Format, length: number) => {
    const handle = graph.importBuffer({
      id: `fixture-${serial++}`,
      byteLength: length * 4,
      usage: Buffer.STORAGE
    });
    return graph.createDataView(handle, {format, length});
  };
  const groupEntries = [...(encoder?.weightGroups ?? []), ...program.weightGroups];
  const weights = Object.fromEntries(
    groupEntries.map(([name, tensor]) => [name, port('float32', tensor.length)])
  );
  const sizes = getMobileSAMOutputSizes(grid, 1, false, true, model);
  const embedding = port('float32', sizes.embedding);
  const inputStatus = fullCanvas ? undefined : {complete: port('uint32', 1)};
  if (inputStatus) {
    const rgb = band(port('float32', axis * axis));
    graph.add(
      new GPUImageSegmentAnything({
        stage: 'encode',
        device,
        grid,
        configuration: model,
        weights,
        image: [rgb, rgb, rgb],
        output: {embedding, status: inputStatus}
      })
    );
  }
  graph.add(
    new GPUImageSegmentAnything({
      stage: 'decode',
      device,
      grid,
      configuration: model,
      weights,
      multimask: true,
      embedding,
      inputStatus,
      points: {count: 1, coordinates: port('float32', 2), labels: port('uint32', 1)},
      output: {
        lowResolutionLogits: port('float32', sizes.lowResolutionLogits),
        maskLogits: port('float32', sizes.maskLogits),
        iou: port('float32', sizes.iou),
        promptEmbedding: port('float32', sizes.promptEmbedding),
        status: {complete: port('uint32', 1)}
      }
    })
  );
  const kernels = getGPUCommandNodeKernelSources(getDeclaredNodes(context));
  const normalizeShaders = kernels.filter(kernel =>
    kernel.id.includes('-normalize-attention-partitions')
  );
  const mergeShaders = kernels.filter(kernel => kernel.id.includes('-merge-attention'));
  expect(mergeShaders).toHaveLength(fullCanvas ? model.decoderDepth + 1 : 0);
  expect(normalizeShaders).toHaveLength(mergeShaders.length);
  for (const {id, source} of normalizeShaders) {
    expect(new WgslReflect(source).entry.compute).toHaveLength(1);
    expect(findReservedIdentifiers(stripWGSLComments(source)), id).toEqual([]);
    expect(source).toContain('var<storage, read_write> probabilities');
    expect(source).toContain('getPartitionWeight(row, maximum) / sum');
  }
  for (const {id, source} of mergeShaders) {
    expect(new WgslReflect(source).entry.compute).toHaveLength(1);
    expect(findReservedIdentifiers(stripWGSLComments(source)), id).toEqual([]);
    expect(source).toContain('var<storage, read> probabilities');
    expect(source).toContain(
      'probabilities[probabilityBase + partitionIndex] * partial[row + channel]'
    );
  }
  // The null device records the graph allocations without compiling or running GPU code.
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: (props: {id?: string}) => ({id: props.id ?? '', hash: '', destroy() {}})
  });
  const compiled = graph.compile();
  try {
    const {importedBufferBytes, physicalTransientBytes} = compiled.stats;
    expect(importedBufferBytes + physicalTransientBytes).toBeLessThan(64 * 1024 * 1024);
  } finally {
    compiled.destroy();
  }
});

it('plans the same named float32 byte lengths as the synthetic checkpoint packer', () => {
  const {groups} = getSyntheticMobileSAMWeights();
  const planned = getMobileSAMPackedWeightByteLengths(SYNTHETIC_MOBILE_SAM_CONFIGURATION);
  expect(Object.keys(planned)).toContain('prompt_encoder');
  // Gaussian matrix, four point types, not-a-point and no-mask embeddings, each 16 float32 words.
  expect(planned.prompt_encoder).toBe(448);
  expect(planned).toEqual(
    Object.fromEntries(Object.entries(groups).map(([name, values]) => [name, values.byteLength]))
  );
});

it('plans seven prompt tensors of channel width across varied supported configurations', () => {
  let state = 0x8d8431cf;
  for (let index = 0; index < 24; index++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const embeddingChannels = 8 * (1 + ((state >>> 8) % 32));
    // Four heads divide half the width, with at most 64 channels per head.
    const lengths = getMobileSAMPackedWeightByteLengths({
      ...SYNTHETIC_MOBILE_SAM_CONFIGURATION,
      embeddingChannels,
      decoderHeads: 4
    });
    expect(lengths.prompt_encoder).toBe(7 * embeddingChannels * 4);
  }
});

it('refuses malformed checkpoint ranks, offsets and nonfinite or negative batch-norm values', () => {
  const {values, layout} = getSyntheticMobileSAMWeights();
  const name = 'image_encoder.patch_embed.seq.0.c.weight';
  const original = layout.tensors[name];
  const configuration = SYNTHETIC_MOBILE_SAM_CONFIGURATION;
  expect(() =>
    prepareMobileSAMWeights(values, {...layout, elementCount: 0}, configuration)
  ).toThrow(/^image-segment-anything.*elementCount/);
  expect(() =>
    prepareMobileSAMWeights(
      values,
      {
        ...layout,
        tensors: {...layout.tensors, [name]: {...original, shape: [2, 3, 9]}}
      },
      configuration
    )
  ).toThrow(/^image-segment-anything.*patch_embed.seq.0.c.weight.shape.*2, 3, 3, 3/);
  expect(() =>
    prepareMobileSAMWeights(
      values,
      {
        ...layout,
        tensors: {...layout.tensors, [name]: {...original, offset: -1}}
      },
      configuration
    )
  ).toThrow(/^image-segment-anything.*patch_embed.seq.0.c.weight.offset/);
  const variance = layout.tensors['image_encoder.patch_embed.seq.0.bn.running_var'].offset;
  values[variance] = -1;
  expect(() => prepareMobileSAMWeights(values, layout, configuration)).toThrow(
    /^image-segment-anything.*running_var.*nonnegative/
  );
  values[variance] = NaN;
  expect(() => prepareMobileSAMWeights(values, layout, configuration)).toThrow(
    /^image-segment-anything.*running_var.*finite/
  );
});

it('captures nested grid, configuration, prompt and weight bindings before graph declaration', () => {
  const {decode, graph} = fixture();
  const configuration = {
    ...decode.configuration,
    stages: decode.configuration.stages.map(stage => ({
      ...stage
    })) as unknown as typeof decode.configuration.stages
  };
  const weights = {...decode.weights};
  const options = {...decode, configuration, weights, output: {...decode.output}};
  const model = new GPUImageSegmentAnything(options);
  options.grid.width = 1025;
  options.configuration.imageSize = 16;
  options.points.count = 0;
  delete weights['prompt_encoder'];
  options.output.status = {complete: decode.inputStatus.complete};
  const declarations = model.getCommandNodes(graph);
  expect(declarations.length).toBeGreaterThan(100);
  expect(declarations.length).toBeLessThanOrEqual(model.estimatedCommandNodeCount);
});

const checkpointDirectory = process.env['MOBILE_SAM_NODE_CHECKPOINT'];
it.skipIf(!checkpointDirectory)(
  'packs the real checkpoint layout from the staged extracted files',
  () => {
    const directory = checkpointDirectory!;
    const binary = readFileSync(`${directory}/mobile-sam-weights.f32`);
    const layout: MobileSAMCheckpointLayout = JSON.parse(
      readFileSync(`${directory}/mobile-sam-layout.json`, 'utf8')
    );
    const values = new Float32Array(new Uint8Array(binary).buffer);
    const groups = prepareMobileSAMWeights(values, layout);
    expect(Object.keys(groups)).toHaveLength(11);
    expect(Object.values(groups).reduce((total, group) => total + group.length, 0)).toBeGreaterThan(
      9_700_000
    );
  }
);
