// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  BytePairTokenizer,
  getFlorence2BaseAddedTokens
} from '../../../src/analysis-core/neural-kernels/tokenizer/index';
import {
  decodeFlorence2Boxes,
  encodeFlorence2Prompt,
  FLORENCE2_BASE_MODEL,
  getFlorence2MemoryRowCount,
  getFlorence2TextPointingProposals,
  getFlorence2WeightLayout,
  GPUFlorence2,
  readFlorence2WeightData,
  type GPUFlorence2DecodeProps,
  type GPUFlorence2EncodeProps
} from '../../../src/raster-analysis/florence2/index';
import {Florence2Nodes} from '../../../src/raster-analysis/florence2/florence2-nodes';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  makeFlorence2Fixture,
  referenceAttention,
  referenceDecode,
  referenceEncode,
  TINY_IMAGE_SIZE,
  TINY_MODEL
} from './florence2-reference';

function createFlorence2DeclarationContext(id: string) {
  const context = createKernelAuditContext(id);
  Object.assign(context.device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  return context;
}

function makeProps(context: ReturnType<typeof createKernelAuditContext>, buffers: Buffer[]) {
  const {device, graph, view} = context;
  const memory = view('float32', 13 * TINY_MODEL.width);
  const memoryComplete = view('uint32', 1);
  const weights = (stage: 'encode' | 'decode') =>
    Object.fromEntries(
      Object.entries(getFlorence2WeightLayout(stage, TINY_MODEL)).map(([name, shape]) => [
        name,
        view(
          'float32',
          shape.reduce((product, axis) => product * axis, 1)
        )
      ])
    );
  const persistent = (name: string, length: number) => {
    const buffer = device.createBuffer({byteLength: length * 4, usage: Buffer.STORAGE});
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format: 'float32', length});
  };
  const crossAttention = Array.from({length: TINY_MODEL.decoderLayerCount}, (_, layer) => ({
    key: persistent(`cross-key-${layer}`, memory.length),
    values: persistent(`cross-value-${layer}`, memory.length)
  }));
  const encode: GPUFlorence2EncodeProps = {
    id: 'florence-audit',
    stage: 'encode',
    imageSize: TINY_IMAGE_SIZE,
    model: TINY_MODEL,
    device,
    image: {
      tensor: view('float32', 3 * TINY_IMAGE_SIZE ** 2),
      validity: view('uint32', TINY_IMAGE_SIZE ** 2),
      status: {complete: view('uint32', 1)}
    },
    promptTokens: view('uint32', 3),
    weights: weights('encode'),
    output: {memory, crossAttention, status: {complete: memoryComplete}}
  };
  const decode: GPUFlorence2DecodeProps = {
    id: 'florence-decode-audit',
    stage: 'decode',
    model: TINY_MODEL,
    device,
    crossAttention,
    memoryComplete,
    cacheCapacity: 3,
    token: view('uint32', 1),
    position: view('uint32', 1),
    weights: weights('decode'),
    output: {
      logits: view('float32', TINY_MODEL.vocabularySize),
      token: view('uint32', 1),
      status: {complete: view('uint32', 1)},
      cache: Array.from({length: TINY_MODEL.decoderLayerCount}, (_, layer) => ({
        key: persistent(`key-${layer}`, 3 * TINY_MODEL.width),
        values: persistent(`values-${layer}`, 3 * TINY_MODEL.width)
      }))
    }
  };
  return {encode, decode};
}

it('validates image and language sizes, tensor storage, cache shapes and aliasing at construction', () => {
  const context = createKernelAuditContext('florence2');
  const {view, device, graph} = context;
  const buffers: Buffer[] = [];
  try {
    const {encode, decode} = makeProps(context, buffers);
    expect(() => new GPUFlorence2({...encode, imageSize: 769})).toThrow(
      /^florence-audit imageSize.*768/
    );
    expect(
      () => new GPUFlorence2({...encode, model: {...TINY_MODEL, encoderHeadCount: 4}})
    ).toThrow(/^florence-audit model.encoderHeadCount must divide model.width/);
    expect(
      () => new GPUFlorence2({...encode, image: {...encode.image, tensor: view('uint32', 75)}})
    ).toThrow(/^florence-audit image.tensor must be packed.*float32/);
    expect(
      () => new GPUFlorence2({...encode, image: {...encode.image, validity: view('uint32', 24)}})
    ).toThrow(/^florence-audit image.validity.length.*25/);
    expect(
      () =>
        new GPUFlorence2({
          ...encode,
          image: {...encode.image, status: {complete: view('uint32', 2)}}
        })
    ).toThrow(/^florence-audit image.status.complete.length.*1/);
    expect(() => new GPUFlorence2({...encode, promptTokens: view('uint32', 7)})).toThrow(
      /^florence-audit encoder memory row count.*16/
    );
    expect(() => new GPUFlorence2({...encode, weights: {}})).toThrow(
      /^florence-audit weights.language_model.model.shared.weight.0 must supply/
    );
    expect(
      () =>
        new GPUFlorence2({
          ...encode,
          weights: {
            ...encode.weights,
            image_projection: view('float32', 35)
          }
        })
    ).toThrow(/^florence-audit weights.image_projection.length.*36/);
    expect(
      () =>
        new GPUFlorence2({
          ...encode,
          output: {...encode.output, status: {complete: encode.promptTokens}}
        })
    ).toThrow(/^florence-audit output.status.complete.length.*1/);
    expect(() => new GPUFlorence2({...decode, cacheCapacity: 17})).toThrow(
      /^florence-decode-audit cacheCapacity.*16/
    );
    expect(
      () => new GPUFlorence2({...decode, crossAttention: decode.crossAttention.slice(1)})
    ).toThrow(/^florence-decode-audit crossAttention must have 2 layers/);
    expect(
      () =>
        new GPUFlorence2({
          ...decode,
          crossAttention: [
            {...decode.crossAttention[0], values: view('float32', 77)},
            decode.crossAttention[1]
          ]
        })
    ).toThrow(/^florence-decode-audit crossAttention\[0\].values.length.*78/);
    expect(
      () =>
        new GPUFlorence2({
          ...decode,
          crossAttention: [
            {...decode.crossAttention[0], key: view('float32', 78)},
            decode.crossAttention[1]
          ]
        })
    ).toThrow(
      /^florence-decode-audit crossAttention\[0\].key must use a persistent imported buffer/
    );
    expect(() => new GPUFlorence2({...decode, output: {...decode.output, cache: []}})).toThrow(
      /^florence-decode-audit output.cache must have 2 layers/
    );
    const [layer, ...remaining] = decode.output.cache;
    expect(
      () =>
        new GPUFlorence2({
          ...decode,
          output: {...decode.output, cache: [{...layer, key: view('float32', 18)}, ...remaining]}
        })
    ).toThrow(/^florence-decode-audit output.cache\[0\].key must use a persistent imported buffer/);

    const sharedBuffer = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
    buffers.push(sharedBuffer);
    const describe = (id: string) => ({id, byteLength: 512, usage: sharedBuffer.usage});
    const key = graph.createDataView(graph.importBuffer(describe('alias-key'), sharedBuffer), {
      format: 'float32',
      length: 18
    });
    const values = graph.createDataView(graph.importBuffer(describe('alias-value'), sharedBuffer), {
      format: 'float32',
      length: 18,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUFlorence2({
          ...decode,
          output: {...decode.output, cache: [{key, values}, ...remaining]}
        })
    ).toThrow(
      /^florence-decode-audit outputs must not share buffers with inputs: output.cache\[0\].values conflicts with output.cache\[0\].key/
    );
    expect(
      () => new GPUFlorence2({...decode, output: {...decode.output, token: decode.token}})
    ).toThrow(
      /^florence-decode-audit outputs must not share buffers with inputs: output.token conflicts with token/
    );
    expect(
      () =>
        new GPUFlorence2({
          ...decode,
          output: {
            ...decode.output,
            cache: [decode.output.cache[0], decode.output.cache[0]]
          }
        })
    ).toThrow(/^florence-decode-audit output.cache.*aligned binding byte ranges must not overlap/);
  } finally {
    buffers.forEach(buffer => buffer.destroy());
    device.destroy();
  }
});

it('declares bounded graph work and preserves construction snapshots', () => {
  const context = createFlorence2DeclarationContext('florence2');
  const buffers: Buffer[] = [];
  try {
    const {encode, decode} = makeProps(context, buffers);
    const original = encode.output.memory;
    let stageReads = 0;
    const originalStatus = encode.output.status;
    let statusReads = 0;
    Object.defineProperty(encode, 'stage', {get: () => (stageReads++ === 0 ? 'encode' : 'decode')});
    Object.defineProperty(encode.output, 'status', {
      get: () => (statusReads++ === 0 ? originalStatus : undefined)
    });
    const contributor = new GPUFlorence2(encode);
    encode.imageSize = 1;
    encode.output.memory = context.view('float32', 1);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(contributor.memoryRowCount).toBe(13);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(contributor.getCommandNodes(context.graph)).toBe(nodes);
    expect(stageReads).toBe(1);
    expect(statusReads).toBe(1);
    const publication = nodes.find(node => node.id.endsWith('-publish-encoder-memory'));
    const publishedBuffers = publication?.resources?.flatMap(resource =>
      'buffer' in resource ? [resource.buffer] : []
    );
    expect(publishedBuffers).toContain(original);
    expect(publishedBuffers).not.toContain(encode.output.memory);
    const originalDecodeStatus = decode.output.status;
    let decodeStatusReads = 0;
    Object.defineProperty(decode.output, 'status', {
      get: () => (decodeStatusReads++ === 0 ? originalDecodeStatus : undefined)
    });
    const decodeStep = new GPUFlorence2(decode);
    const decodeNodes = decodeStep.getCommandNodes(context.graph);
    expect(decodeStatusReads).toBe(1);
    expect(decodeNodes.length).toBeLessThanOrEqual(decodeStep.estimatedCommandNodeCount);
    const source = getGPUCommandNodeKernelSources(nodes)
      .map(kernel => kernel.source)
      .join('\n');
    expect(source).toContain('windowIndex');
    expect(source).toContain('x < 5u && y < 5u');
    expect(source).toContain('inverseSqrt(f32(25u))');
    expect(source).toContain('erfcValue(-value * 0.7071067811865476)');
    expect(source).toMatch(/bitcast<u32>\(sum\).*atomicAnd/);
    const decoderSource = getGPUCommandNodeKernelSources(decodeNodes)
      .map(kernel => kernel.source)
      .join('\n');
    const projectionWeights = Object.keys(encode.weights).filter(name =>
      /encoder_attn\.[kv]_proj\.weight$/.test(name)
    );
    expect(projectionWeights).toHaveLength(2 * TINY_MODEL.decoderLayerCount);
    expect(projectionWeights.every(name => !(name in decode.weights))).toBe(true);
    expect(nodes.filter(node => node.id.endsWith('-publish-cross-attention'))).toHaveLength(
      projectionWeights.length
    );
    expect(decoderSource).toContain('(absoluteRow + 2u)');
    expect(decoderSource).toContain('head * 3u + oldCount');
  } finally {
    buffers.forEach(buffer => buffer.destroy());
    context.device.destroy();
  }
});

it('declares Florence kernels on a graph with caller parameters', () => {
  const {device} = createKernelAuditContext('florence2-typed');
  try {
    const graph = new GPUCommandGraph<{frame: number}>(device);
    const builder = new Florence2Nodes(graph, 'florence2-typed', {});
    builder.add({
      getCommandNodes(actualGraph) {
        expect(actualGraph).toBe(graph);
        return [];
      }
    });
    expect(builder.nodes.some(node => node.id.endsWith('-accumulate-complete'))).toBe(true);
  } finally {
    device.destroy();
  }
});

it('declares the published 768-pixel encoder on 128 MiB storage bindings without checkpoint payloads', () => {
  const {device, graph, view} = createFlorence2DeclarationContext('florence2-base');
  try {
    expect(device.limits.maxStorageBufferBindingSize).toBe(128 * 1024 ** 2);
    const weights = Object.fromEntries(
      Object.entries(getFlorence2WeightLayout('encode')).map(([name, shape]) => [
        name,
        view(
          'float32',
          shape.reduce((product, axis) => product * axis, 1)
        )
      ])
    );
    const base = new GPUFlorence2({
      device,
      stage: 'encode',
      imageSize: 768,
      weights,
      image: {
        tensor: view('float32', 3 * 768 ** 2),
        validity: view('uint32', 768 ** 2),
        status: {complete: view('uint32', 1)}
      },
      promptTokens: view('uint32', 3),
      output: {
        memory: view('float32', 580 * FLORENCE2_BASE_MODEL.width),
        status: {complete: view('uint32', 1)},
        crossAttention: Array.from({length: FLORENCE2_BASE_MODEL.decoderLayerCount}, () => ({
          key: view('float32', 580 * FLORENCE2_BASE_MODEL.width),
          values: view('float32', 580 * FLORENCE2_BASE_MODEL.width)
        }))
      }
    });
    const nodes = base.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(base.estimatedCommandNodeCount);
    const crops = nodes.filter(node => node.id.endsWith('-crop-windows'));
    expect(crops).toHaveLength(13);
    // 128 MiB / (4 heads × 144 queries × 9 tiles × 35 words × 4 bytes) fits 184 windows.
    const firstStage = getGPUCommandNodeKernelSources(crops.slice(0, 2));
    expect(firstStage[0].source).toContain('localWindow + 0u');
    expect(firstStage[1].source).toContain('localWindow + 184u');
  } finally {
    device.destroy();
  }
});

it('refuses a window whose delegated attention scratch cannot fit before allocating graph resources', () => {
  const context = createKernelAuditContext('florence2-preflight');
  const buffers: Buffer[] = [];
  try {
    const {encode} = makeProps(context, buffers);
    Object.assign(context.device.limits, {maxStorageBufferBindingSize: 1024});
    const before = getAuditResourceCounts(context);
    expect(() =>
      new GPUFlorence2({...encode, model: {...TINY_MODEL, windowSize: 12}}).getCommandNodes(
        context.graph
      )
    ).toThrow(/^florence-audit model.visionStages\[0\].windowAttention attention summary scratch/);
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    buffers.forEach(buffer => buffer.destroy());
    context.device.destroy();
  }
});

it('checks reference softmax and distinguishes two histories at the same decoder position', () => {
  expect(referenceAttention([[0], [0]], [[1], [3]], [[2], [10]], true)).toEqual([[2], [6]]);
  const sigmoid = Math.exp(2) / (1 + Math.exp(2));
  expect(referenceAttention([[1]], [[1], [3]], [[2], [10]])[0][0]).toBeCloseTo(2 + 8 * sigmoid, 13);
  expect(getFlorence2MemoryRowCount(768, 3)).toBe(580);
  const example = makeFlorence2Fixture();
  const memory = referenceEncode(example);
  expect(memory.flat()).toHaveLength(78);
  expect(memory.flat().every(Number.isFinite)).toBe(true);
  const full = referenceDecode(memory, [2, 6], example.weightData).logits;
  const differentHistory = referenceDecode(memory, [5, 6], example.weightData).logits;
  expect(full.every(Number.isFinite)).toBe(true);
  expect(
    Math.max(...full.map((value, index) => Math.abs(value - differentHistory[index])))
  ).toBeGreaterThan(1e-5);
});

it('maps tied checkpoint weights and fills an omitted final logit bias with zeros', () => {
  const shared = 'language_model.model.shared.weight.0';
  const alias = 'language_model.lm_head.weight';
  const logitBias = 'language_model.final_logits_bias';
  // Independent sketch of the two-layer BART fixture's checkpoint. Its position table has
  // 16 public slots and two reserved rows, as in Microsoft's learned-position definition.
  const prefix = 'language_model.model.decoder';
  const checkpoint: Record<string, number[]> = {
    [alias]: [11, 6],
    [`${prefix}.embed_positions.weight`]: [18, 6],
    [`${prefix}.layernorm_embedding.weight`]: [6],
    [`${prefix}.layernorm_embedding.bias`]: [6]
  };
  for (const layer of [0, 1]) {
    const name = `${prefix}.layers.${layer}`;
    for (const attention of ['self_attn', 'encoder_attn']) {
      const projections =
        attention === 'self_attn'
          ? ['q_proj', 'k_proj', 'v_proj', 'out_proj']
          : ['q_proj', 'out_proj'];
      for (const projection of projections) {
        checkpoint[`${name}.${attention}.${projection}.weight`] = [6, 6];
        checkpoint[`${name}.${attention}.${projection}.bias`] = [6];
      }
      checkpoint[`${name}.${attention}_layer_norm.weight`] = [6];
      checkpoint[`${name}.${attention}_layer_norm.bias`] = [6];
    }
    checkpoint[`${name}.fc1.weight`] = [9, 6];
    checkpoint[`${name}.fc1.bias`] = [9];
    checkpoint[`${name}.fc2.weight`] = [6, 9];
    checkpoint[`${name}.fc2.bias`] = [6];
    checkpoint[`${name}.final_layer_norm.weight`] = [6];
    checkpoint[`${name}.final_layer_norm.bias`] = [6];
  }
  const header: Record<string, {dtype: string; shape: readonly number[]; data_offsets: number[]}> =
    {};
  let payloadBytes = 0;
  for (const [name, shape] of Object.entries(checkpoint)) {
    const byteLength = shape.reduce((product, axis) => product * axis, 4);
    header[name] = {dtype: 'F32', shape, data_offsets: [payloadBytes, payloadBytes + byteLength]};
    payloadBytes += byteLength;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const source = new Uint8Array(8 + json.length + payloadBytes);
  source.set(json, 8);
  const data = new DataView(source.buffer);
  data.setBigUint64(0, BigInt(json.length), true);
  const [tableStart, tableEnd] = header[alias].data_offsets;
  for (let offset = tableStart; offset < tableEnd; offset += 4) {
    data.setFloat32(8 + json.length + offset, (offset - tableStart) / 4 - 3, true);
  }
  const tensors = Object.fromEntries(
    Array.from(readFlorence2WeightData(source, 'decode', TINY_MODEL), ({name, values}) => [
      name,
      values
    ])
  );
  expect(tensors[shared].slice(0, 4)).toEqual(Float32Array.of(-3, -2, -1, 0));
  expect(tensors[shared].at(-1)).toBe(62);
  expect(tensors[`${prefix}.embed_positions.weight`]).toHaveLength(108);
  expect(tensors[logitBias]).toEqual(new Float32Array(11));
  expect(Object.keys(tensors).sort()).toEqual(
    [...Object.keys(checkpoint).filter(name => name !== alias), shared, logitBias].sort()
  );
});

it('maps repeated boxes to bin centres using original rectangular image dimensions and preserves a valid prefix', () => {
  const processor = getFlorence2BaseAddedTokens();
  const tokenizer = new BytePairTokenizer({
    model: {type: 'BPE', vocab: {c: 3, a: 4, t: 5, i: 6}, merges: []},
    added_tokens: processor,
    pre_tokenizer: {type: 'ByteLevel', add_prefix_space: false, use_regex: true}
  });
  const first = 50269;
  const rectangle = [0, 100, 9, 200].map(bin => first + bin);
  const second = [100, 0, 200, 999].map(bin => first + bin);
  const generated = [0, 3, 4, 5, ...rectangle, ...second];
  const imageSize = {width: 2000, height: 500};
  const boxes = [
    {phrase: 'cat', box: [0.5, 49.75, 18.5, 99.75]},
    {phrase: 'cat', box: [200.5, -0.25, 400.5, 499.25]}
  ];
  expect(decodeFlorence2Boxes(tokenizer, '<OD>', generated, imageSize)).toEqual({
    boxes,
    status: {complete: 0, invalidCount: 0}
  });
  expect(decodeFlorence2Boxes(tokenizer, '<OD>', [...generated, 2], imageSize)).toEqual({
    boxes,
    status: {complete: 1, invalidCount: 0}
  });
  expect(decodeFlorence2Boxes(tokenizer, '<OD>', [...rectangle, 2], imageSize)).toEqual({
    boxes: [],
    status: {complete: 0, invalidCount: 1}
  });
  const unfinished = [3, 4, 5, ...rectangle, first + 10];
  expect(decodeFlorence2Boxes(tokenizer, '<OD>', unfinished, imageSize)).toEqual({
    boxes: boxes.slice(0, 1),
    status: {complete: 0, invalidCount: 1}
  });
  expect(decodeFlorence2Boxes(tokenizer, '<OD>', [...unfinished, 2], imageSize)).toEqual({
    boxes: [],
    status: {complete: 0, invalidCount: 1}
  });
  expect(
    decodeFlorence2Boxes(tokenizer, '<OD>', [...unfinished, 6, 5, ...second, 2], imageSize)
  ).toEqual({
    boxes: [{...boxes[1], phrase: 'it'}],
    status: {complete: 0, invalidCount: 1}
  });
  const pronoun = [6, 5, ...rectangle, 2];
  expect(decodeFlorence2Boxes(tokenizer, '<OD>', pronoun, imageSize)).toEqual({
    boxes: [{...boxes[0], phrase: 'it'}],
    status: {complete: 1, invalidCount: 0}
  });
  expect(
    decodeFlorence2Boxes(tokenizer, '<CAPTION_TO_PHRASE_GROUNDING>', pronoun, imageSize)
  ).toEqual({
    boxes: [],
    status: {complete: 1, invalidCount: 0}
  });
});

it('dequantizes in tensor coordinates and maps an offset crop back to the source frame', () => {
  const tokenizer = new BytePairTokenizer({
    model: {type: 'BPE', vocab: {c: 3, a: 4, t: 5}, merges: []},
    added_tokens: getFlorence2BaseAddedTokens(),
    pre_tokenizer: {type: 'ByteLevel', add_prefix_space: false, use_regex: true}
  });
  const firstLocation = 50269;
  const generated = [3, 4, 5, ...[500, 100, 900, 300].map(bin => firstLocation + bin), 2];
  const frame = {
    frameIndex: 7,
    timestampMicroseconds: 35000,
    sourceSize: [200, 120],
    tensorSize: [50, 50],
    cropTransform: {
      sourceCrop: {left: 100, top: 20, width: 100, height: 50},
      tensorContent: {left: 0, top: 0, width: 50, height: 50},
      tensorToSource: [2, 1, 100, 20]
    }
  } as const;
  const result = decodeFlorence2Boxes(tokenizer, '<OD>', generated, frame);
  expect(result.status).toEqual({complete: 1, invalidCount: 0});
  expect(result.boxes.map(({phrase}) => phrase)).toEqual(['cat']);
  const expected = [149.55, 24.525, 189.55, 34.525];
  result.boxes[0].box.forEach((position, index) =>
    expect(position).toBeCloseTo(expected[index], 10)
  );
  const fullFrame = decodeFlorence2Boxes(tokenizer, '<OD>', generated, {width: 200, height: 120});
  expect(fullFrame.boxes[0].box[0]).toBeCloseTo(99.6, 10);
  const identity = decodeFlorence2Boxes(tokenizer, '<OD>', generated, {
    tensorSize: [200, 120],
    cropTransform: {tensorToSource: [1, 1, 0, 0]}
  });
  expect(identity).toEqual(fullFrame);
  const proposals = getFlorence2TextPointingProposals(result);
  expect(proposals.status).toEqual(result.status);
  expect(proposals.boxes[0].phrase).toBe('cat');
  proposals.boxes[0].box.forEach((position, index) =>
    expect(position).toBeCloseTo(expected[index] + 0.5, 10)
  );
  expect(() =>
    decodeFlorence2Boxes(tokenizer, '<OD>', generated, {
      tensorSize: frame.tensorSize,
      cropTransform: {tensorToSource: [0, 0, 0, 0]}
    })
  ).toThrow(/^florence2 coordinates.cropTransform.tensorToSource.scaleX must be a finite number/);
});

it('writes exactly one pair of Florence BART prompt boundaries with or without a tokenizer postprocessor', () => {
  const text = 'Locate the objects with category name in the image.';
  const pieces = Array.from({length: 94}, (_, index) => String.fromCharCode(33 + index));
  const bytes = Object.fromEntries([...pieces, 'Ġ'].map((piece, index) => [piece, 10 + index]));
  const configuration = {
    model: {type: 'BPE', vocab: {...bytes, '<s>': 0, '</s>': 2}, merges: []},
    added_tokens: [
      {id: 0, content: '<s>', special: true},
      {id: 2, content: '</s>', special: true}
    ],
    pre_tokenizer: {type: 'ByteLevel', add_prefix_space: false, use_regex: true}
  };
  const raw = new BytePairTokenizer({...configuration, post_processor: null});
  const decorating = new BytePairTokenizer({
    ...configuration,
    post_processor: {
      type: 'RobertaProcessing',
      cls: ['<s>', 0],
      sep: ['</s>', 2]
    }
  });
  const rawEncoding = raw.encodeWithStatus(text);
  expect(rawEncoding.status.complete).toBe(1);
  expect(rawEncoding.tokenIds.includes(0)).toBe(false);
  expect(rawEncoding.tokenIds.includes(2)).toBe(false);
  const expected = {
    tokenIds: Uint32Array.of(0, ...rawEncoding.tokenIds, 2),
    status: {complete: 1, invalidCount: 0}
  };
  expect(encodeFlorence2Prompt(raw, '<OD>')).toEqual(expected);
  expect(encodeFlorence2Prompt(decorating, '<OD>')).toEqual(expected);
  expect(() => encodeFlorence2Prompt(raw, '<CAPTION_TO_PHRASE_GROUNDING>', 'cat </s>')).toThrow(
    /^florence2 prompt body must exclude BART BOS ID 0 and EOS ID 2/
  );

  const incompatible = new BytePairTokenizer({
    ...configuration,
    added_tokens: [],
    model: {...configuration.model, vocab: {...bytes, '<s>': 3, '</s>': 2}}
  });
  expect(() => encodeFlorence2Prompt(incompatible, '<OD>')).toThrow(
    /^florence2 tokenizer must map <s> to BART BOS ID 0/
  );
  const incompatibleEnd = new BytePairTokenizer({
    ...configuration,
    added_tokens: [],
    model: {...configuration.model, vocab: {...bytes, '<s>': 0, '</s>': 3}}
  });
  expect(() => encodeFlorence2Prompt(incompatibleEnd, '<OD>')).toThrow(
    /^florence2 tokenizer must map <\/s> to BART EOS ID 2/
  );
  const unsupported = encodeFlorence2Prompt(raw, '<CAPTION_TO_PHRASE_GROUNDING>', '🐱');
  expect(unsupported.tokenIds[0]).toBe(0);
  expect(unsupported.tokenIds.at(-1)).toBe(2);
  expect(unsupported.status.complete).toBe(0);
});
