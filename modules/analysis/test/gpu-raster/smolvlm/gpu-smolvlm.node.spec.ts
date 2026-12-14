// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, Texture} from '@luma.gl/core';
import {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createHash} from 'node:crypto';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {buildSmolVLMPrompt, BytePairTokenizer} from '@luma-contributors/analysis/analysis-core';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUSmolVLM,
  GPUSmolVLMDecodeStep,
  getSmolVLMWeightShapes,
  loadSmolVLMWeights,
  SMOLVLM_256M_INSTRUCT,
  type GPUSmolVLMOutput,
  type GPUSmolVLMProps,
  type GPUSmolVLMTensorTile,
  type SmolVLMModel
} from '../../../src/raster-analysis/smolvlm/index';
import {resolveSmolVLMProps} from '../../../src/raster-analysis/smolvlm/gpu-smolvlm';
import {isSamplerPrimitiveDispatch} from '../../../src/analysis-core/neural-kernels/decode/sampler-dispatch';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {GPU_MAXIMUM_COMMAND_NODE_COUNT} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {makeDecodeScoreProbe} from '../../analysis-core/neural-kernels-decode/decode-score-probe';
import {
  createContinuationViews,
  createTinyWeights,
  getPrefillAttentionRows,
  makeWeightFixture,
  MAXIMUM_NEW_TOKENS,
  TINY_MODEL,
  TINY_PROMPT
} from './smolvlm-fixtures';
import {
  referenceAttention,
  referenceGeneration,
  referenceRotate,
  referenceShuffle
} from './smolvlm-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(model: SmolVLMModel = TINY_MODEL) {
  const context = createKernelAuditContext('smolvlm');
  const {device, view} = context;
  devices.push(device);
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const tile = (): GPUSmolVLMTensorTile => ({
    tensor: view('float32', 3 * model.imageSize ** 2),
    validity: view('uint32', model.imageSize ** 2),
    status: {complete: view('uint32', 1)}
  });
  const tensors = new Map(
    Object.entries(getSmolVLMWeightShapes(model)).map(
      ([name, shape]) =>
        [
          name,
          view(
            'float32',
            shape.reduce((size, dimension) => size * dimension, 1),
            name
          )
        ] as const
    )
  );
  const props: GPUSmolVLMProps = {
    id: 'smolvlm-fixture',
    device,
    model: {...model},
    weights: {tensors},
    tiles: [tile(), tile()],
    prompt: new Uint32Array(TINY_PROMPT),
    maximumNewTokens: MAXIMUM_NEW_TOKENS,
    output: {
      tokenIds: view('uint32', MAXIMUM_NEW_TOKENS),
      status: {
        count: view('uint32', 1),
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        weightMismatch: view('uint32', 1)
      }
    }
  };
  return {...context, props, tensors};
}

it('checks the float64 oracle with hand-derived patch order, rotation, attention and EOS', () => {
  expect(
    referenceShuffle(
      Array.from({length: 16}, (_, index) => [index, -index - 1]),
      4,
      2
    )
  ).toEqual([
    [0, -1, 1, -2, 4, -5, 5, -6],
    [2, -3, 3, -4, 6, -7, 7, -8],
    [8, -9, 9, -10, 12, -13, 13, -14],
    [10, -11, 11, -12, 14, -15, 15, -16]
  ]);
  const rotated = referenceRotate([1, 2, 3, 4], Math.PI / 2, 1);
  for (const [index, expected] of [-3, -4, 1, 2].entries()) {
    expect(rotated[index]).toBeCloseTo(expected, 14);
  }
  expect(
    referenceAttention(
      [0, 0],
      [
        [2, 1],
        [-4, 7]
      ],
      [
        [1, 5],
        [7, -1]
      ]
    )
  ).toEqual([4, 2]);
  expect(referenceAttention([1], [[0], [Math.log(3)]], [[0], [8]])[0]).toBeCloseTo(6, 14);
  const weights = createTinyWeights(19);
  weights.get('lm_head.weight')!.fill(0);
  expect(referenceGeneration(TINY_MODEL, weights, Uint32Array.of(1, 2), [], 3)).toEqual({
    tokens: [0],
    margins: [0],
    ended: true
  });
});

it('preserves the 256M checkpoint dimensions and preflights weight bindings before upload', () => {
  const shapes = getSmolVLMWeightShapes();
  // All 471 names and ordered axes from the released BF16 safetensors header at
  // HuggingFaceTB/SmolVLM-256M-Instruct@d039ab0d4b9311b617e8ffec1d06c8464364aeb3.
  // Hash the lexicographically sorted JSON [name, shape] pairs without whitespace.
  const inventory = Object.keys(shapes)
    .sort()
    .map(name => [name, shapes[name]]);
  expect(inventory).toHaveLength(471);
  expect(createHash('sha256').update(JSON.stringify(inventory)).digest('hex')).toBe(
    'a28cc5d186dd52457199c07b125639bee5ffaa4dec515b50e3ef1e60849067c7'
  );
  expect(shapes['model.vision_model.embeddings.patch_embedding.weight']).toEqual([768, 3, 16, 16]);
  expect(shapes['model.connector.modality_projection.proj.weight']).toEqual([576, 12288]);
  expect(shapes['model.text_model.layers.29.self_attn.k_proj.weight']).toEqual([192, 576]);
  expect(shapes['model.text_model.layers.29.self_attn.q_proj.weight']).toEqual([576, 576]);
  expect(shapes['lm_head.weight']).toEqual([49280, 576]);
  expect(SMOLVLM_256M_INSTRUCT.endTokenIds).toEqual([49279]);

  const context = fixture();
  const checkpoint = makeWeightFixture(createTinyWeights(19));
  const before = getAuditResourceCounts(context);
  Object.defineProperty(context.device.limits, 'maxStorageBufferBindingSize', {value: 128});
  expect(() => loadSmolVLMWeights(context.graph, [checkpoint], TINY_MODEL, 'load-fixture')).toThrow(
    /^load-fixture.*weights\.model\.vision_model\.embeddings\.patch_embedding\.weight/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('refuses an oversized attention summary before registering scratch', () => {
  const context = fixture({
    ...TINY_MODEL,
    maximumPositionCount: 2048,
    headWidth: 128,
    queryHeadCount: 1,
    keyValueHeadCount: 1
  });
  Object.defineProperties(context.device.limits, {
    maxComputeWorkgroupStorageSize: {value: 16 * 1024},
    maxStorageBufferBindingSize: {value: 128 * 1024 ** 2}
  });
  const props = {
    ...context.props,
    tiles: [],
    prompt: new Uint32Array(2048).fill(1),
    maximumNewTokens: 1,
    output: {...context.props.output, tokenIds: context.view('uint32', 1)}
  };
  const before = getAuditResourceCounts(context);
  expect(() => new GPUSmolVLM(props)).toThrow(
    /^smolvlm-fixture.*prompt.*attention summary scratch.*147021824/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it.each([
  {route: 'grouped', queryHeadCount: 1, suffix: '-prefill-attention-compute'},
  {route: 'per-head', queryHeadCount: 13, suffix: '-prefill-attention-head-compute'}
])('retains the half-unit logit at the second position of $route SmolVLM prefill', ({
  queryHeadCount,
  suffix
}) => {
  const model = {...TINY_MODEL, queryHeadCount, keyValueHeadCount: 1, textLayerCount: 1};
  const {graph, props, view} = fixture(model);
  const nodes = new GPUSmolVLM({
    ...props,
    tiles: [],
    prompt: Uint32Array.of(1, 2),
    maximumNewTokens: 1,
    output: {...props.output, tokenIds: view('uint32', 1)}
  }).getCommandNodes(graph);
  const scorers = nodes.filter(node => node.id.endsWith(suffix));
  expect(scorers).toHaveLength(queryHeadCount);
  const [kernel] = getGPUCommandNodeKernelSources([scorers[0]]);
  const run = makeDecodeScoreProbe(kernel.source, 1, 4);
  // These are the projected, rotated Q and K at the scorer's input. Both
  // keys are visible at position 1, so 2²⁴ − 2²⁴ + 1 scales to 1/2.
  expect(run([4096, 4096, 1, 0], [0, 0, 0, 0, 4096, -4096, 1, 0])).toEqual([0, 1, 0.5, 1]);
});

it('captures the per-head prefill permutation output in position-major order', () => {
  const model = {...TINY_MODEL, headWidth: 66, textWidth: 4, textLayerCount: 1};
  const {graph, props, view} = fixture(model);
  recordWGSLKernelNodes(graph);
  const nodes = new GPUSmolVLM({
    ...props,
    maximumNewTokens: 1,
    prompt: Uint32Array.of(1, 2),
    tiles: [],
    output: {...props.output, tokenIds: view('uint32', 1)}
  }).getCommandNodes(graph);
  const destination = getPrefillAttentionRows(nodes);
  const headKernels = nodes
    .filter(node => node.id.endsWith('-prefill-attention-head-compute'))
    .map(node => getWGSLKernelNodeRecord(graph, node.id)!);
  expect(headKernels).toHaveLength(4);
  const bindingOffsets = (name: string) =>
    headKernels.map(
      kernel => kernel.bindings.find(binding => binding.name === name)!.view.byteOffset
    );
  // Two positions × 66 channels × four bytes per head. Each pair of query heads
  // reads the same K/V head, then writes different slices of the attention tensor.
  expect(bindingOffsets('query')).toEqual([0, 528, 1056, 1584]);
  expect(bindingOffsets('key')).toEqual([0, 0, 528, 528]);
  expect(bindingOffsets('inputValues')).toEqual([0, 0, 528, 528]);
  expect(bindingOffsets('destination')).toEqual([0, 528, 1056, 1584]);

  const writer = nodes.find(node => node.id.endsWith('-text-attention-rows'))!;
  const kernel = getWGSLKernelNodeRecord(graph, writer.id)!;
  const [sourceBinding, destinationBinding] = kernel.bindings;
  expect(sourceBinding.access).toBe('read');
  expect(destinationBinding.access).toBe('read_write');
  expect(destinationBinding.view).toBe(destination);
  expect(destination.length).toBe(528);

  // Distinct heads, positions and channels identify every element before and after
  // permutation. The interpreter runs the production body one index at a time.
  const headMajor = Float32Array.from(
    [10, 300, -40, -500, 70, 600, -80, -700].flatMap(base =>
      Array.from({length: 66}, (_, channel) => base + channel / 8)
    )
  );
  const positionMajor = Float32Array.from(
    [10, -40, 70, -80, 300, -500, 600, -700].flatMap(base =>
      Array.from({length: 66}, (_, channel) => base + channel / 8)
    )
  );
  const actual = new Float32Array(528).fill(NaN);
  const shader = /* wgsl */ `
    @group(0) @binding(0) var<storage, read> inputValues: array<f32>;
    @group(0) @binding(1) var<storage, read_write> values: array<f32>;
    const inputValuesOffset = 0u;
    const valuesOffset = 0u;
    @compute @workgroup_size(1, 1, 1)
    fn main(@builtin(workgroup_id) group: vec3u) {
      let index = group.x;
      ${kernel.body}
    }`;
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', [528, 1, 1], {
    0: {0: headMajor, 1: actual}
  });
  expect(actual).toEqual(positionMajor);
});

it('refuses every missing required status destination on the mismatch route', () => {
  const context = fixture();
  const before = getAuditResourceCounts(context);
  for (const name of Object.keys(
    context.props.output.status
  ) as (keyof GPUSmolVLMOutput['status'])[]) {
    const status: Partial<GPUSmolVLMOutput['status']> = {...context.props.output.status};
    delete status[name];
    expect(
      () =>
        new GPUSmolVLM({
          ...context.props,
          weights: {mismatch: ['unavailable']},
          output: {...context.props.output, status: status as GPUSmolVLMOutput['status']}
        })
    ).toThrow(new RegExp(`^smolvlm-fixture.*output\\.status\\.${name}.*packed view`));
  }
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it.each([
  false,
  true
])('declares the one-token and two-token boundary with sampling=%s', sampled => {
  for (const maximumNewTokens of [1, 2]) {
    const {props, graph, view} = fixture();
    const contributor = new GPUSmolVLM({
      ...props,
      prompt: Uint32Array.of(1, 3),
      tiles: [],
      maximumNewTokens,
      output: {...props.output, tokenIds: view('uint32', maximumNewTokens)},
      sampling: sampled ? {parameters: view('uint32', 8)} : undefined
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(() => graph.add(nodes)).not.toThrow();
    const decode = nodes.filter(
      node => node.id.endsWith('-round-1') && !node.id.includes('record-token')
    );
    const copies = nodes.filter(node => node.type === 'copy');
    if (maximumNewTokens === 1) {
      expect(decode).toEqual([]);
      expect(copies).toEqual([]);
      continue;
    }
    expect(decode.some(node => node.id.includes('generated-token-embedding'))).toBe(true);
    const [upload] = copies;
    expect(copies).toHaveLength(1);
    expect(upload.id).toMatch(/-upload-sampler-geometry$/);
    expect(upload.workload?.commandCount).toBe(1);
    expect(upload.workload?.readByteLength).toBeGreaterThan(0);
    expect(upload.workload?.writeByteLength).toBe(upload.workload?.readByteLength);
    const publications = nodes.filter(node => node.id.includes('-record-token'));
    expect(publications).toHaveLength(2);
    const primitive = decode.find(
      node =>
        isSamplerPrimitiveDispatch(node) &&
        node.id.includes(sampled ? '-histogram' : '-internal-reduce-level-0')
    );
    if (primitive?.type !== 'compute') throw new Error('expected a delegated sampler compute leaf');
    for (const node of decode) {
      if (isSamplerPrimitiveDispatch(node)) {
        expect(node.workload?.commandCount, node.id).toBe(1);
        expect(
          node.resources?.flatMap(resource =>
            'buffer' in resource &&
            resource.buffer instanceof GraphDataView &&
            resource.buffer.buffer.id.endsWith('-internal-decode-dispatch')
              ? [resource.usage]
              : []
          ),
          node.id
        ).toEqual(['indirect']);
      } else {
        expect(node.condition?.source, node.id).toBe('gpu');
      }
    }
    for (const node of publications) {
      expect(node.workload?.commandCount).toBe(1);
      expect(node.workload?.readByteLength).toBeGreaterThanOrEqual(
        upload.workload!.writeByteLength!
      );
      expect(node.workload?.writeByteLength).toBeGreaterThanOrEqual(
        upload.workload!.writeByteLength! - 4
      );
    }
  }
});

it('plans a 32-token continuation for one prepared 512-pixel tile and the released 30-layer decoder', () => {
  const model = SMOLVLM_256M_INSTRUCT;
  const initial = fixture(model);
  const stepGraph = new GPUCommandGraph(initial.device);
  const totalNewTokens = 32;
  const prompt = new Uint32Array(65).fill(model.imageTokenId);
  prompt[64] = 1;
  const capacity = prompt.length + totalNewTokens - 1;
  function imported<Format extends 'float32' | 'uint32'>(
    graph: GPUCommandGraph,
    name: string,
    format: Format,
    length: number
  ) {
    return graph.createDataView(
      graph.importBuffer({id: name, byteLength: length * 4, usage: Buffer.STORAGE}),
      {format, length}
    );
  }
  function stateViews(graph: GPUCommandGraph) {
    return createContinuationViews(model, capacity, (name, format, length) =>
      imported(graph, name, format, length)
    );
  }
  function weightViews(graph: GPUCommandGraph) {
    return {
      tensors: new Map(
        [...initial.tensors].map(
          ([name, view]) => [name, imported(graph, name, 'float32', view.length)] as const
        )
      )
    };
  }
  const initialState = stateViews(initial.graph);
  const props: GPUSmolVLMProps = {
    device: initial.device,
    model,
    prompt,
    tiles: [initial.props.tiles[0]],
    continuation: initialState,
    weights: weightViews(initial.graph),
    output: {...initial.props.output, tokenIds: initial.view('uint32', 1)}
  };
  const tooLarge = {
    ...props,
    maximumNewTokens: totalNewTokens,
    output: {...props.output, tokenIds: initial.view('uint32', totalNewTokens)}
  };
  expect(() => new GPUSmolVLM(tooLarge)).toThrow(
    /maximumNewTokens for this prompt and tile configuration.*1.*12/
  );
  const prefill = new GPUSmolVLM(props);
  const prefillNodes = prefill.getCommandNodes(initial.graph);
  expect(prefillNodes.length).toBeLessThanOrEqual(prefill.estimatedCommandNodeCount);
  expect(prefill.estimatedCommandNodeCount).toBeLessThanOrEqual(GPU_MAXIMUM_COMMAND_NODE_COUNT);
  expect(
    prefillNodes.filter(
      node => node.id.includes('patch-convolution') && node.id.endsWith('-compute')
    )
  ).toHaveLength(1);
  expect(prefillNodes.filter(node => node.id.endsWith('-reset-cache'))).toHaveLength(30);
  expect(prefillNodes.some(node => node.id.endsWith('-round-1'))).toBe(false);
  const stepState = stateViews(stepGraph);
  const status = (name: string) => imported(stepGraph, name, 'uint32', 1);
  const step = new GPUSmolVLMDecodeStep({
    device: initial.device,
    model,
    continuation: stepState,
    weights: weightViews(stepGraph),
    output: {
      tokenIds: status('next-token'),
      status: {
        count: status('count'),
        complete: status('complete'),
        converged: status('converged'),
        iterationLimitReached: status('iteration-limit-reached'),
        weightMismatch: status('weight-mismatch')
      }
    }
  });
  expect(stepState.capacity).toBe(96);
  expect(stepState.layers).toHaveLength(30);
  expect(stepState.layers[29].key.length).toBe(3 * 96 * 64);
  const nodes = step.getCommandNodes(stepGraph);
  expect(nodes.length).toBeLessThanOrEqual(step.estimatedCommandNodeCount);
  expect(step.estimatedCommandNodeCount).toBeLessThanOrEqual(GPU_MAXIMUM_COMMAND_NODE_COUNT);
  expect(
    nodes.some(
      node => node.id.includes('generated-token-embedding') && node.condition?.source === 'gpu'
    )
  ).toBe(true);
  expect(
    nodes.some(node => /patch-convolution|reset-cache|interleave-image-and-text/.test(node.id))
  ).toBe(false);
  expect(step.getCommandNodes(stepGraph)).toBe(nodes);
});

it('requires packed prepared float32 tiles with both validity and completeness', () => {
  const {props, graph, view} = fixture();
  const good = props.tiles[0];
  const previousTexturePort = {
    view: graph.createTextureView(
      graph.importTexture({
        id: 'legacy-texture',
        format: 'rgba8unorm',
        width: 8,
        height: 8,
        usage: Texture.SAMPLE
      })
    )
  };
  expect(
    () =>
      new GPUSmolVLM({
        ...props,
        tiles: [previousTexturePort as unknown as GPUSmolVLMTensorTile, props.tiles[1]]
      })
  ).toThrow(/tiles\[0\]\.tensor.*float32 NCHW/);
  expect(
    () => new GPUSmolVLM({...props, tiles: [{...good, tensor: view('uint32', 96)}, props.tiles[1]]})
  ).toThrow(/tiles\[0\]\.tensor.*float32 NCHW/);
  expect(
    () => new GPUSmolVLM({...props, tiles: [{...good, tensor: view('float32', 1)}, props.tiles[1]]})
  ).toThrow(/tiles\[0\]\.tensor.*192/);
  expect(
    () =>
      new GPUSmolVLM({...props, tiles: [{...good, validity: view('uint32', 1)}, props.tiles[1]]})
  ).toThrow(/tiles\[0\]\.validity.*64/);
  expect(
    () =>
      new GPUSmolVLM({
        ...props,
        tiles: [{...good, status: {} as GPUSmolVLMTensorTile['status']}, props.tiles[1]]
      })
  ).toThrow(/tiles\[0\]\.status\.complete/);
  const nodes = new GPUSmolVLM(props).getCommandNodes(graph);
  expect(nodes.some(node => /resize|normalize-pixels/.test(node.id))).toBe(false);
  for (const input of [good.tensor, good.validity, good.status.complete]) {
    expect(
      nodes.some(node =>
        node.resources?.some(resource => 'buffer' in resource && resource.buffer === input)
      )
    ).toBe(true);
  }
});

it('validates model shape and primary ports before declaring any nodes', () => {
  const {props, graph, view} = fixture();
  expect(() => new GPUSmolVLM({...props, maximumNewTokens: 0})).toThrow(
    /^smolvlm-fixture.*maximumNewTokens.*1.*32/
  );
  expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, scaleFactor: 3}})).toThrow(
    /^smolvlm-fixture.*model\.scaleFactor must divide/
  );
  expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, visionHeadCount: 3}})).toThrow(
    /^smolvlm-fixture.*model\.visionHeadCount must divide/
  );
  expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, keyValueHeadCount: 3}})).toThrow(
    /^smolvlm-fixture.*model\.keyValueHeadCount must divide/
  );
  expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, headWidth: 3}})).toThrow(
    /^smolvlm-fixture.*model\.headWidth must be even/
  );
  expect(
    () => new GPUSmolVLM({...props, model: {...TINY_MODEL, maximumPositionCount: 11}})
  ).toThrow(/^smolvlm-fixture.*prompt token count/);
  expect(() => new GPUSmolVLM({...props, prompt: Uint32Array.of(19)})).toThrow(
    /^smolvlm-fixture.*prompt token 0.*18/
  );
  expect(() => new GPUSmolVLM({...props, prompt: Uint32Array.of(2)})).toThrow(
    /^smolvlm-fixture.*prompt image slot count.*8/
  );
  expect(
    () => new GPUSmolVLM({...props, output: {...props.output, tokenIds: view('uint32', 2)}})
  ).toThrow(/^smolvlm-fixture.*output\.tokenIds.*4/);
  expect(
    () =>
      new GPUSmolVLM({
        ...props,
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            complete: props.output.status.count
          }
        }
      })
  ).toThrow(/^smolvlm-fixture.*output\.status\.(count|complete)/);
  expect(() => new GPUSmolVLM({...props, sampling: {parameters: view('uint32', 7)}})).toThrow(
    /^smolvlm-fixture.*sampling\.parameters.*8/
  );
  expect(() => new GPUSmolVLM(props).getCommandNodes(new GPUCommandGraph(graph.device))).toThrow(
    /^smolvlm-fixture.*graph must own/
  );
});

it('names model limits before registering resources and accepts the exact prompt cap', () => {
  const context = fixture();
  const {props, view} = context;
  const before = getAuditResourceCounts(context);
  const limits = {
    imageSize: 512,
    patchSize: 32,
    scaleFactor: 4,
    visionWidth: 1024,
    visionHeadCount: 16,
    visionLayerCount: 12,
    visionIntermediateWidth: 4096,
    textWidth: 1024,
    queryHeadCount: 16,
    keyValueHeadCount: 16,
    headWidth: 128,
    textLayerCount: 32,
    textIntermediateWidth: 4096,
    vocabularySize: 65535,
    maximumPositionCount: 8192
  };
  for (const [prop, maximum] of Object.entries(limits)) {
    for (const value of [0, maximum + 1, Infinity]) {
      expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, [prop]: value}})).toThrow(
        `smolvlm-fixture model.${prop} must be an integer in [1, ${maximum}]`
      );
    }
  }
  for (const prop of ['visionEpsilon', 'textEpsilon', 'rotaryTheta'] as const) {
    for (const value of [0, -1, NaN, Infinity]) {
      const minimum = prop === 'rotaryTheta' ? 1 : 2 ** -126;
      expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, [prop]: value}})).toThrow(
        `smolvlm-fixture model.${prop} must be a finite number in [${minimum}, Infinity]`
      );
    }
  }
  for (const [model, message] of [
    [
      {imageSize: 33, patchSize: 1},
      'model.imageSize / model.patchSize must be an integer in [1, 32]'
    ],
    [
      {visionWidth: 260},
      'model.visionWidth / model.visionHeadCount must be an integer in [1, 128]'
    ],
    [
      {imageSize: 32, patchSize: 1, scaleFactor: 1},
      'model image slots per tile must be an integer in [1, 256]'
    ],
    [{imageTokenId: 19}, 'model.imageTokenId must be an integer in [0, 18]'],
    [{endTokenIds: []}, 'model.endTokenIds.length must be an integer in [1, 8]'],
    [{endTokenIds: [0, 19]}, 'model.endTokenIds[1] must be an integer in [0, 18]']
  ] as const) {
    expect(() => new GPUSmolVLM({...props, model: {...TINY_MODEL, ...model}})).toThrow(
      `smolvlm-fixture ${message}`
    );
  }
  expect(getAuditResourceCounts(context)).toEqual(before);
  const textOnly = {
    ...props,
    maximumNewTokens: 1,
    model: {...TINY_MODEL, maximumPositionCount: 8192},
    tiles: [],
    output: {...props.output, tokenIds: view('uint32', 1)},
    weights: {mismatch: ['deliberately absent weights']}
  };
  expect(() => new GPUSmolVLM({...textOnly, prompt: new Uint32Array(2048).fill(1)})).not.toThrow();
  for (const length of [0, 2049]) {
    expect(() => new GPUSmolVLM({...textOnly, prompt: new Uint32Array(length).fill(1)})).toThrow(
      'smolvlm-fixture prompt token count must be an integer in [1, 2048]'
    );
  }
  expect(
    () =>
      new GPUSmolVLM({
        ...textOnly,
        prompt: Uint32Array.of(1),
        tiles: Array<GPUSmolVLMTensorTile>(33).fill(props.tiles[0])
      })
  ).toThrow('smolvlm-fixture tiles.length must be an integer in [0, 32]');
});

it('rejects the global-image ID even when it occurs exactly as often as the image-slot ID', () => {
  const model = {...TINY_MODEL, imageSize: 16, patchSize: 16, scaleFactor: 1};
  const context = fixture(model);
  const {props} = context;
  const pieces = [
    '<|im_start|>',
    'User',
    ':',
    '<fake_token_around_image>',
    '<global-img>',
    '<image>',
    '<end_of_utterance>',
    '\n',
    'Assistant'
  ];
  const tokenizer = new BytePairTokenizer({
    model: {vocab: {':': 2}, merges: []},
    added_tokens: pieces.map((content, id) => ({id, content, normalized: false}))
  });
  const prompt = {tokenizer, messages: [{role: 'user', content: [{type: 'image'}]}]} as const;
  expect(tokenizer.encode(pieces.join('') + ':')).toEqual(
    Uint32Array.of(0, 1, 2, 3, 4, 5, 6, 7, 8, 2)
  );
  const imageProps = {...props, prompt, tiles: [props.tiles[0]]};
  expect(() => new GPUSmolVLM({...imageProps, model: {...model, imageTokenId: 5}})).not.toThrow();
  const before = getAuditResourceCounts(context);
  expect(() => new GPUSmolVLM({...imageProps, model: {...model, imageTokenId: 4}})).toThrow(
    /^smolvlm-fixture.*model\.imageTokenId.*<image>.*5/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it.each([
  [' Describe', ' the', ' tile', '.'],
  [' What', ' color is', ' the boat', '?'],
  [' Count', ' the', ' boats', '.']
])('keeps the ByteLevel prefix space before BPE image slots for %s%s%s%s', (...words) => {
  const model = {...TINY_MODEL, imageTokenId: 261, vocabularySize: 320};
  const {props} = fixture(model);
  const vocab: Record<string, number> = {
    Ġ: 0,
    '<': 1,
    i: 2,
    m: 3,
    a: 4,
    g: 5,
    e: 6,
    '>': 7
  };
  const merges = ['< i', '<i m', '<im a', '<ima g', '<imag e', '<image >'];
  for (const [rank, pair] of merges.entries()) vocab[pair.replace(' ', '')] = 256 + rank;
  const tokenizer = new BytePairTokenizer({
    model: {vocab, merges},
    pre_tokenizer: {type: 'ByteLevel', add_prefix_space: true, use_regex: false},
    added_tokens: [
      '<|im_start|>',
      'User',
      ':',
      ...words,
      '<fake_token_around_image>',
      '<global-img>',
      '<end_of_utterance>\n',
      'Assistant:'
    ].map((content, index) => ({id: 270 + index, content, normalized: false}))
  });
  const messages = [
    {
      role: 'user',
      content: [{type: 'text', text: words.join('').trimStart()}, {type: 'image'}]
    }
  ] as const;
  // ByteLevel inserts the space at row 9. The BPE image tokens start at row 10.
  const expected = Uint32Array.of(
    270,
    271,
    272,
    273,
    274,
    275,
    276,
    277,
    278,
    0,
    261,
    261,
    261,
    261,
    277,
    279,
    280
  );
  const rendered = buildSmolVLMPrompt(messages, {imageTokenCount: 4});
  expect(tokenizer.encodeWithStatus(rendered, {addSpecialTokens: false})).toEqual({
    tokenIds: expected,
    status: {complete: 1, invalidCount: 0}
  });
  const oneTile = {...props, tiles: [props.tiles[0]]};
  const packed = resolveSmolVLMProps({...oneTile, prompt: expected});
  expect(packed.weightMismatch).toBe(false);
  expect(packed.imageOrdinals).toEqual(
    Uint32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 0)
  );
  const chat = resolveSmolVLMProps({...oneTile, prompt: {tokenizer, messages}});
  expect(chat.weightMismatch).toBe(false);
  expect(chat.tokenIds).toEqual(packed.tokenIds);
  expect(chat.imageOrdinals).toEqual(packed.imageOrdinals);
});

it('requires every image ID to originate at its rendered placeholder', () => {
  const model = {...TINY_MODEL, imageSize: 16, patchSize: 16, scaleFactor: 1, imageTokenId: 5};
  const context = fixture(model);
  const {props} = context;
  const marker = '＜ｉｍａｇｅ＞';
  const messages = [
    {
      role: 'user',
      content: [{type: 'image'}, {type: 'text', text: marker}]
    }
  ] as const;
  const makeTokenizer = (absorbPlaceholder: boolean) =>
    new BytePairTokenizer({
      model: {vocab: {':': 2, Ġ: 12}, merges: []},
      normalizer: {type: 'NFKC'},
      added_tokens: [
        ...[
          '<|im_start|>',
          'User',
          ':',
          '<fake_token_around_image>',
          '<global-img>',
          '<image>',
          '<end_of_utterance>',
          '\n',
          'Assistant'
        ].map((content, id) => ({id, content, normalized: id === 5})),
        absorbPlaceholder
          ? {id: 11, content: '<global-img><image>', normalized: false}
          : {id: 10, content: marker, normalized: false}
      ]
    });
  const oneTile = {...props, tiles: [props.tiles[0]]};
  expect(
    () => new GPUSmolVLM({...oneTile, prompt: {tokenizer: makeTokenizer(false), messages}})
  ).not.toThrow();
  const before = getAuditResourceCounts(context);
  const tokenizer = makeTokenizer(true);
  expect(
    tokenizer.encode(
      '<|im_start|>User:<fake_token_around_image><global-img><image>' +
        '<fake_token_around_image>' +
        marker +
        '<end_of_utterance>\nAssistant:'
    )
  ).toEqual(Uint32Array.of(0, 1, 2, 3, 11, 3, 5, 6, 7, 8, 2));
  expect(() => new GPUSmolVLM({...oneTile, prompt: {tokenizer, messages}})).toThrow(
    /^smolvlm-fixture.*prompt.*image slot.*placeholder/
  );
  expect(
    () =>
      new GPUSmolVLM({
        ...oneTile,
        prompt: {tokenizer, messages: [{role: 'user', content: [{type: 'text', text: marker}]}]}
      })
  ).toThrow(/^smolvlm-fixture.*prompt.*image slot.*placeholder/);
  const plainTokenizer = new BytePairTokenizer({
    model: {vocab: {':': 2, Ġ: 12, a: 5}, merges: []},
    added_tokens: ['<|im_start|>', 'User', '<end_of_utterance>', '\n', 'Assistant'].map(
      (content, index) => ({id: 13 + index, content, normalized: false})
    )
  });
  expect(plainTokenizer.getTokenId('<image>')).toBeUndefined();
  expect(
    () =>
      new GPUSmolVLM({
        ...oneTile,
        prompt: {
          tokenizer: plainTokenizer,
          messages: [{role: 'user', content: [{type: 'text', text: 'a'}]}]
        }
      })
  ).toThrow(/^smolvlm-fixture.*prompt.*image slot.*placeholder/);
  expect(getAuditResourceCounts(context)).toEqual(before);
});

function makeStepProps(context: ReturnType<typeof fixture>) {
  const {device, graph, props, view} = context;
  const continuation = createContinuationViews(TINY_MODEL, 3, (name, format, length) =>
    graph.createDataView(
      graph.importBuffer({id: name, byteLength: length * 4, usage: Buffer.STORAGE}),
      {format, length}
    )
  );
  return {
    device,
    model: TINY_MODEL,
    continuation,
    weights: props.weights,
    output: {...props.output, tokenIds: view('uint32', 1)}
  };
}

it('rejects a hole in the continuation layer array at construction', () => {
  const context = fixture();
  const props = makeStepProps(context);
  const layers = new Array<(typeof props.continuation.layers)[number]>(2);
  layers[0] = props.continuation.layers[0];
  const before = getAuditResourceCounts(context);
  expect(
    () => new GPUSmolVLMDecodeStep({...props, continuation: {...props.continuation, layers}})
  ).toThrow(/^smolvlm-decode-step continuation\.layers\[1\] must supply key, values and count/);
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('reports the required size and persistence of caller-owned continuation ports', () => {
  const context = fixture();
  const props = makeStepProps(context);
  const {continuation} = props;
  const assertInvalid = (fields: Partial<typeof continuation>, message: string) => {
    const before = getAuditResourceCounts(context);
    expect(
      () => new GPUSmolVLMDecodeStep({...props, continuation: {...continuation, ...fields}})
    ).toThrow(`smolvlm-decode-step continuation.${message}`);
    expect(getAuditResourceCounts(context)).toEqual(before);
  };
  for (const capacity of [0, 49]) {
    assertInvalid({capacity}, 'capacity must be an integer in [1, 48]');
  }
  assertInvalid(
    {layers: continuation.layers.slice(0, 1)},
    'layers.length must be an integer in [2, 2]'
  );
  const firstLayer = continuation.layers[0];
  for (const name of ['key', 'values', 'count'] as const) {
    const expected = name === 'count' ? 1 : 24;
    const view = context.view(name === 'count' ? 'uint32' : 'float32', name === 'count' ? 2 : 23);
    assertInvalid(
      {layers: [{...firstLayer, [name]: view}, continuation.layers[1]]},
      `layers[0].${name} must have ${expected} rows`
    );
  }
  for (const [prop, expected, format] of [
    ['state', 3, 'uint32'],
    ['position', 1, 'uint32'],
    ['token', 1, 'uint32'],
    ['cosine', 6, 'float32'],
    ['sine', 6, 'float32']
  ] as const) {
    assertInvalid(
      {[prop]: context.view(format, expected + 1)},
      `${prop} must have ${expected} rows`
    );
    assertInvalid(
      {[prop]: context.view(format, expected)},
      `${prop} must be backed by an imported persistent buffer`
    );
  }
});

it('clears health before decode dispatch for inconsistent resident counts', () => {
  const context = fixture();
  const props = makeStepProps(context);
  recordWGSLKernelNodes(context.graph);
  const nodes = new GPUSmolVLMDecodeStep(props).getCommandNodes(context.graph);
  const start = nodes.findIndex(node => node.id.endsWith('-start-step'));
  expect(start).toBeGreaterThanOrEqual(0);
  const controls = nodes.slice(0, start + 1).flatMap(node => {
    const record = getWGSLKernelNodeRecord(context.graph, node.id);
    return record ? [record] : [];
  });
  expect(controls.length).toBeGreaterThan(0);
  for (const {layerCounts, generatedCount, expectedHealth} of [
    {layerCounts: [1, 1], generatedCount: 1, expectedHealth: 1},
    {layerCounts: [1, 0], generatedCount: 1, expectedHealth: 0},
    {layerCounts: [1, 2], generatedCount: 1, expectedHealth: 0},
    {layerCounts: [0, 1], generatedCount: 1, expectedHealth: 0},
    {layerCounts: [1, 1], generatedCount: 0, expectedHealth: 0},
    {layerCounts: [1, 1], generatedCount: 2, expectedHealth: 0},
    {layerCounts: [1, 1], generatedCount: 0xffffffff, expectedHealth: 0}
  ]) {
    const state = Uint32Array.of(generatedCount, 1, 0);
    const accepted = Uint32Array.of(99);
    for (const control of controls) {
      const bindings = Object.fromEntries(
        new WgslReflect(control.source).storage.map(binding => {
          const view = control.bindings.find(candidate => candidate.name === binding.name)?.view;
          const layerIndex = props.continuation.layers.findIndex(
            layer => layer.count.buffer.id === view?.buffer.id
          );
          const data =
            layerIndex >= 0
              ? Uint32Array.of(layerCounts[layerIndex])
              : binding.name === 'state'
                ? state
                : binding.name === 'position' || binding.name === 'token'
                  ? Uint32Array.of(1)
                  : binding.name === 'accepted'
                    ? accepted
                    : new Uint32Array(view?.length ?? 1);
          return [binding.binding, data];
        })
      );
      const source = `
        ${control.source.slice(0, control.source.lastIndexOf('@compute'))}
        @compute @workgroup_size(1, 1, 1)
        fn main() {
          let index = 0u;
          ${control.body}
        }`;
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        control.entryPoint,
        [1, 1, 1],
        {0: bindings},
        {constants: control.constants}
      );
    }
    const label = `cache counts ${layerCounts.join(', ')}, generated count ${generatedCount}`;
    expect(Array.from(state), label).toEqual([generatedCount, expectedHealth, 0]);
    expect(Array.from(accepted), label).toEqual([expectedHealth]);
  }
});

it('publishes mismatch for malformed checkpoints, missing tensors and incorrect tensor lengths', () => {
  const {props, graph, tensors, view} = fixture();
  const malformed = loadSmolVLMWeights(graph, [Uint8Array.of(0)], TINY_MODEL);
  expect(malformed.weights).toHaveProperty('mismatch');
  const missingTensor = new Map(tensors);
  missingTensor.delete('lm_head.weight');
  const shortTensor = new Map(tensors);
  shortTensor.set('lm_head.weight', view('float32', 1));
  for (const weights of [malformed.weights, {tensors: missingTensor}, {tensors: shortTensor}]) {
    const nodes = new GPUSmolVLM({...props, weights}).getCommandNodes(graph);
    expect(nodes).toHaveLength(1);
    expect(getGPUCommandNodeKernelSources(nodes)[0].source).toContain(
      'weightMismatch[weightMismatchOffset] = 1u'
    );
  }
});

it('rejects a serialized transposed connector with the correct byte count', () => {
  const {graph} = fixture();
  const archive = makeWeightFixture(createTinyWeights(19));
  const name = 'model.connector.modality_projection.proj.weight';
  const headerLength = Number(new DataView(archive.buffer).getBigUint64(0, true));
  const header = new TextDecoder().decode(archive.subarray(8, 8 + headerLength));
  // The tiny fixture's connector is [12 text channels, 4 shuffled patches * 8 channels].
  const ordered = `"${name}":{"dtype":"F32","shape":[12,32]`;
  expect(header).toContain(ordered);
  const transposed = header.replace(ordered, `"${name}":{"dtype":"F32","shape":[32,12]`);
  archive.set(new TextEncoder().encode(transposed), 8);
  const result = loadSmolVLMWeights(graph, [archive], TINY_MODEL);
  expect(result.weights).toEqual({
    mismatch: [`weights.${name} must be F16, BF16 or F32 with shape [12, 32]`]
  });
});

it('snapshots construction fields, parses model WGSL and attaches GPU gates across decode rounds', () => {
  const {props, graph, tensors} = fixture();
  const contributor = new GPUSmolVLM(props);
  if (props.prompt instanceof Uint32Array) props.prompt.fill(0);
  tensors.clear();
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  const sources = getGPUCommandNodeKernelSources(nodes);
  const modelKernels = sources.filter(({id}) =>
    /pixel-shuffle|interleave-image-and-text|prefill-causal-mask|record-token|check-tile-validity/.test(
      id
    )
  );
  expect(modelKernels).toHaveLength(10);
  for (const {id, source} of modelKernels) expect(() => new WgslReflect(source), id).not.toThrow();
  const decodeNodes = nodes.filter(node => node.id.includes('generated-token-embedding'));
  expect(decodeNodes).toHaveLength(MAXIMUM_NEW_TOKENS - 1);
  for (const node of decodeNodes) expect(node.condition?.source).toBe('gpu');
  expect(sources.find(({id}) => id.includes('interleave-image-and-text'))?.source).toContain(
    '1u, 18u, 18u, 18u, 18u, 3u'
  );
});
