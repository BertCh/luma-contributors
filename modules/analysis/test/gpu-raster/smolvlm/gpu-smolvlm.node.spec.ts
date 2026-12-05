// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, Texture} from '@luma.gl/core';
import {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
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
import {isSamplerPrimitiveDispatch} from '../../../src/analysis-core/neural-kernels/decode/sampler-dispatch';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {GPU_MAXIMUM_COMMAND_NODE_COUNT} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  createContinuationViews,
  createTinyWeights,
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
  for (let ordinal = 2; ordinal <= totalNewTokens; ordinal++) {
    expect(step.getCommandNodes(stepGraph)).toBe(nodes);
  }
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
