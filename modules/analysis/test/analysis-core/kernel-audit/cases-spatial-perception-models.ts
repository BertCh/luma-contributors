// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPUNeuralDecodeAttention,
  GPUNeuralKeyValueCache,
  GPUNeuralMatVec,
  GPUNeuralRMSNorm,
  GPUNeuralSwiGLU,
  GPUNeuralTokenSampling
} from '../../../src/analysis-core/neural-kernels/decode/index';
import {MAXIMUM_DECODE_REDUCTION_WIDTH} from '../../../src/analysis-core/neural-kernels/decode/decode-reduction-wgsl';
import {
  MAXIMUM_DECODE_VOCABULARY_SIZE,
  NEURAL_TOKEN_SAMPLING_PARAMETER_WORDS
} from '../../../src/analysis-core/neural-kernels/decode/neural-decode-parameters';
import {
  FLORENCE2_BASE_MODEL,
  getFlorence2MemoryRowCount,
  getFlorence2WeightLayout,
  GPUFlorence2,
  type GPUFlorence2DecodeProps,
  type GPUFlorence2EncodeProps
} from '../../../src/raster-analysis/florence2/index';
import {FLORENCE2_MAXIMUM_IMAGE_SIZE} from '../../../src/raster-analysis/florence2/florence2-parameters';
import {
  getSmolVLMWeightShapes,
  GPUSmolVLM,
  GPUSmolVLMDecodeStep,
  type GPUSmolVLMOutput,
  type GPUSmolVLMProps
} from '../../../src/raster-analysis/smolvlm/index';
import {
  SMOLVLM_256M_INSTRUCT,
  SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS
} from '../../../src/raster-analysis/smolvlm/smolvlm-parameters';
import {
  TINY_IMAGE_SIZE as FLORENCE_IMAGE_SIZE,
  TINY_MODEL as FLORENCE_MODEL
} from '../../gpu-raster/florence2/florence2-reference';
import {
  createContinuationViews,
  MAXIMUM_NEW_TOKENS,
  TINY_MODEL as SMOLVLM_MODEL,
  TINY_PROMPT
} from '../../gpu-raster/smolvlm/smolvlm-fixtures';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const auditCases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']): void {
  auditCases.push({
    exportName,
    name,
    build: context => {
      Object.assign(context.device.limits, {
        maxBindGroups: 4,
        maxBindingsPerBindGroup: 1000,
        minStorageBufferOffsetAlignment: 256
      });
      build(context);
    }
  });
}

function makeOutput({view}: KernelAuditContext, length: number) {
  return {values: view('float32', length), status: {complete: view('uint32', 1)}};
}

const CACHE_CAPACITY = 257;
const CACHE_HEADS = 2;
const CACHE_HEAD_WIDTH = 4;

function makeCache({view}: KernelAuditContext) {
  const cacheLength = CACHE_CAPACITY * CACHE_HEADS * CACHE_HEAD_WIDTH;
  return {
    capacity: CACHE_CAPACITY,
    keyValueHeadCount: CACHE_HEADS,
    queryWidth: CACHE_HEAD_WIDTH,
    valueWidth: CACHE_HEAD_WIDTH,
    key: view('float32', cacheLength),
    values: view('float32', cacheLength),
    status: {count: view('uint32', 1)}
  };
}

function makeCacheAppendProps(context: KernelAuditContext) {
  const {device, view} = context;
  const cache = makeCache(context);
  return {
    device,
    operation: 'append' as const,
    tokenCount: CACHE_CAPACITY,
    key: view('float32', cache.key.length),
    inputValues: view('float32', cache.values.length),
    output: {cache, status: {complete: view('uint32', 1), overflow: view('uint32', 1)}}
  };
}
add('GPUNeuralKeyValueCache', 'append a batch at capacity', context => {
  context.graph.add(new GPUNeuralKeyValueCache(makeCacheAppendProps(context)));
});
add('GPUNeuralKeyValueCache', 'rewind an existing prefix', context => {
  const {device, graph, view} = context;
  graph.add(
    new GPUNeuralKeyValueCache({
      device,
      operation: 'rewind',
      rewindCount: view('uint32', 1),
      output: {
        cache: makeCache(context),
        status: {complete: view('uint32', 1), overflow: view('uint32', 1)}
      }
    })
  );
});
add('GPUNeuralKeyValueCache', 'append count above cache capacity', context => {
  context.construct(GPUNeuralKeyValueCache, {
    ...makeCacheAppendProps(context),
    tokenCount: CACHE_CAPACITY + 1
  });
});

function makeAttentionProps(context: KernelAuditContext) {
  const {device, view} = context;
  const queryHeadCount = 4;
  return {
    device,
    cache: makeCache(context),
    queryHeadCount,
    query: view('float32', queryHeadCount * CACHE_HEAD_WIDTH),
    queryPosition: view('uint32', 1),
    cacheComplete: view('uint32', 1),
    rotary: {
      rotaryWidth: CACHE_HEAD_WIDTH,
      positionCount: CACHE_CAPACITY,
      pairing: 'split-half' as const,
      cosine: view('float32', (CACHE_CAPACITY * CACHE_HEAD_WIDTH) / 2),
      sine: view('float32', (CACHE_CAPACITY * CACHE_HEAD_WIDTH) / 2)
    },
    output: makeOutput(context, queryHeadCount * CACHE_HEAD_WIDTH)
  };
}
add(
  'GPUNeuralDecodeAttention',
  'multi-tile grouped attention with rotary and cache certificate',
  context => {
    context.graph.add(new GPUNeuralDecodeAttention(makeAttentionProps(context)));
  }
);
add('GPUNeuralDecodeAttention', 'query head count not divisible by cache heads', context => {
  context.construct(GPUNeuralDecodeAttention, {...makeAttentionProps(context), queryHeadCount: 3});
});

function makeMatVecProps(
  context: KernelAuditContext,
  inputWidth: number,
  weightFormat: 'float32' | 'int4' | 'int8'
) {
  const {device, view} = context;
  const outputWidth = 2;
  const groupSize = 64;
  const groupCount = Math.ceil(inputWidth / groupSize);
  const scaleWords = Math.ceil((outputWidth * groupCount) / 2);
  const words =
    Math.ceil((inputWidth * outputWidth) / (weightFormat === 'int4' ? 8 : 4)) + scaleWords;
  return {
    device,
    inputWidth,
    outputWidth,
    input: view('float32', inputWidth),
    output: makeOutput(context, outputWidth),
    ...(weightFormat === 'float32'
      ? {weights: {format: weightFormat, values: view('float32', inputWidth * outputWidth)}}
      : {
          weights: {format: weightFormat, words: view('uint32', words), groupSize},
          bias: view('float32', outputWidth)
        })
  } satisfies ConstructorParameters<typeof GPUNeuralMatVec>[0];
}
for (const format of ['float32', 'int4', 'int8'] as const) {
  add('GPUNeuralMatVec', `fixed-order projection with ${format} weights`, context => {
    const width = MAXIMUM_DECODE_REDUCTION_WIDTH + (format === 'float32' ? 1 : 0);
    context.graph.add(new GPUNeuralMatVec(makeMatVecProps(context, width, format)));
  });
}
add('GPUNeuralMatVec', 'biased input width above the maximum', context => {
  context.construct(
    GPUNeuralMatVec,
    makeMatVecProps(context, MAXIMUM_DECODE_REDUCTION_WIDTH + 1, 'int4')
  );
});

function makeRMSNormProps(context: KernelAuditContext) {
  const {device, view} = context;
  const width = MAXIMUM_DECODE_REDUCTION_WIDTH;
  return {
    device,
    rowCount: 2,
    width,
    input: view('float32', 2 * width),
    output: makeOutput(context, 2 * width),
    scale: view('float32', width),
    parameters: view('float32', 1)
  };
}
add('GPUNeuralRMSNorm', 'maximum width with channel gain', context => {
  context.graph.add(new GPUNeuralRMSNorm(makeRMSNormProps(context)));
});
add('GPUNeuralRMSNorm', 'channel width above the maximum', context => {
  context.construct(GPUNeuralRMSNorm, {
    ...makeRMSNormProps(context),
    width: MAXIMUM_DECODE_REDUCTION_WIDTH + 1
  });
});

function makeSwiGLUProps(context: KernelAuditContext) {
  const {device, view} = context;
  const width = context.maximumRows(4);
  return {
    device,
    width,
    gate: view('float32', width),
    up: view('float32', width),
    output: makeOutput(context, width)
  };
}
add('GPUNeuralSwiGLU', 'binding-limited gate and up projection', context => {
  context.graph.add(new GPUNeuralSwiGLU(makeSwiGLUProps(context)));
});
add('GPUNeuralSwiGLU', 'up projection one row short', context => {
  const props = makeSwiGLUProps(context);
  context.construct(GPUNeuralSwiGLU, {...props, up: context.view('float32', props.width - 1)});
});

function makeSamplingProps(context: KernelAuditContext) {
  const {device, view} = context;
  const vocabularySize = MAXIMUM_DECODE_VOCABULARY_SIZE;
  return {
    device,
    vocabularySize,
    logits: view('float32', vocabularySize),
    output: {token: view('uint32', 1), status: {complete: view('uint32', 1)}}
  };
}
for (const mode of ['greedy', 'sample'] as const) {
  add('GPUNeuralTokenSampling', `maximum vocabulary with ${mode} selection`, context => {
    const props = makeSamplingProps(context);
    context.graph.add(
      new GPUNeuralTokenSampling(
        mode === 'greedy'
          ? {...props, mode}
          : {
              ...props,
              mode,
              parameters: context.view('uint32', NEURAL_TOKEN_SAMPLING_PARAMETER_WORDS)
            }
      )
    );
  });
}
add('GPUNeuralTokenSampling', 'vocabulary above the maximum', context => {
  context.construct(GPUNeuralTokenSampling, {
    ...makeSamplingProps(context),
    mode: 'greedy',
    vocabularySize: MAXIMUM_DECODE_VOCABULARY_SIZE + 1
  });
});

function makeSmolVLMOutput({view}: KernelAuditContext, length: number): GPUSmolVLMOutput {
  return {
    tokenIds: view('uint32', length),
    status: {
      count: view('uint32', 1),
      complete: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      weightMismatch: view('uint32', 1)
    }
  };
}

function makeSmolVLMProps(context: KernelAuditContext, released = false): GPUSmolVLMProps {
  const {device, graph, view} = context;
  const model = released ? SMOLVLM_256M_INSTRUCT : SMOLVLM_MODEL;
  const tilePixels = model.imageSize ** 2;
  const tile = () => ({
    tensor: view('float32', 3 * tilePixels),
    validity: view('uint32', tilePixels),
    status: {complete: view('uint32', 1)}
  });
  const maximumNewTokens = released ? 1 : MAXIMUM_NEW_TOKENS;
  const prompt = released
    ? new Uint32Array(65).fill(model.imageTokenId)
    : new Uint32Array(TINY_PROMPT);
  if (released) prompt[64] = 1;
  return {
    device,
    model,
    prompt,
    tiles: released ? [tile()] : [tile(), tile()],
    maximumNewTokens,
    sampling: released
      ? undefined
      : {parameters: view('uint32', NEURAL_TOKEN_SAMPLING_PARAMETER_WORDS)},
    output: makeSmolVLMOutput(context, maximumNewTokens),
    weights: {
      tensors: new Map(
        Object.entries(getSmolVLMWeightShapes(model)).map(
          ([name, shape]) =>
            [
              name,
              view(
                'float32',
                shape.reduce((size, axis) => size * axis, 1),
                name
              )
            ] as const
        )
      )
    },
    continuation: createContinuationViews(
      model,
      released ? 96 : model.maximumPositionCount,
      (id, format, length) =>
        graph.createDataView(
          graph.importBuffer({
            id,
            byteLength: length * 4,
            usage: Buffer.STORAGE
          }),
          {format, length}
        )
    )
  };
}
add('GPUSmolVLM', 'tiny sampled multimodal prefill and generation', context => {
  context.graph.add(new GPUSmolVLM(makeSmolVLMProps(context)));
});
add('GPUSmolVLM', 'released model with one prepared tile and imported continuation', context => {
  context.graph.add(new GPUSmolVLM(makeSmolVLMProps(context, true)));
});
add('GPUSmolVLM', 'released model initial budget above the command limit', context => {
  const props = makeSmolVLMProps(context, true);
  context.construct(GPUSmolVLM, {
    ...props,
    maximumNewTokens: SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS,
    output: makeSmolVLMOutput(context, SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS)
  });
});
add('GPUSmolVLM', 'wrong prepared image tensor format', context => {
  const props = makeSmolVLMProps(context);
  const [first, ...remaining] = props.tiles;
  context.construct(GPUSmolVLM, {
    ...props,
    tiles: [{...first, tensor: context.view('uint32', first.tensor.length)}, ...remaining]
  });
});
add('GPUSmolVLMDecodeStep', 'sampled step with resident rotary tables and caches', context => {
  const {device, continuation, model, weights, sampling} = makeSmolVLMProps(context);
  context.graph.add(
    new GPUSmolVLMDecodeStep({
      device,
      continuation: continuation!,
      model,
      weights,
      sampling,
      output: makeSmolVLMOutput(context, 1)
    })
  );
});

function makeFlorenceProps({device, graph, view}: KernelAuditContext, released = false) {
  const model = released ? FLORENCE2_BASE_MODEL : FLORENCE_MODEL;
  const imageSize = released ? FLORENCE2_MAXIMUM_IMAGE_SIZE : FLORENCE_IMAGE_SIZE;
  const promptCount = 3;
  const cacheCapacity = model.positionCount;
  const memoryLength = getFlorence2MemoryRowCount(imageSize, promptCount, model) * model.width;
  const memoryComplete = view('uint32', 1);
  const weights = (stage: 'encode' | 'decode') =>
    Object.fromEntries(
      Object.entries(getFlorence2WeightLayout(stage, model)).map(([name, shape]) => [
        name,
        view(
          'float32',
          shape.reduce((size, axis) => size * axis, 1),
          name
        )
      ])
    );
  const persistent = (id: string, length: number) => {
    const byteLength = length * 4;
    const buffer = device.createBuffer({byteLength, usage: Buffer.STORAGE});
    return graph.createDataView(graph.importBuffer({id, byteLength, usage: buffer.usage}, buffer), {
      format: 'float32',
      length
    });
  };
  const makeLayers = (name: string, length: number) =>
    Array.from({length: model.decoderLayerCount}, (_, layer) => ({
      key: persistent(`${name}-key-${layer}`, length),
      values: persistent(`${name}-values-${layer}`, length)
    }));
  const crossAttention = released
    ? Array.from({length: model.decoderLayerCount}, () => ({
        key: view('float32', memoryLength),
        values: view('float32', memoryLength)
      }))
    : makeLayers('cross', memoryLength);
  const encode: GPUFlorence2EncodeProps = {
    stage: 'encode',
    device,
    model,
    imageSize,
    image: {
      tensor: view('float32', 3 * imageSize ** 2),
      validity: view('uint32', imageSize ** 2),
      status: {complete: view('uint32', 1)}
    },
    promptTokens: view('uint32', promptCount),
    weights: weights('encode'),
    output: {
      memory: view('float32', memoryLength),
      crossAttention,
      status: {complete: memoryComplete}
    }
  };
  const decode = (): GPUFlorence2DecodeProps => ({
    stage: 'decode',
    device,
    model,
    crossAttention,
    memoryComplete,
    cacheCapacity,
    token: view('uint32', 1),
    position: view('uint32', 1),
    weights: weights('decode'),
    output: {
      logits: view('float32', model.vocabularySize),
      token: view('uint32', 1),
      cache: makeLayers('decoder', cacheCapacity * model.width),
      status: {complete: view('uint32', 1)}
    }
  });
  return {encode, decode};
}
add('GPUFlorence2', 'tiny two-layer encode with a tile certificate', context => {
  context.graph.add(new GPUFlorence2(makeFlorenceProps(context).encode));
});
add('GPUFlorence2', 'tiny two-layer decode with a certificate and persistent caches', context => {
  context.graph.add(new GPUFlorence2(makeFlorenceProps(context).decode()));
});
add('GPUFlorence2', 'released 768-pixel encoder and sharded weights', context => {
  context.graph.add(new GPUFlorence2(makeFlorenceProps(context, true).encode));
});
add('GPUFlorence2', 'image axis above the maximum', context => {
  context.construct(GPUFlorence2, {
    ...makeFlorenceProps(context).encode,
    imageSize: FLORENCE2_MAXIMUM_IMAGE_SIZE + 1
  });
});

export const SPATIAL_PERCEPTION_MODEL_AUDIT_CASES: readonly KernelAuditCase[] = auditCases;
