// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createGPUComputeCommandNode, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUNeuralDecodeAttention,
  GPUNeuralKeyValueCache,
  GPUNeuralMatVec,
  GPUNeuralRMSNorm,
  GPUNeuralSwiGLU,
  GPUNeuralTokenSampling,
  getGPUNeuralRMSNormParameterValues,
  getGPUNeuralTokenSamplingParameterValues,
  type GPUNeuralKeyValueCacheProps,
  type GPUNeuralTokenSamplingProps
} from '../../../src/analysis-core/neural-kernels/decode/index';
import {
  createSamplerPrimitiveGate,
  packSamplerDispatchGeometry,
  recordSamplerDispatch
} from '../../../src/analysis-core/neural-kernels/decode/sampler-dispatch';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../kernel-audit/kernel-audit-context';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  appendReferenceCache,
  rewindReferenceCache,
  referenceDecodeAttention,
  referenceMatVec,
  referenceRMSNorm,
  referenceSwiGLU,
  referenceToken,
  type DecodeReferenceCache
} from './decode-reference';

function makeContext() {
  const context = createKernelAuditContext('decode-audit');
  Object.assign(context.device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  return context;
}

function makeOutput({view}: KernelAuditContext, length: number) {
  return {values: view('float32', length), status: {complete: view('uint32', 1)}};
}

it('captures exact sampler dispatch axes through the public compute pass callback', () => {
  expect(recordSamplerDispatch('sampler-dispatch', pass => pass.dispatch(7))).toEqual([7, 1, 1]);
  expect(recordSamplerDispatch('sampler-dispatch', pass => pass.dispatch(2, 3, 5))).toEqual([
    2, 3, 5
  ]);
  expect(recordSamplerDispatch('sampler-dispatch', pass => pass.dispatch(0, 3, 5))).toEqual([
    0, 3, 5
  ]);
  const error = /^sampler-dispatch.*exactly one direct compute dispatch/;
  expect(() => recordSamplerDispatch('sampler-dispatch', () => {})).toThrow(error);
  expect(() =>
    recordSamplerDispatch('sampler-dispatch', pass => {
      pass.dispatch(1);
      pass.dispatch(1);
    })
  ).toThrow(error);
});

it('shares exact dispatch triples across leaves and keeps different axes with the same product distinct', () => {
  const {slots, words} = packSamplerDispatchGeometry(
    [[12, 1, 1]],
    [
      [2, 3, 2],
      [12, 1, 1],
      [2, 3, 2]
    ]
  );
  expect([...slots.entries()]).toEqual([
    ['12,1,1', 0],
    ['2,3,2', 1]
  ]);
  expect(Array.from(words)).toEqual([2, 12, 1, 1, 2, 3, 2, 0, 0, 0, 0, 0, 0]);
});

it('declares a geometry copy and no prepare work on a delegated leaf executable', () => {
  const {device, graph} = makeContext();
  try {
    const leaf = createGPUComputeCommandNode({
      id: 'geometry-leaf',
      compile: () => ({encode: ({computePass}) => computePass.dispatch(1)})
    });
    const gate = createSamplerPrimitiveGate(graph, 'sampler-dispatch', [], [leaf]);
    const gated = gate.gatePrimitive(leaf);
    const executable = gated.compile({device});
    expect(executable.prepare).toBeUndefined();
    expect(gated.workload?.commandCount).toBe(1);
    expect(gate.upload.type).toBe('copy');
    expect(gate.upload.workload).toMatchObject({
      commandCount: 1,
      readByteLength: 16,
      writeByteLength: 16
    });
    expect(() => createSamplerPrimitiveGate(graph, 'sampler-dispatch', [], [])).toThrow(
      /^sampler-dispatch.*at least one slot/
    );
  } finally {
    device.destroy();
  }
});

it('checks float64 references against hand-derived masked, grouped and rewound outputs', () => {
  const cache: DecodeReferenceCache = {
    capacity: 3,
    heads: [
      {keys: [], values: []},
      {keys: [], values: []}
    ]
  };
  const queries = [[0], [1], [0], [-1]];
  expect(referenceDecodeAttention(queries, cache, 1)).toEqual([0, 0, 0, 0]);
  const batch = [
    {keys: [[0], [Math.log(3)], [100]], values: [[2], [10], [777]]},
    {keys: [[0], [Math.log(3)], [100]], values: [[20], [100], [777]]}
  ];
  expect(appendReferenceCache(cache, batch)).toBe(true);
  expect(appendReferenceCache(cache, batch)).toBe(false);
  expect(referenceDecodeAttention(queries, cache, 1, 3)).toEqual([NaN, NaN, NaN, NaN]);
  const result = referenceDecodeAttention(queries, cache, 1, 1);
  expect(result[0]).toBe(6);
  expect(result[1]).toBeCloseTo(8, 12);
  expect(result[2]).toBe(60);
  expect(result[3]).toBeCloseTo(40, 12);
  expect(rewindReferenceCache(cache, 4)).toBe(false);
  expect(rewindReferenceCache(cache, 1)).toBe(true);
  expect(referenceDecodeAttention(queries, cache, 1)).toEqual([2, 2, 20, 20]);
  expect(
    appendReferenceCache(cache, [
      {keys: [[0]], values: [[6]]},
      {keys: [[0]], values: [[28]]}
    ])
  ).toBe(true);
  expect(referenceDecodeAttention(queries, cache, 1)).toEqual([4, 4, 24, 24]);

  expect(
    referenceMatVec(
      [1, -2, 3],
      [
        [4, 5, 6],
        [1, 2, 3]
      ],
      [-1, 1]
    )
  ).toEqual([11, 7]);
  expect(referenceRMSNorm([[2, 2]], 5, [3, -6])).toEqual([2, -4]);
  const activated = referenceSwiGLU([0, Math.log(3), -Math.log(3)], [10, 4, 4]);
  expect(activated[0]).toBe(0);
  expect(activated[1]).toBeCloseTo(3 * Math.log(3), 12);
  expect(activated[2]).toBeCloseTo(-Math.log(3), 12);
});

it('checks lowest-index greedy ties and inclusive nucleus boundaries in the serial oracle', () => {
  expect(referenceToken([-Infinity, -0, 0, NaN])).toBe(1);
  expect(referenceToken([Infinity, NaN])).toBe(0xffffffff);
  expect(referenceToken([0, 0, 0, 0], {uniform: 0.75, topP: 0.5})).toBe(1);
  expect(referenceToken([0, 0, 0, 0], {uniform: 0.75, topK: 2, topP: 0.5})).toBe(0);
  expect(referenceToken([0, Math.log(4), Math.log(2), NaN, 0], {uniform: 0.98})).toBe(4);
  expect(referenceToken([0, 1], {uniform: 0.75, topK: 3})).toBe(0xffffffff);
});

it('rejects invalid cache and attention shape, status, and aliasing before declaration', () => {
  const context = makeContext();
  const {device, view} = context;
  try {
    const cache = {
      capacity: 5,
      keyValueHeadCount: 2,
      queryWidth: 3,
      valueWidth: 2,
      key: view('float32', 30),
      values: view('float32', 20),
      status: {count: view('uint32', 1)}
    };
    const status = {complete: view('uint32', 1), overflow: view('uint32', 1)};
    const props = {
      id: 'cache-test',
      device,
      operation: 'append',
      output: {cache, status},
      key: view('float32', 6),
      inputValues: view('float32', 4)
    } as const;
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          ...props,
          operation: 'bad'
        } as unknown as GPUNeuralKeyValueCacheProps)
    ).toThrow(/^cache-test.*operation.*append or rewind/);
    expect(() => new GPUNeuralKeyValueCache({...props, tokenCount: 6})).toThrow(
      /^cache-test.*tokenCount.*5/
    );
    expect(() => new GPUNeuralKeyValueCache({...props, key: view('float32', 5)})).toThrow(
      /^cache-test.*key.*6 rows/
    );
    expect(() => new GPUNeuralKeyValueCache({...props, inputValues: view('float32', 3)})).toThrow(
      /^cache-test.*inputValues.*4 rows/
    );
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          ...props,
          output: {cache: {...cache, capacity: 0}, status}
        })
    ).toThrow(/^cache-test.*cache.capacity.*1/);
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          ...props,
          output: {cache: {...cache, status: undefined as never}, status}
        })
    ).toThrow(/^cache-test.*cache\.status must supply count/);
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          ...props,
          output: {cache: {...cache, status: {count: view('uint32', 2)}}, status}
        })
    ).toThrow(/^cache-test.*cache\.status\.count.*1 rows/);
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          ...props,
          output: {cache, status: {...status, complete: status.overflow}}
        })
    ).toThrow(/^cache-test.*complete.*overflow|^cache-test.*overflow.*complete/);
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          ...props,
          output: {
            cache,
            status: {...status, candidateOverflow: view('uint32', 1)} as typeof status
          }
        })
    ).toThrow(/^cache-test.*status.candidateOverflow/);
    expect(
      () =>
        new GPUNeuralKeyValueCache({
          id: 'rewind-test',
          device,
          output: {cache, status},
          operation: 'rewind',
          rewindCount: view('uint32', 2)
        })
    ).toThrow(/^rewind-test.*rewindCount.*1 rows/);

    const attention = {
      id: 'attention-test',
      device,
      cache,
      queryHeadCount: 4,
      query: view('float32', 12),
      output: makeOutput(context, 8)
    };
    expect(() => new GPUNeuralDecodeAttention({...attention, queryHeadCount: 3})).toThrow(
      /^attention-test.*queryHeadCount.*multiple.*cache.keyValueHeadCount/
    );
    expect(() => new GPUNeuralDecodeAttention({...attention, query: view('float32', 11)})).toThrow(
      /^attention-test.*query.*12 rows/
    );
    expect(
      () => new GPUNeuralDecodeAttention({...attention, queryPosition: view('uint32', 2)})
    ).toThrow(/^attention-test.*queryPosition.*1 rows/);
    expect(
      () =>
        new GPUNeuralDecodeAttention({
          ...attention,
          cacheComplete: view('float32', 1) as unknown as GraphDataView<'uint32'>
        })
    ).toThrow(/^attention-test.*cacheComplete.*uint32/);
    const rotary = {
      rotaryWidth: 2,
      positionCount: 5,
      cosine: view('float32', 5),
      sine: view('float32', 5)
    };
    expect(() => new GPUNeuralDecodeAttention({...attention, rotary})).toThrow(
      /^attention-test.*queryPosition.*rotary/
    );
    expect(
      () =>
        new GPUNeuralDecodeAttention({
          ...attention,
          queryPosition: view('uint32', 1),
          rotary: {...rotary, positionCount: 4}
        })
    ).toThrow(/^attention-test.*sequence length.*rotary.positionCount/);
  } finally {
    device.destroy();
  }
});

it('rejects malformed tensor bindings, modes, and parameter words', () => {
  const context = makeContext();
  const {device, view} = context;
  try {
    const input = view('float32', 3);
    const matVec = {
      id: 'matvec-test',
      device,
      inputWidth: 3,
      outputWidth: 2,
      input,
      output: makeOutput(context, 2),
      weights: {format: 'float32' as const, values: view('float32', 6)}
    };
    expect(
      () =>
        new GPUNeuralMatVec({
          ...matVec,
          weights: {format: 'int4', words: view('uint32', 2), groupSize: 0}
        })
    ).toThrow(/^matvec-test.*weights.groupSize.*1/);
    expect(
      () =>
        new GPUNeuralMatVec({
          ...matVec,
          weights: {format: 'int8', words: view('uint32', 2), groupSize: 2}
        })
    ).toThrow(/^matvec-test.*weights.*4 rows/);
    expect(() => new GPUNeuralMatVec({...matVec, bias: view('float32', 1)})).toThrow(
      /^matvec-test.*bias.*2 rows/
    );
    const rms = {
      id: 'rms-test',
      device,
      input,
      rowCount: 1,
      width: 3,
      output: makeOutput(context, 3),
      parameters: view('float32', 1)
    };
    expect(() => new GPUNeuralRMSNorm({...rms, rowCount: 0})).toThrow(/^rms-test.*rowCount.*1/);
    expect(() => new GPUNeuralRMSNorm({...rms, output: {...rms.output, values: input}})).toThrow(
      /^rms-test.*output.values.*input/
    );
    expect(() => new GPUNeuralRMSNorm({...rms, parameters: view('float32', 2)})).toThrow(
      /^rms-test.*parameters.*1 rows/
    );
    expect(() => new GPUNeuralRMSNorm({...rms, scale: view('float32', 2)})).toThrow(
      /^rms-test.*scale.*3 rows/
    );
    expect(() => getGPUNeuralRMSNormParameterValues(0)).toThrow(/^neural-rms-norm.*epsilon/);
    expect(
      () =>
        new GPUNeuralSwiGLU({
          id: 'swi-test',
          device,
          width: 3,
          gate: input,
          up: view('float32', 2),
          output: makeOutput(context, 3)
        })
    ).toThrow(/^swi-test.*up.*3 rows/);

    const sampling = {
      id: 'sampling-test',
      device,
      vocabularySize: 3,
      logits: input,
      output: {token: view('uint32', 1), status: {complete: view('uint32', 1)}}
    };
    expect(
      () => new GPUNeuralTokenSampling({...sampling, mode: 'greedy', vocabularySize: 262145})
    ).toThrow(/^sampling-test.*vocabularySize.*262144/);
    expect(
      () => new GPUNeuralTokenSampling({...sampling, mode: 'sample', parameters: view('uint32', 7)})
    ).toThrow(/^sampling-test.*parameters.*8 rows/);
    expect(
      () =>
        new GPUNeuralTokenSampling({
          ...sampling,
          mode: 'greedy',
          parameters: view('uint32', 8)
        } as unknown as GPUNeuralTokenSamplingProps)
    ).toThrow(/^sampling-test.*parameters.*omitted/);
    const key = {seed: 0, scenario: 0, cell: 0, step: 0, draw: 0};
    expect(() => getGPUNeuralTokenSamplingParameterValues({...key, topK: -1})).toThrow(
      /^neural-token-sampling.*topK/
    );
    expect(() => getGPUNeuralTokenSamplingParameterValues({...key, topP: 1.1})).toThrow(
      /^neural-token-sampling.*topP/
    );
    expect(() => getGPUNeuralTokenSamplingParameterValues({...key, temperature: Infinity})).toThrow(
      /^neural-token-sampling.*temperature/
    );
    expect(() => getGPUNeuralTokenSamplingParameterValues({...key, step: 0.5})).toThrow(
      /^neural-token-sampling.*step/
    );
    expect(
      Array.from(
        getGPUNeuralTokenSamplingParameterValues({
          ...key,
          topK: 2,
          topP: 0.5,
          temperature: 2,
          step: 13
        })
      )
    ).toEqual([2, 0x3f000000, 0x40000000, 0, 0, 0, 13, 0]);
  } finally {
    device.destroy();
  }
});

it('delegates plain float32 MatVec with wide inputs and preflights the published workgroup', () => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const inputWidth = 65537;
    const props = {
      id: 'wide-matvec',
      device,
      inputWidth,
      outputWidth: 1,
      input: view('float32', inputWidth),
      weights: {format: 'float32' as const, values: view('float32', inputWidth)},
      output: makeOutput(context, 1)
    };
    const contributor = new GPUNeuralMatVec(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('wide-matvec-compute-0')).toContain('@workgroup_size(256)');
    expect(sources.get('wide-matvec-publish-status')).toContain('isFiniteValue');

    expect(() => new GPUNeuralMatVec({...props, bias: view('float32', 1)})).toThrow(
      /^wide-matvec.*inputWidth.*65536/
    );
    const originalLimits = {
      maxComputeWorkgroupSizeX: device.limits.maxComputeWorkgroupSizeX,
      maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize
    };
    Object.assign(device.limits, {maxComputeWorkgroupSizeX: 128});
    expect(() => new GPUNeuralMatVec(props)).toThrow(/^wide-matvec.*workgroupSize.x.*128/);
    Object.assign(device.limits, {...originalLimits, maxComputeWorkgroupStorageSize: 512});
    expect(() => new GPUNeuralMatVec(props)).toThrow(/^wide-matvec.*workgroup storage bytes.*512/);
  } finally {
    device.destroy();
  }
});

it('captures cache shape and declares the fixed tree and GPU-published status in bounded nodes', () => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const cache = {
      capacity: 17,
      keyValueHeadCount: 2,
      queryWidth: 3,
      valueWidth: 1,
      key: view('float32', 102),
      values: view('float32', 34),
      status: {count: view('uint32', 1)}
    };
    const attention = new GPUNeuralDecodeAttention({
      device,
      cache,
      queryHeadCount: 4,
      query: view('float32', 12),
      queryPosition: view('uint32', 1),
      output: makeOutput(context, 4)
    });
    cache.capacity = 30;
    const attentionNodes = attention.getCommandNodes(graph);
    expect(attentionNodes.length).toBe(attention.estimatedCommandNodeCount);
    const attentionSource = getParsedKernelSources(attentionNodes)
      .configurations.map(kernel => kernel.source)
      .join('\n');
    expect(attentionSource).toContain('position < 17u');
    expect(attentionSource).toContain('headBatch = outputRow / 2u');

    const matrix = new GPUNeuralMatVec({
      device,
      inputWidth: 67,
      outputWidth: 2,
      input: view('float32', 67),
      weights: {format: 'int4', groupSize: 64, words: view('uint32', 19)},
      output: makeOutput(context, 2)
    });
    const matrixSource = getParsedKernelSources(matrix.getCommandNodes(graph))
      .configurations.map(kernel => kernel.source)
      .join('\n');
    expect(matrixSource).toContain('sumDecodeLanes');
    expect(matrixSource).toContain('channel += 64u');

    const sampling = new GPUNeuralTokenSampling({
      device,
      vocabularySize: 259,
      mode: 'sample',
      parameters: view('uint32', 8),
      logits: view('float32', 259),
      output: {token: view('uint32', 1), status: {complete: view('uint32', 1)}}
    });
    const samplingNodes = sampling.getCommandNodes(graph);
    expect(samplingNodes.length).toBeLessThanOrEqual(sampling.estimatedCommandNodeCount);
    const samplingSource = getParsedKernelSources(samplingNodes)
      .configurations.map(kernel => kernel.source)
      .join('\n');
    expect(samplingSource).toContain('counterRandomUniform(key)');
    expect(samplingSource).toContain('LEAF_COUNT: u32 = 512u');
  } finally {
    device.destroy();
  }
});

it('bounds the public sort and reduction command counts at the supported vocabulary limit', () => {
  const {device, graph, view} = makeContext();
  try {
    const vocabularySize = 262144;
    const logits = view('float32', vocabularySize);
    for (const mode of ['greedy', 'sample'] as const) {
      const common = {
        id: `maximum-${mode}`,
        device,
        vocabularySize,
        logits,
        output: {token: view('uint32', 1), status: {complete: view('uint32', 1)}}
      };
      const contributor = new GPUNeuralTokenSampling(
        mode === 'greedy' ? {...common, mode} : {...common, mode, parameters: view('uint32', 8)}
      );
      expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
        contributor.estimatedCommandNodeCount
      );
    }
  } finally {
    device.destroy();
  }
});
