// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {ScalarData, WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getDecodeSamplingDrawWGSL,
  getDecodeSamplingLeavesWGSL
} from '../../../src/analysis-core/neural-kernels/decode/decode-sampling-wgsl';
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
  getAuditResourceCounts,
  type KernelAuditContext
} from '../kernel-audit/kernel-audit-context';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {makeDecodeScoreProbe} from './decode-score-probe';
import {
  appendReferenceCache,
  CANCELLING_ATTENTION_CASES,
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
    const leaf = {
      type: 'compute',
      id: 'geometry-leaf',
      compile: () => ({encode: ({computePass}) => computePass.dispatch(1)})
    } satisfies GPUCommandGraphComputeNode;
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

it('packs exact parameter words over seeded asymmetric counter addresses', () => {
  const bytes = new DataView(new ArrayBuffer(4));
  const floatBits = (value: number) => {
    bytes.setFloat32(0, value, false);
    return bytes.getUint32(0, false);
  };
  let state = 943519;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state;
  };
  for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
    const seed = next();
    const scenario = next();
    const cell = next();
    const step = next();
    const draw = next();
    const topK = caseIndex === 0 ? 0 : caseIndex === 23 ? 262144 : next() % 262145;
    const topP = (next() + 1) / 2 ** 32;
    const temperature = (1 + next() / 2 ** 32) * 2 ** (caseIndex - 12);
    expect(
      getGPUNeuralTokenSamplingParameterValues({
        seed,
        scenario,
        cell,
        step,
        draw,
        topK,
        topP,
        temperature
      })
    ).toEqual(
      Uint32Array.of(
        topK,
        floatBits(topP),
        floatBits(temperature),
        seed,
        scenario,
        cell,
        step,
        draw
      )
    );
    expect(getGPUNeuralRMSNormParameterValues(temperature)[0]).toBe(Math.fround(temperature));
  }
  for (const prop of ['seed', 'scenario', 'cell', 'step', 'draw'] as const) {
    const words = {seed: 0, scenario: 0, cell: 0, step: 0, draw: 0};
    for (const value of [-1, 2 ** 32, NaN, Infinity]) {
      expect(() => getGPUNeuralTokenSamplingParameterValues({...words, [prop]: value})).toThrow(
        `neural-token-sampling ${prop} must be an integer in [0, 4294967295]`
      );
    }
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

it('retains an exact unit residual in the generated decode dot reduction', () => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const attention = new GPUNeuralDecodeAttention({
      device,
      queryHeadCount: 1,
      query: view('float32', 4),
      cache: {
        capacity: 2,
        keyValueHeadCount: 1,
        queryWidth: 4,
        valueWidth: 1,
        key: view('float32', 8),
        values: view('float32', 2),
        status: {count: view('uint32', 1)}
      },
      output: makeOutput(context, 1)
    });
    const node = attention
      .getCommandNodes(graph)
      .find(candidate => candidate.id.endsWith('-attention-compute'))!;
    const [kernel] = getParsedKernelSources([node]).configurations;
    const run = makeDecodeScoreProbe(kernel.source);
    expect(run([4096, 4096, 1, 0], [0, 0, 0, 0, 4096, -4096, 1, 0])).toEqual([0, 1, 0.5, 1]);
    for (const [caseIndex, {query, first, second, dots}] of CANCELLING_ATTENTION_CASES.entries()) {
      for (const order of [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [3, 0, 2, 1]
      ]) {
        const permute = (row: readonly number[]) => order.map(channel => row[channel]);
        expect
          .soft(
            run(permute(query), [...permute(first), ...permute(second)]),
            `case ${caseIndex}, channels ${order.join(',')}`
          )
          .toEqual([dots[0] / 2, 1, dots[1] / 2, 1]);
      }
    }
    let seed = 731;
    for (let caseIndex = 0; caseIndex < 20; caseIndex++) {
      seed = (seed * 16807) % 2147483647;
      const large = 2 ** (13 + (seed % 25));
      const residual = ((caseIndex % 2 ? -1 : 1) * (1 + (seed % 29))) / 8;
      // The two powers cancel exactly. The signed dyadic residual scales by 1/2
      // without rounding, even though it is absent from the large positive partial.
      expect(run([large, large, 1, 0], [0, 0, 0, 0, large, -large, residual, 0])).toEqual([
        0,
        1,
        residual / 2,
        1
      ]);
    }
  } finally {
    device.destroy();
  }
});

it('keeps a normal temperature-scaled logit difference when subtraction flushes subnormals', () => {
  const {declarations} = getDecodeSamplingLeavesWGSL(2, 2);
  const source = `
    ${declarations}
    @group(0) @binding(0) var<storage, read> inputs: array<f32>;
    @group(0) @binding(1) var<storage, read_write> mass: array<f32>;
    @compute @workgroup_size(1, 1, 1)
    fn main() {
      mass[0] = softmaxMass(bitcast<u32>(inputs[0]), bitcast<u32>(inputs[1]), inputs[2]);
    }
  `.replace(
    /0x1p([+-]?\d+)f/gu,
    (_, exponent: string) => `${(2 ** Number(exponent)).toExponential()}f`
  );
  const normalMinimum = 2 ** -126;
  const output = new Float32Array(1);
  const execution = new WgslExec(new WgslParser().parse(source));
  const evaluate = execution._evalBinaryOp.bind(execution);
  // Model a WGSL-permitted backend that flushes the result of f32 subtraction.
  execution._evalBinaryOp = (node, context) => {
    const result = evaluate(node, context);
    return node.operator === '-' &&
      result instanceof ScalarData &&
      result.typeInfo.name === 'f32' &&
      Math.abs(result.value) < normalMinimum
      ? new ScalarData(0, result.typeInfo)
      : result;
  };
  execution.dispatchWorkgroups('main', 1, {
    0: {0: Float32Array.of(normalMinimum, 1.5 * normalMinimum, normalMinimum), 1: output}
  });
  // Exact scaled difference -0.5, with four exp ULPs at an output in [0.5, 1).
  expect(Math.abs(output[0] - Math.exp(-0.5))).toBeLessThanOrEqual(4 * 2 ** -24);
});

it('keeps sorted subnormal logits distinct when subtraction flushes its operands', () => {
  const leaves = getDecodeSamplingLeavesWGSL(2, 2);
  const draw = getDecodeSamplingDrawWGSL(2);
  const uniform = (0xad5b7105 >>> 8) / 2 ** 24;
  const source = /* wgsl */ `
    const sortedKeysOffset = 0u;
    const sortedTokensOffset = 0u;
    const parametersOffset = 0u;
    const massesOffset = 0u;
    const tokenOffset = 0u;
    const completeOffset = 0u;
    @group(0) @binding(0) var<storage, read> sortedKeys: array<u32>;
    @group(0) @binding(1) var<storage, read> sortedTokens: array<u32>;
    @group(0) @binding(2) var<storage, read> parameters: array<u32>;
    @group(0) @binding(3) var<storage, read_write> masses: array<f32>;
    @group(0) @binding(4) var<storage, read_write> token: array<u32>;
    @group(0) @binding(5) var<storage, read_write> complete: array<u32>;
    fn flushOperand(sample: f32) -> f32 {
      return select(sample, 0.0, (bitcast<u32>(sample) & 0x7f800000u) == 0u);
    }
    ${leaves.declarations.replace(
      /let (scaledDifference|difference) = ([^;]+) - ([^;]+);/gu,
      'let $1 = flushOperand($2) - flushOperand($3);'
    )}
    ${draw.declarations}
    @compute @workgroup_size(1, 1, 1)
    fn main(@builtin(workgroup_id) group: vec3u) {
      let index = group.x;
      ${leaves.body}
    }
    @compute @workgroup_size(1, 1, 1)
    fn choose() {
      masses[1] = masses[2] + masses[3];
      ${draw.body.replace('counterRandomUniform(key)', String(uniform))}
    }
  `.replace(
    /0x1p([+-]?\d+)f/gu,
    (_, exponent: string) => `${(2 ** Number(exponent)).toExponential()}f`
  );
  // The sorted bit keys for +0.75m and -0.75m, in descending order.
  const keys = Uint32Array.of(0x80600000, 0x7f9fffff);
  const parameters = Uint32Array.of(0, 0x3f800000, 0x00800000, 0, 0, 0, 0, 0);
  const masses = new Float32Array(4);
  const token = Uint32Array.of(99);
  const complete = Uint32Array.of(99);
  const program = new WgslExec(new WgslParser().parse(source));
  const bindings = {
    0: {0: keys, 1: Uint32Array.of(0, 1), 2: parameters, 3: masses, 4: token, 5: complete}
  };
  program.dispatchWorkgroups('main', [2, 1, 1], bindings);
  program.dispatchWorkgroups('choose', 1, bindings);
  const expectedMass = Math.exp(-1.5);
  const firstTokenBoundary = 1 / (1 + expectedMass);
  expect(uniform).toBeGreaterThan(0.5);
  expect(uniform).toBeLessThan(firstTokenBoundary);
  // The interpreter divides these operands exactly. Allow six exp ULPs in [1/8, 1/4).
  expect(Math.abs(masses[3] - expectedMass)).toBeLessThanOrEqual(6 * 2 ** -26);
  expect(masses[2]).toBe(1);
  expect(token[0]).toBe(0);
  expect(complete[0]).toBe(1);
});

it.each([
  'greedy',
  'sample'
] as const)('registers an inspected %s sampler without duplicating scratch', mode => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const sampler = new GPUNeuralTokenSampling({
      device,
      vocabularySize: 8,
      logits: view('float32', 8),
      output: {token: view('uint32', 1), status: {complete: view('uint32', 1)}},
      ...(mode === 'sample' ? {mode, parameters: view('uint32', 8)} : {mode})
    });
    const inspected = sampler.getCommandNodes(graph);
    expect(inspected.length).toBeGreaterThan(0);
    const before = getAuditResourceCounts(context);
    graph.add(sampler);
    expect(getAuditResourceCounts(context)).toEqual({
      ...before,
      nodes: before.nodes + inspected.length
    });
    expect(sampler.getCommandNodes(graph)).toBe(inspected);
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
