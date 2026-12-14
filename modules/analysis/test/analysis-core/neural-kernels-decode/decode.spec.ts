// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {Kernel} from '@luma.gl/graph/api';
import {getViewBinding} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralDecodeAttention,
  GPUNeuralKeyValueCache,
  GPUNeuralMatVec,
  GPUNeuralRMSNorm,
  GPUNeuralSwiGLU,
  GPUNeuralTokenSampling,
  getGPUNeuralRMSNormParameterValues,
  getGPUNeuralTokenSamplingParameterValues,
  type GPUNeuralTokenSamplingParameters
} from '../../../src/analysis-core/neural-kernels/decode/index';
import {createSamplerPrimitiveGate} from '../../../src/analysis-core/neural-kernels/decode/sampler-dispatch';
import {createGPUNeuralPrefillAttention} from '../../../src/analysis-core/neural-kernels/gpu-neural-flash-attention';
import {
  packNeuralQuantizedWeights,
  type GPUNeuralWeights
} from '../../../src/analysis-core/neural-kernels/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  appendReferenceCache,
  CANCELLING_ATTENTION_CASES,
  rewindReferenceCache,
  referenceDecodeAttention,
  referenceMatVec,
  referencePhiloxWord,
  referenceRMSNorm,
  referenceSwiGLU,
  referenceToken,
  type DecodeReferenceCache
} from './decode-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;

function makeOutput(fixture: Fixture, length: number) {
  const values = fixture.view('float32', new Float32Array(length).fill(99), 12);
  const complete = fixture.view('uint32', Uint32Array.of(99), 8);
  return {values, complete, output: {values: values.view, status: {complete: complete.view}}};
}

async function expectResult(
  result: ReturnType<typeof makeOutput>,
  expected: readonly number[],
  absolute = 3e-5,
  relative = 4e-6
) {
  expect(await readIntegers(result.complete.buffer, 8)).toEqual([1]);
  const actual = await readFloats(result.values.buffer, 12);
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value), `nonfinite value at ${index}`).toBe(true);
    expect(Math.abs(value - expected[index]), `value at ${index}`).toBeLessThanOrEqual(
      absolute + relative * Math.abs(expected[index])
    );
  }
}

function makeCacheStatus(fixture: Fixture) {
  const complete = fixture.view('uint32', Uint32Array.of(99), 12);
  const overflow = fixture.view('uint32', Uint32Array.of(99), 8);
  return {complete, overflow, status: {complete: complete.view, overflow: overflow.view}};
}

it('appends, causally attends across tiles, rewinds, replaces and refuses a whole overflowing append', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const capacity = 19;
    const keyValueHeadCount = 2;
    const queryWidth = 2;
    const valueWidth = 3;
    const key = view(
      'float32',
      new Float32Array(capacity * keyValueHeadCount * queryWidth).fill(NaN),
      12
    );
    const values = view(
      'float32',
      new Float32Array(capacity * keyValueHeadCount * valueWidth).fill(-999),
      268
    );
    const count = view('uint32', Uint32Array.of(0), 16);
    const cache = {
      capacity,
      keyValueHeadCount,
      queryWidth,
      valueWidth,
      key: key.view,
      values: values.view,
      status: {count: count.view}
    };
    const queryPosition = view('uint32', Uint32Array.of(16), 8).view;
    const queries = [
      [1, 0],
      [0, 2],
      [-1, 0],
      [0, -2]
    ];
    const query = view('float32', Float32Array.from(queries.flat()), 20).view;
    const batch = Array.from({length: 2}, (_, head) => ({
      keys: Array.from({length: 18}, (_, position) =>
        position === 17 ? [2, 2] : [((position % 4) - 1) / 4, head + (position % 3) / 2]
      ),
      values: Array.from({length: 18}, (_, position) =>
        position === 17
          ? [150, -200, 299]
          : [position + 40 * head, 2 * position - head, head - position]
      )
    }));
    const appendStatus = makeCacheStatus(fixture);
    const append = {
      device,
      operation: 'append',
      tokenCount: 18,
      key: view('float32', Float32Array.from(batch.flatMap(head => head.keys.flat())), 4).view,
      inputValues: view('float32', Float32Array.from(batch.flatMap(head => head.values.flat())), 12)
        .view,
      output: {cache, status: appendStatus.status}
    } as const;
    graph.add(new GPUNeuralKeyValueCache({...append, id: 'append-prefix'}));
    const early = makeOutput(fixture, 12);
    const full = makeOutput(fixture, 12);
    const rotated = makeOutput(fixture, 12);
    const attention = {device, cache, query, queryHeadCount: 4};
    graph.add(
      new GPUNeuralDecodeAttention({
        ...attention,
        id: 'causal-prefix',
        queryPosition,
        output: early.output
      })
    );
    graph.add(new GPUNeuralDecodeAttention({...attention, id: 'full-prefix', output: full.output}));
    const cosine = new Float32Array(capacity).fill(1);
    const sine = new Float32Array(capacity);
    cosine[16] = 0;
    sine[16] = 1;
    graph.add(
      new GPUNeuralDecodeAttention({
        ...attention,
        id: 'rotated-query',
        queryPosition,
        output: rotated.output,
        rotary: {
          rotaryWidth: 2,
          positionCount: capacity,
          cosine: view('float32', cosine, 12).view,
          sine: view('float32', sine, 16).view
        }
      })
    );

    const rewindStatus = makeCacheStatus(fixture);
    graph.add(
      new GPUNeuralKeyValueCache({
        id: 'rewind-prefix',
        device,
        operation: 'rewind',
        output: {cache, status: rewindStatus.status},
        rewindCount: view('uint32', Uint32Array.of(1)).view
      })
    );
    const replacement = [
      {keys: [[1, 1]], values: [[-5, 3, 4]]},
      {keys: [[1, -1]], values: [[-12, 3, 9]]}
    ];
    const replacementStatus = makeCacheStatus(fixture);
    graph.add(
      new GPUNeuralKeyValueCache({
        id: 'append-replacement',
        device,
        operation: 'append',
        output: {cache, status: replacementStatus.status},
        key: view('float32', Float32Array.from(replacement.flatMap(head => head.keys.flat()))).view,
        inputValues: view(
          'float32',
          Float32Array.from(replacement.flatMap(head => head.values.flat()))
        ).view
      })
    );
    const rejectedStatus = makeCacheStatus(fixture);
    graph.add(
      new GPUNeuralKeyValueCache({
        ...append,
        id: 'overflow-append',
        output: {cache, status: rejectedStatus.status}
      })
    );
    const after = makeOutput(fixture, 12);
    const suppressed = makeOutput(fixture, 12);
    graph.add(
      new GPUNeuralDecodeAttention({
        ...attention,
        id: 'after-overflow',
        queryPosition,
        output: after.output
      })
    );
    graph.add(
      new GPUNeuralDecodeAttention({
        ...attention,
        id: 'propagate-overflow',
        cacheComplete: rejectedStatus.complete.view,
        output: suppressed.output
      })
    );
    await fixture.run();

    const oracle: DecodeReferenceCache = {
      capacity,
      heads: [
        {keys: [], values: []},
        {keys: [], values: []}
      ]
    };
    expect(appendReferenceCache(oracle, batch)).toBe(true);
    await expectResult(early, referenceDecodeAttention(queries, oracle, valueWidth, 16));
    await expectResult(full, referenceDecodeAttention(queries, oracle, valueWidth));
    // A 90-degree rotation maps [x, y] to [-y, x] independently in each query head.
    await expectResult(
      rotated,
      referenceDecodeAttention(
        queries.map(([x, y]) => [-y, x]),
        oracle,
        valueWidth,
        16
      )
    );
    expect(rewindReferenceCache(oracle, 1)).toBe(true);
    expect(appendReferenceCache(oracle, replacement)).toBe(true);
    expect(appendReferenceCache(oracle, batch)).toBe(false);
    await expectResult(after, referenceDecodeAttention(queries, oracle, valueWidth, 16));
    expect(await readIntegers(suppressed.complete.buffer, 8)).toEqual([0]);
    expect((await readFloats(suppressed.values.buffer, 12)).every(Number.isNaN)).toBe(true);
    expect(await readIntegers(count.buffer, 16)).toEqual([2]);
    for (const result of [appendStatus, rewindStatus, replacementStatus, rejectedStatus]) {
      expect(await readIntegers(result.complete.buffer, 12)).toEqual([
        result === rejectedStatus ? 0 : 1
      ]);
      expect(await readIntegers(result.overflow.buffer, 8)).toEqual([
        result === rejectedStatus ? 1 : 0
      ]);
    }
    const storedKeys = await readFloats(key.buffer, 12);
    const storedValues = await readFloats(values.buffer, 268);
    expect(storedKeys.slice(2, 4)).toEqual([1, 1]);
    expect(storedKeys.slice(40, 42)).toEqual([1, -1]);
    expect(storedKeys[36]).toBeNaN();
    expect(storedValues.slice(3, 6)).toEqual([-5, 3, 4]);
    expect(storedValues.slice(60, 63)).toEqual([-12, 3, 9]);
    expect(storedValues[54]).toBe(-999);
  } finally {
    fixture.destroy();
  }
});

it('publishes zeros for an empty cache and refreshes failed and recovered replay status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const count = view('uint32', Uint32Array.of(0));
    const requestedCount = view('uint32', Uint32Array.of(1));
    const queryPosition = view('uint32', Uint32Array.of(1));
    const key = view('float32', Float32Array.of(7, NaN));
    const values = view('float32', Float32Array.of(13, NaN));
    const cache = {
      capacity: 2,
      keyValueHeadCount: 1,
      queryWidth: 1,
      valueWidth: 1,
      key: key.view,
      values: values.view,
      status: {count: count.view}
    };
    const rewind = makeCacheStatus(fixture);
    graph.add(
      new GPUNeuralKeyValueCache({
        device,
        operation: 'rewind',
        rewindCount: requestedCount.view,
        output: {cache, status: rewind.status}
      })
    );
    const result = makeOutput(fixture, 1);
    graph.add(
      new GPUNeuralDecodeAttention({
        device,
        cache,
        queryHeadCount: 1,
        query: view('float32', Float32Array.of(1)).view,
        queryPosition: queryPosition.view,
        output: result.output
      })
    );
    await fixture.run();
    expect(await readIntegers(rewind.complete.buffer, 12)).toEqual([0]);
    expect(await readIntegers(rewind.overflow.buffer, 8)).toEqual([0]);
    expect(await readIntegers(count.buffer)).toEqual([0]);
    await expectResult(result, [0]);

    count.buffer.write(Uint32Array.of(1));
    queryPosition.buffer.write(Uint32Array.of(2));
    await fixture.run();
    expect(await readIntegers(rewind.complete.buffer, 12)).toEqual([1]);
    expect(await readIntegers(result.complete.buffer, 8)).toEqual([0]);
    expect(await readFloats(result.values.buffer, 12)).toEqual(
      referenceDecodeAttention([[1]], {capacity: 2, heads: [{keys: [[7]], values: [[13]]}]}, 1, 2)
    );

    queryPosition.buffer.write(Uint32Array.of(0));
    await fixture.run();
    await expectResult(result, [13]);

    for (const badPort of [key, values]) {
      badPort.buffer.write(Float32Array.of(Infinity));
      await fixture.run();
      expect(await readIntegers(rewind.complete.buffer, 12)).toEqual([1]);
      expect(await readIntegers(rewind.overflow.buffer, 8)).toEqual([0]);
      expect(await readIntegers(result.complete.buffer, 8)).toEqual([0]);
      expect(await readFloats(result.values.buffer, 12)).toEqual([NaN]);
      badPort.buffer.write(Float32Array.of(badPort === key ? 7 : 13));
    }
    count.buffer.write(Uint32Array.of(0xffffffff));
    await fixture.run();
    expect(await readIntegers(rewind.complete.buffer, 12)).toEqual([0]);
    expect(await readIntegers(count.buffer)).toEqual([0xffffffff]);
    expect(await readIntegers(result.complete.buffer, 8)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('accepts an exact-fit append and leaves every cache word intact when a batch does not fit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const key = view('float32', Float32Array.of(1, 2, -1, -2, 3, 4, -3, -4), 12);
    const values = view(
      'float32',
      Float32Array.from({length: 16}, (_, index) => -index),
      268
    );
    const count = view('uint32', Uint32Array.of(2), 8);
    const appendKeys = view('float32', Float32Array.of(10, 11, 12, 13));
    const appendValues = view('float32', Float32Array.of(20, 21, 22, 23, 24, 25, 26, 27));
    const cache = {
      capacity: 4,
      keyValueHeadCount: 2,
      queryWidth: 1,
      valueWidth: 2,
      key: key.view,
      values: values.view,
      status: {count: count.view}
    };
    const {status, complete, overflow} = makeCacheStatus(fixture);
    graph.add(
      new GPUNeuralKeyValueCache({
        device,
        operation: 'append',
        tokenCount: 2,
        output: {cache, status},
        key: appendKeys.view,
        inputValues: appendValues.view
      })
    );

    await fixture.run();
    expect(await readIntegers(count.buffer, 8)).toEqual([4]);
    expect(await readIntegers(complete.buffer, 12)).toEqual([1]);
    expect(await readIntegers(overflow.buffer, 8)).toEqual([0]);
    expect(await readFloats(key.buffer, 12)).toEqual([1, 2, 10, 11, 3, 4, 12, 13]);
    expect(await readFloats(values.buffer, 268)).toEqual([
      -0, -1, -2, -3, 20, 21, 22, 23, -8, -9, -10, -11, 24, 25, 26, 27
    ]);

    // Expose just one free slot without clearing it, so even a partial append changes a word.
    count.buffer.write(Uint32Array.of(3), 8);
    appendKeys.buffer.write(Float32Array.of(30, 31, 32, 33));
    appendValues.buffer.write(Float32Array.of(40, 41, 42, 43, 44, 45, 46, 47));
    const keyBefore = await readIntegers(key.buffer);
    const valuesBefore = await readIntegers(values.buffer);
    await fixture.run();
    expect(await readIntegers(count.buffer, 8)).toEqual([3]);
    expect(await readIntegers(complete.buffer, 12)).toEqual([0]);
    expect(await readIntegers(overflow.buffer, 8)).toEqual([1]);
    expect(await readIntegers(key.buffer)).toEqual(keyBefore);
    expect(await readIntegers(values.buffer)).toEqual(valuesBefore);
  } finally {
    fixture.destroy();
  }
});

it('matches seeded grouped append, attention and rewind against a serial cache', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const capacity = 5;
    const key = view('float32', new Float32Array(30), 12);
    const values = view('float32', new Float32Array(20), 268);
    const count = view('uint32', new Uint32Array(1), 8);
    const addedKey = view('float32', new Float32Array(6), 4);
    const addedValues = view('float32', new Float32Array(4), 16);
    const query = view('float32', new Float32Array(12), 20);
    const position = view('uint32', new Uint32Array(1), 4);
    const requested = view('uint32', new Uint32Array(1), 12);
    const cache = {
      capacity,
      keyValueHeadCount: 2,
      queryWidth: 3,
      valueWidth: 2,
      key: key.view,
      values: values.view,
      status: {count: count.view}
    };
    const append = makeCacheStatus(fixture);
    const rewind = makeCacheStatus(fixture);
    const attention = makeOutput(fixture, 8);
    const rotatedAttention = makeOutput(fixture, 8);
    const cosine = [1, 0, -1, 0, 1];
    const sine = [0, 1, 0, -1, 0];
    graph.add(
      new GPUNeuralKeyValueCache({
        device,
        id: 'seeded-append',
        operation: 'append',
        key: addedKey.view,
        inputValues: addedValues.view,
        output: {cache, status: append.status}
      })
    );
    graph.add(
      new GPUNeuralDecodeAttention({
        device,
        queryHeadCount: 4,
        query: query.view,
        queryPosition: position.view,
        cache,
        output: attention.output
      })
    );
    graph.add(
      new GPUNeuralDecodeAttention({
        id: 'seeded-rotary-attention',
        device,
        queryHeadCount: 4,
        query: query.view,
        queryPosition: position.view,
        rotary: {
          rotaryWidth: 2,
          positionCount: capacity,
          cosine: view('float32', Float32Array.from(cosine), 12).view,
          sine: view('float32', Float32Array.from(sine), 16).view
        },
        cache,
        output: rotatedAttention.output
      })
    );
    graph.add(
      new GPUNeuralKeyValueCache({
        device,
        id: 'seeded-rewind',
        operation: 'rewind',
        rewindCount: requested.view,
        output: {cache, status: rewind.status}
      })
    );
    let seed = 197;
    const makeRow = (width: number) =>
      Array.from({length: width}, () => {
        seed = (seed * 16807) % 2147483647;
        return ((seed % 33) - 16) / 16;
      });
    for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
      const oldCount = caseIndex % (capacity + 1);
      const positionWord = (caseIndex * 3) % capacity;
      const rewindCount = (caseIndex * 5) % (capacity + 2);
      const slots = [0, 1].map(() => ({
        keys: Array.from({length: capacity}, () => makeRow(3)),
        values: Array.from({length: capacity}, () => makeRow(2))
      }));
      const payload = [0, 1].map(() => ({keys: [makeRow(3)], values: [makeRow(2)]}));
      const queries = Array.from({length: 4}, () => makeRow(3));
      key.buffer.write(Float32Array.from(slots.flatMap(head => head.keys.flat())), 12);
      values.buffer.write(Float32Array.from(slots.flatMap(head => head.values.flat())), 268);
      count.buffer.write(Uint32Array.of(oldCount), 8);
      addedKey.buffer.write(Float32Array.from(payload.flatMap(head => head.keys.flat())), 4);
      addedValues.buffer.write(Float32Array.from(payload.flatMap(head => head.values.flat())), 16);
      query.buffer.write(Float32Array.from(queries.flat()), 20);
      position.buffer.write(Uint32Array.of(positionWord), 4);
      requested.buffer.write(Uint32Array.of(rewindCount), 12);
      await fixture.run();

      const oracle = {
        capacity,
        heads: slots.map(head => ({
          keys: head.keys.slice(0, oldCount),
          values: head.values.slice(0, oldCount)
        }))
      };
      const appended = appendReferenceCache(oracle, payload);
      if (appended) {
        for (const [head, row] of payload.entries()) {
          slots[head].keys[oldCount] = row.keys[0];
          slots[head].values[oldCount] = row.values[0];
        }
      }
      // Products and the three-term dots are exact on this binary grid. Allow
      // 64 f32 roundoff units for scale, exp, and the five terms of normalization.
      await expectResult(
        attention,
        referenceDecodeAttention(queries, oracle, 2, positionWord),
        64 * 2 ** -24,
        0
      );
      const rotatedQueries = queries.map(([first, second, tail]) => [
        first * cosine[positionWord] - second * sine[positionWord],
        first * sine[positionWord] + second * cosine[positionWord],
        tail
      ]);
      await expectResult(
        rotatedAttention,
        referenceDecodeAttention(rotatedQueries, oracle, 2, positionWord),
        64 * 2 ** -24,
        0
      );
      const rewound = rewindReferenceCache(oracle, rewindCount);
      expect(await readIntegers(append.complete.buffer, 12)).toEqual([Number(appended)]);
      expect(await readIntegers(append.overflow.buffer, 8)).toEqual([Number(!appended)]);
      expect(await readIntegers(rewind.complete.buffer, 12)).toEqual([Number(rewound)]);
      expect(await readIntegers(rewind.overflow.buffer, 8)).toEqual([0]);
      expect(await readIntegers(count.buffer, 8)).toEqual([oracle.heads[0].keys.length]);
      expect(await readFloats(key.buffer, 12)).toEqual(slots.flatMap(head => head.keys.flat()));
      expect(await readFloats(values.buffer, 268)).toEqual(
        slots.flatMap(head => head.values.flat())
      );
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('retains the same logit in prefill and decode through cancellation in any channel order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const query = view('float32', new Float32Array(4));
    const promptQueries = view('float32', new Float32Array(8));
    const key = view('float32', new Float32Array(8));
    const values = view('float32', Float32Array.of(0, 1));
    const result = makeOutput(fixture, 1);
    const prefill = makeOutput(fixture, 2);
    graph.add(
      createGPUNeuralPrefillAttention({
        device,
        batchSize: 1,
        headCount: 1,
        queryCount: 2,
        keyCount: 2,
        queryWidth: 4,
        valueWidth: 1,
        query: promptQueries.view,
        key: key.view,
        inputValues: values.view,
        mask: {values: view('float32', Float32Array.of(0, -Infinity, 0, 0)).view},
        output: prefill.output
      })
    );
    graph.add(
      new GPUNeuralDecodeAttention({
        device,
        queryHeadCount: 1,
        query: query.view,
        cache: {
          capacity: 2,
          keyValueHeadCount: 1,
          queryWidth: 4,
          valueWidth: 1,
          key: key.view,
          values: values.view,
          status: {count: view('uint32', Uint32Array.of(2)).view}
        },
        output: result.output
      })
    );
    for (const {query: queryRow, first, second, dots} of CANCELLING_ATTENTION_CASES) {
      for (const order of [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [2, 0, 3, 1]
      ]) {
        const permute = (row: readonly number[]) => order.map(channel => row[channel]);
        query.buffer.write(Float32Array.from(permute(queryRow)));
        promptQueries.buffer.write(Float32Array.from(permute(queryRow)), 16);
        key.buffer.write(Float32Array.of(...permute(first), ...permute(second)));
        await fixture.run();
        // Both exact dots scale by 1/2 and are 0.5 apart. The centered exp on
        // [-0.5, 0] plus normalization fits 32 f32 roundoff units.
        const expected = 1 / (1 + Math.exp((dots[0] - dots[1]) / 2));
        await expectResult(result, [expected], 32 * 2 ** -24, 0);
        await expectResult(prefill, [0, expected], 32 * 2 ** -24, 0);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('reports the inherited attention limit before centering an out-of-range absolute logit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const query = view('float32', Float32Array.of(2 ** 70));
    const cache = {
      capacity: 1,
      keyValueHeadCount: 1,
      queryWidth: 1,
      valueWidth: 1,
      key: view('float32', Float32Array.of(2 ** 70)).view,
      values: view('float32', Float32Array.of(7)).view,
      status: {count: view('uint32', Uint32Array.of(1)).view}
    };
    const result = makeOutput(fixture, 1);
    graph.add(
      new GPUNeuralDecodeAttention({
        device,
        cache,
        queryHeadCount: 1,
        query: query.view,
        output: result.output
      })
    );
    expect(
      referenceDecodeAttention(
        [[2 ** 70]],
        {
          capacity: 1,
          heads: [{keys: [[2 ** 70]], values: [[7]]}]
        },
        1
      )
    ).toEqual([7]);
    await fixture.run();
    expect(await readIntegers(result.complete.buffer, 8)).toEqual([0]);
    expect(await readFloats(result.values.buffer, 12)).toEqual([NaN]);

    query.buffer.write(Float32Array.of(1));
    await fixture.run();
    await expectResult(result, [7]);
  } finally {
    fixture.destroy();
  }
});

it('projects fp32, signed int8, and offset int4 with straddling rows and short scale groups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const inputWidth = 67;
    const outputWidth = 3;
    const groupSize = 4;
    const groupCount = Math.ceil(inputWidth / groupSize);
    const input = Array.from({length: inputWidth}, (_, channel) => ((channel % 7) - 3) / 4);
    const inputPort = view('float32', Float32Array.from(input), 12);
    const bias = [1, -2, 4];
    const references: {
      result: ReturnType<typeof makeOutput>;
      matrix: number[][];
      bias?: number[];
    }[] = [];
    for (const format of ['float32', 'int8', 'int4'] as const) {
      const rowValues = Array.from({length: outputWidth}, (_, row) =>
        Array.from({length: inputWidth}, (_, channel) => {
          const code = ((channel * 3 + row * 5) % 16) - 8;
          return format === 'int8' ? code * 15 - 3 : code;
        })
      );
      const groupScale = (row: number, group: number) => 2 ** (((row + group) % 3) - 1);
      const matrix = rowValues.map((row, rowIndex) =>
        row.map((code, channel) => code * groupScale(rowIndex, Math.floor(channel / groupSize)))
      );
      let weights: GPUNeuralWeights;
      if (format === 'float32') {
        weights = {format, values: view('float32', Float32Array.from(matrix.flat()), 24).view};
      } else {
        const codes = rowValues.flat();
        const bits = format === 'int4' ? 4 : 8;
        const packed =
          format === 'int4'
            ? Uint8Array.from(
                {length: Math.ceil(codes.length / 2)},
                (_, index) => (codes[2 * index] + 8) | (((codes[2 * index + 1] ?? -8) + 8) << 4)
              )
            : Uint8Array.from(codes);
        const scaleBits = [0x3800, 0x3c00, 0x4000];
        const scales = Uint16Array.from(
          {length: outputWidth * groupCount},
          (_, index) => scaleBits[(Math.floor(index / groupCount) + (index % groupCount)) % 3]
        );
        const words = packNeuralQuantizedWeights(
          packed,
          scales,
          {bits, groupSize},
          outputWidth,
          inputWidth
        );
        weights = {format, groupSize, words: view('uint32', words, 268).view};
      }
      const result = makeOutput(fixture, outputWidth);
      graph.add(
        new GPUNeuralMatVec({
          id: `matvec-${format}`,
          device,
          inputWidth,
          outputWidth,
          output: result.output,
          weights,
          input: inputPort.view,
          bias: view('float32', Float32Array.from(bias), 8).view
        })
      );
      references.push({result, matrix, bias});
      if (format === 'float32') {
        const plain = makeOutput(fixture, outputWidth);
        graph.add(
          new GPUNeuralMatVec({
            id: 'matvec-float32-plain',
            device,
            inputWidth,
            outputWidth,
            output: plain.output,
            weights,
            input: inputPort.view
          })
        );
        references.push({result: plain, matrix});
      }
    }
    await fixture.run();
    for (const {result, matrix, bias} of references)
      await expectResult(result, referenceMatVec(input, matrix, bias), 1e-6, 1e-6);
    let seed = 1117;
    const nextInput = () => {
      seed = (seed * 16807) % 2147483647;
      return ((seed % 33) - 16) / 8;
    };
    for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
      const values = Array.from({length: inputWidth}, nextInput);
      inputPort.buffer.write(Float32Array.from(values), 12);
      await fixture.run();
      // All summands are multiples of 1/16 and the sum of absolute values is
      // below 2^16. Addition and multiplication are exact in f32 on this grid.
      for (const {result, matrix, bias} of references)
        await expectResult(result, referenceMatVec(values, matrix, bias), 0, 0);
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('uses fixed projection reduction order and publishes wide float32 results through the same status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const inputs = [2 ** 26, -(2 ** 26), 1];
    const input = view('float32', Float32Array.from(inputs), 12).view;
    const floatWeights = view('float32', Float32Array.of(1, 1, 1), 16).view;
    const int8Words = packNeuralQuantizedWeights(
      Uint8Array.of(1, 1, 1),
      Uint16Array.of(0x3c00),
      {bits: 8, groupSize: 3},
      1,
      3
    );
    const weights: GPUNeuralWeights[] = [
      {format: 'float32', values: floatWeights},
      {format: 'int8', groupSize: 3, words: view('uint32', int8Words, 20).view}
    ];
    const treeResults = weights.map(matrix => {
      const result = makeOutput(fixture, 1);
      graph.add(
        new GPUNeuralMatVec({
          id: `tree-${matrix.format}`,
          device,
          inputWidth: 3,
          outputWidth: 1,
          input,
          weights: matrix,
          output: result.output
        })
      );
      return result;
    });
    const inputWidth = 65537;
    const wideInputs = new Float32Array(inputWidth);
    wideInputs[0] = 2;
    wideInputs[inputWidth - 1] = 3;
    const wideWeights = new Float32Array(inputWidth);
    wideWeights[0] = 4;
    wideWeights[inputWidth - 1] = -1;
    const wideInput = view('float32', wideInputs, 12);
    const wide = makeOutput(fixture, 1);
    graph.add(
      new GPUNeuralMatVec({
        id: 'wide-float32',
        device,
        inputWidth,
        outputWidth: 1,
        input: wideInput.view,
        weights: {format: 'float32', values: view('float32', wideWeights, 268).view},
        output: wide.output
      })
    );
    await fixture.run();
    // Both lane trees add channels 0 and 2 first. The unit is lost before channel 1 cancels.
    expect(inputs.reduce((sum, value) => Math.fround(sum + value), 0)).toBe(1);
    for (const result of treeResults) await expectResult(result, [0], 0, 0);
    await expectResult(wide, [5], 0, 0);

    wideInput.buffer.write(Float32Array.of(NaN), 12 + 4 * (inputWidth - 1));
    await fixture.run();
    expect(await readIntegers(wide.complete.buffer, 8)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('normalizes uncentered rows including large magnitudes, and preserves the SwiGLU tail', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const width = 65;
    const rows = [
      Array.from(Float32Array.from({length: width}, (_, channel) => 2 + channel / 8)),
      Array.from(
        Float32Array.from({length: width}, (_, channel) => (channel % 2 ? -1 : 1) * 2 ** 120)
      ),
      Array.from(Float32Array.from({length: width}, () => 0))
    ];
    const scale = Array.from({length: width}, (_, channel) => ((channel % 7) - 3) / 2);
    const epsilon = view('float32', getGPUNeuralRMSNormParameterValues(0.25));
    const input = view('float32', Float32Array.from(rows.flat()), 16);
    const rms = makeOutput(fixture, width * rows.length);
    graph.add(
      new GPUNeuralRMSNorm({
        device,
        width,
        rowCount: rows.length,
        input: input.view,
        parameters: epsilon.view,
        scale: view('float32', Float32Array.from(scale), 12).view,
        output: rms.output
      })
    );
    const gate = [0, -2, 4, -130, 90];
    const up = Array.from(Float32Array.of(-10, 3, -5, 1e38, 0.25));
    const gatePort = view('float32', Float32Array.from(gate), 20);
    const upPort = view('float32', Float32Array.from(up), 12);
    const swi = makeOutput(fixture, gate.length);
    graph.add(
      new GPUNeuralSwiGLU({
        device,
        width: gate.length,
        gate: gatePort.view,
        up: upPort.view,
        output: swi.output
      })
    );
    await fixture.run();
    await expectResult(rms, referenceRMSNorm(rows, 0.25, scale));
    await expectResult(swi, referenceSwiGLU(gate, up), 0, 2e-5);

    epsilon.buffer.write(Float32Array.of(NaN));
    await fixture.run();
    expect(await readIntegers(rms.complete.buffer, 8)).toEqual([0]);
    expect((await readFloats(rms.values.buffer, 12)).every(Number.isNaN)).toBe(true);
    epsilon.buffer.write(getGPUNeuralRMSNormParameterValues(1));
    await fixture.run();
    await expectResult(rms, referenceRMSNorm(rows, 1, scale));
    let seed = 1909;
    const nextValue = () => {
      seed = (seed * 16807) % 2147483647;
      return ((seed % 129) - 64) / 16;
    };
    for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
      const data = rows.map(() => Array.from({length: width}, nextValue));
      const gates = gate.map(nextValue);
      const ups = up.map(nextValue);
      const offset = 2 ** ((caseIndex % 7) - 3);
      input.buffer.write(Float32Array.from(data.flat()), 16);
      gatePort.buffer.write(Float32Array.from(gates), 20);
      upPort.buffer.write(Float32Array.from(ups), 12);
      epsilon.buffer.write(getGPUNeuralRMSNormParameterValues(offset));
      await fixture.run();
      // Bounded dyadic samples and positive epsilon. The normalized sum uses a
      // depth-six tree and inverse sqrt; SiLU adds one exp on [-4, 4] and two
      // products/divisions. Allow 64 f32 roundoff units in either result.
      const roundoff = 64 * 2 ** -24;
      await expectResult(rms, referenceRMSNorm(data, offset, scale), roundoff, roundoff);
      await expectResult(swi, referenceSwiGLU(gates, ups), roundoff, roundoff);
    }
    for (const invalid of [NaN, Infinity]) {
      input.buffer.write(Float32Array.of(invalid), 16);
      gatePort.buffer.write(Float32Array.of(invalid), 20);
      await fixture.run();
      expect(await readIntegers(rms.complete.buffer, 8)).toEqual([0]);
      expect((await readFloats(rms.values.buffer, 12)).slice(0, width)).toEqual(
        Array(width).fill(NaN)
      );
      expect(await readIntegers(swi.complete.buffer, 8)).toEqual([0]);
      expect((await readFloats(swi.values.buffer, 12))[0]).toBeNaN();
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('publishes the closed-form results and certificates for singleton decode tensors', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const input = view('float32', Float32Array.of(-2), 12);
    const output = makeOutput(fixture, 1);
    const projection = makeOutput(fixture, 1);
    const activation = makeOutput(fixture, 1);
    const epsilon = view('float32', Float32Array.of(5), 4);
    graph.add(
      new GPUNeuralRMSNorm({
        device,
        rowCount: 1,
        width: 1,
        input: input.view,
        parameters: epsilon.view,
        output: output.output
      })
    );
    graph.add(
      new GPUNeuralMatVec({
        device,
        inputWidth: 1,
        outputWidth: 1,
        input: input.view,
        weights: {format: 'float32', values: view('float32', Float32Array.of(3)).view},
        output: projection.output
      })
    );
    graph.add(
      new GPUNeuralSwiGLU({
        device,
        width: 1,
        gate: input.view,
        up: view('float32', Float32Array.of(-3)).view,
        output: activation.output
      })
    );
    await fixture.run();
    // Squared input plus epsilon is exactly nine. Inverse sqrt and final
    // multiply cost at most eight f32 roundoff units on this interval.
    await expectResult(output, [-2 / 3], 8 * 2 ** -24, 0);
    await expectResult(projection, [-6], 0, 0);
    // The exp on 2 has a seven-ULP bound and contributes through one division.
    await expectResult(activation, [6 / (1 + Math.exp(2))], 32 * 2 ** -24, 0);
    input.buffer.write(Float32Array.of(Infinity), 12);
    await fixture.run();
    for (const result of [output, activation, projection]) {
      expect(await readIntegers(result.complete.buffer, 8)).toEqual([0]);
      expect(Number.isFinite((await readFloats(result.values.buffer, 12))[0])).toBe(false);
    }
  } finally {
    fixture.destroy();
  }
});

it('clears RMSNorm completeness when a nonzero gain follows underflow of the intermediate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const rows = [[2 ** 80, 2 ** -70]];
    const gains = [1, 2 ** 127];
    const epsilon = 1;
    const input = view('float32', Float32Array.from(rows[0]));
    const scale = view('float32', Float32Array.from(gains));
    const result = makeOutput(fixture, 2);
    graph.add(
      new GPUNeuralRMSNorm({
        device,
        width: 2,
        rowCount: 1,
        input: input.view,
        output: result.output,
        scale: scale.view,
        parameters: view('float32', getGPUNeuralRMSNormParameterValues(epsilon)).view
      })
    );
    const ideal = referenceRMSNorm(rows, epsilon, gains);
    const expected = Math.SQRT2 * 2 ** -23;
    expect(Math.abs(ideal[1] / expected - 1)).toBeLessThan(1e-12);
    await fixture.run();
    expect(await readIntegers(result.complete.buffer, 8)).toEqual([0]);
    const actual = await readFloats(result.values.buffer, 12);
    expect(Math.abs(actual[0] / ideal[0] - 1)).toBeLessThan(1e-6);
    expect(actual[1]).toBeNaN();

    // This replay keeps the normalized intermediate in range and includes a small result.
    const recoverable = [2 ** 80, 2 ** -44];
    const recoveryGains = [1, 2 ** 100];
    input.buffer.write(Float32Array.from(recoverable));
    scale.buffer.write(Float32Array.from(recoveryGains));
    await fixture.run();
    await expectResult(result, referenceRMSNorm([recoverable], epsilon, recoveryGains), 0, 1e-6);
  } finally {
    fixture.destroy();
  }
});

it('gates a sampler leaf with opaque three-axis geometry on repeated encodings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const predicate = view('uint32', Uint32Array.of(0), 8);
  const destination = view('uint32', new Uint32Array(3));
  const leaf = {
    type: 'compute',
    id: 'opaque-geometry',
    resources: [{buffer: destination.view, usage: 'storage-write'}],
    compile: ({device: compileDevice}) => {
      const kernel = new Kernel(compileDevice, {
        source: /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> outputWords: array<u32>;
@compute @workgroup_size(1) fn main(
  @builtin(workgroup_id) block: vec3<u32>, @builtin(num_workgroups) dimensions: vec3<u32>
) {
  if (all(block == vec3<u32>(0u))) {
    outputWords[0] = dimensions.x;
    outputWords[1] = dimensions.y;
    outputWords[2] = dimensions.z;
  }
}`,
        shaderLayout: {bindings: [{name: 'outputWords', type: 'storage', group: 0, location: 0}]}
      });
      return {
        encode: ({computePass, getBuffer}) =>
          kernel.dispatch(computePass, {
            x: 2,
            y: 3,
            z: 2,
            bindings: {outputWords: getViewBinding(destination.view, getBuffer)}
          }),
        destroy: () => kernel.destroy()
      };
    }
  } satisfies GPUCommandGraphComputeNode;
  try {
    const gate = createSamplerPrimitiveGate(graph, 'opaque-sampler', [], [leaf]);
    graph.add([
      gate.upload,
      createWGSLKernelNode(graph, {
        id: 'opaque-sampler-control',
        operation: 'opaque-sampler',
        invocationCount: 1,
        bindings: [getWGSLKernelBinding('predicate', predicate.view), ...gate.bindings],
        body: gate.updateWGSL('predicate[predicateOffset] != 0u')
      }),
      gate.gatePrimitive(leaf)
    ]);
    const untouched = Uint32Array.of(99, 99, 99);
    for (const enabled of [0, 5, 0, 1]) {
      predicate.buffer.write(Uint32Array.of(enabled), 8);
      destination.buffer.write(untouched);
      await fixture.run();
      const expected = enabled ? [2, 3, 2] : Array.from(untouched);
      expect(await readIntegers(destination.buffer)).toEqual(expected);
    }
  } finally {
    fixture.destroy();
  }
});

it('selects greedy ties across workgroups and replays seeded top-k, top-p and temperature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const vocabularySize = 259;
    const logits = new Float32Array(vocabularySize).fill(-Infinity);
    logits.set([0, Math.log(4), Math.log(2), NaN, 0]);
    const input = view('float32', logits);
    const key = {seed: 0, scenario: 0, cell: 0, step: 0, draw: 0};
    const parameters = view('uint32', getGPUNeuralTokenSamplingParameterValues(key), 12);
    const sample = view('uint32', Uint32Array.of(99), 12);
    const greedy = view('uint32', Uint32Array.of(99), 12);
    const sampleComplete = view('uint32', Uint32Array.of(99), 8);
    const greedyComplete = view('uint32', Uint32Array.of(99), 8);
    graph.add(
      new GPUNeuralTokenSampling({
        id: 'sample',
        device,
        vocabularySize,
        logits: input.view,
        mode: 'sample',
        parameters: parameters.view,
        output: {token: sample.view, status: {complete: sampleComplete.view}}
      })
    );
    graph.add(
      new GPUNeuralTokenSampling({
        id: 'greedy',
        device,
        vocabularySize,
        logits: input.view,
        mode: 'greedy',
        output: {token: greedy.view, status: {complete: greedyComplete.view}}
      })
    );
    const cases: {options: GPUNeuralTokenSamplingParameters; expected: number}[] = [
      {options: key, expected: 2},
      {options: key, expected: 2},
      {options: {...key, scenario: 1}, expected: 4},
      {options: {...key, scenario: 1, topK: 2}, expected: 2},
      {options: {...key, scenario: 1, topP: 0.65}, expected: 2},
      {options: {...key, scenario: 1, topK: 2, topP: 0.6}, expected: 1},
      {options: {...key, cell: 1}, expected: 1},
      {options: {...key, cell: 1, temperature: 4}, expected: 2}
    ];
    for (const {options, expected} of cases) {
      parameters.buffer.write(getGPUNeuralTokenSamplingParameterValues(options), 12);
      await fixture.run();
      expect(
        referenceToken(Array.from(logits), {
          ...options,
          uniform: getCounterRandomSample(options).uniform
        })
      ).toBe(expected);
      expect(await readIntegers(sample.buffer, 12)).toEqual([expected]);
      expect(await readIntegers(greedy.buffer, 12)).toEqual([1]);
      expect(await readIntegers(sampleComplete.buffer, 8)).toEqual([1]);
      expect(await readIntegers(greedyComplete.buffer, 8)).toEqual([1]);
    }
    let state = 1717;
    const next = () => {
      state = (state * 16807) % 2147483647;
      return state;
    };
    for (let caseIndex = 0; caseIndex < 24; caseIndex++) {
      logits.fill(-Infinity);
      for (const [index, row] of [7, 47, 93, 152, 258].entries()) {
        logits[row] = ((next() % 9) - 4) / 2 + index / 32;
      }
      logits[0] = Infinity;
      logits[3] = NaN;
      const options = {
        seed: next(),
        scenario: next(),
        cell: next(),
        step: next(),
        draw: next(),
        topK: 2 + (caseIndex % 4),
        topP: [0.75, 0.875, 1][caseIndex % 3],
        temperature: [0.5, 1, 2][caseIndex % 3]
      };
      const uniform = (referencePhiloxWord(options) >>> 8) / 2 ** 24;
      const scores = Array.from(logits);
      const expected = referenceToken(scores, {...options, uniform});
      // A conservative 2^-12 perturbation of both thresholds exceeds the f32
      // rounding budget of five masses (scores in [-4, 0] before temperature).
      for (const direction of [-1, 1]) {
        expect(
          referenceToken(scores, {
            ...options,
            uniform: uniform + direction * 2 ** -12,
            topP: Math.min(1, options.topP + direction * 2 ** -12)
          })
        ).toBe(expected);
      }
      input.buffer.write(logits);
      parameters.buffer.write(getGPUNeuralTokenSamplingParameterValues(options), 12);
      await fixture.run();
      expect(await readIntegers(sample.buffer, 12)).toEqual([expected]);
      expect(await readIntegers(greedy.buffer, 12)).toEqual([referenceToken(scores)]);
      expect(await readIntegers(sampleComplete.buffer, 8)).toEqual([1]);
      expect(await readIntegers(greedyComplete.buffer, 8)).toEqual([1]);
    }
    logits.fill(-Infinity);
    logits[17] = -0;
    logits[258] = +0;
    input.buffer.write(logits);
    parameters.buffer.write(getGPUNeuralTokenSamplingParameterValues({...key, topP: 0.5}), 12);
    await fixture.run();
    expect(await readIntegers(greedy.buffer, 12)).toEqual([17]);
    expect(await readIntegers(sample.buffer, 12)).toEqual([17]);

    logits[17] = -Infinity;
    input.buffer.write(logits);
    parameters.buffer.write(getGPUNeuralTokenSamplingParameterValues(key), 12);
    await fixture.run();
    expect(await readIntegers(greedy.buffer, 12)).toEqual([258]);
    expect(await readIntegers(sample.buffer, 12)).toEqual([258]);
    expect(await readIntegers(greedyComplete.buffer, 8)).toEqual([1]);
    expect(await readIntegers(sampleComplete.buffer, 8)).toEqual([1]);

    parameters.buffer.write(
      getGPUNeuralTokenSamplingParameterValues({...key, topK: vocabularySize + 1}),
      12
    );
    await fixture.run();
    expect(await readIntegers(sample.buffer, 12)).toEqual([0xffffffff]);
    expect(await readIntegers(sampleComplete.buffer, 8)).toEqual([0]);
    expect(await readIntegers(greedyComplete.buffer, 8)).toEqual([1]);

    logits.fill(NaN);
    input.buffer.write(logits);
    parameters.buffer.write(getGPUNeuralTokenSamplingParameterValues(key), 12);
    await fixture.run();
    expect(await readIntegers(sample.buffer, 12)).toEqual([0xffffffff]);
    expect(await readIntegers(greedy.buffer, 12)).toEqual([0xffffffff]);
    expect(await readIntegers(sampleComplete.buffer, 8)).toEqual([0]);
    expect(await readIntegers(greedyComplete.buffer, 8)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('feeds seed, step and draw through to literal Philox golden token IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const key = {seed: 0, scenario: 0, cell: 0, step: 0, draw: 0};
    const parameters = view('uint32', getGPUNeuralTokenSamplingParameterValues(key), 12);
    const token = view('uint32', Uint32Array.of(99));
    const complete = view('uint32', Uint32Array.of(99));
    graph.add(
      new GPUNeuralTokenSampling({
        device,
        vocabularySize: 8,
        mode: 'sample',
        parameters: parameters.view,
        logits: view('float32', new Float32Array(8)).view,
        output: {token: token.view, status: {complete: complete.view}}
      })
    );
    // With eight equally weighted tokens, the top three bits of the independent
    // Philox golden first words 0xad5b7105, 0x85c20d1d, 0xca2cbeb8 and 0x1265e6e2
    // give the expected token IDs for these addresses.
    const cases = [
      {options: key, expected: 5},
      {options: {...key, seed: 1}, expected: 4},
      {options: {...key, step: 1}, expected: 6},
      {options: {...key, draw: 1}, expected: 0}
    ];
    for (const {options, expected} of cases) {
      parameters.buffer.write(getGPUNeuralTokenSamplingParameterValues(options), 12);
      await fixture.run();
      expect(await readIntegers(token.buffer)).toEqual([expected]);
      expect(await readIntegers(complete.buffer)).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('chooses the correct original ID from unequal two-token masses, including tiny logits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  try {
    const key = {seed: 0, scenario: 0, cell: 0, step: 0, draw: 0};
    const logits = view('float32', new Float32Array(2), 16);
    const parameters = view('uint32', getGPUNeuralTokenSamplingParameterValues(key), 12);
    const token = view('uint32', Uint32Array.of(99));
    const complete = view('uint32', Uint32Array.of(99));
    graph.add(
      new GPUNeuralTokenSampling({
        device,
        vocabularySize: 2,
        mode: 'sample',
        parameters: parameters.view,
        logits: logits.view,
        output: {token: token.view, status: {complete: complete.view}}
      })
    );
    const minimum = 2 ** -126;
    const cases = [
      // Sorted masses [1, 1/2] belong to original tokens [1, 0]. The independent
      // Philox draws 0xad5b7105 and 0x85c20d1d lie on opposite sides of 2/3.
      {scores: [Math.log(0.5), 0], temperature: 1, seed: 0, expected: 0},
      {scores: [Math.log(0.5), 0], temperature: 1, seed: 1, expected: 1},
      // Draw 0x85c20d1d is above 1/2 but below 1 / (1 + exp(-0.5)).
      {scores: [1.5 * minimum, minimum], temperature: minimum, seed: 1, expected: 0},
      // The exact normalized difference is -1.5, so draw 0xad5b7105 is below
      // the first token's probability 1 / (1 + exp(-1.5)) even if operands flush.
      {scores: [0.75 * minimum, -0.75 * minimum], temperature: minimum, seed: 0, expected: 0}
    ];
    for (const {scores, temperature, seed, expected} of cases) {
      logits.buffer.write(Float32Array.from(scores), 16);
      parameters.buffer.write(
        getGPUNeuralTokenSamplingParameterValues({...key, seed, temperature}),
        12
      );
      await fixture.run();
      expect(await readIntegers(token.buffer)).toEqual([expected]);
      expect(await readIntegers(complete.buffer)).toEqual([1]);
    }
    for (const word of [1, 2]) {
      for (const invalid of [-1, 0, Infinity, NaN]) {
        const packed = getGPUNeuralTokenSamplingParameterValues(key);
        new Float32Array(packed.buffer)[word] = invalid;
        parameters.buffer.write(packed, 12);
        await fixture.run();
        expect(await readIntegers(token.buffer)).toEqual([0xffffffff]);
        expect(await readIntegers(complete.buffer)).toEqual([0]);
      }
    }
  } finally {
    fixture.destroy();
  }
});
