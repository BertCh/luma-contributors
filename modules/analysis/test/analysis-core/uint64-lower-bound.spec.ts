// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getUint64LowerBoundShaderModule} from '../../src/analysis-core/kernels/binary-search-wgsl';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../src/testing/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  computeUint64LowerBoundOnCPU,
  SORTED_UINT64_KEYS,
  UINT64_LOWER_BOUND_CASES
} from './uint64-lower-bound-oracle';

function getWords(key: bigint): [low: number, high: number] {
  return [Number(key & 0xffffffffn), Number(key >> 32n)];
}

it('matches BigInt lower bounds for queries in each word order against low-first storage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prefixWordCount = 3;
  const storage = Uint32Array.from([
    0xdeadbeef,
    0x12345678,
    0xffffffff,
    ...SORTED_UINT64_KEYS.flatMap(getWords)
  ]);
  // Each lane covers every case. Shifting the second lane makes copying the first lane's result
  // detectable, including the transition from the empty range at zero to the empty range at five.
  const lowFirstCases = [...UINT64_LOWER_BOUND_CASES.slice(1), UINT64_LOWER_BOUND_CASES[0]];
  const queries = Uint32Array.from(
    UINT64_LOWER_BOUND_CASES.flatMap(({first, last, key}, index) => {
      const [low, high] = getWords(key);
      const lowFirst = lowFirstCases[index];
      return [first, last, high, low, lowFirst.first, lowFirst.last, ...getWords(lowFirst.key)];
    })
  );
  const resultLength = UINT64_LOWER_BOUND_CASES.length * 2 + 1;
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const graph = new GPUCommandGraph(device, {id: 'uint64-lower-bound'});
    const keyBuffer = createInputBuffer(device, storage);
    buffers.push(keyBuffer);
    const singleKeyBuffer = createInputBuffer(device, Uint32Array.of(2, 0));
    buffers.push(singleKeyBuffer);
    const queryBuffer = createInputBuffer(device, queries);
    buffers.push(queryBuffer);
    const resultBuffer = createOutputBuffer(device, resultLength);
    buffers.push(resultBuffer);
    const backing = importGraphBuffer(graph, 'keys', keyBuffer, 'uint32', storage.length);
    const keys = graph.createDataView(backing.buffer, {
      format: 'uint32x2',
      length: SORTED_UINT64_KEYS.length,
      byteOffset: prefixWordCount * Uint32Array.BYTES_PER_ELEMENT
    });
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'uint64-lower-bound',
        operation: 'WGSLKernelTest',
        bindings: [
          {name: 'keys', view: keys, type: 'u32', access: 'read'},
          {
            name: 'key',
            view: importGraphBuffer(graph, 'key', singleKeyBuffer, 'uint32x2', 1),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'queries',
            view: importGraphBuffer(graph, 'queries', queryBuffer, 'uint32', queries.length),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'result',
            view: importGraphBuffer(graph, 'result', resultBuffer, 'uint32', resultLength),
            type: 'u32',
            access: 'read_write'
          }
        ],
        invocationCount: UINT64_LOWER_BOUND_CASES.length,
        modules: [
          getUint64LowerBoundShaderModule('keys', 'PackedKeys'),
          getUint64LowerBoundShaderModule('key', 'Keys')
        ],
        body: `let queryOffset = queriesOffset + 8u * index;
  let highFirst = vec2u(queries[queryOffset + 2u], queries[queryOffset + 3u]);
  let lowFirst = vec2u(queries[queryOffset + 6u], queries[queryOffset + 7u]);
  result[resultOffset + 2u * index] =
    lowerBoundPackedKeys(queries[queryOffset], queries[queryOffset + 1u], highFirst);
  result[resultOffset + 2u * index + 1u] =
    lowerBoundPackedKeys(queries[queryOffset + 4u], queries[queryOffset + 5u], lowFirst.yx);
  if (index == 0u) {
    result[resultOffset + 2u * INVOCATION_COUNT] = lowerBoundKeys(0u, 1u, vec2u(0u, 3u));
  }`
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const expected = UINT64_LOWER_BOUND_CASES.flatMap((highFirst, index) =>
      [highFirst, lowFirstCases[index]].map(({first, last, key}) =>
        computeUint64LowerBoundOnCPU(SORTED_UINT64_KEYS, first, last, key)
      )
    );
    // Searching the single stored key 2 for query 3 must return 1 even with a binding named key.
    expect(await readUint32(resultBuffer)).toEqual([...expected, 1]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
