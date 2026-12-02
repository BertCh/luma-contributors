// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {
  CompiledGPUCommandGraph,
  createTransientView,
  GPUCommandGraph
} from '@luma.gl/graph/gpu-core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, type MockInstance, test, vi} from 'vitest';
import {
  diagnoseFloat32Narrowing,
  mergeNumericNarrowingReports,
  summarizeNarrowingReference,
  summarizeInteger64Reference,
  summarizeDecimal128Reference,
  normalizeDecimal128Comparison,
  GPUWideNumericScan,
  type GPUWideNumericScanProps
} from '../../../src/dataframe-analysis/column-profile/index';
import {runWideNumericKernel} from '../../../src/dataframe-analysis/column-profile/wide-numeric-gpu-runner';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

test('integer maximum error subtracts exact source values before converting to Number', () => {
  for (const [format, values, maximum] of [
    ['uint64', [(1n << 64n) - 1n, (1n << 63n) + 1n, null], 1n],
    ['int64', [-(1n << 63n) + 1n, (1n << 63n) - 1n], 1n],
    // This lies one integer above a halfway boundary but Number() rounds it back to the tie.
    ['uint64', [(1n << 63n) + (1n << 39n) + 1n], (1n << 39n) - 1n]
  ] as const) {
    const report = diagnoseFloat32Narrowing(format, values);
    expect(report.maximumAbsoluteError).toBe(maximum);
    expect(report.inexactCount).toBe(values.filter(value => value !== null).length);
    expect(report).toEqual(summarizeNarrowingReference(format, values));
  }
  const empty = diagnoseFloat32Narrowing('int64', []);
  expect(empty.maximumAbsoluteError).toBe(0n);
  expect(
    mergeNumericNarrowingReports([empty, diagnoseFloat32Narrowing('int64', [16777217n])], 'int64')
      .maximumAbsoluteError
  ).toBe(1n);
});

test('Float64 error and overflow remain distinct from exact integer errors', () => {
  const report = diagnoseFloat32Narrowing('float64', [1, 16777217, null, Infinity, 1e300]);
  expect(report).toMatchObject({
    maximumAbsoluteError: 1,
    nullCount: 1,
    inexactCount: 1,
    nonFiniteCount: 1,
    overflowCount: 1,
    verdict: 'refused'
  });
});

test('CPU exact summaries retain sums beyond the input word width and decimal scale', () => {
  const maximum = (1n << 63n) - 1n;
  expect(summarizeInteger64Reference([maximum, maximum, null, -1n], true)).toEqual({
    count: 3,
    nullCount: 1,
    minimum: -1n,
    maximum,
    sum: (1n << 64n) - 3n
  });
  const decimalMaximum = (1n << 127n) - 1n;
  expect(summarizeDecimal128Reference([decimalMaximum, decimalMaximum, null, -1n], 3)).toEqual({
    count: 3,
    nullCount: 1,
    minimum: -1n,
    maximum: decimalMaximum,
    sum: (1n << 128n) - 3n,
    scale: 3
  });
  expect(normalizeDecimal128Comparison('>=', 12345n, 3, 2)).toEqual({
    kind: 'compare',
    operator: '>=',
    threshold: 1235n
  });
});

test('wide scans validate layout, exact counter limit and node budget at construction', () => {
  const chunk = {length: 2, byteStride: 8, byteOffset: 0};
  const props = {
    id: 'wide-test',
    words: {format: 'uint32x2', length: 2, data: [chunk]},
    output: {format: 'uint32', byteOffset: 0, length: 6, byteStride: 4},
    resultWordCount: 6,
    phaseBodies: ['', '']
  } as unknown as GPUWideNumericScanProps;
  expect(new GPUWideNumericScan(props).estimatedCommandNodeCount).toBe(2);
  expect(
    () =>
      new GPUWideNumericScan({
        ...props,
        words: {...props.words, length: 2 ** 32} as typeof props.words
      })
  ).toThrow(/wide-test rowCount.*4294967295/);
  expect(() => new GPUWideNumericScan({...props, phaseBodies: Array(32769).fill('')})).toThrow(
    /wide-test estimated command node count/
  );
  expect(
    () =>
      new GPUWideNumericScan({
        ...props,
        validity: {data: []} as unknown as NonNullable<GPUWideNumericScanProps['validity']>
      })
  ).toThrow(/wide-test validity/);
});

test.each([
  'none',
  'phase list and props',
  'vector descriptors'
])('wide scan publishes the captured phase and chunk kernels (changed: %s)', mutation => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const words = new GPUVector({
    name: 'words',
    type: 'data',
    format: 'uint32x2',
    ownsData: true,
    data: [1, 2].map(
      length =>
        new GPUData({
          format: 'uint32x2',
          length,
          ownsBuffer: true,
          buffer: device.createBuffer({byteLength: length * 8, usage: Buffer.STORAGE})
        })
    )
  });
  const validity = new GPUVector({
    name: 'validity',
    type: 'data',
    format: 'uint32',
    ownsData: true,
    data: [1, 2].map(
      length =>
        new GPUData({
          format: 'uint32',
          length,
          ownsBuffer: true,
          buffer: device.createBuffer({byteLength: length * 4, usage: Buffer.STORAGE})
        })
    )
  });
  const expectedPhases = ['atomicAdd(&result[0], pair.x);', 'atomicMax(&result[1], pair.y);'];
  const output = createTransientView(graph, 'result', 'uint32', 4);
  const chunk = words.data[1];
  const validChunk = validity.data[1];
  try {
    const props = {
      id: 'wide-test',
      words,
      validity,
      output,
      resultWordCount: 2,
      phaseBodies: [...expectedPhases],
      selectionExpression: 'pair.x > 0u'
    };
    const scan = new GPUWideNumericScan(props);
    if (mutation === 'phase list and props') {
      props.phaseBodies[0] = 'atomicStore(&result[2], 0u);';
      props.phaseBodies.push('atomicStore(&result[3], 0u);');
      props.output = createTransientView(graph, 'replacement', 'uint32', 1);
      props.selectionExpression = 'false';
    }
    if (mutation === 'vector descriptors') {
      words.data[1] = words.data[0];
      validity.data[1] = validity.data[0];
    }
    const nodes = scan.getCommandNodes(graph);
    expect(nodes).toHaveLength(scan.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toEqual([
      'wide-test-phase-0-chunk-0',
      'wide-test-phase-0-chunk-1',
      'wide-test-phase-1-chunk-0',
      'wide-test-phase-1-chunk-1'
    ]);
    for (const [index, node] of nodes.entries()) {
      if (node.type !== 'compute') throw new Error('Expected a wide scan compute node');
      expect(node.kernel).toMatchObject({
        entryPoint: 'main',
        workgroupSize: [256, 1, 1],
        bindings: [
          {name: 'words', location: 0, group: 0, type: 'read-only-storage'},
          {name: 'result', location: 1, group: 0, type: 'storage'},
          {name: 'validity', location: 2, group: 0, type: 'read-only-storage'}
        ]
      });
      const [wordsUse, resultUse, validityUse] = node.resources ?? [];
      if (!resultUse || !('buffer' in resultUse)) {
        throw new Error('Expected a wide scan result buffer');
      }
      expect(resultUse.buffer).toBe(output);
      expect(node.kernel?.source).toContain(expectedPhases[Math.floor(index / 2)]);
      expect(node.kernel?.source).toContain('present && (pair.x > 0u)');
      expect(node.kernel?.source).toContain(`let globalRow = ${index % 2}u + index;`);
      if (index % 2 === 1) {
        if (
          !wordsUse ||
          !('buffer' in wordsUse) ||
          !('buffer' in wordsUse.buffer) ||
          !validityUse ||
          !('buffer' in validityUse) ||
          !('buffer' in validityUse.buffer)
        ) {
          throw new Error('Expected packed wide scan input views');
        }
        expect(wordsUse.buffer.length).toBe(2);
        expect(wordsUse.buffer.buffer).toBe(graph.importGPUData('check-words', chunk).buffer);
        expect(validityUse.buffer.length).toBe(2);
        expect(validityUse.buffer.buffer).toBe(
          graph.importGPUData('check-validity', validChunk).buffer
        );
      }
    }
  } finally {
    words.data[1] = chunk;
    validity.data[1] = validChunk;
    words.destroy();
    validity.destroy();
    device.destroy();
  }
});

function emptyWords(): GPUVector<'uint32x2'> {
  return new GPUVector({name: 'empty', type: 'data', format: 'uint32x2', data: []});
}

test('wide numeric runner rejects graph creation before allocating a result buffer', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 16});
  const createBuffer = vi.spyOn(device, 'createBuffer');
  const activeBuffers = device.statsManager.getStats('GPU Resource Counts').get('Buffers Active');
  const baseline = activeBuffers.count;
  try {
    await expect(
      runWideNumericKernel({
        device,
        id: 'wide-graph-failure',
        words: emptyWords(),
        phaseBodies: [''],
        resultWordCount: 1
      })
    ).rejects.toThrow('GPUCommandGraph requires a WebGPU device');
    expect(createBuffer).not.toHaveBeenCalled();
    expect(activeBuffers.count).toBe(baseline);
  } finally {
    createBuffer.mockRestore();
    device.destroy();
  }
});

test.each([
  'encode',
  'cleanup',
  'success'
] as const)('wide numeric runner releases its buffer and encoder after %s', async outcome => {
  const device = createNullWebGPUDevice();
  const activeBuffers = device.statsManager.getStats('GPU Resource Counts').get('Buffers Active');
  const baseline = activeBuffers.count;
  const failure = new Error(`injected ${outcome} failure`);
  const createEncoder = device.createCommandEncoder.bind(device);
  let encoder: CommandEncoder | undefined;
  let destroyEncoder: MockInstance<CommandEncoder['destroy']> | undefined;
  const createEncoderSpy = vi.spyOn(device, 'createCommandEncoder').mockImplementation(props => {
    encoder = createEncoder(props);
    destroyEncoder = vi.spyOn(encoder, 'destroy');
    return encoder;
  });
  const encode = vi.spyOn(CompiledGPUCommandGraph.prototype, 'encode');
  const destroyCompiled = CompiledGPUCommandGraph.prototype.destroy;
  const destroy = vi.spyOn(CompiledGPUCommandGraph.prototype, 'destroy');
  if (outcome === 'encode') {
    encode.mockImplementationOnce(() => {
      throw failure;
    });
  } else if (outcome === 'cleanup') {
    destroy.mockImplementationOnce(function (this: CompiledGPUCommandGraph) {
      destroyCompiled.call(this);
      throw failure;
    });
  }
  try {
    const result = runWideNumericKernel({
      device,
      id: 'wide-runner-test',
      words: emptyWords(),
      phaseBodies: [''],
      initialWords: Uint32Array.of(37),
      resultWordCount: 1
    });
    if (outcome === 'success') {
      await expect(result).resolves.toEqual(Uint32Array.of(37));
    } else {
      await expect(result).rejects.toThrow(failure);
    }
    expect(encode).toHaveBeenCalledOnce();
    expect(destroy).toHaveBeenCalledOnce();
    expect(encoder?.destroyed).toBe(true);
    expect(destroyEncoder).toHaveBeenCalledOnce();
    expect(activeBuffers.count).toBe(baseline);
  } finally {
    destroyEncoder?.mockRestore();
    createEncoderSpy.mockRestore();
    encode.mockRestore();
    destroy.mockRestore();
    device.destroy();
  }
});
