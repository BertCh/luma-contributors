// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUKeyLookup} from '../../../src/dataframe-analysis/key-join/gpu-key-lookup';
import {GPUValueCube} from '../../../src/dataframe-analysis/value-cube/gpu-value-cube';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

it('GPUKeyLookup binds the captured upstream certificate and validates it as an input', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
    const rightKeys = view('right');
    const upstreamComplete = view('upstream-complete');
    const upstreamStatus = {
      overflow: view('upstream-overflow'),
      candidateOverflow: view('upstream-candidate-overflow'),
      complete: upstreamComplete
    };
    const output = {status: {complete: view('complete'), candidateOverflow: view('candidate')}};
    const props = {
      leftKeys: view('left'),
      rightKeys,
      rightTable: {keys: rightKeys, status: upstreamStatus},
      output
    };
    const lookup = new GPUKeyLookup(props);
    upstreamStatus.complete = output.status.complete;
    expect(() => new GPUKeyLookup(props)).toThrow(
      /key-join outputs must not share buffers with inputs/
    );
    upstreamStatus.complete = view('two-word-certificate', 2);
    expect(() => new GPUKeyLookup(props)).toThrow(
      /key-join rightTable\.status\.complete must hold one row/
    );

    upstreamStatus.complete = createTransientView(
      new GPUCommandGraph(device),
      'foreign',
      'uint32',
      1
    );
    expect(() => new GPUKeyLookup(props).getCommandNodes(graph)).toThrow(/target graph/);

    const node = lookup.getCommandNodes(graph).find(node => node.id === 'key-join-certify');
    if (node?.type !== 'compute') throw new Error('Expected the certification compute node');
    expect(node.kernel?.bindings.map(binding => binding.name)).toEqual([
      'upstreamOverflow',
      'upstreamCandidateOverflow',
      'upstreamComplete',
      'complete',
      'candidateOverflow'
    ]);
    expect(node.resources?.[2]).toEqual({buffer: upstreamComplete, usage: 'storage-read'});
    expect(node.kernel?.source).toContain(
      'capacityLoss || upstreamComplete[upstreamCompleteOffset] != 1u'
    );
    expect(node.kernel?.source).toContain('select(0u, 1u, capacityLoss)');

    const memory = createCPUGraphMemory();
    for (const [certificate, capacityFlag, expectedComplete] of [
      [0, 0, 0],
      [1, 0, 1],
      [1, 1, 0]
    ]) {
      memory.write(upstreamComplete, Uint32Array.of(certificate));
      memory.write(upstreamStatus.candidateOverflow, Uint32Array.of(capacityFlag));
      executeCommandNodesOnCPU([node], memory);
      expect(memory.readUint32(output.status.complete)).toEqual(Uint32Array.of(expectedComplete));
      expect(memory.readUint32(output.status.candidateOverflow)).toEqual(
        Uint32Array.of(capacityFlag)
      );
    }

    const certificateStorage = view('certificate-storage', 9);
    upstreamStatus.complete = graph.createDataView(certificateStorage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 32
    });
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 32});
    expect(() => new GPUKeyLookup(props).getCommandNodes(graph)).toThrow(
      /key-join rightTable\.status\.complete chunk 0 needs 36 bytes in one binding \(limit 32\)/
    );
  } finally {
    device.destroy();
  }
});

it('GPUKeyLookup rejects unsupported destinations on all writable status maps', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = (name: string) => createTransientView(graph, name, 'uint32', 1);
    const props = {leftKeys: view('left'), rightKeys: view('right')};
    const overflow = view('overflow');
    const status = {complete: view('complete'), overflow};
    expect(() => new GPUKeyLookup({...props, output: {status}})).toThrow(
      'key-join output.status.overflow is unsupported; accepted fields are complete, candidateOverflow'
    );

    const compactStatus = {count: view('count'), overflow, complete: status.complete};
    expect(
      () =>
        new GPUKeyLookup({
          ...props,
          compactMatchedLeftRows: true,
          output: {rows: {ids: view('ids'), status: compactStatus}}
        })
    ).toThrow('key-join output.rows.status.complete is unsupported');

    const aggregateStatus = {sumOverflow: view('sum-overflow'), overflow};
    expect(
      () =>
        new GPUKeyLookup({
          ...props,
          output: {},
          aggregates: [
            {
              operation: 'sum',
              column: createTransientView(graph, 'value', 'float32', 1),
              output: createTransientView(graph, 'sum', 'float32', 1),
              sums: createTransientView(graph, 'sum-words', 'uint32x2', 1),
              status: aggregateStatus
            }
          ]
        })
    ).toThrow('key-join aggregates[0].status.overflow is unsupported');
  } finally {
    device.destroy();
  }
});

it('CMP-03 validates unsigned unmatched fills', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const keys = createTransientView(graph, 'keys', 'uint32', 2);
  const output = createTransientView(graph, 'output', 'uint32', 2);
  try {
    expect(
      () =>
        new GPUKeyLookup({
          leftKeys: keys,
          rightKeys: keys,
          gather: [{column: keys, output, unmatchedValue: -1}],
          output: {}
        })
    ).toThrow(/unmatchedValue/);
  } finally {
    device.destroy();
  }
});

it('W2-03 cube means publish exact words without a rounded sum dependency', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `cube-${serial++}`, format, length);
  try {
    const kernels = getGPUCommandNodeKernelSources(
      new GPUValueCube({
        cellCount: 1,
        periodCount: 2,
        cells: view('uint32', 7),
        periods: view('uint32', 7),
        values: view('float32', 7),
        output: {mean: view('float32', 2)}
      }).getCommandNodes(graph)
    );
    const source = kernels.find(kernel => kernel.id === 'value-cube-means')!.source;
    expect(source).toContain('getFiniteFixedPointMean(words, unitExponent, count)');
    expect(source).not.toContain('sumsIn');
  } finally {
    device.destroy();
  }
});

it('FLT-15 integer count and distinct publication preserve integer bindings', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `count-${serial++}`, format, length);
  try {
    for (const operation of ['count', 'count-distinct'] as const) {
      const kernels = getGPUCommandNodeKernelSources(
        new GPUKeyLookup({
          id: `count-${operation}`,
          leftKeys: view('uint32', 2),
          rightKeys: view('uint32', 3),
          aggregates: [{operation, column: view('float32', 3), output: view('uint32', 2)}],
          output: {}
        }).getCommandNodes(graph)
      );
      const finish = kernels.find(kernel => kernel.id.endsWith('-finish'))!;
      expect(finish.source).not.toContain('f32(count');
      expect(finish.source).toContain('array<u32>');
    }
  } finally {
    device.destroy();
  }
});

it('wave three independently audits generated shared and independent-scale kernels', async () => {
  const {GPUGroupStatistics} = await import(
    '../../../src/dataframe-analysis/group-statistics/gpu-group-statistics'
  );
  const {auditWGSLModule} = await import('../../analysis-core/kernel-audit/kernel-audit-wgsl');
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `audit-${serial++}`, format, length);
  try {
    for (const scaleMode of ['shared', 'per-group'] as const) {
      const producers = [
        new GPUKeyLookup({
          id: `join-${scaleMode}`,
          scaleMode,
          leftKeys: view('uint32', 2),
          rightKeys: view('uint32', 3),
          aggregates: [{operation: 'mean', column: view('float32', 3), output: view('float32', 2)}],
          output: {status: {complete: view('uint32', 1)}}
        }),
        new GPUGroupStatistics({
          id: `groups-${scaleMode}`,
          scaleMode,
          scratchTileSize: scaleMode === 'per-group' ? 2 : undefined,
          keys: view('uint32', 3),
          columns: [
            {
              values: view('float32', 3),
              statistics: ['sum', 'mean'],
              output: {sum: view('float32', 2), mean: view('float32', 2)}
            }
          ],
          output: {
            keys: view('uint32', 2),
            rowCount: view('uint32', 2),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          }
        }),
        new GPUValueCube({
          id: `cube-${scaleMode}`,
          scaleMode: scaleMode === 'shared' ? 'shared' : 'per-bin',
          cellCount: 1,
          periodCount: 2,
          cells: view('uint32', 3),
          periods: view('uint32', 3),
          values: view('float32', 3),
          output: {mean: view('float32', 2)}
        })
      ];
      for (const producer of producers) {
        const kernels = getGPUCommandNodeKernelSources(producer.getCommandNodes(graph));
        if (producer instanceof GPUKeyLookup) {
          expect(kernels.filter(kernel => kernel.id.endsWith('-sum-scale'))).toHaveLength(1);
        }
        for (const kernel of kernels) {
          expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
          if (kernel.id.startsWith('join-') && kernel.id.endsWith('-sum-scale')) {
            expect(kernel.source).not.toContain(' + unique');
            if (scaleMode === 'shared') {
              expect(kernel.source).toContain('SUM_SCALE_INDEX], workgroupMaximum');
              expect(kernel.source).not.toContain('atomicAdd(&counts');
            } else {
              expect(kernel.source).toContain('SUM_SCALE_INDEX + group]');
              expect(kernel.source).toContain('atomicAdd(&counts[countsOffset + group], 1u)');
              expect(kernel.source).toContain('(bitcast<u32>(value) & 0x7fffffffu) < 0x7f800000u');
            }
          }
        }
      }
    }
  } finally {
    device.destroy();
  }
});

it('DEP snapshots nested loss status and rejects the flat loss port', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `loss-${serial++}`, format, length);
  try {
    const sumOverflow = view('uint32', 1);
    const aggregate = {
      operation: 'sum' as const,
      column: view('float32', 2),
      output: view('float32', 1),
      sums: view('uint32x2', 1),
      status: {sumOverflow}
    };
    const props = {
      leftKeys: view('uint32', 1),
      rightKeys: view('uint32', 2),
      aggregates: [aggregate],
      output: {}
    };
    const producer = new GPUKeyLookup(props);
    aggregate.status.sumOverflow = view('uint32', 1);
    expect(producer.props.aggregates![0].status?.sumOverflow).toBe(sumOverflow);
    expect(
      () => new GPUKeyLookup({...props, aggregates: [{...aggregate, sums: undefined}]})
    ).toThrow(/requires sums/);
  } finally {
    device.destroy();
  }
});
