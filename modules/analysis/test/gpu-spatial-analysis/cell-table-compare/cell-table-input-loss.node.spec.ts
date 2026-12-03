// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUCellRollup} from '../../../src/gpu-spatial-analysis/cell-aggregation/index';
import {GPUCellTableCompare} from '../../../src/gpu-spatial-analysis/cell-table-compare/gpu-cell-table-compare';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {compareCellTablesOnCPU} from './cell-table-compare-oracle';

it('comparison separates lost input cells from four-slot destination capacity', () => {
  const result = compareCellTablesOnCPU([{key: 1n, count: 1, sum: 0n}], [], {
    measure: 'count',
    sumScale: 65536,
    zScore: 'poisson',
    capacity: 4,
    inputOverflow: true
  });
  expect(result).toMatchObject({total: 1, overflow: false, candidateOverflow: true});
});

it('comparison refuses a failed completeness certificate even when both input loss flags are clear', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const evidence = createInputBuffer(device, Uint32Array.of(0, 0, 0));
  try {
    const overflow = importGraphBuffer(graph, 'input-evidence', evidence, 'uint32', 1);
    const statusWord = (word: number) =>
      graph.createDataView(overflow.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: word * Uint32Array.BYTES_PER_ELEMENT
      });
    const candidateOverflow = statusWord(1);
    const complete = statusWord(2);
    const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
    const input = (name: string) => ({
      cells: createTransientView(graph, `${name}-cells`, 'uint32x2', 1),
      rowCount: scalar(`${name}-rows`),
      status: {count: scalar(`${name}-count`), overflow, candidateOverflow}
    });
    const before = input('before');
    const after = input('after');
    const props = {
      id: 'compare-loss',
      before,
      after,
      output: {
        cells: createTransientView(graph, 'output-cells', 'uint32x2', 2),
        delta: createTransientView(graph, 'output-delta', 'float32', 2),
        status: {
          count: scalar('output-count'),
          overflow: scalar('output-overflow'),
          candidateOverflow: scalar('output-candidate-overflow')
        }
      }
    };
    expect(() => new GPUCellTableCompare(props)).not.toThrow();
    const incompleteBefore = {...before, status: {...before.status, complete}};
    const incompleteAfter = {...after, status: {...after.status, complete}};
    expect(() => new GPUCellTableCompare({...props, before: incompleteBefore})).toThrow(
      /^compare-loss before\.status\.complete is unsupported/
    );
    expect(() => new GPUCellTableCompare({...props, after: incompleteAfter})).toThrow(
      /^compare-loss after\.status\.complete is unsupported/
    );
  } finally {
    evidence.destroy();
    device.destroy();
  }
});

it('rollup publishes source loss separately from its destination capacity', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const table = (name: string, capacity: number) => ({
    cells: createTransientView(graph, `${name}-cells`, 'uint32x2', capacity),
    rowCount: createTransientView(graph, `${name}-counts`, 'uint32', capacity),
    status: {
      count: createTransientView(graph, `${name}-count`, 'uint32', 1),
      overflow: createTransientView(graph, `${name}-overflow`, 'uint32', 1),
      candidateOverflow: createTransientView(graph, `${name}-candidate-overflow`, 'uint32', 1),
      requiredCount: createTransientView(graph, `${name}-required`, 'uint32', 1)
    }
  });
  try {
    const nodes = new GPUCellRollup({
      id: 'retained-rollup',
      family: 'quadbin',
      sourceResolution: 1,
      resolution: 0,
      source: table('source', 1),
      output: table('output', 4)
    }).getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    const publish = sources.find(kernel => kernel.id === 'retained-rollup-publish')!;
    expect(publish.source).not.toContain('overflowIn');
    const inherited = sources.find(kernel => kernel.id === 'retained-rollup-candidate-status');
    expect(inherited?.source).toContain('candidateOverflowOut');
    expect(inherited?.source).toContain('candidateIn1');
  } finally {
    device.destroy();
  }
});
