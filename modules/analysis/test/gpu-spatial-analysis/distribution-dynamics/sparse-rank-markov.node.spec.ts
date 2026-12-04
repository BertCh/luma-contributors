// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUSparseRankMarkov,
  type GPUSparseRankMarkovProps
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/sparse-rank-markov/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  expandRankMarkovCounts,
  getSparseRankMarkovOracle,
  makeDirectedRankPanel,
  makeInterpolatedRankPanel
} from './sparse-rank-markov-oracle';

function makeProps(
  graph: GPUCommandGraph,
  rowCount = 5,
  entryCapacity = 4
): GPUSparseRankMarkovProps {
  return {
    id: 'rank-csr-test',
    values: createTransientView(graph, 'values', 'float32', rowCount * 2),
    mask: createTransientView(graph, 'mask', 'uint32', rowCount),
    periodCount: 2,
    output: {
      ranks: createTransientView(graph, 'ranks', 'uint32', rowCount * 2),
      rowOffsets: createTransientView(graph, 'row-offsets', 'uint32', rowCount + 1),
      columnIndices: createTransientView(graph, 'columns', 'uint32', entryCapacity),
      counts: createTransientView(graph, 'counts', 'uint32', entryCapacity),
      ignored: createTransientView(graph, 'ignored', 'uint32', 1),
      mobility: createTransientView(graph, 'mobility', 'float32', 1),
      status: {
        count: createTransientView(graph, 'count', 'uint32', 1),
        requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
        overflow: createTransientView(graph, 'overflow', 'uint32', 1)
      }
    }
  };
}

it('pins aggregation, orientation, and offset clamping with hand-derived counts', () => {
  const average = getSparseRankMarkovOracle(makeInterpolatedRankPanel(), 9);
  expect(average.rowOffsets).toEqual([0, 1, 1, 2, 5, 6, 6, 6, 6, 6]);
  expect(average.columnIndices).toEqual([0, 3, 2, 3, 4, 3]);
  expect(average.counts).toEqual([3, 1, 1, 2, 1, 1]);
  expect([...average.dense.ignored]).toEqual([6]);
  expect(expandRankMarkovCounts(average.rowOffsets, average.columnIndices, average.counts)).toEqual(
    average.dense.counts
  );

  const truncated = getSparseRankMarkovOracle(makeInterpolatedRankPanel(), 4);
  expect(truncated.status).toEqual({count: 4, requiredCount: 6, overflow: 1});
  expect(truncated.rowOffsets).toEqual([0, 1, 1, 2, 4, 4, 4, 4, 4, 4]);
  expect(truncated.columnIndices).toEqual([0, 3, 2, 3]);
  expect(truncated.counts).toEqual([3, 1, 1, 2]);

  const geographic = getSparseRankMarkovOracle(makeDirectedRankPanel('geographic-rank'), 4);
  expect(geographic.rowOffsets).toEqual([0, 1, 2, 3, 3]);
  expect(geographic.columnIndices).toEqual([1, 2, 0]);
  expect(geographic.counts).toEqual([1, 1, 1]);

  const fullRank = getSparseRankMarkovOracle(makeDirectedRankPanel('full-rank'), 4);
  expect(fullRank.rowOffsets).toEqual([0, 1, 2, 3, 3]);
  expect(fullRank.columnIndices).toEqual([2, 0, 1]);
  expect(fullRank.counts).toEqual([1, 1, 1]);

  const requirement = getSparseRankMarkovOracle(makeDirectedRankPanel('geographic-rank'), 0);
  expect(requirement.rowOffsets).toEqual([0, 0, 0, 0, 0]);
  expect(requirement.status).toEqual({count: 0, requiredCount: 3, overflow: 1});
});

it('rejects malformed panels, state domains, and ranking policies at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const oddPanel = createTransientView(graph, 'odd-panel', 'float32', 11);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 10);
    const oversizedPanel = createTransientView(graph, 'large-panel', 'float32', 0x80000001);
    const large = makeProps(new GPUCommandGraph(device), 65);
    const averageLimit = makeProps(new GPUCommandGraph(device), 32769);
    const ordinalLimit = makeProps(new GPUCommandGraph(device), 65536);
    const refusals: [GPUSparseRankMarkovProps, RegExp][] = [
      [{...props, mode: 'unknown' as never}, /mode must be full-rank or geographic-rank/],
      [{...props, tieOrder: 'unknown' as never}, /tieOrder must be giddy, row-id or average/],
      [
        {...props, missingPanel: 'unknown' as never},
        /missingPanel must be complete-case or interpolate/
      ],
      [
        {...props, mode: 'geographic-rank', tieOrder: 'average'},
        /tieOrder: 'average' requires mode: 'full-rank'/
      ],
      [
        {...props, rankingMethod: 'unknown' as never},
        /rankingMethod must be auto, pairwise or sorted/
      ],
      [{...props, periodCount: 1}, /periodCount.*integer in \[2, 65536\]/],
      [{...props, periodCount: 65537}, /periodCount.*integer in \[2, 65536\]/],
      [{...props, values: wrongFormat as never}, /values.*packed.*float32/],
      [{...props, values: oversizedPanel}, /values\.length.*2147483648/],
      [{...props, values: oddPanel}, /rowCount.*integer in \[1, 64\]/],
      [{...large, rankingMethod: 'pairwise'}, /rowCount.*integer in \[1, 64\]/],
      [{...averageLimit, tieOrder: 'average'}, /rowCount.*integer in \[1, 32768\]/],
      [ordinalLimit, /rowCount.*integer in \[1, 65535\]/],
      [{...props, mask: props.output.ranks}, /mask must have 5 rows/]
    ];
    for (const [input, message] of refusals) {
      expect(() => new GPUSparseRankMarkov(input)).toThrow(
        new RegExp(`^rank-csr-test ${message.source}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('validates caller-owned entry, offset and named status ports', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const {output} = props;
    const wrongFormat = createTransientView(graph, 'float-counts', 'float32', 4);
    const statusWithExtras = {...output.status, converged: output.ignored};
    const writableOverlap = graph.createDataView(output.rowOffsets.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const refusals: [GPUSparseRankMarkovProps['output'], RegExp][] = [
      [undefined as never, /output must contain the CSR and rank views/],
      [
        {...output, status: undefined as never},
        /output\.status must contain count, requiredCount and overflow uint32 views/
      ],
      [{...output, ranks: output.rowOffsets}, /output\.ranks must have 10 rows/],
      [{...output, rowOffsets: output.counts}, /output\.rowOffsets must have 6 rows/],
      [{...output, columnIndices: wrongFormat as never}, /output\.columnIndices.*packed.*uint32/],
      [{...output, counts: output.rowOffsets}, /output\.counts must have 4 rows/],
      [{...output, counts: wrongFormat as never}, /output\.counts.*packed.*uint32/],
      [{...output, mobility: wrongFormat}, /output\.mobility must have 1 rows/],
      [{...output, ignored: output.ranks}, /output\.ignored must have 1 rows/],
      [{...output, status: statusWithExtras}, /output\.status\.converged/],
      [
        {...output, status: {...output.status, requiredCount: undefined as never}},
        /output\.status\.requiredCount must be one packed uint32 view/
      ],
      [
        {...output, status: {...output.status, overflow: wrongFormat as never}},
        /output\.status\.overflow.*packed.*uint32/
      ],
      [
        {...output, status: {...output.status, count: output.counts}},
        /output\.status\.count must have 1 rows/
      ],
      [
        {...output, status: {...output.status, count: writableOverlap}},
        /output\.rowOffsets and output\.status\.count must not overlap/
      ],
      [
        {
          ...output,
          ranks: graph.createDataView(props.values.buffer, {format: 'uint32', length: 10})
        },
        /outputs must not share buffers with inputs.*output\.ranks conflicts with values/
      ]
    ];
    for (const [invalidOutput, message] of refusals) {
      expect(() => new GPUSparseRankMarkov({...props, output: invalidOutput})).toThrow(
        new RegExp(`^rank-csr-test ${message.source}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('refuses an oversized CSR binding before declaring scratch', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.assign(device.limits, {maxStorageBufferBindingSize: 64});
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUSparseRankMarkov(makeProps(graph, 5, 32));
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^rank-csr-test output\.columnIndices chunk 0 needs 128 bytes in one binding \(limit 64\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('accepts one empty entry view sharing the input buffer and checks its graph ownership', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 4, 0);
    const emptyEntries = graph.createDataView(props.values.buffer, {format: 'uint32', length: 0});
    const otherGraph = new GPUCommandGraph(device);
    const foreignEmptyEntries = createTransientView(otherGraph, 'foreign-entries', 'uint32', 0);
    const foreign = new GPUSparseRankMarkov({
      ...props,
      output: {...props.output, columnIndices: foreignEmptyEntries, counts: foreignEmptyEntries}
    });
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => graph.add(foreign)).toThrow(
      /^rank-csr-test views must belong to the target graph/
    );
    expect(allocate).not.toHaveBeenCalled();

    const local = new GPUSparseRankMarkov({
      ...props,
      output: {...props.output, columnIndices: emptyEntries, counts: emptyEntries}
    });
    const nodes = local.getCommandNodes(graph);
    expect(nodes.some(node => node.workload?.variant === 'pair-entries')).toBe(false);
    expect(nodes.some(node => node.workload?.variant === 'row-offsets')).toBe(true);
  } finally {
    device.destroy();
  }
});

it('preflights storage binding count and allows retry with the same ID on the same graph', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 6});
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 4);
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => graph.add(new GPUSparseRankMarkov(props))).toThrow(
      /^rank-csr-test output\.status with output\.ignored needs 7 storage bindings \(maxStorageBuffersPerShaderStage limit 6\)/
    );
    expect(allocate).not.toHaveBeenCalled();
    const reduced = new GPUSparseRankMarkov({
      ...props,
      output: {...props.output, ignored: undefined}
    });
    expect(() => graph.add(reduced)).not.toThrow();
    expect(allocate).toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('declares bounded, auditable CSR work at the ordinal state limit with no dense buffer', () => {
  const device = createNullWebGPUDevice();
  try {
    // Validate even unused transient declarations against a fixed cap well below a square buffer.
    Object.assign(device.limits, {maxBufferSize: 4 * 1024 * 1024});
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 65535, 8);
    const contributor = new GPUSparseRankMarkov(props);
    props.periodCount = 3;
    props.output.status.count = props.output.status.overflow;
    expect(contributor.props.periodCount).toBe(2);
    expect(contributor.props.output.status.count).not.toBe(props.output.status.count);
    expect(contributor.stateCount).toBe(65535);
    expect(contributor.rankingMethod).toBe('sorted');
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes).filter(
      kernel => kernel.operation === 'GPUSparseRankMarkov'
    );
    expect(kernels).toHaveLength(4);
    for (const kernel of kernels) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
    expect(kernels.find(kernel => kernel.id.includes('make-pair-keys'))?.source).toContain(
      '4294836225u'
    );
    expect(kernels.find(kernel => kernel.id.includes('publish-row-offsets'))?.source).toContain(
      'lowerBoundRunKeys(0u, liveCount'
    );
  } finally {
    device.destroy();
  }
});
