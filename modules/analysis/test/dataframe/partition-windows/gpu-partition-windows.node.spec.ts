// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUPartitionWindowParameterValues,
  GPUPartitionWindows,
  type GPUPartitionWindowsProps
} from '../../../src/dataframe-analysis/partition-windows/index';
import {
  PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT,
  PARTITION_WINDOWS_MAXIMUM_ROW_COUNT
} from '../../../src/dataframe-analysis/partition-windows/partition-window-parameters';
import {
  createNullWebGPUDevice,
  createVectorView,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluatePartitionWindows,
  EXACT_TOTAL_ROWS,
  EXACT_TOTALS,
  FLOAT_RESULTS,
  FLOAT_ROWS,
  MASKED_OBSERVATION_RESULTS,
  MASKED_OBSERVATION_ROWS,
  NULL_PARTITION_RESULTS,
  NULL_PARTITION_ROWS,
  WORD_RESULTS,
  WORD_ROWS
} from './partition-window-oracle';

function createProps(
  graph: GPUCommandGraph,
  format: 'float32' | 'uint32x2' = 'float32',
  count = 3
): GPUPartitionWindowsProps {
  return {
    partitionIds: createTransientView(graph, 'partitions', 'uint32', count),
    timestamps: createTransientView(graph, 'times', format, count),
    values: createTransientView(graph, 'values', 'float32', count),
    output: {
      rank: createTransientView(graph, 'ranks', 'uint32', count),
      lag: createTransientView(graph, 'lag-values', 'float32', count),
      lead: createTransientView(graph, 'lead-values', 'float32', count),
      sum: createTransientView(graph, 'running-totals', 'float32', count),
      validity: createTransientView(graph, 'validity', 'uint32x3', count),
      status: {count: createTransientView(graph, 'count', 'uint32', 1)}
    }
  };
}

it('matches hand-derived SQL results for peers, nulls and singleton partitions', () => {
  expect(evaluatePartitionWindows(FLOAT_ROWS)).toEqual(FLOAT_RESULTS);
  expect(evaluatePartitionWindows(WORD_ROWS)).toEqual(WORD_RESULTS);
  expect(evaluatePartitionWindows(MASKED_OBSERVATION_ROWS)).toEqual(MASKED_OBSERVATION_RESULTS);
  expect(evaluatePartitionWindows(NULL_PARTITION_ROWS)).toEqual(NULL_PARTITION_RESULTS);
  expect(evaluatePartitionWindows(FLOAT_ROWS, 0, 2).slice(0, 6)).toEqual([
    [3, 5, 4, 7],
    [2, 8, null, 11],
    [1, null, 5, null],
    [1, null, null, null],
    [1, 2, -1, 2],
    [3, -1, null, 6]
  ]);
  expect(evaluatePartitionWindows([])).toEqual([]);
});

it('rounds cancellation, both overflow signs, subnormals and halfway prefixes independently', () => {
  expect(evaluatePartitionWindows(EXACT_TOTAL_ROWS).map(result => result[3])).toEqual(EXACT_TOTALS);
});

it('packs per-frame offsets and names both unsigned bounds', () => {
  expect(getGPUPartitionWindowParameterValues()).toEqual(new Uint32Array([1, 1]));
  expect(getGPUPartitionWindowParameterValues(0, 0xffffffff)).toEqual(
    new Uint32Array([0, 0xffffffff])
  );
  for (const invalid of [-1, 2 ** 32, 0.5, NaN]) {
    expect(() => getGPUPartitionWindowParameterValues(invalid)).toThrow(
      /^partition-windows lagOffset must be an integer in \[0, 4294967295\]/
    );
    expect(() => getGPUPartitionWindowParameterValues(1, invalid)).toThrow(
      /^partition-windows leadOffset must be an integer in \[0, 4294967295\]/
    );
  }
});

it('refuses incompatible layouts, lengths, contexts, status fields and aliases at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const base = createProps(graph);
    const {output} = base;
    const short = createTransientView(graph, 'short', 'uint32', 2);
    const shortFloat = createTransientView(graph, 'short-float', 'float32', 2);
    const strided = graph.createDataView(base.timestamps.buffer, {
      format: 'float32',
      length: 2,
      byteStride: 8
    });
    const chunks = createVectorView('chunks', 'float32', [base.values]);
    const invalid: [Partial<GPUPartitionWindowsProps>, RegExp][] = [
      [{timestamps: short as never}, /^partition-windows timestamps must be packed/],
      [{timestamps: strided}, /^partition-windows timestamps must be packed/],
      [
        {timestamps: {...base.timestamps, length: PARTITION_WINDOWS_MAXIMUM_ROW_COUNT + 1}},
        /^partition-windows timestamps length must be an integer in \[0, 1048576\]/
      ],
      [{partitionIds: short}, /^partition-windows partitionIds must have 3 rows/],
      [{partitionIds: base.values as never}, /^partition-windows partitionIds must be packed/],
      [{timestampValidity: short}, /^partition-windows timestampValidity must have 3 rows/],
      [
        {timestampValidity: base.values as never},
        /^partition-windows timestampValidity must be packed/
      ],
      [{values: shortFloat}, /^partition-windows values must have 3 rows/],
      [{values: chunks as never}, /^partition-windows values must be one packed view/],
      [{observationValidity: short}, /^partition-windows observationValidity must have 3 rows/],
      [
        {observationValidity: base.values as never},
        /^partition-windows observationValidity must be packed, uint32-aligned uint32/
      ],
      [
        {observationValidity: output.rank},
        /^partition-windows outputs must not share buffers with inputs: output.rank conflicts with observationValidity/
      ],
      [{parameters: base.partitionIds}, /^partition-windows parameters must have 2 rows/],
      [{parameters: shortFloat as never}, /^partition-windows parameters must be packed/],
      [
        {
          temporalContext: {
            encoding: 'int64-words',
            epoch: 'unix',
            unit: 'second',
            axis: {kind: 'irregular'}
          }
        },
        /^partition-windows temporalContext does not support int64-words times; it reads float32-relative/
      ],
      [
        {output: undefined},
        /^partition-windows output must supply rank, lag, lead, sum, validity and status/
      ],
      [
        {output: {...output, status: undefined as never}},
        /^partition-windows output.status must supply count/
      ],
      [
        {output: {...output, rank: short}},
        /^partition-windows output.rank length must be an integer in \[3, 1048576\]/
      ],
      [
        {output: {...output, lead: short as never}},
        /^partition-windows output.lead must be packed/
      ],
      [
        {output: {...output, validity: output.rank as never}},
        /^partition-windows output.validity must be packed/
      ],
      [
        {output: {...output, status: {count: shortFloat as never}}},
        /^partition-windows output.status.count must be packed/
      ],
      [
        {output: {...output, status: {count: short}}},
        /^partition-windows output.status.count must have 1 rows/
      ],
      [
        {output: {...output, status: {...output.status, complete: short} as never}},
        /^partition-windows output.status.complete has no writer; supported fields: count/
      ],
      [
        {output: {...output, sum: output.lag}},
        /^partition-windows output.lag.*output.sum.*must not overlap/
      ],
      [
        {output: {...output, sum: base.values}},
        /^partition-windows outputs must not share buffers with inputs: output.sum conflicts with values/
      ]
    ];
    for (const [override, message] of invalid) {
      expect(() => new GPUPartitionWindows({...base, ...override})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('captures nested outputs and optional bindings and budgets the maximal sort route', () => {
  const device = createNullWebGPUDevice();
  try {
    // 300 rows force the radix sort and a multi-block segmented scan.
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createProps(graph, 'uint32x2', 300);
    props.timestampValidity = createTransientView(graph, 'time-validity', 'uint32', 300);
    props.observationValidity = createTransientView(graph, 'observation-validity', 'uint32', 300);
    props.parameters = createTransientView(graph, 'offsets', 'uint32', 2);
    const originalObservationValidity = props.observationValidity;
    const originalValidity = props.output.validity;
    const originalCount = props.output.status.count;
    const contributor = new GPUPartitionWindows(props);
    props.timestampValidity = undefined;
    props.observationValidity = undefined;
    props.parameters = undefined;
    props.output.status.count = props.output.rank;
    props.output.validity = props.output.rank as never;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(
      nodes.filter(node => node.id.startsWith('partition-windows-prefix-stride-'))
    ).toHaveLength(9);
    expect(nodes.some(node => node.id.includes('-radix-'))).toBe(true);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('partition-windows-keys')).toContain('timeWordsOffset + 2u * index');
    expect(sources.get('partition-windows-keys')).toContain('^ 0x80000000u');
    expect(sources.get('partition-windows-boundaries')).toContain('timeNullOffset + previousRow');
    expect(sources.get('partition-windows-publish-neighbors')).toContain(
      'offsetParametersOffset + 1u'
    );
    for (const id of [
      'partition-windows-prefix-initialize',
      'partition-windows-publish-neighbors'
    ]) {
      expect(sources.get(id)).toContain(
        'observationValidity[observationValidityOffset + sourceRow]'
      );
      expect(
        getWGSLKernelNodeRecord(graph, id)?.bindings.find(
          binding => binding.name === 'observationValidity'
        )?.view
      ).toBe(originalObservationValidity);
    }
    const publish = sources.get('partition-windows-publish-rank-and-total');
    expect(publish).toContain('partitionPosition - peerPosition + 1u');
    const initializer = publish?.match(/var total = array<u32, \d+>\(([^;]+)\);/)?.[1];
    expect(initializer?.trim().split(/,\s*/)).toEqual(
      Array.from(
        {length: PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT},
        (_, wordIndex) => `prefixInput[prefixRow + ${wordIndex}u]`
      )
    );
    expect(
      sources.constantsById.get('partition-windows-prefix-stride-256')?.['WINDOW_STRIDE']
    ).toBe(256);
    expect(
      getWGSLKernelNodeRecord(graph, 'partition-windows-publish-rank-and-total')?.bindings.find(
        binding => binding.name === 'validityOutput'
      )?.view
    ).toBe(originalValidity);
    expect(getWGSLKernelNodeRecord(graph, 'partition-windows-count')?.bindings[0].view).toBe(
      originalCount
    );
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});

it('protects spare capacity and parameters from an empty table count write', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 'float32', 0);
    const storage = createTransientView(graph, 'shared-empty-storage', 'uint32', 4).buffer;
    const parameters = graph.createDataView(storage, {format: 'uint32', length: 2});
    const rank = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 8});
    const count = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 12});
    const overlappingParameter = graph.createDataView(storage, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const timestamps = graph.createDataView(storage, {
      format: 'float32',
      length: 0,
      byteOffset: storage.byteLength
    });
    const output = {...props.output, rank, status: {count}};
    const empty = {...props, timestamps, parameters, output};
    expect(
      () =>
        new GPUPartitionWindows({
          ...empty,
          output: {...output, status: {count: rank}}
        })
    ).toThrow(
      /^partition-windows output.status.count and output.rank logical byte ranges must not overlap/
    );
    expect(
      () =>
        new GPUPartitionWindows({
          ...empty,
          output: {...output, status: {count: overlappingParameter}}
        })
    ).toThrow(
      /^partition-windows output.status.count and parameters logical byte ranges must not overlap/
    );

    // All four ports share one binding alignment window, with disjoint logical bytes.
    expect(new GPUPartitionWindows(empty).getCommandNodes(graph).map(node => node.id)).toEqual([
      'partition-windows-count'
    ]);
  } finally {
    device.destroy();
  }
});

it('writes only count on empty input and checks ownership of an unused empty view', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 'float32', 0);
    const buffer = props.timestamps.buffer;
    props.timestamps = graph.createDataView(buffer, {
      format: 'float32',
      length: 0,
      byteOffset: buffer.byteLength
    });
    const contributor = new GPUPartitionWindows(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual(['partition-windows-count']);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(
      getParsedKernelSources(nodes).constantsById.get('partition-windows-count')?.['ROW_COUNT']
    ).toBe(0);
    const foreignGraph = new GPUCommandGraph(device);
    const foreignEmpty = createTransientView(foreignGraph, 'foreign', 'float32', 0);
    expect(() =>
      new GPUPartitionWindows({...props, timestamps: foreignEmpty}).getCommandNodes(graph)
    ).toThrow(/^partition-windows views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});
