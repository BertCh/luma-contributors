// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUIntervalOverlapJoin,
  type GPUIntervalOverlapJoinProps
} from '../../../src/dataframe-analysis/interval-overlap/index';
import {
  INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY,
  INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT,
  INTERVAL_OVERLAP_JOIN_STATUS_FIELDS
} from '../../../src/dataframe-analysis/interval-overlap/interval-overlap-parameters';
import {
  createNullWebGPUDevice,
  createVectorView,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  EXPECTED_PAIRS,
  intersectIntervals,
  LEFT_INTERVALS,
  RIGHT_INTERVALS
} from './interval-overlap-reference';

function createProps(
  graph: GPUCommandGraph,
  leftCount = 3,
  rightCount = 4
): GPUIntervalOverlapJoinProps {
  const words = (name: string, count: number) =>
    createTransientView(graph, name, 'uint32x2', count);
  const rows = (name: string, count: number) => createTransientView(graph, name, 'uint32', count);
  return {
    leftStarts: words('left-starts', leftCount),
    leftEnds: words('left-ends', leftCount),
    rightStarts: words('right-starts', rightCount),
    rightEnds: words('right-ends', rightCount),
    output: {
      leftRows: rows('left-rows', 2),
      rightRows: rows('right-rows', 2),
      status: {
        count: rows('count', 1),
        requiredCount: rows('required-count', 1),
        overflow: rows('overflow', 1),
        complete: rows('complete', 1),
        maskedCount: rows('masked-count', 1),
        emptyCount: rows('empty-count', 1),
        invalidCount: rows('invalid-count', 1)
      }
    }
  };
}

it('intersects half-open bigint intervals with hand-checked ownership and diagnostics', () => {
  expect(Number(LEFT_INTERVALS[0].start)).toBe(Number(LEFT_INTERVALS[2].start));
  expect(intersectIntervals(LEFT_INTERVALS, RIGHT_INTERVALS, 16)).toEqual({
    pairs: EXPECTED_PAIRS,
    status: {
      count: 11,
      requiredCount: 11,
      overflow: 0,
      complete: 1,
      maskedCount: 2,
      emptyCount: 3,
      invalidCount: 2
    }
  });
  expect(intersectIntervals(LEFT_INTERVALS, RIGHT_INTERVALS, 3)).toEqual({
    pairs: [
      [0, 0],
      [0, 11],
      [0, 4]
    ],
    status: {
      count: 3,
      requiredCount: 11,
      overflow: 1,
      complete: 0,
      maskedCount: 2,
      emptyCount: 3,
      invalidCount: 2
    }
  });
  expect(intersectIntervals(LEFT_INTERVALS, [], 0)).toEqual({
    pairs: [],
    status: {
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 1,
      maskedCount: 1,
      emptyCount: 1,
      invalidCount: 1
    }
  });
});

it('reports named construction refusals for invalid layouts, capacities, IDs and status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const base = createProps(graph);
    const {output} = base;
    const shortWords = createTransientView(graph, 'short-words', 'uint32x2', 1);
    const scalar = createTransientView(graph, 'scalar', 'uint32', 1);
    const wrongFormat = createTransientView(graph, 'float32', 'float32', 3);
    const stridedWords = graph.createDataView(base.leftStarts.buffer, {
      format: 'uint32x2',
      length: 1,
      byteStride: 16
    });
    const chunks = createVectorView('chunks', 'uint32x2', [base.leftStarts]);
    const failures: [Partial<GPUIntervalOverlapJoinProps>, RegExp][] = [
      [
        {output: undefined},
        /^interval-overlap-join output must be a record with leftRows, rightRows and status/
      ],
      [
        {output: {...output, status: undefined as never}},
        /^interval-overlap-join output\.status must be a record with all seven status views/
      ],
      [{leftStarts: chunks as never}, /^interval-overlap-join leftStarts must be one packed view/],
      [
        {leftStarts: wrongFormat as never},
        /^interval-overlap-join leftStarts must be packed, uint32-aligned uint32x2/
      ],
      [
        {rightStarts: scalar as never},
        /^interval-overlap-join rightStarts must be packed, uint32-aligned uint32x2/
      ],
      [
        {leftEnds: stridedWords},
        /^interval-overlap-join leftEnds must be packed, uint32-aligned uint32x2/
      ],
      [{leftEnds: shortWords}, /^interval-overlap-join leftEnds must have 3 rows/],
      [{rightEnds: shortWords}, /^interval-overlap-join rightEnds must have 4 rows/],
      [
        {leftStarts: {...base.leftStarts, length: INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT + 1}},
        /^interval-overlap-join leftStarts length must be an integer in \[0, 16777215\]/
      ],
      [
        {rightStarts: {...base.rightStarts, length: INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT + 1}},
        /^interval-overlap-join rightStarts length must be an integer in \[0, 16777215\]/
      ],
      [
        {leftMask: wrongFormat as never},
        /^interval-overlap-join leftMask must be packed, uint32-aligned uint32/
      ],
      [{rightMask: scalar}, /^interval-overlap-join rightMask must have 4 rows/],
      [{leftSourceIds: scalar}, /^interval-overlap-join leftSourceIds must have 3 rows/],
      [
        {leftSourceIds: createTransientView(graph, 'left-input-ids', 'uint32', 3)},
        /^interval-overlap-join leftSourceIds and output.leftIds must be supplied together/
      ],
      [
        {output: {...output, rightIds: scalar}},
        /^interval-overlap-join rightSourceIds and output.rightIds must be supplied together/
      ],
      [
        {
          output: {
            ...output,
            leftRows: {...output.leftRows, length: INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY + 1}
          }
        },
        /^interval-overlap-join output.leftRows length must be an integer in \[0, 1073741823\]/
      ],
      [
        {output: {...output, rightRows: scalar}},
        /^interval-overlap-join output.rightRows must have 2 rows/
      ],
      [
        {output: {...output, rightRows: wrongFormat as never}},
        /^interval-overlap-join output.rightRows must be packed/
      ],
      [
        {
          rightSourceIds: createTransientView(graph, 'right-input-ids', 'uint32', 4),
          output: {...output, rightIds: scalar}
        },
        /^interval-overlap-join output.rightIds must have 2 rows/
      ],
      [
        {output: {...output, status: {...output.status, candidateOverflow: scalar} as never}},
        /^interval-overlap-join output.status.candidateOverflow has no writer/
      ],
      [
        {output: {...output, rightRows: output.leftRows}},
        /^interval-overlap-join output.leftRows.*output.rightRows.*must not overlap/
      ],
      [
        {
          leftEnds: base.leftStarts,
          output: {
            ...output,
            leftRows: graph.createDataView(base.leftStarts.buffer, {
              format: 'uint32',
              length: 2
            })
          }
        },
        /^interval-overlap-join outputs must not share buffers with inputs: output.leftRows conflicts with leftStarts/
      ],
      [
        {
          temporalContext: {
            encoding: 'float32-relative',
            epoch: 0n,
            unit: 'second',
            axis: {kind: 'irregular'}
          }
        },
        /^interval-overlap-join temporalContext does not support float32-relative times; it reads int64-words/
      ]
    ];
    for (const [overrides, message] of failures) {
      expect(() => new GPUIntervalOverlapJoin({...base, ...overrides})).toThrow(message);
    }
    for (const field of INTERVAL_OVERLAP_JOIN_STATUS_FIELDS) {
      const statusWithWrongLength = {...output.status, [field]: output.leftRows};
      expect(
        () =>
          new GPUIntervalOverlapJoin({...base, output: {...output, status: statusWithWrongLength}})
      ).toThrow(`interval-overlap-join output.status.${field} must have 1 rows`);
      const statusWithMissingField = {...output.status, [field]: undefined} as never;
      expect(
        () =>
          new GPUIntervalOverlapJoin({...base, output: {...output, status: statusWithMissingField}})
      ).toThrow(`interval-overlap-join output.status.${field} must be one packed view`);
    }
  } finally {
    device.destroy();
  }
});

it('names malformed output records and status records with the supplied contributor ID', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), id: 'custom-interval-join'};
    for (const malformed of [true, 1, 'invalid', [], null]) {
      expect(() => new GPUIntervalOverlapJoin({...props, output: malformed as never})).toThrow(
        /^custom-interval-join output must be a record with leftRows, rightRows and status/
      );
      expect(
        () =>
          new GPUIntervalOverlapJoin({
            ...props,
            output: {...props.output, status: malformed as never}
          })
      ).toThrow(
        /^custom-interval-join output\.status must be a record with all seven status views/
      );
    }
  } finally {
    device.destroy();
  }
});

it('captures validated views, declares opposite tie bounds and stays within its node estimate', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const originalCount = props.output.status.count;
    const originalLeftRows = props.output.leftRows;
    const contributor = new GPUIntervalOverlapJoin(props);
    props.rightStarts = props.leftStarts;
    props.output.leftRows = props.output.status.count;
    props.output.status.count = props.output.status.emptyCount;
    const nodes = contributor.getCommandNodes(graph);
    const cardinality = nodes.find(node => node.id === 'interval-overlap-join-cardinality');
    expect(
      cardinality?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalCount &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    expect(
      cardinality?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === props.output.status.count
      )
    ).toBe(false);
    const pairWriter = nodes.find(node => node.id === 'interval-overlap-join-pairs');
    expect(
      pairWriter?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalLeftRows &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(sources.get('interval-overlap-join-left-ranges')).toContain(
      'firstSortedRow = lowerBoundOppositeKeys(0u, OPPOSITE_ROW_COUNT, startKey)'
    );
    expect(sources.get('interval-overlap-join-right-ranges')).toContain(
      'firstSortedRow = upperBoundOppositeKeys(0u, OPPOSITE_ROW_COUNT, startKey)'
    );
    expect(
      sources.constantsById.get('interval-overlap-join-left-ranges')?.['OPPOSITE_ROW_COUNT']
    ).toBe(4);
    expect(sources.constantsById.get('interval-overlap-join-pairs')?.['INVOCATION_COUNT']).toBe(2);
    for (const {source} of sources.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});

it('uses the active-count updater’s indirect command for the pair and both identity writers', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    props.leftSourceIds = createTransientView(graph, 'left-source-ids', 'uint32', 3);
    props.rightSourceIds = createTransientView(graph, 'right-source-ids', 'uint32', 4);
    props.output.leftIds = createTransientView(graph, 'left-pair-ids', 'uint32', 2);
    props.output.rightIds = createTransientView(graph, 'right-pair-ids', 'uint32', 2);
    const nodes = new GPUIntervalOverlapJoin(props).getCommandNodes(graph);
    const updater = nodes.find(node => node.id === 'interval-overlap-join-internal-pair-dispatch');
    expect(
      updater?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === props.output.status.count &&
          resource.usage === 'storage-read'
      )
    ).toBe(true);
    const [dispatchView] =
      updater?.resources?.flatMap(resource =>
        'buffer' in resource &&
        resource.usage === 'storage-read-write' &&
        'buffer' in resource.buffer
          ? [resource.buffer]
          : []
      ) ?? [];
    expect(dispatchView?.length).toBe(3);
    for (const writer of ['pairs', 'left-ids', 'right-ids']) {
      const condition = nodes.find(
        node => node.id === `interval-overlap-join-${writer}`
      )?.condition;
      const indirect = condition?.source === 'gpu' ? condition : undefined;
      expect(indirect?.mode, writer).toBe('indirect');
      expect(indirect?.buffer, writer).toBe(dispatchView?.buffer);
      expect(indirect?.byteOffset, writer).toBe(dispatchView?.byteOffset);
    }
  } finally {
    device.destroy();
  }
});

it('preflights the graph of an empty view without requiring a bindable backing row', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const owner = createProps(graph, 0, 1);
    owner.leftStarts = graph.createDataView(owner.rightStarts.buffer, {
      format: 'uint32x2',
      byteOffset: owner.rightStarts.buffer.byteLength,
      length: 0
    });
    const nodes = new GPUIntervalOverlapJoin(owner).getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toContain('interval-overlap-join-cardinality');
    expect(nodes.map(node => node.id)).not.toContain('interval-overlap-join-pairs');
    const foreignGraph = new GPUCommandGraph(device);
    const local = createProps(foreignGraph, 0, 1);
    expect(() =>
      new GPUIntervalOverlapJoin({...local, leftStarts: owner.leftStarts}).getCommandNodes(
        foreignGraph
      )
    ).toThrow(/^interval-overlap-join views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('checks an oversized aligned pair binding only on a path that binds it', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 0, 1);
    const capacity = 33_554_432; // 128 MiB of uint32 rows. The leading word is extra binding space.
    const backing = createTransientView(graph, 'padded-left-pair-rows', 'uint32', capacity + 1);
    props.output.leftRows = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: capacity,
      byteOffset: 4
    });
    props.output.rightRows = createTransientView(
      graph,
      'large-right-pair-rows',
      'uint32',
      capacity
    );

    const nodes = new GPUIntervalOverlapJoin(props).getCommandNodes(graph);
    const cardinality = nodes.find(node => node.id === 'interval-overlap-join-cardinality');
    expect(
      cardinality?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === props.output.status.complete
      )
    ).toBe(true);
    expect(
      nodes.some(node =>
        node.resources?.some(
          resource =>
            'buffer' in resource &&
            (resource.buffer === props.output.leftRows ||
              resource.buffer === props.output.rightRows)
        )
      )
    ).toBe(false);

    const active = new GPUIntervalOverlapJoin({
      ...props,
      id: 'active-interval-join',
      leftStarts: props.rightStarts,
      leftEnds: props.rightEnds
    });
    expect(() => active.getCommandNodes(graph)).toThrow(
      /^active-interval-join output\.leftRows chunk 0 needs 134217732 bytes in one binding \(limit 134217728\)/
    );

    const foreignGraph = new GPUCommandGraph(device);
    const foreignRows = createTransientView(foreignGraph, 'foreign-pair-rows', 'uint32', capacity);
    const foreign = new GPUIntervalOverlapJoin({
      ...props,
      output: {...props.output, rightRows: foreignRows}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(
      /^interval-overlap-join views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('bounds the maximum-row declaration including radix sorts and hierarchical scans', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const maximum = INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT;
    const props = createProps(graph, maximum, maximum);
    const leftSourceIds = createTransientView(graph, 'left-source-ids', 'uint32', maximum);
    const rightSourceIds = createTransientView(graph, 'right-source-ids', 'uint32', maximum);
    props.leftMask = createTransientView(graph, 'left-mask', 'uint32', maximum);
    props.rightMask = createTransientView(graph, 'right-mask', 'uint32', maximum);
    props.leftSourceIds = leftSourceIds;
    props.rightSourceIds = rightSourceIds;
    props.output.leftIds = createTransientView(graph, 'left-pair-ids', 'uint32', 2);
    props.output.rightIds = createTransientView(graph, 'right-pair-ids', 'uint32', 2);
    const contributor = new GPUIntervalOverlapJoin(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.some(node => node.id.includes('-radix-digit-'))).toBe(true);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});
