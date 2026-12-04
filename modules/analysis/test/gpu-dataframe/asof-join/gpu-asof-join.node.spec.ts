// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUAsOfJoinParameterValues,
  GPUAsOfJoin,
  type GPUAsOfJoinProps
} from '../../../src/dataframe-analysis/asof-join/index';
import {AS_OF_JOIN_MAXIMUM_ROW_COUNT} from '../../../src/dataframe-analysis/asof-join/asof-join-parameters';
import {
  createNullWebGPUDevice,
  createOutputBuffer,
  createVectorView,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  FLOAT_BOUNDARY_LEFT,
  FLOAT_BOUNDARY_RIGHT,
  FLOAT_LEFT,
  FLOAT_MATCHES,
  FLOAT_RIGHT,
  MAXIMUM_FLOAT_TIME,
  MAXIMUM_TIME,
  mergeAsOf,
  MINIMUM_FLOAT_TICK,
  MINIMUM_TIME,
  MISSING_ROW,
  WORD_LEFT,
  WORD_MATCHES,
  WORD_RIGHT
} from './asof-join-reference';

function createProps(
  graph: GPUCommandGraph,
  format: 'float32' | 'uint32x2' = 'float32',
  leftCount = 3,
  rightCount = 4
): GPUAsOfJoinProps {
  return {
    leftTimestamps: createTransientView(graph, 'left-times', format, leftCount),
    rightTimestamps: createTransientView(graph, 'right-times', format, rightCount),
    output: {
      rightRows: createTransientView(graph, 'right-rows', 'uint32', leftCount),
      validity: createTransientView(graph, 'validity', 'uint32', leftCount),
      status: {count: createTransientView(graph, 'count', 'uint32', 1)}
    }
  };
}

it('merges hand-checked float groups with missing keys, masks and duplicate orders', () => {
  const merged = mergeAsOf(FLOAT_LEFT, FLOAT_RIGHT, 0.75);
  expect(merged.rightRows).toEqual(FLOAT_MATCHES);
  expect(merged.validity).toEqual([1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0]);
  expect(merged.leftIds).toEqual(FLOAT_LEFT.sourceIds);
  expect(merged.rightIds?.slice(0, 4)).toEqual([34, MISSING_ROW, 90, MISSING_ROW]);
  expect(merged.count).toBe(15);
  expect(mergeAsOf({timestamps: [4, 5, 6]}, {timestamps: [5]}).rightRows).toEqual([
    MISSING_ROW,
    0,
    0
  ]);
  expect(mergeAsOf({timestamps: [5]}, {timestamps: []}).rightRows).toEqual([MISSING_ROW]);
  const left = {timestamps: [3], groupIds: [1]};
  const right = {timestamps: [1, 2, 3], groupIds: [0, 1, 0]};
  expect(mergeAsOf(left, right).rightRows).toEqual([1]);
  expect(mergeAsOf({timestamps: [3]}, {timestamps: [1, NaN, 3]}).rightRows).toEqual([2]);
});

it('merges exact scalar tolerance boundaries including subnormal and overflowing gaps', () => {
  expect(mergeAsOf(FLOAT_BOUNDARY_LEFT, FLOAT_BOUNDARY_RIGHT, 1).rightRows).toEqual([
    MISSING_ROW,
    4,
    MISSING_ROW,
    MISSING_ROW,
    5,
    5,
    6,
    1
  ]);
  expect(
    mergeAsOf(FLOAT_BOUNDARY_LEFT, FLOAT_BOUNDARY_RIGHT, MAXIMUM_FLOAT_TIME).rightRows
  ).toEqual([2, 4, MISSING_ROW, 3, 5, 5, 6, 1]);
  expect(
    mergeAsOf(FLOAT_BOUNDARY_LEFT, FLOAT_BOUNDARY_RIGHT, MINIMUM_FLOAT_TICK).rightRows
  ).toEqual([
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW,
    5,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW
  ]);
});

it('merges signed words at low-word borrows, wide epochs and the maximum unsigned difference', () => {
  expect(mergeAsOf(WORD_LEFT, WORD_RIGHT, 1n).rightRows).toEqual(WORD_MATCHES);
  const left = {timestamps: [MAXIMUM_TIME, 0n, -1n, MINIMUM_TIME]};
  const right = {timestamps: [MINIMUM_TIME]};
  expect(mergeAsOf(left, right, (1n << 63n) - 1n).rightRows).toEqual([
    MISSING_ROW,
    MISSING_ROW,
    0,
    0
  ]);
  expect(mergeAsOf(left, right, (1n << 64n) - 2n).rightRows).toEqual([MISSING_ROW, 0, 0, 0]);
  expect(mergeAsOf(left, right, (1n << 64n) - 1n).rightRows).toEqual([0, 0, 0, 0]);
});

it('packs the inclusive tolerances at float and unsigned word widths', () => {
  expect(getGPUAsOfJoinParameterValues(0.75)).toEqual(new Float32Array([0.75]));
  expect(getGPUAsOfJoinParameterValues(0x8000000000000001n)).toEqual(
    new Uint32Array([1, 0x80000000])
  );
  expect(getGPUAsOfJoinParameterValues(0xffffffffffffffffn)).toEqual(
    new Uint32Array([0xffffffff, 0xffffffff])
  );
  for (const invalid of [NaN, Infinity, -1, Number.MAX_VALUE]) {
    expect(() => getGPUAsOfJoinParameterValues(invalid)).toThrow(
      /^as-of-join tolerance must be a finite number in/
    );
  }
  expect(() => getGPUAsOfJoinParameterValues(-Number.MIN_VALUE)).toThrow(
    /^as-of-join tolerance must be non-negative before rounding/
  );
  for (const invalid of [-1n, 1n << 64n]) {
    expect(() => getGPUAsOfJoinParameterValues(invalid)).toThrow(
      /^as-of-join tolerance must be an unsigned duration in \[0, 18446744073709551615\]/
    );
  }
});

it('refuses mismatched formats, non-packed views and out-of-range shapes at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const base = createProps(graph);
    const wordTimes = createTransientView(graph, 'word-times', 'uint32x2', 4);
    const wrongLength = createTransientView(graph, 'short', 'uint32', 2);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 3);
    const strided = graph.createDataView(wrongFormat.buffer, {
      format: 'float32',
      length: 1,
      byteStride: 8
    });
    const chunks = createVectorView('chunks', 'float32', [wrongFormat]);
    const invalid: [Partial<GPUAsOfJoinProps>, RegExp][] = [
      [{leftTimestamps: wrongLength as never}, /^as-of-join leftTimestamps must be packed/],
      [{leftTimestamps: strided}, /^as-of-join leftTimestamps must be packed/],
      [{leftTimestamps: chunks as never}, /^as-of-join leftTimestamps must be one packed view/],
      [
        {rightTimestamps: wordTimes},
        /^as-of-join rightTimestamps must be packed, uint32-aligned float32/
      ],
      [
        {leftTimestamps: {...base.leftTimestamps, length: AS_OF_JOIN_MAXIMUM_ROW_COUNT + 1}},
        /^as-of-join leftTimestamps length must be an integer in \[0, 2147483616\]/
      ],
      [
        {rightTimestamps: {...base.rightTimestamps, length: AS_OF_JOIN_MAXIMUM_ROW_COUNT + 1}},
        /^as-of-join rightTimestamps length must be an integer in \[0, 2147483616\]/
      ],
      [{leftMask: wrongLength}, /^as-of-join leftMask must have 3 rows/],
      [{rightMask: wrongLength}, /^as-of-join rightMask must have 4 rows/],
      [
        {leftMask: wrongFormat as never},
        /^as-of-join leftMask must be packed, uint32-aligned uint32/
      ],
      [
        {leftGroupIds: wrongLength},
        /^as-of-join leftGroupIds and rightGroupIds must be supplied together/
      ],
      [
        {leftGroupIds: wrongLength, rightGroupIds: wrongLength},
        /^as-of-join leftGroupIds must have 3 rows/
      ],
      [
        {leftSourceIds: wrongLength},
        /^as-of-join leftSourceIds and output.leftIds must be supplied together/
      ],
      [
        {output: {...base.output, rightIds: wrongLength}},
        /^as-of-join rightSourceIds and output.rightIds must be supplied together/
      ],
      [{parameters: wrongLength}, /^as-of-join parameters must be packed, uint32-aligned float32/],
      [{parameters: wrongFormat}, /^as-of-join parameters must have 1 rows/],
      [{output: undefined}, /^as-of-join output must supply rightRows, validity and status/],
      [
        {output: {...base.output, status: undefined as never}},
        /^as-of-join output.status must supply count/
      ],
      [
        {output: {...base.output, rightRows: wrongLength}},
        /^as-of-join output.rightRows length must be an integer in \[3, 2147483616\]/
      ],
      [
        {output: {...base.output, validity: wrongFormat as never}},
        /^as-of-join output.validity must be packed/
      ],
      [
        {output: {...base.output, status: {count: wrongLength}}},
        /^as-of-join output.status.count must have 1 rows/
      ],
      [
        {output: {...base.output, status: {...base.output.status, complete: wrongLength} as never}},
        /^as-of-join output.status.complete has no writer; supported fields: count/
      ],
      [
        {output: {...base.output, validity: base.output.rightRows}},
        /^as-of-join output.rightRows.*output.validity.*must not overlap/
      ],
      [
        {leftMask: base.output.validity},
        /^as-of-join outputs must not share buffers with inputs: output.validity conflicts with leftMask/
      ],
      [
        {
          temporalContext: {
            epoch: 0n,
            unit: 'second',
            encoding: 'int64-words',
            axis: {kind: 'irregular'}
          }
        },
        /^as-of-join temporalContext does not support int64-words times; it reads float32-relative/
      ]
    ];
    for (const [patch, message] of invalid) {
      expect(() => new GPUAsOfJoin({...base, ...patch}), String(message)).toThrow(message);
    }

    const wordGraph = new GPUCommandGraph(device);
    const words = createProps(wordGraph, 'uint32x2');
    expect(
      () =>
        new GPUAsOfJoin({
          ...words,
          parameters: createTransientView(wordGraph, 'short-duration', 'uint32', 1)
        })
    ).toThrow(/^as-of-join parameters must have 2 rows/);
  } finally {
    device.destroy();
  }
});

it('rejects a status destination installed by the count getter during construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const {count} = props.output.status;
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    let countReads = 0;
    props.output.status = {
      get count() {
        countReads++;
        Object.defineProperty(this, 'complete', {value: complete});
        return count;
      }
    };
    expect(() => new GPUAsOfJoin(props)).toThrow(
      /^as-of-join output\.status\.complete was added or removed while output\.status was being read/
    );
    expect(countReads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('requires one import handle for active disjoint slices of a writable buffer', () => {
  const device = createNullWebGPUDevice();
  const shared = createOutputBuffer(device, 67);
  try {
    for (const [leftCount, rightCount] of [
      [3, 4],
      [3, 0],
      [0, 4]
    ] as const) {
      const graph = new GPUCommandGraph(device);
      const props = createProps(graph, 'float32', leftCount, rightCount);
      const first = importGraphBuffer(graph, 'shared-first', shared, 'uint32').buffer;
      const second = importGraphBuffer(graph, 'shared-second', shared, 'uint32').buffer;
      const rightRows = graph.createDataView(first, {format: 'uint32', length: leftCount});
      const validity = graph.createDataView(second, {
        format: 'uint32',
        length: leftCount,
        byteOffset: 256
      });
      props.output = {...props.output, rightRows, validity};
      if (leftCount === 0) {
        // The count can use the first handle as both row outputs are inactive.
        props.output.status.count = graph.createDataView(first, {format: 'uint32', length: 1});
        const nodes = new GPUAsOfJoin(props).getCommandNodes(graph);
        expect(nodes.map(node => node.id)).toEqual(['as-of-join-count']);
        continue;
      }
      expect(() => new GPUAsOfJoin(props)).toThrow(
        /^as-of-join output\.validity and output\.rightRows must use one graph handle/
      );
      props.output.validity = graph.createDataView(first, {
        format: 'uint32',
        length: leftCount,
        byteOffset: 256
      });
      if (rightCount === 0) {
        // An unbound right input can reference the second handle without conflicting.
        props.rightTimestamps = graph.createDataView(second, {
          format: 'float32',
          length: 0,
          byteOffset: shared.byteLength
        });
      }
      const nodes = new GPUAsOfJoin(props).getCommandNodes(graph);
      expect(nodes.slice(-2).map(node => node.id)).toEqual([
        'as-of-join-publish',
        'as-of-join-count'
      ]);
    }
  } finally {
    shared.destroy();
    device.destroy();
  }
});

it('captures bindings and keeps all optional ports within the eight-storage-binding limit', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const format of ['float32', 'uint32x2'] as const) {
      const graph = new GPUCommandGraph(device);
      recordWGSLKernelNodes(graph);
      const props = createProps(graph, format, 3, 260);
      props.leftGroupIds = createTransientView(graph, 'left-groups', 'uint32', 3);
      props.rightGroupIds = createTransientView(graph, 'right-groups', 'uint32', 260);
      props.leftMask = createTransientView(graph, 'left-mask', 'uint32', 3);
      props.rightMask = createTransientView(graph, 'right-mask', 'uint32', 260);
      props.parameters =
        format === 'float32'
          ? createTransientView(graph, 'duration', 'float32', 1)
          : createTransientView(graph, 'duration', 'uint32', 2);
      props.leftSourceIds = createTransientView(graph, 'left-source-ids', 'uint32', 3);
      props.rightSourceIds = createTransientView(graph, 'right-source-ids', 'uint32', 260);
      props.output.leftIds = createTransientView(graph, 'left-ids', 'uint32', 3);
      props.output.rightIds = createTransientView(graph, 'right-ids', 'uint32', 3);
      const originalCount = props.output.status.count;
      const originalValidity = props.output.validity;
      const contributor = new GPUAsOfJoin(props);
      props.leftGroupIds = undefined;
      props.output.validity = props.output.rightRows;
      props.output.status.count = props.output.rightRows;
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(nodes.some(node => node.id.startsWith('as-of-join-sort-groups'))).toBe(true);
      const sources = getParsedKernelSources(nodes);
      const lookup = sources.get('as-of-join-lookup');
      expect(lookup).toContain('lowerBoundCompactGroups');
      expect(lookup).toContain('upperBoundCompactTimes(first, last, timeKey)');
      expect(lookup).toContain('if (upper == first) { return; }');
      expect(lookup).toContain(
        format === 'uint32x2' ? 'subtractUint64(timeKey, candidateKey)' : 'timeKey == candidateKey'
      );
      for (const {id, source} of sources.configurations) {
        expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      }
      const publish = getWGSLKernelNodeRecord(graph, 'as-of-join-publish');
      expect(publish?.bindings.find(binding => binding.name === 'validity')?.view).toBe(
        originalValidity
      );
      expect(getWGSLKernelNodeRecord(graph, 'as-of-join-count')?.bindings[0].view).toBe(
        originalCount
      );
    }
  } finally {
    device.destroy();
  }
});

it('accepts unbound end-of-buffer slices and checks graph ownership even for empty inputs', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const [leftCount, rightCount] of [
      [0, 4],
      [3, 0]
    ]) {
      const graph = new GPUCommandGraph(device);
      const props = createProps(graph, 'float32', leftCount, rightCount);
      const emptyPort = leftCount === 0 ? 'leftTimestamps' : 'rightTimestamps';
      const emptyBuffer = props[emptyPort].buffer;
      props[emptyPort] = graph.createDataView(emptyBuffer, {
        format: 'float32',
        length: 0,
        byteOffset: emptyBuffer.byteLength
      });
      const contributor = new GPUAsOfJoin(props);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.map(node => node.id)).toEqual(
        leftCount === 0 ? ['as-of-join-count'] : ['as-of-join-publish', 'as-of-join-count']
      );
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      expect(
        getParsedKernelSources(nodes).constantsById.get('as-of-join-count')?.['LEFT_ROW_COUNT']
      ).toBe(leftCount);
    }
    const originalGraph = new GPUCommandGraph(device);
    const otherGraph = new GPUCommandGraph(device);
    const local = createProps(otherGraph, 'float32', 1, 0);
    const foreignEmpty = createTransientView(originalGraph, 'other-empty', 'float32', 0);
    const contributor = new GPUAsOfJoin({...local, rightTimestamps: foreignEmpty});
    expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
      /^as-of-join views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});
