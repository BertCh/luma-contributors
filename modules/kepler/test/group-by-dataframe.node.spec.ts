// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {compileKeplerGroupBy, type KeplerGroupByProps} from '../src/aggregation/kepler-group-by';
import {createKeplerGroupByDataFrame} from '../src/aggregation/kepler-group-by-dataframe';
import {
  createNullWebGPUDevice,
  createVectorView
} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {floatWords, groupByFixtures, referenceGroupBy} from './group-by-dataframe-test-utils';

test('published Group By validates its allowance and global key window before allocation', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props: KeplerGroupByProps = {
    id: 'budgeted-group-by',
    source: {datasetId: 'groups', revision: 1},
    settings: {
      keyColumn: 'category',
      population: 'all',
      numericalPolicy: 'float32',
      aggregations: [{column: 'category', operation: 'count', name: 'count'}]
    },
    sourceFields: ['category'],
    key: createTransientView(graph, 'key', 'uint32', 1),
    dictionaryCount: 1,
    columns: {},
    outputs: {
      keys: createTransientView(graph, 'keys-out', 'uint32', 2),
      keyValidity: createTransientView(graph, 'key-validity-out', 'uint32', 2),
      firstSourceRows: createTransientView(graph, 'first-source-rows-out', 'uint32', 2),
      status: createTransientView(graph, 'status-out', 'uint32', 4),
      measures: {
        count: {
          values: createTransientView(graph, 'count-out', 'uint32', 2),
          validity: createTransientView(graph, 'count-validity-out', 'uint32', 2)
        }
      }
    }
  };
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    for (const budget of [-1, 0.5, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      expect(() => compileKeplerGroupBy(graph, props, budget)).toThrow(
        'budgeted-group-by maximumDataFrameBytes must be an integer in [0, 9007199254740991]'
      );
    }
    for (const dictionaryCount of [-1, 1.5, 0x100000000, Infinity]) {
      expect(() =>
        compileKeplerGroupBy(
          graph,
          {...props, dictionaryCount, keyWindow: {start: 0, capacity: 1}},
          1024
        )
      ).toThrow('budgeted-group-by dictionaryCount must be an integer in [0, 4294967295]');
    }
    for (const start of [-1, 0.5, 2]) {
      expect(() =>
        compileKeplerGroupBy(graph, {...props, keyWindow: {start, capacity: 1}}, 1024)
      ).toThrow('budgeted-group-by keyWindow.start must be an integer in [0, 1]');
    }
    for (const capacity of [0, 1.5, 2]) {
      expect(() =>
        compileKeplerGroupBy(graph, {...props, keyWindow: {start: 1, capacity}}, 1024)
      ).toThrow('budgeted-group-by keyWindow.capacity must be an integer in [1, 1]');
    }
    expect(() =>
      compileKeplerGroupBy(graph, {...props, dictionaryCount: 0xffffffff}, 1024)
    ).toThrow('budgeted-group-by keyWindow.capacity must be an integer in [1, 1048576]');

    // COUNT(*) alone would exceed the delegated command limit across these tiny batches,
    // even though their buffers fit the allowance. The existing primitive route stays available.
    const keyChunk = createTransientView(graph, 'small-key-chunk', 'uint32', 1);
    const key = createVectorView(
      'fragmented-keys',
      'uint32',
      Array.from({length: 2048}, () => keyChunk)
    );
    expect(
      createKeplerGroupByDataFrame(
        graph,
        'fragmented-group-by',
        {...props, key},
        props.settings,
        2,
        1024 * 1024
      )
    ).toBeUndefined();
    expect(createBuffer).not.toHaveBeenCalled();
  } finally {
    createBuffer.mockRestore();
    device.destroy();
  }
});

test('Group By oracle keeps one null group, counts row membership and preserves source order', () => {
  expect(referenceGroupBy(groupByFixtures.mixed, ['count', 'min', 'max'])).toEqual({
    keys: [2, 4, 0, 1],
    keyValidity: [1, 0, 1, 1],
    firstRows: [0, 1, 2, 4],
    measures: [
      {values: [2, 2, 2, 1], validity: [1, 1, 1, 1]},
      {values: [4, 8, 3, NaN], validity: [1, 1, 1, 0]},
      {values: [6, 12, 3, NaN], validity: [1, 1, 1, 0]}
    ],
    status: [4, 0, 0, 0]
  });
  expect(referenceGroupBy(groupByFixtures.allNull, ['count', 'mean'])).toEqual({
    keys: [0],
    keyValidity: [0],
    firstRows: [0],
    measures: [
      {values: [4], validity: [1]},
      {values: [5], validity: [1]}
    ],
    status: [1, 0, 0, 0]
  });
});

test('Group By oracle separates invalid keys and nonfinite source fields', () => {
  expect(referenceGroupBy(groupByFixtures.nonfiniteWindow, ['count', 'sum', 'mean'])).toEqual({
    keys: [0, 2],
    keyValidity: [1, 0],
    firstRows: [2, 5],
    measures: [
      {values: [2, 1], validity: [1, 1]},
      {values: [10, 5], validity: [1, 1]},
      {values: [5, 5], validity: [1, 1]}
    ],
    status: [2, 1, 3, 0]
  });
  expect(referenceGroupBy(groupByFixtures.nonfiniteWindow, ['count']).status).toEqual([2, 1, 0, 0]);
  const {measures} = referenceGroupBy(groupByFixtures.signedZeros, ['min', 'max']);
  expect(measures.map(measure => floatWords(measure.values))).toEqual([
    [0x80000000, 0x80000000],
    [0x80000000, 0]
  ]);
});
