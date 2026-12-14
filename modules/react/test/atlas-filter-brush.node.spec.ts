// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {
  createWorkspaceCommands,
  createWorkspaceState,
  reduceWorkspace
} from '../src/workspace/controller';
import {createMapBrush} from '../src/workspace/gpu-filter-brush';
import type {MapRangeSettings} from '../src/workspace/gpu-filter';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {isWithinThresholdRange} from '../src/workspace/threshold';
import type {MapDataset} from '../src/workspace/session';

const data: MapDataset = {
  name: 'Observations',
  features: Array.from({length: 65536}, (_, row) => ({
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [0, 0]},
    properties: {value: row, timestamp: 1735689600000 + row}
  }))
};
const original = createWorkspaceState([data]);

function createHarness() {
  let current = original;
  const pending: ((rows: Uint32Array) => void)[] = [];
  const destroy = vi.fn();
  const read = vi.fn(
    (_settings: MapRangeSettings, _signal: AbortSignal) =>
      new Promise<number[]>(resolve => pending.push(rows => resolve(Array.from(rows))))
  );
  const open = vi.fn(async (_values: readonly number[], _secondaryValues?: readonly number[]) => ({
    read,
    destroy
  }));
  const brush = createMapBrush(open);
  const commands = createWorkspaceCommands(
    action => {
      current = reduceWorkspace(current, action);
    },
    1,
    brush
  );
  const select = (minimum: number, maximum: number) =>
    commands.brushFilters(current.present.layers[0], current.present.filters, {
      range: [minimum, maximum]
    });
  return {brush, open, commands, select, destroy, read, pending, state: () => current.present};
}

test('one column upload serves repeated brushes and late results cannot replace the last interaction', async () => {
  const {brush, open, select, pending, read, state, destroy} = createHarness();
  select(1, 1);
  await Promise.resolve();
  select(9, 10);
  await Promise.resolve();
  expect(read.mock.calls[0][1].aborted).toBe(true);
  expect(state()).toBe(original.present);
  expect(open).toHaveBeenCalledOnce();
  pending[1](new Uint32Array([9, 10]));
  await vi.waitFor(() => expect(state().filters.range).toEqual([9, 10]));
  expect(state().rows).toEqual([9, 10]);
  pending[0](new Uint32Array([1]));
  select(5, 5);
  await Promise.resolve();
  brush.destroy();
  pending[2](new Uint32Array([5]));
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(destroy).toHaveBeenCalledOnce();
  expect(state().rows).toEqual([9, 10]);
});

test('a new edit flushes the outstanding brush and spatial filters remain synchronous', async () => {
  const {brush, select, pending, read, state, commands} = createHarness();
  commands.selectRow('1', 3);
  select(6, 7);
  await Promise.resolve();
  commands.updateFilters('1', {spatial: new Set([7, 8])});
  expect(state().rows).toEqual([7]);
  expect(state().selected).toBeNull();
  select(8, 8);
  expect(state().rows).toEqual([8]);
  pending[0](new Uint32Array([6, 7]));
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(read).toHaveBeenCalledOnce();
  expect(state().rows).toEqual([8]);
  brush.destroy();
});

test('range and time gestures merge while pending and reuse the same column pair', async () => {
  const {brush, open, select, read, state, pending, commands} = createHarness();
  const timestamp = 1735689600000;
  const setTime = (time: readonly [number, number] | null) =>
    commands.brushFilters(state().layers[0], state().filters, {timeField: 'timestamp', time});
  select(2, 5);
  setTime([timestamp + 3, timestamp + 4]);
  await Promise.resolve();
  const {columns} = state().layers[0];
  expect(open.mock.calls.at(-1)?.[0]).toBe(columns[0].values);
  expect(open.mock.calls.at(-1)?.[1]).toBe(columns[1].values);
  expect(read).toHaveBeenCalledOnce();
  expect(read.mock.calls[0][0]).toEqual({
    minimum: 2,
    maximum: 5,
    secondary: {minimum: timestamp + 3, maximum: timestamp + 4}
  });
  expect(state()).toBe(original.present);
  pending[0](new Uint32Array([3, 4]));
  await vi.waitFor(() => expect(state().rows).toEqual([3, 4]));
  expect(state().filters.range).toEqual([2, 5]);
  expect(state().filters.time).toEqual([timestamp + 3, timestamp + 4]);
  select(1, 4);
  await Promise.resolve();
  setTime([timestamp + 4, timestamp + 6]);
  await Promise.resolve();
  expect(read.mock.calls[1][1].aborted).toBe(true);
  pending[1](new Uint32Array([3, 4]));
  pending[2](new Uint32Array([4]));
  await vi.waitFor(() => expect(state().rows).toEqual([4]));
  setTime(null);
  await Promise.resolve();
  expect(read.mock.calls[3][0].secondary).toBeUndefined();
  pending[3](new Uint32Array([1, 2, 3, 4]));
  await vi.waitFor(() => expect(state().rows).toEqual([1, 2, 3, 4]));
  expect(open).toHaveBeenCalledTimes(2);
  brush.destroy();
});

test('a paired read failure applies both bounds with a single CPU fallback', async () => {
  const {brush, select, state, commands, read} = createHarness();
  read.mockRejectedValueOnce(new Error('Device lost'));
  select(8, 12);
  commands.brushFilters(state().layers[0], state().filters, {timeField: 'value', time: [10, 14]});
  await vi.waitFor(() => expect(state().rows).toEqual([10, 11, 12]));
  expect(state().filters.range).toEqual([8, 12]);
  expect(state().filters.time).toEqual([10, 14]);
  brush.destroy();
});

test('a failed time brush falls back to the same host bounds and permits a fresh lease', async () => {
  const {brush, open, state, commands} = createHarness();
  open.mockRejectedValueOnce(new Error('Device unavailable'));
  const apply = () =>
    commands.brushFilters(state().layers[0], state().filters, {timeField: 'value', time: [1, 2]});
  apply();
  await vi.waitFor(() => expect(state().filters.time).toEqual([1, 2]));
  expect(state().rows).toEqual([1, 2]);
  apply();
  expect(open).toHaveBeenCalledTimes(2);
  brush.destroy();
});

test('withdrawal flushes a pending brush to CPU and retires the cached session', async () => {
  const lease = new AbortController();
  const layer = original.present.layers[0];
  const {filters} = original.present;
  let resolveRead!: (rows: number[]) => void;
  const pending = new Promise<number[]>(resolve => {
    resolveRead = resolve;
  });
  const read = vi.fn(() => pending);
  const destroy = vi.fn();
  const open = vi.fn(async () => ({read, destroy, signal: lease.signal}));
  open.mockImplementationOnce(async () => ({read, destroy, signal: lease.signal}));
  open.mockImplementationOnce(async () => ({
    read: vi.fn(async () => [4]),
    destroy,
    signal: new AbortController().signal
  }));
  const brush = createMapBrush(open);
  const commit = vi.fn();
  try {
    brush.update(layer, filters, {range: [2, 2]}, commit);
    await vi.waitFor(() => expect(read).toHaveBeenCalledOnce());
    lease.abort();
    expect(commit).toHaveBeenCalledExactlyOnceWith({range: [2, 2]});
    resolveRead([2]);
    await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
    expect(commit).toHaveBeenCalledOnce();
    brush.update(layer, filters, {range: [4, 4]}, commit);
    await vi.waitFor(() => expect(commit).toHaveBeenLastCalledWith({range: [4, 4]}, [4]));
    expect(open).toHaveBeenCalledTimes(2);
  } finally {
    brush.destroy();
  }
});

test('workspace GPU brushes use the column precision for both range bounds', async () => {
  const source = original.present.layers[0];
  const layer = {
    ...source,
    style: {...source.style, field: 'value'},
    summary: [{label: 'float32Fields', value: '["value"]'}]
  };
  const read = vi.fn(async () => []);
  const brush = createMapBrush(async () => ({read, destroy() {}}));
  try {
    brush.update(layer, original.present.filters, {range: [0.7, 0.9]}, vi.fn());
    await vi.waitFor(() =>
      expect(read).toHaveBeenCalledWith(
        {minimum: 0.7, maximum: 0.9, secondary: undefined},
        expect.any(AbortSignal)
      )
    );
    brush.update(
      layer,
      original.present.filters,
      {range: [0.7, 0.9], timeField: 'value', time: [0.7, 0.9]},
      vi.fn()
    );
    await vi.waitFor(() =>
      expect(read).toHaveBeenLastCalledWith(
        {
          minimum: 0.7,
          maximum: 0.9,
          secondary: {
            minimum: 0.7,
            maximum: 0.9
          }
        },
        expect.any(AbortSignal)
      )
    );
  } finally {
    brush.destroy();
  }
});

test('small brushes stay synchronous', () => {
  const {brush, open} = createHarness();
  let current = createWorkspaceState([{...data, features: data.features.slice(0, 5)}]);
  const commands = createWorkspaceCommands(
    action => {
      current = reduceWorkspace(current, action);
    },
    1,
    brush
  );
  commands.brushFilters(current.present.layers[0], current.present.filters, {range: [1, 2]});
  expect(current.present.rows).toEqual([1, 2]);
  expect(open).not.toHaveBeenCalled();
  brush.destroy();
});

test('numeric timeline uses the same selected rows before and after withdrawal', async () => {
  const dataset = {
    ...data,
    summary: [{label: 'float32Fields', value: '["value"]'}],
    features: data.features.map((feature, row) =>
      row === 4
        ? {...feature, properties: {...feature.properties, value: Math.fround(0.7)}}
        : feature
    )
  };
  let current = createWorkspaceState([dataset]);
  const revoke = new AbortController();
  const brush = createMapBrush(async values => ({
    signal: revoke.signal,
    async read({minimum = -Infinity, maximum = Infinity}) {
      return values.flatMap((value, row) =>
        isWithinThresholdRange(value, minimum, maximum) ? [row] : []
      );
    },
    destroy() {}
  }));
  const commands = createWorkspaceCommands(
    action => {
      current = reduceWorkspace(current, action);
    },
    1,
    brush
  );
  const applyWindow = () =>
    commands.brushFilters(current.present.layers[0], current.present.filters, {
      timeField: 'value',
      time: [0.7, 0.7]
    });
  try {
    applyWindow();
    await vi.waitFor(() => expect(current.present.rows).toEqual([4]));
    applyWindow();
    revoke.abort();
    expect(current.present.rows).toEqual([4]);
    expect(current.present.filters.time).toEqual([0.7, 0.7]);
  } finally {
    brush.destroy();
  }
});

test('timeline fallback treats equal stored values alike regardless of cell markers', () => {
  const score = Math.fround(0.7);
  let current = createWorkspaceState([
    {
      name: 'Mixed cells',
      features: [0, 1].map(row => ({
        type: 'Feature',
        geometry: gridPolygon([0, 0, 2, 1], 2, 1, row),
        properties: {score}
      })),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 1,
            spacing: [1, 1],
            firstCenter: [0.5, 0.5],
            float32Cells: {score: [1]}
          })
        }
      ]
    }
  ]);
  const open = vi.fn(async () => ({read: async () => [], destroy() {}}));
  const brush = createMapBrush(open);
  const commands = createWorkspaceCommands(
    action => {
      current = reduceWorkspace(current, action);
    },
    1,
    brush
  );
  commands.brushFilters(current.present.layers[0], current.present.filters, {
    timeField: 'score',
    time: [0.7, 0.7]
  });
  expect(open).not.toHaveBeenCalled();
  expect(current.present.rows).toEqual([0, 1]);
  brush.destroy();
});

test('withdrawing during brush startup commits immediately and destroys any late session', async () => {
  const read = vi.fn(async () => []);
  const destroy = vi.fn();
  let complete!: (session: {read: typeof read; destroy: typeof destroy}) => void;
  const opening = new Promise<Parameters<typeof complete>[0]>(resolve => {
    complete = resolve;
  });
  let withdraw!: () => void;
  const brush = createMapBrush((_values, _secondary, _signal, onWithdraw) => {
    withdraw = onWithdraw;
    return opening;
  });
  const commit = vi.fn();
  brush.update(original.present.layers[0], original.present.filters, {range: [2, 3]}, commit);
  withdraw();
  expect(commit).toHaveBeenCalledExactlyOnceWith({range: [2, 3]});
  complete({read, destroy});
  await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
  expect(read).not.toHaveBeenCalled();
  expect(commit).toHaveBeenCalledOnce();
  brush.destroy();
});
