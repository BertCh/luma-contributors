// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, onTestFinished, test, vi} from 'vitest';
import {
  createWorkspaceCommands,
  createWorkspaceState,
  reduceWorkspace
} from '../src/workspace/controller';
import {createMapBrush} from '../src/workspace/gpu-filter-brush';
import {indexTimeRows} from '../src/workspace/panels';

test('time indexing reads the reference population once and returns inclusive windows in row order', () => {
  const population = Array.from({length: 3900}, (_, row) => row).filter(row => row !== 4);
  const values = [3, 1, 3, NaN, 2, 2, ...Array<number>(population.length).fill(10)];
  let reads = 0;
  const timestamps = new Proxy(values, {
    get(source, key, receiver) {
      if (typeof key === 'string' && /^\d+$/.test(key)) reads++;
      return Reflect.get(source, key, receiver);
    }
  });
  const windowRows = indexTimeRows(population, timestamps);
  expect(reads).toBe(population.length);
  expect(windowRows([2, 3])).toEqual([0, 2, 5]);
  expect(windowRows([1, 1])).toEqual([1]);
  expect(windowRows([3, 3])).toEqual([0, 2]);
  expect(windowRows([4, 5])).toEqual([]);
  expect(reads).toBe(population.length);
});

test('repeated CPU fallback brushes reuse the warmed workspace time index', async () => {
  const decimal = 0.7;
  let state = createWorkspaceState([
    {
      name: 'Observations',
      style: {field: 'score'},
      features: Array.from({length: 65536}, (_, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0]},
        properties: {
          score: row % 2,
          timestamp: row === 0 ? Math.fround(decimal) : row === 2 ? decimal : row + 1
        }
      }))
    }
  ]);
  const layer = state.present.layers[0];
  const column = layer.columns.find(column => column.key === 'timestamp')!;
  let reads = 0;
  column.values = new Proxy(column.values, {
    get(source, key, receiver) {
      if (typeof key === 'string' && /^\d+$/.test(key)) reads++;
      return Reflect.get(source, key, receiver);
    }
  });
  const open = vi.fn(async () => {
    throw new Error('WebGPU unavailable');
  });
  const brush = createMapBrush(open);
  onTestFinished(brush.destroy);
  const commands = createWorkspaceCommands(
    action => {
      state = reduceWorkspace(state, action);
    },
    1,
    brush
  );
  commands.updateFilters(layer.id, {range: [0, 0], timeField: 'timestamp', time: [0, 0]});
  expect(state.present.rows).toEqual([]);
  expect(reads).toBe(32768);

  const readsByWindow: number[] = [];
  for (const [bound, timeExact, rows] of [
    [decimal, false, [0, 2]],
    [decimal, true, [2]],
    [5, true, [4]],
    [7, true, [6]]
  ] as const) {
    reads = 0;
    commands.brushFilters(layer, state.present.filters, {time: [bound, bound], timeExact});
    await vi.waitFor(() => {
      expect(state.present.filters.time).toEqual([bound, bound]);
      expect(state.present.filters.timeExact).toBe(timeExact);
      expect(state.present.rows).toEqual(rows);
    });
    readsByWindow.push(reads);
  }
  expect(open).toHaveBeenCalledTimes(4);
  expect(readsByWindow).toEqual([0, 0, 0, 0]);
});
