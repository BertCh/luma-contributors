// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, type ReactNode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {LinkedInspector} from '../src/inspection';
import {MapWorkspaceView, useMapWorkspace, type MapWorkspace} from '../src/workspace';
import {createMapBrush} from '../src/workspace/gpu-filter-brush';
import {saveMapProject} from '../src/workspace/project';
import type {MapDataset} from '../src/workspace/session';

vi.mock('../src/inspection', () => ({LinkedInspector: vi.fn(() => null)}));
vi.mock('../src/workspace/map-stage', () => ({
  MapStage: ({children}: {children: ReactNode}) => children,
  WorkspaceMapProvider: ({children}: {children: ReactNode}) => children
}));
vi.mock('../src/workspace/gpu-filter-brush', {spy: true});

const ROW_COUNT = 65536;

test.each([
  'CPU fallback',
  'paired GPU'
])('%s playback adds no reference-population scan after warmup', async mode => {
  const {createMapBrush: createRealBrush} = await vi.importActual<
    typeof import('../src/workspace/gpu-filter-brush')
  >('../src/workspace/gpu-filter-brush');
  const brush = vi.mocked(createMapBrush);
  const open = vi.fn<NonNullable<Parameters<typeof createRealBrush>[0]>>(
    async (_values, secondaryValues) => {
      if (mode === 'CPU fallback') throw new Error('WebGPU unavailable');
      expect(secondaryValues).toBeDefined();
      return {
        async read(settings) {
          const {minimum, maximum} = settings.secondary ?? {};
          if (minimum === undefined || maximum === undefined)
            throw new Error('Expected a paired time window.');
          const rows: number[] = [];
          for (let timestamp = maximum; timestamp >= minimum; timestamp--) {
            const row = ROW_COUNT - timestamp;
            if (row % 2 === 0) rows.push(row);
          }
          return rows;
        },
        destroy() {}
      };
    }
  );
  brush.mockImplementation(() => createRealBrush(open));

  const dataset: MapDataset = {
    name: 'Playback',
    style: {field: 'score'},
    features: Array.from({length: ROW_COUNT}, (_, row) => ({
      type: 'Feature',
      properties: {score: row % 2, stamp: ROW_COUNT - row},
      geometry: {type: 'Point', coordinates: [0, 0]}
    }))
  };
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:640px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    brush.mockImplementation(createRealBrush);
  });

  let timestampRows: Set<number> | undefined;
  let observed = false;
  let workspace!: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([dataset]);
    if (!observed) {
      observed = true;
      const time = workspace.current!.columns.find(column => column.key === 'stamp')!;
      time.values = new Proxy(time.values, {
        get(values, key, receiver) {
          if (typeof key === 'string' && /^\d+$/.test(key)) timestampRows?.add(Number(key));
          return Reflect.get(values, key, receiver);
        }
      });
    }
    return createElement(MapWorkspaceView, {workspace, renderer: 'canvas'});
  }
  const inspector = vi.mocked(LinkedInspector);
  flushSync(() => root.render(createElement(Host)));
  flushSync(() => workspace.updateFilters({range: [0, 0], timeField: 'stamp', time: [1, 1]}));

  for (const minimum of [2, 4, 6]) {
    timestampRows = new Set();
    flushSync(() => workspace.brushFilters({time: [minimum, minimum + 1]}));
    await vi.waitFor(() => expect(workspace.filters.time).toEqual([minimum, minimum + 1]));
    const primaryRow = ROW_COUNT - minimum;
    expect(workspace.rows).toEqual([primaryRow]);
    expect(inspector.mock.lastCall?.[0].rowsWithoutRange).toEqual([primaryRow - 1, primaryRow]);
    // Suggestions can inspect the newly visible observations. An index lookup must not
    // read any timestamps outside the window, as the former full reference scan did.
    const windowRows = new Set([primaryRow - 1, primaryRow]);
    expect([...timestampRows].filter(row => !windowRows.has(row))).toEqual([]);
  }
  expect(open).toHaveBeenCalledTimes(mode === 'paired GPU' ? 1 : 3);
});

test('the linked inspector keeps mixed-precision timeline membership through filtering and reopen', () => {
  const threshold = 0.7;
  const rounded = Math.fround(threshold);
  const samples = [
    {name: 'Keep first float32', score: 1, stamp: rounded},
    {name: 'Other double', score: 2, stamp: threshold},
    {name: 'Keep second float32', score: 2, stamp: rounded},
    {name: 'Keep different double', score: 1, stamp: rounded}
  ];
  const dataset: MapDataset = {
    name: 'Mixed timeline',
    style: {field: 'score'},
    summary: [
      {
        label: 'grid',
        value: JSON.stringify({
          width: samples.length,
          height: 1,
          spacing: [1, 1],
          firstCenter: [0, 0],
          float32Cells: {stamp: [0, 2]}
        })
      }
    ],
    features: samples.map((properties, longitude) => ({
      type: 'Feature',
      properties,
      geometry: {type: 'Point', coordinates: [longitude, 0]}
    }))
  };
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:640px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  let workspace!: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([dataset]);
    return createElement(MapWorkspaceView, {workspace, renderer: 'canvas'});
  }
  const inspector = vi.mocked(LinkedInspector);
  const expectMembership = (reference: number[]) => {
    expect(workspace.filters.time).toEqual([threshold, threshold]);
    expect(workspace.rows).toEqual([0, 3]);
    expect(inspector.mock.lastCall?.[0].rowsWithoutRange).toEqual(reference);
  };

  flushSync(() => root.render(createElement(Host)));
  flushSync(() => workspace.updateFilters({range: [1, 1]}));
  flushSync(() => workspace.brushFilters({timeField: 'stamp', time: [threshold, threshold]}));
  expectMembership([0, 1, 2, 3]);
  flushSync(() => workspace.updateFilters({query: 'Keep'}));
  expectMembership([0, 2, 3]);

  const saved = saveMapProject(workspace, {
    camera: {longitude: 0, latitude: 0, zoom: 3},
    basemap: 'None',
    showLabels: false,
    showGrid: false,
    comparison: '',
    split: 0.5
  });
  flushSync(() => workspace.restoreProject(saved));
  expectMembership([0, 2, 3]);
});
