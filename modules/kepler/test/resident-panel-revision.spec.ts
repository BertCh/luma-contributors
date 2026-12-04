// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {act, createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {KeplerComputeSession} from '../src/session/compute-session';
import {makeResidentChartTestMask} from './utils/resident-chart-test-mask';
import {ResidentChartCard} from '../../../examples/deck/kepler-compute/src/resident-chart-panel';
import {ResidentChartProvider} from '../../../examples/deck/kepler-compute/src/resident-chart-provider';
import type {NativeChartConfiguration} from '../../../examples/deck/kepler-compute/src/resident-chart-plan';
import {ResidentScopeBinding} from '../../../examples/deck/kepler-compute/src/resident-scope-binding';
import {
  ResidentPanelView,
  ResidentPanelViewContext
} from '../../../examples/deck/kepler-compute/src/resident-panel-request';

/** Delay delivery to React after actual readback, independently for each mounted card. */
function holdChartResults(provider: ResidentChartProvider) {
  const requests: {
    readerId: string;
    title: NativeChartConfiguration['title'];
    computed: ReturnType<ResidentChartProvider['read']>;
    release(): void;
  }[] = [];
  const removedReaders: string[] = [];
  return {
    requests,
    removedReaders,
    getRevision: () => provider.getRevision(),
    subscribe: (listener: () => void) => provider.subscribe(listener),
    remove(readerId: string) {
      removedReaders.push(readerId);
      return provider.remove(readerId);
    },
    async read(chart: NativeChartConfiguration, readerId = chart.id) {
      let release!: () => void;
      const gate = new Promise<void>(resolve => {
        release = resolve;
      });
      const computed = provider.read(chart, readerId);
      requests.push({readerId, title: chart.title, computed, release});
      const result = await computed;
      await gate;
      return result;
    }
  };
}

test('a chart displays the fresh GPU sum after reverse settlement and only its own view can retire it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  const providers: ResidentChartProvider[] = [];
  const heldSources: ReturnType<typeof holdChartResults>[] = [];
  function makeProvider(id: string, values: (number | null)[]) {
    const dataset = session.importArrowDataset({
      id,
      table: new arrow.Table({
        value: arrow.vectorFromArray(values, new arrow.Float32()),
        group: arrow.makeVector(new Uint32Array([0, 1, 0]))
      })
    });
    const explorer = session.openExplorer(dataset.id, {
      dimensions: [{id: 'group', kind: 'category', column: 'group', capacity: 2}],
      maximumReadbackBytes: 4096,
      workingMemoryBudgetBytes: 1024 * 1024
    });
    const listeners = new Set<() => void>();
    const provider = new ResidentChartProvider({
      session,
      explorer,
      subscribe: listener => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      workingMemoryBudgetBytes: 1024 * 1024
    });
    providers.push(provider);
    return {
      provider,
      selectFirstGroup() {
        explorer.setCategories('group', [0]);
        listeners.forEach(listener => listener());
      }
    };
  }
  const primary = new ResidentPanelView();
  const secondary = new ResidentPanelView();
  primary.bindDevice(device);
  secondary.bindDevice(device);
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  const chart = (datasetId: string, title: string): NativeChartConfiguration => ({
    id: 'same-native-chart',
    title,
    dataId: datasetId,
    type: 'bigNumber',
    applyFilters: true,
    display: {},
    chartDisplay: {},
    axis: {field: {name: 'value', type: 'real'}, aggregation: 'sum'}
  });
  const readLabel = (title: string) =>
    container
      .querySelector(`[aria-label="Chart: ${title}"] [aria-label^="Chart value:"]`)
      ?.getAttribute('aria-label');
  const render = (
    original: ReturnType<typeof holdChartResults>,
    source: typeof original,
    datasetId: string,
    title = 'Secondary'
  ) =>
    root.render([
      createElement(
        ResidentPanelViewContext.Provider,
        {value: primary, key: 'primary'},
        createElement(ResidentChartCard, {
          chart: chart('original', 'Primary'),
          provider: original,
          datasets: {},
          readOnly: true,
          jsonEditor: null
        })
      ),
      createElement(
        ResidentPanelViewContext.Provider,
        {value: secondary, key: 'secondary'},
        createElement(ResidentChartCard, {
          chart: chart(datasetId, title),
          provider: source,
          datasets: {},
          readOnly: true,
          jsonEditor: null
        })
      )
    ]);

  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  try {
    const originalSource = makeProvider('original', [2, null, -1]);
    const nextSource = makeProvider('next', [11, -2, null]);
    const original = holdChartResults(originalSource.provider);
    const next = holdChartResults(nextSource.provider);
    heldSources.push(original, next);
    await act(async () => render(original, original, 'original'));
    expect(original.requests).toHaveLength(2);
    const primaryRequest = original.requests.find(request => request.title === 'Primary')!;
    const obsoleteSourceRequest = original.requests.find(request => request.title === 'Secondary')!;
    expect(primaryRequest.readerId).not.toBe(obsoleteSourceRequest.readerId);
    // CPU oracles skip the null, giving 2 - 1 = 1 and 11 - 2 = 9 exactly.
    expect(await primaryRequest.computed).toMatchObject({status: 'ready', result: {value: 1}});
    expect(await obsoleteSourceRequest.computed).toMatchObject({
      status: 'ready',
      result: {value: 1}
    });
    await act(async () => primaryRequest.release());
    expect(readLabel('Primary')).toBe('Chart value: 1');

    await act(async () => render(original, next, 'next'));
    expect(next.requests).toHaveLength(1);
    expect(readLabel('Secondary')).toBeUndefined();
    const [latest] = next.requests;
    const fresh = await nextSource.provider.read(chart('next', 'Fresh'));
    expect(fresh).toMatchObject({status: 'ready', result: {value: 9}});
    expect(await latest.computed).toEqual(fresh);
    await act(async () => latest.release());
    await act(async () => obsoleteSourceRequest.release());
    expect(readLabel('Secondary')).toBe('Chart value: 9');

    await act(async () => nextSource.selectFirstGroup());
    expect(next.requests).toHaveLength(2);
    expect(readLabel('Secondary')).toBeUndefined();
    const selected = next.requests[1];
    expect(await selected.computed).toMatchObject({status: 'ready', result: {value: 11}});
    await act(async () => selected.release());
    expect(readLabel('Secondary')).toBe('Chart value: 11');

    await act(async () => render(original, original, 'original', 'Closing secondary'));
    expect(original.requests).toHaveLength(3);
    const pendingAtClose = original.requests[2];
    expect(await pendingAtClose.computed).toMatchObject({status: 'ready', result: {value: 1}});
    const priorRetirements = original.removedReaders.length;
    await act(async () => secondary.dispose());
    await act(async () => pendingAtClose.release());
    expect(original.removedReaders.slice(priorRetirements)).toEqual([pendingAtClose.readerId]);
    expect(original.removedReaders).not.toContain(primaryRequest.readerId);
    expect(readLabel('Closing secondary')).toBeUndefined();
    expect(
      container.querySelector(
        '[aria-label="Chart: Closing secondary"] [data-resident-consumer-state="stale"]'
      )
    ).not.toBeNull();
    expect(readLabel('Primary')).toBe('Chart value: 1');
  } finally {
    await act(async () => root.unmount());
    for (const source of heldSources) for (const request of source.requests) request.release();
    container.remove();
    vi.unstubAllGlobals();
    const fence = device.createFence();
    try {
      await Promise.all(providers.map(provider => provider.destroy()));
    } finally {
      try {
        await session.destroy(fence.signaled);
      } finally {
        fence.destroy();
      }
    }
  }
});

test('retiring a filtered grouped chart does not hide or reread its sibling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 24 * 1024 * 1024});
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  const secondary = new ResidentPanelView();
  const primary = new ResidentPanelView();
  let binding: ResidentScopeBinding | undefined;
  let provider: ResidentChartProvider | undefined;
  let held: ReturnType<typeof holdChartResults> | undefined;
  let brush: ReturnType<typeof makeResidentChartTestMask> | undefined;
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  try {
    const dataset = session.importArrowDataset({
      id: 'filtered-groups',
      table: new arrow.Table({
        category: arrow.vectorFromArray(['Alpha', 'Alpha', 'Beta']),
        value: arrow.makeVector(new Float32Array([2, 100, 3])),
        included: arrow.makeVector(new Uint32Array([1, 0, 1]))
      })
    });
    const listeners = new Set<() => void>();
    binding = new ResidentScopeBinding({
      session,
      datasetId: dataset.id,
      fields: {},
      plots: {},
      onUpdate: () => listeners.forEach(listener => listener()),
      onUnsupported: reason => {
        throw new Error(reason);
      }
    });
    const explorer = session.openExplorer(dataset.id, {
      dimensions: [binding.externalDimension],
      maximumReadbackBytes: 4096,
      workingMemoryBudgetBytes: 1024 * 1024
    });
    binding.bind(explorer);
    brush = makeResidentChartTestMask('included', dataset.value.columns['included']);
    binding.setBrushMask(brush, {charts: true});
    provider = new ResidentChartProvider({
      session,
      explorer,
      selection: binding,
      workingMemoryBudgetBytes: 1024 * 1024,
      subscribe: listener => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      }
    });
    const chartSource = holdChartResults(provider);
    held = chartSource;
    const chart: NativeChartConfiguration = {
      id: 'shared-grouped-chart',
      type: 'barChart',
      title: 'Grouped',
      dataId: dataset.id,
      applyFilters: true,
      display: {},
      chartDisplay: {},
      xAxis: {field: {name: 'category', type: 'string'}, aggregation: 'uniqueBin'},
      yAxis: {field: {name: 'value', type: 'real'}, aggregation: 'sum'}
    };
    const renderCard = (title: string, view: ResidentPanelView) =>
      createElement(
        ResidentPanelViewContext.Provider,
        {key: title, value: view},
        createElement(ResidentChartCard, {
          chart: {...chart, title},
          provider: chartSource,
          datasets: {},
          readOnly: true,
          jsonEditor: null
        })
      );
    const revision = binding.currentRevision;
    await act(async () =>
      root.render([renderCard('Primary', primary), renderCard('Secondary', secondary)])
    );
    expect(chartSource.requests).toHaveLength(2);
    for (const request of chartSource.requests) {
      const result = await request.computed;
      expect(result?.status).toBe('ready');
      if (result?.status !== 'ready' || !('summaries' in result.result))
        throw new Error('Expected category results');
      const summaries = result.result.summaries;
      expect(summaries.map(({category, value}) => [category, value])).toEqual(
        expect.arrayContaining([
          ['Alpha', 2],
          ['Beta', 3]
        ])
      );
    }
    await act(async () => {
      for (const request of chartSource.requests) request.release();
    });
    const primaryLabel = () =>
      container.querySelector(
        '[aria-label="Chart: Primary"] [aria-label="Chart category summary"]'
      );
    const label = primaryLabel();
    expect(label).not.toBeNull();
    const secondaryRequest = chartSource.requests.find(request => request.title === 'Secondary')!;
    await act(async () => {
      secondary.dispose();
      // Await the actual provider retirement, including the named mask removal.
      await chartSource.remove(secondaryRequest.readerId);
    });
    expect(binding.currentRevision).toBe(revision);
    expect(primaryLabel()).toBe(label);
    expect(chartSource.requests).toHaveLength(2);
  } finally {
    await act(async () => root.unmount());
    for (const request of held?.requests ?? []) request.release();
    container.remove();
    vi.unstubAllGlobals();
    const fence = device.createFence();
    try {
      await provider?.destroy();
    } finally {
      try {
        await binding?.destroy(fence.signaled);
      } finally {
        try {
          await session.destroy(fence.signaled);
        } finally {
          brush?.destroy();
          fence.destroy();
        }
      }
    }
  }
});
