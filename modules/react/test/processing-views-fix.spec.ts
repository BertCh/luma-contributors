// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {ToolBrowser} from '../src/workspace/processing/browser';
import {processingTools} from '../src/workspace/processing/registry';
import {ResultDetails} from '../src/workspace/processing/result-details';
import {ResultPreview} from '../src/workspace/processing/result-preview';
import {createLayer, type MapDataset} from '../src/workspace/session';

function mount() {
  const host = document.body.appendChild(document.createElement('div'));
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  return {host, root};
}

const dataset: MapDataset = {
  name: 'Measurements',
  features: [
    {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [1, 2]},
      properties: {'=column': '@SUM(A1)', amount: -2}
    }
  ]
};

test('report pagination resets when the same details view receives a replacement dataset', () => {
  const {host, root} = mount();
  const long = {...dataset, table: Array.from({length: 60}, (_, row) => ({reading: row + 1}))};
  const short: MapDataset = {...dataset, table: [{reading: 101}, {reading: 102, period: 'May'}]};
  function render(report: MapDataset) {
    const layer = createLayer(report, 'report');
    flushSync(() => root.render(createElement(ResultDetails, {dataset: report, layer})));
  }
  const next = () => host.querySelector<HTMLButtonElement>('[aria-label="Next analysis rows"]')!;
  const table = () => host.querySelector('[aria-label="Analysis table"]')!;

  render(long);
  flushSync(() => next().click());
  flushSync(() => next().click());
  render(long);
  expect(table().querySelector('tbody tr')?.textContent).toBe('51');

  render(short);
  expect(host.querySelector('.result-line')?.textContent).toContain('1 / 1');
  expect(table().querySelector('thead')?.textContent).toContain('period');
  expect(table().querySelector('tbody tr')?.textContent).toBe('101—');
  expect(table().querySelector('tbody')?.textContent).toContain('May');
  expect(next().disabled).toBe(true);

  render(long);
  expect(table().querySelector('tbody tr')?.textContent).toBe('1');
});

test('the summary JSON download includes analysis measures and omits raster metadata', async () => {
  const {host, root} = mount();
  const createObjectURL = vi.spyOn(URL, 'createObjectURL');
  const clickDownload = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  onTestFinished(() => {
    createObjectURL.mockRestore();
    clickDownload.mockRestore();
  });
  const summary = [
    {label: 'Engine', value: 'WebGPU'},
    {label: 'Zones', value: 3}
  ];
  const report = {
    ...dataset,
    summary: [
      {label: 'grid', value: '{"width":1,"height":1}'},
      {label: 'float32Fields', value: '["amount"]'},
      {label: 'float32Rows', value: '{"amount":[0]}'},
      ...summary
    ]
  };
  const layer = createLayer(report, 'report');
  flushSync(() => root.render(createElement(ResultDetails, {dataset: report, layer})));
  const button = host.querySelector<HTMLButtonElement>('button')!;
  expect(button.textContent?.trim()).toBe('Download summary JSON');
  flushSync(() => button.click());
  expect(clickDownload.mock.contexts[0]).toHaveProperty('download', 'Measurements.summary.json');
  const blob = createObjectURL.mock.calls
    .map(([object]) => object)
    .filter(object => object instanceof Blob)
    .find(object => object.type === 'application/json');
  expect(blob).toBeInstanceOf(Blob);
  expect(JSON.parse(await blob!.text()).summary).toEqual(summary);
});

test('the result download uses spreadsheet-safe headers and cells and preserves numbers', async () => {
  const {host, root} = mount();
  const createObjectURL = vi.spyOn(URL, 'createObjectURL');
  const download = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  onTestFinished(() => {
    createObjectURL.mockRestore();
    download.mockRestore();
  });
  flushSync(() => root.render(createElement(ResultPreview, {dataset, onPublish() {}})));
  const button = Array.from(host.querySelectorAll('button')).find(
    item => item.textContent?.trim() === 'Spreadsheet-safe CSV'
  );
  expect(button).toBeDefined();
  flushSync(() => button!.click());
  expect(download.mock.contexts[0]).toHaveProperty('download', 'Measurements.csv');
  const blob = createObjectURL.mock.calls
    .map(([object]) => object)
    .filter(object => object instanceof Blob)
    .find(object => object.type === 'text/csv;charset=utf-8');
  expect(blob).toBeInstanceOf(Blob);
  expect((await blob!.text()).trimEnd().split(/\r?\n/)).toEqual([
    "lon,lat,'=column,amount",
    "1,2,'@SUM(A1),-2"
  ]);
});

test('the tool browser shows both engines and lists the tool under either engine filter', () => {
  const {host, root} = mount();
  flushSync(() =>
    root.render(createElement(ToolBrowser, {pinned: [], onSelect() {}, onDiscover() {}}))
  );
  const filter = host.querySelector<HTMLSelectElement>('[aria-label="Execution engine"]')!;
  const tool = () => host.querySelector('[data-tool="filter"]');
  expect(tool()?.textContent).toContain('WebGPU / CPU');
  expect(tool()?.textContent).toContain('Add a layer to begin.');
  for (const engine of ['CPU', 'WebGPU'] as const) {
    flushSync(() => {
      filter.value = engine;
      filter.dispatchEvent(new Event('change', {bubbles: true}));
    });
    expect(tool()?.textContent).toContain('WebGPU / CPU');
    const visibleTools = Array.from(host.querySelectorAll('[data-tool]'), item =>
      item.getAttribute('data-tool')
    );
    const expectedTools = processingTools
      .filter(item => (item.engines ? item.engines[engine] : item.engine === engine))
      .map(item => item.id);
    expect(visibleTools.sort()).toEqual(expectedTools.sort());
  }
});
