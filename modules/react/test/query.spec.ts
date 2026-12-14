// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createLayer, type MapDataset} from '../src/workspace/session';
import {QueryStudio} from '../src/workspace/processing/query';
import {parseQueries, QUERY_LENGTH_LIMIT} from '../src/workspace/processing/query-schema';

test('SQL studio keeps filtered source geometry through a worker run directly to the map', async () => {
  const host = document.createElement('div');
  host.className = 'gis-shell';
  host.style.cssText = 'width:1120px;height:640px;display:flex';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const layer = createLayer(
    {
      name: 'Readings',
      features: parseMapFeatures(
        'lon,lat,zone,temperature\n0,0,North,10\n1,0,East,20\n2,0,North,14\n3,0,East,9000'
      )
    },
    'sites'
  );
  const published: MapDataset[] = [];
  const input = {layer, rows: [0, 1, 2], kind: layer.kind, layers: [layer]};
  flushSync(() =>
    root.render(
      createElement(
        StrictMode,
        null,
        createElement(QueryStudio, {
          input,
          onPublish: dataset => published.push(dataset)
        })
      )
    )
  );
  const click = (label: string) => {
    const button = Array.from(host.querySelectorAll('button')).find(element =>
      element.textContent?.trim().startsWith(label)
    );
    expect(button, label).toBeDefined();
    flushSync(() => button!.click());
  };
  const query = host.querySelector<HTMLTextAreaElement>('textarea')!;
  click('Group summary');
  expect(query.value).toContain('GROUP BY "zone"');
  click('Run query');
  click('Cancel');
  expect(host.querySelector('[role=status]')?.textContent).toMatch(/cancel/);
  click('Run query');
  await vi.waitFor(() => expect(published).toHaveLength(1), {
    timeout: 12000
  });
  expect(host.querySelector('[role=alert]')?.textContent).toBeUndefined();
  expect(host.querySelector('.result-preview')).toBeNull();
  expect(published[0].features).toHaveLength(3);
  expect(published[0].summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(published[0].table).toEqual([
    {zone: 'North', records: 2, average: 12},
    {zone: 'East', records: 1, average: 20}
  ]);
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!.call(
    query,
    'DELETE FROM active'
  );
  flushSync(() => query.dispatchEvent(new Event('input', {bubbles: true})));
  expect(host.querySelector('.result-preview')).toBeNull();
  click('Run query');
  await vi.waitFor(
    () => expect(host.querySelector('[role=alert]')?.textContent).toContain('SELECT'),
    {timeout: 8000}
  );
  expect(published).toHaveLength(1);
}, 25000);

test('SQL studio bounds generated queries and repairs saved SQL only on explicit replacement', () => {
  const storageKey = 'luma.map.queries.v1';
  const previous = localStorage.getItem(storageKey);
  const valid = {name: 'All sites', query: 'SELECT * FROM active'};
  const damaged = JSON.stringify([
    {name: 'Oversized', query: 'x'.repeat(QUERY_LENGTH_LIMIT + 1)},
    valid
  ]);
  localStorage.setItem(storageKey, damaged);
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    if (previous === null) localStorage.removeItem(storageKey);
    else localStorage.setItem(storageKey, previous);
  });
  const layer = createLayer(
    {name: 'Sites', features: parseMapFeatures('lon,lat,label\n0,0,North\n1,0,South')},
    'sites'
  );
  const input = {layer, rows: [0, 1], kind: layer.kind, layers: [layer]};
  const mount = (key: string) =>
    flushSync(() => root.render(createElement(QueryStudio, {key, input, onPublish: () => {}})));
  mount('initial');

  function getButton(label: string) {
    const button = Array.from(host.querySelectorAll('button')).find(
      element => element.textContent?.trim() === label
    );
    expect(button, label).toBeDefined();
    return button!;
  }

  function setInput(label: string, value: string) {
    const inputElement = host.querySelector<HTMLInputElement>(`input[aria-label="${label}"]`)!;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(
      inputElement,
      value
    );
    flushSync(() => inputElement.dispatchEvent(new Event('input', {bubbles: true})));
  }

  const saved = host.querySelector<HTMLSelectElement>('select[aria-label="Open a saved query"]')!;
  expect(Array.from(saved.options, option => option.text)).toEqual([
    'Saved queries (1)',
    valid.name
  ]);
  saved.value = '0';
  flushSync(() => saved.dispatchEvent(new Event('change', {bubbles: true})));
  const editor = host.querySelector<HTMLTextAreaElement>('textarea')!;
  expect(editor.value).toBe(valid.query);
  expect(host.querySelector('[role=alert]')?.textContent).toContain('unreadable');
  expect(getButton('Update').disabled).toBe(true);
  expect(getButton('Remove').disabled).toBe(true);
  expect(localStorage.getItem(storageKey)).toBe(damaged);

  flushSync(() => getButton('Replace saved library').click());
  expect(parseQueries(localStorage.getItem(storageKey)!)).toEqual([valid]);
  expect(host.querySelector('[role=alert]')).toBeNull();

  setInput('Query value', "'".repeat(QUERY_LENGTH_LIMIT / 2));
  flushSync(() => getButton('Set query').click());
  expect(editor.value).toBe(valid.query);
  expect(host.querySelector('[role=alert]')?.textContent).toContain('16,384');
  expect(parseQueries(localStorage.getItem(storageKey)!)).toEqual([valid]);

  setInput('Query value', 'North');
  flushSync(() => getButton('Set query').click());
  expect(editor.value).toContain('WHERE "label" = \'North\'');
  const filtered = {name: 'North sites', query: editor.value};
  setInput('Query name', filtered.name);
  flushSync(() => getButton('Save').click());
  expect(parseQueries(localStorage.getItem(storageKey)!)).toEqual([filtered, valid]);
  mount('reopen');
  expect(
    Array.from(host.querySelectorAll('select[aria-label="Open a saved query"] option'), option =>
      option.textContent?.trim()
    )
  ).toEqual(['Saved queries (2)', filtered.name, valid.name]);
});

test('SQL studio diagnoses old saved filters and keeps their text until Update', () => {
  const storageKey = 'luma.map.queries.v1';
  const previous = localStorage.getItem(storageKey);
  const boolean = {name: 'Flagged sites', query: 'SELECT *\nFROM active\nWHERE "flag" = \'true\''};
  const number = {name: 'Reading of two', query: 'SELECT *\nFROM active\nWHERE "reading" = \'2\''};
  const stored = JSON.stringify([boolean, number]);
  localStorage.setItem(storageKey, stored);
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    if (previous === null) localStorage.removeItem(storageKey);
    else localStorage.setItem(storageKey, previous);
  });
  const features = parseMapFeatures('lon,lat,reading\n0,0,2\n1,0,10\n2,0,NaN').map(
    (feature, index) => ({...feature, properties: {...feature.properties, flag: index === 0}})
  );
  const layer = createLayer({name: 'Sites', features}, 'sites');
  const input = {layer, rows: [0, 1, 2], kind: layer.kind, layers: [layer]};
  flushSync(() => root.render(createElement(QueryStudio, {input, onPublish: () => {}})));

  function select(label: string, value: string) {
    const element = host.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`)!;
    element.value = value;
    flushSync(() => element.dispatchEvent(new Event('change', {bubbles: true})));
  }

  function getButton(label: string) {
    const button = Array.from(host.querySelectorAll('button')).find(
      element => element.textContent?.trim() === label
    );
    expect(button, label).toBeDefined();
    return button!;
  }

  const editor = host.querySelector<HTMLTextAreaElement>('textarea')!;
  select('Open a saved query', '1');
  expect(editor.value).toBe(number.query);
  expect(host.querySelector('[role=alert]')?.textContent).toContain(
    '"reading" is a Number field. Use a number without quotes'
  );
  select('Open a saved query', '0');
  expect(editor.value).toBe(boolean.query);
  expect(host.querySelector('[role=alert]')?.textContent).toContain(
    '"flag" is a Boolean field. Use TRUE or FALSE without quotes'
  );
  expect(getButton('Run query').disabled).toBe(true);
  expect(localStorage.getItem(storageKey)).toBe(stored);

  select('Query field', 'flag');
  const filterValue = host.querySelector<HTMLInputElement>('input[aria-label="Query value"]')!;
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(
    filterValue,
    'true'
  );
  flushSync(() => filterValue.dispatchEvent(new Event('input', {bubbles: true})));
  flushSync(() => getButton('Set query').click());
  expect(editor.value).toContain('WHERE "flag" = TRUE');
  expect(host.querySelector('[role=alert]')).toBeNull();
  expect(getButton('Run query').disabled).toBe(false);
  expect(localStorage.getItem(storageKey)).toBe(stored);

  flushSync(() => getButton('Update').click());
  expect(parseQueries(localStorage.getItem(storageKey)!)).toEqual([
    {...boolean, query: editor.value},
    number
  ]);
});

test('SQL studio runs a mixed Float32 filter generated by Build a filter', async () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const boundary = Math.fround(0.7);
  const features = parseMapFeatures(
    `lon,lat,reading\n0,0,0.7\n1,0,${boundary}\n2,0,${boundary}\n3,0,${boundary}`
  );
  const layer = createLayer(
    {
      name: 'Mixed raster band',
      features,
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 4,
            height: 1,
            firstCenter: [0, 0],
            spacing: [1, 1],
            float32Cells: {reading: [1, 3]}
          })
        }
      ]
    },
    'grid'
  );
  const published: MapDataset[] = [];
  const input = {layer, rows: [3, 2, 1, 0], kind: layer.kind, layers: [layer]};
  flushSync(() =>
    root.render(
      createElement(QueryStudio, {
        input,
        onPublish: dataset => published.push(dataset)
      })
    )
  );

  const operator = host.querySelector<HTMLSelectElement>('select[aria-label="Query operator"]')!;
  operator.value = '>=';
  flushSync(() => operator.dispatchEvent(new Event('change', {bubbles: true})));
  const value = host.querySelector<HTMLInputElement>('input[aria-label="Query value"]')!;
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(value, '0.7');
  flushSync(() => value.dispatchEvent(new Event('input', {bubbles: true})));
  function click(label: string) {
    const button = Array.from(host.querySelectorAll('button')).find(
      element => element.textContent?.trim() === label
    );
    expect(button, label).toBeDefined();
    flushSync(() => button!.click());
  }

  click('Set query');
  expect(host.querySelector<HTMLTextAreaElement>('textarea')!.value).toContain(
    '"reading" >= FIELD_THRESHOLD(_row, \'reading\', 0.7)'
  );
  click('Run query');
  await vi.waitFor(() => expect(published).toHaveLength(1), {timeout: 12000});
  expect(published[0].features).toEqual([features[3], features[2], features[1], features[0]]);
}, 25000);
