// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import {parseMapFeatures, type MapFeature} from '../src/map/features';
import {AttributeFilter, type AttributeQuery, type LabLaunch} from '../src/workspace';
import {
  createWorkspaceState,
  useMapWorkspace,
  type MapWorkspace
} from '../src/workspace/controller';
import {MapWorkspaceView} from '../src/workspace/index';
import {saveMapProject, type MapViewSettings} from '../src/workspace/project';
import type {LabSettings} from '../src/workspace/processing/lab';
import {saveLayers, type MapDataset} from '../src/workspace/session';

const sites = {
  name: 'Sites',
  features: parseMapFeatures(
    'lon,lat,name,value,t,year\n0,0,One,1,1,2025\n1,1,Two,2,2,2024\n-1,-1,Three,3,3,2025'
  )
};
const view: MapViewSettings = {
  camera: {longitude: 0, latitude: 0, zoom: 3},
  basemap: 'None',
  showLabels: false,
  showGrid: false,
  comparison: '',
  split: 0.5
};

function mountShell(
  dataset: MapDataset = sites,
  width = 1250,
  additionalLayers: MapDataset[] = []
) {
  const host = document.createElement('div');
  host.style.cssText = `width:${width}px;height:640px`;
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  let workspace: MapWorkspace;
  function Host({labRequest}: {labRequest?: LabLaunch}) {
    workspace = useMapWorkspace([dataset, ...additionalLayers]);
    return createElement(MapWorkspaceView, {workspace, renderer: 'canvas', labRequest});
  }
  function render(labRequest?: LabLaunch) {
    flushSync(() => root.render(createElement(Host, {labRequest})));
  }
  render();
  return {host, workspace: () => workspace, render};
}

function button(name: string) {
  return page.getByRole('button', {name, exact: true});
}

function findButton(container: ParentNode, name: string) {
  return [...container.querySelectorAll<HTMLButtonElement>('button')].find(
    button => button.textContent?.trim() === name
  )!;
}

function press(element: Element, key: string) {
  flushSync(() =>
    element.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true, cancelable: true}))
  );
}

function openFile(host: HTMLElement, file: File) {
  const input = host.querySelector<HTMLInputElement>('input[type=file]')!;
  Object.defineProperty(input, 'files', {value: [file], configurable: true});
  flushSync(() => input.dispatchEvent(new Event('change', {bubbles: true})));
  Reflect.deleteProperty(input, 'files');
}

test('a host project restore, undo and redo revoke consent and clear the assistant draft', async () => {
  const {workspace} = mountShell();
  const replacement = createWorkspaceState([{...sites, name: 'Replacement'}]).present;
  await button('Analysis chat').click();
  const draft = page.getByLabelText('Message analysis assistant');
  const consent = page.getByRole('checkbox', {name: 'Allow row reads'});
  async function openSettings() {
    const settings = page.getByText('Data access & settings', {exact: true});
    const expanded = await settings.element();
    if (!(expanded.parentElement as HTMLDetailsElement).open) await settings.click();
  }
  async function grant(text: string) {
    await draft.fill(text);
    await openSettings();
    await consent.click();
    await expect.element(consent).toBeChecked();
  }
  async function expectReset() {
    await expect.element(draft).toHaveValue('');
    await openSettings();
    await expect.element(consent).not.toBeChecked();
  }
  await grant('Question about the initial project');
  flushSync(() => workspace().restoreProject(saveMapProject(replacement, view)));
  await expectReset();

  await grant('Question about the replacement');
  await button('Undo layer change').click();
  expect(workspace().current?.name).toBe('Sites');
  await expectReset();

  await grant('Another initial project question');
  await button('Redo layer change').click();
  expect(workspace().current?.name).toBe('Replacement');
  await expectReset();
});

test('substituting a controller with the same generation and layer ID revokes assistant access', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:640px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const privateSites = {...sites, name: 'Private sites'};
  function Host({showPrivate}: {showPrivate: boolean}) {
    const publicWorkspace = useMapWorkspace([sites]);
    const privateWorkspace = useMapWorkspace([privateSites]);
    const workspace = showPrivate ? privateWorkspace : publicWorkspace;
    expect(workspace.projectGeneration).toBe(0);
    expect(workspace.active).toBe('1');
    return createElement(MapWorkspaceView, {workspace, renderer: 'canvas'});
  }
  const show = (showPrivate: boolean) =>
    flushSync(() => root.render(createElement(Host, {showPrivate})));
  show(false);

  const draft = page.getByLabelText('Message analysis assistant');
  const rowAccess = page.getByRole('checkbox', {name: 'Allow row reads'});
  const webMcp = page.getByRole('checkbox', {name: 'Enable WebMCP'});
  const openSettings = () => page.getByText('Data access & settings', {exact: true}).click();
  await button('Analysis chat').click();
  await draft.fill('Draft from the public workspace');
  await openSettings();
  await rowAccess.click();
  await webMcp.click();
  await expect.element(rowAccess).toBeChecked();
  await expect.element(webMcp).toBeChecked();

  show(true);
  await expect.element(draft).not.toBeInTheDocument();
  await button('Analysis chat').click();
  await expect.element(draft).toHaveValue('');
  await openSettings();
  await expect.element(rowAccess).not.toBeChecked();
  await expect.element(webMcp).not.toBeChecked();
});

test('repeated host and toolbar launches reapply their tab and a project change remounts its builder', async () => {
  const {render, workspace} = mountShell();
  const sections = page.getByRole('navigation', {name: 'Analysis sections'});
  const section = (name: string) => sections.getByRole('button', {name, exact: true});
  render({tab: 'Discover'});
  await expect.element(section('Discover')).toHaveAttribute('aria-pressed', 'true');
  await section('History').click();
  render({tab: 'Discover'});
  await expect.element(section('Discover')).toHaveAttribute('aria-pressed', 'true');

  const builder = page.getByLabelText('Workflow name');
  await page
    .getByRole('group', {name: 'Workspace tools'})
    .getByRole('button', {name: 'Model builder', exact: true})
    .click();
  await expect.element(builder).toBeInTheDocument();
  await section('History').click();
  await page
    .getByRole('group', {name: 'Workspace tools'})
    .getByRole('button', {name: 'Model builder', exact: true})
    .click();
  await expect.element(builder).toBeInTheDocument();

  const original = await builder.element();
  await builder.fill('Unsubmitted builder name');
  const replacement = createWorkspaceState([{...sites, name: 'Replacement'}]).present;
  flushSync(() => workspace().restoreProject(saveMapProject(replacement, view)));
  await expect.element(builder).toBeInTheDocument();
  expect(await builder.element()).not.toBe(original);
  await expect.element(builder).not.toHaveValue('Unsubmitted builder name');
});

test('project transitions sanitize a prepared launch once, including after undo and redo', async () => {
  const {render, workspace} = mountShell(sites, 1250, [{...sites, name: 'Prepared source'}]);
  const preparedSource = workspace().layers[1].id;
  const launch: LabSettings = {
    toolId: 'buffer',
    browserLayerId: preparedSource,
    values: {meters: 432}
  };
  const sections = page.getByRole('navigation', {name: 'Analysis sections'});
  const section = (name: string) => sections.getByRole('button', {name, exact: true});
  const distance = page.getByLabelText('Distance (m)');
  const input = page.getByLabelText('Input layer');
  render(launch);
  await expect.element(distance).toHaveValue(432);
  await expect.element(input).toHaveValue(preparedSource);

  const replacement = createWorkspaceState([{...sites, name: 'Replacement'}]).present;
  flushSync(() => workspace().restoreProject(saveMapProject(replacement, view)));
  await expect.element(distance).toHaveValue(1000);
  await section('History').click();
  render(launch);
  await expect.element(section('History')).toHaveAttribute('aria-pressed', 'true');

  flushSync(() => workspace().undo());
  await expect.element(distance).toHaveValue(1000);
  await expect.element(input).toHaveValue(workspace().active);
  flushSync(() => workspace().redo());
  await expect.element(distance).toHaveValue(1000);
  await expect.element(input).toHaveValue(workspace().active);
});

test('the table sorts signed decimal and exponential CSV values with missing values last', async () => {
  const {host} = mountShell({
    name: 'Readings',
    features: parseMapFeatures(
      'lon,lat,name,reading\n0,0,Negative two,-2\n0,0,Decimal two,1.2\n0,0,Missing,\n0,0,Exponent,2e1\n0,0,Negative ten,-10\n0,0,Decimal twelve,1.12\n0,0,Tie,1.12'
    )
  });
  await button('Table').click();
  const table = host.querySelector('.gis-table')!;
  const order = () => [...table.querySelectorAll('tbody th')].map(cell => cell.textContent);
  const reading = findButton(table, 'reading');
  expect(reading).toBeDefined();
  flushSync(() => reading.click());
  expect(reading.parentElement?.getAttribute('aria-sort')).toBe('ascending');
  expect(order()).toEqual([
    'Negative ten',
    'Negative two',
    'Decimal twelve',
    'Tie',
    'Decimal two',
    'Exponent',
    'Missing'
  ]);
  flushSync(() => reading.click());
  expect(reading.parentElement?.getAttribute('aria-sort')).toBe('descending');
  expect(order()).toEqual([
    'Exponent',
    'Decimal two',
    'Decimal twelve',
    'Tie',
    'Negative two',
    'Negative ten',
    'Missing'
  ]);
});

test('a mixed table column keeps textual values sortable in both directions', async () => {
  const {host} = mountShell({
    name: 'Mixed readings',
    features: parseMapFeatures(
      'lon,lat,name,reading\n0,0,Zulu,Z\n0,0,Bravo,B\n0,0,Missing,\n0,0,Alpha,A\n0,0,Numeric,2\n0,0,Charlie,C'
    )
  });
  await button('Table').click();
  const table = host.querySelector('.gis-table')!;
  const reading = findButton(table, 'reading');
  const order = () => [...table.querySelectorAll('tbody th')].map(cell => cell.textContent);
  flushSync(() => reading.click());
  expect(order()).toEqual(['Numeric', 'Alpha', 'Bravo', 'Charlie', 'Zulu', 'Missing']);
  flushSync(() => reading.click());
  expect(order()).toEqual(['Zulu', 'Charlie', 'Bravo', 'Alpha', 'Numeric', 'Missing']);
});

test('Quick Find offers only named numeric fields for styling', async () => {
  const {host} = mountShell({
    name: 'Unnamed field',
    style: {field: 'a'},
    features: [
      {
        type: 'Feature',
        properties: {a: 1, '': 2, b: 3},
        geometry: {type: 'Point', coordinates: [0, 0]}
      }
    ]
  });
  await button('Quick find').click();
  await page.getByRole('combobox', {name: 'Search the map workspace'}).fill('color by');
  const choices = [...host.querySelectorAll('[role="listbox"] [role="option"] span')];
  expect(choices.map(choice => choice.textContent)).toEqual(['a', 'b']);
});

test('a chart clears its active range and keeps focus in the compact inspector', async () => {
  const {host, workspace} = mountShell(sites, 850);
  await vi.waitFor(() => expect(host.querySelector('.gis-right')).toBeNull());
  await button('Analysis inspector').click();
  flushSync(() => workspace().updateFilters({range: [1, 2]}));
  const bin = host.querySelector<SVGRectElement>('.luma-linked-inspector rect[role=button]')!;
  bin.focus();
  press(bin, 'Escape');
  expect(workspace().filters.range).toBeNull();
  expect(host.querySelector('.gis-right')).toBeTruthy();
  expect(document.activeElement).toBe(bin);
  press(bin, 'Escape');
  expect(host.querySelector('.gis-right')).toBeNull();
});

test('a restored numeric time field stays selected and playback brushes its original row IDs', async () => {
  const {host, workspace} = mountShell();
  const snapshot = createWorkspaceState([sites]).present;
  const text = saveMapProject(
    {...snapshot, filters: {...snapshot.filters, timeField: 't', time: [1, 1]}},
    view
  );
  openFile(host, new File([text], 'saved.lumaproject'));
  await vi.waitFor(() => expect(workspace().rows).toEqual([0]));
  await button('Timeline').click();
  await expect.element(page.getByLabelText('Timeline field')).toHaveValue('t');
  await button('Play').click();
  await vi.waitFor(() => expect(workspace().filters.time).toEqual([2, 2]));
  expect(workspace().filters.timeField).toBe('t');
  expect(workspace().rows).toEqual([1]);
  await button('Pause').click();
});

test.each([
  'lumamap',
  'lumaproject'
])('a delayed %s open preserves a newer workspace edit', async extension => {
  const {host, workspace} = mountShell();
  const id = workspace().active;
  let resolveFile!: (text: string) => void;
  const file = new File([''], `delayed.${extension}`);
  Object.defineProperty(file, 'text', {
    value: () =>
      new Promise<string>(resolve => {
        resolveFile = resolve;
      })
  });
  openFile(host, file);
  flushSync(() => workspace().renameLayer(id, 'Edited during open'));
  const snapshot = createWorkspaceState([sites]).present;
  resolveFile(
    extension === 'lumamap' ? saveLayers(snapshot.layers) : saveMapProject(snapshot, view)
  );
  await expect.element(page.getByRole('alert')).toMatchTextContent('changed while opening');
  expect(workspace().active).toBe(id);
  expect(workspace().current?.name).toBe('Edited during open');
});

test('an oversized project is refused before the shell starts reading it', async () => {
  const {host, workspace} = mountShell();
  const file = new File([''], 'oversized.lumaproject');
  const read = vi.fn(async () => '');
  const current = workspace().current;
  Object.defineProperties(file, {
    size: {value: 64 * 1024 * 1024 + 1},
    text: {value: read}
  });
  openFile(host, file);
  await expect.element(page.getByRole('alert')).toMatchTextContent('64 MiB');
  expect(read).not.toHaveBeenCalled();
  expect(workspace().current).toBe(current);
});

test('a remounted linked histogram keeps rows outside its range and applies the other filters', async () => {
  const {host, workspace} = mountShell();
  const inspector = () => host.querySelector('.luma-linked-inspector')!;
  const bins = () =>
    [...inspector().querySelectorAll('rect[role=button]')].map(bin =>
      bin.getAttribute('aria-label')
    );
  const before = bins();
  flushSync(() => workspace().updateFilters({range: [1, 1]}));
  expect(bins()).toEqual(before);
  flushSync(() =>
    workspace().updateFilters({timeField: 't', time: [1, 2], spatial: new Set([0, 1])})
  );
  const filtered = bins();
  expect(filtered).not.toEqual(before);
  await button('Close inspector').click();
  await button('Analysis inspector').click();
  expect(bins()).toEqual(filtered);
  expect(filtered.filter(label => label?.endsWith('1 value'))).toHaveLength(2);
});

test('structured rule labels are safe and presence rules omit unexpected operands', () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const query = {
    match: 'all',
    rules: [
      {field: 'name', operator: 'missing', value: {toString: null}},
      {field: 'name', operator: 'present', value: 'unexpected'},
      {field: 'name', operator: 'equals', value: {toString: null, nested: {constructor: false}}}
    ]
  } as unknown as AttributeQuery;
  const layer = createWorkspaceState([sites]).present.layers[0];
  flushSync(() => root.render(createElement(AttributeFilter, {layer, query, onChange: vi.fn()})));
  expect(host.querySelector('[aria-label^="Remove rule 1"]')?.getAttribute('aria-label')).toBe(
    'Remove rule 1: name is missing'
  );
  expect(host.querySelector('[aria-label^="Remove rule 2"]')?.getAttribute('aria-label')).toBe(
    'Remove rule 2: name is present'
  );
  expect(host.querySelector('[aria-label^="Remove rule 3"]')?.getAttribute('aria-label')).toContain(
    '{"toString":null,"nested":{"constructor":false}}'
  );
});

test('a mixed styled column formats tooltips and filtering retires map and linked hover', async () => {
  const features: MapFeature[] = sites.features.map((feature, row) => ({
    ...feature,
    properties: {
      ...feature.properties,
      value: row === 0 ? {toString: null, nested: {valueOf: null}} : feature.properties.value
    }
  }));
  const {host, workspace} = mountShell({...sites, features, style: {field: 'value'}});
  await button('Table').click();
  const canvas = host.querySelector<HTMLCanvasElement>('canvas[aria-label="Interactive map"]')!;
  const marks = canvas.nextElementSibling as HTMLCanvasElement;
  const center = () => [Math.floor(marks.width / 2), Math.floor(marks.height / 2)] as const;
  const markAlpha = () => marks.getContext('2d')!.getImageData(...center(), 1, 1).data[3];
  const bounds = canvas.getBoundingClientRect();
  const row = host.querySelector('.gis-table tbody tr')!;
  flushSync(() => row.dispatchEvent(new MouseEvent('mouseover', {bubbles: true})));
  await vi.waitFor(() => expect(markAlpha()).toBeGreaterThan(0));
  flushSync(() =>
    canvas.dispatchEvent(
      new PointerEvent('pointermove', {
        bubbles: true,
        pointerType: 'mouse',
        clientX: bounds.left + bounds.width / 2,
        clientY: bounds.top + bounds.height / 2
      })
    )
  );
  await vi.waitFor(() =>
    expect(host.querySelector('.gis-tooltip')?.textContent).toContain(
      '{"toString":null,"nested":{"valueOf":null}}'
    )
  );
  flushSync(() => workspace().updateFilters({timeField: 't', time: [2, 2]}));
  expect(host.querySelector('.gis-tooltip')).toBeNull();
  expect(markAlpha()).toBe(0);
  flushSync(() => workspace().clearFilters());
  expect(markAlpha()).toBe(0);
});
