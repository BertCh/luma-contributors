// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {expect, test, onTestFinished, vi} from 'vitest';
import {parseMapFeatures} from '../src/map';
import {useMapWorkspace, MapWorkspaceView, type MapWorkspace} from '../src/workspace';

const RENDERERS = ['canvas', 'deck'] as const;

test.each(
  RENDERERS
)('%s: a host shares selection, layer history and rules in a resizable panel', async renderer => {
  const host = document.createElement('div');
  host.style.cssText = 'width:1200px;height:550px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const sites = {
    name: 'Samples',
    features: parseMapFeatures('lon,lat,name,value\n0,0,Delta,1\n1,1,Bay,2\n2,2,Lake,3')
  };
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([sites]);
    return createElement(MapWorkspaceView, {workspace, renderer});
  }
  flushSync(() => root.render(createElement(StrictMode, null, createElement(Host))));
  const find = (selector: string) => host.querySelector<HTMLElement>(selector)!;
  expect(find('.gis-shell').clientHeight).toBe(550);
  await vi.waitFor(
    () =>
      expect(find('.gis-viewport')?.dataset['renderer']).toBe(
        renderer === 'deck' ? 'webgpu' : 'canvas'
      ),
    {timeout: 10000}
  );
  const change = (selector: string, value: string) => {
    const control = find(selector);
    const prototype =
      control instanceof HTMLInputElement
        ? HTMLInputElement.prototype
        : HTMLSelectElement.prototype;
    Object.getOwnPropertyDescriptor(prototype, 'value')!.set!.call(control, value);
    flushSync(() =>
      control.dispatchEvent(
        new Event(control instanceof HTMLInputElement ? 'input' : 'change', {bubbles: true})
      )
    );
  };
  find('.gis-attributes summary').click();
  change('[aria-label="Filter condition"]', 'atLeast');
  change('[aria-label="Filter value"]', '2');
  flushSync(() => find('.gis-attributes button[type="submit"]').click());
  expect(workspace!.rows).toEqual([1, 2]);
  flushSync(() => workspace.selectRow(2));
  expect(find('.gis-properties').textContent).toContain('Lake');
  flushSync(() => find('.gis-switch button:last-child').click());
  change('.gis-analysis [aria-label="Operation"]', 'standardize');
  const run = host.querySelector<HTMLButtonElement>('.gis-analysis .gis-primary')!;
  expect(run.disabled).toBe(false);
  flushSync(() => run.click());
  // Canvas has no preinitialized map device. The first analysis can load the
  // tool registry, open WebGPU, and compile its pipeline before publishing.
  await vi.waitFor(
    () => {
      const error = host.querySelector('.gis-viewport [role="alert"]');
      expect(
        workspace.layers,
        error?.textContent ?? 'Standardize did not publish a layer'
      ).toHaveLength(2);
    },
    {timeout: 10000}
  );
  expect(workspace!.current?.count).toBe(2);
  expect(workspace!.current?.style.field).toBe('Z-score · value');
  flushSync(() => workspace.undo());
  expect(workspace!.rows).toEqual([1, 2]);
  expect(workspace!.selected).toBe(2);
  flushSync(() => workspace.clearFilters());
  expect(workspace!.rows).toHaveLength(3);
  host.style.width = '420px';
  await vi.waitFor(() => expect(host.querySelector('.gis-right')).toBeNull());
  flushSync(() => find('[aria-label="Analysis inspector"]').click());
  expect(getComputedStyle(find('.gis-right')).position).toBe('absolute');
}, 25000);

test.each(
  RENDERERS
)('%s: analysis follows filters and layers without changing the calculation', async renderer => {
  const host = document.createElement('div');
  host.style.cssText = 'width:1200px;height:680px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const sites = {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,name,value,other\n0,0,Delta,1,2\n1,1,Bay,2,3\n2,2,Lake,,4')
  };
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([sites]);
    return createElement(MapWorkspaceView, {workspace, renderer});
  }
  flushSync(() => root.render(createElement(Host)));
  await vi.waitFor(
    () =>
      expect(host.querySelector<HTMLElement>('.gis-viewport')?.dataset['renderer']).toBe(
        renderer === 'deck' ? 'webgpu' : 'canvas'
      ),
    {timeout: 10000}
  );
  const click = (selector: string) =>
    flushSync(() => host.querySelector<HTMLElement>(selector)!.click());
  const operation = () => host.querySelector<HTMLSelectElement>('[aria-label="Operation"]')!;
  const run = () => host.querySelector<HTMLButtonElement>('.gis-analysis .gis-primary')!;
  const choose = (value: string) => {
    operation().value = value;
    flushSync(() => operation().dispatchEvent(new Event('change', {bubbles: true})));
  };
  click('.gis-switch button:last-child');
  expect(operation().value).toBe('grid');
  expect(operation().querySelector('option[value="join"]')).toBeNull();
  expect(host.querySelector('.gis-analysis-unavailable')?.textContent).toContain(
    'Add a polygon layer'
  );
  choose('standardize');
  expect(run().disabled).toBe(false);
  flushSync(() => workspace.updateFilters({spatial: new Set([0, 2])}));
  expect(operation().value).toBe('standardize');
  expect(host.querySelector('.gis-analysis select[aria-invalid=true]')?.textContent).toContain(
    'Unavailable · value'
  );
  expect(run().disabled).toBe(true);
  flushSync(() => workspace.updateFilters({query: 'no matches'}));
  expect(host.querySelector('.gis-left [role=status]')?.textContent).toContain('No features');
  click('.gis-left .gis-primary');
  expect(operation().value).toBe('standardize');
  expect(run().disabled).toBe(false);

  const original = workspace!.active;
  flushSync(() => workspace.addLayer({...sites, name: 'Other'}));
  const target = workspace!.active;
  flushSync(() => workspace.activateLayer(original));
  flushSync(() => workspace.updateFilters({query: 'Delta'}));
  choose('nearest');
  expect(run().disabled).toBe(false);
  flushSync(() => workspace.clearFilters());
  flushSync(() => workspace.removeLayer(target));
  expect(run().disabled).toBe(true);
  expect(host.querySelector('.gis-analysis-problem')?.textContent).toContain('previous target');
  flushSync(() => workspace.undo());
  expect(run().disabled).toBe(false);
  choose('suitability');
  expect(host.querySelector('.gis-score-preview')?.textContent).toMatch(/2 complete pairs/);
  flushSync(() => workspace.updateFilters({spatial: new Set([0, 2])}));
  expect(run().disabled).toBe(true);
  expect(host.querySelector('.gis-analysis-problem')?.textContent).toContain('no variation');
});
