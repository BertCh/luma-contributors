// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, onTestFinished, vi} from 'vitest';
import {ImportStudio} from '../src/workspace/import-studio';
import type {MapDataset} from '../src/workspace/session';
import rasterUrl from '../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-west.tif?url';

function mount(files: File[]) {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const onImport = vi.fn<(layers: MapDataset[]) => void>();
  const onClose = () => root.render(null);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  flushSync(() => root.render(createElement(ImportStudio, {files, onImport, onClose})));
  function find<ElementType extends HTMLElement = HTMLButtonElement>(selector: string) {
    const target = host.querySelector<ElementType>(selector);
    if (!target) throw new Error('Missing ' + selector + ' in ' + host.textContent);
    return target;
  }
  const click = (selector: string) => flushSync(() => find(selector).click());
  return {find, click, host, onImport};
}

test('removing or closing an import terminates its worker and never publishes a partial batch', () => {
  const terminate = vi.spyOn(Worker.prototype, 'terminate');
  onTestFinished(() => terminate.mockRestore());
  const {host, click, onImport} = mount([
    new File(['lon,lat\n0,1'], 'sites.csv'),
    new File(['1 2 3'], 'cloud.xyz')
  ]);
  expect(host.querySelector('progress')).toBeTruthy();
  terminate.mockClear();
  click('.gis-line button');
  expect(terminate).toHaveBeenCalledOnce();
  expect(host.textContent).toContain('cloud.xyz');
  click('[aria-label="Close import"]');
  expect(terminate).toHaveBeenCalledTimes(2);
  expect(onImport).not.toHaveBeenCalled();
  expect(host.textContent).toBe('');
});

test.each([
  {problem: 'closing quote', source: 'lon,lat,name\n1,2,"bad"tail\n3,4,end'},
  {problem: 'Mixed record endings', source: 'lon,lat,name\r\n1,2,"bad"\n3,4,end'}
])('malformed CSV $problem blocks import through the file worker', async ({problem, source}) => {
  const {find, host, onImport} = mount([new File([source], 'malformed.csv')]);
  await vi.waitFor(() => expect(host.textContent).toContain(problem));
  expect(host.textContent).toContain('0 of 1 ready');
  expect(find('footer .gis-primary').disabled).toBe(true);
  expect(host.querySelector('.gis-import-warning input')).toBeNull();
  expect(onImport).not.toHaveBeenCalled();
});

test('an unnamed GeoJSON field is labelled and diagnosed without blocking import', async () => {
  const {find, click, host, onImport} = mount([
    new File(
      [
        '{"type":"Feature","geometry":{"type":"Point","coordinates":[1,2]},"properties":{"":17,"height":3}}'
      ],
      'unnamed.geojson'
    )
  ]);
  await vi.waitFor(() =>
    expect(host.textContent).toContain('Unnamed fields are unavailable for styling and comparison.')
  );
  expect(find('table[aria-label="Sample data"] th:nth-child(2)').textContent).toBe('Unnamed field');
  expect(find('footer .gis-primary').disabled).toBe(false);
  click('footer .gis-primary');
  expect(onImport.mock.calls[0][0][0].features[0].properties).toEqual({'': 17, height: 3});
});

test('a projected GeoTIFF and XYZ file pass through separate local workers and require resampling consent', async () => {
  const raster = await (await fetch(rasterUrl)).arrayBuffer();
  const {find, click, onImport, host} = mount([
    new File([raster], 'terrain.tif'),
    new File(['-123 37.9475 4\n-123 37.9476 8'], 'elevation.xyz')
  ]);
  await vi.waitFor(() => expect(host.textContent).toContain('1 of 2 ready'), {timeout: 15000});
  await vi.waitFor(() => expect(host.textContent).toContain('EPSG:32610'), {timeout: 15000});
  expect(find('footer .gis-primary').disabled).toBe(true);
  click('.gis-import-info input');
  expect(find('footer .gis-primary').disabled).toBe(false);
  click('footer .gis-primary');
  const [terrain, elevation] = onImport.mock.calls[0][0];
  expect(terrain.features).toHaveLength(24);
  expect(terrain.source).toContain('Nearest neighbor');
  expect(terrain.summary?.find(({label}) => label === 'grid')).toBeDefined();
  expect(elevation.features).toHaveLength(2);
  expect(elevation.features[1].properties['Elevation']).toBe('8');
}, 35000);
