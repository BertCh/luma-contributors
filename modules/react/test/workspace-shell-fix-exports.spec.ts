// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import {getClassBreaks} from '../src/charts/distribution';
import * as mapFeatures from '../src/map/features';
import * as mapStyle from '../src/map/style';
import {MapWorkspaceView, useMapWorkspace, type MapWorkspace} from '../src/workspace';
import * as project from '../src/workspace/project';
import * as session from '../src/workspace/session';

vi.mock('../src/map/features', {spy: true});
vi.mock('../src/map/style', {spy: true});
vi.mock('../src/workspace/project', {spy: true});
vi.mock('../src/workspace/session', {spy: true});

const dataset = {
  name: 'Samples',
  style: {field: 'score'},
  features: mapFeatures.parseMapFeatures(
    JSON.stringify({
      type: 'FeatureCollection',
      features: [-1, 0, 1].map(longitude => ({
        type: 'Feature',
        properties: {
          score: longitude,
          alternate: longitude * 2,
          costly: longitude * 3,
          '=header': '=1+1',
          '': longitude
        },
        geometry: {type: 'Point', coordinates: [longitude, 0]}
      }))
    })
  )
};

const precisionDataset: session.MapDataset = {
  ...dataset,
  style: {field: 'score', method: 'natural', classes: 2},
  features: dataset.features.map((feature, row) => ({
    ...feature,
    properties: {...feature.properties, alternate: [Number.MIN_VALUE, 1e300, 1][row]}
  }))
};

function mountShell(drawError?: string, inputDataset: session.MapDataset = dataset) {
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:620px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
  });
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([inputDataset]);
    return createElement(MapWorkspaceView, {
      workspace: {...workspace, drawError: drawError ?? workspace.drawError},
      renderer: 'canvas'
    });
  }
  flushSync(() => root.render(createElement(Host)));
  return () => workspace;
}

function button(name: string) {
  return page.getByRole('button', {name, exact: true});
}

test('visible and full CSV downloads explicitly request spreadsheet-safe headers and cells', async () => {
  const workspace = mountShell();
  flushSync(() => workspace().updateFilters({spatial: new Set([0])}));
  const downloads: Blob[] = [];
  const createUrl = vi.spyOn(URL, 'createObjectURL').mockImplementation(blob => {
    if (blob instanceof Blob) downloads.push(blob);
    return 'blob:workspace-test';
  });
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  const exportFeatures = vi.mocked(mapFeatures.exportMapFeatures);
  exportFeatures.mockClear();

  await button('Export').click();
  await button('Attributes and centers · CSV').click();
  await button('Export').click();
  await button('All attributes and centers · CSV').click();

  expect(
    exportFeatures.mock.calls.map(([features, format, mode]) => [features.length, format, mode])
  ).toEqual([
    [1, 'csv', 'spreadsheet-safe'],
    [3, 'csv', 'spreadsheet-safe']
  ]);
  expect(createUrl).toHaveBeenCalledTimes(2);
  for (const blob of downloads) {
    const [headers, firstRow] = (await blob.text()).trim().split('\n');
    expect(headers).toContain("'=header");
    expect(firstRow).toContain("-1,0,-1,-2,-3,'=1+1");
  }
});

test('both project writers report failures and leave the project in place', async () => {
  const workspace = mountShell();
  vi.mocked(project.saveMapProject).mockImplementationOnce(() => {
    throw new Error('Project exceeds the document limit.');
  });
  vi.mocked(session.saveLayers).mockImplementationOnce(() => {
    throw new Error('Layers exceed the document limit.');
  });
  const original = workspace().current;
  await button('Export').click();
  await button('Save project').click();
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent('Project exceeds the document limit.');
  await button('Export').click();
  await button('Save layers and styles').click();
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent('Layers exceed the document limit.');
  expect(workspace().current).toBe(original);
});

test('a rejected sketch displays its workspace error', async () => {
  mountShell('Sketches: layer exceeds the attribute budget.');
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent('Sketches: layer exceeds the attribute budget.');
});

test('a pending map frame blocks the report and PNG download until capture is available', async () => {
  mountShell();
  const capture = vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue('');
  const download = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  const alert = page.getByRole('alert');
  const unavailable = 'The map image is unavailable. Try again after the map renders.';

  await button('Export').click();
  await button('Create map report').click();
  await expect.element(alert).toHaveTextContent(unavailable);
  await expect.element(page.getByRole('dialog', {name: 'Map report'})).not.toBeInTheDocument();

  await button('Export').click();
  await button('Map image · PNG').click();
  await expect.element(alert).toHaveTextContent(unavailable);
  expect(download).not.toHaveBeenCalled();

  capture.mockReturnValue('data:image/png;base64,AA==');
  await button('Export').click();
  await button('Map image · PNG').click();
  await expect.element(alert).not.toBeInTheDocument();
  expect(download).toHaveBeenCalledOnce();
});

test('a published analysis summary identifies the engine that ran', async () => {
  mountShell(undefined, {...dataset, summary: [{label: 'Engine', value: 'CPU'}]});
  await expect.element(page.getByText('Engine · CPU', {exact: true})).toBeInTheDocument();
});

test('a host-issued style rejection displays a dismissible diagnostic over the working map', async () => {
  const workspace = mountShell(undefined, precisionDataset);
  const original = workspace().current!;
  flushSync(() => workspace().setLayerStyle(original.id, {...original.style, field: 'alternate'}));
  expect(workspace().current).toBe(original);
  expect(workspace().styleError).toBeDefined();
  const alert = page.getByRole('alert');
  await expect.element(alert).toHaveTextContent(workspace().styleError!);
  await button('Dismiss error').click();
  await expect.element(alert).not.toBeInTheDocument();
});

test('over-budget natural breaks keep the previous primary style and working comparison', async () => {
  const workspace = mountShell();
  const actual = await vi.importActual<typeof mapStyle>('../src/map/style');
  const encoding = vi.mocked(mapStyle.getMapEncoding);
  onTestFinished(() => {
    encoding.mockImplementation(actual.getMapEncoding);
  });
  encoding.mockImplementation((style, values) => {
    if (style.method === 'natural' && style.field === 'costly') {
      // Exercise the real budget guard without putting a million features on the map.
      getClassBreaks(
        Array.from({length: 7000}, (_, index) => index),
        2000,
        'natural'
      );
    }
    return actual.getMapEncoding(style, values);
  });

  await page.getByRole('combobox', {name: 'Classification', exact: true}).selectOptions('natural');
  expect(workspace().current?.style.method).toBe('natural');
  await page.getByRole('combobox', {name: 'Color by', exact: true}).selectOptions('costly');
  expect(workspace().current?.style.field).toBe('score');
  await expect.element(page.getByRole('alert')).toMatchTextContent('Natural breaks exceed');
  await button('Dismiss error').click();

  await button('Compare fields').click();
  const comparison = page.getByLabelText('Compare with field');
  await expect.element(comparison).toHaveValue('alternate');
  expect((await comparison.element()).querySelector('option[value=""]')).toBeNull();
  await comparison.selectOptions('costly');
  await expect.element(page.getByRole('alert')).toMatchTextContent('Natural breaks exceed');
  await expect.element(comparison).toHaveValue('alternate');
  await expect.element(page.getByLabelText('Comparison divider')).toBeInTheDocument();
});

test('a failed first comparison stays inactive and leaves alternate fields selectable', async () => {
  mountShell(undefined, precisionDataset);
  const toggle = button('Compare fields');
  const field = page.getByLabelText('Compare with field');
  const divider = page.getByLabelText('Comparison divider');
  await toggle.click();
  await expect.element(page.getByRole('alert')).toBeInTheDocument();
  await expect.element(toggle).toHaveAttribute('aria-pressed', 'false');
  await expect.element(field).toHaveValue('');
  await expect.element(divider).not.toBeInTheDocument();
  await field.selectOptions('costly');
  await expect.element(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect.element(field).toHaveValue('costly');
  await expect.element(divider).toBeInTheDocument();
  await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
});

test('opacity changes reuse the existing comparison encoding', async () => {
  const workspace = mountShell();
  const encode = vi.mocked(mapStyle.getMapEncoding);
  encode.mockClear();
  await button('Compare fields').click();
  await expect.element(page.getByLabelText('Compare with field')).toHaveValue('alternate');
  expect(encode).toHaveBeenCalledOnce();
  const layer = workspace().current!;
  flushSync(() => workspace().setLayerStyle(layer.id, {...layer.style, opacity: 0.3}));
  expect(encode).toHaveBeenCalledOnce();
});
