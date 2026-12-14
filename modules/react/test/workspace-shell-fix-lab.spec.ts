// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import {parseMapFeatures} from '../src/map/features';
import {AnalysisWorkspace} from '../src/workspace';

test('the real lab can recover from a failed launch without replacing the map or its filter', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:640px';
  document.body.append(host);
  const onCaughtError = vi.fn();
  const root = createRoot(host, {onCaughtError});
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });

  const initialLayers = [
    {
      name: 'Sites',
      features: parseMapFeatures('lon,lat,name,value\n0,0,Delta,1\n1,1,Bay,2')
    }
  ];
  const failure = new Error('Reading the example index failed.');
  const loadExamples = vi.fn(() => {
    throw failure;
  });
  flushSync(() =>
    root.render(
      createElement(AnalysisWorkspace, {
        initialLayers,
        renderer: 'canvas',
        catalogBridge: {loadExamples}
      })
    )
  );
  const filter = page.getByLabelText('Filter features', {exact: true});
  await filter.fill('Delta');
  const tally = host.querySelector('.gis-tally')!;
  expect(tally.textContent).toContain('1 / 2');
  const viewport = host.querySelector('.gis-viewport');
  const layers = host.querySelector('.luma-map-layers');
  expect(viewport).toBeTruthy();
  expect(layers).toBeTruthy();

  const toolbox = page.getByRole('button', {name: 'Processing toolbox', exact: true});
  const sections = page.getByRole('navigation', {name: 'Analysis sections'});
  await toolbox.click();
  await sections.getByRole('button', {name: 'Discover', exact: true}).click();
  const alert = page.getByRole('alert');
  await expect.element(alert).toMatchTextContent('The processing toolbox could not open');
  expect(loadExamples).toHaveBeenCalledOnce();
  expect(onCaughtError).toHaveBeenCalledWith(failure, expect.anything());
  await page.getByRole('button', {name: 'Close analysis', exact: true}).click();

  await expect.element(alert).not.toBeInTheDocument();
  await expect.element(toolbox).toHaveAttribute('aria-pressed', 'false');
  await expect.element(filter).toHaveValue('Delta');
  expect(host.querySelector('.gis-viewport')).toBe(viewport);
  expect(host.querySelector('.luma-map-layers')).toBe(layers);
  expect(tally.textContent).toContain('1 / 2');

  await toolbox.click();
  await expect.element(sections).toBeInTheDocument();
  await expect.element(alert).not.toBeInTheDocument();
});
