// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, onTestFinished, vi} from 'vitest';
import {page} from 'vitest/browser';
import {Discovery} from '../src/workspace/processing/discovery';
import {createLayer} from '../src/workspace/session';
import {parseMapFeatures} from '../src/map/features';

test('discovery keeps map actions, examples and pipeline drafts distinct on a small screen', async () => {
  const host = document.createElement('div');
  host.style.cssText =
    'width:350px;height:630px;display:flex;box-sizing:border-box;font:13px system-ui';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const layer = createLayer(
    {name: 'Samples', features: parseMapFeatures('lon,lat,name\n-1,50,A\n-2,52,B')},
    'samples'
  );
  const onSelect = vi.fn();
  const onInspect = vi.fn();
  const onPlan = vi.fn();
  root.render(
    createElement(Discovery, {
      input: {layer, layers: [layer], kind: 'point', rows: [0, 1]},
      hasExample: operator => operator.exportName === 'GPUKernelDensity',
      onInspect,
      onSelect,
      onPlan
    })
  );
  const search = page.getByLabelText('Search workflows, operators and helpers');
  await search.fill('density-surface');
  await page.getByRole('button', {name: /Where are the points concentrated/}).click();
  expect(host.scrollWidth).toBe(host.clientWidth);
  await page.getByRole('button', {name: 'Inspect & try example'}).click();
  const identity = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'GPUKernelDensity'
  };
  expect(onInspect).toHaveBeenCalledExactlyOnceWith(identity);
  expect(onPlan).not.toHaveBeenCalled();
  await page.getByRole('button', {name: 'Add to pipeline'}).click();
  expect(onPlan).toHaveBeenCalledExactlyOnceWith(identity);
  expect(onSelect).not.toHaveBeenCalled();
  await page.getByRole('button', {name: /Kernel density\s*(?:WebGPU \/ )?CPU/}).click();
  expect(onSelect).toHaveBeenCalledExactlyOnceWith('density-surface');
  await page.getByRole('button', {name: 'Results'}).click();
  await search.fill('GPUParameterBuffer');
  await page.getByRole('button', {name: /GPUParameterBuffer/}).click();
  await expect.element(page.getByText(/This building block needs/)).toBeVisible();
  await page.getByRole('button', {name: 'Results'}).click();
  expect(host.scrollWidth).toBe(host.clientWidth);
});
