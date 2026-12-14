// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, onTestFinished, vi} from 'vitest';
import {page} from 'vitest/browser';
import {ContributorFlow} from '../src/workbench/contributor-flow';

function mountFlow(width: number) {
  const sidebar = document.createElement('div');
  sidebar.style.width = `${width}px`;
  document.body.append(sidebar);
  const root = createRoot(sidebar);
  const onNavigate = vi.fn();
  onTestFinished(() => {
    root.unmount();
    sidebar.remove();
  });
  function show(exportName: string) {
    const operator = getGPUAnalysisOperator(exportName);
    if (!operator) throw new Error(`Missing catalog fixture ${exportName}`);
    flushSync(() => root.render(createElement(ContributorFlow, {operator, onNavigate})));
  }
  return {sidebar, show, onNavigate};
}

it('browses by output and keeps same-named contributors in separate packages', async () => {
  const {sidebar, show, onNavigate} = mountFlow(290);
  show('GPULabelPoint');
  expect(sidebar.scrollWidth).toBe(sidebar.clientWidth);
  const previous = page.getByRole('button', {name: 'Previous matches'});
  const next = page.getByRole('button', {name: 'Next matches'});
  expect(previous.element().getBoundingClientRect().top).toBe(
    next.element().getBoundingClientRect().top
  );
  expect(sidebar.textContent).not.toContain('Audited port candidates');
  await next.click();
  expect(sidebar.querySelector('[role="status"]')?.textContent).toMatch(/^6–10/);
  const search = page.getByRole('searchbox');
  await search.fill('addVisibilityGraphRecipe');
  for (const entryPoint of ['gpu-network', 'gpu-spatial-analysis']) {
    await page.getByRole('button', {name: new RegExp(entryPoint)}).click();
    expect(onNavigate).toHaveBeenLastCalledWith({
      package: `@luma-contributors/analysis/${entryPoint}`,
      exportName: 'addVisibilityGraphRecipe'
    });
  }
  await page.getByRole('radio', {name: 'Table of values'}).click();
  expect(sidebar.querySelector<HTMLInputElement>('input[type="search"]')?.value).toBe('');
  expect(sidebar.textContent).toContain('Columns of numbers');
  show('GPUSpatialJoinPrepared');
  expect(sidebar.textContent).toContain('No output types');
  expect(sidebar.textContent).not.toContain('Type matches');
});

it('separates audited port conditions from type matches and resets on navigation', async () => {
  const {sidebar, show, onNavigate} = mountFlow(390);
  show('GPUSplatDepth');
  await page.getByText('port.expected → GPUSplatTSDFFusion.depthRaster').click();
  expect(sidebar.innerText).toContain('depthRaster.depthKind');
  expect(sidebar.innerText).toContain('truncation');
  expect(sidebar.scrollWidth).toBe(sidebar.clientWidth);
  await page.getByRole('button', {name: /GPUSplatTSDFFusion/}).click();
  expect(onNavigate).toHaveBeenCalledWith({
    package: '@luma-contributors/analysis/splat-analysis',
    exportName: 'GPUSplatTSDFFusion'
  });
  show('GPUSplatToMesh');
  expect(sidebar.textContent).toContain('No downstream ports found in this audit');
  expect(sidebar.textContent).toContain('Type matches');
});
