// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi, onTestFinished} from 'vitest';
import {page, userEvent} from 'vitest/browser';
import {ContributorCharts, type ContributorSeries} from '../src/charts';
import {ContributorInspector} from '../src/workbench';

test('plots pasted values offline and reads snapshots only on request', async () => {
  const host = document.createElement('div');
  host.style.width = '680px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const readChartSeries = vi.fn(async () => [
    {label: 'Scores', values: [2, 1, 4]},
    {label: 'Classes', values: [1, 0, 1], categories: {0: 'Cold', 1: 'Warm'}}
  ]);
  flushSync(() =>
    root.render(
      createElement(ContributorInspector, {
        operator: getGPUAnalysisOperator('GPUKernelDensity')!,
        onNavigate: () => {},
        presentation: {
          title: 'Density',
          renderLive: render =>
            render({
              picture: null,
              ready: true,
              values: {},
              onChange: () => {},
              readChartSeries
            })
        }
      })
    )
  );
  await page.getByText(/Plot a column/).click();
  await page.getByRole('textbox', {name: 'Result values'}).fill('1, NaN, 4 5');
  await page.getByRole('button', {name: 'Plot values'}).click();
  expect(host.innerText).toContain('3 valid · 1 missing');
  await page.getByText(/Plot a column/).click();
  await page.getByRole('button', {name: 'Run example'}).click();
  expect(readChartSeries).not.toHaveBeenCalled();
  await page.getByRole('button', {name: 'Capture chart snapshot'}).click();
  await expect.element(page.getByRole('slider', {name: 'Inspect rank'})).toBeVisible();
  await page.getByRole('combobox', {name: 'Chart type'}).selectOptions('rank');
  expect(host.innerText).toContain('Row 3');
  await page.getByRole('combobox', {name: 'Output series'}).selectOptions('1');
  expect(host.innerText).toContain('Warm');
  expect(readChartSeries).toHaveBeenCalledTimes(1);
  await page.getByRole('button', {name: 'Stop example'}).click();
  expect(host.innerText).not.toContain('Warm');
});

test('each view fits a narrow sidebar and uses keyboard-accessible inspection controls', async () => {
  const host = document.createElement('div');
  host.style.width = '280px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const operator = getGPUAnalysisOperator('GPUKernelDensity')!;
  const values = Float32Array.of(1, NaN, -4, 8, 2, 1);
  const columns: ContributorSeries[] = [
    ...(['histogram', 'box', 'rank', 'categories', 'profile', 'cumulative'] as const).map(view => ({
      label: 'Sample',
      values,
      view
    })),
    {label: 'Costs', values, view: 'matrix', columns: 3},
    {label: 'Predicted', values, view: 'scatter', xLabel: 'Observed', xValues: [0, 1, 2, 3, 4, 5]}
  ];
  const onSelect = vi.fn();
  for (const series of columns) {
    flushSync(() =>
      root.render(createElement(ContributorCharts, {operator, series: [series], onSelect}))
    );
    await new Promise(resolve => requestAnimationFrame(resolve));
    expect(host.scrollWidth, series.view).toBe(host.clientWidth);
    if (series.view === 'matrix') {
      host.querySelector<HTMLInputElement>('input[type=range]')!.focus();
      await userEvent.keyboard('{ArrowRight}');
      expect(host.innerText).toContain('Row 1, column 2 · Missing');
    }
  }
  host.querySelector<SVGCircleElement>('circle[aria-label^="Row 3, Observed"]')!.focus();
  await userEvent.keyboard('{Enter}');
  expect(onSelect).toHaveBeenCalledWith(columns.at(-1), 2);
});

test('chooses a named contributor comparison and plots complete matrices offline', async () => {
  const host = document.createElement('div');
  host.style.width = '340px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  flushSync(() =>
    root.render(
      createElement(ContributorInspector, {
        operator: getGPUAnalysisOperator('GPUTransitionMatrix')!,
        onNavigate: () => {}
      })
    )
  );
  await page.getByText(/Plot a column/).click();
  const measure = page.getByRole('combobox', {name: 'Measure or comparison'});
  const starting = page.getByRole('combobox', {name: 'Starting chart'});
  await measure.selectOptions(
    page.getByRole('option', {name: 'probabilities · Matrix', exact: true})
  );
  await expect.element(starting).toHaveValue('matrix');
  await page.getByRole('textbox', {name: 'Result values'}).fill('0.3 0.7\n0.1 0.9');
  const width = page.getByRole('spinbutton', {name: 'Columns per row'});
  await width.fill('3');
  const plot = page.getByRole('button', {name: 'Plot values'});
  await plot.click();
  expect(host.innerText).toContain('Supply complete rows');
  await width.fill('2');
  await plot.click();
  await expect.element(page.getByRole('slider', {name: 'Inspect cell'})).toBeVisible();
  await measure.selectOptions(
    page.getByRole('option', {name: 'probabilities vs counts · Relationship', exact: true})
  );
  await expect.element(starting).toHaveValue('scatter');
  await page.getByRole('textbox', {name: 'X values'}).fill('30,70');
  await plot.click();
  expect(host.innerText).toContain('one X value');
  await page.getByRole('textbox', {name: 'X values'}).fill('30,70,10,90');
  await plot.click();
  expect(host.querySelectorAll('circle[aria-label^="Row "]').length).toBe(4);
});

test('only compares supplied series that share row identifiers and lengths', async () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const operator = getGPUAnalysisOperator('GPUOrdinaryLeastSquares')!;
  const series: ContributorSeries[] = [
    {field: 'residuals', label: 'Errors', values: [1, 2, 3], rowGroup: 'samples'},
    {field: 'fitted', label: 'Fitted', values: [4, 5, 6], rowGroup: 'samples'},
    {label: 'Observed', values: [5, 7, 9], rowGroup: 'samples'},
    {label: 'Partial', values: [5, 7], rowGroup: 'samples'},
    {label: 'Other', values: [8, 6, 1], rowGroup: 'terms'}
  ];
  flushSync(() => root.render(createElement(ContributorCharts, {operator, series})));
  const chart = page.getByRole('combobox', {name: 'Chart type'});
  await expect.element(chart).toHaveValue('box');
  await chart.selectOptions('scatter');
  const axis = page.getByRole('combobox', {name: 'X axis'});
  expect(
    Array.from(
      host.querySelectorAll('select[aria-label="X axis"] option'),
      option => option.textContent
    )
  ).toEqual(['Fitted', 'Observed']);
  await axis.selectOptions('2');
  expect(host.querySelector('circle[aria-label^="Row 1, Observed"]')).toBeTruthy();
  await page.getByRole('combobox', {name: 'Output series'}).selectOptions('4');
  expect(host.querySelector('option[value="scatter"]')).toBeNull();
});
