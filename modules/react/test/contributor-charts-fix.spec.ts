// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {createElement, useState} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page, userEvent} from 'vitest/browser';
import {ContributorCharts} from '../src/charts/contributor-charts';
import type {ContributorSeries} from '../src/charts/contributor-data';
import {ResultCharts} from '../src/workbench/result-charts';

function mountCharts() {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  return (element: React.ReactNode) => flushSync(() => root.render(element));
}

test('rejects missing delimited cells and blank spreadsheet rows before plotting', async () => {
  const render = mountCharts();
  render(createElement(ResultCharts, {operator: getGPUAnalysisOperator('GPUTransitionMatrix')!}));
  await page.getByText(/Plot a column/).click();
  const view = page.getByRole('combobox', {name: 'Starting chart'});
  const values = page.getByRole('textbox', {name: 'Result values'});
  const plot = page.getByRole('button', {name: 'Plot values'});
  const error = page.getByRole('alert');
  await view.selectOptions('scatter');
  const horizontal = page.getByRole('textbox', {name: 'X values'});
  for (const separator of [',', ';', '\t']) {
    await horizontal.fill(['1', '', '3', '4'].join(separator));
    await values.fill(['10', '20', '', '40'].join(separator));
    await plot.click();
    await expect
      .element(error)
      .toHaveTextContent('Enter NaN for the empty cell at line 1, column 3.');
    expect(document.querySelector('circle[aria-label^="Row "]')).toBeNull();
  }
  await horizontal.fill('1\n\n3\n4');
  await values.fill('10\r\n20\r\n\r\n40');
  await plot.click();
  await expect
    .element(error)
    .toHaveTextContent('Enter NaN for the empty cell at line 3, column 1.');
  expect(document.querySelector('circle[aria-label^="Row "]')).toBeNull();

  await horizontal.fill('1, NaN, 3, 4\n');
  await values.fill('10 20 NaN 40\n');
  await plot.click();
  expect(document.querySelectorAll('circle[aria-label^="Row "]')).toHaveLength(2);

  await view.selectOptions('matrix');
  await page.getByRole('spinbutton', {name: 'Columns per row'}).fill('3');
  await values.fill('1,,3,4');
  await plot.click();
  await expect
    .element(error)
    .toHaveTextContent('Enter NaN for the empty cell at line 1, column 2.');
  await page.getByRole('spinbutton', {name: 'Columns per row'}).fill('2');
  await values.fill('1 2\n\n3 4\n');
  await plot.click();
  await expect
    .element(error)
    .toHaveTextContent('Enter NaN for the empty cell at line 2, column 1.');
  expect(document.querySelector('input[aria-label="Inspect cell"]')).toBeNull();
});

test('matrix hover reuses the base cells and only committed inspection changes live output', async () => {
  const render = mountCharts();
  const operator = getGPUAnalysisOperator('GPUTransitionMatrix')!;
  const readValue = vi.fn();
  const values = new Proxy([1, NaN, 3, 4], {
    get(target, property, receiver) {
      if (typeof property === 'string' && /^\d+$/.test(property)) readValue();
      return Reflect.get(target, property, receiver);
    }
  });
  const series: ContributorSeries = {
    label: 'Scores matrix',
    view: 'matrix',
    columns: 2,
    values
  };
  render(createElement(ContributorCharts, {operator, series: [series]}));
  const cells = document.querySelectorAll('svg[aria-label="Scores matrix"] rect');
  const status = page.getByRole('status');
  const slider = page.getByRole('slider', {name: 'Inspect cell'});
  await expect.element(status).toBeEmptyDOMElement();
  readValue.mockClear();
  flushSync(() => {
    cells[2].dispatchEvent(new PointerEvent('pointerover', {bubbles: true, pointerType: 'mouse'}));
  });
  expect(readValue.mock.calls.length).toBeLessThan(values.length);
  await expect.element(page.getByText('Row 2, column 1 · 3', {exact: true})).toBeVisible();
  await expect.element(status).toBeEmptyDOMElement();
  await expect.element(slider).toHaveAttribute('aria-valuetext', 'Row 1, column 1 · 1');

  document.querySelector<HTMLInputElement>('input[aria-label="Inspect cell"]')!.focus();
  await userEvent.keyboard('{ArrowRight}');
  await expect.element(status).toHaveTextContent('Row 1, column 2 · Missing');
  flushSync(() => {
    cells[3].dispatchEvent(new PointerEvent('pointerover', {bubbles: true, pointerType: 'mouse'}));
  });
  await expect.element(page.getByText('Row 2, column 2 · 4', {exact: true})).toBeVisible();
  await expect.element(status).toHaveTextContent('Row 1, column 2 · Missing');
  flushSync(() => {
    cells[3].dispatchEvent(new MouseEvent('click', {bubbles: true}));
  });
  await expect.element(status).toHaveTextContent('Row 2, column 2 · 4');
});

test('toggles the same point after an inline descriptor rerender and resets on new data', async () => {
  const render = mountCharts();
  const operator = getGPUAnalysisOperator('GPUOrdinaryLeastSquares')!;
  const values = [10, NaN, 30];
  const xValues = [1, 2, 3];
  const replacement = [4, 5, 6];
  const onSelect = vi.fn();
  function Parent() {
    const [horizontal, setHorizontal] = useState(xValues);
    const [row, setRow] = useState<number | null>(null);
    return createElement(
      'div',
      null,
      createElement(
        'button',
        {
          type: 'button',
          onClick: () => setHorizontal(horizontal === xValues ? replacement : xValues)
        },
        'Replace X data'
      ),
      createElement('output', {'aria-label': 'Selected row'}, row === null ? 'None' : row + 1),
      createElement(ContributorCharts, {
        operator,
        series: [{label: 'Fit', values, view: 'scatter', xValues: horizontal, xLabel: 'Observed'}],
        onSelect: (series, index) => {
          onSelect(series, index);
          setRow(index);
        }
      })
    );
  }
  render(createElement(Parent));
  const point = page.getByRole('button', {name: /^Row 3, Observed/});
  await point.click();
  expect(onSelect).toHaveBeenLastCalledWith(expect.objectContaining({values}), 2);
  await expect.element(point).toHaveAttribute('aria-pressed', 'true');
  await point.click();
  expect(onSelect).toHaveBeenLastCalledWith(expect.objectContaining({values}), null);
  await point.click();
  const replace = page.getByRole('button', {name: 'Replace X data'});
  await replace.click();
  await expect.element(point).toHaveAttribute('aria-pressed', 'false');
  await replace.click();
  await expect.element(point).toHaveAttribute('aria-pressed', 'false');
});

test('preserves the chosen output and X axis on reordering and resets incompatible views', async () => {
  const render = mountCharts();
  const operator = getGPUAnalysisOperator('GPUOrdinaryLeastSquares')!;
  const residuals = {field: 'residuals', label: 'Errors', values: [1, 2, 3], rowGroup: 'samples'};
  const fitted = {field: 'fitted', label: 'Fitted', values: [4, 5, 6], rowGroup: 'samples'};
  const observed = {id: 'observed', label: 'Observed', values: [7, 8, 9], rowGroup: 'samples'};
  const chart = (series: ContributorSeries[]) =>
    render(createElement(ContributorCharts, {operator, series}));
  chart([residuals, fitted, observed]);
  const output = page.getByRole('combobox', {name: 'Output series'});
  const view = page.getByRole('combobox', {name: 'Chart type'});
  await output.selectOptions('1');
  await view.selectOptions('scatter');
  await page.getByRole('combobox', {name: 'X axis'}).selectOptions('2');

  chart([{...observed, label: 'Measured'}, {...residuals}, {...fitted}]);
  await expect.element(output).toHaveValue('2');
  await expect.element(view).toHaveValue('scatter');
  await expect.element(page.getByRole('combobox', {name: 'X axis'})).toHaveValue('0');
  await expect.element(page.getByRole('button', {name: /^Row 1, Measured/})).toBeVisible();

  chart([residuals, {...fitted, rowGroup: 'new rows', view: 'profile'}]);
  await expect.element(view).toHaveValue('profile');
  const cursor = page.getByRole('slider', {name: 'Inspect row'});
  document.querySelector<HTMLInputElement>('input[aria-label="Inspect row"]')!.focus();
  await userEvent.keyboard('{ArrowRight}');
  await expect.element(cursor).toHaveValue('1');
  chart([residuals, {...fitted, rowGroup: 'new rows', view: 'profile', values: [14, 15, 16]}]);
  await expect.element(cursor).toHaveValue('0');

  chart([residuals, observed]);
  await expect.element(view).toHaveValue('box');
});

test('keeps a selected axis across optional field collisions and resets when it disappears', async () => {
  const render = mountCharts();
  const operator = getGPUAnalysisOperator('GPUOrdinaryLeastSquares')!;
  const errors = {field: 'residuals', label: 'Errors', values: [1, 2, 3], rowGroup: 'samples'};
  const fitted = {field: 'fitted', label: 'Fitted', values: [4, 5, 6], rowGroup: 'samples'};
  const observed = {field: 'observed', label: 'Observed', values: [7, 8, 9], rowGroup: 'samples'};
  const extra = {...observed, id: 'optional', label: 'Optional output', values: [8, 7, 6]};
  const duplicate = {...observed, label: 'Other observations', values: [9, 8, 7]};
  const chart = (series: ContributorSeries[]) =>
    render(createElement(ContributorCharts, {operator, series}));
  const view = page.getByRole('combobox', {name: 'Chart type'});
  const axis = page.getByRole('combobox', {name: 'X axis'});
  chart([errors, fitted, observed]);
  await view.selectOptions('scatter');
  await axis.selectOptions('2');
  document.querySelector<SVGCircleElement>('circle[aria-label^="Row 1, Observed"]')!.focus();
  await userEvent.keyboard('{Enter}');

  chart([errors, fitted, extra, observed]);
  await expect.element(axis).toHaveValue('3');
  chart([errors, fitted, duplicate, extra, observed]);
  await expect.element(axis).toHaveValue('4');
  await expect
    .element(page.getByRole('button', {name: /^Row 1, Observed/}))
    .toHaveAttribute('aria-pressed', 'true');

  chart([errors, fitted, duplicate, extra]);
  await expect.element(view).toHaveValue('box');
  expect(document.querySelector('select[aria-label="X axis"]')).toBeNull();
});

test('rerendering validated category series reuses counts when values and codes are stable', async () => {
  const render = mountCharts();
  const operator = getGPUAnalysisOperator('GPUQuantileLISA')!;
  const readValue = vi.fn(() => 1);
  const values = {
    length: 2,
    get 0() {
      return readValue();
    },
    1: 0
  };
  const column = {
    label: 'Classes',
    view: 'categories',
    values,
    validCount: 2,
    totalCount: 5,
    categories: {0: 'Nonsignificant', 1: 'Significant'}
  } as const;
  render(createElement(ResultCharts, {operator, series: [column]}));
  await expect.element(page.getByText('2 categories · 2 valid · 0 missing')).toBeVisible();
  const reads = readValue.mock.calls.length;
  expect(reads).toBeGreaterThan(0);
  const frame = {ready: true, picture: null, values: {}, onChange: () => {}};
  render(createElement(ResultCharts, {operator, frame, series: [column]}));
  render(createElement(ResultCharts, {operator, frame, series: [{...column, totalCount: 2}]}));
  expect(readValue).toHaveBeenCalledTimes(reads);
});

test('still plots explicitly pasted Isobands rows offline', async () => {
  const render = mountCharts();
  render(createElement(ResultCharts, {operator: getGPUAnalysisOperator('GPUIsobands')!}));
  await page.getByText(/Plot a column/).click();
  await page
    .getByRole('combobox', {name: 'Measure or comparison'})
    .selectOptions(page.getByRole('option', {name: /^triangleBands · /}));
  await page.getByRole('combobox', {name: 'Starting chart'}).selectOptions('histogram');
  await page.getByRole('textbox', {name: 'Result values'}).fill('0, NaN, 1');
  await page.getByRole('button', {name: 'Plot values'}).click();
  await expect.element(page.getByText('2 valid · 1 missing', {exact: true})).toBeVisible();
});

test.each([
  ['GPUNetworkIsochrones', 'raster.output.triangleBands'],
  ['GPUIsobands', 'triangleBands']
])('%s snapshots show only fresh rows and refuse unknown or incomplete counts', async (exportName, field) => {
  const render = mountCharts();
  const operator = getGPUAnalysisOperator(exportName)!;
  const column = {label: 'Bands', field, view: 'histogram'} as const;
  const readChartSeries = vi
    .fn<() => Promise<ContributorSeries[]>>()
    .mockResolvedValueOnce([{...column, values: [1, 2, 3, 4], totalCount: 20000}])
    .mockResolvedValueOnce([{...column, values: [1, 2, 3, 4], validCount: 4}])
    .mockResolvedValueOnce([{...column, values: [1, 2], validCount: 2}])
    .mockResolvedValueOnce([{...column, values: [], validCount: 0}])
    .mockRejectedValueOnce(new Error('Triangle capacity exceeded.'));
  render(
    createElement(ResultCharts, {
      operator,
      frame: {ready: true, picture: null, values: {}, onChange: () => {}, readChartSeries}
    })
  );
  const capture = page.getByRole('button', {name: 'Capture chart snapshot'});
  const refresh = page.getByRole('button', {name: 'Refresh chart snapshot'});
  await capture.click();
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent('Bands: the chart needs a valid row count from the contributor status.');
  await capture.click();
  await expect.element(page.getByText('4 valid · 0 missing')).toBeVisible();
  await refresh.click();
  await expect.element(page.getByText('2 valid · 0 missing')).toBeVisible();
  await refresh.click();
  await expect.element(page.getByText('No finite values')).toBeVisible();
  await refresh.click();
  await expect.element(page.getByRole('alert')).toHaveTextContent('Triangle capacity exceeded.');
  expect(document.querySelector('.luma-contributor-charts')).toBeNull();
});
