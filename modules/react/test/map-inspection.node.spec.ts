// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {BoxPlot} from '../src/charts/box-plot';
import {getRelationship} from '../src/charts/relationship';
import {RelationshipPlot} from '../src/charts/relationship-plot';
import {getRelationshipSeries, LinkedInspector, type LinkedInspectorProps} from '../src/inspection';
import {summarizeBoxPlot} from '../src/statistics/descriptive';
import {getPlaybackWindow, TimeBrush} from '../src/temporal';

const inspector: LinkedInspectorProps = {
  columns: [
    {key: 'Area', values: [1, 900, 3, NaN, 5, 7]},
    {key: 'Population', values: [12, 10, 8, 6, 4, NaN]}
  ],
  field: 'Area',
  rows: [4, 0, 3, 2, 5],
  colors: ['red', 'green', 'blue'],
  breaks: [3, 5],
  range: [1, 7],
  selected: 4,
  labels: ['A', 'B', 'C', 'D', 'E', 'F'],
  onSelect: vi.fn(),
  onHover: vi.fn(),
  onRangeChange: vi.fn()
};

test('filtered relationships retain original IDs and classify threshold values in the upper class', () => {
  const {horizontal, fills} = getRelationshipSeries(inspector.columns[0].values, inspector);
  const {points, fit} = getRelationship(horizontal, inspector.columns[1].values);
  expect(points.map(point => point.index)).toEqual([0, 2, 4]);
  expect(points.map(point => fills[point.index])).toEqual(inspector.colors);
  expect(fit?.correlation).toBe(-1);
  expect(horizontal[1]).toBeNaN();
  expect(inspector.columns[0].values[1]).toBe(900);
});

test('the histogram and statistics use only finite observations from visible rows', () => {
  const markup = renderToStaticMarkup(createElement(LinkedInspector, inspector));
  expect(markup).toContain('5 rows');
  expect(markup).toContain('aria-label="Area"');
  expect(markup).toContain('Clear filter');
  expect(markup).toContain('<dt>Count</dt><dd title="4">4</dd>');
  expect(markup).toContain('<dt>Missing</dt><dd title="1">1</dd>');
  expect(markup).toContain('<dt>IQR</dt><dd title="3">3</dd>');
  expect(markup).toContain('<dt>Mean</dt><dd title="4">4</dd>');
  expect(markup).toContain('<dt>Maximum</dt><dd title="7">7</dd>');
  expect(markup).not.toContain('900');
  expect(markup.match(/role="tab"/g)).toHaveLength(3);
});

test('box plot names its whiskers and exposes inclusive outlier filters as toggle buttons', () => {
  const props = {
    label: 'Area',
    summary: summarizeBoxPlot([1, 1, 2, 3, NaN, 90]),
    range: [90, 90] as const,
    onRangeChange: vi.fn()
  };
  const markup = renderToStaticMarkup(createElement(BoxPlot, props));
  expect(markup).toContain('role="img" aria-label="Area. Lower whisker 1.');
  expect(markup).toContain('Median 2. Third quartile 3. Upper whisker 3.');
  expect(markup.match(/aria-pressed="false"/g)).toHaveLength(4);
  expect(markup).toMatch(/aria-pressed="true"[^>]*><span>High outliers \(1\)/);
  const offset = 1e15;
  const precise = renderToStaticMarkup(
    createElement(BoxPlot, {...props, summary: summarizeBoxPlot([offset, offset + 4])})
  );
  expect(precise).toContain(`First quartile ${offset + 1}. Median ${offset + 2}.`);
  const empty = renderToStaticMarkup(
    createElement(BoxPlot, {...props, summary: summarizeBoxPlot([NaN])})
  );
  expect(empty).toContain('No finite values');
  expect(empty).not.toMatch(/button|NaN|Infinity/);
  expect(props.onRangeChange).not.toHaveBeenCalled();
});

test('relationship details use complete pairs, named points and a single keyboard stop', () => {
  const props = {
    xLabel: 'Area',
    yLabel: 'Population',
    xValues: [NaN, 2, 3],
    yValues: [900, 6, 4],
    labels: inspector.labels,
    colors: inspector.colors,
    selected: 2,
    onSelect: vi.fn(),
    showStatistics: true
  };
  const markup = renderToStaticMarkup(createElement(RelationshipPlot, props));
  expect(markup).toContain('Spearman ρ <strong>-1</strong>');
  expect(markup).toContain('Slope <strong>-2</strong>');
  expect(markup).toContain('R² <strong>1</strong>');
  expect(markup).toContain(
    'aria-pressed="true" aria-label="C, Area: 3, Population: 4" tabindex="0"'
  );
  expect(markup.match(/tabindex="0"/g)).toHaveLength(1);
  expect(markup).not.toContain('900');
  const empty = renderToStaticMarkup(createElement(RelationshipPlot, {...props, yValues: []}));
  expect(empty).toContain('No finite pairs');
  expect(empty).toContain('Correlation requires');
  expect(empty).not.toMatch(/NaN|Infinity|role="button"/);
});

test('empty filters are recoverable and missing fields render safely', () => {
  const empty = renderToStaticMarkup(createElement(LinkedInspector, {...inspector, rows: []}));
  expect(empty).toContain('Clear filter');
  expect(empty).toContain('No finite values');
  expect(empty).not.toMatch(/NaN|Infinity/);
  const missing = renderToStaticMarkup(createElement(LinkedInspector, {...inspector, columns: []}));
  expect(missing).toContain('Choose a numeric field');
});

test('playback honors inclusive windows, irregular steps, resizing, final frame and replay', () => {
  const steps = [-2, 0, 1, 9, 12] as const;
  expect(getPlaybackWindow(steps, null).advance()).toEqual([-2, -2]);
  expect(getPlaybackWindow(steps, [-1, 3]).advance()).toEqual([1, 9]);
  expect(getPlaybackWindow(steps, [1, 9]).advance()).toEqual([9, 12]);
  expect(getPlaybackWindow(steps, [9, 12]).advance()).toEqual([-2, 0]);
  expect(getPlaybackWindow(steps, [9, 12]).resize(3)).toEqual([1, 12]);
  expect(getPlaybackWindow(steps, [0, 0]).advance()).toEqual([1, 1]);
  expect(getPlaybackWindow(steps, [-2, 12]).advance()).toEqual([-2, -2]);
  expect(getPlaybackWindow([0], null).advance()).toBeNull();
  expect(getPlaybackWindow([], null).advance()).toBeNull();
  expect(getPlaybackWindow(steps, null).resize(2.5)).toEqual([-2, 0]);
  expect(() => getPlaybackWindow(steps, null).resize(NaN)).toThrow(/finite/);
});

test('the timeline groups repeated times and displays epoch milliseconds in UTC only for dates', () => {
  const props = {
    values: [86400000, 0, NaN, 0, Infinity],
    range: [0, 86400000] as const,
    onChange: vi.fn(),
    dates: true
  };
  const dates = renderToStaticMarkup(createElement(TimeBrush, props));
  expect(dates).toContain('1970-01-01 – 1970-01-02');
  expect(dates).toContain('2 steps');
  expect(dates).toContain('2 values');
  const numeric = renderToStaticMarkup(createElement(TimeBrush, {...props, dates: false}));
  expect(numeric).toContain('0 – 86400000');
  expect(numeric).not.toContain('1970');
  const empty = renderToStaticMarkup(
    createElement(TimeBrush, {...props, values: [NaN, Infinity, 1e20], range: null})
  );
  expect(empty).toContain('No finite values');
  expect(empty).not.toMatch(/Invalid Date|NaN|Infinity/);
});
