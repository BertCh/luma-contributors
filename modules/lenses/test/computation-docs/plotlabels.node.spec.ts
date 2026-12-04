// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {RunBuffer} from '../../../../website/src/gpu/runs/define-run';
import {createProbitMarginalAxes} from '../../../../website/src/gpu/runs/entries/regression-weights/probit-regression';
import {
  drawCoefficientPanel,
  LAG_COEFFICIENT_NAMES
} from '../../../../website/src/gpu/runs/entries/regression-weights/shared/regression';
import {getRunPosterLayout} from '../../../../website/src/gpu/runs/text/display';
import {FONT_METRICS} from '../../../../website/src/gpu/runs/text/font-metrics';
import {createBarValueLabels} from '../../../../website/src/gpu/runs/text/index';
import {createChartAxes} from '../../../../website/src/gpu/runs/text/labels';
import {
  getTextScale,
  layoutText,
  measureText,
  type RunLabel,
  type TextPalette
} from '../../../../website/src/gpu/runs/text/text-layout';
import {
  BASE_GLYPHS,
  LOG_RANGE,
  LOG_RECTANGLE,
  LOG_REFERENCE_POSITION,
  LOG_X_POSITIONS,
  LOG_Y_POSITIONS
} from './plotlabels-reference';

const PALETTE: TextPalette = {
  ink: [1, 1, 1],
  muted: [0.5, 0.5, 0.5],
  background: [0, 0, 0],
  categories: [[0, 0, 1]]
};

function layoutLabel(text: string, glyphColors?: RunLabel['glyphColors']) {
  return layoutText(
    {labels: [{text, glyphColors, at: [20, 20], anchor: 'left'}]},
    {width: 140, height: 50, toPixel: (x, y) => [x, y]},
    1,
    PALETTE,
    0.5
  );
}

test('caret and apostrophe use their own atlas cells and old metrics are bit-identical', () => {
  for (const glyph of BASE_GLYPHS) {
    expect(FONT_METRICS.glyphs.find(row => row[0] === glyph[0])).toEqual(glyph);
  }
  const {instances, instanceCount} = layoutLabel("^'A2");
  expect(instanceCount).toBe(8);
  expect(Array.from(instances.subarray(8, 12))).toEqual([190, 156, 22, 18]);
  expect(Array.from(instances.subarray(28, 32))).toEqual([128, 156, 16, 19]);
  expect(layoutLabel('’').instances).toEqual(layoutLabel("'").instances);
  expect(measureText("^'A2")).toBe(0.5 + 0.278 + 0.667 + 0.5);
});

test('superscript two draws one scaled quad with the existing digit cell and a lifted baseline', () => {
  const ordinary = layoutLabel('A 2');
  const raised = layoutLabel('A ²');
  expect(raised.instanceCount).toBe(4);
  expect(raised.instances.subarray(0, 20)).toEqual(ordinary.instances.subarray(0, 20));
  expect(Array.from(raised.instances.subarray(28, 32))).toEqual([413, 38, 23, 30]);
  // The digit's 30-texel cell is 12.5 px tall at 10 px per 24-texel em, then scaled to 70%.
  expect(raised.instances[27]).toBe(8.75);
  // Recover the baseline by adding the atlas quad-top offset back in device pixels.
  expect(ordinary.instances[25] + 9.479 - (raised.instances[25] + 0.9479 * 7)).toBeCloseTo(2.5, 5);
  expect(measureText('²')).toBe(0.35);
});

test('colours follow Unicode code points through spaces, fallback glyphs and expansions', () => {
  const red = [1, 0, 0] as const;
  const green = [0, 1, 0] as const;
  const normal = layoutLabel('💡 ³’');
  const colored = layoutLabel('💡 ³’', [red, null, green]);
  expect(colored.instanceCount).toBe(8);
  const expectedColors = [red, green, green, PALETTE.ink];
  for (let index = 0; index < 8; index++) {
    const offset = index * 20;
    expect(colored.instances.subarray(offset, offset + 16)).toEqual(
      normal.instances.subarray(offset, offset + 16)
    );
    expect(Array.from(colored.instances.subarray(offset + 16, offset + 20))).toEqual([
      ...expectedColors[index % 4],
      0.5
    ]);
  }
});

test('log ticks, grids and references align to powers in data units', () => {
  const axes = createChartAxes({
    rectangle: LOG_RECTANGLE,
    x: {range: LOG_RANGE, scale: 'log2', ticks: [0, 1, 2, 8, 64, 65], grid: true},
    y: {range: LOG_RANGE, scale: 'log2', ticks: [1, 8, 32, 64, NaN]},
    references: [{value: 4, label: 'reference'}, {value: -1}, {value: Infinity}]
  });
  const labels = axes.labels ?? [];
  expect(labels.map(label => label.text)).toEqual([
    '1',
    '2',
    '8',
    '64',
    '1',
    '8',
    '32',
    '64',
    'reference'
  ]);
  LOG_X_POSITIONS.forEach((position, index) => {
    expect(labels[index].at[0]).toBeCloseTo(position, 10);
    expect(axes.grid.rules?.[index].from[0]).toBeCloseTo(position, 10);
  });
  LOG_Y_POSITIONS.forEach((position, index) => {
    expect(labels[index + 4].at[1]).toBeCloseTo(position, 10);
  });
  expect(labels[8].at[1]).toBeCloseTo(LOG_REFERENCE_POSITION, 10);
  expect(axes.rules).toHaveLength(6);
  expect(axes.rules?.[5].from[1]).toBeCloseTo(LOG_REFERENCE_POSITION, 10);
  expect(axes.grid.rules).toHaveLength(7);
});

test('log defaults and refusals cover narrow and extreme domains', () => {
  const rectangle = LOG_RECTANGLE;
  const defaults = createChartAxes({rectangle, x: {range: [0.0001, 0.1], scale: 'log10'}});
  expect(defaults.labels?.map(label => label.text)).toEqual(['10^−4', '0.001', '0.01', '0.1']);
  const narrow = createChartAxes({rectangle, x: {range: [10, 10.00001], scale: 'log10'}});
  expect(narrow.labels?.map(label => label.at[0])).toEqual([32, 224]);
  for (const range of [
    [10, 10.000001],
    [1, 1 + Number.EPSILON]
  ] as const) {
    expect(() => createChartAxes({rectangle, x: {range, scale: 'log10'}})).toThrow(
      'createChartAxes x.range must span at least 1e-12 after the float32 log transform'
    );
  }
  const wide = createChartAxes({
    rectangle,
    x: {
      range: [1e-300, 1e300],
      scale: 'log10',
      ticks: [1],
      format: (value, step) => `${value}/${step}`
    }
  });
  expect(wide.labels?.[0].at[0]).toBeCloseTo(128, 10);
  expect(wide.labels?.[0].text).toBe('1/0');
  for (const range of [
    [0, 1],
    [-1, 1],
    [1, 1],
    [2, 1],
    [1, Infinity],
    [NaN, 10]
  ] as const) {
    expect(() => createChartAxes({rectangle, x: {range, scale: 'log10'}})).toThrow(
      'createChartAxes x.range must be finite, positive and increasing for a log axis'
    );
  }
  for (const ticks of [0, 1.5, NaN, Infinity]) {
    expect(() => createChartAxes({rectangle, y: {range: LOG_RANGE, scale: 'log2', ticks}})).toThrow(
      'createChartAxes y.ticks must be a positive safe integer count for a log axis'
    );
  }
});

test('linear placement keeps its existing coordinate convention', () => {
  const axes = createChartAxes({rectangle: LOG_RECTANGLE, x: {range: [0, 10], ticks: [0, 5, 10]}});
  expect(axes.labels?.map(label => [label.text, ...label.at])).toEqual([
    ['0', 32, 32],
    ['5', 128, 32],
    ['10', 224, 32]
  ]);
});

test('the public bar-label helper places a finite value at the end of its bar', () => {
  const {labels} = createBarValueLabels({
    rectangle: [10, 20, 50, 100],
    range: [0, 8],
    values: Float32Array.of(6)
  });
  // The single bar is centered at x = 30 and reaches three quarters of the plot height.
  expect(labels).toEqual([
    {text: '6', at: [30, 80], anchor: 'bottom', offset: [0, 2], role: 'value', group: 'bar-values'}
  ]);
});

test('the capture harness uses the intended text scale for each poster destination', () => {
  const defaultLayout = getRunPosterLayout('1')!;
  expect(defaultLayout.displayWidth).toBe(265);
  expect(getTextScale(960, defaultLayout.displayWidth) * (111 / 960)).toBeCloseTo(111 / 265, 10);
  expect(getRunPosterLayout(null)).toBeUndefined();
  for (const [size, width, aspectRatio, expectedScale] of [
    ['compact', 111, 16 / 10, 0.85],
    ['card', 265, 16 / 9, 1],
    ['hero', 887, 16 / 9, 1.45]
  ] as const) {
    const layout = getRunPosterLayout(size)!;
    expect(layout).toEqual({displayWidth: width, aspectRatio});
    const posterScale = getTextScale(960, layout.displayWidth) * (width / 960);
    const liveScale = getTextScale(width * 2, width) / 2;
    expect(posterScale).toBeCloseTo(expectedScale, 10);
    expect(posterScale).toBeCloseTo(liveScale, 10);
  }
});

test('the probit marginal effects label half-unit ticks in their actual plot', () => {
  const axes = createProbitMarginalAxes({width: 265 / 166, height: 1});
  const labels = axes.labels?.filter(label => label.group === 'y-ticks') ?? [];
  expect(labels.map(label => label.text)).toEqual(['−0.5', '0.0', '0.5']);
  expect(labels[0].at[1]).toBeCloseTo(0.08 + 0.26 / 6, 10);
  expect(labels[1].at[1]).toBeCloseTo(0.21, 10);
  expect(labels[2].at[1]).toBeCloseTo(0.34 - 0.26 / 6, 10);
});

test('the four-coefficient panel places both rows of names and its standard-error title', () => {
  const width = 265;
  const height = 166;
  // Draw descriptors only carry buffer identities. No GPU reads or writes take place in layout.
  const buffer = {format: 'float32', length: 4} as RunBuffer<'float32'>;
  const layers = drawCoefficientPanel(
    {
      estimates: buffer,
      standardErrors: buffer,
      positions: buffer,
      truth: buffer,
      zeros: buffer,
      names: LAG_COEFFICIENT_NAMES
    },
    {world: {width: width / height, height: 1}}
  );
  const foreground = layers.filter(layer => layer.layer === 'text' && layer.labels?.length);
  expect(foreground).toHaveLength(1);
  const text = foreground[0];
  if (text.layer !== 'text') throw new Error('Expected chart foreground text');
  const viewport = {
    width,
    height,
    toPixel: (x: number, y: number) => [x * height, (1 - y) * height] as const
  };
  const layout = layoutText(text, viewport, getTextScale(width, width), PALETTE);
  expect(layout.placed).toContain('Std. error');
  for (const name of LAG_COEFFICIENT_NAMES) {
    expect(layout.placed.filter(label => label === name)).toHaveLength(2);
  }
  expect(
    new Set(text.labels?.filter(label => label.text === 'x1').map(label => label.group)).size
  ).toBe(2);
});

test('a 111-pixel live card keeps the log labels and evenly thins crowded ticks', () => {
  const width = 111;
  const height = 69;
  const labels = createChartAxes({
    rectangle: [10, 25, 101, 55],
    x: {range: [0.001, 1], scale: 'log10', ticks: [0.001, 0.002, 0.01, 0.02, 0.1, 0.2, 1]}
  });
  const layout = layoutText(
    labels,
    {width, height, toPixel: (x, y) => [x, height - y]},
    getTextScale(width, width),
    PALETTE
  );
  expect(layout.placed).toEqual(['0.001', '0.01', '0.1', '1']);
  expect(layout.dropped).toEqual(['0.002', '0.02', '0.2']);
});
