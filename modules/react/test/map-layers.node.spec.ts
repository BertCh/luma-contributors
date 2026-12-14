// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, type ComponentProps} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import * as distribution from '../src/charts/distribution';
import type {MapFeature} from '../src/map/features';
import {createMapStyle, getMapEncoding, LayerManager, StyleEditor} from '../src/map/layers';
import {getTransform, type Coordinate} from '../src/map/projection';
import {drawHighlight, pickRow, renderMap} from '../src/map/render';

test('equal intervals include their lower tick and preserve missing feature positions', () => {
  const style = {...createMapStyle('height'), method: 'equal' as const, classes: 2};
  const encoding = getMapEncoding(style, [10, NaN, 0, 5, Infinity, 4, -Infinity]);
  expect(encoding.breaks).toEqual([5]);
  expect(encoding.colors).toHaveLength(2);
  expect(encoding.categories).toEqual([1, 2, 0, 1, 2, 0, 2]);
  expect(encoding.classes).toEqual([
    {label: '0 – <5', color: encoding.colors[0], count: 2},
    {label: '5 – 10', color: encoding.colors[1], count: 2},
    {label: 'No data', color: '#acb5c3', count: 3}
  ]);
  expect(encoding.fills).toEqual(encoding.categories.map(index => encoding.classes[index].color));
});

test('signed fields keep zero at the palette midpoint even with skewed values', () => {
  const style = {
    ...createMapStyle('score'),
    method: 'symmetric' as const,
    palette: 'Diverging',
    classes: 5
  };
  const result = getMapEncoding(style, [-1, 0, 2, 5, NaN]);
  expect(result.categories).toEqual([2, 2, 3, 4, 5]);
  expect(result.classes[0].label).toBe('-5 – <-3');
  expect(result.classes[2].color).toBe('#fff6df');
  expect(getMapEncoding(style, [NaN]).classes).toHaveLength(1);
  expect(getMapEncoding(style, [0]).breaks).toEqual([]);
});

test('natural breaks resample the palette to distinct values and reverse only the colors', () => {
  const style = {...createMapStyle('score'), method: 'natural' as const};
  const values = [1, 20, 4, 4, NaN];
  const forward = getMapEncoding(style, values);
  const reversed = getMapEncoding({...style, reversed: true}, values);
  expect(forward.breaks).toEqual([4, 20]);
  expect(forward.classes.map(item => item.count)).toEqual([1, 2, 1, 1]);
  expect(forward.classes[2].label).toBe('20');
  expect(reversed.colors).toEqual([...forward.colors].reverse());
  expect(reversed.categories).toEqual(forward.categories);
  expect(reversed.fills.at(-1)).toBe(forward.fills.at(-1));
});

test('tied quantiles collapse and narrow ranges keep distinct tick labels', () => {
  const style = {...createMapStyle('rate'), classes: 4};
  const tied = getMapEncoding(style, [0, 0, 1, 1, 1, 1, 2, 2, 3]);
  expect(tied.breaks).toEqual([1, 2]);
  expect(tied.classes.map(item => item.count)).toEqual([2, 4, 3]);
  const close = getMapEncoding({...style, classes: 2}, [1000001, 1000002, 1000003]);
  expect(close.classes[0].label).toBe('1000001 – <1000002');
});

test('empty, all-missing and constant fields do not invent numeric ranges', () => {
  const style = createMapStyle('rate');
  expect(getMapEncoding(style, []).classes).toEqual([]);
  const missing = getMapEncoding(style, [NaN, Infinity]);
  expect(missing.classes).toEqual([{label: 'No data', color: '#acb5c3', count: 2}]);
  expect(missing.categories).toEqual([0, 0]);
  const constant = getMapEncoding(style, [0, 0]);
  expect(constant.breaks).toEqual([]);
  expect(constant.classes).toEqual([{label: '0', color: constant.colors[0], count: 2}]);
});

test('solid color applies to every feature independently of attribute values', () => {
  const color = '#01af60';
  expect(getMapEncoding({...createMapStyle(), color}, [NaN, 42])).toEqual({
    colors: [color],
    breaks: [],
    fills: [color, color],
    categories: [0, 0],
    classes: [{label: 'All features', color, count: 2}]
  });
});

test('layer rows preserve top-first order and disable movement beyond either end', () => {
  const style = createMapStyle();
  const markup = renderToStaticMarkup(
    createElement(LayerManager, {
      layers: [
        {id: 'a', name: 'Stops', kind: 'point', count: 1200, visible: true, style},
        {id: 'b', name: 'Routes', kind: 'line', count: 1, visible: false, style}
      ],
      active: 'a',
      onSelect: vi.fn(),
      onToggle: vi.fn(),
      onMove: vi.fn(),
      onFit: vi.fn(),
      onRemove: vi.fn()
    })
  );
  expect(markup).toMatch(/Hide Stops.*1,200 points.*Show Routes.*1 line/);
  expect(markup).toContain('title="Stops" aria-pressed="true"');
  expect(markup).toContain('aria-label="Move Stops up" disabled');
  expect(markup).toContain('aria-label="Move Routes down" disabled');
  expect(markup.match(/ disabled/g)).toHaveLength(2);
  expect(markup).toContain('aria-label="Zoom to Stops"');
  expect(markup).toContain('aria-label="Remove Routes"');
});

test('style controls follow the field and geometry type', () => {
  function render(kind: ComponentProps<typeof StyleEditor>['kind'], field = '') {
    return renderToStaticMarkup(
      createElement(StyleEditor, {
        style: createMapStyle(field),
        kind,
        fields: ['height'],
        onChange: vi.fn()
      })
    );
  }
  const point = render('point', 'height');
  expect(point).toMatch(/Classification.*Natural breaks.*Classes.*Color palette.*Reverse colors/);
  expect(point).toContain('min="0" max="1" step="0.01"');
  expect(point).toContain('Point radius');
  expect(point).not.toContain('Polygon outline');
  expect(render('line')).toContain('Line width');
  const polygon = render('polygon');
  expect(polygon).toContain('type="color"');
  expect(polygon).toContain('Polygon outline');
  expect(polygon).not.toMatch(/Classification|Line width|Point radius/);
  expect(render('mixed')).toMatch(/Radius .*width.*Polygon outline/);
});

test('legend inequalities agree with feature categories at rounded break and extent values', () => {
  const style = {...createMapStyle('height'), method: 'equal' as const, classes: 3};
  const values = [0, 3333, 3334, 10000.0001];
  const encoding = getMapEncoding(style, values);
  for (const [index, value] of values.entries()) {
    const category = encoding.categories[index];
    const [lower, upper] = encoding.classes[category].label.split(' – ');
    expect(value).toBeGreaterThanOrEqual(Number(lower));
    if (upper.startsWith('<')) expect(value).toBeLessThan(Number(upper.slice(1)));
    else expect(value).toBeLessThanOrEqual(Number(upper));
  }
});

test('palette changes reuse classifications and changes to values recompute them', () => {
  const getBreaks = vi.spyOn(distribution, 'getClassBreaks');
  try {
    const style = {...createMapStyle('height'), method: 'natural' as const};
    const values = [1, 2, 10, 20];
    const original = getMapEncoding(style, values);
    original.categories[0] = 100;
    original.breaks[0] = 100;
    const recolored = getMapEncoding({...style, palette: 'Viridis', reversed: true}, values);
    expect(getBreaks).toHaveBeenCalledTimes(1);
    expect(recolored.breaks).toEqual([2, 10, 20]);
    expect(recolored.categories).toEqual([0, 1, 2, 3]);
    expect(recolored.colors).not.toEqual(original.colors);
    values[0] = 3;
    expect(getMapEncoding(style, values).breaks).toEqual([3, 10, 20]);
    expect(getBreaks).toHaveBeenCalledTimes(2);
  } finally {
    getBreaks.mockRestore();
  }
});

test('standalone encodings and style panels enforce the project style limits', () => {
  const style = createMapStyle('height');
  for (const [change, error] of [
    [{classes: 1000}, /classes/i],
    [{classes: 2.5}, /classes/i],
    [{size: -1}, /size/i],
    [{size: Infinity}, /size/i],
    [{opacity: NaN}, /opacity/i],
    [{color: 'not-a-color'}, /color/i]
  ] as const) {
    expect(() => getMapEncoding({...style, ...change}, [0, 1])).toThrow(error);
  }
  expect(() =>
    renderToStaticMarkup(
      createElement(StyleEditor, {
        fields: ['height'],
        kind: 'point',
        style: {...style, classes: 1000},
        onChange: vi.fn()
      })
    )
  ).toThrow(/classes/i);
});

test('the style panel reserves the solid color option and diagnoses unnamed attributes', () => {
  const markup = renderToStaticMarkup(
    createElement(StyleEditor, {
      fields: ['', 'height'],
      kind: 'point',
      style: createMapStyle(),
      onChange: vi.fn()
    })
  );
  expect(markup.match(/<option value=""/g)).toHaveLength(1);
  expect(markup).toContain('Unnamed attributes are unavailable for map colors.');
  expect(markup).toContain('<option value="height">height</option>');
});

function mockCanvas() {
  const context = {
    arc: vi.fn(),
    beginPath: vi.fn(),
    clearRect: vi.fn(),
    clip: vi.fn(),
    fill: vi.fn(),
    fillRect: vi.fn(),
    fillText: vi.fn(),
    setTransform: vi.fn(),
    translate: vi.fn(),
    scale: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    resetTransform: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    rect: vi.fn(),
    stroke: vi.fn(),
    strokeText: vi.fn(),
    textAlign: 'start'
  };
  return {
    canvas: {width: 641, height: 501, getContext: () => context} as unknown as HTMLCanvasElement,
    context
  };
}

function pointFeature(coordinates: Coordinate): MapFeature {
  return {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates}};
}

test('Canvas queries candidate rows, keeps paint and pick order, and draws each split side once', () => {
  const {canvas, context} = mockCanvas();
  const buildPath = vi.fn();
  vi.stubGlobal('Path2D', buildPath);
  try {
    const camera = {longitude: 0, latitude: 0, zoom: 6};
    const size = {width: 640, height: 500};
    const transform = getTransform(camera, size);
    const offscreen: MapFeature = {
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'LineString',
        coordinates: [
          [124, 0],
          [125, 0]
        ]
      }
    };
    const features = [
      ...Array.from({length: 50}, (_, index) => pointFeature([index + 30, index])),
      offscreen,
      pointFeature([-4, 0]),
      pointFeature([4, 0]),
      pointFeature([4, 0])
    ];
    const included = new Set([51, 52, 53]);
    const checkMembership = vi.spyOn(included, 'has');
    const layer = {
      id: 'points',
      style: createMapStyle(),
      features,
      fills: [],
      comparison: [],
      included
    };

    expect(pickRow(canvas, layer, [0, 0], transform)).toBeNull();
    expect(checkMembership).not.toHaveBeenCalled();
    expect(pickRow(canvas, layer, transform.screen([4, 0]), transform)).toBe(53);
    included.delete(53);
    expect(pickRow(canvas, layer, transform.screen([4, 0]), transform)).toBe(52);
    renderMap(canvas, {
      camera,
      size,
      layers: [layer],
      split: 0.5,
      basemap: 'None',
      showGrid: false,
      showLabels: false
    });
    expect(buildPath).not.toHaveBeenCalled();
    expect(context.arc.mock.calls.map(call => call[0])).toEqual(
      [-4, 4, 4].map(longitude => (longitude + 180) / 360)
    );
    expect(context.setTransform.mock.calls[0]).toEqual([641 / 640, 0, 0, 501 / 500, 0, 0]);
    context.arc.mockClear();
    drawHighlight(canvas, layer, [53], camera, size);
    expect(context.arc).not.toHaveBeenCalled();
  } finally {
    vi.unstubAllGlobals();
  }
});

test('separate opaque points share a fill without batching overlapping marks', () => {
  const {canvas, context} = mockCanvas();
  const layer = {
    id: 'points',
    style: {...createMapStyle(), outline: false, opacity: 1},
    features: [-4, 0, 4, 4].map(longitude => pointFeature([longitude, 0])),
    fills: []
  };
  renderMap(canvas, {
    camera: {longitude: 0, latitude: 0, zoom: 6},
    size: {width: 640, height: 500},
    layers: [layer],
    basemap: 'None',
    showGrid: false,
    showLabels: false
  });
  expect(context.arc).toHaveBeenCalledTimes(4);
  expect(context.fill).toHaveBeenCalledTimes(2);
});

test('a new overlay refreshes reused feature arrays and length changes refresh the same overlay', () => {
  const {canvas, context} = mockCanvas();
  const camera = {longitude: 0, latitude: 0, zoom: 6};
  const size = {width: 640, height: 500};
  const transform = getTransform(camera, size);
  const features = [pointFeature([120, 0]), pointFeature([1, 0])];
  const layer = {id: 'points', style: createMapStyle(), features, fills: []};
  const props = {
    camera,
    size,
    layers: [layer],
    basemap: 'None' as const,
    showGrid: false,
    showLabels: false
  };
  renderMap(canvas, props);
  expect(context.arc).toHaveBeenCalledTimes(1);
  expect(pickRow(canvas, layer, transform.screen([0, 0]), transform)).toBeNull();

  features[0] = pointFeature([0, 0]);
  const replacement = {...layer};
  expect(pickRow(canvas, replacement, transform.screen([0, 0]), transform)).toBe(0);
  context.arc.mockClear();
  renderMap(canvas, {...props, layers: [replacement]});
  expect(context.arc).toHaveBeenCalledTimes(2);
  expect(pickRow(canvas, replacement, transform.screen([1, 0]), transform)).toBe(1);

  features.pop();
  context.arc.mockClear();
  renderMap(canvas, {...props, layers: [replacement]});
  expect(context.arc).toHaveBeenCalledTimes(1);
  expect(pickRow(canvas, replacement, transform.screen([1, 0]), transform)).toBeNull();
});

test('publishing a new map context refreshes a reused background array', () => {
  const {canvas, context} = mockCanvas();
  const land = [pointFeature([120, 0])];
  const props = {
    camera: {longitude: 0, latitude: 0, zoom: 6},
    size: {width: 640, height: 500},
    layers: [],
    context: {land},
    basemap: 'Light' as const,
    showGrid: false,
    showLabels: false
  };
  renderMap(canvas, props);
  expect(context.arc).not.toHaveBeenCalled();
  land[0] = pointFeature([0, 0]);
  renderMap(canvas, {...props, context: {land}});
  expect(context.arc).toHaveBeenCalledTimes(1);
});

test('redraws align grid labels consistently and offscreen place labels cannot hide visible ones', () => {
  const {canvas, context} = mockCanvas();
  const camera = {longitude: 0, latitude: 0, zoom: 6};
  const size = {width: 640, height: 500};
  const {world} = getTransform(camera, size);
  const gridAlignment: string[] = [];
  context.fillText.mockImplementation((label: string) => {
    if (label.endsWith('°')) gridAlignment.push(context.textAlign);
  });
  const props = {
    camera,
    size,
    layers: [],
    basemap: 'Light' as const,
    showGrid: true,
    showLabels: true,
    context: {
      labels: [
        {name: 'Offscreen', point: world([-1, 180])},
        {name: 'Visible', point: world([12, 180])}
      ]
    }
  };
  renderMap(canvas, props);
  renderMap(canvas, props);
  expect(gridAlignment.length).toBeGreaterThan(0);
  expect(new Set(gridAlignment)).toEqual(new Set(['start']));
  expect(context.strokeText.mock.calls.map(call => call[0])).toEqual(['Visible', 'Visible']);
});

test('Canvas rendering, highlighting and picking tolerate an unavailable 2D context', () => {
  const canvas = {getContext: () => null} as unknown as HTMLCanvasElement;
  const camera = {longitude: 0, latitude: 0, zoom: 6};
  const size = {width: 640, height: 500};
  const layer = {
    id: 'points',
    style: createMapStyle(),
    features: [pointFeature([0, 0])],
    fills: []
  };
  renderMap(canvas, {
    camera,
    size,
    layers: [layer],
    basemap: 'None',
    showGrid: false,
    showLabels: false
  });
  drawHighlight(canvas, layer, [0], camera, size);
  expect(pickRow(canvas, layer, [320, 250], getTransform(camera, size))).toBeNull();
});
