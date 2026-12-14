// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {LinkedInspector, type LinkedInspectorProps} from '../src/inspection';

test('keyboard inspection links visible neighbors and outlier filters to original rows', () => {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  const props: LinkedInspectorProps<Float64Array> = {
    columns: [
      {key: 'Area', values: Float64Array.of(1, 900, 1, 2, 3, 90)},
      {key: 'Population', values: Float64Array.of(6, 5, 4, 3, 2, 1)}
    ],
    field: 'Area',
    labels: ['North', 'Hidden', 'South', 'East', 'West', 'Island'],
    rows: [5, 4, 3, 2, 0],
    colors: ['red', 'blue'],
    breaks: [3],
    selected: null,
    range: null,
    onSelect: vi.fn(),
    onHover: vi.fn(),
    onRangeChange: vi.fn(),
    spatialWeights: {
      offsets: [0, 2, 2, 3, 4, 5, 5],
      neighbors: [1, 4, 3, 0, 2]
    }
  };
  function press(element: Element, key: string) {
    flushSync(() => {
      element.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true, cancelable: true}));
    });
  }
  try {
    flushSync(() => root.render(createElement(LinkedInspector, props)));
    const tabs = container.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    press(tabs[0], 'ArrowRight');
    expect(document.activeElement).toBe(tabs[1]);
    const comparison = container.querySelector('select')!;
    comparison.selectedIndex = 1;
    flushSync(() => {
      comparison.dispatchEvent(new Event('change', {bubbles: true}));
    });
    const points = container.querySelectorAll<SVGCircleElement>('circle[role="button"]');
    expect(points).toHaveLength(4);
    expect(points[0].getAttribute('aria-label')).toBe('North, Area: 1, Neighbor mean of Area: 3');
    press(points[0], 'ArrowRight');
    expect(document.activeElement).toBe(points[1]);
    expect(props.onHover).toHaveBeenLastCalledWith(2);
    press(points[1], 'Enter');
    expect(props.onSelect).toHaveBeenLastCalledWith(2);
    press(tabs[1], 'End');
    expect(props.onHover).toHaveBeenLastCalledWith(null);
    expect(document.activeElement).toBe(tabs[2]);
    const outliers = container.querySelectorAll<HTMLButtonElement>('[role="tabpanel"] button');
    expect(outliers[4].textContent).toContain('High outliers (1)');
    flushSync(() => outliers[4].click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith([90, 90]);
    flushSync(() =>
      root.render(createElement(LinkedInspector, {...props, range: [90, 90] as const}))
    );
    const pressed = container.querySelector<HTMLButtonElement>('button[aria-pressed="true"]')!;
    flushSync(() => pressed.click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith(null);
    press(tabs[2], 'Home');
    expect(document.activeElement).toBe(tabs[0]);
  } finally {
    root.unmount();
    container.remove();
  }
});
