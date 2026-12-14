// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, useState} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import type {DistributionRange} from '../src/charts/distribution';
import {RelationshipPlot, type RelationshipPlotProps} from '../src/charts/relationship-plot';
import {LinkedInspector, type LinkedInspectorProps} from '../src/inspection';
import {useRelationshipLag} from '../src/inspection/relationship-lag';
import {TimeBrush} from '../src/temporal';
import {createLayer, filterRows, resolveWorkspaceTimeRange} from '../src/workspace/session';

vi.mock('../src/inspection/relationship-lag', {spy: true});

const {renderMarks, summarizeBoxPlotSize} = vi.hoisted(() => ({
  renderMarks: vi.fn(),
  summarizeBoxPlotSize: vi.fn()
}));

vi.mock('react', async importOriginal => {
  const react = await importOriginal<typeof import('react')>();
  return {
    ...react,
    memo(
      component: React.FunctionComponent<Record<string, unknown>>,
      compare?: (previous: Record<string, unknown>, next: Record<string, unknown>) => boolean
    ) {
      if (component.name !== 'RelationshipMarks') return react.memo(component, compare);
      // Measure execution of the static group, independently of its mark labels.
      return react.memo(function MeasuredRelationshipMarks(props) {
        renderMarks();
        return react.createElement(component, props);
      }, compare);
    }
  };
});

vi.mock('../src/statistics/descriptive', async importOriginal => {
  const descriptive = await importOriginal<typeof import('../src/statistics/descriptive')>();
  return {
    ...descriptive,
    summarizeBoxPlot(values: ArrayLike<number>) {
      summarizeBoxPlotSize(values.length);
      return descriptive.summarizeBoxPlot(values);
    }
  };
});

function mount() {
  const container = document.createElement('div');
  container.style.width = '280px';
  document.body.appendChild(container);
  const root = createRoot(container);
  return {
    container,
    render: (element: React.ReactNode) => flushSync(() => root.render(element)),
    close() {
      root.unmount();
      container.remove();
    }
  };
}

function point(container: HTMLElement, row: number) {
  return container.querySelector<SVGCircleElement>(`circle[aria-label^="Row ${row},"]`)!;
}

function hover(element: SVGCircleElement, pointerType = 'mouse') {
  flushSync(() => {
    element.dispatchEvent(new PointerEvent('pointerover', {bubbles: true, pointerType}));
  });
}

function press(element: Element, key: string, shiftKey = false) {
  const event = new KeyboardEvent('keydown', {key, shiftKey, bubbles: true, cancelable: true});
  flushSync(() => element.dispatchEvent(event));
  return event.defaultPrevented;
}

function createInspectorProps(values: number[]): LinkedInspectorProps<number[]> {
  return {
    columns: [
      {key: 'Area', values},
      {key: 'Population', values: values.map(value => value * 2)}
    ],
    rows: values.map((_, row) => row),
    field: 'Area',
    labels: [],
    colors: ['blue'],
    breaks: [],
    selected: null,
    range: null,
    onSelect: vi.fn(),
    onHover: vi.fn(),
    onRangeChange: vi.fn()
  };
}

function ControlledInspector({
  props,
  freshReferenceRows = false
}: {
  props: LinkedInspectorProps<number[]>;
  freshReferenceRows?: boolean;
}) {
  const [range, setRange] = useState<DistributionRange | null>(props.range);
  const values = props.columns[0].values;
  const rows = range
    ? props.rows.filter(row => values[row] >= range[0] && values[row] <= range[1])
    : props.rows;
  return createElement(LinkedInspector, {
    ...props,
    rowsWithoutRange: freshReferenceRows ? [...props.rows] : props.rowsWithoutRange,
    rows,
    range,
    onRangeChange(next) {
      props.onRangeChange(next);
      setRange(next);
    }
  });
}

test.each([
  false,
  true
])('repeated Shift+Right grows a linked brush (explicit reference rows: %s)', explicitRows => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 576}, (_, index) => index));
    view.render(createElement(ControlledInspector, {props, freshReferenceRows: explicitRows}));

    const first = view.container.querySelector<SVGRectElement>('rect[role="button"]')!;
    flushSync(() => first.focus());
    press(first, 'ArrowRight', true);
    expect(props.onRangeChange).toHaveBeenLastCalledWith([0, 47]);
    press(document.activeElement!, 'ArrowRight', true);
    expect(props.onRangeChange).toHaveBeenLastCalledWith([0, 71]);
    expect(view.container.querySelector('dl dd')?.textContent).toBe('72');
  } finally {
    view.close();
  }
});

test('four independently committed asynchronous ranges retain their keyboard anchor', async () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 65536}, (_, index) => index));
    let pending: Promise<void> | undefined;
    let visible = props.rows;
    let range: DistributionRange | null = null;
    const onRangeChange = vi.fn((next: DistributionRange | null) => {
      pending = Promise.resolve().then(() => {
        range = next;
        visible = next ? props.rows.filter(row => row >= next[0] && row <= next[1]) : props.rows;
        render();
      });
    });
    function render() {
      view.render(createElement(LinkedInspector, {...props, rows: visible, range, onRangeChange}));
    }
    render();
    const first = view.container.querySelector<SVGRectElement>('rect[role="button"]')!;
    flushSync(() => first.focus());
    for (const upper of [5461, 8191, 10922, 13653]) {
      const previous = view.container.querySelector('dl dd')?.textContent;
      press(document.activeElement!, 'ArrowRight', true);
      expect(onRangeChange).toHaveBeenLastCalledWith([0, upper]);
      expect(view.container.querySelector('dl dd')?.textContent).toBe(previous);
      await pending;
      expect(view.container.querySelector('dl dd')?.textContent).toBe(
        (upper + 1).toLocaleString('en-US')
      );
    }
  } finally {
    view.close();
  }
});

test('a new source resets the keyboard anchor even when bin boundaries coincide', () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 576}, (_, index) => index));
    props.rowsWithoutRange = props.rows;
    view.render(createElement(LinkedInspector, props));
    const first = view.container.querySelector<SVGRectElement>('rect[role="button"]')!;
    flushSync(() => first.focus());
    press(first, 'ArrowRight', true);
    expect(props.onRangeChange).toHaveBeenLastCalledWith([0, 47]);
    view.render(
      createElement(LinkedInspector, {
        ...props,
        columns: props.columns.map(column => ({...column, values: [...column.values]}))
      })
    );
    press(document.activeElement!, 'ArrowRight', true);
    expect(props.onRangeChange).toHaveBeenLastCalledWith([24, 71]);
  } finally {
    view.close();
  }
});

test('the histogram reflects other filters while keeping the active range', () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 576}, (_, index) => index));
    const range = [0, 47] as const;
    const visible = props.rows.slice(0, 48);
    view.render(
      createElement(LinkedInspector, {...props, rows: visible, rowsWithoutRange: props.rows, range})
    );
    const bins = view.container.querySelectorAll('rect[role="button"]');
    expect(bins[0].getAttribute('aria-label')).toMatch(/24 values$/);
    expect(bins[1].getAttribute('aria-label')).toMatch(/24 values$/);
    const oddRows = props.rows.filter(row => row % 2 === 1);
    const oddVisible = visible.filter(row => row % 2 === 1);
    view.render(
      createElement(LinkedInspector, {...props, rows: oddVisible, rowsWithoutRange: oddRows, range})
    );
    expect(bins[0].getAttribute('aria-label')).toMatch(/12 values$/);
    expect(bins[1].getAttribute('aria-label')).toMatch(/12 values$/);
    expect(view.container.querySelector('dl dd')?.textContent).toBe('24');
  } finally {
    view.close();
  }
});

test('a default histogram brush starts at an exact integer boundary', () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 109}, (_, value) => value));
    view.render(createElement(LinkedInspector, props));
    const bins = view.container.querySelectorAll<SVGRectElement>('rect[role="button"]');
    expect(bins[13].getAttribute('aria-label')).toBe('58.5 to under 63: 4 values');
    expect(bins[14].getAttribute('aria-label')).toBe('63 to under 67.5: 5 values');
    press(bins[14], 'Enter');
    expect(props.onRangeChange).toHaveBeenLastCalledWith([63, 67]);
  } finally {
    view.close();
  }
});

test('a restored float32 brush presses its maximum bin and toggles off', () => {
  const view = mount();
  try {
    const values = Float32Array.of(0.5, 0.6, 0.7);
    const props = createInspectorProps(Array.from(values));
    view.render(
      createElement(LinkedInspector, {
        ...props,
        columns: [{key: 'Area', values: Array.from(values)}],
        range: [0.7, 0.7],
        rows: [2],
        rowsWithoutRange: props.rows
      })
    );
    const last = [...view.container.querySelectorAll<SVGRectElement>('rect[role="button"]')].at(
      -1
    )!;
    expect(last.getAttribute('aria-pressed')).toBe('true');
    press(last, 'Enter');
    expect(props.onRangeChange).toHaveBeenLastCalledWith(null);
  } finally {
    view.close();
  }
});

test('an active quartile retains its original range and can be toggled off', () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 9}, (_, index) => index));
    view.render(createElement(ControlledInspector, {props}));
    const tabs = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    flushSync(() => tabs[2].click());

    const firstQuartile = view.container.querySelector<HTMLButtonElement>(
      '[role="tabpanel"] button'
    )!;
    flushSync(() => firstQuartile.click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith([0, 2]);
    expect(view.container.querySelector('dl dd')?.textContent).toBe('3');
    expect(firstQuartile.getAttribute('aria-pressed')).toBe('true');
    flushSync(() => firstQuartile.click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith(null);
  } finally {
    view.close();
  }
});

test('only the Escape that clears a histogram range is consumed', () => {
  const view = mount();
  try {
    const props = createInspectorProps([0, 1, 2, 3]);
    props.range = [0, 2];
    props.rowsWithoutRange = props.rows;
    view.render(createElement(ControlledInspector, {props}));
    const bin = view.container.querySelector<SVGRectElement>('rect[role="button"]')!;
    flushSync(() => bin.focus());

    expect(press(bin, 'Escape')).toBe(true);
    expect(props.onRangeChange).toHaveBeenCalledExactlyOnceWith(null);
    expect(document.activeElement).toBe(bin);
    expect(press(bin, 'Escape')).toBe(false);
    expect(props.onRangeChange).toHaveBeenCalledTimes(1);
  } finally {
    view.close();
  }
});

test.each([
  'inspector',
  'timeline'
])('%s cancels its first pending brush and releases the second Escape', async panel => {
  const view = mount();
  try {
    const values = [0, 10];
    const props = createInspectorProps(values);
    let committed: DistributionRange | null = null;
    let completeRead = () => {};
    let latestRequest = 0;
    let pendingRead: Promise<void> | undefined;
    const update = vi.fn((next: DistributionRange | null) => {
      const request = ++latestRequest;
      if (!next) {
        committed = null;
        render();
        return;
      }
      pendingRead = new Promise<void>(resolve => {
        completeRead = () => {
          if (request === latestRequest) {
            committed = next;
            render();
          }
          resolve();
        };
      });
    });

    function render() {
      view.render(
        panel === 'timeline'
          ? createElement(TimeBrush, {values, dates: false, range: committed, onChange: update})
          : createElement(LinkedInspector, {...props, range: committed, onRangeChange: update})
      );
    }

    render();
    const bin = view.container.querySelector<SVGRectElement>('rect[role="button"]')!;
    flushSync(() => bin.focus());
    expect(press(bin, 'Enter')).toBe(true);
    expect(update).toHaveBeenLastCalledWith([0, 0]);
    expect(committed).toBeNull();
    expect(press(bin, 'Escape')).toBe(true);
    expect(update).toHaveBeenLastCalledWith(null);
    expect(document.activeElement).toBe(bin);
    expect(press(bin, 'Escape')).toBe(false);
    expect(update).toHaveBeenCalledTimes(2);
    completeRead();
    await pendingRead;
    expect(committed).toBeNull();
    expect(bin.getAttribute('aria-pressed')).toBe('false');
  } finally {
    view.close();
  }
});

test('a remounted inspector can toggle off the original quartile range', () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 9}, (_, index) => index));
    view.render(createElement(LinkedInspector, {...props, rowsWithoutRange: props.rows}));
    const showQuartiles = () => {
      const tab = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]')[2];
      flushSync(() => tab.click());
      return view.container.querySelector<HTMLButtonElement>('[role="tabpanel"] button')!;
    };
    const initialQuartile = showQuartiles();
    flushSync(() => initialQuartile.click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith([0, 2]);
    view.render(null);
    view.render(
      createElement(LinkedInspector, {
        ...props,
        rows: [0, 1, 2],
        rowsWithoutRange: props.rows,
        range: [0, 2]
      })
    );
    const firstQuartile = showQuartiles();
    expect(firstQuartile.getAttribute('aria-pressed')).toBe('true');
    flushSync(() => firstQuartile.click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith(null);
  } finally {
    view.close();
  }
});

test('timeline playback waits through slow reads and reset supersedes the outstanding window', () => {
  vi.useFakeTimers({toFake: ['setInterval', 'clearInterval']});
  const view = mount();
  try {
    const values = [0, 1, 2, 3];
    const onChange = vi.fn();
    function render(range: DistributionRange | null, exact?: boolean) {
      view.render(createElement(TimeBrush, {values, dates: false, range, exact, onChange}));
    }
    render(null);
    const playback = view.container.querySelector<HTMLButtonElement>('.ltb-controls button')!;
    flushSync(() => playback.click());
    expect(onChange.mock.calls).toEqual([[[0, 0], true]]);

    flushSync(() => vi.advanceTimersByTime(2600));
    expect(onChange.mock.calls).toEqual([[[0, 0], true]]);
    render([0, 0], true);
    flushSync(() => vi.advanceTimersByTime(650));
    expect(onChange.mock.calls).toEqual([
      [[0, 0], true],
      [[1, 1], true]
    ]);

    const reset = view.container.querySelector<HTMLButtonElement>('.ltb-heading button')!;
    flushSync(() => reset.click());
    expect(onChange.mock.calls).toEqual([[[0, 0], true], [[1, 1], true], [null]]);
    expect(playback.textContent).toContain('Play');
    flushSync(() => vi.advanceTimersByTime(2600));
    expect(onChange).toHaveBeenCalledTimes(3);
  } finally {
    view.close();
    vi.useRealTimers();
  }
});

test.each([
  false,
  true
])('restored timeline playback and resize use workspace membership (mixed=%s)', mixed => {
  vi.useFakeTimers({toFake: ['setInterval', 'clearInterval']});
  const view = mount();
  try {
    const packed = Math.fround(0.7);
    const next = Math.fround(0.8);
    const values = mixed
      ? [0, packed, packed, 0.7, next, 1]
      : [0, Math.fround(0.2), packed, next, 1];
    const layer = createLayer(
      {
        name: 'Numeric timeline',
        features: values.map((value, row) => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [row + 0.5, 0.5]},
          properties: {step: value}
        })),
        summary: mixed
          ? [
              {
                label: 'grid',
                value: JSON.stringify({
                  width: values.length,
                  height: 1,
                  spacing: [1, 1],
                  firstCenter: [0.5, 0.5],
                  float32Bands: [],
                  float32Cells: {step: [1]}
                })
              }
            ]
          : undefined
      },
      'timeline'
    );
    const range = [0.7, 0.7] as const;
    const onChange = vi.fn<(range: DistributionRange | null, exact?: boolean) => void>();
    expect(filterRows(layer, {time: range, timeField: 'step'})).toEqual(mixed ? [1, 2, 3] : [2]);
    function render(window: DistributionRange, exact?: boolean) {
      view.render(
        createElement(TimeBrush, {
          values: layer.columns[0].values,
          range: window,
          exact,
          resolveRange: bounds => resolveWorkspaceTimeRange(layer, 'step', bounds),
          onChange,
          dates: false
        })
      );
    }
    render(range);
    const width = view.container.querySelector<HTMLInputElement>('input[type="range"]')!;
    expect(width.valueAsNumber).toBe(mixed ? 2 : 1);
    const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
    flushSync(() => {
      setValue.call(width, mixed ? '1' : '2');
      width.dispatchEvent(new Event('input', {bubbles: true}));
    });
    expect(onChange).toHaveBeenLastCalledWith(mixed ? [packed, packed] : [packed, next], true);
    const playback = view.container.querySelector<HTMLButtonElement>('.ltb-controls button')!;
    flushSync(() => playback.click());
    const advanced = onChange.mock.lastCall?.[0];
    expect(advanced).toEqual(mixed ? [0.7, next] : [next, next]);
    const exact = onChange.mock.lastCall?.[1];
    expect(exact).toBe(true);
    expect(filterRows(layer, {time: advanced, timeField: 'step', timeExact: exact})).toEqual(
      mixed ? [3, 4] : [3]
    );
    render(advanced!, exact);
    expect(width.valueAsNumber).toBe(mixed ? 2 : 1);
    flushSync(() => vi.advanceTimersByTime(650));
    const following = onChange.mock.lastCall?.[0];
    expect(following).toEqual(mixed ? [next, 1] : [1, 1]);
    render(following!, onChange.mock.lastCall?.[1]);
    expect(width.valueAsNumber).toBe(mixed ? 2 : 1);
    expect(range).toEqual([0.7, 0.7]);
  } finally {
    view.close();
    vi.useRealTimers();
  }
});

test('CPU quartile range commits reuse the full reference summary', () => {
  const view = mount();
  try {
    // This checks the host sort directly. Keep the reference population below
    // the GPU profile cutoff so the controls are populated synchronously.
    const props = createInspectorProps(Array.from({length: 32768}, (_, index) => index));
    props.rowsWithoutRange = props.rows;
    view.render(createElement(ControlledInspector, {props}));
    const tab = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]')[2];
    flushSync(() => tab.click());
    summarizeBoxPlotSize.mockClear();
    const quartiles = view.container.querySelectorAll<HTMLButtonElement>(
      '[role="tabpanel"] button'
    );
    expect(quartiles).toHaveLength(4);
    for (const button of Array.from(quartiles).slice(0, 3)) {
      flushSync(() => button.click());
    }
    expect(summarizeBoxPlotSize.mock.calls).toEqual([[8192], [8192], [8192]]);
  } finally {
    view.close();
  }
});

test('quartile buttons display and emit the same exact inclusive bounds', () => {
  const view = mount();
  try {
    const props = createInspectorProps([0, 100000, 100001, 200000, 300000, 400000]);
    view.render(createElement(ControlledInspector, {props}));
    const tab = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]')[2];
    flushSync(() => tab.click());
    const second = view.container.querySelectorAll<HTMLButtonElement>(
      '[role="tabpanel"] button'
    )[1];
    expect(second.querySelector('strong')?.textContent).toBe('100000.25 – 150000.5');
    flushSync(() => second.click());
    expect(props.onRangeChange).toHaveBeenLastCalledWith([100000.25, 150000.5]);
    expect(view.container.querySelector('dl dd')?.textContent).toBe('1');
  } finally {
    view.close();
  }
});

test('a masked row clears hover even if it returns, while a valid hover survives mask updates', () => {
  const view = mount();
  try {
    const props = createInspectorProps([10, 20, 30]);
    view.render(createElement(LinkedInspector, props));
    const relationship = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]')[1];
    flushSync(() => relationship.click());
    hover(point(view.container, 2), 'touch');

    view.render(createElement(LinkedInspector, {...props, rows: [0, 1]}));
    expect(view.container.querySelector('[role="tooltip"]')?.textContent).toContain('Row 2');
    view.render(createElement(LinkedInspector, {...props, rows: [0, 2]}));
    expect(view.container.querySelector('[role="tooltip"]')).toBeNull();
    expect(props.onHover).toHaveBeenLastCalledWith(null);
    view.render(createElement(LinkedInspector, props));
    expect(view.container.querySelector('[role="tooltip"]')).toBeNull();

    hover(point(view.container, 2), 'touch');
    view.render(null);
    expect(props.onHover).toHaveBeenLastCalledWith(null);
  } finally {
    view.close();
  }
});

test('a pending lag read preserves the completed plot, then clears only rows that disappeared', () => {
  const view = mount();
  const readLag = vi.mocked(useRelationshipLag);
  try {
    const props = createInspectorProps([10, 20, 30, 40]);
    props.spatialWeights = {offsets: [0, 1, 2, 3, 4], neighbors: [1, 2, 3, 0]};
    props.columns = [props.columns[0]];
    let reportedHorizontal: ArrayLike<number> | undefined;
    let reportedVertical = Float64Array.of(20, 30, 40, 10);
    let settle = true;
    let diagnostic: Error | undefined;
    readLag.mockImplementation((_source, horizontal, weights) => {
      if (!weights) return {pending: false, values: undefined, engine: undefined};
      if (settle) reportedHorizontal = horizontal;
      return horizontal === reportedHorizontal
        ? {
            pending: false,
            values: reportedVertical,
            engine: diagnostic ? 'CPU' : 'WebGPU',
            engineDescription: diagnostic ? undefined : 'WebGPU sums · CPU float64 means',
            diagnostic
          }
        : {pending: true, values: undefined, engine: undefined};
    });
    view.render(createElement(LinkedInspector, props));
    const relationship = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]')[1];
    flushSync(() => relationship.click());
    expect(view.container.textContent).toContain('WebGPU sums · CPU float64 means');
    const plot = view.container.querySelector<SVGSVGElement>('svg[role="group"]')!;
    const trend = [...view.container.querySelectorAll<HTMLButtonElement>('button')].find(
      button => button.textContent === 'Trend line'
    )!;
    flushSync(() => trend.click());
    const row = point(view.container, 2);
    flushSync(() => row.focus());
    expect(view.container.querySelector('[role="tooltip"]')?.textContent).toContain('Row 2');

    settle = false;
    view.render(
      createElement(LinkedInspector, {...props, colors: ['orange', 'blue'], breaks: [15]})
    );
    expect(plot.hasAttribute('aria-busy')).toBe(false);
    expect(row.getAttribute('fill')).toBe('blue');

    const filtered = {...props, rows: [0, 1, 2]};
    view.render(createElement(LinkedInspector, filtered));
    expect(view.container.querySelector('svg[role="group"]')).toBe(plot);
    expect(plot.getAttribute('aria-busy')).toBe('true');
    expect(document.activeElement).toBe(row);
    expect(trend.getAttribute('aria-pressed')).toBe('true');
    expect(view.container.querySelector('[role="tooltip"]')).toBeNull();
    press(row, 'Enter');
    expect(props.onSelect).not.toHaveBeenCalled();

    settle = true;
    reportedVertical = Float64Array.of(20, 30, 10, NaN);
    view.render(createElement(LinkedInspector, filtered));
    expect(plot.hasAttribute('aria-busy')).toBe(false);
    expect(document.activeElement).toBe(row);
    expect(view.container.querySelector('[role="tooltip"]')?.textContent).toContain('Row 2');
    expect(props.onHover).toHaveBeenLastCalledWith(1);

    settle = false;
    const withoutFocusedRow = {...props, rows: [0, 2]};
    view.render(createElement(LinkedInspector, withoutFocusedRow));
    settle = true;
    reportedVertical = Float64Array.of(30, NaN, 10, NaN);
    diagnostic = new Error('WebGPU returned invalid weighted sums.');
    view.render(createElement(LinkedInspector, withoutFocusedRow));
    expect(plot.hasAttribute('aria-busy')).toBe(false);
    expect(view.container.querySelector('[role="tooltip"]')).toBeNull();
    expect(props.onHover).toHaveBeenLastCalledWith(null);
    expect(view.container.querySelector('[role="status"]')?.textContent).toBe(diagnostic.message);
  } finally {
    view.close();
    readLag.mockRestore();
  }
});

test('a completed lag read restores a surviving focused row when marks switch renderers', () => {
  const view = mount();
  try {
    const values = Array.from({length: 1024}, (_, index) => index);
    const props: RelationshipPlotProps = {
      xValues: values,
      yValues: values,
      xLabel: 'Area',
      yLabel: 'Neighbor mean',
      colors: [],
      selected: null,
      onSelect: vi.fn(),
      onHover: vi.fn(),
      datasetKey: values
    };
    view.render(createElement(RelationshipPlot, props));
    const canvasTarget = view.container.querySelector<SVGRectElement>('rect[role="button"]')!;
    flushSync(() => canvasTarget.focus());
    view.render(createElement(RelationshipPlot, {...props, pending: true}));
    expect(document.activeElement).toBe(canvasTarget);

    const lag = Float64Array.from(values, (value, index) => (index < 3 ? value : NaN));
    view.render(createElement(RelationshipPlot, {...props, yValues: lag}));
    const firstRow = point(view.container, 1);
    expect(firstRow).toBeTruthy();
    expect(document.activeElement).toBe(firstRow);
    expect(view.container.querySelector('[role="tooltip"]')?.textContent).toContain('Row 1');
  } finally {
    view.close();
  }
});

test('a replacement scatterplot dataset clears a tooltip for the same original row index', async () => {
  const view = mount();
  try {
    const props: RelationshipPlotProps = {
      xValues: [1, 2],
      yValues: [1, 2],
      xLabel: 'Area',
      yLabel: 'Population',
      colors: ['blue', 'blue'],
      selected: null,
      onSelect: vi.fn(),
      onHover: vi.fn()
    };
    view.render(createElement(RelationshipPlot, props));
    hover(point(view.container, 2));
    // React may commit continuous pointer events after dispatchEvent returns.
    await vi.waitFor(() => expect(view.container.querySelector('[role="tooltip"]')).toBeTruthy());
    view.render(createElement(RelationshipPlot, {...props, xValues: [7, 8], yValues: [7, 8]}));
    expect(view.container.querySelector('[role="tooltip"]')).toBeNull();
    expect(props.onHover).toHaveBeenLastCalledWith(null);
  } finally {
    view.close();
  }
});

test('only the Escape that clears relationship hover or selection is consumed', () => {
  const view = mount();
  const onSelect = vi.fn();
  const observations = [1, 2];
  function ControlledRelationship() {
    const [selected, setSelected] = useState<number | null>(null);
    return createElement(RelationshipPlot, {
      xValues: observations,
      yValues: observations,
      xLabel: 'Area',
      yLabel: 'Population',
      colors: ['blue', 'blue'],
      selected,
      onSelect(row) {
        onSelect(row);
        setSelected(row);
      }
    });
  }

  try {
    view.render(createElement(ControlledRelationship));
    const target = point(view.container, 2);
    flushSync(() => target.focus());
    expect(view.container.querySelector('[role="tooltip"]')).toBeTruthy();
    expect(press(target, 'Escape')).toBe(true);
    expect(view.container.querySelector('[role="tooltip"]')).toBeNull();
    expect(onSelect).not.toHaveBeenCalled();
    expect(press(target, 'Escape')).toBe(false);

    press(target, 'Enter');
    expect(target.getAttribute('aria-pressed')).toBe('true');
    expect(press(target, 'Escape')).toBe(true);
    expect(onSelect.mock.calls).toEqual([[1], [null]]);
    expect(target.getAttribute('aria-pressed')).toBe('false');
    expect(document.activeElement).toBe(target);
    expect(press(target, 'Escape')).toBe(false);
    expect(onSelect).toHaveBeenCalledTimes(2);
  } finally {
    view.close();
  }
});

test('pointer inspection reuses the marks, keeps one tab stop, and leaves the linked live region quiet', async () => {
  const view = mount();
  try {
    const props = createInspectorProps(Array.from({length: 128}, (_, index) => index));
    const readLabel = vi.fn((property: string | symbol) => Reflect.get(props.labels, property));
    const labels = new Proxy(props.labels, {get: (_target, property) => readLabel(property)});
    view.render(createElement(LinkedInspector, {...props, labels}));
    const relationship = view.container.querySelectorAll<HTMLButtonElement>('[role="tab"]')[1];
    flushSync(() => relationship.click());
    const target = point(view.container, 32);

    expect(renderMarks).toHaveBeenCalled();
    renderMarks.mockClear();
    readLabel.mockClear();
    hover(target);
    await vi.waitFor(() =>
      expect(view.container.querySelector('[role="tooltip"]')?.textContent).toContain('Row 32')
    );
    expect(view.container.querySelector('[role="status"]')?.textContent).toBe('');
    expect(props.onHover).toHaveBeenLastCalledWith(31);
    expect(renderMarks).not.toHaveBeenCalled();
    expect(readLabel.mock.calls.length).toBeLessThan(10);
    expect(view.container.querySelectorAll('circle[tabindex="0"]')).toHaveLength(1);
    expect(target.getAttribute('tabindex')).toBe('0');
    press(target, 'ArrowRight');
    expect(document.activeElement).toBe(point(view.container, 33));

    view.render(createElement(LinkedInspector, {...props, labels, selected: 32}));
    expect(view.container.querySelector('[role="status"]')?.textContent).toBe('Row 33');
  } finally {
    view.close();
  }
});

test('timeline shows noon at a one-day span and uses UTC in accessible bin intervals', () => {
  const view = mount();
  try {
    view.render(
      createElement(TimeBrush, {
        values: [0, 86400000],
        range: null,
        onChange: vi.fn(),
        dates: true
      })
    );
    const labels = Array.from(
      view.container.querySelectorAll('svg[aria-label="Timeline (UTC)"] text')
    ).map(label => label.textContent);
    expect(labels).toContain('1970-01-01 12:00');
    const bins = view.container.querySelectorAll('rect[role="button"]');
    expect(bins[0].getAttribute('aria-label')).toBe(
      '1970-01-01 UTC to under 1970-01-01 12:00 UTC: 1 value'
    );
    expect(bins[1].getAttribute('aria-label')).toBe(
      '1970-01-01 12:00 UTC to 1970-01-02 UTC: 1 value'
    );

    const millisecond = Date.UTC(1970, 0, 1, 12, 12, 12, 123);
    view.render(
      createElement(TimeBrush, {
        values: [millisecond, millisecond + 1],
        range: null,
        onChange: vi.fn(),
        dates: true
      })
    );
    const fineTicks = view.container.querySelectorAll(
      'svg[aria-label="Timeline (UTC)"] text[y="15"]'
    );
    expect(Array.from(fineTicks, label => label.textContent)).toEqual([
      '12:12:12.123',
      '12:12:12.124'
    ]);
    expect(bins[0].getAttribute('aria-label')).toContain(`UTC (epoch ms ${millisecond + 0.5})`);
  } finally {
    view.close();
  }
});
