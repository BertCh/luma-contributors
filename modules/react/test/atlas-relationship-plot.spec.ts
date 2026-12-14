// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {RelationshipPlot, type RelationshipPlotProps} from '../src/charts/relationship-plot';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';

function mount() {
  const container = document.createElement('div');
  container.style.width = '420px';
  document.body.append(container);
  const root = createRoot(container);
  const values = [NaN, 0, 10, ...new Array<number>(1024).fill(5)];
  const onHover = vi.fn();
  const onSelect = vi.fn();
  const props: RelationshipPlotProps = {
    xValues: values,
    yValues: values,
    xLabel: 'Area',
    yLabel: 'Price',
    colors: values.map(() => 'blue'),
    selected: null,
    showStatistics: true,
    onHover,
    onSelect
  };
  function render(change: Partial<RelationshipPlotProps> = {}) {
    flushSync(() => root.render(createElement(RelationshipPlot, {...props, ...change})));
  }
  render();
  return {
    container,
    render,
    onHover,
    onSelect,
    close() {
      root.unmount();
      container.remove();
    }
  };
}

test('dense relationship marks upload once and pick overlapping original rows without readback', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship plot requires WebGPU.');
  provideSharedDevice(device);
  const allocations = vi.spyOn(device, 'createBuffer');
  const submissions = vi.spyOn(device, 'submit');
  const view = mount();
  try {
    const {container, onHover, onSelect, render} = view;
    await vi.waitFor(() => expect(submissions).toHaveBeenCalled(), {timeout: 15000});
    const marks = () =>
      allocations.mock.calls.flatMap(([props], index) => {
        const result = allocations.mock.results[index];
        return 'id' in props && props.id === 'relationship-marks' && result.type === 'return'
          ? [result.value]
          : [];
      });
    expect(marks()).toHaveLength(1);
    const readback = vi.spyOn(marks()[0], 'readAsync');
    const canvas = container.querySelector<HTMLCanvasElement>('canvas')!;
    expect(canvas.dataset['relationshipRenderer']).toBe('webgpu');
    expect(container.querySelectorAll('[data-point-offset]')).toHaveLength(1);
    expect(container.textContent).toContain('n = 1026');
    expect(container.textContent).toContain('Spearman ρ 1');
    const target = container.querySelector<SVGRectElement>('rect[role="button"]')!;
    const bounds = target.ownerSVGElement!.getBoundingClientRect();
    const center = {clientX: bounds.x + bounds.width / 2, clientY: bounds.y + bounds.height / 2};
    flushSync(() =>
      target.dispatchEvent(new PointerEvent('pointermove', {...center, bubbles: true}))
    );
    expect(onHover).toHaveBeenLastCalledWith(1026);
    await vi.waitFor(() =>
      expect(container.querySelector('[role="tooltip"]')?.textContent).toContain('Row 1027')
    );
    flushSync(() => target.dispatchEvent(new MouseEvent('click', {...center, bubbles: true})));
    expect(onSelect).toHaveBeenLastCalledWith(1026);
    render({selected: 1026});
    expect(target.getAttribute('aria-pressed')).toBe('true');
    expect(marks()).toHaveLength(1);

    function press(key: string) {
      flushSync(() => target.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true})));
    }
    flushSync(() => target.focus());
    press('Home');
    expect(target.getAttribute('aria-label')).toContain('Row 2, Area: 0');
    press('ArrowRight');
    press('Enter');
    expect(onSelect).toHaveBeenLastCalledWith(2);
    press('End');
    press(' ');
    expect(onSelect).toHaveBeenLastCalledWith(null);
    press('Escape');
    expect(onHover).toHaveBeenLastCalledWith(null);

    render({xValues: [1, 2], yValues: [2, 3]});
    expect(container.querySelector('canvas')).toBeNull();
    expect(container.querySelectorAll('circle[data-point-offset]')).toHaveLength(2);
    expect(readback).not.toHaveBeenCalled();
    expect(marks()[0].destroyed).toBe(true);
    expect(device.isLost).toBe(false);
  } finally {
    view.close();
    submissions.mockRestore();
    allocations.mockRestore();
    provideSharedDevice(null);
  }
}, 30000);

test('an unavailable WebGPU surface falls back to a dense 2D plot with the same interaction target', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship plot requires WebGPU.');
  provideSharedDevice(device);
  const createContext = vi.spyOn(device, 'createCanvasContext').mockImplementationOnce(() => {
    throw new Error('No WebGPU surface');
  });
  const view = mount();
  try {
    const {container} = view;
    await vi.waitFor(
      () => {
        const canvas = container.querySelector<HTMLCanvasElement>(
          'canvas[data-relationship-renderer="canvas"]'
        )!;
        expect(
          canvas.getContext('2d')!.getImageData(canvas.width / 2, canvas.height / 2, 1, 1).data[2]
        ).toBe(255);
      },
      {timeout: 15000}
    );
    expect(container.querySelectorAll('[data-point-offset]')).toHaveLength(1);
    expect(device.isLost).toBe(false);
  } finally {
    view.close();
    createContext.mockRestore();
    provideSharedDevice(null);
  }
}, 30000);

test('a borrowed live device stops drawing when its loan is withdrawn', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship plot requires WebGPU.');
  const withdraw = provideSharedDevice(device);
  const submissions = vi.spyOn(device, 'submit');
  const view = mount();
  try {
    await vi.waitFor(() => expect(submissions).toHaveBeenCalled(), {timeout: 15000});
    withdraw();
    await vi.waitFor(() =>
      expect(
        view.container.querySelector('canvas[data-relationship-renderer="canvas"]')
      ).toBeTruthy()
    );
    submissions.mockClear();
    view.render({colors: ['red'], selected: 2});
    expect(submissions).not.toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    view.close();
    withdraw();
    submissions.mockRestore();
  }
}, 30000);
