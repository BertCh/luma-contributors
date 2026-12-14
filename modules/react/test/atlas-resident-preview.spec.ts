// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ScatterplotLayer} from '@deck.gl/layers';
import {luma} from '@luma.gl/core';
import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi, type MockInstance} from 'vitest';
import {useMapWorkspace, type MapWorkspace} from '../src/workspace/controller';
import {useAnalysisChat} from '../src/workspace/processing/assistant';
import {ProcessingLab, type LabSettings} from '../src/workspace/processing/lab';
import {acquireSharedDevice} from '../src/workspace/processing/gpu/device';
import {processingTools} from '../src/workspace/processing/registry';
import type {ResidentToolOutput} from '../src/workspace/resident-result';
import type {MapDataset} from '../src/workspace/session';

const WAIT = {timeout: 10000};
const source: MapDataset = {
  name: 'Stations',
  features: Array.from({length: 24}, (_, index) => ({
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [index, 1]},
    properties: {score: 24 - index}
  }))
};

async function mount(toolId: 'rank' | 'standardize') {
  const lease = await acquireSharedDevice();
  const defaultCanvas = lease.device.canvasContext;
  const createDevice = vi.spyOn(luma, 'createDevice');
  const createCanvasContext = lease.device.createCanvasContext.bind(lease.device);
  const contextCleanups: {
    canvas: HTMLCanvasElement | undefined;
    destroy: MockInstance<() => void>;
  }[] = [];
  vi.spyOn(lease.device, 'createCanvasContext').mockImplementation(props => {
    const context = createCanvasContext(props);
    // Strict Mode can destroy one context and create another for the same canvas.
    contextCleanups.push({canvas: context.htmlCanvas, destroy: vi.spyOn(context, 'destroy')});
    return context;
  });
  const draw = vi.spyOn(ScatterplotLayer.prototype, 'draw');
  const implementation = processingTools.find(tool => tool.id === toolId)!.engines!.WebGPU!;
  const compute = implementation.resident!;
  const reads: number[][] = [];
  let output: ResidentToolOutput;
  const resident = vi.spyOn(implementation, 'resident').mockImplementation(async input => {
    output = await compute(input);
    const {buffer} = output;
    const read = buffer.readAsync.bind(buffer);
    vi.spyOn(buffer, 'readAsync').mockImplementation((offset = 0, length = buffer.byteLength) => {
      reads.push([offset, length]);
      return read(offset, length);
    });
    return output;
  });
  const host = document.createElement('div');
  host.style.cssText = 'width:650px;height:850px';
  host.className = 'gis-shell';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    lease.release();
    vi.restoreAllMocks();
  });
  const initial: LabSettings = {toolId, values: {field: 'score'}};
  let workspace: MapWorkspace;
  const publish = vi.fn((datasets: MapDataset[]) => workspace.addLayers(datasets));
  function Host() {
    workspace = useMapWorkspace([source]);
    const chat = useAnalysisChat();
    return createElement(ProcessingLab, {
      workspace,
      chat,
      initial,
      onDock() {},
      onImport() {},
      onClose() {},
      onPublish: publish
    });
  }
  flushSync(() => root.render(createElement(StrictMode, null, createElement(Host))));
  function button(label: string) {
    return [...host.querySelectorAll('button')].find(
      element => element.textContent?.trim() === label
    );
  }
  function click(label: string) {
    const control = button(label);
    if (!control || control.disabled) throw new Error('Unavailable control ' + label);
    flushSync(() => control.click());
  }
  async function preview() {
    click('Preview on GPU');
    await vi.waitFor(() => {
      const issue = host.querySelector('[role="alert"]');
      if (issue) throw new Error(issue.textContent || 'Preview failed');
      expect(button('Inspect rows')).toBeDefined();
      expect(host.querySelector('.lab-resident [data-renderer=webgpu]')).toBeTruthy();
      expect(
        draw.mock.contexts.some(
          layer =>
            layer instanceof ScatterplotLayer &&
            layer.id.startsWith('workspace-overlay-') &&
            layer.id.endsWith('-fill')
        )
      ).toBe(true);
    }, WAIT);
    const canvas = host.querySelector<HTMLCanvasElement>('.lab-resident canvas')!;
    expect(canvas).toBeTruthy();
    expect(output.buffer.device).toBe(lease.device);
    expect(lease.device.canvasContext).toBe(defaultCanvas);
    expect(createDevice).not.toHaveBeenCalled();
    const previewCleanups = contextCleanups.filter(cleanup => cleanup.canvas === canvas);
    const live = previewCleanups.filter(cleanup => cleanup.destroy.mock.calls.length === 0);
    expect(live).toHaveLength(1);
    expect(reads).toHaveLength(0);
    expect(publish).not.toHaveBeenCalled();
    return {buffer: output.buffer, canvas, previewCleanups};
  }
  return {host, button, click, preview, reads, resident, publish, workspace: () => workspace};
}

test('Atlas rank draws on its producer device, reads pages on demand, and publishes without running again', async () => {
  const lab = await mount('rank');
  const rows = Array.from({length: 23}, (_, index) => index + 1);
  flushSync(() => lab.workspace().updateFilters({spatial: new Set(rows)}));
  const {buffer} = await lab.preview();
  lab.click('Inspect rows');
  await vi.waitFor(() =>
    expect(lab.host.querySelectorAll('.lab-resident tbody tr')).toHaveLength(20)
  );
  expect(lab.host.querySelector('.lab-resident td')?.textContent).toBe('2');
  expect(lab.reads).toEqual([[0, 80]]);
  lab.click('Next');
  await vi.waitFor(() =>
    expect(lab.host.querySelectorAll('.lab-resident tbody tr')).toHaveLength(3)
  );
  expect(lab.host.querySelector('.lab-resident td')?.textContent).toBe('22');
  expect(lab.reads).toEqual([
    [0, 80],
    [80, 12]
  ]);
  expect(lab.workspace().processing.history).toHaveLength(0);
  lab.click('Add to map');
  await vi.waitFor(() => expect(lab.workspace().processing.history).toHaveLength(1));
  expect(lab.publish).toHaveBeenCalledOnce();
  expect(lab.resident).toHaveBeenCalledOnce();
  expect(lab.reads).toEqual([
    [0, 80],
    [80, 12],
    [0, 92]
  ]);
  expect(lab.workspace().processing.history[0]).toMatchObject({
    toolId: 'rank',
    rows,
    engine: 'WebGPU',
    outputCount: 23
  });
  expect(lab.workspace().current?.features[0].properties['Rank · score']).toBeCloseTo(23, 4);
  await vi.waitFor(() => expect(buffer.destroyed).toBe(true));
}, 40000);

test('Atlas retires a standardization preview without publication and hides preview on explicit CPU', async () => {
  const lab = await mount('standardize');
  const {buffer, canvas, previewCleanups} = await lab.preview();
  const engine = lab.host.querySelector<HTMLSelectElement>('select[aria-label=Engine]')!;
  engine.value = 'CPU';
  flushSync(() => engine.dispatchEvent(new Event('change', {bubbles: true})));
  await vi.waitFor(() => {
    expect(buffer.destroyed).toBe(true);
    expect(canvas.isConnected).toBe(false);
    for (const {destroy} of previewCleanups) expect(destroy).toHaveBeenCalledOnce();
  });
  expect(buffer.device.isLost).toBe(false);
  expect(lab.button('Preview on GPU')).toBeUndefined();
  expect(lab.button('Run tool')).toBeDefined();
  expect(lab.reads).toHaveLength(0);
  expect(lab.publish).not.toHaveBeenCalled();
}, 40000);

test('a lost preview device releases the result and leaves the normal tool available', async () => {
  const lab = await mount('rank');
  const {buffer} = await lab.preview();
  buffer.device.destroy();
  await vi.waitFor(() => {
    expect(lab.host.querySelector('[role="alert"]')).toBeTruthy();
    expect(lab.button('Inspect rows')).toBeUndefined();
    expect(buffer.destroyed).toBe(true);
  }, WAIT);
  expect(lab.button('Run tool')?.disabled).toBe(false);
  expect(lab.reads).toHaveLength(0);
  expect(lab.publish).not.toHaveBeenCalled();
}, 40000);
