// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import ResidentPreview from '../src/workspace/resident-preview';
import {createLayer} from '../src/workspace/session';
import type {ProcessingTool} from '../src/workspace/processing/types';
import {useResidentTool, type ResidentToolSnapshot} from '../src/workspace/use-resident-tool';

vi.mock('../src/workspace/processing/gpu/device', () => ({
  acquireSharedDevice: async () => ({device: {type: 'webgpu'}, release() {}})
}));
vi.mock('../src/workspace/use-resident-tool', () => ({useResidentTool: vi.fn()}));

test('an outdated inspection read cannot block or repopulate a replacement preview', async () => {
  const source = {
    name: 'Station',
    features: [
      {
        type: 'Feature' as const,
        geometry: {type: 'Point' as const, coordinates: [0, 0]},
        properties: {}
      }
    ]
  };
  const layer = createLayer(source, 'station');
  const input = {layer, kind: layer.kind, layers: [layer], rows: [0]};
  const tool: ProcessingTool = {
    id: 'value',
    engine: 'WebGPU',
    name: 'Value',
    group: '',
    question: '',
    description: '',
    output: '',
    fields: [],
    run: () => source
  };

  type ReadRows = ResidentToolSnapshot['readRows'];
  type Rows = Awaited<ReturnType<ReadRows>>;
  let completeOld!: (rows: Rows) => void;
  let completeNew!: (rows: Rows) => void;
  const oldRead = vi.fn<ReadRows>(
    () =>
      new Promise(resolve => {
        completeOld = resolve;
      })
  );
  const newRead = vi.fn<ReadRows>(
    () =>
      new Promise(resolve => {
        completeNew = resolve;
      })
  );
  const host = document.createElement('div');
  const root = createRoot(host);
  function render(field: string, readRows: ReadRows) {
    const result = {
      field,
      name: field,
      count: 1,
      readRows,
      overlay: {id: layer.id, features: layer.features}
    } as ResidentToolSnapshot;
    vi.mocked(useResidentTool).mockReturnValue({
      status: 'ready',
      result,
      error: undefined,
      run() {}
    });
    flushSync(() =>
      root.render(createElement(ResidentPreview, {tool, input, values: {}, onPublish() {}}))
    );
  }
  function inspect() {
    return [...host.querySelectorAll('button')].find(
      button => button.textContent === 'Inspect rows'
    )!;
  }
  try {
    render('Old', oldRead);
    await vi.waitFor(() => expect(inspect()).toBeDefined());
    flushSync(() => inspect().click());
    expect(inspect().disabled).toBe(true);

    render('New', newRead);
    expect(oldRead.mock.calls[0][2]?.aborted).toBe(true);
    expect(inspect().disabled).toBe(false);
    flushSync(() => inspect().click());
    completeOld([{row: 0, value: 999}]);
    await Promise.resolve();
    expect(inspect().disabled).toBe(true);
    expect(host.querySelector('tbody')).toBeNull();
    completeNew([{row: 0, value: 12}]);
    await vi.waitFor(() => expect(host.querySelector('tbody')?.textContent).toBe('112'));
    expect(inspect().disabled).toBe(false);
  } finally {
    root.unmount();
    vi.mocked(useResidentTool).mockReset();
  }
});
