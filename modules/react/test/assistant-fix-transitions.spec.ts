// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, useMemo} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import {parseMapFeatures} from '../src/map/features';
import {createWorkspaceState, useMapWorkspace} from '../src/workspace/controller';
import {DockedAssistant, useAnalysisChat} from '../src/workspace/processing/assistant';
import {executePipeline} from '../src/workspace/processing/pipeline';
import {saveMapProject} from '../src/workspace/project';

vi.mock('../src/workspace/processing/pipeline', {spy: true});

function reply(explanation: string) {
  return Response.json({
    status: 'completed',
    output: [
      {
        type: 'message',
        content: [
          {
            type: 'output_text',
            text: JSON.stringify({explanation, toolId: 'extract', parameters: []})
          }
        ]
      }
    ]
  });
}

test.each([
  true,
  false
])('project transitions discard run status with shell binding %s', async shellBindsProject => {
  const projectA = {
    name: 'Project A sites',
    features: parseMapFeatures('lon,lat,score\n-1,50,3\n-2,52,4')
  };
  const projectB = saveMapProject(
    createWorkspaceState([{...projectA, name: 'Project B sites'}]).present,
    {
      camera: {longitude: 0, latitude: 0, zoom: 4},
      basemap: 'Light',
      showLabels: true,
      showGrid: false,
      comparison: '',
      split: 0.5
    }
  );
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  let workspace: ReturnType<typeof useMapWorkspace>;
  function Host() {
    workspace = useMapWorkspace([projectA]);
    const {current: layer, layers, rows, projectGeneration} = workspace;
    const input = useMemo(
      () => layer && {layer, layers, rows, kind: layer.kind},
      [layer, layers, rows]
    );
    return createElement(DockedAssistant, {
      workspace,
      chat: useAnalysisChat(shellBindsProject ? projectGeneration : undefined),
      input,
      onPrepare: vi.fn(),
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  onTestFinished(() => {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
  });
  vi.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(reply('First proposal'))
    .mockResolvedValueOnce(reply('Second proposal'));
  root.render(createElement(Host));
  const button = (name: string) => page.getByRole('button', {name, exact: true});
  const editor = page.getByLabelText('Message analysis assistant');
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await editor.fill('Propose extraction in A');
  await button('Send').click();
  await button('Run on map').click();
  const completed = page.getByText(/^On map ·/);
  await expect.element(completed).toBeVisible();

  workspace!.restoreProject(projectB);
  await expect.element(page.getByText('Project B sites', {exact: true})).toBeVisible();
  await expect.element(completed).not.toBeInTheDocument();

  let runSignal: AbortSignal | undefined;
  let rejectRun: ((error: Error) => void) | undefined;
  vi.mocked(executePipeline).mockImplementationOnce((_input, _model, signal, progress) => {
    runSignal = signal;
    progress('Project B proposal running');
    return new Promise((_resolve, reject) => {
      rejectRun = reject;
    });
  });
  await editor.fill('Propose extraction in B');
  await button('Send').click();
  await button('Run on map').click();
  await expect
    .element(page.getByRole('status').getByText('Project B proposal running', {exact: true}))
    .toBeVisible();
  workspace!.undo();
  await vi.waitFor(() => expect(runSignal?.aborted).toBe(true));
  rejectRun!(new Error('Late Project B error'));
  await new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
  await expect.element(page.getByText(/Run canceled|Late Project B error/)).not.toBeInTheDocument();
}, 15000);
