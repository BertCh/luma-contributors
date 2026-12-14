// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, useMemo} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import {parseMapFeatures} from '../src/map/features';
import {useMapWorkspace} from '../src/workspace/controller';
import {DockedAssistant, useAnalysisChat} from '../src/workspace/processing/assistant';

function callTool(name: string, args: object) {
  return Response.json({
    status: 'completed',
    output: [{type: 'function_call', name, arguments: JSON.stringify(args)}]
  });
}

function answer(explanation: string) {
  return Response.json({
    status: 'completed',
    output: [
      {
        type: 'message',
        content: [
          {type: 'output_text', text: JSON.stringify({explanation, toolId: '', parameters: []})}
        ]
      }
    ]
  });
}

function openChat(replies: Response[]) {
  const project = {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,score\n-1,50,3\n-2,52,4')
  };
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const state: {workspace?: ReturnType<typeof useMapWorkspace>} = {};
  function Host() {
    const workspace = useMapWorkspace([project]);
    state.workspace = workspace;
    const {current: layer, layers, rows, projectGeneration} = workspace;
    const input = useMemo(
      () => layer && {layer, layers, rows, kind: layer.kind},
      [layer, layers, rows]
    );
    return createElement(DockedAssistant, {
      workspace,
      chat: useAnalysisChat(projectGeneration),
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
  vi.spyOn(window, 'confirm').mockReturnValue(true);
  const request = vi.spyOn(globalThis, 'fetch');
  for (const item of replies) request.mockResolvedValueOnce(item);
  root.render(createElement(Host));
  return {
    request,
    workspace: () => state.workspace!,
    context: (call: number) =>
      JSON.parse(JSON.parse(String(request.mock.calls[call][1]?.body)).input)
  };
}

const button = (name: string) => page.getByRole('button', {name, exact: true});
const editor = () => page.getByLabelText('Message analysis assistant');

test('a turn that fails after a run stays in the chat and the follow-up continues from it', async () => {
  const {request, workspace, context} = openChat([
    callTool('run_analysis_tool', {toolId: 'extract'}),
    Response.json({status: 'incomplete', output: []}),
    answer('Explained from the earlier run.')
  ]);
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await editor().fill('Extract and explain');
  await button('Send').click();

  // The run reached the map before the reply failed, so the turn is kept with what it did.
  await expect
    .element(page.getByText(/Completed before stopping: run analysis tool\./))
    .toBeVisible();
  await expect.element(page.getByText('1 map actions')).toBeVisible();
  expect(workspace().layers).toHaveLength(2);
  const [record] = workspace().processing.history;
  expect(record.toolId).toBe('extract');
  // The draft is kept so the same question can be sent again.
  await expect.element(editor()).toHaveValue('Extract and explain');

  await editor().fill('Continue');
  await button('Send').click();
  await expect.element(page.getByText('Explained from the earlier run.')).toBeVisible();
  expect(request).toHaveBeenCalledTimes(3);
  expect(context(2).history).toEqual([
    expect.objectContaining({
      question: 'Extract and explain',
      interrupted: true,
      actions: ['run analysis tool'],
      runs: [expect.objectContaining({runId: record.id, toolId: 'extract'})]
    })
  ]);
  expect(context(2).history[0].runs[0].outputId).toBe(record.outputId);
  // No second run was needed or made.
  expect(workspace().layers).toHaveLength(2);
});

test('a run can request an engine, a run reports the engine used and unknown engines are refused', async () => {
  const {workspace, context} = openChat([
    callTool('describe_analysis_tool', {toolId: 'extract'}),
    callTool('run_analysis_tool', {toolId: 'extract', engine: 'CPU'}),
    callTool('run_analysis_tool', {toolId: 'extract', engine: 'Fastest'}),
    callTool('run_analysis_pipeline', {steps: [{toolId: 'extract', engine: 'Fastest'}]}),
    callTool('list_analysis_layers', {}),
    answer('Engines checked.')
  ]);
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await editor().fill('Extract on the CPU');
  await button('Send').click();
  await expect.element(page.getByText('Engines checked.')).toBeVisible();

  const {observations} = context(5);
  expect(observations[0].output.engines).toContain('CPU');
  expect(observations[0].output.engines).toContain(observations[0].output.engine);
  expect(observations[1].output.steps).toHaveLength(1);
  const refusal = {error: 'Choose WebGPU or CPU for engine, or omit it.'};
  expect(observations[2].output).toEqual(refusal);
  expect(observations[3].output).toEqual(refusal);
  // Only the valid request ran, on the engine it asked for.
  expect(workspace().layers).toHaveLength(2);
  const [record] = workspace().processing.history;
  expect(record).toMatchObject({toolId: 'extract', engine: 'CPU'});
  expect(observations[4].output.runs[0]).toMatchObject({runId: record.id, engine: 'CPU'});
});
