// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, onTestFinished, vi} from 'vitest';
import {page} from 'vitest/browser';
import {parseMapFeatures} from '../src/map/features';
import {createWorkspaceState, useMapWorkspace} from '../src/workspace/controller';
import {useAnalysisChat} from '../src/workspace/processing/assistant';
import {ProcessingLab} from '../src/workspace/processing/lab';
import {emptyWorkflow} from '../src/workspace/processing/workflow-model';
import {saveMapProject} from '../src/workspace/project';

type Tool = {name: string; execute: (args: object) => Promise<unknown>};

function openLab(context?: object) {
  const descriptor = Object.getOwnPropertyDescriptor(document, 'modelContext');
  Object.defineProperty(document, 'modelContext', {configurable: true, value: context});
  const host = document.createElement('div');
  host.className = 'gis-shell';
  host.style.cssText = 'display:flex;width:900px;height:720px';
  document.body.append(host);
  const root = createRoot(host);
  const onPublish = vi.fn();
  const datasets = [
    {name: 'Sites', features: parseMapFeatures('lon,lat,score\n-1,50,3\n-2,52,4')},
    {name: 'Station', features: parseMapFeatures('lon,lat,weight\n-1,50,5')}
  ];
  const initial = {};
  function Host() {
    const workspace = useMapWorkspace(datasets);
    return createElement(ProcessingLab, {
      workspace,
      chat: useAnalysisChat(workspace.projectGeneration),
      onDock: vi.fn(),
      initial,
      onPublish,
      onClose: () => root.unmount(),
      onImport: vi.fn()
    });
  }
  root.render(createElement(StrictMode, null, createElement(Host)));
  onTestFinished(() => {
    root.unmount();
    host.remove();
    if (descriptor) Object.defineProperty(document, 'modelContext', descriptor);
    else Reflect.deleteProperty(document, 'modelContext');
    vi.restoreAllMocks();
  });
  return onPublish;
}

const button = (name: string) => page.getByRole('button', {name, exact: true});
const webMcpSwitch = () => page.getByRole('checkbox', {name: 'Enable WebMCP'});
const rowAccess = () => page.getByRole('checkbox', {name: 'Allow row reads'});

async function toggleWebMcp(enabled: boolean) {
  await page.getByText('Enable WebMCP', {exact: true}).click();
  const state = expect.element(webMcpSwitch());
  if (enabled) await state.toBeChecked();
  else await state.not.toBeChecked();
}

async function enableWebMcpInLab() {
  await button('Assistant').click();
  await page.getByText('Data access & settings').click();
  await toggleWebMcp(true);
  await button('Toolbox').click();
}

function call(name: string, args: object) {
  return Response.json({
    status: 'completed',
    output: [{type: 'function_call', name, arguments: JSON.stringify(args)}]
  });
}

function reply(explanation: string, toolId = '', parameters: object[] = []) {
  return Response.json({
    status: 'completed',
    output: [
      {
        type: 'message',
        content: [{type: 'output_text', text: JSON.stringify({explanation, toolId, parameters})}]
      }
    ]
  });
}

test('WebMCP uses the current Toolbox input, stages only valid settings and unregisters on close', async () => {
  const tools = new Map<string, Tool>();
  const onPublish = openLab({
    async registerTool(tool: Tool, {signal}: {signal: AbortSignal}) {
      tools.set(tool.name, tool);
      signal.addEventListener('abort', () => tools.delete(tool.name));
    }
  });
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
  await expect.element(button('Assistant')).toBeVisible();
  expect(tools.size).toBe(0);
  await enableWebMcpInLab();
  await vi.waitFor(() => expect(tools.has('run_analysis_pipeline')).toBe(true));
  const list = tools.get('list_analysis_tools')!;
  const prepare = tools.get('prepare_analysis_tool')!;
  expect(await list.execute({})).toMatchObject({input: {rowCount: 2}});
  expect(await tools.get('describe_analysis_tool')!.execute({toolId: 'buffer'})).toMatchObject({
    defaults: {meters: 1000}
  });
  expect(confirm).not.toHaveBeenCalled();
  expect(await prepare.execute({toolId: 'buffer', values: {meters: -50}})).toMatchObject({
    error: expect.stringContaining('at least')
  });
  confirm.mockReturnValueOnce(false);
  expect(await prepare.execute({toolId: 'buffer', values: {meters: 50}})).toEqual({
    error: 'The user declined this action.'
  });
  expect(await prepare.execute({toolId: 'buffer', values: {meters: 50}})).toMatchObject({
    values: {meters: 50}
  });
  expect(confirm).toHaveBeenCalledTimes(2);
  await expect.element(page.getByLabelText('Distance (m)')).toHaveValue(50);
  const declined = {error: 'The user declined this action.'};
  confirm.mockReturnValueOnce(false);
  expect(await tools.get('show_analysis_layer')!.execute({layerId: '2'})).toEqual(declined);
  expect(await list.execute({})).toMatchObject({input: {layerId: '1', rowCount: 2}});
  confirm.mockReturnValueOnce(false);
  expect(await tools.get('run_analysis_tool')!.execute({toolId: 'extract'})).toEqual(declined);
  const filter = {
    toolId: 'filter',
    values: {field: 'score', operator: 'equals', value: '3'}
  };
  const runPipeline = tools.get('run_analysis_pipeline')!;
  const consentRequired = {error: 'Filter by attribute requires Allow row reads in chat.'};
  const runTool = tools.get('run_analysis_tool')!;
  expect(await runTool.execute(filter)).toEqual(consentRequired);
  expect(await runTool.execute({...filter, values: {...filter.values, value: '0'}})).toEqual(
    consentRequired
  );
  expect(await runPipeline.execute({steps: [filter, {toolId: 'extract'}]})).toEqual(
    consentRequired
  );
  expect(confirm).toHaveBeenCalledTimes(4);

  await button('Assistant').click();
  await page.getByText('Data access & settings').click();
  await page.getByText('Allow row reads', {exact: true}).click();
  await expect.element(rowAccess()).toBeChecked();
  confirm.mockReturnValueOnce(false);
  expect(await runPipeline.execute({steps: [filter, {toolId: 'extract'}], save: true})).toEqual(
    declined
  );
  const filteredPrompt = confirm.mock.lastCall?.[0];
  expect(filteredPrompt).toContain('"source":"step-1","publish":true');
  confirm.mockReturnValueOnce(false);
  expect(
    await runPipeline.execute({
      steps: [
        {...filter, keep: true, name: 'Matching sites'},
        {toolId: 'extract', source: 'active', name: 'All sites'}
      ],
      save: true
    })
  ).toEqual(declined);
  expect(confirm.mock.lastCall?.[0]).toContain(
    '"source":"active","publish":true,"outputName":"Matching sites"'
  );
  expect(confirm.mock.lastCall?.[0]).toContain(
    '"source":"active","publish":true,"outputName":"All sites"'
  );
  expect(confirm.mock.lastCall?.[0]).not.toBe(filteredPrompt);
  expect(confirm).toHaveBeenCalledTimes(6);
  expect(onPublish).not.toHaveBeenCalled();
  await page.getByText('Allow row reads', {exact: true}).click();
  await expect.element(rowAccess()).not.toBeChecked();
  await button('Toolbox').click();
  await page.getByLabelText('Input layer').selectOptions('2');
  expect(await list.execute({})).toMatchObject({input: {rowCount: 1}});
  expect(onPublish).not.toHaveBeenCalled();
  const read = tools.get('read_analysis_rows')!;
  expect(await read.execute({fields: ['weight']})).toMatchObject({
    error: expect.stringContaining('off')
  });
  await button('Assistant').click();
  await page.getByText('Data access & settings').click();
  const access = rowAccess();
  await page.getByText('Allow row reads', {exact: true}).click();
  await expect.element(access).toBeChecked();
  await expect.element(button('Assistant')).toHaveAttribute('aria-pressed', 'true');
  expect(await read.execute({fields: ['weight']})).toMatchObject({rows: [{weight: '5'}]});
  await button('New chat').click();
  await expect.element(access).not.toBeChecked();
  expect(await read.execute({fields: ['weight']})).toMatchObject({
    error: expect.stringContaining('off')
  });
  await toggleWebMcp(false);
  await vi.waitFor(() => expect(tools.size).toBe(0));
  expect(await list.execute({})).toEqual({error: 'Canceled.'});
  await toggleWebMcp(true);
  await vi.waitFor(() => expect(tools.has('run_analysis_pipeline')).toBe(true));
  const currentList = tools.get('list_analysis_tools')!;
  await button('Close analysis').click();
  expect(tools.size).toBe(0);
  expect(await currentList.execute({})).toEqual({error: 'Canceled.'});
});

test('a pasted key enables in-app suggestions without WebMCP and clearing it cancels a request', async () => {
  const onPublish = openLab({});
  const clipboard = vi.spyOn(navigator.clipboard, 'readText').mockResolvedValue('test-key');
  const text = JSON.stringify({
    toolId: 'buffer',
    explanation: 'Surround sites.',
    parameters: [{key: 'meters', value: 325}]
  });
  const request = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
    Response.json({
      status: 'completed',
      output: [{type: 'message', content: [{type: 'output_text', text}]}]
    })
  );
  await button('Assistant').click();
  await page.getByText(/Data access/).click();
  await page.getByText('OpenAI · gpt-6.3-astra · What’s shared?').click();
  await expect.element(page.getByText(/WebMCP is unavailable/)).toBeVisible();
  await page.getByLabelText('Insert field summary').selectOptions('score');
  await expect
    .element(page.getByLabelText('Message analysis assistant'))
    .toHaveValue('score (2 numeric values in 2 rows) has mean 3.5, median 3.5 and range 3 to 4.\n');
  await page.getByLabelText('Message analysis assistant').fill('Buffer each site by 325 m');
  await expect.element(button('Send')).toBeDisabled();
  await button('Paste key').click();
  expect(clipboard).toHaveBeenCalledOnce();
  expect(request).not.toHaveBeenCalled();
  await button('Send').click();
  await page.getByText('Suggested settings').click();
  await expect.element(page.getByText('325', {exact: true})).toBeVisible();
  await button('Review in Toolbox').click();
  await expect.element(page.getByLabelText('Distance (m)')).toHaveValue(325);
  expect(onPublish).not.toHaveBeenCalled();
  await button('Assistant').click();
  await page.getByLabelText('Message analysis assistant').fill('Try another buffer');
  request.mockImplementationOnce(
    (_url, options) =>
      new Promise((_resolve, reject) => {
        options?.signal?.addEventListener('abort', () => reject(new Error('Canceled')));
      })
  );
  await button('Send').click();
  const context = JSON.parse(JSON.parse(String(request.mock.calls[1][1]?.body)).input);
  expect(context.history).toEqual([
    expect.objectContaining({
      question: 'Buffer each site by 325 m',
      answer: 'Surround sites.',
      toolId: 'buffer'
    })
  ]);
  await button('Clear key').click();
  expect(request.mock.calls[1][1]?.signal?.aborted).toBe(true);
  await expect.element(button('Send')).toBeDisabled();
});

test('the map chat survives a Toolbox round trip and invalidates suggestions after refiltering', async () => {
  const {MapWorkspaceView} = await import('../src/workspace');
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:780px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
  });
  const sites = {
    name: 'Cities',
    features: parseMapFeatures('lon,lat,score,cost\n-1,50,3,14\n-2,52,4,11\n-3,49,6,10')
  };
  let workspace: ReturnType<typeof useMapWorkspace>;
  function Host() {
    workspace = useMapWorkspace([sites]);
    return createElement(MapWorkspaceView, {workspace});
  }
  root.render(createElement(Host));
  await button('Analysis chat').click();
  const text = JSON.stringify({
    toolId: 'rank',
    explanation: 'Rank by score.',
    parameters: []
  });
  const reply = () =>
    Response.json({
      status: 'completed',
      output: [{type: 'message', content: [{type: 'output_text', text}]}]
    });
  const request = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(reply())
    .mockResolvedValueOnce(reply());
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await page.getByLabelText('Message analysis assistant').fill('Use sk-proj-' + 'x'.repeat(64));
  await button('Send').click();
  await expect.element(page.getByText(/Remove the API key/)).toBeVisible();
  expect(request).not.toHaveBeenCalled();
  await page.getByLabelText('Message analysis assistant').fill('Rank the current field');
  await button('Send').click();
  await expect.element(button('Review in Toolbox')).toBeVisible();
  workspace!.setLayerStyle(workspace!.active, {...workspace!.current!.style, field: 'cost'});
  await expect.element(page.getByText('Color by cost')).toBeVisible();
  await button('Review in Toolbox').click();
  await expect.element(page.getByLabelText('Value', {exact: true})).toHaveValue('score');
  await button('Assistant').click();
  await button('Chat beside map').click();
  await expect.element(page.getByText('Rank by score.')).toBeVisible();
  workspace!.updateFilters({spatial: new Set([0, 1])});
  await expect.element(page.getByText(/2 of 3 rows/)).toBeVisible();
  await page.getByLabelText('Message analysis assistant').fill('Repeat for the filtered rows');
  await button('Send').click();
  const context = JSON.parse(JSON.parse(String(request.mock.calls[1][1]?.body)).input);
  expect(context.history[0]).toMatchObject({
    toolId: 'rank',
    sameSelection: false
  });
  await expect.element(button('Review in Toolbox')).toBeVisible();
  workspace!.updateFilters({spatial: new Set([1, 2])});
  await expect.element(button('Review in Toolbox')).not.toBeInTheDocument();
  await button('New chat').click();
  await expect.element(page.getByText('Rank by score.')).not.toBeInTheDocument();
  expect(workspace!.processing.history).toHaveLength(0);
});

test('batch runs go directly to the map, with optional review from history', async () => {
  const tools = new Map<string, Tool>();
  const publish = openLab({
    registerTool(tool: Tool) {
      tools.set(tool.name, tool);
    }
  });
  vi.spyOn(window, 'confirm').mockReturnValue(true);
  await enableWebMcpInLab();
  await vi.waitFor(() => expect(tools.has('run_analysis_pipeline')).toBe(true));
  await tools.get('prepare_analysis_tool')!.execute({toolId: 'extract'});
  await page.getByText(/Apply to more layers/).click();
  await page.getByRole('checkbox', {name: 'Station'}).click();
  await button('Run 2 layers').click();
  await vi.waitFor(() => expect(publish).toHaveBeenCalledOnce(), {timeout: 10000});
  expect(publish.mock.calls[0][0]).toHaveLength(2);
  expect(document.querySelector('.result-preview')).toBeNull();
  await button('History').click();
  await page.getByRole('button', {name: 'Preview', exact: true}).nth(1).click();
  await page.getByLabelText('Result layer name').fill('Edited preview');
  await page.getByLabelText('Result color field').selectOptions('weight');
  const request = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
    Response.json({
      status: 'completed',
      output: [
        {
          type: 'message',
          content: [
            {
              type: 'output_text',
              text: JSON.stringify({
                toolId: '',
                explanation: 'Check the sample size.',
                parameters: []
              })
            }
          ]
        }
      ]
    })
  );
  await button('Discuss result').click();
  await expect.element(page.getByText(/Preview · Extract filtered features · 1 → 1/)).toBeVisible();
  const editor = page.getByLabelText('Message analysis assistant');
  expect((editor.element() as HTMLTextAreaElement).value).toContain('What did this run find');
  expect(await tools.get('list_analysis_tools')!.execute({})).not.toHaveProperty('input.fields');
  expect(await tools.get('read_analysis_schema')!.execute({})).toMatchObject({
    rowCount: 1,
    fields: expect.arrayContaining(['weight'])
  });
  expect(request).not.toHaveBeenCalled();
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await button('Send').click();
  await expect.element(page.getByText('Check the sample size.')).toBeVisible();
  const context = JSON.parse(JSON.parse(String(request.mock.calls[0][1]?.body)).input);
  expect(context.input).toEqual({layerId: '2', runId: expect.any(String)});
  expect(context.observations).toEqual([]);
  expect(JSON.stringify(context)).not.toMatch(/Edited preview|Station|weight|mean is/);
  await button('Back to preview').click();
  await expect.element(page.getByLabelText('Result layer name')).toHaveValue('Edited preview');
  expect(publish).toHaveBeenCalledOnce();
});

test('chat pipeline saves need separate approval and undo restores the existing workflow', async () => {
  const {MapWorkspaceView} = await import('../src/workspace');
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:780px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
  });
  const sites = {
    name: 'Private sites',
    features: parseMapFeatures('lon,lat,score\n-1,50,3\n-2,52,4\n-3,49,6\n-4,50,8\n-5,52,11')
  };
  let workspace: ReturnType<typeof useMapWorkspace>;
  function Host() {
    workspace = useMapWorkspace([sites]);
    return createElement(MapWorkspaceView, {workspace});
  }
  root.render(createElement(Host));
  await button('Analysis chat').click();
  workspace!.setProcessing(state => ({...state, workflow: emptyWorkflow('My draft')}));
  const confirmation = vi
    .spyOn(window, 'confirm')
    .mockReturnValueOnce(true)
    .mockReturnValueOnce(false)
    .mockReturnValue(true);
  const pipeline = {
    layerId: '1',
    save: true,
    name: 'Ranking',
    steps: [{toolId: 'extract'}, {toolId: 'rank', values: {field: 'score'}}]
  };
  const request = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(call('run_analysis_pipeline', pipeline))
    .mockResolvedValueOnce(call('summarize_analysis_field', {}))
    .mockResolvedValueOnce(reply('The ranking is on the map.'))
    .mockResolvedValueOnce(call('run_analysis_pipeline', pipeline))
    .mockResolvedValueOnce(reply('Ranking saved.'))
    .mockResolvedValueOnce(call('show_analysis_layer', {layerId: '1'}))
    .mockResolvedValueOnce(reply('Source restored.'));
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  const editor = page.getByLabelText('Message analysis assistant');
  await editor.fill('Rank my sites and explain');
  await button('Send').click();
  await expect.element(page.getByText('The ranking is on the map.')).toBeVisible();
  const context = (index: number) =>
    JSON.parse(JSON.parse(String(request.mock.calls[index][1]?.body)).input);
  expect(context(0).input).toEqual({layerId: '1'});
  expect(context(0).observations).toEqual([]);
  expect(context(1).observations[0].output.steps).toHaveLength(2);
  expect(context(1).observations[0].output).not.toHaveProperty('findings');
  expect(context(1).observations[0].output.workflowSaved).toBe(false);
  expect(context(2).observations[1].output).toEqual({error: expect.stringContaining('off')});
  expect(confirmation).toHaveBeenNthCalledWith(
    2,
    'Replace the current workflow "My draft" with "Ranking"?'
  );
  expect(workspace!.processing.workflow?.name).toBe('My draft');
  expect(workspace!.layers).toHaveLength(2);
  expect(workspace!.processing.history[0].outputId).toBe(workspace!.active);
  await editor.fill('Run again and save the workflow');
  await button('Send').click();
  await expect.element(page.getByText('Ranking saved.')).toBeVisible();
  expect(context(4).observations[0].output.workflowSaved).toBe(true);
  expect(workspace!.processing.workflow?.name).toBe('Ranking');
  await button('Hide analysis chat').click();
  await button('Analysis chat').click();
  await button('Undo assistant workflow save').click();
  await vi.waitFor(() => expect(workspace!.processing.workflow?.name).toBe('My draft'));
  expect(workspace!.layers).toHaveLength(3);
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await editor.fill('Show the source again');
  await button('Send').click();
  await expect.element(page.getByText('Source restored.')).toBeVisible();
  for (const [, options] of request.mock.calls) {
    expect(JSON.parse(String(options?.body))).toMatchObject({
      model: 'gpt-6.3-astra',
      reasoning: {effort: 'medium'}
    });
  }
  expect(context(5).observations).toEqual([]);
  expect(workspace!.active).toBe('1');
  expect(workspace!.layers[0].visible).toBe(true);
  expect(workspace!.layers[0].id).toBe('1');
}, 20000);

async function mountWorkspace(name: string, open = 'Analysis chat') {
  const {MapWorkspaceView} = await import('../src/workspace');
  const host = document.createElement('div');
  host.style.cssText = 'width:1250px;height:780px';
  document.body.append(host);
  const root = createRoot(host);
  const dataset = {
    name,
    features: parseMapFeatures('lon,lat,score,cost\n-1,50,3,8\n-2,52,4,7\n-3,49,6,6')
  };
  let workspace: ReturnType<typeof useMapWorkspace>;
  function Host() {
    workspace = useMapWorkspace([dataset]);
    return createElement(MapWorkspaceView, {workspace});
  }
  root.render(createElement(Host));
  onTestFinished(() => {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
  });
  await button(open).click();
  return () => workspace;
}

function trackBrowserTools() {
  const descriptor = Object.getOwnPropertyDescriptor(document, 'modelContext');
  const tools = new Map<string, Tool>();
  Object.defineProperty(document, 'modelContext', {
    configurable: true,
    value: {
      registerTool(tool: Tool, {signal}: {signal: AbortSignal}) {
        tools.set(tool.name, tool);
        signal.addEventListener('abort', () => tools.delete(tool.name));
      }
    }
  });
  onTestFinished(() => {
    if (descriptor) Object.defineProperty(document, 'modelContext', descriptor);
    else Reflect.deleteProperty(document, 'modelContext');
  });
  return tools;
}

test('pipeline approval identifies same-named map layers by their resolved IDs', async () => {
  const tools = trackBrowserTools();
  const workspace = await mountWorkspace('Sites');
  const sourceId = workspace().active;
  const targets = workspace().addLayers(
    [51, 52].map(latitude => ({
      name: 'Sites',
      features: parseMapFeatures(`lon,lat,score\n-1,${latitude},4`)
    }))
  );
  await vi.waitFor(() => expect(workspace().layers).toHaveLength(3));
  await page.getByText('Data access & settings').click();
  await toggleWebMcp(true);
  await vi.waitFor(() => expect(tools.has('run_analysis_pipeline')).toBe(true));
  const confirmation = vi.spyOn(window, 'confirm').mockReturnValue(false);
  const pipeline = tools.get('run_analysis_pipeline')!;
  for (const target of targets) {
    expect(
      await pipeline.execute({
        layerId: sourceId,
        steps: [{toolId: 'merge-layers', source: sourceId, values: {target: target.id}}]
      })
    ).toEqual({error: 'The user declined this action.'});
  }
  const prompts = confirmation.mock.calls.map(([message]) => message);
  expect(prompts).toHaveLength(2);
  expect(prompts[0]).not.toBe(prompts[1]);
  for (const [index, message] of prompts.entries()) {
    if (message === undefined) throw new Error('Expected a workflow approval message.');
    const step = JSON.parse(message.split('\n')[1]);
    expect(Object.values(step.layerIds)).toEqual([sourceId, targets[index].id]);
  }
  expect(workspace().layers).toHaveLength(3);
});

test('browser pipeline save denial preserves the draft and recovery undoes only the last save', async () => {
  const tools = trackBrowserTools();
  const workspace = await mountWorkspace('Browser workflow sites', 'Processing toolbox');
  const draft = emptyWorkflow('Browser draft');
  workspace().setProcessing(state => ({...state, workflow: draft}));
  await enableWebMcpInLab();
  await vi.waitFor(() => expect(tools.has('run_analysis_pipeline')).toBe(true));
  const run = tools.get('run_analysis_pipeline')!;
  const confirm = vi
    .spyOn(window, 'confirm')
    .mockReturnValueOnce(true)
    .mockReturnValueOnce(false)
    .mockReturnValue(true);
  const requestSave = (name: string) =>
    run.execute({layerId: '1', steps: [{toolId: 'extract', engine: 'CPU'}], name, save: true});

  expect(await requestSave('Declined workflow')).toMatchObject({
    workflowSaved: false,
    steps: [{toolId: 'extract', engine: 'CPU'}]
  });
  expect(workspace().processing.workflow).toBe(draft);
  expect(confirm).toHaveBeenNthCalledWith(
    2,
    'Replace the current workflow "Browser draft" with "Declined workflow"?'
  );
  expect(await requestSave('First workflow')).toMatchObject({workflowSaved: true});
  await vi.waitFor(() => expect(workspace().processing.workflow?.name).toBe('First workflow'));
  const first = workspace().processing.workflow;
  expect(await requestSave('Second workflow')).toMatchObject({workflowSaved: true});
  await vi.waitFor(() => expect(workspace().processing.workflow?.name).toBe('Second workflow'));
  const layerCount = workspace().layers.length;
  await button('Close analysis').click();
  await button('Analysis chat').click();
  await expect
    .element(page.getByText(/Last run · Extract filtered features · 3 → 3 rows · CPU/))
    .toBeVisible();
  await button('Undo assistant workflow save').click();
  await vi.waitFor(() => expect(workspace().processing.workflow).toBe(first));
  expect(workspace().layers).toHaveLength(layerCount);
  await expect.element(button('Undo assistant workflow save')).not.toBeInTheDocument();
}, 20000);

test('restores and cross-project undo or redo clear chat, draft, consent and outstanding actions', async () => {
  const tools = trackBrowserTools();
  const workspace = await mountWorkspace('Project A sites');
  const project = saveMapProject(
    createWorkspaceState([
      {name: 'Project B sites', features: parseMapFeatures('lon,lat,score\n-1,50,27')}
    ]).present,
    {
      camera: {longitude: 0, latitude: 0, zoom: 4},
      basemap: 'Light',
      showLabels: true,
      showGrid: false,
      comparison: '',
      split: 0.5
    }
  );
  const request = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(reply('Private A conversation.'))
    .mockImplementationOnce(
      (_url, options) =>
        new Promise((_resolve, reject) =>
          options?.signal?.addEventListener('abort', () => reject(new Error('Canceled')))
        )
    )
    .mockResolvedValueOnce(reply('Private B conversation.'))
    .mockResolvedValueOnce(reply('Clean context.'));
  const settings = page.getByText('Data access & settings');
  const editor = page.getByLabelText('Message analysis assistant');
  const send = async (question: string) => {
    await editor.fill(question);
    await button('Send').click();
  };
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await settings.click();
  await rowAccess().click();
  await toggleWebMcp(true);
  await vi.waitFor(() => expect(tools.has('read_analysis_rows')).toBe(true));
  const previousRead = tools.get('read_analysis_rows')!;
  expect(await previousRead.execute({fields: ['score']})).toHaveProperty('rows');
  await send('Remember A');
  await expect.element(page.getByText('Private A conversation.')).toBeVisible();
  await send('Wait for A');
  await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(2));
  workspace().restoreProject(project);
  await expect.element(page.getByText('Private A conversation.')).not.toBeInTheDocument();
  await expect.element(editor).toHaveValue('');
  await settings.click();
  await expect.element(rowAccess()).not.toBeChecked();
  await expect.element(webMcpSwitch()).not.toBeChecked();
  expect(request.mock.calls[1][1]?.signal?.aborted).toBe(true);
  expect(await previousRead.execute({fields: ['score']})).toEqual({error: 'Canceled.'});
  await toggleWebMcp(true);
  await vi.waitFor(() => expect(tools.has('read_analysis_rows')).toBe(true));
  expect(await tools.get('read_analysis_rows')!.execute({fields: ['score']})).toEqual({
    error: expect.stringContaining('Row access is off')
  });
  await rowAccess().click();
  await send('Remember B');
  await expect.element(page.getByText('Private B conversation.')).toBeVisible();
  await editor.fill('Draft for B');
  workspace().undo();
  await expect.element(page.getByText('Private B conversation.')).not.toBeInTheDocument();
  await settings.click();
  await expect.element(rowAccess()).not.toBeChecked();
  await expect.element(editor).toHaveValue('');
  await rowAccess().click();
  workspace().redo();
  await expect
    .element(page.getByRole('region', {name: 'Analysis chat'}).getByText('Project B sites'))
    .toBeVisible();
  await settings.click();
  await expect.element(rowAccess()).not.toBeChecked();
  await expect.element(editor).toHaveValue('');
  await send('Follow up in B');
  await expect.element(page.getByText('Clean context.')).toBeVisible();
  for (const index of [2, 3]) {
    const context = JSON.parse(JSON.parse(String(request.mock.calls[index][1]?.body)).input);
    expect(context.history).toEqual([]);
  }
});

test('in-app attribute filters with row access off cannot report a match', async () => {
  const workspace = await mountWorkspace('Private measurements');
  const confirmation = vi.spyOn(window, 'confirm').mockReturnValue(true);
  const request = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(
      call('run_analysis_tool', {
        toolId: 'filter',
        values: {field: 'score', operator: 'above', value: '3'}
      })
    )
    .mockResolvedValueOnce(reply('Row access is needed.'));
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await page.getByLabelText('Message analysis assistant').fill('Filter by score');
  await button('Send').click();
  await expect.element(page.getByText('Row access is needed.')).toBeVisible();
  const {observations} = JSON.parse(JSON.parse(String(request.mock.calls[1][1]?.body)).input);
  expect(observations[0].output).toEqual({
    error: 'Filter by attribute requires Allow row reads in chat.'
  });
  expect(confirmation).not.toHaveBeenCalled();
  expect(workspace().layers).toHaveLength(1);
  expect(workspace().processing.history).toHaveLength(0);
});

test('only the executed proposal gets Result on map when two turns suggest the same tool', async () => {
  const workspace = await mountWorkspace('Proposal sites');
  const request = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(reply('Rank the scores.', 'rank', [{key: 'field', value: 'score'}]))
    .mockResolvedValueOnce(reply('Rank the costs.', 'rank', [{key: 'field', value: 'cost'}]))
    .mockResolvedValueOnce(reply('The score ranking is on the map.'));
  const editor = page.getByLabelText('Message analysis assistant');
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await editor.fill('Suggest ranking by score');
  await button('Send').click();
  await expect.element(page.getByText('Rank the scores.')).toBeVisible();
  await editor.fill('Suggest ranking by cost');
  await button('Send').click();
  await expect.element(page.getByText('Rank the costs.')).toBeVisible();
  const first = page.getByRole('article').filter({hasText: 'Rank the scores.'});
  const second = page.getByRole('article').filter({hasText: 'Rank the costs.'});
  await first.getByRole('button', {name: 'Run on map'}).click();
  await expect.element(first.getByText('Result on map', {exact: true})).toBeVisible();
  await expect
    .element(second.getByText('Input changed. Ask for an updated suggestion.'))
    .toBeVisible();
  const [run] = workspace().processing.history;
  expect(['CPU', 'WebGPU']).toContain(run.engine);
  await editor.fill('Continue from the result I ran');
  await button('Send').click();
  await expect.element(page.getByText('The score ranking is on the map.')).toBeVisible();
  const {history} = JSON.parse(JSON.parse(String(request.mock.calls[2][1]?.body)).input);
  expect(history[0].runs).toEqual([
    {runId: run.id, toolId: run.toolId, outputId: run.outputId, engine: run.engine}
  ]);
  expect(history[1]).not.toHaveProperty('runs');
});

test('running an older proposal twice retains the run metadata for each result', async () => {
  const workspace = await mountWorkspace('Proposal sites');
  const sourceId = workspace().active;
  const request = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(reply('Extract the sites.', 'extract'));
  for (let index = 1; index <= 4; index++)
    request.mockResolvedValueOnce(reply('Context reply ' + index));
  request
    .mockResolvedValueOnce(reply('First result explained.'))
    .mockResolvedValueOnce(reply('Second result explained.'))
    .mockResolvedValueOnce(reply('First result revisited.'))
    .mockResolvedValueOnce(reply('Fresh conversation.'));
  const editor = page.getByLabelText('Message analysis assistant');
  const send = async (question: string) => {
    await editor.fill(question);
    await button('Send').click();
  };
  const requestContext = (index: number) =>
    JSON.parse(JSON.parse(String(request.mock.calls[index][1]?.body)).input);
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  await send('Suggest an extraction');
  const proposal = page.getByRole('article').filter({hasText: 'Extract the sites.'});
  const run = proposal.getByRole('button', {name: 'Run on map'});
  for (let index = 1; index <= 4; index++) {
    await send('Question ' + index);
    await expect.element(page.getByText('Context reply ' + index, {exact: true})).toBeVisible();
  }

  await run.click();
  await expect.element(proposal.getByText('Result on map', {exact: true})).toBeVisible();
  const [first] = workspace().processing.history;
  await send('What did the first run produce?');
  await expect.element(page.getByText('First result explained.', {exact: true})).toBeVisible();
  expect(requestContext(5).history.map((turn: {question: string}) => turn.question)).toEqual([
    'Question 1',
    'Question 2',
    'Question 3',
    'Question 4'
  ]);
  expect(requestContext(5).input).toEqual({
    layerId: first.outputId,
    runId: first.id,
    proposalRun: {
      runId: first.id,
      toolId: first.toolId,
      outputId: first.outputId,
      engine: first.engine
    }
  });

  const layerSelector = page.getByLabelText('Show map layer');
  await layerSelector.selectOptions(sourceId);
  await run.click();
  await expect.element(proposal.getByText('Result on map', {exact: true})).toBeVisible();
  const [second] = workspace().processing.history;
  expect(second.id).not.toBe(first.id);
  await send('What did the second run produce?');
  await expect.element(page.getByText('Second result explained.', {exact: true})).toBeVisible();
  expect(requestContext(6).input).toEqual({
    layerId: second.outputId,
    runId: second.id,
    proposalRun: {
      runId: second.id,
      toolId: second.toolId,
      outputId: second.outputId,
      engine: second.engine
    }
  });

  await layerSelector.selectOptions(first.outputId!);
  await send('Revisit the first run');
  await expect.element(page.getByText('First result revisited.', {exact: true})).toBeVisible();
  expect(requestContext(7).input).toEqual(requestContext(5).input);

  await button('New chat').click();
  await send('Start over');
  await expect.element(page.getByText('Fresh conversation.', {exact: true})).toBeVisible();
  expect(requestContext(8)).toMatchObject({history: []});
  expect(requestContext(8).input).toEqual({layerId: first.outputId});
}, 20000);

test('proposal review shows exact IDs for duplicate-named primary and target layers', async () => {
  const workspace = await mountWorkspace('Sites');
  const sourceId = workspace().active;
  const targets = workspace().addLayers(
    [51, 52].map(latitude => ({
      name: 'Sites',
      features: parseMapFeatures(`lon,lat,score\n-1,${latitude},4`)
    }))
  );
  workspace().focusLayer(sourceId);
  await vi.waitFor(() => {
    expect(workspace().layers).toHaveLength(3);
    expect(workspace().active).toBe(sourceId);
  });
  const request = vi.spyOn(globalThis, 'fetch');
  for (const [index, target] of targets.entries()) {
    request.mockResolvedValueOnce(
      reply('Search target ' + (index + 1), 'nearest', [{key: 'target', value: target.id}])
    );
  }
  await page.getByLabelText('OpenAI API key').fill('fake-key');
  for (const [index, target] of targets.entries()) {
    const number = index + 1;
    await page.getByLabelText('Message analysis assistant').fill('Suggest search ' + number);
    await button('Send').click();
    const proposal = page.getByRole('article').filter({hasText: 'Search target ' + number});
    await expect
      .element(proposal.getByText(`Sites [${sourceId}] · 3 rows`, {exact: true}))
      .toBeVisible();
    await expect.element(proposal.getByText(`Sites [${target.id}]`, {exact: true})).toBeVisible();
    await expect.element(proposal.getByRole('button', {name: 'Run on map'})).toBeEnabled();
  }
});
