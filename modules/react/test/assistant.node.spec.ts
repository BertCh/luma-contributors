// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import {resolveConfig} from 'vite';
import {localAssistantPlugin} from '../../../examples/deck/react-spatial-analysis/vite-local-assistant';
import {parseMapFeatures} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {
  describeTool,
  prepareTool,
  readAssistantData
} from '../src/workspace/processing/assistant-tools';
import {readProcessing} from '../src/workspace/processing/history';
import {askOpenAI, type ChatTurn} from '../src/workspace/processing/openai';

const layer = createLayer(
  {
    name: 'Secret filename',
    source: 'Private path',
    features: parseMapFeatures(
      'lon,lat,name,score\n-72.123,50,Private site,123456\n-75,51,Elsewhere,5'
    )
  },
  'sites'
);
const input = {layer, layers: [layer], kind: layer.kind, rows: [0]};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

test('only local staging can auto-connect and Vite exposes just a boolean to clients', async () => {
  const key = 'fake-staging-key';
  vi.stubEnv('OPENAI_API_KEY', key);
  for (const [mode, command, host, preview, enabled] of [
    ['staging', 'serve', '127.0.0.1', false, true],
    ['staging', 'serve', 'localhost', false, true],
    ['staging', 'serve', '0.0.0.0', false, false],
    ['staging', 'serve', 'localhost', true, false],
    ['staging', 'build', 'localhost', false, false],
    ['development', 'serve', 'localhost', false, false]
  ] as const) {
    const config = await resolveConfig(
      {configFile: false, mode, envDir: false, server: {host}, plugins: [localAssistantPlugin()]},
      command,
      mode,
      mode,
      preview
    );
    expect(Boolean(config.define?.['__ATLAS_LOCAL_OPENAI__'])).toBe(enabled);
    expect(JSON.stringify([config.env, config.define])).not.toContain(key);
  }
});

test('assistant settings use Toolbox defaults, filtered rows and validation', () => {
  expect(describeTool(input, 'buffer').defaults).toEqual({meters: 1000});
  expect(prepareTool(input, 'buffer').values).toEqual({meters: 1000});
  expect(() => prepareTool(input, 'buffer', {meters: -1})).toThrow(/at least/);
  expect(() => prepareTool(input, 'buffer', {meters: '25'})).toThrow(/number/);
  expect(() => prepareTool(input, 'buffer', {meters: {}})).toThrow(/Invalid/);
  expect(() => prepareTool(input, 'buffer', JSON.parse('{"__proto__":true}'))).toThrow(/Unknown/);
  expect(() => prepareTool(input, 'measure')).toThrow(/layer/);
  expect(() => prepareTool(input, 'standardize')).toThrow(/at least/);
  expect(() => prepareTool(input, 'delete')).toThrow(/Toolbox/);
});

test('assistant tool descriptions retain the available engines and their inference differences', () => {
  expect(describeTool(input, 'emerging-hot-spots')).toMatchObject({
    engines: ['WebGPU', 'CPU'],
    engineDifferences: {WebGPU: expect.stringContaining('across the whole cube')}
  });
});

function answer(parameters: unknown) {
  const text = JSON.stringify({toolId: 'buffer', explanation: 'Surround each site.', parameters});
  return Response.json({
    status: 'completed',
    output: [
      {type: 'reasoning'},
      {type: 'message', phase: 'commentary', content: [{type: 'output_text', text: 'Checking…'}]},
      {type: 'message', phase: 'final_answer', content: [{type: 'output_text', text}]}
    ]
  });
}

test('the initial model request offers tools without sending feature data or project details', async () => {
  const request = vi.fn<typeof fetch>().mockResolvedValue(answer([{key: 'meters', value: 250}]));
  vi.stubGlobal('fetch', request);
  const signal = new AbortController().signal;
  const result = await askOpenAI(input, 'Buffer by 250 m', ' fake-credential ', signal);
  expect(result.draft?.values).toEqual({meters: 250});
  expect(request).toHaveBeenCalledExactlyOnceWith(
    'https://api.openai.com/v1/responses',
    expect.objectContaining({
      signal: expect.any(AbortSignal),
      method: 'POST',
      redirect: 'error',
      credentials: 'omit'
    })
  );
  expect(new Headers(request.mock.calls[0][1]?.headers).get('Authorization')).toBe(
    'Bearer fake-credential'
  );
  const body = String(request.mock.calls[0][1]?.body);
  expect(body).not.toMatch(/Private|Secret|72\.123|123456|fake-credential|Elsewhere/);
  const payload = JSON.parse(body);
  expect(payload).toMatchObject({
    model: 'gpt-6.3-astra',
    reasoning: {effort: 'medium'},
    max_output_tokens: 4096,
    store: false,
    parallel_tool_calls: false,
    text: {format: {type: 'json_schema', strict: true}}
  });
  const context = JSON.parse(payload.input);
  expect(context.input).toEqual({layerId: layer.id});
  expect(context.observations).toEqual([]);
  expect(payload.tools).toContainEqual(
    expect.objectContaining({type: 'function', name: 'list_analysis_tools'})
  );
});

test('provider errors stay private and invalid assistant proposals fail closed', async () => {
  const request = vi
    .fn<typeof fetch>()
    .mockResolvedValueOnce(new Response('secret part of key', {status: 401}))
    .mockResolvedValueOnce(Response.json({status: 'incomplete'}))
    .mockResolvedValueOnce(answer([{key: 'meters', value: -1}]))
    .mockResolvedValueOnce(
      answer([
        {key: 'meters', value: 2},
        {key: 'meters', value: 3}
      ])
    );
  vi.stubGlobal('fetch', request);
  const ask = () => askOpenAI(input, 'Make buffers', 'secret', new AbortController().signal);
  await expect(ask()).rejects.toThrow(/^Check your OpenAI API key and model access\.$/);
  await expect(ask()).rejects.toThrow(/incomplete/);
  const invalid = await ask();
  expect(invalid).toMatchObject({
    explanation: 'Surround each site.',
    issue: expect.stringContaining('at least')
  });
  expect(invalid.draft).toBeUndefined();
  expect(invalid.settings).toBeUndefined();
  await expect(ask()).rejects.toThrow(/incomplete/);
});

test('messages containing a credential are blocked before fetch and stalled requests expire', async () => {
  const request = vi
    .fn<typeof fetch>()
    .mockImplementation(
      (_url, options) =>
        new Promise((_resolve, reject) =>
          options?.signal?.addEventListener('abort', () => reject(options.signal?.reason))
        )
    );
  vi.stubGlobal('fetch', request);
  const controller = new AbortController();
  await expect(
    askOpenAI(input, 'Use sk-proj-' + 'x'.repeat(64), 'test', controller.signal)
  ).rejects.toThrow(/Remove the API key/);
  expect(request).not.toHaveBeenCalled();
  const deadline = new AbortController();
  const timer = vi.spyOn(AbortSignal, 'timeout').mockReturnValue(deadline.signal);
  try {
    const pending = askOpenAI(input, 'Try a buffer', 'test', controller.signal);
    deadline.abort();
    await expect(pending).rejects.toThrow(/too long/);
    expect(controller.signal.aborted).toBe(false);
  } finally {
    timer.mockRestore();
  }
});

test('a canceled assistant turn never starts a provider request', async () => {
  const request = vi.fn<typeof fetch>().mockResolvedValue(answer([]));
  vi.stubGlobal('fetch', request);
  await expect(
    askOpenAI(input, 'Buffer the sites', 'test', AbortSignal.abort())
  ).rejects.toMatchObject({
    name: 'AbortError'
  });
  expect(request).not.toHaveBeenCalled();
});

test('follow-ups mark equal-size filter changes and omit old turns and private data', async () => {
  const request = vi.fn<typeof fetch>().mockResolvedValue(answer([]));
  vi.stubGlobal('fetch', request);
  const turns: ChatTurn[] = Array.from({length: 10}, (_, index) => ({
    question: 'Question ' + index,
    explanation: 'Answer',
    label: layer.name,
    layerId: layer.id,
    colorField: 'score',
    rowCount: 1,
    features: new WeakRef(index === 8 ? [...layer.features] : layer.features),
    selection: new WeakRef(index >= 8 ? input.rows : [1])
  }));
  await askOpenAI(input, 'What changed?', 'test', new AbortController().signal, turns);
  const body = String(request.mock.calls[0][1]?.body);
  const {history} = JSON.parse(JSON.parse(body).input);
  expect(history).toHaveLength(4);
  expect(history[0]).toMatchObject({question: 'Question 6', sameSelection: false});
  expect(history[2]).toMatchObject({question: 'Question 8', sameSelection: false});
  expect(history[3]).toMatchObject({question: 'Question 9', sameSelection: true});
  expect(body).not.toContain(layer.name);
});

test('follow-up run history includes a proposal execution and retains the most recent runs', async () => {
  const request = vi.fn<typeof fetch>().mockResolvedValue(answer([]));
  vi.stubGlobal('fetch', request);
  const runs = Array.from({length: 12}, (_, index) => ({runId: 'run-' + index, toolId: 'extract'}));
  const execution = {runId: 'proposal', toolId: 'rank', outputId: 'ranked', engine: 'WebGPU'};
  const turn: ChatTurn = {
    question: 'Earlier question',
    explanation: 'Earlier explanation',
    label: layer.name,
    layerId: layer.id,
    colorField: 'score',
    rowCount: 1,
    features: new WeakRef(layer.features),
    selection: new WeakRef(input.rows),
    runs,
    execution
  };
  await askOpenAI(input, 'Continue', 'test', new AbortController().signal, [turn]);
  const {history} = JSON.parse(JSON.parse(String(request.mock.calls[0][1]?.body)).input);
  expect(history[0].runs).toEqual([...runs.slice(1), execution]);
});

test('follow-ups resolve older proposal executions against the active output', async () => {
  const request = vi.fn<typeof fetch>().mockImplementation(async () => answer([]));
  vi.stubGlobal('fetch', request);
  const first = {runId: 'first', toolId: 'rank', outputId: 'first-output', engine: 'CPU'};
  const second = {runId: 'second', toolId: 'rank', outputId: 'second-output', engine: 'WebGPU'};
  const turns: ChatTurn[] = Array.from({length: 5}, (_, index) => ({
    question: 'Question ' + index,
    explanation: 'Answer',
    label: layer.name,
    layerId: layer.id,
    colorField: 'score',
    rowCount: 1,
    features: new WeakRef(layer.features),
    selection: new WeakRef(input.rows),
    execution: index === 0 ? second : undefined
  }));
  for (const [index, run] of [second, first].entries()) {
    const resultLayer = {...layer, id: run.outputId};
    const selected = {...input, layer: resultLayer, layers: [resultLayer]};
    await askOpenAI(selected, 'Continue', 'test', new AbortController().signal, turns, {
      proposalRuns: [second, first],
      current: () => selected,
      execute: vi.fn(),
      report: vi.fn()
    });
    const context = JSON.parse(JSON.parse(String(request.mock.calls[index][1]?.body)).input);
    expect(context.input).toEqual({
      layerId: run.outputId,
      runId: run.runId,
      proposalRun: run
    });
    expect(context.history.map((exchange: {question: string}) => exchange.question)).toEqual([
      'Question 1',
      'Question 2',
      'Question 3',
      'Question 4'
    ]);
  }
});

test('raw reads honor filters, column projection and paging independently of aggregate tests', async () => {
  const {readRows, describeFindings} = await import('../src/workspace/processing/findings');
  const dataset = {
    ...layer,
    summary: [{label: 'Included', value: 2}],
    table: [{Test: 'Moran’s I', Statistic: 0.6, 'Randomization p': 0.002}]
  };
  const selected = {...input, layer: dataset};
  expect(readRows(selected, {fields: ['score']})).toEqual({
    layerId: layer.id,
    count: 1,
    offset: 0,
    rows: [{score: '123456'}]
  });
  expect(
    readRows({...selected, rows: [0, 1]}, {fields: ['score'], sortBy: 'score', limit: 1}).rows
  ).toEqual([{score: '5'}]);
  expect(readRows(selected, {fields: ['Test'], table: true}).rows).toEqual([{Test: 'Moran’s I'}]);
  expect(() => readRows(selected, {fields: ['score'], limit: 11})).toThrow();
  expect(() => readRows(selected, {fields: ['geometry']})).toThrow();
  expect(readAssistantData('read_analysis_findings', selected, {}, [], false)).toEqual({
    error: expect.stringContaining('Row access is off')
  });
  expect(describeFindings(dataset, 'extract')?.tests).toBeUndefined();
});

test('automatic summaries require row consent even when a derived layer has five rows', () => {
  const derived = createLayer(
    {name: 'Merged copies', features: Array(5).fill(layer.features[0])},
    'merged'
  );
  const selected = {
    layer: derived,
    layers: [layer, derived],
    kind: derived.kind,
    rows: [0, 1, 2, 3, 4]
  };
  expect(
    readAssistantData('summarize_analysis_field', selected, {field: 'score'}, [], false)
  ).toEqual({error: expect.stringContaining('Row access is off')});
  expect(
    readAssistantData('summarize_analysis_field', selected, {field: 'score'}, [], true)
  ).toHaveProperty('distribution', expect.objectContaining({count: 5, mean: 123456}));
});

test('restored run metadata cannot grant access to imported table or summary values', () => {
  const report = {
    ...layer,
    table: [{Test: 'Private site', Statistic: 123456}],
    summary: [{label: 'Private site', value: 123456}]
  };
  const {history} = readProcessing(
    {
      pinned: [],
      history: [
        {
          id: 'imported',
          toolId: 'global-spatial',
          engine: 'CPU',
          source: 'Private path',
          layerId: '0',
          outputId: '0',
          inputCount: 2,
          outputCount: 2,
          date: 1,
          milliseconds: 1,
          values: {}
        }
      ]
    },
    [report]
  );
  const selected = {...input, layer: report, layers: [report]};
  for (const args of [{}, {runId: 'imported'}]) {
    expect(readAssistantData('read_analysis_findings', selected, args, history, false)).toEqual({
      error: expect.stringContaining('Row access is off')
    });
  }
  expect(
    readAssistantData('read_analysis_findings', selected, {runId: 'imported'}, history, true)
  ).toHaveProperty('engine', 'CPU');
  expect(
    readAssistantData(
      'read_analysis_rows',
      selected,
      {fields: ['Statistic'], table: true},
      history,
      true
    )
  ).toHaveProperty('rows', [{Statistic: 123456}]);
});

test('assistant numeric ordering keeps decimal ties and distinguishes missing cells from text', () => {
  const values = ['', '  ', false, '0x20', '2', null, 'null', '-1', 2, '3e1'];
  const numeric = createLayer(
    {
      name: 'Measurements',
      features: values.map((value, row) => ({
        ...layer.features[0],
        properties: {value, row}
      })),
      table: values.map((value, row) => ({
        value: typeof value === 'boolean' ? String(value) : value,
        row
      }))
    },
    'measurements'
  );
  const selected = {
    layer: numeric,
    layers: [numeric],
    kind: numeric.kind,
    rows: values.map((_, row) => row)
  };
  for (const table of [false, true]) {
    const read = (args: {
      sortBy?: string;
      descending?: boolean;
      filterField?: string;
      equals?: string;
    }) =>
      readAssistantData(
        'read_analysis_rows',
        selected,
        {fields: ['row'], table, ...args},
        [],
        true
      );
    expect(read({sortBy: 'value'})).toHaveProperty('rows', [
      {row: 7},
      {row: 4},
      {row: 8},
      {row: 9}
    ]);
    expect(read({sortBy: 'value', descending: true})).toHaveProperty('rows', [
      {row: 9},
      {row: 4},
      {row: 8},
      {row: 7}
    ]);
    expect(read({filterField: 'value', equals: 'null'})).toHaveProperty('rows', [{row: 6}]);
  }
});

test('custom pipelines reject invalid links, cancel and stop at a failing dependent step', async () => {
  const {preparePipeline, executePipeline} = await import('../src/workspace/processing/pipeline');
  expect(() => preparePipeline(input, [{toolId: 'extract', source: 'step-2'}])).toThrow(/earlier/);
  expect(() => preparePipeline(input, [{toolId: 'extract', keep: false}])).toThrow(/Keep/);
  expect(() => preparePipeline(input, [{toolId: 'buffer', values: {meters: -1}}])).toThrow(
    /at least/
  );
  const model = preparePipeline(input, [
    {toolId: 'extract'},
    {toolId: 'rank', values: {field: 'missing'}}
  ]);
  expect(model.steps[0]).not.toHaveProperty('engine');
  expect(model.steps[1].source).toBe('step-1');
  await expect(executePipeline(input, model, AbortSignal.abort(), vi.fn())).rejects.toMatchObject({
    name: 'AbortError'
  });
  await expect(
    executePipeline(input, model, new AbortController().signal, vi.fn())
  ).rejects.toThrow(/Step 2/);
});
