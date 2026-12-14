// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {definitions, toolSchema} from '../src/workspace/processing/agent-actions';
import {describeTool} from '../src/workspace/processing/assistant-tools';
import {type AgentSession, askOpenAI, type ChatTurn} from '../src/workspace/processing/openai';
import {preparePipeline} from '../src/workspace/processing/pipeline';

const layer = createLayer(
  {
    name: 'Secret filename',
    source: 'Private path',
    features: parseMapFeatures('lon,lat,name,score\n-72,50,First,1\n-75,51,Second,5')
  },
  'sites'
);
const input = {layer, layers: [layer], kind: layer.kind, rows: [0, 1]};

afterEach(() => {
  vi.unstubAllGlobals();
});

function callTool(name: string, args: object = {}) {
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

function createSession(execute: AgentSession['execute']): AgentSession {
  return {execute, current: () => input, report: vi.fn()};
}

function readContext(request: ReturnType<typeof vi.fn<typeof fetch>>, call: number) {
  return JSON.parse(JSON.parse(String(request.mock.calls[call][1]?.body)).input);
}

const runOutput = {
  layers: [{layerId: 'result-1', rowCount: 2}],
  steps: [{runId: 'run-1', toolId: 'buffer', engine: 'CPU' as const, outputId: 'result-1'}]
};

test('a turn that reaches the action limit keeps its completed actions and run IDs', async () => {
  const request = vi
    .fn<typeof fetch>()
    .mockImplementation(async () => callTool('run_analysis_tool', {toolId: 'buffer'}));
  vi.stubGlobal('fetch', request);
  const execute = vi.fn<AgentSession['execute']>().mockResolvedValue(runOutput);
  const result = await askOpenAI(
    input,
    'Buffer everything',
    'test',
    new AbortController().signal,
    [],
    createSession(execute)
  );
  expect(execute).toHaveBeenCalledTimes(12);
  expect(result).toMatchObject({interrupted: true, input});
  expect(result.explanation).toMatch(/^Reached the action limit\. Ask a follow-up to continue\./);
  expect(result.explanation).toContain('Completed before stopping: run analysis tool');
  expect(result.actions).toHaveLength(12);
  expect(result.runs).toHaveLength(12);
  expect(result.runs?.[0]).toEqual({
    runId: 'run-1',
    toolId: 'buffer',
    engine: 'CPU',
    outputId: 'result-1'
  });
});

test('an incomplete reply after a run is recorded and the follow-up receives its runs', async () => {
  const request = vi
    .fn<typeof fetch>()
    .mockResolvedValueOnce(callTool('run_analysis_tool', {toolId: 'buffer'}))
    .mockResolvedValueOnce(Response.json({status: 'incomplete', output: []}))
    .mockResolvedValueOnce(answer('Continued.'));
  vi.stubGlobal('fetch', request);
  const session = createSession(vi.fn<AgentSession['execute']>().mockResolvedValue(runOutput));
  const signal = new AbortController().signal;
  const {input: selection, ...stopped} = await askOpenAI(
    input,
    'Buffer and explain',
    'test',
    signal,
    [],
    session
  );
  expect(stopped).toMatchObject({
    interrupted: true,
    actions: ['run analysis tool'],
    runs: [{runId: 'run-1', toolId: 'buffer', engine: 'CPU', outputId: 'result-1'}]
  });
  expect(stopped.explanation).toContain('incomplete suggestion');
  const turn: ChatTurn = {
    ...stopped,
    question: 'Buffer and explain',
    layerId: selection.layer.id,
    label: selection.layer.name,
    colorField: 'score',
    rowCount: selection.rows.length,
    features: new WeakRef(selection.layer.features),
    selection: new WeakRef(selection.rows)
  };
  const next = await askOpenAI(input, 'Continue', 'test', signal, [turn], session);
  expect(next.explanation).toBe('Continued.');
  expect(next.interrupted).toBeUndefined();
  const {history} = readContext(request, 2);
  expect(history).toEqual([
    expect.objectContaining({
      question: 'Buffer and explain',
      interrupted: true,
      actions: ['run analysis tool'],
      runs: [{runId: 'run-1', toolId: 'buffer', engine: 'CPU', outputId: 'result-1'}]
    })
  ]);
  expect(String(request.mock.calls[2][1]?.body)).not.toContain(layer.name);
});

test('a canceled turn is recorded only when an action had completed', async () => {
  const controller = new AbortController();
  vi.stubGlobal(
    'fetch',
    vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(callTool('run_analysis_tool', {toolId: 'buffer'}))
      .mockImplementationOnce(async () => {
        controller.abort();
        throw controller.signal.reason;
      })
  );
  const result = await askOpenAI(
    input,
    'Buffer',
    'test',
    controller.signal,
    [],
    createSession(vi.fn<AgentSession['execute']>().mockResolvedValue(runOutput))
  );
  expect(result).toMatchObject({interrupted: true, runs: [{runId: 'run-1'}]});
  expect(result.explanation).toBe('Canceled. Completed before stopping: run analysis tool.');

  const early = new AbortController();
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>().mockImplementationOnce(async () => {
      early.abort();
      throw early.signal.reason;
    })
  );
  await expect(
    askOpenAI(input, 'Buffer', 'test', early.signal, [], createSession(vi.fn()))
  ).rejects.toMatchObject({name: 'AbortError'});
});

test('failures before any completed action still reject', async () => {
  vi.stubGlobal(
    'fetch',
    vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(callTool('run_analysis_tool', {toolId: 'buffer'}))
      .mockResolvedValueOnce(new Response('', {status: 500}))
  );
  const declined = vi
    .fn<AgentSession['execute']>()
    .mockResolvedValue({error: 'The user declined this action.'});
  await expect(
    askOpenAI(input, 'Buffer', 'test', new AbortController().signal, [], createSession(declined))
  ).rejects.toThrow('OpenAI request failed (HTTP 500).');
});

test('early schema and tool descriptions stay available while older data reads are marked omitted', async () => {
  const calls = [
    callTool('read_analysis_schema'),
    callTool('describe_analysis_tool', {toolId: 'buffer'}),
    callTool('summarize_analysis_field', {field: 'score'}),
    callTool('run_analysis_tool', {toolId: 'buffer'}),
    ...Array.from({length: 4}, (_, index) =>
      callTool('read_analysis_findings', {runId: 'run-' + index})
    ),
    answer('Done.')
  ];
  const request = vi.fn<typeof fetch>();
  for (const call of calls) request.mockResolvedValueOnce(call);
  vi.stubGlobal('fetch', request);
  const execute = vi.fn(
    async (name: string): Promise<unknown> =>
      name === 'run_analysis_tool' ? runOutput : {name, fields: ['score'], detail: 'kept'}
  ) as unknown as AgentSession['execute'];
  const result = await askOpenAI(
    input,
    'Investigate',
    'test',
    new AbortController().signal,
    [],
    createSession(execute)
  );
  expect(result.explanation).toBe('Done.');
  expect(result.runs).toEqual([
    {runId: 'run-1', toolId: 'buffer', engine: 'CPU', outputId: 'result-1'}
  ]);
  const {observations} = readContext(request, 8);
  expect(observations).toHaveLength(8);
  expect(observations[0]).toMatchObject({
    name: 'read_analysis_schema',
    output: {fields: ['score']}
  });
  expect(observations[1]).toMatchObject({
    name: 'describe_analysis_tool',
    output: {detail: 'kept'}
  });
  expect(observations[2]).toEqual({
    name: 'summarize_analysis_field',
    args: {field: 'score'},
    omitted: true
  });
  expect(observations[3]).toMatchObject({name: 'run_analysis_tool', output: runOutput});
  expect(observations[7]).toMatchObject({name: 'read_analysis_findings', output: {detail: 'kept'}});
});

test('run tools accept an optional engine and tool descriptions list the engines on offer', () => {
  const engine = expect.objectContaining({enum: ['WebGPU', 'CPU']});
  const run = definitions.find(item => item.name === 'run_analysis_tool')!;
  expect(run.properties).toMatchObject({engine});
  expect(toolSchema(run.name, run.properties).required).toEqual(['toolId']);
  const pipeline = definitions.find(item => item.name === 'run_analysis_pipeline')!;
  expect(pipeline.properties.steps.items.properties).toMatchObject({engine});
  for (const name of ['prepare_analysis_tool', 'describe_analysis_tool'])
    expect(definitions.find(item => item.name === name)!.properties).not.toHaveProperty('engine');

  const description = describeTool(input, 'extract');
  expect(description.engines).toContain(description.engine);
  expect(description.engines).toContain('CPU');
  expect(preparePipeline(input, [{toolId: 'extract', engine: 'CPU'}]).steps[0].engine).toBe('CPU');
});
