// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {prepareTool} from './assistant-tools';
import type {useAnalysisTools} from './webmcp';
import {requestSuggestion} from './openai-request';
import {activeSettings} from './parameters';

import type {ToolInput} from './types';

declare const __ATLAS_LOCAL_OPENAI__: boolean;
export const LOCAL_ASSISTANT =
  typeof __ATLAS_LOCAL_OPENAI__ !== 'undefined' && __ATLAS_LOCAL_OPENAI__;

function readSuggestion(response: unknown, input: ToolInput) {
  const invalid = new Error(
    'OpenAI returned an incomplete suggestion. Try rephrasing your question.'
  );
  let suggestion;
  try {
    const {status, output} = response as {
      status: string;
      output: {type: string; phase?: string; content?: {type: string; text: string}[]}[];
    };
    const text = output
      .find(item => item.type === 'message' && item.phase !== 'commentary')
      ?.content?.find(part => part.type === 'output_text')?.text;
    if (status !== 'completed' || !text) throw invalid;
    suggestion = JSON.parse(text);
  } catch {
    throw invalid;
  }
  const {toolId, explanation, parameters} = suggestion ?? {};
  if (
    typeof toolId !== 'string' ||
    typeof explanation !== 'string' ||
    !explanation.trim() ||
    !Array.isArray(parameters)
  )
    throw invalid;
  const settings = new Map<string, unknown>();
  for (const parameter of parameters) {
    if (typeof parameter?.key !== 'string' || settings.has(parameter.key)) throw invalid;
    settings.set(parameter.key, parameter.value);
  }
  if (!toolId) return {explanation};
  const overrides = Object.fromEntries(settings);
  try {
    const draft = prepareTool(input, toolId, overrides);
    // Include the defaults the user saw, without disclosing other layers' schemas.
    const settings = activeSettings(draft.tool, draft.values);
    for (const field of draft.tool.fields) {
      if (field.from || field.type === 'layer') delete settings[field.key];
    }
    return {explanation, settings, draft};
  } catch (error) {
    // Keep the conversational reply, but never forward rejected settings to the form or history.
    return {explanation, issue: error instanceof Error ? error.message : 'Invalid settings.'};
  }
}

export type ChatTurn = ReturnType<typeof readSuggestion> & {
  question: string;
  layerId: string;
  label: string;
  rowCount: number;
  features: WeakRef<ToolInput['layer']['features']>;
  selection: WeakRef<readonly number[]>;
  colorField: string;
  actions?: string[];
  // Results this turn put on the map, so a later turn can continue from them.
  runs?: TurnRun[];
  // The turn stopped after some actions had completed and has no final answer.
  interrupted?: true;
  execution?: ProposalRun;
};

export type TurnRun = {runId: string; toolId: string; outputId?: string; engine?: string};
export type ProposalRun = TurnRun & {outputId: string};

type ChatReply = ReturnType<typeof readSuggestion> & {
  interrupted?: true;
  actions: string[];
  runs: TurnRun[];
  input: ToolInput;
};

type Observation = {name: string; args?: unknown; output?: unknown; error?: string};

const RECENT_OBSERVATIONS = 4;
export const MAXIMUM_TURN_RUNS = 12;
// Field names and tool settings stay useful for the whole turn; data reads can be requested again.
const LASTING_OBSERVATIONS = new Set(['read_analysis_schema', 'describe_analysis_tool']);

function trimObservations(observations: Observation[]) {
  return observations.map((item, position) =>
    position >= observations.length - RECENT_OBSERVATIONS ||
    item.name.startsWith('run_') ||
    LASTING_OBSERVATIONS.has(item.name)
      ? item
      : {name: item.name, args: item.args, omitted: true}
  );
}

function readRuns(output: unknown): TurnRun[] {
  const steps = (output as {steps?: unknown} | null | undefined)?.steps;
  if (!Array.isArray(steps)) return [];
  return steps.flatMap((step: Record<string, unknown> | null) =>
    typeof step?.['runId'] === 'string' && typeof step['toolId'] === 'string'
      ? [
          {
            runId: step['runId'],
            toolId: step['toolId'],
            outputId: typeof step['outputId'] === 'string' ? step['outputId'] : undefined,
            engine: typeof step['engine'] === 'string' ? step['engine'] : undefined
          }
        ]
      : []
  );
}

export function matchesSelection(turn: ChatTurn, input: ToolInput) {
  return (
    turn.layerId === input.layer.id &&
    turn.features.deref() === input.layer.features &&
    turn.rowCount === input.rows.length &&
    (input.rows.length === input.layer.count || turn.selection.deref() === input.rows)
  );
}

export function containsApiKey(text: string) {
  return /\bsk-[a-zA-Z0-9_-]{20,}/.test(text);
}

export function chatInput(
  input: ToolInput,
  runId?: string,
  proposalRuns: readonly ProposalRun[] = []
) {
  const layerId = input.layer.id;
  const proposalRun = proposalRuns.find(
    run => run.outputId === layerId && (runId === undefined || run.runId === runId)
  );
  return {layerId, runId: runId ?? proposalRun?.runId, ...(proposalRun && {proposalRun})};
}

export type AgentSession = {
  runId?: string;
  /** Completed proposals, newest first. */
  proposalRuns?: readonly ProposalRun[];
  execute: ReturnType<typeof useAnalysisTools>['execute'];
  current: () => ToolInput | undefined;
  report: (action: string) => void;
};

export async function askOpenAI(
  input: ToolInput,
  question: string,
  token: string,
  signal: AbortSignal,
  turns: ChatTurn[] = [],
  session?: AgentSession
): Promise<ChatReply> {
  if ((!LOCAL_ASSISTANT && !token.trim()) || !question.trim())
    throw new Error('Enter your API key and question.');
  if (containsApiKey(question))
    throw new Error('Remove the API key from your message before sending.');
  const observations: Observation[] = [];
  const actions: string[] = [];
  const completed: string[] = [];
  const runs: TurnRun[] = [];
  let current = input;
  const history = turns.slice(-4).map(turn => {
    const turnRuns = turn.execution ? [...(turn.runs ?? []), turn.execution] : turn.runs;
    return {
      question: turn.question,
      answer: turn.explanation.slice(0, 1200),
      layerId: turn.layerId,
      sameSelection: matchesSelection(turn, input),
      toolId: turn.draft?.tool.id,
      interrupted: turn.interrupted,
      actions: turn.actions?.length ? turn.actions : undefined,
      runs: turnRuns?.length ? turnRuns.slice(-MAXIMUM_TURN_RUNS) : undefined
    };
  });
  try {
    return await converse();
  } catch (problem) {
    if (!completed.length) throw problem;
    // Completed actions already reached the map. Keep a record of them so a follow-up can
    // continue from their results instead of starting again.
    const reason = signal.aborted
      ? 'Canceled.'
      : problem instanceof Error
        ? problem.message
        : 'Could not get a reply.';
    return {
      explanation: `${reason} Completed before stopping: ${completed.join(', ')}.`,
      interrupted: true,
      actions,
      runs,
      input: current
    };
  }

  async function converse(): Promise<ChatReply> {
    for (let index = 0; index <= 12; index++) {
      signal.throwIfAborted();
      const deadline = AbortSignal.timeout(60000);
      const requestSignal = AbortSignal.any([signal, deadline]);
      function checkTimeout() {
        signal.throwIfAborted();
        if (deadline.aborted)
          throw new Error('OpenAI took too long to reply. Your draft is ready to resend.');
      }
      const response = await requestSuggestion(
        {
          question,
          input: chatInput(
            current,
            current === input ? session?.runId : undefined,
            session?.proposalRuns
          ),
          history,
          observations: trimObservations(observations)
        },
        LOCAL_ASSISTANT ? undefined : token.trim(),
        requestSignal
      ).catch(() => {
        checkTimeout();
        throw new Error('Could not reach OpenAI. Check your connection and try again.');
      });
      checkTimeout();
      // Provider errors can contain portions of a credential. Never forward their text.
      if (response.status === 401 || response.status === 403)
        throw new Error('Check your OpenAI API key and model access.');
      if (response.status === 429)
        throw new Error('OpenAI limit reached. Check your quota or try later.');
      if (response.status === 413)
        throw new Error('Too much context. Start a new chat or choose a layer with fewer fields.');
      if (!response.ok) throw new Error('OpenAI request failed (HTTP ' + response.status + ').');
      const result: unknown = await response.json().catch(() => undefined);
      checkTimeout();
      const responseBody = result as
        | {status?: string; output?: {type: string; name: string; arguments: string}[]}
        | undefined;
      const call =
        responseBody?.status === 'completed' && Array.isArray(responseBody.output)
          ? responseBody.output.find(item => item.type === 'function_call')
          : undefined;
      if (!call) return {...readSuggestion(result, current), actions, runs, input: current};
      if (!session || index === 12)
        throw new Error('Reached the action limit. Ask a follow-up to continue.');
      if (session.current() !== current)
        throw new Error('Map selection changed. Send your question again.');
      const name = call.name;
      const label = name.replaceAll('_', ' ');
      actions.push(label);
      session.report(label);
      let args;
      let output;
      try {
        args = JSON.parse(call.arguments);
        if (!args || typeof args !== 'object' || Array.isArray(args))
          throw new Error('Provide an arguments object.');
        output = await session.execute(name, args, signal);
        if (!(output && typeof output === 'object' && 'error' in output)) {
          completed.push(label);
          runs.push(...readRuns(output));
        }
        signal.throwIfAborted();
        if (name.startsWith('run_') || name === 'show_analysis_layer') {
          current = session.current() ?? current;
        }
      } catch (problem) {
        signal.throwIfAborted();
        output = {error: problem instanceof Error ? problem.message : 'Action failed.'};
      }
      const observation = {name, args, output};
      observations.push(
        JSON.stringify(observation).length <= 14000
          ? observation
          : {name, error: 'Response too large. Narrow the request.'}
      );
    }
    throw new Error('Reached the action limit.');
  }
}
