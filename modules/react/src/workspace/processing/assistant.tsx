// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {MapIcon} from '../../map/toolbar';
import {summarizeDistribution} from '../../statistics/descriptive';
import {
  askOpenAI,
  chatInput,
  containsApiKey,
  matchesSelection,
  LOCAL_ASSISTANT,
  MAXIMUM_TURN_RUNS,
  type AgentSession,
  type ChatTurn,
  type ProposalRun
} from './openai';
import {ASSISTANT_MODEL} from './openai-request';
import type {prepareTool} from './assistant-tools';
import {activeSettings, getToolIssue, isFieldActive} from './parameters';
import {useAnalysisTools} from './webmcp';
import type {RunRecord} from './history';
import type {ToolInput} from './types';
import {useMapRuns, type MapRuns, type MapRunProps} from './map-runs';
import {preparePipeline} from './pipeline';
import {processingTools} from './tools';
import './assistant.css';

// Owned by the workspace, separate from project snapshots, undo, and processing history.
export function useAnalysisChat(projectGeneration?: number) {
  const token = React.useRef('');
  const composer = React.useRef('');
  const emptyComposer = React.useRef('');
  const [chatGeneration, setChatGeneration] = React.useState(projectGeneration);
  const sameProject = chatGeneration === projectGeneration;
  const hasScope = sameProject && projectGeneration !== undefined;
  const [hasKey, setHasKey] = React.useState(false);
  const [{turns, proposalRuns}, setConversation] = React.useState<{
    turns: ChatTurn[];
    proposalRuns: ProposalRun[];
  }>({turns: [], proposalRuns: []});
  const [allowRows, setAllowRows] = React.useState(false);
  const [webMcpEnabled, setWebMcpEnabled] = React.useState(false);
  const [activity, setActivity] = React.useState('');
  const [pending, setPending] = React.useState('');
  const [error, setError] = React.useState('');
  const request = React.useRef<AbortController | null>(null);
  React.useEffect(
    () => () => {
      request.current?.abort();
      token.current = '';
    },
    []
  );

  function changeKey(value: string) {
    token.current = value.trim();
    setHasKey(Boolean(token.current));
    setError('');
  }

  function reset() {
    request.current?.abort();
    request.current = null;
    composer.current = '';
    setConversation({turns: [], proposalRuns: []});
    setAllowRows(false);
    setPending('');
    setActivity('');
    setError('');
  }
  React.useLayoutEffect(() => {
    if (sameProject) return;
    reset();
    setWebMcpEnabled(false);
    setChatGeneration(projectGeneration);
  }, [projectGeneration, sameProject]);

  function recordProposalRun(turn: ChatTurn, execution: ProposalRun) {
    setConversation(current => {
      if (!current.turns.includes(turn)) return current;
      return {
        turns: current.turns.map(item => (item === turn ? {...item, execution} : item)),
        proposalRuns: [execution, ...current.proposalRuns].slice(0, MAXIMUM_TURN_RUNS)
      };
    });
  }

  async function ask(input: ToolInput, session: Omit<AgentSession, 'report' | 'proposalRuns'>) {
    const question = composer.current.trim();
    if (!hasScope || !question || request.current) return;
    if (containsApiKey(question)) {
      setError('Remove the API key from your message before sending.');
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    setActivity('');
    setPending(question);
    setError('');
    try {
      const {input: selection, ...response} = await askOpenAI(
        input,
        question,
        token.current,
        controller.signal,
        turns,
        {...session, proposalRuns, report: setActivity}
      );
      const {interrupted} = response;
      // A canceled turn is still recorded when its actions reached the map, unless the chat was
      // reset or moved to another project in the meantime.
      if (!controller.signal.aborted || (interrupted && request.current === controller)) {
        // An interrupted turn keeps the draft so the question can be sent again.
        if (!interrupted) composer.current = '';
        setConversation(current => ({
          ...current,
          turns: [
            ...current.turns,
            {
              ...response,
              question,
              layerId: selection.layer.id,
              label: selection.layer.name,
              colorField: selection.layer.style.field,
              features: new WeakRef(selection.layer.features),
              selection: new WeakRef(selection.rows),
              rowCount: selection.rows.length
            }
          ]
        }));
      }
    } catch (problem) {
      if (!controller.signal.aborted)
        setError(problem instanceof Error ? problem.message : 'Could not get a reply.');
    } finally {
      if (request.current === controller) {
        request.current = null;
        setPending('');
      }
    }
  }
  return {
    projectGeneration,
    allowRows: hasScope && allowRows,
    setAllowRows,
    webMcpEnabled: hasScope && webMcpEnabled,
    setWebMcpEnabled,
    activity: hasScope ? activity : '',
    hasKey,
    changeKey,
    turns: hasScope ? turns : [],
    proposalRuns: hasScope ? proposalRuns : [],
    pending: hasScope ? pending : '',
    error: hasScope ? error : '',
    setError,
    recordProposalRun,
    ask,
    reset,
    composer: hasScope ? composer : emptyComposer,
    cancel: () => request.current?.abort()
  };
}

export type AnalysisChat = ReturnType<typeof useAnalysisChat>;

type DockedAssistantProps = Omit<
  React.ComponentProps<typeof AnalysisAssistant>,
  'browser' | 'runner'
> &
  MapRunProps;

export function DockedAssistant(props: DockedAssistantProps) {
  if (props.chat.projectGeneration === undefined) return <LocallyScopedAssistant {...props} />;
  return <DockedProjectAssistant key={props.workspace.projectGeneration} {...props} />;
}

// Older shells do not bind chat state to a generation. Keep their docked chat local to the panel.
function LocallyScopedAssistant(props: DockedAssistantProps) {
  const chat = useAnalysisChat(props.workspace.projectGeneration);
  return <DockedProjectAssistant key={props.workspace.projectGeneration} {...props} chat={chat} />;
}

function DockedProjectAssistant(props: DockedAssistantProps) {
  const runner = useMapRuns(props, props.input);
  const history = props.workspace.processing.history;
  const browser = useAnalysisTools(
    props.input,
    props.input,
    props.busy ? undefined : props.onPrepare,
    runner,
    history,
    props.chat.allowRows,
    {enabled: props.chat.webMcpEnabled, workspace: props.workspace}
  );
  const latest = history.find(record => record.outputId === props.input?.layer.id) ?? history[0];
  return <AnalysisAssistant {...props} latest={latest} runner={runner} browser={browser} />;
}

function KeyControls({chat}: {chat: AnalysisChat}) {
  const keyField = React.useRef<HTMLInputElement>(null);
  async function pasteKey() {
    const field = keyField.current!;
    try {
      const value = await navigator.clipboard.readText();
      if (keyField.current !== field || field.disabled) return;
      field.value = value.trim();
      chat.changeKey(field.value);
    } catch {
      if (!field.isConnected) return;
      field.focus();
      chat.setError('Paste directly into the API key field with your keyboard or device menu.');
    }
  }
  if (LOCAL_ASSISTANT)
    return <small>Using the local staging server’s OpenAI key. API charges may apply.</small>;
  return (
    <div className="chat-key">
      <input
        aria-label="OpenAI API key"
        ref={keyField}
        type="password"
        autoComplete="off"
        spellCheck={false}
        disabled={Boolean(chat.pending)}
        placeholder={chat.hasKey ? 'Key in memory' : 'OpenAI API key'}
        onChange={event => chat.changeKey(event.target.value)}
      />
      {chat.hasKey ? (
        <button
          type="button"
          onClick={() => {
            chat.cancel();
            keyField.current!.value = '';
            chat.changeKey('');
          }}
        >
          Clear key
        </button>
      ) : (
        <button type="button" onClick={pasteKey}>
          Paste key
        </button>
      )}
    </div>
  );
}

export function AnalysisAssistant({
  input,
  chat,
  latest,
  browser,
  runner,
  onPrepare,
  onReturn,
  onDock,
  onClose
}: {
  input?: ToolInput;
  chat: AnalysisChat;
  latest?: RunRecord;
  browser: ReturnType<typeof useAnalysisTools>;
  runner: MapRuns;
  onPrepare: (draft: ReturnType<typeof prepareTool>, browserInput?: ToolInput) => void;
  onReturn?: () => void;
  onDock?: () => void;
  onClose?: () => void;
}) {
  const {turns, proposalRuns, pending, error, composer} = chat;
  const {status} = browser;
  const hasProjectScope = chat.projectGeneration !== undefined;
  const proposalScope = React.useRef<AbortController | null>(null);
  React.useLayoutEffect(() => {
    const scope = new AbortController();
    proposalScope.current = scope;
    return () => scope.abort();
  }, [browser.projectGeneration, chat.projectGeneration]);
  const selection = React.useRef(input);
  React.useLayoutEffect(() => {
    selection.current = input;
    return () => {
      selection.current = undefined;
    };
  }, [input]);
  React.useEffect(() => () => chat.cancel(), []);
  const [question, setQuestion] = React.useState(composer.current);
  const log = React.useRef<HTMLDivElement>(null);
  const editor = React.useRef<HTMLTextAreaElement>(null);
  const ready = hasProjectScope && globalThis.isSecureContext && (LOCAL_ASSISTANT || chat.hasKey);
  const runId = onReturn ? latest?.id : undefined;
  const metadata = React.useMemo(
    () => input && chatInput(input, runId, proposalRuns),
    [input, runId, proposalRuns]
  );
  const metadataText = React.useMemo(() => JSON.stringify(metadata, null, 2), [metadata]);

  React.useLayoutEffect(() => {
    log.current!.scrollTop = log.current!.scrollHeight;
    if (!pending) setQuestion(composer.current);
  }, [turns, pending, error, composer]);

  function write(text: string) {
    composer.current = text;
    setQuestion(text);
    chat.setError('');
  }
  function send() {
    if (ready && input && !pending && question.trim())
      void chat.ask(input, {runId, execute: browser.execute, current: () => selection.current});
  }
  function insertSummary(key: string) {
    const column = input?.layer.columns.find(item => item.key === key);
    if (!input || !column) return;
    const {count, mean, median, min, max} = summarizeDistribution(
      input.rows.map(row => column.values[row])
    );
    if (!count) {
      chat.setError('No numeric values in these rows.');
      return;
    }
    const summary = `${key} (${count} numeric values in ${input.rows.length} rows) has mean ${mean}, median ${median} and range ${min} to ${max}.`;
    const text = question ? question + '\n' + summary : summary + '\n';
    if (text.length > 2000) {
      chat.setError('Shorten your message before inserting this summary.');
      return;
    }
    write(text);
    editor.current?.focus();
  }
  function review(turn: ChatTurn) {
    if (!input || !turn.draft || !matchesSelection(turn, input)) return;
    // The current color field and layer ordering can change defaults after the reply.
    const issue = getToolIssue(turn.draft.tool, input, turn.draft.values);
    if (issue) chat.setError(issue);
    else onPrepare(turn.draft);
  }
  const starters = [
    'What should I explore first?',
    input?.layer.style.field
      ? 'How can I compare ' + input.layer.style.field + ' across features?'
      : 'Which methods fit this geometry?',
    latest
      ? 'Explain this run and suggest a next step.'
      : 'Run an analysis and walk me through the findings.'
  ];

  return (
    <section className="atlas-chat" aria-label="Analysis chat">
      <header>
        <h2>Analysis chat</h2>
        {onReturn && (
          <button type="button" onClick={onReturn}>
            Back to preview
          </button>
        )}
        {onDock && (
          <button type="button" onClick={onDock}>
            Chat beside map
          </button>
        )}
        <button type="button" onClick={chat.reset}>
          New chat
        </button>
        {onClose && (
          <button type="button" onClick={onClose} aria-label="Hide analysis chat">
            <MapIcon name="close" />
          </button>
        )}
      </header>
      <div className="chat-context">
        {input ? (
          <>
            {input.layers.length > 1 && !onReturn ? (
              <select
                aria-label="Show map layer"
                value={input.layer.id}
                disabled={Boolean(pending || runner.busy)}
                onChange={event =>
                  runner.show(input.layers.find(layer => layer.id === event.target.value)!)
                }
              >
                {input.layers.map(layer => (
                  <option key={layer.id} value={layer.id}>
                    {layer.name}
                  </option>
                ))}
              </select>
            ) : (
              <strong>{input.layer.name}</strong>
            )}
            {input.layers.length > 1 && !onReturn ? '' : ' · '}
            {input.kind} · {input.rows.length.toLocaleString()} of{' '}
            {input.layer.count.toLocaleString()} rows
            {input.layer.style.field && <small>Color by {input.layer.style.field}</small>}
            {latest && (
              <small>
                {onReturn ? 'Preview' : 'Last run'} ·{' '}
                {processingTools.find(tool => tool.id === latest.toolId)?.name ?? latest.toolId} ·{' '}
                {latest.inputCount.toLocaleString()} → {latest.outputCount.toLocaleString()} rows
                {latest.engine && ' · ' + latest.engine}
                {latest.outputId === input.layer.id
                  ? ' · On map'
                  : latest.layerId !== input.layer.id && ' · Different input layer'}
              </small>
            )}
          </>
        ) : (
          'Add a layer to ask about your map.'
        )}
      </div>
      <div className="chat-log" role="log" aria-label="Conversation" ref={log}>
        {!turns.length && !pending && input && (
          <div className="chat-start">
            <h3>What do you want to learn?</h3>
            <p>
              Ask for advice or request an analysis. I can run a sequence of tools, map the results
              and look up findings as needed.
            </p>
            {starters.map(text => (
              <button
                type="button"
                key={text}
                onClick={() => {
                  write(text);
                  editor.current?.focus();
                }}
              >
                {text}
              </button>
            ))}
          </div>
        )}
        {turns.map((turn, index) => (
          <article key={index}>
            <small>
              {turn.label}
              {turn.draft && ` [${turn.layerId}]`} · {turn.rowCount.toLocaleString()} rows
            </small>
            <p className="chat-user">{turn.question}</p>
            {turn.actions?.length ? (
              <details>
                <summary>{turn.actions.length} map actions</summary>
                <ol>
                  {turn.actions.map((action, position) => (
                    <li key={position}>{action}</li>
                  ))}
                </ol>
              </details>
            ) : null}
            <p>{turn.explanation}</p>
            {turn.issue && <p role="alert">Couldn’t prepare this tool. {turn.issue}</p>}
            {turn.draft && (
              <div className="chat-tool">
                <strong>{turn.draft.tool.name}</strong>
                <small>{turn.draft.tool.output}</small>
                <ProposalSettings draft={turn.draft} input={input} />
                {input && matchesSelection(turn, input) ? (
                  <>
                    <button
                      type="button"
                      className="chat-send"
                      disabled={Boolean(runner.busy || pending)}
                      onClick={async () => {
                        const signal = proposalScope.current?.signal;
                        if (!signal || signal.aborted) return;
                        try {
                          const {tool, values} = turn.draft!;
                          const result = await runner.run(
                            input,
                            preparePipeline(input, [
                              {toolId: tool.id, values: activeSettings(tool, values)}
                            ]),
                            signal
                          );
                          const step = result.steps[0];
                          if (!signal.aborted && step?.outputId)
                            chat.recordProposalRun(turn, {
                              runId: step.runId,
                              toolId: step.toolId,
                              outputId: step.outputId,
                              engine: step.engine
                            });
                        } catch (problem) {
                          if (!signal.aborted)
                            chat.setError(
                              problem instanceof Error
                                ? problem.message
                                : 'Could not run this tool.'
                            );
                        }
                      }}
                    >
                      Run on map
                    </button>{' '}
                    <button
                      type="button"
                      disabled={Boolean(pending || runner.busy)}
                      onClick={() => review(turn)}
                    >
                      Review in Toolbox <MapIcon name="forward" size={14} />
                    </button>
                  </>
                ) : turn.execution &&
                  turn.execution.outputId === input?.layer.id &&
                  turn.execution.runId === latest?.id ? (
                  <small>Result on map</small>
                ) : (
                  <small>Input changed. Ask for an updated suggestion.</small>
                )}
              </div>
            )}
          </article>
        ))}
        {pending && (
          <>
            <p className="chat-user">{pending}</p>
            <span role="status">{chat.activity ? chat.activity + '…' : 'Thinking…'}</span>
          </>
        )}
        {error && <p role="alert">{error}</p>}
      </div>
      <footer>
        {runner.progress ? (
          <div role="status">
            <span>{runner.progress}</span>{' '}
            <button
              type="button"
              onClick={() => {
                runner.cancel();
                chat.cancel();
              }}
            >
              Stop
            </button>
          </div>
        ) : (
          runner.status && <small role="status">{runner.status}</small>
        )}
        {browser.undoWorkflowSave && (
          <button type="button" onClick={browser.undoWorkflowSave}>
            Undo assistant workflow save
          </button>
        )}
        <details className="chat-settings">
          <summary>Data access &amp; settings</summary>
          {status && (
            <details>
              <summary>{status}</summary>
              <p>
                A browser assistant can inspect this map without an OpenAI key when WebMCP is
                enabled. Each requested map or Toolbox change needs your approval.
              </p>
            </details>
          )}
          <details>
            <summary>OpenAI · {ASSISTANT_MODEL} · What’s shared?</summary>
            <p>
              Each message sends your question, up to four recent exchanges and the layer ID below
              to OpenAI{LOCAL_ASSISTANT ? ' through localhost' : ''}. Chat remembers the{' '}
              {MAXIMUM_TURN_RUNS} most recent proposal runs. When you revisit one of their output
              layers, the request includes that run’s ID, tool, and recorded engine. The assistant
              can request schemas and layer options as needed. Each action can incur another API
              charge. Allow row reads also lets both assistants request summaries, read findings,
              and run attribute filters. New chat clears the conversation and remembered runs and
              disables row reads.
            </p>
            {metadataText && <pre>{metadataText}</pre>}
          </details>
          <label className="chat-access">
            <input
              type="checkbox"
              checked={chat.allowRows}
              disabled={!hasProjectScope || Boolean(pending)}
              onChange={event => chat.setAllowRows(event.target.checked)}
            />{' '}
            Allow row reads
          </label>
          <label className="chat-access">
            <input
              type="checkbox"
              checked={chat.webMcpEnabled}
              disabled={!hasProjectScope}
              onChange={event => chat.setWebMcpEnabled(event.target.checked)}
            />{' '}
            Enable WebMCP
          </label>
        </details>
        {!hasProjectScope ? (
          <small>Open chat beside the map to start a project-scoped chat.</small>
        ) : globalThis.isSecureContext ? (
          <>
            <KeyControls chat={chat} />
            {!LOCAL_ASSISTANT && (
              <small>
                Use a trusted device. Clear your key or reload to forget it. API charges may apply.
              </small>
            )}
            {input && input.layer.columns.length > 0 && (
              <select
                aria-label="Insert field summary"
                value=""
                disabled={Boolean(pending)}
                onChange={event => insertSummary(event.target.value)}
              >
                <option value="" disabled>
                  Insert field summary…
                </option>
                {input.layer.columns.map(column => (
                  <option value={column.key} key={column.key}>
                    {column.key}
                  </option>
                ))}
              </select>
            )}
            <div className="chat-compose">
              <textarea
                aria-label="Message analysis assistant"
                rows={question.length > 70 ? 4 : 2}
                maxLength={2000}
                ref={editor}
                value={pending ? '' : question}
                disabled={Boolean(pending) || !input}
                placeholder={turns.length ? 'Ask a follow-up…' : 'Ask about this map…'}
                onPaste={event => {
                  if (containsApiKey(event.clipboardData.getData('text/plain'))) {
                    event.preventDefault();
                    chat.setError(
                      'The clipboard appears to contain an API key. Keep keys out of chat messages.'
                    );
                  }
                }}
                onChange={event => write(event.target.value)}
                onKeyDown={event => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    send();
                  }
                }}
              />
              {pending ? (
                <button type="button" onClick={chat.cancel}>
                  Cancel
                </button>
              ) : (
                <button
                  type="button"
                  className="chat-send"
                  disabled={!ready || !question.trim() || !input}
                  onClick={send}
                >
                  Send <MapIcon name="forward" size={15} />
                </button>
              )}
            </div>
          </>
        ) : (
          <small>Use HTTPS or localhost to chat.</small>
        )}
      </footer>
    </section>
  );
}

function ProposalSettings({
  draft,
  input
}: {
  draft: ReturnType<typeof prepareTool>;
  input?: ToolInput;
}) {
  const {tool, values} = draft;
  const fields = tool.fields.filter(
    field => isFieldActive(field, values) && values[field.key] !== ''
  );
  if (!fields.length) return null;
  return (
    <details open={fields.some(field => field.type === 'layer')}>
      <summary>Suggested settings</summary>
      <dl>
        {fields.map(field => {
          const value = values[field.key];
          const label =
            field.type === 'layer'
              ? `${input?.layers.find(layer => layer.id === value)?.name ?? 'Unavailable layer'} [${String(value)}]`
              : (field.options?.find(option => option.value === value)?.label ?? String(value));
          return (
            <div key={field.key}>
              <dt>{field.label}</dt>
              <dd>{label}</dd>
            </div>
          );
        })}
      </dl>
    </details>
  );
}
