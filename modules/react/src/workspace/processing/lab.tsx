// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {MapIcon} from '../../map/toolbar';
import type {MapContext} from '../../map';
import {getInputKind, type MapLayer} from '../session';
import type {ResidentToolSnapshot} from '../use-resident-tool';
import {useMapRuns, type MapRunProps} from './map-runs';
import type {DiscoveryProps} from './discovery';
import type {ProcessingTool, ToolEngine, ToolInput, ToolValues} from './types';
import {getResultEngine, getToolDefaults, getToolIssue, processingTools, runTool} from './registry';
import {ToolBrowser, suggestedTools, groupMark} from './browser';
import {getInputIssue, isFieldActive} from './parameters';
import {findCompatibleInput} from './tool-search';
import {ToolEngineField, ToolFields} from './fields';
import {AnalysisAssistant, type AnalysisChat} from './assistant';
import {useAnalysisTools} from './webmcp';
import {ResultPreview} from './result-preview';
import {ResultDetails} from './result-details';
import {
  captureRunInputs,
  getReplaySource,
  getRequestedRunEngine,
  getToolInput,
  recordRuns,
  type RunRecord
} from './history';
import {
  checkWorkflowStepOutput,
  createWorkflowBudget,
  measureWorkflowOutput,
  type WorkflowDocument
} from './workflow-model';
import './lab.css';

const Discovery = React.lazy(() =>
  import('./discovery').then(module => ({default: module.Discovery}))
);
const ResidentPreview = React.lazy(() => import('../resident-preview'));
const WorkflowBuilder = React.lazy(() =>
  import('./workflow').then(module => ({default: module.WorkflowBuilder}))
);
const QueryStudio = React.lazy(() =>
  import('./query').then(module => ({default: module.QueryStudio}))
);
const TABS = [
  'Toolbox',
  'Assistant',
  'Discover',
  'Model builder',
  'SQL',
  'History',
  'Layer summary'
] as const;
type Tab = (typeof TABS)[number];
export type LabLaunch = {tab?: Tab; toolId?: string};
export type LabSettings = LabLaunch & {values?: ToolValues; browserLayerId?: string};
export type CatalogBridge = Pick<DiscoveryProps, 'onInspect' | 'onPlan'> & {
  loadExamples?: () => Promise<NonNullable<DiscoveryProps['hasExample']>>;
};

function nameOf(id: string) {
  return processingTools.find(item => item.id === id)?.name ?? id;
}

export function ProcessingLab({
  workspace,
  initial,
  chat,
  onDock,
  context,
  onPublish,
  onFocusLayer,
  busy,
  onClose,
  bridge,
  onImport
}: MapRunProps & {
  initial: LabSettings;
  chat: AnalysisChat;
  onDock: () => void;
  context?: MapContext;
  onClose: () => void;
  bridge?: CatalogBridge;
  onImport: () => void;
}) {
  const {current, layers, rows, setProcessing, processing, projectGeneration} = workspace;
  const active = React.useMemo(
    () => (current ? {layer: current, rows, layers, kind: getInputKind(current, rows)} : undefined),
    [current, rows, layers]
  );
  const [input, setInput] = React.useState<ToolInput | undefined>(() => {
    const source = layers.find(layer => layer.id === initial.browserLayerId);
    return source ? getToolInput(source, layers, active) : active;
  });
  const [catalogQuery, setCatalogQuery] = React.useState('');
  const [tab, setTab] = React.useState<Tab>(initial.tab ?? 'Toolbox');
  const [selected, setSelected] = React.useState<ProcessingTool>(
    () =>
      processingTools.find(item => item.id === initial.toolId) ??
      (active ? suggestedTools(active)[0] : undefined) ??
      processingTools[0]
  );
  const [values, setValues] = React.useState<ToolValues>(
    () => initial.values ?? (input ? getToolDefaults(selected, input) : {})
  );
  const [engine, setEngine] = React.useState<ToolEngine>();
  const [showResident, setShowResident] = React.useState(false);
  const [beforePreparation, setBeforePreparation] = React.useState<
    | {
        tool: ProcessingTool;
        input: ToolInput;
        values: ToolValues;
        engine?: ToolEngine;
        additional: string[];
        detail: boolean;
      }
    | 'map'
    | undefined
  >(initial.browserLayerId ? 'map' : undefined);
  const [additional, setAdditional] = React.useState<string[]>([]);
  const [detail, setDetail] = React.useState(Boolean(initial.toolId));
  const [result, setResult] = React.useState<RunRecord>();
  React.useLayoutEffect(() => {
    setShowResident(false);
  }, [selected, input, values, engine, additional, tab, detail, result]);

  const [baseline, setBaseline] = React.useState('');
  const [error, setError] = React.useState('');
  const [progress, setProgress] = React.useState<{fraction?: number; message: string}>();
  const [stage, setStage] = React.useState<{
    toolId: string;
    values: ToolValues;
    layerName?: string;
    layerId?: string;
    engine?: ToolEngine;
  }>();
  const [hasExample, setExamples] = React.useState<DiscoveryProps['hasExample']>();
  const controller = React.useRef<AbortController | null>(null);
  const dialog = React.useRef<HTMLElement>(null);
  const body = React.useRef<HTMLDivElement>(null);
  const {history, pinned} = processing;
  const isPinned = pinned.includes(selected.id);
  const [batchOpen, setBatchOpen] = React.useState(false);
  const batchInputs = React.useMemo(
    () =>
      batchOpen || additional.length
        ? layers
            .filter(item => item !== input?.layer)
            .map(layer => getToolInput(layer, layers, active))
        : [],
    [batchOpen, additional.length > 0, layers, input, active]
  );
  const batchIssues = React.useMemo(
    () =>
      new Map(batchInputs.map(source => [source.layer.id, getToolIssue(selected, source, values)])),
    [batchInputs, selected, values]
  );
  const invalid = batchInputs.find(
    source => additional.includes(source.layer.id) && batchIssues.get(source.layer.id)
  );
  const issue = React.useMemo(
    () =>
      invalid
        ? invalid.layer.name + ' · ' + batchIssues.get(invalid.layer.id)
        : input
          ? getToolIssue(selected, input, values)
          : 'Add data to run a tool.',
    [selected, input, values, invalid, batchIssues]
  );
  const prerequisite = React.useMemo(
    () => (input ? getInputIssue(selected, input) : undefined),
    [input, selected]
  );
  const alternative = React.useMemo(
    () => input && findCompatibleInput(selected, input, active),
    [selected, input, active]
  );
  const saveWorkflow = React.useCallback(
    (workflow: WorkflowDocument) => setProcessing(state => ({...state, workflow})),
    [setProcessing]
  );
  const previousWorkspace = React.useRef({active, projectGeneration});
  React.useLayoutEffect(() => {
    const previous = previousWorkspace.current;
    previousWorkspace.current = {active, projectGeneration};
    const source = input && layers.find(layer => layer.id === input.layer.id);
    if (
      previous.projectGeneration !== projectGeneration ||
      previous.active?.layer.id !== active?.layer.id ||
      previous.active?.layer.features !== active?.layer.features ||
      previous.active?.rows !== active?.rows ||
      (input && source?.features !== input.layer.features)
    ) {
      controller.current?.abort();
      setInput(active);
      setValues(active ? getToolDefaults(selected, active) : {});
      setAdditional([]);
      setResult(undefined);
      setBeforePreparation(undefined);
      setError('');
    } else if (input && source && input.layers !== layers) {
      const bound = new Set(
        selected.fields
          .filter(field => field.type === 'layer' && isFieldActive(field, values))
          .map(field => values[field.key])
      );
      if (
        input.layers.some(
          layer =>
            (bound.has(layer.id) || additional.includes(layer.id)) &&
            layers.find(currentLayer => currentLayer.id === layer.id)?.features !== layer.features
        )
      )
        controller.current?.abort();
      setInput(input === previous.active ? active : {...input, layer: source, layers});
      if (additional.some(id => !layers.some(layer => layer.id === id)))
        setAdditional(additional.filter(id => layers.some(layer => layer.id === id)));
    }
  }, [active, additional, input, layers, projectGeneration, selected, values]);
  React.useLayoutEffect(() => () => controller.current?.abort(), []);
  React.useEffect(() => {
    if (tab === 'Discover' && !hasExample && bridge?.loadExamples) {
      void bridge
        .loadExamples()
        .then(check => setExamples(() => check))
        .catch(() => setError('Example index unavailable. Local tools still work.'));
    }
  }, [tab, bridge, hasExample]);
  React.useEffect(() => {
    dialog.current
      ?.querySelector('.lab-header [aria-pressed=true]')
      ?.scrollIntoView({block: 'nearest', inline: 'nearest'});
    body.current?.scrollTo(0, 0);
  }, [selected, tab, result]);

  function configure(
    tool: ProcessingTool,
    next = input,
    settings?: ToolValues,
    chosenEngine?: ToolEngine
  ) {
    setBeforePreparation(undefined);
    setInput(next);
    setSelected(tool);
    setValues(settings ?? (next ? getToolDefaults(tool, next) : {}));
    setEngine(chosenEngine);
    setAdditional([]);
    setDetail(true);
    setResult(undefined);
    setBaseline('');

    setError('');
    setTab('Toolbox');
  }
  function switchLayer(layer: MapLayer) {
    configure(selected, getToolInput(layer, layers, active));
    setDetail(detail);
  }
  function recordedInput(record: RunRecord) {
    const source = getReplaySource(record, layers);
    if (!source) return undefined;
    if (!record.rows) return getToolInput(source, layers);
    return {layer: source, layers, rows: record.rows, kind: getInputKind(source, record.rows)};
  }
  function recall(record: RunRecord) {
    const tool = processingTools.find(item => item.id === record.toolId)!;
    const next = recordedInput(record);
    if (!next) {
      setError('Original input unavailable.');
      return;
    }
    configure(tool, next, record.values, getRequestedRunEngine(record));
  }
  function review(record: RunRecord) {
    if (getReplaySource(record, layers)) recall(record);
    else setTab('Toolbox');
    setResult(record);
    setBaseline('');
    setError('');
  }
  function pin() {
    setProcessing(state => ({
      ...state,
      pinned: isPinned
        ? state.pinned.filter(id => id !== selected.id)
        : [...state.pinned, selected.id]
    }));
  }
  function selectTab(next: Tab) {
    if (tab === next && next === 'Toolbox') {
      setResult(undefined);
      setDetail(false);
    }
    setError('');
    setTab(next);
  }
  async function run(resident?: ResidentToolSnapshot, computeTime = 0) {
    if (!input || issue || controller.current || runner.busy) return;
    if (resident && (additional.length || engine === 'CPU')) return;
    if (!resident) setShowResident(false);
    setBeforePreparation(undefined);
    const abort = new AbortController();
    controller.current = abort;
    setError('');
    setProgress({message: 'Preparing input…'});
    const runs: RunRecord[] = [];
    const inputs = [input, ...batchInputs.filter(source => additional.includes(source.layer.id))];
    const budget = inputs.length > 1 ? createWorkflowBudget() : undefined;
    try {
      for (const [index, source] of inputs.entries()) {
        const label =
          inputs.length > 1
            ? index + 1 + ' / ' + inputs.length + ' · ' + source.layer.name + ' · '
            : '';
        setProgress({message: label + selected.name});
        const start = performance.now();
        if (budget) checkWorkflowStepOutput(selected.id, source, values, budget);
        let dataset = resident
          ? await resident.materialize(abort.signal)
          : await runTool(selected, {
              ...source,
              values,
              ...(engine && {engine}),
              ...(budget && {outputLimits: budget.remaining()}),
              signal: abort.signal,
              progress: (fraction, message) => {
                if (!abort.signal.aborted)
                  setProgress({
                    fraction: (index + fraction) / inputs.length,
                    message: label + message
                  });
              }
            });
        abort.signal.throwIfAborted();
        if (budget) {
          const outputRows = dataset.features.length + (dataset.table?.length ?? 0);
          budget.check(outputRows, outputRows);
          const keys = new Set<string>();
          for (const feature of dataset.features)
            for (const key of Object.keys(feature.properties)) keys.add(key);
          budget.add(
            measureWorkflowOutput({
              ...source.layer,
              count: dataset.features.length,
              keys: [...keys],
              table: dataset.table
            })
          );
        }
        if (resident && getResultEngine(dataset) !== 'WebGPU')
          dataset = {
            ...dataset,
            summary: [
              {label: 'Engine', value: 'WebGPU'},
              ...(dataset.summary ?? []).filter(item => item.label !== 'Engine')
            ]
          };
        runs.push({
          id: crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join('-'),
          toolId: selected.id,
          source: source.layer.name,
          layerId: source.layer.id,
          inputVersions: captureRunInputs(selected, source.layer, values, id =>
            source.layers.find(layer => layer.id === id)
          ),
          requestedEngine: engine ?? 'Automatic',
          engine: resident ? 'WebGPU' : getResultEngine(dataset),
          inputCount: source.rows.length,
          rows:
            source.rows.length === source.layer.count &&
            source.rows.every((row, index) => row === index)
              ? undefined
              : [...source.rows],
          outputCount: dataset.features.length,
          values,
          milliseconds: performance.now() - start + computeTime,
          date: Date.now(),
          dataset
        });
      }
      const added = onPublish(
        runs.map(item => item.dataset!),
        input.layer.id
      );
      for (const [index, record] of runs.entries()) record.outputId = added?.[index].id;
      setProcessing(state => ({...state, history: recordRuns(state.history, runs)}));
      setShowResident(false);
    } catch (problem) {
      if (!abort.signal.aborted)
        setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      if (controller.current === abort) {
        controller.current = null;
        setProgress(undefined);
      }
    }
  }
  const comparison = history.find(item => item.id === baseline);
  const preview = result?.dataset;
  const runner = useMapRuns(
    {
      workspace,
      onPublish,
      onFocusLayer,
      busy:
        busy || Boolean(progress) || (tab !== 'Toolbox' && tab !== 'Assistant') || Boolean(preview)
    },
    input
  );
  const previousLaunch = React.useRef(initial);
  React.useLayoutEffect(() => {
    if (previousLaunch.current === initial) return;
    previousLaunch.current = initial;
    controller.current?.abort();
    runner.cancel();
    const source = layers.find(layer => layer.id === initial.browserLayerId);
    if (initial.toolId || source || initial.values) {
      const tool = processingTools.find(item => item.id === initial.toolId) ?? selected;
      configure(tool, source ? getToolInput(source, layers, active) : active, initial.values);
      if (source) setBeforePreparation('map');
    }
    setError('');
    setTab(initial.tab ?? 'Toolbox');
  }, [initial, active, layers, runner, selected, configure]);
  const browser = useAnalysisTools(
    input,
    active,
    input && (tab === 'Toolbox' || tab === 'Assistant') && !progress && !preview
      ? (draft, source) => {
          configure(draft.tool, source, draft.values);
          setBeforePreparation(
            beforePreparation ?? {tool: selected, input, values, engine, additional, detail}
          );
          body.current?.scrollTo(0, 0);
        }
      : undefined,
    runner,
    history,
    chat.allowRows,
    {enabled: chat.webMcpEnabled, workspace}
  );
  return (
    <aside ref={dialog} className="gis-lab" aria-label="Spatial analysis">
      <header className="lab-header">
        <div className="lab-title">
          <MapIcon name="layers" size={22} /> Analysis
        </div>
        <nav aria-label="Analysis sections">
          {TABS.filter(name => name !== 'Layer summary' || current?.summary || current?.table).map(
            name => (
              <button
                type="button"
                key={name}
                aria-pressed={tab === name}
                disabled={Boolean(progress || runner.progress)}
                onClick={() => selectTab(name)}
              >
                {name}
                {name === 'History' && history.length > 0 && (
                  <small aria-hidden="true">{history.length}</small>
                )}
              </button>
            )
          )}
        </nav>
        <button
          type="button"
          className="lab-dismiss"
          onClick={onClose}
          aria-label="Close analysis"
          title="Back to map"
        >
          <MapIcon name="close" size={21} />
        </button>
      </header>
      {tab !== 'Assistant' && (runner.progress || runner.status) && (
        <div className="lab-prepared lab-row" role="status">
          {runner.progress || runner.status}
          {runner.progress && (
            <button className="lab-button" type="button" onClick={runner.cancel}>
              Cancel
            </button>
          )}
        </div>
      )}
      {error && (
        <div className="lab-error" role="alert">
          {error}
          <button type="button" aria-label="Dismiss error" onClick={() => setError('')}>
            <MapIcon name="close" />
          </button>
        </div>
      )}
      <React.Suspense
        fallback={
          <div className="lab-empty" role="status">
            Opening {tab}…
          </div>
        }
      >
        {tab === 'Assistant' && (
          <AnalysisAssistant
            input={input}
            chat={chat}
            latest={result ?? history[0]}
            onReturn={preview ? () => selectTab('Toolbox') : undefined}
            onDock={onDock}
            browser={browser}
            runner={runner}
            onPrepare={draft => configure(draft.tool, input, draft.values)}
          />
        )}
        {tab === 'Discover' && (
          <Discovery
            initialQuery={catalogQuery}
            input={input}
            hasExample={hasExample}
            onInspect={bridge?.onInspect}
            onPlan={bridge?.onPlan}
            onSelect={id => configure(processingTools.find(tool => tool.id === id)!)}
          />
        )}
        {tab === 'SQL' && (
          <QueryStudio
            input={active}
            onPublish={dataset => onPublish([dataset], active?.layer.id)}
          />
        )}
        {tab === 'Model builder' && (
          <WorkflowBuilder
            workspace={workspace}
            initial={stage}
            onSave={document => {
              saveWorkflow(document);
              if (stage) setStage(undefined);
            }}
            saved={processing.workflow}
            onPublish={onPublish}
          />
        )}
        {tab === 'Layer summary' && current && (
          <section className="result-preview">
            <div className="result-head">
              <h2>{current.name}</h2>All {current.count.toLocaleString()} features · saved analysis
            </div>
            <div className="result-body">
              <ResultDetails dataset={current} layer={current} />
            </div>
          </section>
        )}
        {tab === 'History' && (
          <section className="lab-history">
            <div className="lab-row">
              <h2>Processing history</h2>
              <small>{history.length} of 40 runs</small>
            </div>
            <p>
              Show a result on the map or restore its input rows and parameters. Save the project to
              keep settings.
            </p>
            {!history.length && (
              <div className="lab-empty">
                <MapIcon name="time" size={30} />
                Run a tool to start your history.
                <button className="lab-button" type="button" onClick={() => selectTab('Toolbox')}>
                  Browse tools
                </button>
              </div>
            )}
            {history.map(record => (
              <article key={record.id}>
                <div>
                  <strong>{nameOf(record.toolId)}</strong>
                  <p>
                    {record.source} · {record.inputCount.toLocaleString()} →{' '}
                    {record.outputCount.toLocaleString()} features
                  </p>
                  <small>
                    {new Date(record.date).toLocaleString()} ·{' '}
                    {Math.round(record.milliseconds).toLocaleString()} ms
                    {record.engine && ' · ' + record.engine}
                  </small>
                  {!getReplaySource(record, layers) && <small>Original input unavailable</small>}
                  <details>
                    <summary>Parameters</summary>
                    <dl>
                      {processingTools
                        .find(item => item.id === record.toolId)
                        ?.fields.map(field => (
                          <React.Fragment key={field.key}>
                            <dt>{field.label}</dt>
                            <dd>
                              {field.type === 'layer'
                                ? (layers.find(layer => layer.id === record.values[field.key])
                                    ?.name ?? '—')
                                : String(record.values[field.key] ?? '—')}
                            </dd>
                          </React.Fragment>
                        ))}
                    </dl>
                  </details>
                </div>
                <div className="lab-row">
                  {layers.some(layer => layer.id === record.outputId) && (
                    <button
                      type="button"
                      className="lab-button"
                      onClick={() => {
                        const layer = layers.find(item => item.id === record.outputId)!;
                        if (onFocusLayer) onFocusLayer(layer);
                        else workspace.focusLayer(layer.id);
                        onClose();
                      }}
                    >
                      Show on map
                    </button>
                  )}
                  {record.dataset && (
                    <button type="button" className="lab-button" onClick={() => review(record)}>
                      Preview
                    </button>
                  )}
                  <button
                    type="button"
                    className="lab-button"
                    disabled={!getReplaySource(record, layers)}
                    onClick={() => recall(record)}
                  >
                    Restore settings
                  </button>
                  <button
                    type="button"
                    className="lab-button"
                    aria-label={'Remove run ' + nameOf(record.toolId)}
                    onClick={() =>
                      setProcessing(state => ({
                        ...state,
                        history: state.history.filter(item => item.id !== record.id)
                      }))
                    }
                  >
                    <MapIcon name="close" />
                  </button>
                </div>
              </article>
            ))}
          </section>
        )}
        {tab === 'Toolbox' && !preview && input && (
          <div className="lab-source" inert={Boolean(progress || runner.progress)}>
            <label>
              <MapIcon name="layers" size={17} />
              <span>Input layer</span>
              <select
                aria-label="Input layer"
                value={input.layer.id}
                onChange={event =>
                  switchLayer(layers.find(layer => layer.id === event.target.value)!)
                }
              >
                {layers.map(layer => (
                  <option value={layer.id} key={layer.id}>
                    {layer.name} · {layer === input.layer ? input.kind : layer.kind}
                  </option>
                ))}
              </select>
            </label>
            <small>
              {input.rows.length.toLocaleString()} of {input.layer.count.toLocaleString()} rows
              <span> · Longitude / latitude</span>
            </small>
            {input.layer === active?.layer && workspace.filtered && (
              <button
                type="button"
                onClick={() => {
                  configure(
                    selected,
                    input.rows === rows ? getToolInput(input.layer, layers) : active
                  );
                  setDetail(detail);
                }}
              >
                {input.rows === rows ? 'Use all rows' : 'Use filtered rows'}
              </button>
            )}
          </div>
        )}
        {(tab === 'Toolbox' || (tab === 'Assistant' && preview)) && (
          <div
            className="lab-tools"
            hidden={tab !== 'Toolbox'}
            data-detail={detail}
            data-preview={Boolean(preview)}
          >
            {!preview && (
              <div className="lab-list" inert={Boolean(progress || runner.progress)}>
                <ToolBrowser
                  input={input}
                  pinned={pinned}
                  selected={selected.id}
                  onSelect={tool => configure(tool)}
                  onDiscover={query => {
                    setCatalogQuery(query);
                    selectTab('Discover');
                  }}
                />
              </div>
            )}
            {preview && result ? (
              <div className="lab-review">
                <div className="lab-review-bar lab-row">
                  <button
                    type="button"
                    className="lab-button"
                    onClick={() => {
                      if (getReplaySource(result, layers)) recall(result);
                      else {
                        setResult(undefined);
                        setTab('History');
                      }
                    }}
                  >
                    <MapIcon name="back" />{' '}
                    {getReplaySource(result, layers) ? 'Edit parameters' : 'History'}
                  </button>
                  <strong>{nameOf(result.toolId)}</strong>
                  <small>
                    {result.inputCount.toLocaleString()} → {result.outputCount.toLocaleString()}{' '}
                    features · {Math.round(result.milliseconds)} ms
                  </small>
                  {history.some(item => item.id !== result.id && item.dataset) && (
                    <select
                      aria-label="Compare with run"
                      value={baseline}
                      onChange={event => setBaseline(event.target.value)}
                    >
                      <option value="">Compare with…</option>
                      {history
                        .filter(item => item.id !== result.id && item.dataset)
                        .map(item => (
                          <option key={item.id} value={item.id}>
                            {item.dataset?.name} · {new Date(item.date).toLocaleTimeString()}
                          </option>
                        ))}
                    </select>
                  )}
                </div>
                <ResultPreview
                  key={result.id + baseline}
                  dataset={preview}
                  context={context}
                  baseline={comparison?.dataset}
                  onDiscuss={() => {
                    const question = 'What did this run find, and what should I check next?';
                    const draft = [chat.composer.current, question].filter(Boolean).join('\n\n');
                    if (chat.pending || draft.length > 2000) {
                      setError(
                        chat.pending
                          ? 'Wait for the current reply or cancel it in Assistant.'
                          : 'Shorten your draft in Assistant before adding a result.'
                      );
                      return;
                    }
                    chat.composer.current = draft;
                    chat.setError('');
                    selectTab('Assistant');
                  }}
                  onPublish={dataset => onPublish([dataset], result.layerId)}
                />
              </div>
            ) : (
              <section className="lab-settings">
                <div className="lab-config" ref={body} inert={Boolean(progress || runner.progress)}>
                  <button
                    className="lab-button lab-back"
                    type="button"
                    onClick={() => setDetail(false)}
                  >
                    <MapIcon name="back" /> Tools
                  </button>
                  {beforePreparation && (
                    <div className="lab-prepared lab-row" role="status">
                      <span>Prepared with WebMCP · Review before running</span>
                      <button
                        className="lab-button"
                        type="button"
                        onClick={() => {
                          if (beforePreparation === 'map') return onClose();
                          configure(
                            beforePreparation.tool,
                            beforePreparation.input,
                            beforePreparation.values,
                            beforePreparation.engine
                          );
                          setAdditional(beforePreparation.additional);
                          setDetail(beforePreparation.detail);
                        }}
                      >
                        {beforePreparation === 'map'
                          ? 'Return to map'
                          : 'Restore previous settings'}
                      </button>
                    </div>
                  )}
                  <div className="lab-row lab-group">
                    <MapIcon name={groupMark(selected.group)} />
                    {selected.group}
                    <span>
                      {engine ??
                        (selected.engines?.CPU && selected.engines.WebGPU
                          ? 'Automatic'
                          : selected.engine)}
                    </span>
                    <button
                      className="lab-button"
                      aria-label={isPinned ? 'Unpin tool' : 'Pin tool'}
                      title={isPinned ? 'Unpin tool' : 'Pin tool'}
                      aria-pressed={isPinned}
                      type="button"
                      onClick={pin}
                    >
                      <MapIcon name="bookmark" />
                    </button>
                  </div>
                  <h2>{selected.name}</h2>
                  <p>{selected.description}</p>
                  {input ? (
                    <>
                      {!prerequisite && (
                        <ToolFields
                          tool={selected}
                          input={input}
                          values={values}
                          onChange={next => {
                            setBeforePreparation(undefined);
                            setValues(next);
                            setError('');
                          }}
                        />
                      )}
                      {layers.length > 1 && !prerequisite && (
                        <details
                          className="lab-batch"
                          open={batchOpen}
                          onToggle={event => setBatchOpen(event.currentTarget.open)}
                        >
                          <summary>
                            Apply to more layers{' '}
                            {additional.length ? '(' + additional.length + ')' : ''}
                          </summary>
                          <p>
                            Use these settings on each layer. The active map layer keeps its
                            filters.
                          </p>
                          {batchInputs.map(({layer: item}) => {
                            const reason = batchIssues.get(item.id);
                            return (
                              <label key={item.id}>
                                <input
                                  type="checkbox"
                                  disabled={Boolean(reason) && !additional.includes(item.id)}
                                  checked={additional.includes(item.id)}
                                  onChange={event => {
                                    setBeforePreparation(undefined);
                                    setAdditional(
                                      event.target.checked
                                        ? [...additional, item.id]
                                        : additional.filter(id => id !== item.id)
                                    );
                                  }}
                                />
                                {item.name}
                                {reason && <small>{reason}</small>}
                              </label>
                            );
                          })}
                        </details>
                      )}
                    </>
                  ) : null}
                  {issue && (
                    <div className="lab-issue" role="status">
                      <MapIcon name="inspect" />
                      <span>{issue}</span>
                      {alternative ? (
                        <button type="button" onClick={() => configure(selected, alternative)}>
                          Use {alternative.layer.name}
                        </button>
                      ) : !input || getToolIssue(selected, input) ? (
                        <button type="button" onClick={onImport}>
                          Add data
                        </button>
                      ) : !invalid &&
                        !getToolIssue(selected, input, getToolDefaults(selected, input)) ? (
                        <button type="button" onClick={() => configure(selected)}>
                          Reset settings
                        </button>
                      ) : null}
                    </div>
                  )}
                  <div className="lab-output">
                    <b>Output</b>
                    {selected.output}
                  </div>
                  {input &&
                    !issue &&
                    !additional.length &&
                    engine !== 'CPU' &&
                    selected.engines?.WebGPU?.resident &&
                    selected.engines.WebGPU.supports?.({...input, values}) !== false &&
                    Boolean(globalThis.navigator?.gpu) && (
                      <div>
                        <button
                          type="button"
                          className="lab-button"
                          aria-expanded={showResident}
                          disabled={!showResident && runner.busy}
                          onClick={() => setShowResident(open => !open)}
                        >
                          {showResident ? 'Close GPU preview' : 'Preview on GPU'}
                        </button>
                        {showResident && (
                          <React.Suspense fallback={<p role="status">Opening GPU preview…</p>}>
                            <ResidentPreview
                              tool={selected}
                              input={input}
                              values={values}
                              context={context}
                              busy={runner.busy}
                              onPublish={run}
                            />
                          </React.Suspense>
                        )}
                      </div>
                    )}
                </div>
                <footer className="lab-row">
                  {progress ? (
                    <>
                      <div role="status">
                        {progress.message}
                        <progress max={1} value={progress.fraction} />
                      </div>
                      <button
                        className="lab-button"
                        type="button"
                        onClick={() => controller.current?.abort()}
                      >
                        Cancel
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        className="lab-button"
                        type="button"
                        disabled={
                          !active ||
                          !input ||
                          (input !== active && input.rows.length !== input.layer.count) ||
                          Boolean(issue)
                        }
                        title={
                          input && input !== active && input.rows.length !== input.layer.count
                            ? 'Choose the active map layer to start a model'
                            : 'Add this tool to your model'
                        }
                        onClick={() => {
                          setStage({
                            toolId: selected.id,
                            engine,
                            values,
                            layerName: input === active ? undefined : input?.layer.name,
                            layerId: input === active ? undefined : input?.layer.id
                          });
                          setTab('Model builder');
                        }}
                      >
                        Add to model
                      </button>
                      <ToolEngineField
                        tool={selected}
                        engine={engine}
                        onChange={next => {
                          setBeforePreparation(undefined);
                          setEngine(next);
                          setError('');
                        }}
                      />
                      <button
                        type="button"
                        className="lab-button lab-run"
                        disabled={Boolean(issue || runner.busy)}
                        onClick={() => run()}
                      >
                        {additional.length
                          ? 'Run ' + (additional.length + 1) + ' layers'
                          : 'Run tool'}{' '}
                        <MapIcon name="forward" />
                      </button>
                    </>
                  )}
                </footer>
              </section>
            )}
          </div>
        )}
      </React.Suspense>
    </aside>
  );
}
