// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {
  getGPUAnalysisOperatorForms,
  queryGPUAnalysisOperators,
  searchGPUAnalysisTasks,
  type GPUAnalysisFormContract,
  type GPUAnalysisOperator,
  type GPUAnalysisOperatorIdentity,
  type GPUSpatialAnalysisReadback,
  GPU_ANALYSIS_QUESTION_RECORDS,
  resolveGPUAnalysisOperatorKinds,
  getGPUAnalysisOperatorQuestions
} from '@luma-contributors/analysis/catalog';
import type {ContributorSeries} from '../charts/contributor-data';
import {ResultCharts} from './result-charts';
import {ContributorFlow} from './contributor-flow';
import type {ContributorParameter} from './parameter-controls';
import {
  ContributorToolsView,
  useParameterSnapshots,
  type ContributorGesture
} from './workbench-tools';
import {
  captureBookmark,
  checkNotebookLimits,
  matchesScene,
  type ContributorBookmark
} from './notebook';
import {RunNotebook, RecallSettings} from './run-notebook';
import './workbench.css';

export type ContributorFrame = {
  chartSeries?: readonly ContributorSeries[];
  readChartSeries?: () => Promise<readonly ContributorSeries[]>;
  picture: React.ReactNode;
  values: Readonly<Record<string, number>>;
  onChange: (patch: Record<string, number>) => void;
  ready: boolean;
  /** Acknowledge that this generation initialized its computation with the recalled values. */
  initialValuesApplied?: boolean;
  error?: string;
  note?: string;
  gesture?: ContributorGesture;
  readout?: string;
};

export type ContributorPresentation = {
  /** Host result columns to show alongside the preview. */
  chartSeries?: readonly ContributorSeries[];
  title: string;
  /** Identify the example data and deterministic seed for notebook compatibility. */
  scene?: {id: string; seed: number};
  summary?: string;
  description?: string;
  thumbnail?: string;
  inputs?: React.ReactNode;
  caption?: React.ReactNode;
  legend?: readonly {label: string; color: string}[];
  parameters?: readonly ContributorParameter[];
  renderLive?: (
    render: (frame: ContributorFrame) => React.ReactNode,
    enabled: boolean,
    /** The initial settings for a freshly mounted recalled scene. */
    initialValues?: Readonly<Record<string, number>>
  ) => React.ReactNode;
};

export type ContributorWorkbenchProps = {
  getPresentation?: (operator: GPUAnalysisOperator) => ContributorPresentation | undefined;
  /** Pass both props to retain notebook edits. Bookmarks without a handler are read-only. */
  bookmarks?: readonly ContributorBookmark[];
  onBookmarksChange?: (next: readonly ContributorBookmark[]) => void;
  featured?: readonly GPUAnalysisOperatorIdentity[];
  /** Open this entry on mount, ahead of featured entries, without filtering the catalog. */
  initialSelection?: GPUAnalysisOperatorIdentity;
  onSelect?: (identity: GPUAnalysisOperatorIdentity) => void;
  /** Explicit user action, independent of browsing and loading an implementation. */
  onAddStage?: (identity: GPUAnalysisOperatorIdentity) => void;
  className?: string;
  /** Use package:exportName for qualified examples. Bare names must be unique in the catalog. */
  examples?: readonly {title: string; operators: readonly string[]; open: () => void}[];
  loadOperator?: (identity: GPUAnalysisOperatorIdentity) => Promise<{kind: string; name: string}>;
};

const PAGE_SIZE = 25;
const NARROW_LAYOUT = '(max-width: 850px)';

function subscribeToLayout(onChange: () => void) {
  const layout = window.matchMedia(NARROW_LAYOUT);
  layout.addEventListener('change', onChange);
  return () => layout.removeEventListener('change', onChange);
}

function isNarrowLayout() {
  return window.matchMedia(NARROW_LAYOUT).matches;
}

function getServerLayout() {
  return false;
}
const READBACK: Record<GPUSpatialAnalysisReadback, string> = {
  none: 'None',
  'explicit-adapter': 'Explicit adapter',
  unknown: 'Unknown'
};

function normalize(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function entryPoint(operator: GPUAnalysisOperatorIdentity) {
  return operator.package.replace('@luma-contributors/analysis/', '');
}

function identity(operator: GPUAnalysisOperatorIdentity) {
  return operator.package + ':' + operator.exportName;
}

// Index the metadata once. Keep executable code out of the search and detail views.
const ENTRIES = queryGPUAnalysisOperators({includeHelpers: true})
  .map(operator => {
    const forms = operator.forms;
    const name = normalize(operator.exportName);
    const description = [
      operator.summary,
      operator.primaryCapability,
      entryPoint(operator),
      ...operator.inputs,
      ...operator.outputs,
      ...operator.tags,
      forms?.gpu?.exportName,
      forms?.cpu?.exportName,
      ...[...(forms?.arrays ?? []), ...(forms?.variants ?? [])].map(form => form.exportName)
    ]
      .map(value => normalize(value ?? ''))
      .join(' ');
    const questions = operator.role === 'helper' ? [] : getGPUAnalysisOperatorQuestions(operator);
    return {
      operator,
      name,
      description,
      questions,
      kinds: resolveGPUAnalysisOperatorKinds(operator)
    };
  })
  .sort(
    (first, second) =>
      Number(first.operator.role === 'helper') - Number(second.operator.role === 'helper') ||
      first.name.localeCompare(second.name)
  );
const PACKAGES = Array.from(new Set(ENTRIES.map(({operator}) => entryPoint(operator)))).sort();
const EXPORT_COUNTS = new Map<string, number>();
for (const {operator} of ENTRIES) {
  const name = operator.exportName;
  EXPORT_COUNTS.set(name, (EXPORT_COUNTS.get(name) ?? 0) + 1);
}
const INPUTS = Array.from(new Set(ENTRIES.flatMap(({kinds}) => kinds.inputs))).sort();
const OUTPUTS = Array.from(new Set(ENTRIES.flatMap(({kinds}) => kinds.outputs))).sort();
const INITIAL_FILTERS = {
  query: '',
  question: '',
  readback: '',
  packageName: '',
  input: '',
  output: '',
  withExamples: false
};

function examplesFor(
  operator: GPUAnalysisOperatorIdentity,
  examples: ContributorWorkbenchProps['examples']
) {
  return examples?.filter(
    example =>
      example.operators.includes(identity(operator)) ||
      (EXPORT_COUNTS.get(operator.exportName) === 1 &&
        example.operators.includes(operator.exportName))
  );
}

type WorkbenchEntry = (typeof ENTRIES)[number] & {presentation?: ContributorPresentation};
function findEntries(
  entries: readonly WorkbenchEntry[],
  {query, question, readback, packageName, input, output, withExamples}: typeof INITIAL_FILTERS,
  examples: ContributorWorkbenchProps['examples']
) {
  const words = query.trim().split(/\s+/).map(normalize).filter(Boolean);
  const exact = words.join('');
  const tasks = new Map(
    searchGPUAnalysisTasks(query).flatMap(result =>
      result.owner === 'analysis' ? [[identity(result.identity), result.score] as const] : []
    )
  );
  const filtered = entries.filter(
    ({operator, name, description, questions, kinds, presentation}) =>
      (!question || questions.some(id => id === question)) &&
      (!packageName || entryPoint(operator) === packageName) &&
      (!readback || operator.readback === readback) &&
      (!input || kinds.inputs.some(kind => kind === input)) &&
      (!output || kinds.outputs.some(kind => kind === output)) &&
      (!withExamples || presentation?.renderLive || examplesFor(operator, examples)?.length) &&
      (tasks.has(identity(operator)) ||
        words.every(word => name.includes(word) || description.includes(word)))
  );
  if (!exact) return filtered;
  // Prefer a matching export name to other operators mentioning it in a summary.
  function rank({name, operator}: (typeof ENTRIES)[number]) {
    if (name === exact) return 0;
    if (tasks.get(identity(operator)) === 100) return 1;
    const operation = name.replace(/^(gpu|cpu)/, '');
    if (operation === exact) return 1;
    if (operation.startsWith(exact)) return 2;
    return name.includes(exact) ? 3 : 4;
  }
  return filtered.sort((first, second) => rank(first) - rank(second));
}

function Signature({contract}: {contract: GPUAnalysisFormContract}) {
  return (
    <>
      <code>{contract.signature}</code>
      <small>{contract.source}</small>
      {contract.limits !== 'unknown' && contract.limits.length > 0 && (
        <details>
          <summary>Invocation limits</summary>
          {contract.limits.map((limit, index) => (
            <p key={index}>{limit}</p>
          ))}
        </details>
      )}
    </>
  );
}

function Invocation({operator}: {operator: GPUAnalysisOperator}) {
  const forms = getGPUAnalysisOperatorForms(operator);
  if (!forms) return null;
  const operations = [forms.gpu, forms.cpu, ...(forms.variants ?? [])];
  if (
    !forms.contract &&
    !operations.some(Boolean) &&
    !forms.arrays?.length &&
    !forms.recipeStages?.length &&
    !forms.contractNotes?.length &&
    !forms.recipeImplementation
  )
    return null;
  return (
    <details className="catalog-section">
      <summary>Invocation and related exports</summary>
      {forms.contract && <Signature contract={forms.contract} />}
      {operations.map(
        operation =>
          operation && (
            <div key={identity(operation)}>
              <strong>{operation.exportName}</strong>
              {operation.contract && <Signature contract={operation.contract} />}
            </div>
          )
      )}
      {forms.arrays?.map(form => (
        <div key={'array-' + identity(form)}>
          <strong>{form.exportName}</strong>
          {form.contract ? <Signature contract={form.contract} /> : <code>{form.signature}</code>}
        </div>
      ))}
      {forms.contractNotes?.map((note, index) => (
        <code key={index}>{note}</code>
      ))}
      {forms.recipeImplementation && <p>{forms.recipeImplementation}</p>}
      {forms.recipeStages?.map((stage, index) => (
        <p key={index}>
          <strong>{stage.exportName}</strong> {stage.appliesWhen}
        </p>
      ))}
    </details>
  );
}

function LoadControl({
  operator,
  load
}: {
  operator: GPUAnalysisOperator;
  load: NonNullable<ContributorWorkbenchProps['loadOperator']>;
}) {
  const [pending, setPending] = React.useState(false);
  const [result, setResult] = React.useState<string>();
  const [error, setError] = React.useState<string>();
  async function loadImplementation() {
    setPending(true);
    setError(undefined);
    try {
      const loaded = await load({package: operator.package, exportName: operator.exportName});
      setResult(loaded.name + ' · ' + loaded.kind);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setPending(false);
    }
  }
  if (result)
    return (
      <span className="catalog-load-result" role="status">
        Loaded {result}
      </span>
    );
  return (
    <>
      <button type="button" disabled={pending} onClick={loadImplementation}>
        {pending ? 'Loading…' : 'Load operator'}
      </button>
      {error && <span role="alert">{error}</span>}
    </>
  );
}

function OperatorDetail({
  operator,
  examples,
  loadOperator
}: ContributorWorkbenchProps & {operator: GPUAnalysisOperator}) {
  const {evidence, status, exportName} = operator;
  const matchingExamples = examplesFor(operator, examples);
  const forms = getGPUAnalysisOperatorForms(operator);
  // Some recipes take additional ports. Only show a two-argument call for a matching signature.
  const takesGraphAndProps = [forms?.contract?.signature, ...(forms?.contractNotes ?? [])].some(
    signature => signature?.includes('graph: GPUCommandGraph<Parameters>, props:')
  );
  return (
    <>
      <dl>
        <dt>Capability</dt>
        <dd>{operator.primaryCapability.replaceAll('-', ' ')}</dd>
        <dt>Readback</dt>
        <dd>{READBACK[operator.readback]}</dd>
        <dt>Status fields</dt>
        <dd>{status === 'unknown' ? 'Unknown' : status.join(', ') || 'None declared'}</dd>
        <dt>Execution tier</dt>
        <dd>{operator.tier ?? 'unknown'}</dd>
        <dt>Coordinates</dt>
        <dd>{operator.coordinateModels.join(', ') || 'Unspecified'}</dd>
        <dt>Stability</dt>
        <dd>{operator.stability}</dd>
      </dl>
      <code>{`import {${exportName}} from '${operator.package}';`}</code>
      <div className="catalog-actions">
        {matchingExamples?.map(example => (
          <button type="button" key={example.title} onClick={example.open}>
            Open {example.title}
          </button>
        ))}
        {loadOperator && <LoadControl load={loadOperator} operator={operator} />}
      </div>
      {loadOperator && (
        <small>Loading checks the public export without running a computation.</small>
      )}
      <details className="catalog-section">
        <summary>Use in a React pipeline</summary>
        <p>
          Use the named import above with <b>defineCommandPipeline</b> from{' '}
          <b>@luma-contributors/react/core</b>. Prepare the graph once in <b>build</b> and bind
          changing inputs in <b>bind</b>.
        </p>
        {takesGraphAndProps ? (
          <>
            <p>
              Pass the graph and your prepared views to the recipe inside <b>build</b>.
            </p>
            <code>{`const result = ${exportName}(graph, props);`}</code>
          </>
        ) : (
          <p>
            For command contributors, pass the constructed instance to <b>graph.add</b>. Call
            recipes directly with their documented arguments. Check the signature before using
            helpers or other APIs.
          </p>
        )}
        <p>
          Subscribe with <b>usePipeline</b> inside an <b>Analysis</b> provider.
        </p>
        <details>
          <summary>Load on demand</summary>
          <p>
            To defer loading until session creation, replace the named import with this line inside{' '}
            <b>async build</b>.
          </p>
          <code>{`const {${exportName}} = await import('${operator.package}');`}</code>
        </details>
      </details>
      <Invocation operator={operator} />
      {operator.limitation || operator.routes?.length || operator.limits?.length ? (
        <details className="catalog-section">
          <summary>Limits and execution routes</summary>
          {operator.limitation && <p>{operator.limitation}</p>}
          {operator.limits?.map((limit, index) => (
            <p key={index}>
              <strong>
                {limit.name} ≤ {limit.maximum.toLocaleString()}
              </strong>{' '}
              · {limit.reason}
            </p>
          ))}
          {operator.routes?.map((route, index) => (
            <p key={index}>
              <strong>{route.name}</strong> · {route.appliesWhen} · {route.accuracyImplications}
            </p>
          ))}
        </details>
      ) : null}
      <details className="catalog-section">
        <summary>Documentation and tests</summary>
        <small>Repository documentation</small>
        <code>{evidence.documentation}</code>
        <small>Test coverage · {evidence.status}</small>
        <code>{[evidence.tests, ...(evidence.additionalTests ?? [])].join('\n')}</code>
      </details>
    </>
  );
}

export type ContributorInspectorProps = Pick<
  ContributorWorkbenchProps,
  'examples' | 'loadOperator' | 'onAddStage'
> & {
  operator: GPUAnalysisOperator;
  presentation?: ContributorPresentation;
  onNavigate: (identity: GPUAnalysisOperatorIdentity) => void;
};

export function ContributorInspector(props: ContributorInspectorProps) {
  return <InspectorBody key={identity(props.operator)} {...props} />;
}

type NotebookControls = {
  save?: (frame: ContributorFrame) => void;
  open: () => void;
  count: number;
  generation: number;
  recall?: {bookmark: ContributorBookmark; applied: boolean};
  completeRecall: () => void;
  clearRecall: () => void;
};

type PublishedFrame = {generation: number; frame: ContributorFrame};
type PublishFrame = React.Dispatch<React.SetStateAction<PublishedFrame | undefined>>;

function LivePicture({frame, generation, publish}: PublishedFrame & {publish: PublishFrame}) {
  React.useLayoutEffect(() => {
    const publication = {generation, frame};
    publish(publication);
    return () => publish(current => (current === publication ? undefined : current));
  }, [frame, generation, publish]);
  return frame.picture;
}

// Frame publication updates the inspector. Keep that update from calling the adapter again.
const LiveScene = React.memo(function LiveScene({
  renderLive,
  enabled,
  initialValues,
  generation,
  publish
}: {
  renderLive: NonNullable<ContributorPresentation['renderLive']>;
  enabled: boolean;
  initialValues?: Readonly<Record<string, number>>;
  generation: number;
  publish: PublishFrame;
}) {
  return renderLive(
    frame =>
      enabled ? <LivePicture frame={frame} generation={generation} publish={publish} /> : null,
    enabled,
    initialValues
  );
});

function InspectorBody({
  operator,
  presentation,
  onNavigate,
  onAddStage,
  examples,
  loadOperator,
  notebook,
  visible = true
}: ContributorInspectorProps & {notebook?: NotebookControls; visible?: boolean}) {
  const [running, setRunning] = React.useState(false);
  const [focused, setFocused] = React.useState(false);
  const [saveError, setSaveError] = React.useState<string>();
  const [publication, publish] = React.useState<PublishedFrame>();
  const pendingRecall =
    notebook?.recall && !notebook.recall.applied ? notebook.recall.bookmark : undefined;
  const renderLive = presentation?.renderLive;
  const live = Boolean(renderLive) && (visible || focused) && (running || Boolean(pendingRecall));
  const generation = notebook?.generation ?? 0;
  const frame = live && publication?.generation === generation ? publication.frame : undefined;
  React.useEffect(() => {
    if (!focused) return undefined;
    function exitFocus(event: KeyboardEvent) {
      if (
        event.key === 'Escape' &&
        !event.defaultPrevented &&
        !(event.target instanceof Element && event.target.closest('.catalog-notebook'))
      )
        setFocused(false);
    }
    document.addEventListener('keydown', exitFocus);
    return () => document.removeEventListener('keydown', exitFocus);
  }, [focused]);
  const title = presentation?.title ?? operator.exportName;
  const summary = presentation?.summary ?? operator.summary;
  const parameters = presentation?.parameters ?? [];
  const snapshotControls = useParameterSnapshots({
    operator,
    parameters,
    scene: presentation?.scene
  });
  const thumbnail = presentation?.thumbnail;

  return (
    <div className="luma-inspector" data-focused={focused}>
      {frame && pendingRecall && notebook && (
        <RecallSettings
          bookmark={pendingRecall}
          frame={frame}
          onApply={() => {
            setRunning(true);
            notebook.completeRecall();
          }}
        />
      )}
      <div className="catalog-overview">
        <div className="catalog-eyebrow">
          {entryPoint(operator).replace(/^gpu-/, '').replaceAll('-', ' ')} <span> / </span>{' '}
          {operator.primaryCapability.replaceAll('-', ' ')}
        </div>
        <div className="catalog-heading">
          <h2 tabIndex={-1}>{title}</h2>
          <div className="catalog-picture-actions">
            {onAddStage && (
              <button
                type="button"
                onClick={() =>
                  onAddStage({package: operator.package, exportName: operator.exportName})
                }
              >
                + Add to pipeline
              </button>
            )}
            {(live || thumbnail) && (
              <button
                type="button"
                className="catalog-focus"
                aria-pressed={focused}
                onClick={() => setFocused(!focused)}
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 16 16"
                  aria-hidden="true"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
                >
                  <path
                    d={
                      focused
                        ? 'M1 5h4V1m6 0v4h4m0 6h-4v4m-6 0v-4H1'
                        : 'M1 6V1h5m4 0h5v5m0 4v5h-5m-4 0H1v-5'
                    }
                  />
                </svg>
                {focused ? 'Exit focus' : 'Focus picture'}
              </button>
            )}
            {renderLive && (
              <button
                className="catalog-run"
                type="button"
                onClick={() => {
                  if (live && !thumbnail) setFocused(false);
                  setSaveError(undefined);
                  setRunning(!live);
                  notebook?.clearRecall();
                }}
              >
                {live ? (
                  'Stop example'
                ) : (
                  <>
                    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
                      <path d="M3 1L15 8 3 15Z" fill="currentColor" />
                    </svg>
                    Run example
                  </>
                )}
              </button>
            )}
            {frame?.ready && notebook && (
              <button
                type="button"
                disabled={!notebook.save}
                onClick={() => {
                  try {
                    notebook.save?.(frame);
                    setSaveError(undefined);
                  } catch (problem) {
                    setSaveError(
                      problem instanceof Error ? problem.message : 'Could not save this run.'
                    );
                  }
                }}
              >
                Save run
              </button>
            )}
            {notebook && notebook.count > 0 && (
              <button type="button" onClick={notebook.open}>
                Notebook ({notebook.count})
              </button>
            )}
          </div>
        </div>
        {summary && <p>{summary}</p>}
        {frame && saveError && <p role="alert">{saveError}</p>}
        {(renderLive || thumbnail) && (
          <div className="catalog-figure" hidden={!live && !thumbnail}>
            {renderLive && (
              <LiveScene
                key={generation}
                generation={generation}
                renderLive={renderLive}
                enabled={live}
                initialValues={notebook?.recall?.bookmark.values}
                publish={publish}
              />
            )}
            {!live && thumbnail && <img src={thumbnail} alt={title} />}
            <span className="catalog-mode" data-live={frame?.ready}>
              {!live
                ? 'Preview'
                : frame?.error
                  ? 'Unavailable'
                  : frame?.ready
                    ? 'Live'
                    : 'Starting…'}
            </span>
          </div>
        )}
        {frame?.error && <p role="alert">{frame.error}</p>}
        {frame?.note && <p className="catalog-note">{frame.note}</p>}
        {Boolean(presentation?.legend?.length) && (
          <div className="catalog-key">
            {presentation?.legend?.map(({label, color}) => (
              <span key={label}>
                <span style={{backgroundColor: color}} />
                {label}
              </span>
            ))}
          </div>
        )}
        {presentation?.caption && <div className="catalog-caption">{presentation.caption}</div>}
        <ResultCharts
          operator={operator}
          series={frame ? frame.chartSeries : presentation?.chartSeries}
          frame={frame}
        />
        {presentation?.description && (
          <div className="catalog-explanation">
            <h3>How it works</h3>
            <p>{presentation.description}</p>
          </div>
        )}
        {presentation?.inputs}
        <div className="catalog-reference">
          <h3>Contributor API</h3>
          <OperatorDetail operator={operator} examples={examples} loadOperator={loadOperator} />
        </div>
      </div>
      <div className="catalog-inspector">
        <ContributorToolsView
          operator={operator}
          parameters={parameters}
          frame={frame}
          snapshotControls={snapshotControls}
        />
        <ContributorFlow operator={operator} onNavigate={onNavigate} />
      </div>
    </div>
  );
}

export function ContributorWorkbench(props: ContributorWorkbenchProps) {
  const {getPresentation, featured} = props;
  const [localBookmarks, setLocalBookmarks] = React.useState<readonly ContributorBookmark[]>([]);
  const bookmarks = props.bookmarks ?? localBookmarks;
  const canUpdateBookmarks = props.bookmarks === undefined || Boolean(props.onBookmarksChange);
  const [notebookOpen, setNotebookOpen] = React.useState(false);
  const [recall, setRecall] = React.useState<{
    generation: number;
    request?: NotebookControls['recall'];
  }>({generation: 0});
  function clearRecall() {
    setRecall(previous => (previous.request ? {generation: previous.generation} : previous));
  }
  function updateBookmarks(next: readonly ContributorBookmark[]) {
    if (props.bookmarks === undefined) setLocalBookmarks(next);
    props.onBookmarksChange?.(next);
  }
  const [initialOperator] = React.useState(() => {
    const target = props.initialSelection;
    return target && ENTRIES.find(entry => identity(entry.operator) === identity(target))?.operator;
  });
  const entries = React.useMemo(() => {
    const priorities = new Map(featured?.map((item, index) => [identity(item), index]));
    if (initialOperator) priorities.set(identity(initialOperator), -1);
    const priority = (entry: WorkbenchEntry) =>
      priorities.get(identity(entry.operator)) ?? Number.MAX_SAFE_INTEGER;
    return ENTRIES.map(entry => {
      const presentation = getPresentation?.(entry.operator);
      const description =
        entry.description +
        ' ' +
        normalize(presentation?.title ?? '') +
        ' ' +
        normalize(presentation?.summary ?? '');
      return {...entry, description, presentation};
    }).sort((first, second) => priority(first) - priority(second));
  }, [getPresentation, featured, initialOperator]);
  const [filters, setFilters] = React.useState(INITIAL_FILTERS);
  const question = GPU_ANALYSIS_QUESTION_RECORDS.find(record => record.id === filters.question);
  const [page, setPage] = React.useState(0);
  const [showDetails, setShowDetails] = React.useState(Boolean(initialOperator));
  const narrowLayout = React.useSyncExternalStore(
    subscribeToLayout,
    isNarrowLayout,
    getServerLayout
  );
  const [selection, setSelection] = React.useState(initialOperator);
  const results = React.useMemo(
    () => findEntries(entries, filters, props.examples),
    [entries, filters, props.examples]
  );
  const visible = results.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const active = visible.find(item => item.operator === selection) ?? visible[0];
  const [advanced, setAdvanced] = React.useState(false);
  const hasLiveExamples = entries.some(entry => entry.presentation?.renderLive);
  const hasExamples = hasLiveExamples || Boolean(props.examples?.length);
  function navigate(target: GPUAnalysisOperatorIdentity) {
    const position = entries.findIndex(item => identity(item.operator) === identity(target));
    if (position === -1) return;
    setFilters(INITIAL_FILTERS);
    setPage(Math.floor(position / PAGE_SIZE));
    inspect(entries[position].operator, true);
    requestAnimationFrame(() => selectedButton.current?.scrollIntoView({block: 'nearest'}));
  }
  const selectedButton = React.useRef<HTMLButtonElement>(null);
  const detail = React.useRef<HTMLElement>(null);
  const list = React.useRef<HTMLDivElement>(null);
  const [focusRequest, setFocusRequest] = React.useState<{target: 'detail' | 'result'}>();
  React.useLayoutEffect(() => {
    if (focusRequest?.target === 'detail') {
      const heading = detail.current?.querySelector<HTMLElement>('.catalog-heading h2');
      (heading ?? detail.current)?.focus();
    }
    if (focusRequest?.target === 'result') selectedButton.current?.focus();
  }, [focusRequest]);
  React.useLayoutEffect(() => {
    detail.current
      ?.querySelectorAll('.catalog-overview,.catalog-inspector')
      .forEach(panel => panel.scrollTo(0, 0));
  }, [active]);

  function changePage(next: number) {
    clearRecall();
    setPage(next);
    setShowDetails(false);
    setSelection(undefined);
    list.current?.scrollTo(0, 0);
    detail.current?.scrollTo(0, 0);
  }

  function filter(update: Partial<typeof filters>) {
    setFilters({...filters, ...update});
    changePage(0);
  }

  function inspect(operator: GPUAnalysisOperator, focusDetail = narrowLayout) {
    clearRecall();
    setShowDetails(true);
    setSelection(operator);
    props.onSelect?.({package: operator.package, exportName: operator.exportName});
    detail.current?.scrollTo(0, 0);
    if (focusDetail) setFocusRequest({target: 'detail'});
  }

  return (
    <div className={'luma-workbench ' + (props.className ?? '')} data-selected={showDetails}>
      <div className="catalog-results">
        <div className="catalog-filters">
          <div className="catalog-title">
            <h2>Contributors</h2>
            <button type="button" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                aria-hidden="true"
              >
                <path d="M3 7h4m5 0h9M3 17h10m5 0h3" />
                <circle cx="9.5" cy="7" r="2.5" />
                <circle cx="15.5" cy="17" r="2.5" />
              </svg>
              Filters
            </button>
          </div>
          <input
            type="search"
            aria-label="Search operators"
            placeholder="Search by name, task or data type"
            value={filters.query}
            onChange={event => filter({query: event.target.value})}
          />
          <select
            aria-label="Entry point"
            value={filters.packageName}
            onChange={event => filter({packageName: event.target.value})}
          >
            <option value="">All {PACKAGES.length} entry points</option>
            {PACKAGES.map(name => (
              <option key={name} value={name}>
                {name.replace(/^gpu-/, '').replaceAll('-', ' ')}
              </option>
            ))}
          </select>
          <select
            aria-label="Analysis question"
            value={filters.question}
            onChange={event => filter({question: event.target.value})}
          >
            <option value="">All analysis questions</option>
            {GPU_ANALYSIS_QUESTION_RECORDS.map(record => (
              <option key={record.id} value={record.id}>
                {record.label}
              </option>
            ))}
          </select>
          {question && <small>{question.summary}</small>}
          {hasLiveExamples && (
            <button
              type="button"
              className="catalog-notebook-button"
              aria-label="Run notebook"
              onClick={() => setNotebookOpen(true)}
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 20 20"
                aria-hidden="true"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
              >
                <rect x="4" y="2" width="13" height="16" rx="2" />
                <path d="M2 6h4M2 10h4M2 14h4M9 6h5m-5 4h3" />
              </svg>
              Run notebook <span>{bookmarks.length}</span>
            </button>
          )}
          {advanced && (
            <>
              <div className="catalog-kinds">
                <select
                  aria-label="Input data"
                  value={filters.input}
                  onChange={event => filter({input: event.target.value})}
                >
                  <option value="">All inputs</option>
                  {INPUTS.map(kind => (
                    <option key={kind}>{kind}</option>
                  ))}
                </select>
                <select
                  aria-label="Output data"
                  value={filters.output}
                  onChange={event => filter({output: event.target.value})}
                >
                  <option value="">All outputs</option>
                  {OUTPUTS.map(kind => (
                    <option key={kind}>{kind}</option>
                  ))}
                </select>
              </div>
              <select
                aria-label="Readback"
                value={filters.readback}
                onChange={event => filter({readback: event.target.value})}
              >
                <option value="">All readbacks</option>
                {Object.entries(READBACK).map(([key, label]) => (
                  <option key={key} value={key}>
                    {label}
                  </option>
                ))}
              </select>
              {hasExamples && (
                <label>
                  <input
                    type="checkbox"
                    checked={filters.withExamples}
                    onChange={event => filter({withExamples: event.target.checked})}
                  />
                  With examples
                </label>
              )}
            </>
          )}
          {Object.values(filters).some(Boolean) && (
            <button type="button" onClick={() => filter(INITIAL_FILTERS)}>
              Clear filters
            </button>
          )}
        </div>
        <div className="catalog-paging">
          <span role="status">
            {results.length
              ? `${page * PAGE_SIZE + 1}–${page * PAGE_SIZE + visible.length} of ${results.length.toLocaleString()}`
              : 'No results'}
          </span>
          <button
            type="button"
            aria-label="Previous results"
            disabled={page === 0}
            onClick={() => changePage(page - 1)}
          >
            ←
          </button>
          <button
            type="button"
            aria-label="Next results"
            disabled={(page + 1) * PAGE_SIZE >= results.length}
            onClick={() => changePage(page + 1)}
          >
            →
          </button>
        </div>
        <div ref={list} className="catalog-list">
          {visible.map(({operator, presentation}) => (
            <button
              type="button"
              key={identity(operator)}
              ref={active?.operator === operator ? selectedButton : undefined}
              aria-pressed={active?.operator === operator}
              data-operator={operator.exportName}
              onClick={() => inspect(operator)}
            >
              {presentation?.thumbnail ? (
                <img loading="lazy" alt="" src={presentation.thumbnail} />
              ) : (
                <span className="catalog-symbol" aria-hidden="true">
                  {presentation?.renderLive ? '▷' : '{ }'}
                </span>
              )}
              <span>
                <strong>{presentation?.title ?? operator.exportName}</strong>
                <small>
                  {entryPoint(operator)} ·{' '}
                  {presentation?.title && presentation.title !== operator.exportName
                    ? operator.exportName
                    : operator.primaryCapability.replaceAll('-', ' ')}
                </small>
              </span>
            </button>
          ))}
        </div>
      </div>
      <article
        className="catalog-detail"
        aria-label={active?.presentation?.title ?? active?.operator.exportName}
        ref={detail}
        tabIndex={-1}
      >
        <button
          type="button"
          className="catalog-back"
          onClick={() => {
            setShowDetails(false);
            setFocusRequest({target: 'result'});
          }}
        >
          ← Back to results
        </button>
        {active ? (
          <InspectorBody
            key={identity(active.operator)}
            notebook={{
              count: bookmarks.length,
              open: () => setNotebookOpen(true),
              save: canUpdateBookmarks
                ? frame => {
                    const next = [
                      captureBookmark(active, frame, 'Run ' + (bookmarks.length + 1)),
                      ...bookmarks
                    ];
                    checkNotebookLimits(next);
                    updateBookmarks(next);
                    setNotebookOpen(true);
                  }
                : undefined,
              generation: recall.generation,
              recall:
                recall.request && matchesScene(recall.request.bookmark, active)
                  ? recall.request
                  : undefined,
              clearRecall,
              completeRecall: () =>
                setRecall(previous =>
                  previous.generation === recall.generation && previous.request
                    ? {...previous, request: {...previous.request, applied: true}}
                    : previous
                )
            }}
            visible={showDetails || !narrowLayout}
            operator={active.operator}
            presentation={active.presentation}
            onNavigate={navigate}
            onAddStage={props.onAddStage}
            examples={props.examples}
            loadOperator={props.loadOperator}
          />
        ) : (
          <p>No operators match these filters. Clear filters or try another term.</p>
        )}
      </article>
      {notebookOpen && (
        <RunNotebook
          entries={entries}
          bookmarks={bookmarks}
          onChange={canUpdateBookmarks ? updateBookmarks : undefined}
          onClose={() => setNotebookOpen(false)}
          onRecall={bookmark => {
            setNotebookOpen(false);
            navigate(bookmark.operator);
            setRecall(previous => ({
              generation: previous.generation + 1,
              request: {bookmark, applied: false}
            }));
            detail.current?.querySelector('.catalog-overview')?.scrollTo(0, 0);
          }}
        />
      )}
    </div>
  );
}
