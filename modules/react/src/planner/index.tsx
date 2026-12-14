// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {
  getGPUAnalysisPortSuccessors,
  type GPUAnalysisOperatorIdentity,
  type GPUAnalysisPortSuccessor
} from '@luma-contributors/analysis/catalog';
import {StageInputs, useStageContracts, type ContractLoader} from './stage-inputs';
import {
  catalog,
  checkPlanByteLength,
  connectionKey,
  connectionsBetween,
  describe,
  exportPlan,
  toPlan,
  inspectStages,
  moveStage,
  type PipelinePlan,
  type PipelinePlanInspection,
  filterChoices,
  importPlan,
  label,
  removeStage,
  suggestions,
  type Choice,
  type Stage
} from './plan';
import './planner.css';

export {
  getPipelineConnections,
  inspectPipelinePlan,
  parsePipelinePlan,
  type PipelineInspectionOptions,
  type PipelinePlan,
  type PipelinePlanInspection,
  type PipelinePlanIssue,
  type PipelinePlanLink,
  type PipelinePlanStage,
  type Connection as PipelineConnection
} from './plan';

export type PipelinePlannerProps = {
  onInspect?: (identity: GPUAnalysisOperatorIdentity) => void;
  loadContracts?: ContractLoader;
  /** Controlled document. Omit onPlanChange to make it read-only. */
  plan?: PipelinePlan;
  /** Used once when uncontrolled. */
  initialPlan?: PipelinePlan;
  onPlanChange?: (plan: PipelinePlan) => void;
  bindingNames?: readonly string[];
  className?: string;
};

const all = catalog.map(entry => ({entry}));
const emptyStages: Stage[] = [];
const starters = catalog.filter(entry => {
  const audit = getGPUAnalysisPortSuccessors(entry.identity);
  return audit.status === 'audited' && audit.candidates.length > 0;
});

function kinds(side: 'inputs' | 'outputs') {
  return Array.from(new Set(catalog.flatMap(entry => entry[side]))).sort((left, right) =>
    label(left).localeCompare(label(right))
  );
}

const inputs = kinds('inputs');
const outputs = kinds('outputs');

function Requirements({port}: {port: GPUAnalysisPortSuccessor}) {
  return (
    <div className="pp-checks">
      <p>
        {port.producerPort.quantity} → {port.consumerPort.quantity}
      </p>
      {port.requiredCompanions.length > 0 && (
        <>
          <strong>Additional inputs</strong>
          <ul>
            {port.requiredCompanions.map(item => (
              <li key={item.name}>
                <b>{item.name}</b> · {item.quantity}
                {item.producerPortName && ' from ' + item.producerPortName}
                {item.appliesWhen && ' when ' + item.appliesWhen}
              </li>
            ))}
          </ul>
        </>
      )}
      {port.unresolvedConditions.length > 0 && (
        <>
          <strong>Conditions to verify</strong>
          <ul>
            {port.unresolvedConditions.map(condition => (
              <li key={condition}>{condition}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function Catalog({
  tail,
  add,
  searchInput
}: {
  searchInput: React.Ref<HTMLInputElement>;
  tail?: Stage;
  add?: (choice: Choice) => void;
}) {
  const [search, setSearch] = React.useState('');
  const [input, setInput] = React.useState('');
  const [output, setOutput] = React.useState('');
  const [limit, setLimit] = React.useState(30);
  const next = React.useMemo(() => (tail ? suggestions(tail.entry) : []), [tail?.entry]);
  const [related, setRelated] = React.useState(next.length > 0);
  const results = React.useMemo(
    () => filterChoices(related ? next : all, search, input, output),
    [related, next, search, input, output]
  );
  function reset() {
    setSearch('');
    setInput('');
    setOutput('');
    setLimit(30);
  }
  return (
    <section className="pp-browser" aria-label="Contributor catalog">
      <div className="pp-filters" onChange={() => setLimit(30)}>
        <div className="pp-line">
          <h2>Contributors</h2>
          <button type="button" disabled={!search && !input && !output} onClick={reset}>
            Reset
          </button>
        </div>
        {tail && (
          <>
            <div className="pp-switch">
              <button
                type="button"
                aria-pressed={related}
                onClick={() => {
                  reset();
                  setRelated(true);
                }}
              >
                Next stages
              </button>
              <button
                type="button"
                aria-pressed={!related}
                onClick={() => {
                  reset();
                  setRelated(false);
                }}
              >
                All
              </button>
            </div>
            <p>
              {related
                ? 'After ' + tail.entry.identity.exportName
                : add
                  ? next.length
                    ? 'Adds a stage without a connection.'
                    : 'No suggested links. Add an unconnected stage.'
                  : 'All contributors'}
            </p>
          </>
        )}
        <input
          ref={searchInput}
          type="search"
          aria-label="Search contributors"
          placeholder="Search names, topics or packages"
          value={search}
          onChange={event => setSearch(event.target.value)}
        />
        <div className="pp-line">
          <select
            aria-label="Input data kind"
            value={input}
            onChange={event => setInput(event.target.value)}
          >
            <option value="">All inputs</option>
            {inputs.map(kind => (
              <option key={kind} value={kind}>
                {label(kind)}
              </option>
            ))}
          </select>
          <select
            aria-label="Output data kind"
            value={output}
            onChange={event => setOutput(event.target.value)}
          >
            <option value="">All outputs</option>
            {outputs.map(kind => (
              <option key={kind} value={kind}>
                {label(kind)}
              </option>
            ))}
          </select>
        </div>
        <small role="status">
          {results.length} {related ? 'possible connections' : 'contributors'}
        </small>
      </div>
      <div className="pp-results" key={JSON.stringify([search, input, output, related])}>
        {results.slice(0, limit).map(choice => {
          const {entry, connection} = choice;
          const port = connection && 'port' in connection && connection.port;
          return (
            <div
              className="pp-result"
              key={entry.key + (connection ? connectionKey(connection) : '')}
            >
              <button type="button" disabled={!add} onClick={() => add?.(choice)}>
                <span>
                  <small>
                    {entry.family}
                    {entry.operator.role === 'helper' && ' · Helper'}
                  </small>
                  <strong>{entry.identity.exportName}</strong>
                  {connection ? (
                    <span className={port ? 'pp-port' : 'pp-type'}>{describe(connection)}</span>
                  ) : (
                    <span className="pp-summary">{entry.operator.summary}</span>
                  )}
                </span>
                {add && (
                  <span className="pp-plus">
                    <span className="pp-sr">Add stage</span>
                    <span aria-hidden="true">+</span>
                  </span>
                )}
              </button>
              {port && (
                <details>
                  <summary>Review inputs and conditions</summary>
                  <Requirements port={port} />
                </details>
              )}
            </div>
          );
        })}
        {!results.length && <p>No matches. Try another data kind or clear the search.</p>}
        {limit < results.length && (
          <button type="button" onClick={() => setLimit(limit + 30)}>
            Show more
          </button>
        )}
      </div>
    </section>
  );
}

function PlanReview({
  review,
  select
}: {
  review: PipelinePlanInspection;
  select: (stageIndex: number) => void;
}) {
  const [expanded, setExpanded] = React.useState(false);
  const [pageIndex, setPageIndex] = React.useState(0);
  const pageSize = 12;
  const lastPage = Math.max(0, Math.ceil(review.stages.length / pageSize) - 1);
  const currentPage = Math.min(pageIndex, lastPage);
  const start = currentPage * pageSize;
  const end = start + pageSize;
  const bindings = expanded
    ? review.bindings.filter(({stageIndex}) => stageIndex >= start && stageIndex < end)
    : [];
  return (
    <details className="pp-review" onToggle={event => setExpanded(event.currentTarget.open)}>
      <summary>
        Review plan · {review.issues.length} {review.issues.length === 1 ? 'check' : 'checks'} ·{' '}
        {review.bindings.length} {review.bindings.length === 1 ? 'binding' : 'bindings'}
      </summary>
      {expanded && (
        <>
          <p>
            Open a stage to check its signature. Verify coordinate systems, units and resource
            layouts before execution.
          </p>
          {lastPage > 0 && (
            <div className="pp-line">
              <button
                type="button"
                aria-disabled={currentPage === 0}
                onClick={() => setPageIndex(Math.max(0, currentPage - 1))}
              >
                Previous review page
              </button>
              <span role="status">
                Page {currentPage + 1} of {lastPage + 1}
              </span>
              <button
                type="button"
                aria-disabled={currentPage === lastPage}
                onClick={() => setPageIndex(Math.min(lastPage, currentPage + 1))}
              >
                Next review page
              </button>
            </div>
          )}
          {review.stages.slice(start, end).map(({operator, issues}, offset) => {
            const index = start + offset;
            return (
              <div key={index}>
                <button type="button" onClick={() => select(index)}>
                  {index + 1} · {operator.exportName}
                </button>
                {issues.map(({message}, position) => (
                  <p key={position}>{message}</p>
                ))}
              </div>
            );
          })}
          {bindings.length > 0 && (
            <>
              <strong>Resource bindings</strong>
              {bindings.map(({stageIndex, field, name}) => (
                <p key={stageIndex + ':' + field}>
                  {stageIndex + 1} · {field} ← {name}
                </p>
              ))}
            </>
          )}
        </>
      )}
    </details>
  );
}

function Details({
  row,
  previous,
  change,
  onInspect
}: {
  row: Stage;
  previous?: Stage;
  change?: (connection: Stage['connection']) => void;
  onInspect: PipelinePlannerProps['onInspect'];
}) {
  const {entry, connection} = row;
  const options = React.useMemo(
    () => (previous ? connectionsBetween(previous.entry, entry) : []),
    [previous?.entry, entry]
  );
  const kind = connection && 'kind' in connection ? connection.kind : undefined;
  return (
    <>
      <div className="pp-line">
        <small>{entry.family}</small>
        {onInspect && (
          <button type="button" onClick={() => onInspect(entry.identity)}>
            Inspect ↗
          </button>
        )}
      </div>
      <h2>{entry.identity.exportName}</h2>
      <p>{entry.operator.summary}</p>
      <h3>Data kinds</h3>
      <p>
        <strong>In</strong> · {entry.inputs.map(label).join(', ') || 'None listed'}
      </p>
      <p>
        <strong>Out</strong> · {entry.outputs.map(label).join(', ') || 'None listed'}
      </p>
      <p>
        <strong>Coordinates</strong> · {entry.operator.coordinateModels.join(', ') || 'Unspecified'}
      </p>
      <p>
        <strong>Readback</strong> · {entry.operator.readback}
      </p>
      {previous && (
        <>
          <h3>From {previous.entry.identity.exportName}</h3>
          {options.length > 0 && (
            <select
              aria-label="Incoming connection"
              disabled={!change}
              value={connection ? connectionKey(connection) : ''}
              onChange={event =>
                change?.(options.find(option => connectionKey(option) === event.target.value))
              }
            >
              <option value="">Unconnected</option>
              {options.map(link => (
                <option key={connectionKey(link)} value={connectionKey(link)}>
                  {describe(link)}
                </option>
              ))}
            </select>
          )}
          {!connection && (
            <p className="pp-warning">No connection selected. Supply inputs separately.</p>
          )}
          {connection && 'port' in connection && <Requirements port={connection.port} />}
          {kind && (
            <p>Only the data kind matches. Verify quantities, layouts and any additional inputs.</p>
          )}
        </>
      )}
      {(!connection || kind) && entry.inputs.some(input => input !== kind) && (
        <p className="pp-warning">
          Check external inputs ·{' '}
          {entry.inputs
            .filter(input => input !== kind)
            .map(label)
            .join(', ')}
        </p>
      )}
    </>
  );
}

export function PipelinePlanner(props: PipelinePlannerProps) {
  const [initial] = React.useState<PipelinePlan>(
    () => props.initialPlan ?? {version: 1, stages: []}
  );
  const input = props.plan ?? initial;
  const parsed = React.useMemo(() => {
    try {
      return {rows: importPlan(input)};
    } catch (reason) {
      return {error: reason instanceof Error ? reason.message : 'Invalid pipeline plan.'};
    }
  }, [input]);
  const [lastRows, setLastRows] = React.useState(parsed.rows);
  React.useLayoutEffect(() => {
    if (parsed.rows) setLastRows(parsed.rows);
  }, [parsed.rows]);
  const rows = parsed.rows ?? lastRows ?? (props.plan === undefined ? undefined : emptyStages);
  if (!rows) return <p role="alert">{parsed.error}</p>;
  const inputError =
    parsed.error &&
    `${parsed.error} ${lastRows ? 'Showing the last valid plan.' : 'Showing an empty plan.'}`;
  return <PlanEditor {...props} parsed={rows} inputError={inputError} />;
}

type PlannerPanel = 'catalog' | 'pipeline' | 'stage';

function PlanEditor({
  parsed,
  inputError,
  plan,
  onPlanChange,
  onInspect,
  loadContracts,
  bindingNames,
  className
}: PipelinePlannerProps & {parsed: Stage[]; inputError?: string}) {
  const [localRows, setLocalRows] = React.useState(parsed);
  const rows = plan === undefined ? localRows : parsed;
  const readOnly = plan !== undefined && !onPlanChange;
  const [selection, setSelected] = React.useState(0);
  const selected = Math.max(0, Math.min(selection, rows.length - 1));
  const [panel, setPanel] = React.useState<PlannerPanel>(rows.length ? 'pipeline' : 'catalog');
  const [focusDestination, setFocusDestination] = React.useState<{panel: PlannerPanel}>();
  const [error, setError] = React.useState('');
  const file = React.useRef<HTMLInputElement>(null);
  const searchInput = React.useRef<HTMLInputElement>(null);
  const details = React.useRef<HTMLElement>(null);
  const sequence = React.useRef<HTMLOListElement>(null);
  const selectedStageButton = React.useRef<HTMLButtonElement>(null);
  const sequenceHeading = React.useRef<HTMLHeadingElement>(null);
  const request = React.useRef(0);
  const current = rows[selected];
  const tail = rows.at(-1);
  const source = useStageContracts(current?.entry.identity, loadContracts);
  const review = React.useMemo(
    () => inspectStages(rows, {getContracts: source.getContracts, bindingNames}),
    [rows, source.getContracts, bindingNames]
  );

  React.useLayoutEffect(() => {
    sequence.current?.children[selected]?.scrollIntoView?.({block: 'nearest'});
    if (details.current) details.current.scrollTop = 0;
  }, [selected, current?.entry]);

  React.useLayoutEffect(() => {
    const destination = focusDestination?.panel;
    if (!destination) return;
    const element =
      destination === 'catalog'
        ? searchInput.current
        : destination === 'stage'
          ? details.current
          : (selectedStageButton.current ?? sequenceHeading.current);
    element?.focus();
  }, [focusDestination]);

  React.useLayoutEffect(
    () => () => {
      request.current++;
    },
    [rows, readOnly]
  );

  function commit(stages: Stage[]) {
    if (readOnly) return false;
    let next: PipelinePlan;
    try {
      next = toPlan(stages);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Invalid pipeline plan.');
      return false;
    }
    request.current++;
    if (plan === undefined) setLocalRows(stages);
    onPlanChange?.(next);
    setError('');
    return true;
  }

  function showPanel(destination: PlannerPanel) {
    setFocusDestination({panel: destination});
    setPanel(destination);
  }

  function select(index: number) {
    setSelected(index);
    showPanel('stage');
  }

  async function readPlan(source: File) {
    if (readOnly) return;
    const pending = ++request.current;
    let next: Stage[];
    try {
      checkPlanByteLength(source.size);
      const text = await source.text();
      if (request.current !== pending) return;
      next = importPlan(text);
    } catch (reason) {
      if (request.current !== pending) return;
      setError(
        reason instanceof SyntaxError
          ? 'Invalid JSON. Check the plan file.'
          : reason instanceof Error
            ? reason.message
            : 'Could not read the plan.'
      );
      return;
    }
    if (!commit(next)) return;
    setSelected(0);
    showPanel(next.length ? 'pipeline' : 'catalog');
  }

  function downloadPlan() {
    const download = document.createElement('a');
    const url = URL.createObjectURL(new Blob([exportPlan(rows)], {type: 'application/json'}));
    download.href = url;
    download.download = 'pipeline-plan.json';
    document.body.append(download);
    download.click();
    download.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function add(choice: Stage) {
    if (!commit([...rows, choice])) return;
    setSelected(rows.length);
    showPanel('pipeline');
  }

  function change(patch: Partial<Pick<Stage, 'draft' | 'connection'>>) {
    commit(rows.map((row, index) => (index === selected ? {...row, ...patch} : row)));
  }

  function move(destination: number) {
    if (!commit(moveStage(rows, selected, destination))) return;
    setSelected(destination);
    showPanel('stage');
  }

  function remove(index: number) {
    if (!commit(removeStage(rows, index))) return;
    setSelected(Math.max(0, selected > index ? selected - 1 : Math.min(selected, rows.length - 2)));
    showPanel(rows.length === 1 ? 'catalog' : 'pipeline');
  }

  return (
    <div
      className={['luma-planner', className].filter(Boolean).join(' ')}
      data-panel={panel === 'stage' && !current ? 'catalog' : panel}
    >
      <div className="pp-toolbar">
        <h2>Pipeline planner</h2>
        <small>{readOnly ? 'Read only' : 'Design only'} · No GPU execution</small>
        <input
          hidden
          type="file"
          disabled={readOnly}
          accept=".json,application/json"
          ref={file}
          aria-label="JSON plan"
          onChange={event => {
            const source = event.target.files?.[0];
            event.target.value = '';
            if (source) void readPlan(source);
          }}
        />
        <button type="button" disabled={readOnly} onClick={() => file.current?.click()}>
          Import JSON
        </button>
        <button type="button" className="pp-primary" onClick={downloadPlan}>
          Export JSON
        </button>
      </div>
      {inputError && (
        <p className="pp-line pp-error" role="alert">
          {inputError}
        </p>
      )}
      {error && (
        <div className="pp-line pp-error" role="alert">
          {error}
          <button type="button" onClick={() => setError('')}>
            Dismiss
          </button>
        </div>
      )}
      <div className="pp-mobile pp-switch">
        <button
          type="button"
          aria-pressed={panel === 'catalog'}
          onClick={() => showPanel('catalog')}
        >
          Catalog
        </button>
        <button
          type="button"
          aria-pressed={panel === 'pipeline'}
          onClick={() => showPanel('pipeline')}
        >
          Pipeline ({rows.length})
        </button>
        <button
          type="button"
          aria-pressed={panel === 'stage'}
          disabled={!current}
          onClick={() => showPanel('stage')}
        >
          Stage
        </button>
      </div>
      <div className="pp-body">
        <Catalog
          key={rows.length + ':' + tail?.entry.key}
          tail={tail}
          add={readOnly ? undefined : add}
          searchInput={searchInput}
        />
        <section className="pp-canvas" aria-label="Pipeline sequence">
          <div className="pp-line">
            <h2 tabIndex={-1} ref={sequenceHeading}>
              Pipeline
            </h2>
            <small role="status">
              {rows.length} {rows.length === 1 ? 'stage' : 'stages'}
            </small>
          </div>
          {rows.length > 0 && <PlanReview review={review} select={select} />}
          {!rows.length && (
            <div className="pp-start">
              <h2>{readOnly ? 'No stages' : 'Choose a first stage'}</h2>
              {!readOnly && (
                <p>
                  Add any contributor from the catalog. Each stage suggests what can follow its
                  outputs.
                </p>
              )}
              <button
                type="button"
                className="pp-mobile pp-primary"
                onClick={() => showPanel('catalog')}
              >
                Browse catalog
              </button>
              {!readOnly && starters.length > 0 && (
                <>
                  <h3>Try an audited connection</h3>
                  <p>Start with a producer to see named ports and their requirements.</p>
                  {starters.map(entry => (
                    <button type="button" key={entry.key} onClick={() => add({entry})}>
                      + {entry.identity.exportName}
                    </button>
                  ))}
                </>
              )}
            </div>
          )}
          <ol ref={sequence}>
            {rows.map((row, index) => (
              <li key={index + ':' + row.entry.key}>
                {index > 0 && (
                  <div
                    className={
                      'pp-edge ' +
                      (!row.connection
                        ? 'pp-warning'
                        : 'port' in row.connection
                          ? 'pp-port'
                          : 'pp-type')
                    }
                  >
                    <span>{row.connection ? '↓ ' + describe(row.connection) : 'Unconnected'}</span>
                  </div>
                )}
                <div className="pp-node" data-active={selected === index}>
                  <button
                    type="button"
                    ref={selected === index ? selectedStageButton : undefined}
                    aria-pressed={selected === index}
                    onClick={() => select(index)}
                  >
                    <b>{index + 1}</b>
                    <span>
                      <small>{row.entry.family}</small>
                      <strong>{row.entry.identity.exportName}</strong>
                      <small>
                        {row.entry.outputs.length
                          ? 'Out · ' + row.entry.outputs.map(label).join(', ')
                          : 'No listed output'}
                      </small>
                      {review.stages[index].missing.length > 0 && (
                        <small className="pp-warning">
                          Missing inputs · {review.stages[index].missing.length}
                        </small>
                      )}
                    </span>
                  </button>
                  <button
                    type="button"
                    aria-label={'Remove stage ' + (index + 1)}
                    disabled={readOnly}
                    onClick={() => remove(index)}
                  >
                    ×
                  </button>
                </div>
              </li>
            ))}
          </ol>
          {tail && !readOnly && (
            <button type="button" className="pp-add" onClick={() => showPanel('catalog')}>
              + Add next stage
            </button>
          )}
        </section>
        <section
          ref={details}
          className="pp-detail"
          aria-label="Stage details"
          tabIndex={-1}
          onKeyDown={event => {
            if (
              event.key === 'Escape' &&
              !event.defaultPrevented &&
              (event.target === event.currentTarget || event.target instanceof HTMLButtonElement)
            ) {
              event.preventDefault();
              event.stopPropagation();
              showPanel('pipeline');
            }
          }}
        >
          {current ? (
            <>
              <div className="pp-order" role="group" aria-label="Stage order">
                <button
                  type="button"
                  disabled={readOnly || selected === 0}
                  onClick={() => move(selected - 1)}
                >
                  ↑ Move up
                </button>
                <button
                  type="button"
                  disabled={readOnly || selected === rows.length - 1}
                  onClick={() => move(selected + 1)}
                >
                  ↓ Move down
                </button>
                <button
                  type="button"
                  disabled={readOnly}
                  title="Append a copy without a connection"
                  onClick={() => add({entry: current.entry, draft: current.draft})}
                >
                  Duplicate
                </button>
              </div>
              <Details
                row={current}
                previous={rows[selected - 1]}
                onInspect={onInspect}
                change={readOnly ? undefined : connection => change({connection})}
              />
              {review.stages[selected].issues.flatMap(({code, message}, index) =>
                code === 'unconnected' ||
                code === 'kind-only' ||
                code === 'companions' ||
                code === 'conditions' ? (
                  []
                ) : (
                  <p className="pp-warning" key={index}>
                    {message}
                  </p>
                )
              )}
              <StageInputs
                key={selected + ':' + current.entry.key}
                row={current}
                source={source}
                bindingNames={bindingNames}
                update={readOnly ? undefined : draft => change({draft})}
              />
            </>
          ) : (
            <>
              <h2>Stage details</h2>
              <p>
                Select a stage to review its inputs and outputs or open the contributor inspector.
              </p>
              <h3 className="pp-port">Audited ports</h3>
              <p>Named connections list companion inputs and conditions to verify.</p>
              <h3 className="pp-type">Type matches</h3>
              <p>
                Shared data kinds suggest possible links. Check the actual ports before using them.
              </p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
