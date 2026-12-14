// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {
  GPU_ANALYSIS_QUESTION_RECORDS,
  getGPUAnalysisQuestion,
  type GPUAnalysisOperatorIdentity
} from '@luma-contributors/analysis/catalog';
import {MapIcon} from '../../map/toolbar';
import {
  describeAccess,
  findDiscovery,
  indexDiscovery,
  type DiscoveryEntry,
  type DiscoveryFilters,
  type DiscoveryGuide,
  type DiscoveryMethod
} from './discovery-index';
import {getToolIssue, processingTools} from './registry';
import {getToolEngines} from './tool-search';
import type {ToolInput} from './types';
import './discovery.css';

export type DiscoveryProps = {
  input?: ToolInput;
  onSelect: (toolId: string) => void;
  onInspect?: (identity: GPUAnalysisOperatorIdentity) => void;
  onPlan?: (identity: GPUAnalysisOperatorIdentity) => void;
  hasExample?: (identity: GPUAnalysisOperatorIdentity) => boolean;
  initialQuery?: string;
};

const INDEX = indexDiscovery(processingTools);
const PACKAGES = [...new Set(INDEX.methods.map(entry => entry.operator.package))].sort();
const PAGE_SIZE = 30;
const SECTIONS = {guides: 'Workflows', operators: 'Operators', helpers: 'Helpers'};
type Section = keyof typeof SECTIONS;
const SECTIONS_ORDER = Object.keys(SECTIONS) as Section[];
const EMPTY_FILTERS: DiscoveryFilters = {query: '', question: '', packageName: '', access: ''};
const ACCESS_LABELS = {map: 'Map tool', input: 'Needs input', host: 'Host binding'};
const INPUT_NAMES: Record<string, string> = {
  points: 'Points',
  polygons: 'Polygons',
  lines: 'Lines',
  surface: 'Raster',
  network: 'Network',
  trajectories: 'Tracks',
  attributes: 'Table'
};

function getIdentity({operator}: DiscoveryMethod): GPUAnalysisOperatorIdentity {
  return {package: operator.package, exportName: operator.exportName};
}
function getPackageLabel(name: string) {
  return name.slice(name.lastIndexOf('/') + 1);
}
function getReference(entry: DiscoveryEntry) {
  return 'method' in entry ? entry.method : entry;
}

function getTitle(entry: DiscoveryEntry) {
  return 'template' in entry ? entry.template.title : entry.operator.exportName;
}

function GuideInputs({guide}: {guide: DiscoveryGuide}) {
  return (
    <section>
      <h3>Workflow inputs</h3>
      <ul className="discovery-inputs">
        {guide.template.slots.map(slot => (
          <li key={slot.name}>
            <span>{INPUT_NAMES[slot.kind] ?? slot.kind}</span>
            <div>
              <strong>{slot.label}</strong>
              {slot.fields.map(field => (
                <div key={field.role}>
                  {field.label} · {field.accepts.join(' or ')}
                  {typeof field.required === 'object' && ' · depends on settings'}
                  {!field.required && !/optional/i.test(field.label) && ' · optional'}
                </div>
              ))}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}

function MethodDetails({method}: {method: DiscoveryMethod}) {
  const {operator, kinds} = method;
  return (
    <section>
      <h3>Developer contract</h3>
      <dl className="discovery-contract">
        <dt>Input kinds</dt>
        <dd>{kinds.inputs.join(' · ') || 'None declared'}</dd>
        <dt>Output kinds</dt>
        <dd>{kinds.outputs.join(' · ') || 'None declared'}</dd>
        <dt>Coordinates</dt>
        <dd>{operator.coordinateModels.join(' · ') || 'Unspecified'}</dd>
        <dt>Readback</dt>
        <dd>{operator.readback}</dd>
        <dt>Stability</dt>
        <dd>{operator.stability}</dd>
        <dt>Status fields</dt>
        <dd>
          {operator.status === 'unknown'
            ? 'Unknown'
            : operator.status.join(' · ') || 'None declared'}
        </dd>
      </dl>
      {operator.limitation && (
        <details>
          <summary>Capacity and method limits</summary>
          <p>{operator.limitation}</p>
        </details>
      )}
    </section>
  );
}

function DiscoveryDetail({
  entry,
  input,
  issues,
  example,
  onInspect,
  onPlan,
  onSelect,
  onBack
}: Pick<DiscoveryProps, 'onInspect' | 'onPlan' | 'onSelect' | 'input'> & {
  entry: DiscoveryEntry;
  issues: ReadonlyMap<string, string | undefined>;
  example: boolean;
  onBack: () => void;
}) {
  const method = getReference(entry);
  const guide = 'template' in entry;
  const category = guide
    ? entry.template.name
    : entry.operator.role === 'helper'
      ? 'Helper'
      : getPackageLabel(entry.operator.package);
  return (
    <article className="discovery-detail" aria-label={getTitle(entry)}>
      <button className="discovery-back" type="button" onClick={onBack}>
        <MapIcon name="back" /> Results
      </button>
      <div className="discovery-eyebrow">{category}</div>
      <h2>{getTitle(entry)}</h2>
      {guide ? (
        <details>
          <summary>Reference method</summary>
          <p>{entry.template.method}</p>
        </details>
      ) : (
        <>
          {entry.questions.length > 0 && <p>{getGPUAnalysisQuestion(entry.questions[0]).label}</p>}
          {entry.operator.summary && <p>{entry.operator.summary}</p>}
        </>
      )}
      <section>
        <h3>{guide ? 'On your map' : 'Related map tools'}</h3>
        {input && entry.tools.length > 0 && (
          <div className="discovery-context">
            <MapIcon name={input.kind === 'mixed' ? 'layers' : input.kind} size={16} />
            <span>{input.layer.name}</span>
            <small>
              {input.rows.length.toLocaleString()} / {input.layer.count.toLocaleString()} rows
            </small>
          </div>
        )}
        {entry.tools.length ? (
          <div className="discovery-tools">
            {[...entry.tools]
              .sort(
                (first, second) =>
                  Number(Boolean(issues.get(first.id))) - Number(Boolean(issues.get(second.id)))
              )
              .map(tool => (
                <div key={tool.id}>
                  <button type="button" onClick={() => onSelect(tool.id)}>
                    <span>{tool.name}</span>
                    <small>{getToolEngines(tool).join(' / ')}</small>
                    <MapIcon name="forward" size={16} />
                  </button>
                  <p>{tool.description}</p>
                  <p>
                    <strong>Result</strong> · {tool.output}
                  </p>
                  {issues.get(tool.id) && (
                    <p className="discovery-need">
                      <MapIcon name="inspect" size={15} /> {issues.get(tool.id)}
                    </p>
                  )}
                </div>
              ))}
          </div>
        ) : (
          <p className="discovery-bridge">
            {method?.operator.role === 'helper'
              ? 'This building block needs a host application to supply resources.'
              : 'No linked map tool. To run on your own data, bind the inputs and outputs in a host application.'}
          </p>
        )}
      </section>
      {guide && <GuideInputs guide={entry} />}
      {method && (
        <section>
          <h3>{guide ? 'Related contributor' : 'Package'}</h3>
          <code>{method.operator.package}</code>
          {guide && <strong className="discovery-export">{method.operator.exportName}</strong>}
          <div className="discovery-actions">
            {onInspect && (
              <button type="button" onClick={() => onInspect(getIdentity(method))}>
                <MapIcon name="inspect" />
                {example ? 'Inspect & try example' : 'Inspect contributor'}
              </button>
            )}
            {onPlan && (
              <button type="button" onClick={() => onPlan(getIdentity(method))}>
                <MapIcon name="plus" />
                Add to pipeline
              </button>
            )}
          </div>
          {example && <small>Examples use their own sample data.</small>}
          {onPlan && <small>Pipeline drafts need host bindings to run.</small>}
        </section>
      )}
      {!guide && <MethodDetails method={entry} />}
    </article>
  );
}

export function Discovery({
  input,
  onSelect,
  onInspect,
  onPlan,
  hasExample,
  initialQuery = ''
}: DiscoveryProps) {
  const [filters, setFilters] = React.useState({...EMPTY_FILTERS, query: initialQuery});
  const [section, setSection] = React.useState<Section>();
  const [selected, setSelected] = React.useState<string>();
  const [showDetail, setShowDetail] = React.useState(false);
  const [page, setPage] = React.useState(0);
  const list = React.useRef<HTMLDivElement>(null);
  const details = React.useRef<HTMLDivElement>(null);
  const search = React.useRef<HTMLInputElement>(null);
  const issues = React.useMemo(
    () =>
      new Map(
        processingTools.map(tool => [
          tool.id,
          input ? getToolIssue(tool, input) : 'Choose a layer to use this tool.'
        ])
      ),
    [input]
  );
  const examples = React.useMemo(
    () =>
      new Set(
        hasExample
          ? INDEX.methods.filter(method => hasExample(getIdentity(method))).map(method => method.id)
          : []
      ),
    [hasExample]
  );
  const results = React.useMemo(
    () => findDiscovery(INDEX, filters, issues, examples),
    [filters, issues, examples]
  );
  // Exact export searches go straight to the operator even if a workflow also mentions it.
  const query = filters.query.trim().toLowerCase();
  const active =
    section ??
    (query && results.operators[0]?.name === query
      ? 'operators'
      : query && results.helpers[0]?.name === query
        ? 'helpers'
        : (SECTIONS_ORDER.find(key => results[key].length > 0) ?? 'guides'));
  const entries: DiscoveryEntry[] = results[active];
  const offset = Math.min(page, Math.max(0, Math.ceil(entries.length / PAGE_SIZE) - 1)) * PAGE_SIZE;
  const visible = entries.slice(offset, offset + PAGE_SIZE);
  const current = visible.find(item => item.id === selected) ?? visible[0];
  function update(patch: Partial<DiscoveryFilters>, next: Section | null | undefined = section) {
    setFilters(previous => ({...previous, ...patch}));
    setSection(next ?? undefined);
    setSelected(undefined);
    setShowDetail(false);
    setPage(0);
  }
  function changePage(change: number) {
    setSelected(undefined);
    setShowDetail(false);
    setPage(offset / PAGE_SIZE + change);
  }
  React.useLayoutEffect(() => {
    if (list.current) list.current.scrollTop = 0;
  }, [offset, active, filters]);
  React.useLayoutEffect(() => {
    if (details.current) details.current.scrollTop = 0;
  }, [current?.id]);
  function choose(entry: DiscoveryEntry, keyboard = false) {
    setSelected(entry.id);
    setShowDetail(true);
    requestAnimationFrame(() => {
      const back = details.current?.querySelector<HTMLButtonElement>('.discovery-back');
      if (back?.offsetWidth) back.focus();
      else if (keyboard) details.current?.focus();
    });
  }
  function back() {
    setShowDetail(false);
    requestAnimationFrame(() =>
      list.current?.querySelector<HTMLButtonElement>('[aria-current=true]')?.focus()
    );
  }
  function hasScene(entry: DiscoveryEntry) {
    const method = getReference(entry);
    return Boolean(method && examples.has(method.id));
  }

  return (
    <div className="discovery" data-detail={Boolean(showDetail && current?.id === selected)}>
      <div className="discovery-browser">
        <div className="discovery-filters">
          <div className="discovery-search">
            <MapIcon name="search" />
            <input
              ref={search}
              type="search"
              aria-label="Search workflows, operators and helpers"
              placeholder="Search by question or method"
              value={filters.query}
              onChange={event => update({query: event.target.value})}
              onKeyDown={event => {
                if (event.key === 'Enter' && !event.nativeEvent.isComposing && current) {
                  event.preventDefault();
                  choose(current, true);
                }
              }}
            />
          </div>
          <select
            aria-label="Analysis question"
            value={filters.question}
            onChange={event =>
              update({question: event.target.value as DiscoveryFilters['question']})
            }
          >
            <option value="">All questions</option>
            {GPU_ANALYSIS_QUESTION_RECORDS.map(question => (
              <option key={question.id} value={question.id}>
                {question.label}
              </option>
            ))}
          </select>
          <div className="discovery-pair">
            <select
              aria-label="Catalog package"
              value={filters.packageName}
              onChange={event => update({packageName: event.target.value})}
            >
              <option value="">All packages</option>
              {PACKAGES.map(name => (
                <option value={name} key={name}>
                  {getPackageLabel(name)}
                </option>
              ))}
            </select>
            <select
              aria-label="Catalog access"
              value={filters.access}
              onChange={event => update({access: event.target.value as DiscoveryFilters['access']})}
            >
              <option value="">All access</option>
              <option value="map">Map tool</option>
              <option value="input">Needs input</option>
              {hasExample && <option value="example">Has example</option>}
              <option value="host">Host binding</option>
            </select>
          </div>
          <div className="discovery-tabs" role="group" aria-label="Catalog sections">
            {SECTIONS_ORDER.map(key => (
              <button
                key={key}
                type="button"
                aria-pressed={active === key}
                onClick={() => update({}, key)}
              >
                {SECTIONS[key]} <span>{results[key].length.toLocaleString()}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="discovery-list" ref={list}>
          {visible.map(entry => {
            const access = describeAccess(entry, issues);
            return (
              <button
                type="button"
                key={entry.id}
                aria-current={current === entry}
                onClick={() => choose(entry)}
              >
                <strong>{getTitle(entry)}</strong>
                <small>
                  {'template' in entry
                    ? entry.template.name
                    : getPackageLabel(entry.operator.package)}
                </small>
                <span className="discovery-access" data-access={access}>
                  {ACCESS_LABELS[access]}
                  {hasScene(entry) && ' · Example'}
                </span>
              </button>
            );
          })}
          {!visible.length && (
            <div className="discovery-empty">
              <p>No matching {SECTIONS[active].toLowerCase()}.</p>
              <button
                type="button"
                onClick={() => {
                  update(EMPTY_FILTERS, null);
                  search.current?.focus();
                }}
              >
                Reset search
              </button>
            </div>
          )}
        </div>
        <div className="discovery-count">
          <span role="status">
            {entries.length > 0 && (
              <>
                {offset + 1}–{offset + visible.length} of{' '}
              </>
            )}
            {entries.length.toLocaleString()} {SECTIONS[active].toLowerCase()}
          </span>
          {entries.length > PAGE_SIZE && (
            <>
              <button
                type="button"
                aria-label="Previous catalog page"
                disabled={!offset}
                onClick={() => changePage(-1)}
              >
                <MapIcon name="back" />
              </button>
              <button
                type="button"
                aria-label="Next catalog page"
                disabled={offset + PAGE_SIZE >= entries.length}
                onClick={() => changePage(1)}
              >
                <MapIcon name="forward" />
              </button>
            </>
          )}
        </div>
      </div>
      <div className="discovery-preview" ref={details} tabIndex={-1}>
        {current ? (
          <DiscoveryDetail
            key={current.id}
            entry={current}
            input={input}
            issues={issues}
            example={hasScene(current)}
            onInspect={onInspect}
            onSelect={onSelect}
            onPlan={onPlan}
            onBack={back}
          />
        ) : (
          <div className="discovery-empty">Choose another section or broaden your search.</div>
        )}
      </div>
    </div>
  );
}
