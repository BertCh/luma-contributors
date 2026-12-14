// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {getFeatureCenter} from '../../map/features';
import {MapIcon} from '../../map/toolbar';
import type {MapDataset} from '../session';
import {
  createFilter,
  getLegacyFilterProblem,
  projectQueryRequest,
  recoverQueries,
  serializeQueries,
  querySchema,
  quoteField,
  validateQueryLength,
  QUERY_LENGTH_LIMIT,
  QUERY_NAME_LIMIT,
  type SavedQuery
} from './query-schema';
import type {ToolInput} from './types';
import './query.css';

type QueryStudioProps = {
  input?: ToolInput;
  onPublish: (dataset: MapDataset) => void;
};
const STORAGE_KEY = 'luma.map.queries.v1';
const BASE_QUERY = 'SELECT *\nFROM active';
const FUNCTIONS = [
  ['LON(_row)', 'Center longitude'],
  ['LAT(_row)', 'Center latitude'],
  ['AREA_M2(_row)', 'Polygon area in m²'],
  ['LENGTH_M(_row)', 'Line length or perimeter in m'],
  ['DISTANCE_M(_row, -74, 41)', 'Meters from a center to a location'],
  ['WITHIN_RADIUS(_row, -74, 41, 5000)', 'Center within a radius in meters'],
  ['INTERSECTS_BOX(_row, -75, 40, -73, 42)', 'Geometry crosses or occupies a box'],
  ['IN_ZONE(_row)', 'Center inside any target polygon']
];

function errorMessage(problem: unknown) {
  return problem instanceof Error ? problem.message : String(problem);
}

function readSaved() {
  try {
    return recoverQueries(localStorage.getItem(STORAGE_KEY) ?? '[]');
  } catch {
    return {entries: [], needsRecovery: true};
  }
}

function QueryEditor({input, onPublish}: QueryStudioProps & {input: ToolInput}) {
  const {layer, rows, layers} = input;
  const schema = React.useMemo(() => querySchema(layer), [layer]);
  const numeric =
    schema.find(item => item.numeric && item.key === layer.style.field) ??
    schema.find(item => item.numeric);
  const category =
    schema.find(item => /^(state|category|group|type|zone|track|community)$/i.test(item.key)) ??
    schema.find(item => !item.numeric) ??
    schema[0];
  const zones = layers.filter(item => item.kind === 'polygon' && item.id !== layer.id);
  const [zoneId, setZoneId] = React.useState('');
  const zone = zones.find(item => item.id === zoneId);
  const [text, setText] = React.useState(BASE_QUERY);
  const filterProblem = React.useMemo(() => getLegacyFilterProblem(text, schema), [text, schema]);
  const [name, setName] = React.useState('');
  const [library, setLibrary] = React.useState(readSaved);
  const {entries: saved, needsRecovery} = library;
  const [opening, setOpening] = React.useState(false);
  const [status, setStatus] = React.useState('');
  const [error, setError] = React.useState('');
  const [running, setRunning] = React.useState(false);
  const [filter, setFilter] = React.useState('');
  const [fieldName, setFieldName] = React.useState(numeric?.name ?? schema[0]?.name ?? '');
  const [operator, setOperator] = React.useState('=');
  const [value, setValue] = React.useState('');
  const field = schema.find(item => item.name === fieldName);
  const queryBox = React.useRef<HTMLTextAreaElement>(null);
  const active = React.useRef<Worker | null>(null);
  const upload = React.useRef<HTMLInputElement>(null);
  const coordinates = React.useMemo(
    () => (rows.length ? getFeatureCenter(layer.features[rows[0]]) : [0, 0]),
    [layer, rows]
  );
  const location = coordinates.map(number => Number(number.toFixed(5))).join(', ');
  const matches = schema.filter(item =>
    item.name.toLowerCase().includes(filter.toLowerCase().trim())
  );
  const frequency = category?.name === 'records' ? 'feature_count' : 'records';
  const average = category?.name === 'average' ? 'mean_value' : 'average';
  const examples = [
    {label: 'All features', query: BASE_QUERY, detail: 'Keep the original fields and geometry.'},
    ...(numeric
      ? [
          {
            label: 'Top 25',
            query:
              BASE_QUERY +
              '\nWHERE ' +
              quoteField(numeric.name) +
              ' IS NOT NULL\nORDER BY ' +
              quoteField(numeric.name) +
              ' DESC\nLIMIT 25',
            detail: 'Sort by ' + numeric.name + '.'
          }
        ]
      : []),
    ...(category
      ? [
          {
            label: 'Group summary',
            query:
              'SELECT ' +
              quoteField(category.name) +
              ', COUNT(*) AS ' +
              frequency +
              (numeric ? ',\n  AVG(' + quoteField(numeric.name) + ') AS ' + average : '') +
              '\nFROM active\nGROUP BY ' +
              quoteField(category.name) +
              '\nORDER BY ' +
              frequency +
              ' DESC',
            detail: 'Summarize features by ' + category.name + '.'
          }
        ]
      : []),
    {
      label: 'Near a location',
      query: BASE_QUERY + '\nWHERE WITHIN_RADIUS(_row, ' + location + ', 50000)',
      detail: 'Search 50 km around the first matching center.'
    },
    {
      label: 'Measure geometry',
      query:
        'SELECT _row AS feature_id, LON(_row) AS longitude,\n  LAT(_row) AS latitude,\n  AREA_M2(_row) / 1000000 AS area_km2,\n  LENGTH_M(_row) / 1000 AS length_km\nFROM active',
      detail: 'Calculate centers, area and length.'
    },
    ...(zones.length
      ? [
          {
            label: 'Inside zones',
            query: BASE_QUERY + '\nWHERE IN_ZONE(_row)',
            detail: 'Match centers against another polygon layer.'
          }
        ]
      : [])
  ];

  React.useEffect(() => {
    setRunning(false);
    return () => {
      active.current?.terminate();
      active.current = null;
    };
  }, [layer, rows, zone]);

  function edit(query: string) {
    try {
      validateQueryLength(query);
    } catch (problem) {
      setError(errorMessage(problem));
      return false;
    }
    setText(query);
    setError('');
    setStatus('');
    return true;
  }
  function replace(query: string) {
    if (edit(query)) queryBox.current?.focus();
  }
  function insert(fragment: string) {
    const editor = queryBox.current;
    if (!editor) return;
    const start = editor.selectionStart;
    const next = text.slice(0, start) + fragment + text.slice(editor.selectionEnd);
    if (!edit(next)) return;
    editor.focus();
    requestAnimationFrame(() =>
      editor.setSelectionRange(start + fragment.length, start + fragment.length)
    );
  }
  function updateLibrary(
    update: (current: SavedQuery[]) => SavedQuery[],
    message: string,
    replaceUnreadable = false
  ) {
    try {
      const current = readSaved();
      if (current.needsRecovery && !replaceUnreadable) {
        setLibrary(current);
        return;
      }
      const entries = update(current.entries);
      localStorage.setItem(STORAGE_KEY, serializeQueries(entries));
      setLibrary({entries, needsRecovery: false});
      setStatus(message);
      setError('');
    } catch (problem) {
      setError('Could not save in this browser. ' + errorMessage(problem));
    }
  }
  function exportQuery() {
    const link = document.createElement('a');
    link.download = (name.trim() || 'Map query') + '.sql';
    link.href = URL.createObjectURL(new Blob([text], {type: 'text/plain'}));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  async function loadQuery(file: File) {
    setOpening(true);
    try {
      if (file.size > QUERY_LENGTH_LIMIT * 4) throw new Error('The file is too large.');
      const content = await file.text();
      if (!content.trim() || content.length > QUERY_LENGTH_LIMIT)
        throw new Error('Open a query of 1–16,384 characters.');
      setName(file.name.replace(/\.sql$/i, '').slice(0, QUERY_NAME_LIMIT));
      setZoneId('');
      replace(content);
    } catch (problem) {
      setError(errorMessage(problem));
    } finally {
      setOpening(false);
    }
  }
  function stop() {
    active.current?.terminate();
    active.current = null;
    setRunning(false);
  }
  function run() {
    if (active.current || !rows.length || !text.trim() || filterProblem) return;
    setError('');
    setStatus('');
    try {
      const request = projectQueryRequest({query: text, layer, rows, zones: zone}, schema);
      const worker = new Worker(new URL('./query.worker.ts', import.meta.url), {type: 'module'});
      active.current = worker;
      setRunning(true);
      worker.onmessage = ({data}: {data: {dataset: MapDataset; error?: string}}) => {
        if (active.current !== worker) return;
        stop();
        if (data.error) {
          setError(data.error);
          return;
        }
        if (!data.dataset.features.length) {
          setStatus('No features matched. Adjust your query or filters.');
          return;
        }
        try {
          onPublish(data.dataset);
        } catch (error) {
          setError(errorMessage(error));
        }
      };
      const failWorker = () => {
        if (active.current !== worker) return;
        stop();
        setError('The query worker failed. Try a smaller selection.');
      };
      worker.onmessageerror = failWorker;
      worker.onerror = failWorker;
      worker.postMessage(request);
    } catch (problem) {
      stop();
      setError(errorMessage(problem));
    }
  }
  const savedName = saved.find(item => item.name === name.trim());
  return (
    <div className="query-studio">
      <div className="query-split">
        <div className="query-editor">
          <header>
            <div>
              <h2>Spatial SQL</h2>
              <span>CPU · Arrow</span>
            </div>
            <p>
              <strong>{layer.name}</strong> · {rows.length.toLocaleString()} of{' '}
              {layer.count.toLocaleString()} features
            </p>
          </header>
          <fieldset disabled={running || opening}>
            <div className="query-line">
              <select
                aria-label="Open a saved query"
                value=""
                onChange={event => {
                  const entry = saved[Number(event.target.value)];
                  if (entry) {
                    setName(entry.name);
                    setZoneId('');
                    replace(entry.query);
                  }
                }}
              >
                <option value="" disabled>
                  Saved queries ({saved.length})
                </option>
                {saved.map((entry, index) => (
                  <option value={index} key={entry.name}>
                    {entry.name}
                  </option>
                ))}
              </select>
              <button type="button" onClick={() => upload.current?.click()}>
                Open SQL
              </button>
              <input
                hidden
                type="file"
                ref={upload}
                accept=".sql,.txt"
                aria-label="Open SQL file"
                onChange={event => {
                  const file = event.currentTarget.files?.[0];
                  if (file) void loadQuery(file);
                  event.currentTarget.value = '';
                }}
              />
            </div>
            {needsRecovery && (
              <div className="query-line">
                <span role="alert">
                  The saved SQL library contains unreadable entries. Replacing the library keeps the
                  recovered queries and discards the rest.
                </span>
                <button
                  type="button"
                  onClick={() =>
                    updateLibrary(entries => entries, 'Saved SQL library replaced.', true)
                  }
                >
                  Replace saved library
                </button>
              </div>
            )}
            <div className="query-code">
              <textarea
                ref={queryBox}
                value={text}
                aria-label="SQL query"
                spellCheck={false}
                autoComplete="off"
                autoCapitalize="none"
                autoCorrect="off"
                maxLength={QUERY_LENGTH_LIMIT}
                onChange={event => edit(event.currentTarget.value)}
                onKeyDown={event => {
                  if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                    event.preventDefault();
                    run();
                  }
                }}
              />
              <span>Ctrl / ⌘ Enter</span>
            </div>
            {zones.length > 0 && (
              <label className="query-zone">
                IN_ZONE polygons
                <select
                  value={zone?.id ?? ''}
                  onChange={event => {
                    setZoneId(event.target.value);
                    edit(text);
                  }}
                >
                  <option value="">No target</option>
                  {zones.map(item => (
                    <option key={item.id} value={item.id}>
                      {item.name} · all rows
                    </option>
                  ))}
                </select>
              </label>
            )}
          </fieldset>
          <div className="query-line">
            <button
              type="button"
              className="query-run"
              disabled={opening || (!running && (!rows.length || !text.trim() || !!filterProblem))}
              onClick={() => {
                if (running) {
                  stop();
                  setStatus('Query canceled.');
                } else run();
              }}
            >
              <MapIcon name={running ? 'close' : 'forward'} />
              {running ? 'Cancel' : 'Run query'}
            </button>
            <span role="status">
              {running
                ? 'Querying filtered features…'
                : !rows.length
                  ? 'Clear the map filters to include rows.'
                  : status}
            </span>
          </div>
          {(error || filterProblem) && <div role="alert">{error || filterProblem}</div>}
          <fieldset disabled={running || opening}>
            <details>
              <summary>Save or export</summary>
              <div className="query-line">
                <input
                  aria-label="Query name"
                  placeholder="Query name"
                  maxLength={QUERY_NAME_LIMIT}
                  value={name}
                  onChange={event => setName(event.target.value)}
                />
                <button
                  type="button"
                  disabled={needsRecovery || !name.trim() || !text.trim()}
                  onClick={() =>
                    updateLibrary(
                      entries => [
                        {name: name.trim(), query: text},
                        ...entries.filter(item => item.name !== name.trim())
                      ],
                      'Saved in this browser.'
                    )
                  }
                >
                  {savedName ? 'Update' : 'Save'}
                </button>
                <button type="button" disabled={!text.trim()} onClick={exportQuery}>
                  Export SQL
                </button>
              </div>
              <div className="query-line">
                <small>
                  Only the SQL text and name are saved locally. Choose zone layers again after
                  loading.
                </small>
                {savedName && (
                  <button
                    type="button"
                    disabled={needsRecovery}
                    onClick={() =>
                      updateLibrary(
                        entries => entries.filter(item => item.name !== name.trim()),
                        'Removed from this browser.'
                      )
                    }
                  >
                    Remove
                  </button>
                )}
              </div>
            </details>
            {schema.length > 0 && (
              <details>
                <summary>Build a filter</summary>
                <div className="query-line">
                  <select
                    aria-label="Query field"
                    value={fieldName}
                    onChange={event => {
                      setFieldName(event.target.value);
                      setOperator('=');
                      setValue('');
                    }}
                  >
                    {schema.map(item => (
                      <option key={item.name}>{item.name}</option>
                    ))}
                  </select>
                  <select
                    aria-label="Query operator"
                    value={operator}
                    onChange={event => setOperator(event.currentTarget.value)}
                  >
                    {[
                      '=',
                      '<>',
                      '>',
                      '>=',
                      '<',
                      '<=',
                      'IS NULL',
                      'IS NOT NULL',
                      ...(field?.type === 'Text' ? ['LIKE'] : [])
                    ].map(item => (
                      <option key={item}>{item}</option>
                    ))}
                  </select>
                </div>
                <div className="query-line">
                  {!operator.startsWith('IS ') && (
                    <input
                      value={value}
                      aria-label="Query value"
                      maxLength={QUERY_LENGTH_LIMIT}
                      placeholder={field?.type}
                      onChange={event => setValue(event.target.value)}
                    />
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      try {
                        if (field)
                          replace(
                            BASE_QUERY +
                              '\nWHERE ' +
                              createFilter(field.name, field.type, operator, value, {
                                layer,
                                key: field.key
                              })
                          );
                      } catch (problem) {
                        setError(errorMessage(problem));
                      }
                    }}
                  >
                    Set query
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      try {
                        if (field)
                          insert(
                            createFilter(field.name, field.type, operator, value, {
                              layer,
                              key: field.key
                            })
                          );
                      } catch (problem) {
                        setError(errorMessage(problem));
                      }
                    }}
                  >
                    Insert condition
                  </button>
                </div>
              </details>
            )}
            <details open>
              <summary>Insert a field · {schema.length}</summary>
              <input
                type="search"
                aria-label="Search query fields"
                placeholder="Find a field"
                value={filter}
                onChange={event => setFilter(event.target.value)}
              />
              <div className="query-list">
                {matches.map(item => (
                  <button
                    key={item.name}
                    type="button"
                    onClick={() => insert(quoteField(item.name))}
                  >
                    <span>{item.name}</span>
                    <small>{item.type}</small>
                  </button>
                ))}
                {!matches.length && <p>No matching fields.</p>}
              </div>
            </details>
            <details>
              <summary>Insert a spatial function</summary>
              <div className="query-list">
                {FUNCTIONS.map(([code, label]) => (
                  <button key={code} type="button" onClick={() => insert(code)}>
                    <code>{code}</code>
                    <small>{label}</small>
                  </button>
                ))}
              </div>
            </details>
          </fieldset>
        </div>
        <div className="query-review">
          <div className="query-starters">
            <h2>Start with a question</h2>
            <p>
              Choose an example to replace the editor text. Each query reads the active map
              selection.
            </p>
            <div>
              {examples.map(example => (
                <button
                  type="button"
                  key={example.label}
                  disabled={running || opening}
                  onClick={() => {
                    if (example.label === 'Inside zones' && !zone) setZoneId(zones[0].id);
                    replace(example.query);
                  }}
                >
                  <span>
                    {example.label}
                    <MapIcon name="forward" size={14} />
                  </span>
                  <small>{example.detail}</small>
                </button>
              ))}
            </div>
            <h3>Query guide</h3>
            <p>
              Use one <code>SELECT</code> from <code>active</code>. Quote field names with double
              quotes and text with single quotes. Try <code>WHERE</code>, <code>GROUP BY</code>,{' '}
              <code>HAVING</code>, <code>ORDER BY</code> and <code>LIMIT</code>.
            </p>
            <p>
              Functions include <code>SUM</code>, <code>COUNT</code>, <code>MIN</code>,{' '}
              <code>MAX</code>, <code>AVG</code>, <code>ROUND</code>, <code>ABS</code>,{' '}
              <code>SQRT</code> and <code>POWER</code>.
            </p>
            <p>
              Each group has one row in Summary. Its values are mapped to every member geometry, so
              summing the map output would repeat group totals.
            </p>
            <p>
              Spatial functions take <code>_row</code>, the original zero-based row index. Centers
              use bounding boxes. Distance and area use a sphere. Boxes and zones include boundaries
              in planar longitude and latitude.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export function QueryStudio({input, onPublish}: QueryStudioProps) {
  return input ? (
    <QueryEditor input={input} onPublish={onPublish} key={input.layer.id} />
  ) : (
    <p className="query-blank">Add a map layer to start a spatial query.</p>
  );
}
