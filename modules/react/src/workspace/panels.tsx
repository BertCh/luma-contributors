// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {
  formatAttributeValue,
  getFeatureBounds,
  getFeatureCenter,
  measureFeature
} from '../map/features';
import {formatMeasurement} from '../map/projection';
import {MapIcon} from '../map/toolbar';
import {getAnalysisInput, getAnalysisOptions} from './analysis-options';
import {FIELD_OPERATIONS, getFieldNameProblem} from './attributes';
import {
  getResultField,
  getSuitabilityScores,
  type MapOperation,
  type SuitabilityOperation
} from './operations';
import {runMapOperation} from './map-execution';
import {getProximityConflict} from './proximity';
import type {Interval, MapDataset, MapLayer} from './session';
import {findThresholdSlices} from './threshold';
import './analysis-tools.css';

function valueText(value: unknown) {
  if (value == null) return '—';
  if (typeof value === 'number') return value.toLocaleString(undefined, {maximumFractionDigits: 5});
  return formatAttributeValue(value);
}

/** Index the non-temporal population once, then return each window in original row order. */
export function indexTimeRows(
  rows: readonly number[],
  timestamps: readonly number[],
  exact = false
) {
  const entries: {row: number; time: number}[] = [];
  for (const row of rows) {
    const time = timestamps[row];
    if (Number.isFinite(time)) entries.push({row, time});
  }
  entries.sort((left, right) => left.time - right.time);

  const readTime = (index: number) => entries[index].time;
  return ([minimum, maximum]: Interval, exactBounds = exact) =>
    findThresholdSlices(entries.length, readTime, {minimum, maximum, exact: exactBounds})
      .flatMap(([start, end]) => entries.slice(start, end).map(({row}) => row))
      .sort((left, right) => left - right);
}

export function FeatureInspector({
  layer,
  row,
  onClose,
  onLocate
}: {
  layer: MapLayer;
  row: number;
  onClose: () => void;
  onLocate: () => void;
}) {
  const feature = layer.features[row];
  const measures = React.useMemo(() => feature && measureFeature(feature), [feature]);
  if (!feature) return null;
  return (
    <section className="gis-block">
      <div className="gis-line">
        <strong>{layer.labels[row]}</strong>
        <button
          className="gis-action"
          type="button"
          onClick={onClose}
          aria-label="Deselect feature"
        >
          <MapIcon name="close" />
        </button>
      </div>
      <div className="gis-line">
        <small>
          {feature.geometry.type} ·{' '}
          {getFeatureCenter(feature)
            .map(value => value.toFixed(4))
            .join(', ')}
        </small>
        <button
          type="button"
          className="gis-action"
          aria-label="Zoom to feature"
          onClick={onLocate}
        >
          <MapIcon name="fit" />
        </button>
      </div>
      <dl className="gis-properties">
        {measures.lengthMeters !== null && (
          <div>
            <dt>{measures.areaSquareMeters === null ? 'Length' : 'Perimeter'}</dt>
            <dd>{formatMeasurement(measures.lengthMeters)}</dd>
          </div>
        )}
        {measures.areaSquareMeters !== null && (
          <div>
            <dt>Area</dt>
            <dd>{formatMeasurement(measures.areaSquareMeters, true)}</dd>
          </div>
        )}
        {Object.entries(feature.properties).map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{valueText(value)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

export function FeatureTable({
  layer,
  rows,
  selected,
  onSelect,
  onHover
}: {
  layer: MapLayer;
  rows: readonly number[];
  selected: number | null;
  onSelect: (row: number) => void;
  onHover: (row: number | null) => void;
}) {
  const [order, setOrder] = React.useState<{key: string | null; ascending: boolean}>({
    key: null,
    ascending: true
  });
  const [page, setPage] = React.useState(0);
  const sorted = React.useMemo(() => {
    const {key, ascending} = order;
    if (key === null) return rows;
    const numeric = layer.columns.find(column => column.key === key)?.values;
    const direction = ascending ? 1 : -1;
    const compare = new Intl.Collator(undefined, {numeric: true});
    const text = new Map(
      rows.map(row => {
        const properties = layer.features[row].properties;
        const value = Object.hasOwn(properties, key) ? properties[key] : null;
        const missing =
          value == null ||
          (typeof value === 'string' && !value.trim()) ||
          (typeof value === 'number' && !Number.isFinite(value));
        const label = typeof value === 'string' ? value : formatAttributeValue(value);
        return [row, {label, missing}];
      })
    );
    return [...rows].sort((first, second) => {
      const left = text.get(first)!;
      const right = text.get(second)!;
      if (numeric) {
        const leftValue = numeric[first];
        const rightValue = numeric[second];
        const leftNumeric = Number.isFinite(leftValue);
        const rightNumeric = Number.isFinite(rightValue);
        if (left.missing || right.missing)
          return Number(left.missing) - Number(right.missing) || first - second;
        if (leftNumeric !== rightNumeric)
          return direction * (Number(rightNumeric) - Number(leftNumeric));
        if (leftNumeric) return direction * (leftValue - rightValue) || first - second;
      }
      return direction * compare.compare(left.label, right.label) || first - second;
    });
  }, [order, rows, layer.columns, layer.features]);
  const last = Math.max(0, Math.ceil(rows.length / 30) - 1);
  const current = Math.min(last, page);
  React.useEffect(() => {
    const position = selected === null ? -1 : sorted.indexOf(selected);
    setPage(position < 0 ? 0 : Math.floor(position / 30));
  }, [selected, sorted]);
  const body = React.useRef<HTMLDivElement>(null);
  React.useLayoutEffect(() => {
    const element = body.current?.querySelector<HTMLTableRowElement>('tr[data-active=true]');
    if (body.current) body.current.scrollTop = element ? element.offsetTop - 32 : 0;
  }, [selected, current, sorted]);
  return (
    <div className="gis-table" onMouseLeave={() => onHover(null)}>
      <div className="gis-line">
        <strong>
          {layer.name} · {rows.length.toLocaleString()} rows
        </strong>
        <button
          className="gis-action"
          type="button"
          aria-label="Previous table page"
          disabled={current === 0}
          onClick={() => setPage(current - 1)}
        >
          ←
        </button>
        {current + 1} / {last + 1}
        <button
          className="gis-action"
          type="button"
          aria-label="Next table page"
          disabled={current === last}
          onClick={() => setPage(current + 1)}
        >
          →
        </button>
      </div>
      <div ref={body}>
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              {layer.keys.map(key => (
                <th
                  key={key}
                  aria-sort={
                    order.key === key ? (order.ascending ? 'ascending' : 'descending') : undefined
                  }
                >
                  <button
                    type="button"
                    onClick={() =>
                      setOrder({key, ascending: order.key !== key || !order.ascending})
                    }
                  >
                    {key} {order.key === key ? (order.ascending ? '↑' : '↓') : ''}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.slice(current * 30, current * 30 + 30).map(row => (
              <tr
                key={row}
                data-active={row === selected}
                onClick={() => onSelect(row)}
                onMouseEnter={() => onHover(row)}
              >
                <th>
                  <button
                    type="button"
                    aria-pressed={row === selected}
                    onFocus={() => onHover(row)}
                    onBlur={() => onHover(null)}
                  >
                    {layer.labels[row]}
                  </button>
                </th>
                {layer.keys.map(key => (
                  <td key={key}>{valueText(layer.features[row].properties[key])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const GUIDANCE: Record<MapOperation['type'], string> = {
  extract: 'Keep the matching features and their attributes in a separate layer.',
  buffer: 'Draw an approximate zone around each feature. Overlapping zones stay separate.',
  centers: 'Place a point at each bounding-box midpoint. This can fall outside a polygon.',
  measure:
    'Measure spherical length in meters and area in square meters. Perimeters include holes.',
  calculate: 'Combine numeric values. Missing inputs and division by zero produce no data.',
  rank: 'Rank finite values from smallest to largest. Ties share the average rank.',
  standardize:
    'Show how many population standard deviations each value is above or below the mean.',
  lag: 'Average nearby values using other bounding-box centers. Isolated rows and missing values have no result.',
  grid: 'Group points into occupied cells and color them by count.',
  join: 'Summarize points inside each polygon. The second layer contributes all its features.',
  nearest:
    'Find the closest target. Returns meters, label and zero-based target index. Exact ties use the lowest index.',
  catchment:
    'Count target centers within the radius, including the boundary. Optionally summarize a numeric field.',
  suitability:
    'Blend two criteria on a 0–100 scale. Each spans its minimum to maximum across complete pairs. Missing pairs stay blank.'
};

function previewScores(layer: MapLayer, rows: readonly number[], operation: SuitabilityOperation) {
  try {
    const {score, complete} = getSuitabilityScores(layer, operation, rows);
    const best: {row: number; value: number}[] = [];
    if (rows.length <= 50_000) {
      for (const row of complete) {
        const value = score(row)!;
        if (best.length === 3 && value <= best[2].value) continue;
        best.push({row, value});
        best.sort((left, right) => right.value - left.value);
        if (best.length > 3) best.pop();
      }
    }
    return {best, count: complete.length};
  } catch (error) {
    return {error: error instanceof Error ? error.message : String(error)};
  }
}

type AnalysisOption = ReturnType<typeof getAnalysisOptions>[number];

function defaultChoices(option: AnalysisOption, preferred: string) {
  const {fields, targets, type} = option;
  const varying = type === 'suitability' ? fields.filter(field => field.varies) : fields;
  const first = varying.find(field => field.key === preferred) ?? varying[0] ?? fields[0];
  const second =
    varying.find(field => field !== first) ?? fields.find(field => field !== first) ?? first;
  return {
    operation: type,
    first: first?.key ?? '',
    second: second?.key ?? '',
    targetId: targets[0]?.id,
    firstWeight: type === 'suitability' && varying.length === 1 ? 100 : 50,
    formula: (fields.length === 1 ? 'multiply' : 'divide') as keyof typeof FIELD_OPERATIONS,
    summary: null as string | null
  };
}

export function SpatialTools({
  layer,
  layers,
  rows,
  initialOperation,
  onAdd,
  onError
}: {
  layer: MapLayer;
  layers: readonly MapLayer[];
  rows: readonly number[];
  initialOperation?: MapOperation['type'];
  onAdd: (dataset: MapDataset) => void;
  onError: (message: string) => void;
}) {
  const input = React.useMemo(() => getAnalysisInput(layer, rows), [layer, rows]);
  const options = React.useMemo(
    () => getAnalysisOptions(layer, layers, input),
    [layer, layers, input]
  );
  const available = options.filter(option => !option.reason);
  const unavailable = options.filter(option => option.reason);
  const groups = new Set(available.map(option => option.group));
  function findOption(type: MapOperation['type']) {
    return options.find(option => option.type === type)!;
  }
  // Pin choices by identity. Changing filters or reordering layers must never retarget a run.
  const [choices, setChoices] = React.useState(() =>
    defaultChoices(
      findOption(initialOperation ?? (input.kind === 'point' ? 'grid' : 'extract')),
      layer.style.field
    )
  );
  const {operation, first, second, targetId, summary, firstWeight, formula} = choices;
  const selected = findOption(operation);
  const {fields, targets, reason} = selected;
  const [distance, setDistance] = React.useState('10000');
  const [progress, setProgress] = React.useState<number | null>(null);
  const busy = progress !== null;
  const proximity = operation === 'nearest' || operation === 'catchment';
  const target = targets.find(item => item.id === targetId);
  const summaryFields =
    (operation === 'join' && input.kind === 'point') || target?.id === layer.id
      ? input.fields
      : (target?.columns ?? []);
  // Polygon joins require a nonblank point field. Catchments can also summarize an unnamed column.
  const summaryOptions = summaryFields
    .filter(column => operation !== 'join' || column.key.trim())
    .map(({key}) => ({key, value: JSON.stringify(key), label: key.trim() ? key : 'Unnamed field'}));
  const summaryField =
    summary === null ? undefined : summaryOptions.find(option => option.key === summary)?.key;
  const [name, setName] = React.useState('');
  const [invertFirst, setInvertFirst] = React.useState(false);
  const [invertSecond, setInvertSecond] = React.useState(false);
  const suitability = React.useMemo<SuitabilityOperation>(
    () => ({type: 'suitability', first, second, firstWeight, invertFirst, invertSecond}),
    [first, second, firstWeight, invertFirst, invertSecond]
  );
  const preview = React.useMemo(
    () => (operation === 'suitability' && !reason ? previewScores(layer, rows, suitability) : null),
    [operation, reason, layer, rows, suitability]
  );
  const pending = React.useRef<AbortController | null>(null);
  React.useLayoutEffect(() => () => pending.current?.abort(), [layer, rows, target]);
  const usesRadius = ['buffer', 'grid', 'lag', 'catchment'].includes(operation);

  const usesPair = operation === 'calculate' || operation === 'suitability';
  const usesField = ['rank', 'standardize', 'lag'].includes(operation);
  const meters = Number(distance);
  const hasField = (key: string) => fields.some(field => field.key === key);
  const missingSummary = summary !== null && summaryField === undefined;
  const invalidDistance = usesRadius && !(Number.isFinite(meters) && meters > 0);
  const nameProblem = operation === 'calculate' ? getFieldNameProblem(layer, name) : undefined;
  const feedback = React.useId();

  function getProblem() {
    if (reason) return reason;
    if ((proximity || operation === 'join') && !target)
      return 'The previous target is unavailable. Select a compatible layer.';
    if (missingSummary) return 'Choose another attribute or count only.';
    if ((usesField || usesPair) && (!hasField(first) || (usesPair && !hasField(second))))
      return 'Choose an available numeric field or adjust the filters.';
    if (invalidDistance) return 'Enter a positive distance in meters.';
    if (
      operation === 'lag' &&
      layer.keys.includes(getResultField({type: operation, field: first, meters}))
    )
      return 'This neighbor mean already exists. Change the field or radius.';
    if (operation === 'catchment' && summaryField !== undefined)
      return getProximityConflict(layer, operation, true);
    return nameProblem ?? preview?.error;
  }
  const problem = getProblem();

  function fieldPicker(label: string, position: 'first' | 'second') {
    const key = choices[position];
    const missing = !hasField(key);
    return (
      <label>
        {label}
        <select
          aria-invalid={missing}
          value={key}
          onChange={event => setChoices({...choices, [position]: event.target.value})}
        >
          {missing && (
            <option disabled value={key}>
              Unavailable · {key}
            </option>
          )}
          {fields.map(field => (
            <option key={field.key} value={field.key}>
              {field.key}
            </option>
          ))}
        </select>
      </label>
    );
  }

  function describeOperation(): MapOperation {
    switch (operation) {
      case 'lag':
        return {type: operation, field: first, meters};
      case 'rank':
      case 'standardize':
        return {type: operation, field: first};
      case 'buffer':
      case 'grid':
        return {type: operation, meters};
      case 'join':
        if (!target) throw new Error('Add a matching point or polygon layer first.');
        return {type: operation, target, field: summaryField};
      case 'nearest':
      case 'catchment':
        if (!target) throw new Error('Choose a target layer.');
        return operation === 'nearest'
          ? {type: operation, target}
          : {type: operation, target, meters, field: summaryField};
      case 'suitability':
        return suitability;
      case 'calculate':
        return {
          type: operation,
          field: name,
          expression: {operator: formula, left: {field: first}, right: {field: second}}
        };
      default:
        return {type: operation};
    }
  }
  async function run() {
    if (problem || pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setProgress(0);
    onError('');
    try {
      const result = await runMapOperation(layer, describeOperation(), rows, {
        signal: controller.signal,
        onProgress: completed => {
          if (!controller.signal.aborted) setProgress(completed);
        }
      });
      if (!controller.signal.aborted) onAdd(result);
    } catch (error) {
      if (!controller.signal.aborted)
        onError(error instanceof Error ? error.message : String(error));
    } finally {
      pending.current = null;
      setProgress(null);
    }
  }
  return (
    <div className="gis-form gis-analysis">
      {rows.length > 0 && (
        <div className="gis-analysis-scope">
          <strong>{layer.name}</strong>
          <small>
            {input.count.toLocaleString()}
            {input.count < layer.count && ' of ' + layer.count.toLocaleString()}{' '}
            {input.kind === 'mixed' ? 'mixed feature' : input.kind}
            {input.count === 1 ? '' : 's'}
            {' · '}
            {input.fields.length.toLocaleString()} numeric{' '}
            {input.fields.length === 1 ? 'field' : 'fields'}
          </small>
        </div>
      )}
      <fieldset className="gis-form" disabled={busy}>
        <label>
          Operation
          <select
            aria-label="Operation"
            aria-invalid={Boolean(reason)}
            value={operation}
            onChange={event => {
              const option = findOption(event.target.value as MapOperation['type']);
              setChoices(defaultChoices(option, layer.style.field));
            }}
          >
            {reason && (
              <option value={operation} disabled>
                Unavailable · {selected.label}
              </option>
            )}
            {[...groups].map(group => (
              <optgroup key={group} label={group}>
                {available
                  .filter(option => option.group === group)
                  .map(option => (
                    <option key={option.type} value={option.type}>
                      {option.label}
                    </option>
                  ))}
              </optgroup>
            ))}
          </select>
        </label>
        {!reason && (
          <>
            <small>{GUIDANCE[operation]}</small>
            {operation === 'calculate' && (
              <label>
                New field name
                <input
                  required
                  aria-invalid={Boolean(name.trim() && nameProblem)}
                  value={name}
                  onChange={event => setName(event.currentTarget.value)}
                />
              </label>
            )}
            {usesPair && (
              <>
                {fieldPicker('First field', 'first')}
                {operation === 'calculate' ? (
                  <label>
                    Calculation
                    <select
                      value={formula}
                      onChange={event =>
                        setChoices({
                          ...choices,
                          formula: event.currentTarget.value as keyof typeof FIELD_OPERATIONS
                        })
                      }
                    >
                      {Object.entries(FIELD_OPERATIONS).map(([key, label]) => (
                        <option key={key} value={key}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <label className="gis-preference">
                    <input
                      type="checkbox"
                      checked={invertFirst}
                      onChange={event => setInvertFirst(event.currentTarget.checked)}
                    />
                    Prefer lower first values
                  </label>
                )}
                {fieldPicker('Second field', 'second')}
                {operation === 'suitability' && (
                  <>
                    <label className="gis-preference">
                      <input
                        type="checkbox"
                        checked={invertSecond}
                        onChange={event => setInvertSecond(event.currentTarget.checked)}
                      />
                      Prefer lower second values
                    </label>
                    <label>
                      <span className="gis-line">
                        <span>First {firstWeight}%</span>
                        <span>Second {100 - firstWeight}%</span>
                      </span>
                      <input
                        type="range"
                        aria-label="First weight"
                        min="0"
                        max="100"
                        value={firstWeight}
                        onChange={event =>
                          setChoices({...choices, firstWeight: event.currentTarget.valueAsNumber})
                        }
                      />
                    </label>
                    {preview?.best && (
                      <div className="gis-score-preview" aria-live="polite">
                        <strong>
                          {preview.best.length > 0 && 'Top scores · '}
                          {preview.count.toLocaleString()} complete pairs
                        </strong>
                        {preview.best.map(({row, value}) => (
                          <div key={row}>
                            <span title={layer.labels[row]}>{layer.labels[row]}</span>
                            <span>{value.toFixed(1)}</span>
                            <span aria-hidden="true">
                              <i style={{width: value + '%'}} />
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </>
            )}
            {usesField && fieldPicker('Numeric field', 'first')}
            {usesRadius && (
              <label>
                {operation === 'grid'
                  ? 'Approx. cell size'
                  : operation === 'lag'
                    ? 'Neighborhood radius'
                    : operation === 'catchment'
                      ? 'Catchment radius'
                      : 'Distance'}{' '}
                (m)
                <input
                  type="number"
                  min="0"
                  aria-invalid={invalidDistance}
                  step="any"
                  value={distance}
                  onChange={event => setDistance(event.target.value)}
                />
              </label>
            )}
            {(proximity || operation === 'join') && (
              <label>
                {proximity
                  ? 'Target layer'
                  : input.kind === 'point'
                    ? 'Polygon layer'
                    : 'Point layer'}
                <select
                  aria-invalid={!target}
                  value={target?.id ?? ''}
                  onChange={event =>
                    setChoices({...choices, targetId: event.target.value, summary: null})
                  }
                >
                  {!target && (
                    <option value="" disabled>
                      Choose a layer
                    </option>
                  )}
                  {targets.map(item => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                      {item.id === layer.id ? ' (active)' : ''}
                      {selected.disjoint?.has(item.id) ? ' · no overlap' : ''}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {target && selected.disjoint?.has(target.id) && (
              <small className="gis-analysis-problem" role="status">
                These layers do not overlap in the current selection. Every polygon will have a
                count of zero.
              </small>
            )}
            {(operation === 'join' || operation === 'catchment') &&
              target &&
              (summaryOptions.length > 0 || missingSummary) && (
                <>
                  <label>
                    {operation === 'catchment' ? 'Target attribute' : 'Point attribute'}
                    <select
                      aria-invalid={missingSummary}
                      value={summary === null ? '' : JSON.stringify(summary)}
                      onChange={event =>
                        setChoices({
                          ...choices,
                          summary:
                            summaryOptions.find(
                              option => option.value === event.currentTarget.value
                            )?.key ?? null
                        })
                      }
                    >
                      <option value="">Count only</option>
                      {missingSummary && (
                        <option value={JSON.stringify(summary)} disabled>
                          Unavailable · {summary?.trim() ? summary : 'Unnamed field'}
                        </option>
                      )}
                      {summaryOptions.map(option => (
                        <option key={option.key} value={option.value}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  {summaryField !== undefined && (
                    <small>Includes count, valid count, sum, mean, minimum and maximum.</small>
                  )}
                </>
              )}
            {proximity && target && (
              <small>
                Great-circle distance between points or bounding-box centers.{' '}
                {target.id === layer.id
                  ? 'Searches the filtered layer and excludes each feature itself.'
                  : `Searches all ${target.count.toLocaleString()} target features.`}{' '}
                Limit of 5 million index candidates across all searches.
              </small>
            )}
          </>
        )}
      </fieldset>
      <small id={feedback} role="status" className={problem ? 'gis-analysis-problem' : undefined}>
        {problem || 'Results are added as a new layer.'}
      </small>
      {busy && proximity && (
        <div className="gis-line">
          <progress value={progress} max={rows.length} aria-label="Origins processed" />
          <button type="button" className="gis-action" onClick={() => pending.current?.abort()}>
            Cancel
          </button>
        </div>
      )}
      <button
        type="button"
        className="gis-primary"
        aria-describedby={feedback}
        disabled={busy || Boolean(problem)}
        onClick={run}
      >
        {busy ? 'Computing…' : 'Run analysis'}
      </button>
      {unavailable.length > 0 && (
        <details className="gis-analysis-unavailable">
          <summary>Unavailable operations ({unavailable.length})</summary>
          <dl>
            {unavailable.map(option => (
              <div key={option.type}>
                <dt>{option.label}</dt>
                <dd>{option.reason}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
    </div>
  );
}

export function fitFeature(layer: MapLayer, row: number) {
  return getFeatureBounds([layer.features[row]]);
}
