// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {MapIcon} from '../map/toolbar';
import {
  getFieldProfile,
  getProfileFields,
  type FieldProfile,
  type ProfileField
} from './profile-data';
import type {MapLayer} from './session';
import './profile.css';

export type DataProfileProps = {
  layer: MapLayer;
  rows: readonly number[];
  onFilter: (indices: readonly number[], label: string) => void;
  onStyle: (field: string) => void;
  onClose: () => void;
};

const NUMBER = new Intl.NumberFormat('en-US', {maximumSignificantDigits: 6});
const PERCENT = new Intl.NumberFormat('en-US', {style: 'percent', maximumFractionDigits: 1});
function format(value: number, date = false) {
  if (!Number.isFinite(value)) return '—';
  if (date)
    return new Date(value)
      .toISOString()
      .replace('T', ' ')
      .replace(/( 00:00:00)?\.000Z$/, '');
  const magnitude = Math.abs(value);
  return magnitude >= 1e10 || (magnitude > 0 && magnitude < 1e-5)
    ? value.toExponential(4)
    : NUMBER.format(value);
}

function difference(value: number, date = false) {
  if (!Number.isFinite(value)) return '—';
  return (value > 0 ? '+' : '') + (date ? format(value / 86400000) + ' days' : format(value));
}

function share(count: number, total: number) {
  return total ? PERCENT.format(count / total) : '—';
}

type FilterAction = Pick<DataProfileProps, 'onFilter'>;

function Distribution({
  distribution,
  date,
  onFilter
}: FilterAction & {
  distribution: NonNullable<FieldProfile['distribution']>;
  date: boolean;
}) {
  const {layer, subset, groups, outliers} = distribution;
  const [active, setActive] = React.useState<number | null>(null);
  const bins = groups.map(({count, rows, min, max, lower, upper}, index) => {
    const start = count ? min : lower;
    const end = count ? max : upper;
    const range = format(start, date) + (end === start ? '' : ' – ' + format(end, date));
    return {
      range,
      label: `${range} · ${rows.length.toLocaleString()} matches (${share(rows.length, subset.count)}) · ${count.toLocaleString()} in layer (${share(count, layer.count)})`,
      layerShare: count / layer.count,
      subsetShare: rows.length / (subset.count || 1),
      rows,
      index
    };
  });
  const peak = Math.max(...bins.flatMap(bin => [bin.layerShare, bin.subsetShare]));
  const metrics = date
    ? (['min', 'firstQuartile', 'median', 'thirdQuartile', 'max'] as const)
    : ([
        'mean',
        'median',
        'standardDeviation',
        'min',
        'firstQuartile',
        'thirdQuartile',
        'max'
      ] as const);
  const labels = {
    mean: 'Mean',
    median: 'Median',
    standardDeviation: 'Std. deviation',
    min: 'Minimum',
    max: 'Maximum',
    firstQuartile: '25th percentile',
    thirdQuartile: '75th percentile'
  };
  return (
    <>
      <div className="gp-legend">
        <strong>Share of valid values{date && ' · UTC'}</strong>
        <span>Layer</span>
        <span>Matches</span>
      </div>
      <div className="gp-bins" role="group" aria-label="Distribution bins">
        {bins.map(({index, label, range, layerShare, subsetShare, rows}) => (
          <button
            key={index}
            type="button"
            aria-disabled={!rows.length}
            aria-label={`Filter bin ${index + 1} · ${label}`}
            onMouseEnter={() => setActive(index)}
            onMouseLeave={() => setActive(null)}
            onFocus={() => setActive(index)}
            onBlur={() => setActive(null)}
            onClick={() => {
              if (rows.length) onFilter(rows, range);
            }}
          >
            <span style={{height: `${(100 * layerShare) / peak}%`, minHeight: layerShare && 1}} />
            <span style={{height: `${(100 * subsetShare) / peak}%`, minHeight: subsetShare && 1}} />
          </button>
        ))}
      </div>
      <div className="gp-axis">
        <span>{format(layer.min, date)}</span>
        {layer.min !== layer.max && <span>{format(layer.max, date)}</span>}
      </div>
      <p className="gp-help">
        {active !== null
          ? bins[active]?.label
          : 'Select a bar to filter matching features to the observed range.'}
      </p>
      <table aria-label="Distribution summary">
        <thead>
          <tr>
            <th>Statistic</th>
            <th>Layer</th>
            <th>Matches</th>
            <th>Difference</th>
          </tr>
        </thead>
        <tbody>
          {metrics.map(metric => (
            <tr key={metric}>
              <th scope="row">{labels[metric]}</th>
              <td>{format(layer[metric], date)}</td>
              <td>{format(subset[metric], date)}</td>
              <td>{difference(subset[metric] - layer[metric], date)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="gp-foot">
        <button
          className="gis-action"
          type="button"
          disabled={!outliers.length}
          onClick={() => onFilter(outliers, 'Outliers')}
        >
          Filter outliers ({outliers.length.toLocaleString()})
        </button>
        <small>Beyond 1.5 × IQR from the layer quartiles</small>
      </div>
    </>
  );
}

const PAGE_SIZE = 8;
function Categories({profile, onFilter}: FilterAction & {profile: FieldProfile}) {
  const {validMatches, validCount, categories} = profile;
  const [search, setSearch] = React.useState('');
  const [page, setPage] = React.useState(0);
  const groups = React.useMemo(() => {
    const query = search.trim().toLowerCase();
    return categories?.groups.filter(group => group.label.toLowerCase().includes(query)) ?? [];
  }, [categories, search]);
  if (!categories) return null;
  const last = Math.max(0, Math.ceil(groups.length / PAGE_SIZE) - 1);
  const current = Math.min(page, last);
  return (
    <>
      <div className="gp-values">
        <strong>
          {categories.distinct.toLocaleString()} of {categories.groups.length.toLocaleString()}{' '}
          distinct values
        </strong>
        <div className="gis-search">
          <MapIcon name="search" />
          <input
            type="search"
            aria-label="Search values"
            placeholder="Search values"
            value={search}
            onChange={event => {
              setSearch(event.target.value);
              setPage(0);
            }}
          />
        </div>
      </div>
      <div className="gp-legend">
        <strong>Share of valid values</strong>
        <span>Layer</span>
        <span>Matches</span>
      </div>
      <div className="gp-value gp-head" aria-hidden="true">
        <span>Value</span>
        <span>Layer</span>
        <span>Matches</span>
        <span>Rows</span>
      </div>
      {groups
        .slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE)
        .map(({label, matches, count}) => (
          <button
            key={label}
            type="button"
            className="gp-value"
            aria-label={`Filter value ${label} · ${count} in layer (${share(count, validCount)}) · ${matches} matches (${share(matches, validMatches)})`}
            disabled={!matches}
            onClick={() => onFilter(categories.select(label), label)}
          >
            <span title={label}>{label}</span>
            <span className="gp-track">
              <span style={{width: `${(100 * count) / validCount}%`, minWidth: 1}} />
              <span
                style={{width: `${(100 * matches) / (validMatches || 1)}%`, minWidth: matches && 1}}
              />
            </span>
            <span title={count.toLocaleString() + ' in layer'}>{share(count, validCount)}</span>
            <span>{share(matches, validMatches)}</span>
            <b>{matches.toLocaleString()}</b>
          </button>
        ))}
      {!groups.length && <p role="status">No values match this search.</p>}
      {last > 0 && (
        <div className="gp-pages">
          <button
            className="gis-action"
            type="button"
            disabled={!current}
            onClick={() => setPage(current - 1)}
          >
            Previous
          </button>
          <span role="status">
            {current + 1} / {last + 1}
          </span>
          <button
            className="gis-action"
            type="button"
            disabled={current === last}
            onClick={() => setPage(current + 1)}
          >
            Next
          </button>
        </div>
      )}
      <p className="gp-help">
        Select a value to filter to its matching rows. Quoted values are text.
      </p>
    </>
  );
}

function FieldDetail({
  layer,
  field,
  rows,
  onStyle,
  onFilter
}: Omit<DataProfileProps, 'onClose'> & {field: ProfileField}) {
  const [asCategories, setCategories] = React.useState(false);
  const profile = React.useMemo(
    () => getFieldProfile(layer, field, rows, asCategories),
    [layer, field, rows, asCategories]
  );
  const {
    distribution,
    missingRows,
    missingCount,
    invalidRows,
    invalidCount,
    validMatches,
    validCount
  } = profile;
  return (
    <section className="gp-detail" aria-label="Field details">
      <div className="gp-title">
        <h3>{field.key || '(unnamed)'}</h3>
        {field.kind === 'Number' &&
          field.key &&
          (layer.style.field === field.key ? (
            <small>Mapped field</small>
          ) : (
            <button
              className="gis-primary"
              type="button"
              aria-label={'Style by ' + field.key}
              title="Changing the mapped field clears range and legend filters"
              onClick={() => onStyle(field.key)}
            >
              <MapIcon name="style" /> Style map
            </button>
          ))}
      </div>
      <div className="gp-quality">
        <button
          type="button"
          aria-label={`Filter valid · ${validMatches} matches`}
          disabled={!validMatches || validMatches === rows.length}
          onClick={() => onFilter(profile.selectValid(), 'Valid')}
        >
          <b>{validMatches.toLocaleString()} valid</b>
          <small>{validCount.toLocaleString()} in layer</small>
        </button>
        <button
          type="button"
          aria-label={`Filter missing · ${missingRows.length} matches`}
          disabled={!missingRows.length}
          onClick={() => onFilter(missingRows, 'Missing')}
        >
          <b>{missingRows.length.toLocaleString()} missing</b>
          <small>{missingCount.toLocaleString()} in layer</small>
        </button>
        {invalidCount > 0 && (
          <button
            type="button"
            aria-label={`Filter invalid · ${invalidRows.length} matches`}
            disabled={!invalidRows.length}
            onClick={() => onFilter(invalidRows, 'Invalid')}
          >
            <b>{invalidRows.length.toLocaleString()} invalid</b>
            <small>{invalidCount.toLocaleString()} in layer</small>
          </button>
        )}
        {field.values && (
          <div className="gis-switch" role="group" aria-label="Profile view">
            <button type="button" aria-pressed={!asCategories} onClick={() => setCategories(false)}>
              Distribution
            </button>
            <button type="button" aria-pressed={asCategories} onClick={() => setCategories(true)}>
              Values
            </button>
          </div>
        )}
      </div>
      {invalidCount > 0 && (
        <small>
          Invalid entries could not be read as {field.kind === 'Date' ? 'dates' : 'numbers'}.
          Inspect them under Values.
        </small>
      )}
      {!validCount ? (
        <p role="status">This field has no recorded values.</p>
      ) : distribution ? (
        <Distribution
          distribution={distribution}
          date={field.kind === 'Date'}
          onFilter={onFilter}
        />
      ) : (
        <Categories profile={profile} onFilter={onFilter} />
      )}
    </section>
  );
}

export function DataProfile({layer, rows, onFilter, onStyle, onClose}: DataProfileProps) {
  const [search, setSearch] = React.useState('');
  const [selected, setSelected] = React.useState(layer.style.field);
  const fields = React.useMemo(() => getProfileFields(layer), [layer]);
  const results = fields.filter(field =>
    field.key.toLowerCase().includes(search.trim().toLowerCase())
  );
  const current = results.find(field => field.key === selected) ?? results[0];
  return (
    <div className="gis-profile">
      <header>
        <div>
          <h2>Data profile</h2>
          <small>{layer.name}</small>
        </div>
        <div className="gp-count" role="status">
          <strong>{rows.length.toLocaleString()}</strong> / {layer.count.toLocaleString()} matching
          features
        </div>
        <button
          className="gis-action"
          type="button"
          aria-label="Close data profile"
          onClick={onClose}
        >
          <MapIcon name="close" size={20} />
        </button>
      </header>
      <div className="gp-main">
        <div className="gp-fields">
          <div className="gis-search">
            <MapIcon name="search" />
            <input
              type="search"
              aria-label="Search fields"
              placeholder={`Search ${fields.length} fields`}
              value={search}
              onChange={event => setSearch(event.target.value)}
            />
          </div>
          <div role="group" aria-label="Fields">
            {results.map(field => (
              <button
                type="button"
                key={field.key}
                aria-label={'Profile ' + field.key}
                aria-pressed={field === current}
                onClick={() => setSelected(field.key)}
              >
                <span>{field.key || '(unnamed)'}</span>
                <small>{field.kind}</small>
              </button>
            ))}
          </div>
        </div>
        {current ? (
          <FieldDetail
            key={current.key}
            layer={layer}
            rows={rows}
            field={current}
            onFilter={(indices, label) => onFilter(indices, current.key + ' · ' + label)}
            onStyle={onStyle}
          />
        ) : (
          <p role="status">
            {fields.length ? 'No fields match this search.' : 'This layer has no attribute fields.'}
          </p>
        )}
      </div>
    </div>
  );
}
