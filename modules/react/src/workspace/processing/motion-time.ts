// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSum} from '../../statistics/numeric';
import {analyzePairs} from '../../statistics/relationship';
import type {MapFeature} from '../../map/features';
import type {MapDataset, MapLayer} from '../session';
import type {ProcessingTool, ToolField, ToolInput, ToolRun, ToolValues} from './types';
import {reportProgress} from './motion-progress';
import {preserveVectorSummary} from './vector-common';

const WINDOW_FIELDS = [
  'windowCount',
  'windowValid',
  'windowSum',
  'windowMean',
  'differenceFromMean'
];

export const timeFields: ToolField[] = [
  {
    key: 'time',
    label: 'Observation time',
    type: 'date',
    default: 'Time',
    hint: 'ISO dates use UTC unless an offset is supplied. Each row represents one observation.'
  },
  {
    key: 'unit',
    label: 'Numeric time units',
    type: 'select',
    default: 'auto',
    options: [
      {label: 'Automatic (Unix seconds for numeric times)', value: 'auto'},
      {label: 'Unix seconds', value: 'seconds'},
      {label: 'Unix milliseconds', value: 'milliseconds'}
    ],
    hint: 'Date columns always use milliseconds.'
  }
];

/** Resolve the selected representation and preserve the column's native units. */
export function resolveTimeColumn(layer: MapLayer, rows: readonly number[], field: string) {
  const date = layer.dates.find(column => column.key === field);
  const numeric = layer.columns.find(column => column.key === field);
  if (date && numeric) {
    let dateRows = 0;
    let numericRows = 0;
    for (const row of rows) {
      if (Number.isFinite(date.values[row])) dateRows++;
      else if (Number.isFinite(numeric.values[row])) numericRows++;
    }
    if (dateRows && numericRows)
      throw new Error(
        'The selected timestamp field mixes dates (' +
          dateRows +
          ' rows) and numeric times (' +
          numericRows +
          ' rows). Filter to one representation.'
      );
    if (numericRows) return {column: numeric, representation: 'numeric'} as const;
  }
  if (date) return {column: date, representation: 'date'} as const;
  if (numeric) return {column: numeric, representation: 'numeric'} as const;
  return undefined;
}

export function readTime({layer, rows, values}: Pick<ToolRun, 'layer' | 'rows' | 'values'>) {
  const selected = resolveTimeColumn(layer, rows, String(values['time']));
  if (!selected) throw new Error('Choose a timestamp field with ISO dates or Unix times.');
  const {column, representation} = selected;
  const scale = representation === 'date' || values['unit'] === 'milliseconds' ? 1 : 1000;
  return (row: number) => {
    const milliseconds = column.values[row] * scale;
    if (!Number.isFinite(milliseconds) || Math.abs(milliseconds) > 8.64e15)
      throw new Error(
        'Invalid timestamp at row ' +
          (row + 1) +
          '. Check the units and filter out incomplete rows.'
      );
    return Math.round(milliseconds);
  };
}

export function readDurationMilliseconds(minutes: unknown) {
  return Math.round(Number(minutes) * 60000);
}

export function readGroup(identifier: unknown, row: number): string | number {
  if (typeof identifier === 'string' && identifier.trim()) return identifier;
  if (typeof identifier === 'number' && Number.isFinite(identifier)) return identifier;
  throw new Error('Missing group ID at row ' + (row + 1) + '. Filter out incomplete rows.');
}

type TimedValue = {time: number; value: number; index: number; feature: MapFeature};

async function collectSeries(input: ToolRun) {
  const {layer, values, rows} = input;
  const time = readTime(input);
  const field = layer.columns.find(column => column.key === values['measurement']);
  if (!field) throw new Error('Choose a measurement field.');
  const groups = new Map<string | number, TimedValue[]>();
  for (const [index, row] of rows.entries()) {
    if (!(index % 8192))
      await reportProgress(input, (0.3 * index) / rows.length, 'Grouping time series');
    const feature = layer.features[row];
    const key = values['group']
      ? readGroup(feature.properties[String(values['group'])], row)
      : 'All';
    const series = groups.get(key) ?? [];
    series.push({feature, index, time: time(row), value: field.values[row]});
    groups.set(key, series);
  }
  for (const series of groups.values()) series.sort((first, second) => first.time - second.time);
  return groups;
}

function addWindow(series: TimedValue[], features: MapFeature[], milliseconds: number) {
  let start = 0;
  let end = 0;
  let count = 0;
  const sum = createSum();
  // The interval is closed at both ends. Tied timestamps share one result in any input order.
  for (const observation of series) {
    while (start < end && observation.time - series[start].time > milliseconds) {
      const value = series[start++].value;
      if (Number.isFinite(value)) {
        sum.add(-value);
        count--;
      }
    }
    while (end < series.length && series[end].time <= observation.time) {
      const value = series[end++].value;
      if (Number.isFinite(value)) {
        sum.add(value);
        count++;
      }
    }
    if (!Number.isFinite(sum.value())) throw new Error('Window sum exceeds numeric range.');
    const mean = count ? sum.value() / count : null;
    const difference = mean !== null ? observation.value - mean : NaN;
    features[observation.index] = {
      ...observation.feature,
      properties: {
        ...observation.feature.properties,
        windowCount: end - start,
        windowValid: count,
        windowSum: count ? sum.value() : null,
        windowMean: mean,
        differenceFromMean: Number.isFinite(difference) ? difference : null
      }
    };
  }
}

async function analyzeTime(input: ToolRun, trend: boolean): Promise<MapDataset> {
  const groups = await collectSeries(input);
  const features: MapFeature[] = [];
  const minutes = Number(input.values['minutes']);
  const windowMilliseconds = readDurationMilliseconds(minutes);
  const source =
    input.layer.name + ' · ' + input.values['measurement'] + ' by ' + input.values['time'];
  let processed = 0;
  let checkpoint = 0;
  let fitted = 0;
  for (const [key, series] of groups) {
    if (processed >= checkpoint) {
      await reportProgress(
        input,
        0.35 + (0.6 * processed) / input.rows.length,
        trend ? 'Fitting time series' : 'Calculating rolling means'
      );
      checkpoint = processed + 8192;
    }
    processed += series.length;
    if (!trend) {
      addWindow(series, features, windowMilliseconds);
      continue;
    }
    const first = series[0];
    const last = series[series.length - 1];
    const {summary} = analyzePairs(
      series.map(item => (item.time - first.time) / 86400000),
      series.map(item => item.value),
      false
    );
    const slope = Number.isFinite(summary.slope) ? summary.slope : null;
    if (slope !== null) fitted++;
    features.push({
      type: 'Feature',
      geometry: last.feature.geometry,
      properties: {
        name: String(key),
        series: key,
        observations: series.length,
        valid: summary.count,
        start: new Date(first.time).toISOString(),
        end: new Date(last.time).toISOString(),
        changePerDay: slope,
        rSquared: Number.isFinite(summary.rSquared) ? summary.rSquared : null
      }
    });
  }
  if (trend && !fitted)
    throw new Error('No series has two different observation times with valid measurements.');
  if (!trend && !features.some(feature => feature.properties['windowMean'] !== null))
    throw new Error('No valid measurements in these windows.');
  const dataset: MapDataset = {
    name: (trend ? 'Time trends · ' : 'Rolling means · ') + input.layer.name,
    source:
      source +
      (trend
        ? ' · least squares by ' + input.values['group']
        : ' · trailing ' + minutes + ' minutes'),
    summary: [
      {label: 'Series', value: groups.size},
      {label: 'Observations', value: input.rows.length},
      ...(trend ? [{label: 'Fitted', value: fitted}] : [])
    ],
    style: trend
      ? {field: 'changePerDay', palette: 'Diverging', method: 'symmetric'}
      : {field: 'windowMean', palette: 'Ocean'},
    features
  };
  return trend ? dataset : preserveVectorSummary(input.layer, dataset, WINDOW_FIELDS);
}

const measurement: ToolField = {key: 'measurement', type: 'numeric', label: 'Measurement'};
const group: ToolField = {
  key: 'group',
  type: 'field',
  label: 'Series identifier',
  default: 'Track'
};
const timeSettings = {
  group: 'Temporal',
  engine: 'CPU',
  minimumRows: 2,
  check: ({rows}: ToolInput) =>
    rows.length > 250000 ? 'Filter to at most 250,000 observations.' : undefined,
  validate: (_: ToolInput, values: ToolValues) => {
    const selected = [values['time'], values['measurement'], values['group']].filter(Boolean);
    return new Set(selected).size !== selected.length
      ? 'Choose distinct fields for time, measurement and series.'
      : undefined;
  }
} as const;

export const temporalTools: ProcessingTool[] = [
  {
    ...timeSettings,
    id: 'rolling-window',
    name: 'Rolling time window',
    question: 'How does each measurement compare with its recent average?',
    description:
      'Compute trailing windows within each series, including both endpoints and all tied times. Missing values count as observations but do not affect the mean.',
    output: 'Original features with counts, sums, means and deviations',
    contributors: ['GPUTemporalReduction', 'GPUTimeWindowFilter'],
    fields: [
      ...timeFields,
      measurement,
      {...group, optional: true},
      {
        key: 'minutes',
        type: 'number',
        label: 'Window length (minutes)',
        default: 60,
        min: 0.01,
        step: 0.01
      }
    ],
    run: input => analyzeTime(input, false)
  },
  {
    ...timeSettings,
    id: 'series-trend',
    name: 'Trend by series',
    question: 'Which sensors show increasing or decreasing values?',
    description:
      'Fit each series against elapsed days with equal weight per finite observation. Uses the last location per series. Slopes need at least two distinct times. No seasonal adjustment or significance test.',
    output: 'One feature per series with daily slope, R², valid count and observation dates',
    fields: [...timeFields, measurement, group],
    run: input => analyzeTime(input, true)
  }
];
