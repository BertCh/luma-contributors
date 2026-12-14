// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {formatRelationshipValue} from '../../charts/relationship';
import type {MapFeature} from '../../map/features';
import {getMapEncoding, type MapStyle} from '../../map/style';
import {summarizeDistribution} from '../../statistics/descriptive';
import type {MapDataset, MapLayer} from '../session';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';

const reportFields = new WeakMap<NonNullable<MapDataset['table']>, readonly string[]>();
const RESERVED_SUMMARY_LABELS = new Set(['grid', 'float32Fields', 'float32Rows']);

/** Grid layout and field precision travel with the dataset for analysis and replay. */
export function getReportSummary(dataset: MapDataset) {
  return dataset.summary?.filter(({label}) => !RESERVED_SUMMARY_LABELS.has(label));
}

/** Keep field order by first appearance, including fields absent from the first row. */
export function getReportFields(table: MapDataset['table']): readonly string[] {
  if (!table) return [];
  const cached = reportFields.get(table);
  if (cached) return cached;
  const keys = new Set<string>();
  for (const row of table) {
    for (const key of Object.keys(row)) keys.add(key);
  }
  const fields = [...keys];
  reportFields.set(table, fields);
  return fields;
}

/** Fail closed for moved, duplicate or missing features. Never assume input order survived a run. */
export function matchResultGeometry(current: MapLayer, baseline: MapLayer): number[] | undefined {
  if (current.count !== baseline.count) return undefined;
  const key = ({geometry, id}: MapFeature) => {
    if (
      typeof id === 'number' &&
      (!Number.isFinite(id) || (Number.isInteger(id) && !Number.isSafeInteger(id)))
    )
      return undefined;
    return JSON.stringify([id, geometry.type, geometry.coordinates]);
  };
  const index = new Map<string, number>();
  for (let row = 0; row < baseline.count; row++) {
    const identity = key(baseline.features[row]);
    if (identity === undefined || index.has(identity)) return undefined;
    index.set(identity, row);
  }
  const matches: number[] = [];
  for (const feature of current.features) {
    const identity = key(feature);
    if (identity === undefined) return undefined;
    const row = index.get(identity);
    if (row === undefined) return undefined;
    matches.push(row);
    index.delete(identity);
  }
  return matches;
}

export function compareResultField(
  current: readonly number[],
  baseline: readonly number[],
  matches?: readonly number[]
) {
  const before = matches?.map(row => baseline[row]);
  const difference = before?.map((value, row) => {
    const change = current[row] - value;
    return Number.isFinite(change) ? change : NaN;
  });
  return {
    before,
    current: summarizeDistribution(current),
    baseline: summarizeDistribution(baseline),
    difference,
    change: difference && summarizeDistribution(difference)
  };
}

/** A swipe has one set of class breaks. The two sides may have different missing values. */
export function getSwipeEncoding(
  style: MapStyle,
  current: readonly number[],
  before: readonly number[]
) {
  const combined = getMapEncoding(style, [...before, ...current]);
  const baselineCounts = combined.classes.map(() => 0);
  for (let row = 0; row < before.length; row++) baselineCounts[combined.categories[row]]++;
  return {
    ...combined,
    baselineCounts,
    classes: combined.classes.map((item, index) => ({
      ...item,
      count: item.count - baselineCounts[index]
    })),
    categories: combined.categories.slice(before.length),
    fills: combined.fills.slice(0, before.length),
    comparison: combined.fills.slice(before.length)
  };
}

export function createChangeLayer(
  layer: MapLayer,
  baseline: MapLayer,
  field: string,
  difference: readonly number[]
): MapDataset {
  let key = 'Δ ' + field;
  while (layer.keys.includes(key)) key = 'Δ ' + key;
  return {
    name: 'Change in ' + field,
    source: layer.name + ' minus ' + baseline.name + ' · matched by exact geometry and feature ID',
    summary: getPreservedFieldSummary(layer),
    style: {...layer.style, field: key, method: 'symmetric', palette: 'Diverging', reversed: false},
    features: layer.features.map((feature, row) => ({
      ...feature,
      properties: {
        ...feature.properties,
        [key]: Number.isFinite(difference[row]) ? difference[row] : null
      }
    }))
  };
}

export function formatValue(value: number) {
  return Number.isFinite(value) ? formatRelationshipValue(value, 6) : '—';
}
