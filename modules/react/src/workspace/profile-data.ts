// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDistributionBins} from '../charts/distribution';
import {summarizeBoxPlot} from '../statistics/descriptive';
import {compileAttributeQuery} from './attributes';
import type {MapLayer} from './session';

export function getProfileFields(layer: MapLayer) {
  const numbers = new Map(layer.columns.map(column => [column.key, column.values]));
  const dates = new Map(layer.dates.map(column => [column.key, column.values]));
  return layer.keys.map(key => ({
    key,
    kind: numbers.has(key) ? 'Number' : dates.has(key) ? 'Date' : 'Category',
    values: numbers.get(key) ?? dates.get(key)
  }));
}

export type ProfileField = ReturnType<typeof getProfileFields>[number];

function profileValues(
  layer: MapLayer,
  key: string,
  rows: readonly number[],
  missing: (row: number) => boolean
) {
  // Keep the serialized scalar type. A text identifier such as "01" must not
  // merge with "1" or 1 when a numeric column is inspected as categories.
  const read = (row: number) => JSON.stringify(layer.features[row].properties[key]);
  const groups = new Map<string, {label: string; count: number; matches: number}>();
  for (let row = 0; row < layer.count; row++) {
    if (missing(row)) continue;
    const label = read(row);
    const group = groups.get(label);
    if (group) group.count++;
    else groups.set(label, {label, count: 1, matches: 0});
  }
  let distinct = 0;
  for (const row of rows) {
    if (missing(row)) continue;
    const group = groups.get(read(row))!;
    if (group.matches === 0) distinct++;
    group.matches++;
  }
  return {
    distinct,
    groups: [...groups.values()].sort(
      (first, second) => second.matches - first.matches || second.count - first.count
    ),
    select: (label: string) => rows.filter(row => !missing(row) && read(row) === label)
  };
}

function profileDistribution(values: number[], rows: readonly number[]) {
  const layer = summarizeBoxPlot(values);
  const subset =
    rows.length === values.length ? layer : summarizeBoxPlot(rows.map(row => values[row]));
  const bins = getDistributionBins(values, Math.min(14, Math.ceil(Math.sqrt(layer.count))));
  // Observed bounds are inclusive and non-overlapping, even at repeated breakpoints.
  // The subset never gets independent bin edges or independently fitted fences.
  const groups = bins.map(bin => ({
    ...bin,
    rows: rows.filter(row => values[row] >= bin.min && values[row] <= bin.max)
  }));
  const outliers = rows.filter(
    row => values[row] < layer.lowerWhisker || values[row] > layer.upperWhisker
  );
  return {layer, subset, groups, outliers};
}

export function getFieldProfile(
  layer: MapLayer,
  field: ProfileField,
  rows: readonly number[],
  asCategories = false
) {
  const missing = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: field.key, operator: 'missing'}]
  });
  const missingRows = rows.filter(missing);
  let missingCount = 0;
  for (let row = 0; row < layer.count; row++) {
    if (missing(row)) missingCount++;
  }
  const values = asCategories ? undefined : field.values;
  const distribution = values ? profileDistribution(values, rows) : undefined;
  const validCount = distribution?.layer.count ?? layer.count - missingCount;
  const validMatches = distribution?.subset.count ?? rows.length - missingRows.length;
  return {
    missingRows,
    missingCount,
    invalidCount: layer.count - missingCount - validCount,
    invalidRows: values ? rows.filter(row => !missing(row) && !Number.isFinite(values[row])) : [],
    validCount,
    validMatches,
    selectValid: () => rows.filter(row => (values ? Number.isFinite(values[row]) : !missing(row))),
    distribution,
    categories: values ? undefined : profileValues(layer, field.key, rows, missing)
  };
}

export type FieldProfile = ReturnType<typeof getFieldProfile>;
