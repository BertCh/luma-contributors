// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFeatureBounds} from '../map/features';
import {getPointJoinLayerConflict, getResultField, type MapOperation} from './operations';
import {getProximityConflict} from './proximity';
import {getInputKind} from './input-kind';
import type {MapLayer} from './session';

/** Inspect only the active row indices. Do not build a second layer or copy its columns. */
export function getAnalysisInput(layer: MapLayer, rows: readonly number[]) {
  const fields = layer.columns.flatMap(({key, values}) => {
    let first = 0;
    let count = 0;
    let varies = false;
    for (const row of rows) {
      const value = values[row];
      if (!Number.isFinite(value)) continue;
      if (!count) first = value;
      if (value !== first) varies = true;
      count++;
    }
    return count ? [{key, count, varies}] : [];
  });
  return {kind: getInputKind(layer, rows), count: rows.length, fields, rows};
}

type AnalysisInput = ReturnType<typeof getAnalysisInput>;
export type AnalysisField = {key: string; count?: number; varies?: boolean};

/** Recipe outputs may have known names before their data or row counts are available. */
export function getFieldChoices<Field extends AnalysisField>(
  fields: Field[],
  keys: ReadonlySet<string>,
  count?: number
) {
  const lag = fields.filter(field => (field.count ?? count ?? Infinity) >= 2);
  const varying = lag.filter(field => field.varies !== false);
  const rank = fields.filter(({key}) => !keys.has(getResultField({type: 'rank', field: key})));
  const standardize = varying.filter(
    ({key}) => !keys.has(getResultField({type: 'standardize', field: key}))
  );
  return {rank, varying, standardize, lag};
}

type AnalysisOption = {
  type: MapOperation['type'];
  label: string;
  group: string;
  keywords?: string;
  reason?: string;
  fields: AnalysisInput['fields'];
  targets: MapLayer[];
  disjoint?: ReadonlySet<string>;
};

// Disjoint bounds guarantee zero counts. Touching bounds can contain boundary hits.
function getDisjointTargets(layer: MapLayer, rows: readonly number[], targets: MapLayer[]) {
  const disjoint = new Set<string>();
  if (!rows.length || !targets.length) return disjoint;
  const [west, south, east, north] =
    rows.length === layer.count
      ? layer.bounds
      : getFeatureBounds(rows.map(row => layer.features[row]));
  for (const target of targets) {
    const [left, bottom, right, top] = target.bounds;
    if (east < left || west > right || south > top || north < bottom) disjoint.add(target.id);
  }
  return disjoint;
}

/** Parameter-dependent checks (such as complete score pairs) stay with the form. */
export function getAnalysisOptions(
  layer: MapLayer,
  layers: readonly MapLayer[],
  {kind, count, fields, rows}: AnalysisInput
): AnalysisOption[] {
  const others = layers.filter(item => item.id !== layer.id);
  const nearest = count > 1 ? [layer, ...others] : others;
  const complement = kind === 'point' ? 'polygon' : kind === 'polygon' ? 'point' : undefined;
  const sourceJoinConflict =
    kind === 'polygon' ? getPointJoinLayerConflict(layer, rows) : undefined;
  let targetJoinConflict: string | undefined;
  const join = others.filter(item => {
    if (item.kind !== complement) return false;
    const conflict = kind === 'point' ? getPointJoinLayerConflict(item) : undefined;
    targetJoinConflict ??= conflict;
    return conflict === undefined;
  });
  const disjoint = getDisjointTargets(layer, rows, join);
  join.sort((first, second) => Number(disjoint.has(first.id)) - Number(disjoint.has(second.id)));
  const keys = new Set(layer.keys);
  const {rank, varying, standardize, lag} = getFieldChoices(fields, keys);
  const numericReason = fields.length ? undefined : 'Choose rows with a numeric value.';
  const outputReason = 'The output field already exists. Select the original layer.';
  const options: AnalysisOption[] = [];
  function add(
    group: string,
    type: MapOperation['type'],
    label: string,
    settings: Partial<
      Pick<AnalysisOption, 'fields' | 'targets' | 'reason' | 'keywords' | 'disjoint'>
    > = {}
  ) {
    options.push({
      group,
      type,
      label,
      fields,
      targets: [],
      ...settings,
      reason: count ? settings.reason : 'Clear or adjust your filters to include features.'
    });
  }

  const geometry = 'Geometry';
  add(geometry, 'extract', 'Extract filtered features', {keywords: 'subset selection copy'});
  add(geometry, 'buffer', 'Buffer', {keywords: 'zone distance'});
  add(geometry, 'centers', 'Bounding box centers', {keywords: 'midpoints'});
  add(
    geometry,
    'measure',
    kind === 'line'
      ? 'Measure length'
      : kind === 'polygon'
        ? 'Measure perimeter and area'
        : 'Measure geometry',
    {
      reason: kind === 'point' ? 'Choose lines or polygons.' : undefined,
      keywords: 'length perimeter area'
    }
  );

  const scores = 'Fields and scores';
  add(scores, 'calculate', 'Calculate a field', {
    reason: numericReason,
    keywords: 'formula ratio sum difference product'
  });
  add(scores, 'rank', 'Rank values', {
    fields: rank,
    reason: numericReason ?? (rank.length ? undefined : outputReason)
  });
  add(scores, 'standardize', 'Standardize (z-scores)', {
    fields: standardize,
    reason: !varying.length
      ? 'Choose a numeric field with different values.'
      : standardize.length
        ? undefined
        : outputReason
  });
  add(scores, 'suitability', 'Weighted suitability', {
    keywords: 'score criteria',
    reason: keys.has('suitabilityScore')
      ? outputReason
      : fields.length < 2 || !varying.length
        ? 'Choose two numeric fields with variation in at least one.'
        : undefined
  });

  const summaries = 'Proximity and summaries';
  add(summaries, 'nearest', 'Nearest feature', {
    keywords: 'closest distance',
    targets: nearest,
    reason:
      getProximityConflict(layer, 'nearest') ??
      (nearest.length ? undefined : 'Include two features or add another layer.')
  });
  add(summaries, 'catchment', 'Radius catchment', {
    keywords: 'nearby distance',
    targets: [layer, ...others],
    reason: getProximityConflict(layer, 'catchment')
  });
  add(summaries, 'lag', 'Spatial lag (neighbor mean)', {
    fields: lag,
    reason: lag.length ? undefined : 'Include at least two values in the same numeric field.'
  });
  add(summaries, 'grid', 'Aggregate to grid', {
    keywords: 'count cells',
    reason: kind === 'point' ? undefined : 'Choose points or create bounding box centers first.'
  });
  add(summaries, 'join', 'Summarize points in polygons', {
    keywords: 'spatial join count',
    targets: join,
    disjoint,
    reason:
      sourceJoinConflict ??
      (!complement
        ? 'Choose points or polygons.'
        : join.length
          ? undefined
          : (targetJoinConflict ?? `Add a ${complement} layer.`))
  });
  return options;
}
