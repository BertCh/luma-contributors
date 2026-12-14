// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getTimeColumn, resolveTimeRange} from './time-column';
// The style functions come from the module without a stylesheet so workers can load this file.
import {createMapStyle, getMapEncoding, validateMapStyle, type MapStyle} from '../map/style';
import {
  formatAttributeValue,
  getFeatureBounds,
  matchesAttributeQuery,
  readNumericAttribute,
  validateMapFeatures,
  type MapFeature
} from '../map/features';
import {getGeometryKind} from '../map/projection';
import {compileAttributeQuery, type AttributeQuery} from './attributes';
import type {HostSpatialWeights} from '../statistics/spatial-lag';
import {isWithinThresholdRange} from './threshold';

export type MapDataset = {
  name: string;
  source?: string;
  summary?: readonly {label: string; value: string | number}[];
  table?: readonly Record<string, string | number | null>[];
  features: readonly MapFeature[];
  style?: Partial<MapStyle>;
  spatialWeights?: HostSpatialWeights;
};
export type MapSample = {
  name: string;
  description: string;
  load: () => MapDataset | Promise<MapDataset>;
};
export type MapLayer = ReturnType<typeof createLayer> & {isSketch?: true};

const MAXIMUM_LAYER_CELLS = 8_000_000;
const MAXIMUM_DOCUMENT_CELLS = 16_000_000;
const MAXIMUM_DOCUMENT_SIZE = 64 * 1024 * 1024;

export class LayerCellBudgetError extends Error {
  constructor(name: string) {
    super(`${name}: layer exceeds the 8,000,000-cell attribute budget.`);
  }
}

export {getInputKind} from './input-kind';

export type Interval = readonly [number, number];
export type Filters = {
  range: Interval | null;
  time: Interval | null;
  /** Internally generated playback bounds identify exact observations. */
  timeExact?: boolean;
  timeField: string;
  spatial: ReadonlySet<number> | null;
  /** Snapshot of original row IDs chosen in an inspector. */
  focus?: {label: string; indices: ReadonlySet<number>} | null;
  category: number | null;
  query: string;
  attributes?: AttributeQuery | null;
};
export const DEFAULT_FILTERS: Filters = Object.freeze({
  range: null,
  time: null,
  timeField: '',
  spatial: null,
  focus: null,
  category: null,
  query: '',
  attributes: null
});

export function snapshotFilters(change: Partial<Filters>): Partial<Filters> {
  return {
    ...change,
    ...(change.range && {range: [...change.range]}),
    ...(change.time && {time: [...change.time]}),
    ...(change.time !== undefined && {timeExact: change.time ? change.timeExact : undefined}),
    ...(change.spatial && {spatial: new Set(change.spatial)}),
    ...(change.focus && {focus: {...change.focus, indices: new Set(change.focus.indices)}}),
    ...(change.attributes && {
      attributes: {
        ...change.attributes,
        rules: change.attributes.rules.map(rule =>
          rule.operator === 'between' ? {...rule, value: [...rule.value]} : {...rule}
        )
      }
    })
  };
}

function parseTimestamp(value: unknown) {
  if (typeof value !== 'string') return NaN;
  const day = /^((?:\d{4}|[+-]\d{6})-\d\d-\d\d)(?:$|T| )/.exec(value)?.[1];
  if (!day) return NaN;
  const midnight = Date.parse(day);
  if (!Number.isFinite(midnight) || !new Date(midnight).toISOString().startsWith(day + 'T'))
    return NaN;
  if (value === day) return midnight;
  const timestamp = value.replace(' ', 'T');
  return Date.parse(/(?:Z|[+-]\d\d:?\d\d)$/i.test(timestamp) ? timestamp : timestamp + 'Z');
}

function readFeatureLabel({properties, id: identifier}: MapFeature, index: number) {
  return (
    properties['name'] ??
    properties['NAME'] ??
    properties['label'] ??
    properties['id'] ??
    identifier ??
    `Feature ${index + 1}`
  );
}

function checkDocumentCells(cells: number) {
  if (cells > MAXIMUM_DOCUMENT_CELLS)
    throw new Error('Workspace document exceeds the 16,000,000-cell attribute budget.');
}

function readLayerSchema(name: string, features: readonly MapFeature[]) {
  if (!features.length) throw new Error('No features found in ' + name);
  const fields = new Set<string>();
  // Account for the row itself and a numeric and date pass over each attribute.
  const maximumFields = Math.floor((MAXIMUM_LAYER_CELLS / features.length - 1) / 2);
  const checkFields = () => {
    if (fields.size > maximumFields) throw new LayerCellBudgetError(name);
  };
  checkFields();
  for (const feature of features) {
    for (const key of Object.keys(feature.properties)) {
      fields.add(key);
      checkFields();
    }
  }
  return {keys: [...fields], cells: features.length * (1 + 2 * fields.size)};
}

export function createLayer(dataset: MapDataset, id: string) {
  return buildLayer(dataset, id, readLayerSchema(dataset.name, dataset.features).keys);
}

function buildLayer(
  {name, source, features, style, spatialWeights, summary, table}: MapDataset,
  id: string,
  keys: string[]
) {
  const columns = keys
    .filter(key => !/^(fips|geoid)$/i.test(key))
    .flatMap(key => {
      const values = features.map(feature => readNumericAttribute(feature.properties[key]));
      return values.some(Number.isFinite) ? [{key, values}] : [];
    });
  const dates = keys.flatMap(key => {
    const values = features.map(feature => parseTimestamp(feature.properties[key]));
    return values.some(Number.isFinite) ? [{key, values}] : [];
  });
  const labels = features.map((feature, index) =>
    formatAttributeValue(readFeatureLabel(feature, index))
  );
  const first = getGeometryKind(features[0]);
  const kind: ReturnType<typeof getGeometryKind> | 'mixed' = features.every(
    feature => getGeometryKind(feature) === first
  )
    ? first
    : ('mixed' as const);
  const field =
    style?.field === undefined
      ? (columns.find(column => column.key !== '')?.key ?? '')
      : (columns.find(column => column.key === style.field)?.key ?? '');
  const settings = {...createMapStyle(field), ...style, field};
  return {
    id,
    dataVersion: Object.freeze({}),
    ...(spatialWeights && {spatialWeights}),
    ...(summary && {summary}),
    ...(table && {table}),
    name,
    source,
    features,
    keys,
    columns,
    dates,
    labels,
    kind,
    count: features.length,
    style: settings,
    visible: true,
    bounds: getFeatureBounds(features),
    encoding: encode(columns, features.length, settings)
  };
}

export function encode(
  columns: readonly {key: string; values: number[]}[],
  count: number,
  style: MapStyle
) {
  const values =
    columns.find(column => column.key === style.field)?.values ?? Array<number>(count).fill(0);
  return getMapEncoding(style, values);
}

export {getTimeColumn};

type NumericRange = {
  values: readonly number[];
  bounds: Interval;
  exact?: boolean;
};

export function resolveWorkspaceTimeRange(
  layer: MapLayer,
  field: string,
  window: Interval,
  exact?: boolean
): NumericRange | undefined {
  return resolveTimeRange(layer, field, window, exact);
}

/** Resolve the active numeric column and its original user bounds. */
export function resolveNumericRange(layer: MapLayer, range: Interval): NumericRange | undefined {
  const field = layer.style.field;
  const column =
    (field ? layer.columns.find(item => item.key === field) : undefined) ?? layer.columns[0];
  if (!column || !(range[0] <= range[1])) return undefined;
  return {values: column.values, bounds: range};
}

function matchesFeatureQuery(feature: MapFeature, row: number, query: string) {
  return (
    matchesAttributeQuery(readFeatureLabel(feature, row), query) ||
    matchesAttributeQuery(feature.id, query) ||
    Object.values(feature.properties).some(value => matchesAttributeQuery(value, query))
  );
}

function matchesNumericRange(
  {bounds: [minimum, maximum], values, exact}: NumericRange,
  row: number
) {
  const value = values[row];
  return exact
    ? value >= minimum && value <= maximum
    : isWithinThresholdRange(value, minimum, maximum);
}

export function filterRows(layer: MapLayer, filters: Partial<Filters> = {}) {
  const time =
    filters.time && filters.timeField !== undefined
      ? resolveWorkspaceTimeRange(layer, filters.timeField, filters.time, filters.timeExact)
      : undefined;
  const {range, spatial, category} = filters;
  const matches = filters.attributes && compileAttributeQuery(layer, filters.attributes);
  const numericRange = range && resolveNumericRange(layer, range);
  if ((range && !numericRange) || (filters.time && !time)) return [];
  const query = filters.query?.trim().toLowerCase();
  const rows: number[] = [];
  for (let index = 0; index < layer.count; index++) {
    if (spatial && !spatial.has(index)) continue;
    if (filters.focus && !filters.focus.indices.has(index)) continue;
    if (category != null && category !== layer.encoding.categories[index]) continue;
    if (numericRange && !matchesNumericRange(numericRange, index)) continue;
    if (time && !matchesNumericRange(time, index)) continue;
    if (matches && !matches(index)) continue;
    if (query && !matchesFeatureQuery(layer.features[index], index, query)) continue;
    rows.push(index);
  }
  return rows;
}

export function saveLayers(layers: readonly MapLayer[]) {
  return stringifyWorkspaceDocument(layerDocument(layers));
}
export function layerDocument(layers: readonly MapLayer[]) {
  let cells = 0;
  for (const layer of layers) {
    cells += readLayerSchema(layer.name, layer.features).cells;
    checkDocumentCells(cells);
  }
  return {
    type: 'luma-map',
    version: 1,
    layers: layers.map(({name, source, visible, style, features, summary, table, isSketch}) => ({
      summary,
      table,
      name,
      source,
      visible,
      style,
      features,
      isSketch
    }))
  };
}
function readStyle(value: Partial<MapStyle>) {
  const defaults = createMapStyle();
  for (const key of Object.keys(defaults) as (keyof MapStyle)[]) {
    if (typeof value?.[key] !== typeof defaults[key]) throw new Error('Invalid map style.');
  }
  return validateMapStyle(value as MapStyle);
}
export function loadLayers(text: string, nextId?: () => string): MapLayer[] {
  return readLayerDocument(parseWorkspaceDocument(text), nextId);
}

export function checkWorkspaceDocumentSize(size: number) {
  if (size > MAXIMUM_DOCUMENT_SIZE)
    throw new Error('Workspace document exceeds the 64 MiB size limit.');
}

function checkWorkspaceDocumentTextSize(text: string) {
  checkWorkspaceDocumentSize(text.length);
  // A UTF-16 code unit needs at most three UTF-8 bytes. Count exactly near the limit.
  if (text.length > MAXIMUM_DOCUMENT_SIZE / 3) {
    let bytes = 0;
    for (const character of text) {
      const code = character.charCodeAt(0);
      bytes += character.length === 2 ? 4 : code < 0x80 ? 1 : code < 0x800 ? 2 : 3;
      checkWorkspaceDocumentSize(bytes);
    }
  }
}

export function parseWorkspaceDocument(text: string) {
  checkWorkspaceDocumentTextSize(text);
  return JSON.parse(text);
}

export function stringifyWorkspaceDocument(document: object) {
  const text = JSON.stringify(document);
  checkWorkspaceDocumentTextSize(text);
  return text;
}
function isReportValue(value: unknown) {
  return typeof value === 'string' || Number.isFinite(value);
}

function readReport({summary, table}: MapDataset) {
  if (
    summary !== undefined &&
    (!Array.isArray(summary) ||
      !summary.every(item => item && typeof item.label === 'string' && isReportValue(item.value)))
  )
    throw new Error('Invalid layer summary.');
  if (
    table !== undefined &&
    (!Array.isArray(table) ||
      !table.every(
        row =>
          row &&
          typeof row === 'object' &&
          !Array.isArray(row) &&
          Object.values(row).every(value => value === null || isReportValue(value))
      ))
  )
    throw new Error('Invalid analysis table.');
  return {summary, table};
}

export function readLayerDocument(
  project: ReturnType<typeof layerDocument>,
  nextId?: () => string
): MapLayer[] {
  if (
    project?.type !== 'luma-map' ||
    project.version !== 1 ||
    !Array.isArray(project.layers) ||
    !project.layers.length
  )
    throw new Error('Choose a Luma map project.');
  let cells = 0;
  let foundSketch = false;
  const prepared = project.layers.map(layer => {
    if (
      !layer ||
      typeof layer.name !== 'string' ||
      (layer.source !== undefined && typeof layer.source !== 'string') ||
      typeof layer.visible !== 'boolean' ||
      (layer.isSketch !== undefined && (layer.isSketch !== true || foundSketch))
    )
      throw new Error('Invalid layer metadata.');
    if (!Array.isArray(layer.features)) throw new Error('Expected a GeoJSON features array.');
    const features = validateMapFeatures(layer.features);
    const schema = readLayerSchema(layer.name, features);
    cells += schema.cells;
    checkDocumentCells(cells);
    foundSketch ||= layer.isSketch === true;
    return {
      dataset: {
        ...readReport(layer),
        name: layer.name,
        source: layer.source,
        style: readStyle(layer.style ?? {}),
        features
      },
      keys: schema.keys,
      visible: layer.visible,
      isSketch: layer.isSketch
    };
  });
  return prepared.map(({dataset, keys, visible, isSketch}, index) => {
    const layer = buildLayer(dataset, nextId?.() ?? String(index + 1), keys);
    if (dataset.style.field !== layer.style.field)
      throw new Error(`${layer.name}: unknown numeric style field ${dataset.style.field}.`);
    return {...layer, visible, ...(isSketch && {isSketch})};
  });
}
