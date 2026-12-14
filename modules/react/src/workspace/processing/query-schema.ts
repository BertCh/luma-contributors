// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExpressionColumns, type Expression} from '@math.gl/sql/expressions';
import {parseSQLSelectStatement} from '@math.gl/sql/parser';
import {readNumericAttribute, type MapFeature} from '../../map/features';
import type {MapDataset, MapLayer} from '../session';
import {roundFloat32Threshold, thresholdForValue} from '../threshold';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';

export type QuerySource = Pick<MapLayer, 'name' | 'keys' | 'features'> &
  Partial<Pick<MapLayer, 'kind'>> &
  Pick<MapDataset, 'summary'>;
export type QueryRequest = {
  query: string;
  layer: QuerySource;
  rows: readonly number[];
  zones?: QuerySource;
};

export const QUERY_LENGTH_LIMIT = 16384;
export const QUERY_NAME_LIMIT = 80;
const QUERY_LIBRARY_LIMIT = 100;
const MAXIMUM_CELLS = 5000000;
export const MEMBERS = '__luma_members';
export const ROW = '_row';
export const FIELD_THRESHOLD = 'FIELD_THRESHOLD';
const MISSING_TEXT = /^(?:[+-]?(?:nan|inf(?:inity)?))?$/i;
const AGGREGATES = new Set([
  'COUNT',
  'SUM',
  'MIN',
  'MAX',
  'AVG',
  'EVERY',
  'BOOL_AND',
  'BOOL_OR',
  'BIT_AND',
  'BIT_OR',
  'BIT_XOR'
]);

type QueryColumnType = 'Number' | 'Boolean' | 'Text';

export function quoteField(key: string) {
  return '"' + key.replaceAll('"', '""') + '"';
}

function isMissingQueryValue(value: unknown) {
  return (
    value == null ||
    (typeof value === 'number' && !Number.isFinite(value)) ||
    (typeof value === 'string' && MISSING_TEXT.test(value.trim()))
  );
}

export function readQueryNumber(value: unknown): number | null {
  const number = readNumericAttribute(value);
  if (!Number.isFinite(number)) return null;
  // Keep strings that would become unsafe integer values in Float64 as text.
  if (typeof value === 'string' && Number.isInteger(number) && !Number.isSafeInteger(number))
    return null;
  return number;
}

function inferQueryType(
  key: string,
  features: QuerySource['features']
): QueryColumnType | undefined {
  if (/^(fips|geoid)$/i.test(key)) return 'Text';
  let type: QueryColumnType | undefined;
  for (const {properties} of features) {
    if (!Object.hasOwn(properties, key)) continue;
    const value = properties[key];
    if (isMissingQueryValue(value)) continue;
    // Imported codes with significant leading zeros remain text.
    if (typeof value === 'string' && /^[+-]?0\d/.test(value.trim())) return 'Text';
    const next =
      typeof value === 'boolean' ? 'Boolean' : readQueryNumber(value) === null ? 'Text' : 'Number';
    if (next === 'Text' || (type && next !== type)) return 'Text';
    type = next;
  }
  return type;
}

/** SQL is limited to the selected input. A projected ID cannot substitute another geometry. */
export function queryFields({keys}: QuerySource) {
  const reserved = new Set([ROW, MEMBERS, '__proto__', 'constructor', 'prototype']);
  return keys.map(key => {
    let name = key;
    while (!name || reserved.has(name) || (name !== key && keys.includes(name)))
      name = 'data_' + name;
    reserved.add(name);
    return {key, name};
  });
}

export function querySchema(layer: QuerySource, fields = queryFields(layer)) {
  return fields.map(({key, name}) => {
    const type = inferQueryType(key, layer.features);
    return {key, name, type: type ?? 'Text', numeric: type === 'Number', allMissing: !type};
  });
}

type QuerySchema = ReturnType<typeof querySchema>;
type QueryStatement = ReturnType<typeof parseSQLSelectStatement>;
type QuerySummary = NonNullable<MapDataset['summary']>;
type QueryFeature = MapFeature & {
  lumaPointJoinFields?: unknown;
  lumaPointJoinCount?: unknown;
};

export type ProjectedQueryRequest = {
  query: string;
  sourceName: string;
  tableName: string;
  sql: string;
  grouped: boolean;
  wildcard: boolean;
  rows: readonly number[];
  features: readonly MapFeature[];
  fields: QuerySchema;
  summary: QuerySummary;
  thresholds: ReadonlyMap<string, ReadonlyMap<number, Float64Array>>;
  zones?: {name: string; geometries: readonly MapFeature['geometry'][]};
};

function hasFunction(value: unknown, matches: (name: string) => boolean): boolean {
  if (!value || typeof value !== 'object') return false;
  const node = value as {type?: string; callee?: {name?: string}};
  return (
    (node.type === 'CallExpression' && matches(node.callee?.name?.toUpperCase() ?? '')) ||
    Object.values(node).some(child => hasFunction(child, matches))
  );
}

// Resolve names before pruning so reserved aliases do not change with the projection.
// Qualified references and other non-portable expressions retain the full schema.
function requiredFields(layer: QuerySource, statement: QueryStatement) {
  const fields = queryFields(layer);
  if (!statement.select) return fields;
  const names = new Set<string>();
  try {
    for (const expression of [
      ...statement.select.map(item => item.expression),
      statement.where,
      ...(statement.groupBy ?? []),
      statement.having,
      ...(statement.orderBy ?? []).map(item => item.expression)
    ]) {
      if (expression) {
        for (const name of getExpressionColumns(expression)) names.add(name.toLowerCase());
      }
    }
  } catch {
    return fields;
  }
  return fields.filter(({name}) => names.has(name.toLowerCase()));
}

function projectQuerySummary(
  layer: QuerySource,
  statement: QueryStatement,
  schema: QuerySchema,
  grouped: boolean
): QuerySummary {
  // The shared publisher reads only keys and summary. SQL then remaps aliases.
  const metadata = getPreservedFieldSummary(layer as MapLayer) ?? [];
  if (!statement.select || !metadata.length) return metadata;

  const numericFields = new Map(
    schema.filter(field => field.numeric).map(({name, key}) => [name, key])
  );
  const qualifier = statement.from.alias ?? statement.from.name;
  function sourceFieldName(expression: Expression): string | undefined {
    if (expression.type === 'Identifier') return expression.name;
    if (expression.type !== 'MemberExpression' || expression.computed) return undefined;
    const {object, property} = expression;
    return object.type === 'Identifier' &&
      object['name'] === qualifier &&
      property.type === 'Identifier' &&
      typeof property['name'] === 'string'
      ? property['name']
      : undefined;
  }
  const passThrough = statement.select.flatMap(({expression, alias}) => {
    const name = sourceFieldName(expression);
    if (name === undefined) return [];
    const key = numericFields.get(name);
    const groupKey = statement.groupBy?.some(item => sourceFieldName(item) === name);
    return key !== undefined && (!grouped || groupKey) ? [{key, output: alias ?? name}] : [];
  });
  function projectFieldNames(names: unknown) {
    if (!Array.isArray(names)) return [];
    const declared = new Set(names);
    return passThrough.filter(({key}) => declared.has(key)).map(({output}) => output);
  }

  return metadata.flatMap(entry => {
    // Keep unreadable grid entries so downstream layout validation can diagnose them.
    const fallback = entry.label === 'grid' ? [entry] : [];
    if (typeof entry.value !== 'string') return fallback;
    let value: unknown;
    try {
      value = JSON.parse(entry.value);
    } catch {
      return fallback;
    }
    if (entry.label === 'float32Fields') {
      const fields = projectFieldNames(value);
      return fields.length ? [{...entry, value: JSON.stringify(fields)}] : [];
    }
    if (!value || typeof value !== 'object' || Array.isArray(value)) return fallback;
    const {float32Bands, float32Cells, ...layout} = value as Record<string, unknown>;
    const bands = projectFieldNames(float32Bands);
    const cells =
      float32Cells && typeof float32Cells === 'object' && !Array.isArray(float32Cells)
        ? passThrough.flatMap(({key, output}) =>
            Object.hasOwn(float32Cells, key)
              ? [[output, (float32Cells as Record<string, unknown>)[key]]]
              : []
          )
        : [];
    return [
      {
        ...entry,
        value: JSON.stringify({
          ...layout,
          ...(bands.length && {float32Bands: bands}),
          ...(cells.length && {float32Cells: Object.fromEntries(cells)})
        })
      }
    ];
  });
}

function collectFieldThresholds(statement: QueryStatement) {
  const thresholds = new Map<string, Set<number>>();
  function visit(value: unknown) {
    if (!value || typeof value !== 'object') return;
    const node = value as {type?: string; callee?: {name?: string}; arguments?: Expression[]};
    if (node.type !== 'CallExpression' || node.callee?.name?.toUpperCase() !== FIELD_THRESHOLD) {
      Object.values(value).forEach(visit);
      return;
    }
    const [row, field, limit] = node.arguments ?? [];
    if (
      node.arguments?.length !== 3 ||
      row?.type !== 'Identifier' ||
      row.name !== ROW ||
      field?.type !== 'Literal' ||
      typeof field.value !== 'string' ||
      limit?.type !== 'Literal' ||
      typeof limit.value !== 'number' ||
      !Number.isFinite(limit.value)
    ) {
      throw new Error("Use FIELD_THRESHOLD(_row, 'field name', number) for field precision.");
    }
    const limits = thresholds.get(field.value) ?? new Set<number>();
    limits.add(limit.value);
    thresholds.set(field.value, limits);
  }
  visit(statement);
  return thresholds;
}

/** Validate and project before cloning. Keep original row IDs and infer types from the full layer. */
export function projectQueryRequest(
  {query, layer, rows, zones}: QueryRequest,
  inferredSchema?: QuerySchema
): ProjectedQueryRequest {
  validateQueryLength(query);
  const source = query.trim();
  if (!/^select\b/i.test(source)) throw new Error('Start with SELECT and use FROM active.');
  const statement = parseSQLSelectStatement(source);
  if (
    statement.from.name.toLowerCase() !== 'active' ||
    statement.from.inputTable ||
    statement.joins.length
  )
    throw new Error('Use one input table, FROM active. Choose a polygon layer for IN_ZONE.');
  if (
    statement.groupBy?.some(item => item.type === 'Literal') ||
    statement.orderBy?.some(item => item.expression.type === 'Literal')
  )
    throw new Error('Group and sort by field name or alias instead of column number.');
  const hasAggregate = (value: unknown) => hasFunction(value, name => AGGREGATES.has(name));
  const grouped = Boolean(
    statement.groupBy ||
      statement.select?.some(item => !item.over && hasAggregate(item.expression)) ||
      hasAggregate(statement.having) ||
      hasAggregate(statement.orderBy)
  );
  const wildcard = !statement.select;
  if (wildcard && grouped) throw new Error('Select named fields and aggregates when grouping.');
  if (
    statement.select?.some(
      item => item.alias && [MEMBERS, '__proto__', 'constructor', 'prototype'].includes(item.alias)
    )
  )
    throw new Error('Choose a different result alias. That name is reserved.');

  if (!rows.length) throw new Error('No input rows. Adjust the map filters.');
  if (rows.length * (statement.select?.length ?? 0) > MAXIMUM_CELLS)
    throw new Error('Reduce the number of selected columns or filter features.');
  const fields = requiredFields(layer, statement);
  const thresholdCalls = collectFieldThresholds(statement);
  const thresholdCount = [...thresholdCalls.values()].reduce(
    (count, limits) => count + limits.size,
    0
  );
  if (rows.length * (1 + fields.length + thresholdCount) > MAXIMUM_CELLS)
    throw new Error('Filter the input to five million cells or fewer before running a query.');
  const keys = new Set(fields.map(({key}) => key));
  const schema = inferredSchema
    ? inferredSchema.filter(({key}) => keys.has(key))
    : querySchema(layer, fields);
  const thresholds = new Map<string, Map<number, Float64Array>>();
  if (thresholdCalls.size) {
    for (const [field, limits] of thresholdCalls) {
      if (!layer.keys.includes(field)) throw new Error(`Unknown threshold field: ${field}`);
      const values = new Map<number, Float64Array>();
      for (const limit of limits) {
        values.set(
          limit,
          Float64Array.from(rows, row => {
            const properties = layer.features[row]?.properties;
            const cell = properties && Object.hasOwn(properties, field) ? properties[field] : null;
            return thresholdForValue(readQueryNumber(cell) ?? NaN, limit);
          })
        );
      }
      thresholds.set(field, values);
    }
  }
  const identity = grouped ? 'LUMA_MEMBERS(_row)' : ROW;
  return {
    query,
    sourceName: layer.name,
    tableName: statement.from.name,
    sql: wildcard
      ? source
      : source.replace(/^select\b/i, 'SELECT ' + identity + ' AS ' + MEMBERS + ','),
    grouped,
    wildcard,
    rows,
    fields: schema,
    summary: projectQuerySummary(layer, statement, schema, grouped),
    thresholds,
    features: rows.map(row => {
      const feature = layer.features[row];
      if (wildcard) return feature;
      // Explicit projections author their own attributes, ending any point-join field ownership.
      const {
        lumaPointJoinFields: _joinFields,
        lumaPointJoinCount: _joinCount,
        ...sourceFeature
      } = feature as QueryFeature;
      const properties = Object.fromEntries(
        fields.flatMap(({key}) =>
          Object.hasOwn(feature.properties, key) ? [[key, feature.properties[key]]] : []
        )
      );
      return {...sourceFeature, properties};
    }),
    ...(zones && {
      zones: {
        name: zones.name,
        geometries: hasFunction(statement, name => name === 'IN_ZONE')
          ? zones.features.map(({geometry}) => geometry)
          : []
      }
    })
  };
}

export function validateQueryLength(query: string) {
  if (query.length > QUERY_LENGTH_LIMIT) throw new Error('The query exceeds 16,384 characters.');
}

/** Recognize the single-condition SELECT generated by older versions of the filter builder. */
export function getLegacyFilterProblem(
  query: string,
  schema: readonly {name: string; type: QueryColumnType}[]
) {
  const match =
    /^SELECT\s+\*\s+FROM\s+active\s+WHERE\s+"((?:[^"]|"")*)"\s*(=|<>|>=|<=|>|<|LIKE)\s*'(?:[^']|'')*'(?:\s*;)?$/i.exec(
      query.trim()
    );
  if (!match) return;
  const name = match[1].replaceAll('""', '"');
  const field = schema.find(column => column.name === name);
  if (!field || field.type === 'Text') return;
  const syntax =
    field.type === 'Boolean' ? 'TRUE or FALSE without quotes' : 'a number without quotes';
  const comparison =
    match[2].toUpperCase() === 'LIKE' ? 'Choose a comparison such as = and use' : 'Use';
  return `${quoteField(name)} is a ${field.type} field. ${comparison} ${syntax}, or recreate the condition in Build a filter.`;
}

export type SavedQuery = {name: string; query: string};
export type SavedQueryLibrary = {entries: SavedQuery[]; needsRecovery: boolean};

function isSavedQuery(item: unknown): item is SavedQuery {
  if (!item || typeof item !== 'object') return false;
  const {name, query} = item as Partial<SavedQuery>;
  return (
    typeof name === 'string' &&
    Boolean(name.trim()) &&
    name.length <= QUERY_NAME_LIMIT &&
    typeof query === 'string' &&
    query.length <= QUERY_LENGTH_LIMIT &&
    Boolean(query.trim())
  );
}

export function recoverQueries(text: string): SavedQueryLibrary {
  try {
    const saved: unknown = JSON.parse(text);
    if (Array.isArray(saved)) {
      const entries: SavedQuery[] = [];
      for (const item of saved) {
        if (entries.length === QUERY_LIBRARY_LIMIT) break;
        if (isSavedQuery(item)) entries.push({name: item.name, query: item.query});
      }
      return {entries, needsRecovery: entries.length !== saved.length};
    }
  } catch {
    // An unreadable library remains in storage until the user chooses to replace it.
  }
  return {entries: [], needsRecovery: true};
}

export function parseQueries(text: string): SavedQuery[] {
  const {entries, needsRecovery} = recoverQueries(text);
  if (needsRecovery) throw new Error('The saved SQL library is invalid.');
  return entries;
}

export function serializeQueries(entries: readonly SavedQuery[]) {
  if (entries.length > QUERY_LIBRARY_LIMIT)
    throw new Error('Keep up to 100 queries. Remove one to make room.');
  for (const entry of entries) {
    validateQueryLength(entry.query);
    if (!isSavedQuery(entry)) throw new Error('Enter a query and a name of up to 80 characters.');
  }
  return JSON.stringify(entries);
}

export function createFilter(
  name: string,
  type: QueryColumnType | boolean,
  operator: string,
  value: string,
  source?: {layer: MapLayer; key: string}
) {
  if (!name) throw new Error('Choose a field.');
  const field = quoteField(name);
  if (operator === 'IS NULL' || operator === 'IS NOT NULL') return field + ' ' + operator;
  if (!['=', '<>', '>', '<', '>=', '<=', 'LIKE'].includes(operator))
    throw new Error('Choose a comparison.');
  if (type === true || type === 'Number') {
    const number = readQueryNumber(value);
    if (number === null)
      throw new Error('Enter a numeric value within the safe integer range for integers.');
    const literal = String(number);
    if (operator !== 'LIKE' && number !== roundFloat32Threshold(number)) {
      const key = (source?.key ?? name).replaceAll("'", "''");
      return `${field} ${operator} ${FIELD_THRESHOLD}(${ROW}, '${key}', ${literal})`;
    }
    return `${field} ${operator} ${literal}`;
  }
  if (type === 'Boolean') {
    const literal = value.trim().toUpperCase();
    if (literal !== 'TRUE' && literal !== 'FALSE') throw new Error('Enter TRUE or FALSE.');
    return field + ' ' + operator + ' ' + literal;
  }
  return field + ' ' + operator + " '" + value.replaceAll("'", "''") + "'";
}
