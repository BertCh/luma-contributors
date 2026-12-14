// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readNumericAttribute} from '../../map/features';
import {summarizeDistribution} from '../../statistics/descriptive';
import type {MapDataset} from '../session';
import type {RunRecord} from './history';
import {getReportFields, getReportSummary} from './result-data';
import {processingTools} from './tools';
import type {ToolInput} from './types';

// These tables contain test statistics or aggregate classifications. Other tables
// may contain individual observations, names or arbitrary SQL projections.
const aggregateTables = new Set([
  'global-spatial',
  'local-moran',
  'getis-ord',
  'rate-clusters',
  'correlogram',
  'regression',
  'spatial-regression',
  'poisson-regression',
  'probit-regression'
]);

export function describeFindings(dataset: MapDataset, run?: RunRecord | string) {
  // A tool ID alone carries no provenance.
  const toolId = typeof run === 'object' && run.dataset === dataset ? run.toolId : undefined;
  return formatFindings(dataset, toolId);
}

function formatFindings(dataset: MapDataset, toolId?: string) {
  const table = toolId && aggregateTables.has(toolId) ? dataset.table : undefined;
  const summary = getReportSummary(dataset)
    ?.slice(0, 16)
    .map(({label, value}) => ({
      label: label.slice(0, 120),
      value: typeof value === 'string' ? value.slice(0, 160) : value
    }));
  const tests = table?.slice(0, 16).map(row =>
    Object.fromEntries(
      Object.entries(row)
        .slice(0, 12)
        .map(([key, value]) => [
          key.slice(0, 120),
          typeof value === 'string' ? value.slice(0, 120) : value
        ])
    )
  );
  if (summary?.length || tests?.length) return {summary, tests, totalTestRows: table?.length};
  return undefined;
}

export function describeRun(record: RunRecord, input: ToolInput) {
  const tool = processingTools.find(item => item.id === record.toolId);
  // The local run and its published ID are created together. The workspace allocates a fresh
  // ID on each publication, and project restore strips in-memory run provenance and findings.
  const result =
    record.dataset ??
    (record.inputVersions && record.outputId
      ? input.layers.find(layer => layer.id === record.outputId)
      : undefined);
  return {
    toolId: record.toolId,
    method: tool?.name,
    output: tool?.output,
    engine: record.engine,
    sourceId: record.layerId,
    sourceRunId: record.sourceRunId,
    outputId: record.outputId,
    inputCount: record.inputCount,
    outputCount: record.outputCount,
    onCurrentLayer: record.layerId === input.layer.id,
    isCurrentResult: record.outputId === input.layer.id,
    settings: Object.fromEntries(
      (tool?.fields ?? [])
        .filter(field => !field.from && field.type !== 'layer' && field.type !== 'text')
        .map(field => [field.key, record.values[field.key]])
    ),
    findings: (result && formatFindings(result, record.toolId)) ?? record.retainedFindings
  };
}

export function describeValues(input: ToolInput, field = input.layer.style.field) {
  const column = input.layer.columns.find(item => item.key === field);
  // Don't silently disclose an individual value from a single-row selection.
  if (!column || input.rows.length < 5)
    throw new Error('Choose a numeric field with at least five observations.');
  const summary = summarizeDistribution(input.rows.map(row => column.values[row]));
  if (summary.count < 5) throw new Error('Fewer than five valid observations.');
  return {field: column.key, ...summary};
}

export type RowRequest = {
  fields?: string[];
  table?: boolean;
  offset?: number;
  limit?: number;
  sortBy?: string;
  descending?: boolean;
  filterField?: string;
  equals?: string;
};

function isRowScalar(value: unknown): value is string | number | boolean {
  return typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean';
}

export function readRows(input: ToolInput, request: RowRequest) {
  const {fields, table, offset = 0, limit = 5, sortBy, descending, filterField, equals} = request;
  const {layer} = input;
  const keys = table ? getReportFields(layer.table) : layer.keys;
  if (
    !Array.isArray(fields) ||
    !fields.length ||
    fields.length > 8 ||
    fields.some(key => !keys.includes(key)) ||
    (sortBy !== undefined && !keys.includes(sortBy)) ||
    (filterField !== undefined && (!keys.includes(filterField) || typeof equals !== 'string'))
  )
    throw new Error('Choose up to eight fields from the schema.');
  if (
    !Number.isSafeInteger(offset) ||
    offset < 0 ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > 10
  )
    throw new Error('Choose a nonnegative offset and 1–10 rows.');
  const value = (row: number, key: string) => {
    const record = table ? layer.table![row] : layer.features[row].properties;
    return Object.hasOwn(record, key) ? record[key] : null;
  };
  let rows = table ? layer.table!.map((_, index) => index) : [...input.rows];
  if (filterField !== undefined) {
    rows = rows.filter(row => {
      const cell = value(row, filterField);
      return isRowScalar(cell) && String(cell) === equals;
    });
  }
  if (sortBy !== undefined) {
    const direction = descending ? -1 : 1;
    rows = rows
      .map(row => ({row, measurement: readNumericAttribute(value(row, sortBy))}))
      .filter(({measurement}) => Number.isFinite(measurement))
      .sort((first, second) => (first.measurement - second.measurement) * direction)
      .map(({row}) => row);
  }
  return {
    layerId: layer.id,
    count: rows.length,
    offset,
    rows: rows.slice(offset, offset + limit).map(row =>
      Object.fromEntries(
        fields.map(key => {
          const cell = value(row, key);
          return [
            key,
            typeof cell === 'string' ? cell.slice(0, 180) : isRowScalar(cell) ? cell : null
          ];
        })
      )
    )
  };
}
