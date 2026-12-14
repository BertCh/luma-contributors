// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describeFindings, describeRun, describeValues, readRows, type RowRequest} from './findings';
import type {RunRecord} from './history';
import {activeSettings, fieldOptions, isFieldActive} from './parameters';
import {getToolDefaults, getToolIssue, processingTools} from './registry';
import type {ToolEngine, ToolInput, ToolValues} from './types';

export type DataRequest = RowRequest & {runId?: string; field?: string};

/** Both transports use the same consent check before reading attribute values. */
export function readAssistantData(
  name: 'read_analysis_findings' | 'read_analysis_rows' | 'summarize_analysis_field',
  source: ToolInput,
  args: DataRequest,
  history: readonly RunRecord[],
  allowRows: boolean
) {
  // A layer can contain duplicated or filtered rows. Persisted report metadata also
  // cannot establish who produced its contents. Row counts and tool IDs prove neither.
  if (!allowRows) return {error: 'Row access is off. Enable Allow row reads in chat.'};
  const {layer, rows} = source;
  const selection = {layerId: layer.id, rowCount: rows.length, totalRows: layer.count};
  if (name === 'read_analysis_rows') return readRows(source, args);
  if (name === 'summarize_analysis_field')
    return {...selection, distribution: describeValues(source, args.field)};
  const record = history.find(item =>
    args.runId ? item.id === args.runId : item.outputId === layer.id
  );
  if (record) return {...describeRun(record, source), engine: record.engine};
  if (args.runId) return {error: 'Unknown run ID.'};
  return {...selection, findings: describeFindings(layer), hasTable: Boolean(layer.table?.length)};
}

// Keep this projection explicit. Layers also contain geometry, attributes, reports and file paths.
export function describeInput(input: ToolInput) {
  return {
    kind: input.kind,
    rowCount: input.rows.length,
    fields: input.layer.keys,
    numericFields: fieldOptions({key: '', label: '', type: 'numeric'}, input, {}).map(
      option => option.value
    ),
    dateFields: input.layer.dates.map(column => column.key)
  };
}

function resolveSettings(input: ToolInput, toolId: unknown, overrides: unknown = {}) {
  const tool = processingTools.find(item => item.id === toolId);
  if (!tool) throw new Error('Choose a tool from the Toolbox list.');
  if (!overrides || typeof overrides !== 'object' || Array.isArray(overrides))
    throw new Error('Provide settings as an object.');
  const supplied: ToolValues = {};
  for (const [key, value] of Object.entries(overrides)) {
    const field = tool.fields.find(item => item.key === key);
    if (!field) throw new Error('Unknown setting for ' + tool.name + '.');
    if (typeof value !== 'string' && typeof value !== 'boolean' && !Number.isFinite(value))
      throw new Error('Invalid value for ' + field.label + '.');
    supplied[key] = value;
  }
  return {tool, supplied, values: getToolDefaults(tool, input, supplied)};
}

export function prepareTool(input: ToolInput, toolId: unknown, overrides: unknown = {}) {
  const {tool, supplied, values} = resolveSettings(input, toolId, overrides);
  for (const field of tool.fields) {
    if (Object.hasOwn(supplied, field.key) && !isFieldActive(field, values))
      throw new Error(field.label + ' is inactive with these settings.');
  }
  const issue = getToolIssue(tool, input, values);
  if (issue) throw new Error(issue);
  return {tool, values};
}

export function describeTool(input: ToolInput, toolId: unknown, overrides?: unknown) {
  const {tool, values} = resolveSettings(input, toolId, overrides);
  const engines = (['WebGPU', 'CPU'] as const).filter(
    engine => engine === tool.engine || tool.engines?.[engine]
  );
  const engineDifferences: Partial<Record<ToolEngine, string>> = {};
  for (const engine of engines) {
    const difference = tool.engines?.[engine]?.difference;
    if (difference) engineDifferences[engine] = difference;
  }
  return {
    id: tool.id,
    description: tool.description,
    output: tool.output,
    // The preferred engine and every engine a run may request explicitly.
    engine: tool.engine,
    engines,
    engineDifferences,
    issue: getToolIssue(tool, input, values),
    defaults: activeSettings(tool, values),
    fields: tool.fields.map(field => ({
      ...field,
      active: isFieldActive(field, values),
      options: ['text', 'number', 'boolean'].includes(field.type)
        ? undefined
        : fieldOptions(field, input, values)
    }))
  };
}
