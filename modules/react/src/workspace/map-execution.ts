// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getInputKind} from './input-kind';
import {rememberMapRangeRows} from './gpu-filter';
import {runMapAnalysis, type MapOperation} from './operations';
import {compareWithThreshold} from './threshold';
import type {ProximityOptions} from './proximity';
import type {MapDataset, MapLayer} from './session';
import type {ToolRun, ToolValues} from './processing/types';

export type MapExecutionOptions = ProximityOptions & Pick<ToolRun, 'engine' | 'device'>;
export type MapThreshold = {
  type: 'filter';
  field: string;
  operator: 'atLeast' | 'atMost';
  value: number;
};

type Operation = MapOperation | MapThreshold;

function getSettings(operation: Operation): ToolValues | undefined {
  switch (operation.type) {
    case 'filter':
      return {field: operation.field, operator: operation.operator, value: String(operation.value)};
    case 'calculate': {
      // The map API also accepts constants and nested expressions. Only bind a pair of fields.
      const {expression, field} = operation;
      if (typeof expression !== 'object' || !('operator' in expression)) return;
      const {left, right, operator} = expression;
      if (
        typeof left !== 'object' ||
        !('field' in left) ||
        typeof right !== 'object' ||
        !('field' in right)
      )
        return;
      return {field, operator, left: left.field, right: right.field};
    }
    case 'join':
    case 'catchment':
      if (operation.field === '') return;
      return {
        target: operation.target.id,
        field: operation.field ?? '',
        ...(operation.type === 'catchment' && {meters: operation.meters})
      };
    case 'nearest':
      return {target: operation.target.id};
    case 'suitability':
      return {
        first: operation.first,
        second: operation.second,
        firstWeight: operation.firstWeight,
        invertFirst: operation.invertFirst ?? false,
        invertSecond: operation.invertSecond ?? false
      };
    case 'rank':
    case 'standardize':
      return {field: operation.field};
    case 'lag':
      return {field: operation.field, meters: operation.meters};
    case 'buffer':
    case 'grid':
      return {meters: operation.meters};
    case 'measure':
    case 'centers':
    case 'extract':
      return {};
  }
}

const NO_MATCHES = 'No matches. Adjust the threshold.';

/**
 * Prefer the registered WebGPU implementation for compatible map operations. Keep
 * the map API's wider CPU input contract for host-only expressions and geometries.
 * Specifying an engine disables fallback. The caller retains ownership of a supplied device.
 */
export async function runMapOperation(
  layer: MapLayer,
  operation: Operation,
  rows?: readonly number[],
  options: MapExecutionOptions = {}
): Promise<MapDataset> {
  const {engine, device, signal = new AbortController().signal, onProgress} = options;
  signal.throwIfAborted();
  for (const row of rows ?? []) {
    if (!Number.isInteger(row) || row < 0 || row >= layer.count)
      throw new Error('Unknown row: ' + row);
  }
  const column =
    operation.type === 'filter'
      ? layer.columns.find(item => item.key === operation.field)
      : undefined;
  if (operation.type === 'filter') {
    if (!column) throw new Error('Unknown numeric field: ' + operation.field);
    if (!['atLeast', 'atMost'].includes(operation.operator) || !Number.isFinite(operation.value))
      throw new Error('Choose a comparison and a finite threshold.');
  }

  async function runHost(reason?: string): Promise<MapDataset> {
    signal.throwIfAborted();
    if (engine === 'WebGPU')
      throw new Error(reason ?? 'This map operation does not support these inputs on WebGPU.');
    let subset = rows;
    if (operation.type === 'filter') {
      const values = column!.values;
      const operator = operation.operator === 'atLeast' ? '>=' : '<=';
      subset = (rows ?? values.map((_, row) => row)).filter(
        row =>
          Number.isFinite(values[row]) &&
          compareWithThreshold(values[row], operator, operation.value)
      );
      if (!subset.length) throw new Error(NO_MATCHES);
    }
    const result = await runMapAnalysis(
      layer,
      operation.type === 'filter' ? {type: 'extract'} : operation,
      subset,
      options
    );
    signal.throwIfAborted();
    return {...result, summary: [{label: 'Engine', value: 'CPU'}, ...(result.summary ?? [])]};
  }

  if (engine === 'CPU' || (!device && !globalThis.navigator?.gpu && !engine)) return runHost();
  // Atlas publishes grid cells in geographic order, whereas map recipes preserve
  // first encounter order. Use the alternate ordering only when explicitly selected.
  if (operation.type === 'grid' && !engine) return runHost();
  const values = getSettings(operation);
  if (!values) return runHost();
  const target = 'target' in operation ? operation.target : undefined;
  // Public callers can construct two different layers with the same ID. Atlas binds by ID.
  if (target && target !== layer && target.id === layer.id) return runHost();
  let selection = rows ? [...rows] : layer.features.map((_, row) => row);
  if (
    !engine &&
    (operation.type === 'nearest' || operation.type === 'catchment') &&
    Math.max(selection.length, target === layer ? 0 : (target?.count ?? 0)) > 100_000
  )
    return runHost();
  if (
    !engine &&
    (operation.type === 'measure' || operation.type === 'centers') &&
    selection.length > 200_000
  )
    return runHost();
  if (column) {
    // The attribute toolbox accepts integer strings outside the safe range. Map
    // columns deliberately mark them missing. Preserve that validity mask.
    selection = selection.filter(row => Number.isFinite(column.values[row]));
    if (!selection.length) throw new Error(NO_MATCHES);
    rememberMapRangeRows(selection);
  }
  const kind = getInputKind(layer, selection);
  const id = operation.type === 'join' && kind === 'point' ? 'join-areas' : operation.type;
  const {processingTools, getToolIssue, runTool} = await import('./processing/registry');
  signal.throwIfAborted();
  const tool = processingTools.find(item => item.id === id);
  if (!tool?.engines?.WebGPU) return runHost('No WebGPU implementation for ' + id + '.');
  const layers = target && target !== layer ? [layer, target] : [layer];
  const input: ToolRun = {
    ...options,
    signal,
    layer,
    rows: selection,
    layers,
    kind,
    values,
    progress:
      onProgress && (operation.type === 'nearest' || operation.type === 'catchment')
        ? fraction => onProgress(Math.floor(fraction * selection.length), selection.length)
        : undefined
  };
  // The toolbox can impose stricter prerequisites than the standalone map API,
  // e.g. it refuses overwriting prior measurement fields.
  if (!engine && getToolIssue(tool, input, values)) return runHost();
  try {
    return await runTool(tool, input);
  } catch (error) {
    signal.throwIfAborted();
    if (column && error instanceof Error && error.message === 'No features match this condition.')
      throw new Error(NO_MATCHES, {cause: error});
    throw error;
  }
}
