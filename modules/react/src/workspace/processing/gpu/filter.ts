// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {formatAttributeValue, readNumericAttribute} from '../../../map/features';
import {createMapRangeSession, type MapRangeSettings} from '../../gpu-filter';
import type {ToolImplementation, ToolRun} from '../types';
import {publishExtract} from './extract';
import {checkRowCapacity, getFeature, requireRowDevice, supportsRowCount} from './gv-7-graph';

const contributors = ['GPUCrossfilterSelection', 'GPUMask', 'GPUCompaction'] as const;
const numericOperators = new Set(['above', 'atLeast', 'below', 'atMost']);
const textOperators = new Set(['equals', 'notEqual']);
const presenceOperators = new Set(['missing', 'present']);

type PackedFilter = {
  column: Float64Array;
  identifiers: Uint32Array | readonly number[];
  range: MapRangeSettings;
};

function isMissing(value: unknown) {
  return (
    value == null ||
    (typeof value === 'string' && !value.trim()) ||
    (typeof value === 'number' && !Number.isFinite(value))
  );
}

function formatFilterText(value: unknown) {
  if (isMissing(value)) return undefined;
  try {
    return (typeof value === 'object' ? formatAttributeValue(value) : String(value)).toLowerCase();
  } catch {
    return undefined;
  }
}

export function packFilter(
  {layer, rows, values}: Pick<ToolRun, 'layer' | 'rows' | 'values'>,
  {reuseRowIds = false} = {}
): PackedFilter {
  const field = String(values['field']);
  const operator = String(values['operator']);
  const term = String(values['value'] ?? '');
  if (!layer.keys.includes(field)) throw new Error(`Unknown attribute: ${field}`);
  const packedIds = reuseRowIds ? undefined : new Uint32Array(rows.length);
  const identifiers = packedIds ?? rows;
  const readFeature = packedIds
    ? (row: number, position: number) => {
        if (!Number.isInteger(row) || row < 0 || row > 0xffffffff)
          throw new Error('Filter row IDs must be unsigned 32-bit integers.');
        packedIds[position] = row;
        return getFeature(layer, row);
      }
    : (row: number) => getFeature(layer, row);
  const readColumn = (convert: (value: unknown) => number) =>
    Float64Array.from(rows, (row, position) => {
      const {properties} = readFeature(row, position);
      return convert(Object.hasOwn(properties, field) ? properties[field] : undefined);
    });
  if (numericOperators.has(operator)) {
    const value = Number(term);
    if (!term.trim() || !Number.isFinite(value))
      throw new Error('Enter a finite numeric threshold.');
    const makeRange = (threshold: number): MapRangeSettings =>
      operator === 'above' || operator === 'atLeast'
        ? {minimum: threshold, excludeMinimum: operator === 'above'}
        : {maximum: threshold, excludeMaximum: operator === 'below'};
    return {column: readColumn(readNumericAttribute), identifiers, range: makeRange(value)};
  }
  if (presenceOperators.has(operator)) {
    const code = operator === 'missing' ? 0 : 1;
    return {
      column: readColumn(value => (isMissing(value) ? 0 : 1)),
      identifiers,
      range: {minimum: code, maximum: code}
    };
  }
  if (textOperators.has(operator)) {
    if (!term.trim()) throw new Error('Enter a comparison value.');
    // Use an exact categorical dictionary with the query term at index zero.
    const dictionary = new Map([[term.toLowerCase(), 0]]);
    const column = readColumn(value => {
      const label = formatFilterText(value);
      if (label === undefined) return NaN;
      const code = dictionary.get(label);
      if (code !== undefined) return code;
      const next = dictionary.size;
      dictionary.set(label, next);
      return next;
    });
    const range: MapRangeSettings =
      operator === 'equals' ? {minimum: 0, maximum: 0} : {minimum: 0, excludeMinimum: true};
    return {column, identifiers, range};
  }
  if (operator === 'contains' || operator === 'startsWith')
    throw new Error('Choose the CPU engine for Contains or Starts with.');
  throw new Error('Choose a comparison.');
}

async function readSelection(
  {signal, progress}: ToolRun,
  device: NonNullable<ToolRun['device']>,
  column: Float64Array,
  rows: PackedFilter['identifiers'],
  range: MapRangeSettings,
  submitted: number
) {
  signal.throwIfAborted();
  const session = await createMapRangeSession(device, {values: column, rows}, signal);
  try {
    progress?.(submitted, 'Running WebGPU attribute filter');
    signal.throwIfAborted();
    const result = session.run(range);
    progress?.(submitted + 0.1, 'Reading matching rows');
    return await result.readRows(signal);
  } finally {
    session.destroy();
  }
}

const filter: ToolImplementation = {
  contributors,
  difference:
    'Choose CPU for Contains and Starts with. Numeric values retain full double precision, with float32-rounded threshold values treated as equal in both engines.',
  supports: ({rows, values}) => {
    const operator = String(values['operator']);
    return (
      supportsRowCount(rows.length) &&
      (numericOperators.has(operator) ||
        presenceOperators.has(operator) ||
        textOperators.has(operator))
    );
  },
  async run(input) {
    const {layer, rows, signal, progress} = input;
    const device = requireRowDevice(input);
    if (!rows.length) throw new Error('No features match this condition.');
    checkRowCapacity(device, 'Filter by attribute', rows.length, rows.length * 4, rows.length * 96);
    progress?.(0.2, 'Preparing WebGPU attribute filter');
    signal.throwIfAborted();
    // Range setup validates untrusted IDs. Keep the original array so it can recognize certified IDs.
    const packed = packFilter(input, {reuseRowIds: true});
    const selected = await readSelection(
      input,
      device,
      packed.column,
      packed.identifiers,
      packed.range,
      0.6
    );
    if (!selected.length) throw new Error('No features match this condition.');
    const dataset = publishExtract(layer, selected, contributors, input.outputLimits);
    signal.throwIfAborted();
    progress?.(1, 'WebGPU attribute filter complete');
    return dataset;
  }
};

export default filter;
