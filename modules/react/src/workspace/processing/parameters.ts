// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ProcessingTool, ToolEngine, ToolField, ToolInput, ToolRun, ToolValues} from './types';
import type {MapLayer} from '../session';

export function withPrimaryLayer<Input extends ToolInput>(input: Input): Input {
  return input.layers.some(layer => layer.id === input.layer.id)
    ? input
    : {...input, layers: [input.layer, ...input.layers]};
}

export async function loadToolForRun(
  tool: ProcessingTool,
  input: ToolRun
): Promise<ProcessingTool> {
  const engine = input.engine ?? tool.engine;
  const implementation = tool.engines?.[engine];
  if (!implementation?.load) return tool;
  input.signal.throwIfAborted();
  const loaded = await implementation.load();
  input.signal.throwIfAborted();
  return {...tool, engines: {...tool.engines, [engine]: loaded}};
}

/** Keep the dispatcher’s validation order and preserve specific errors from engine checks. */
export function withEngineSupportMessage(
  tool: ProcessingTool,
  engine?: ToolEngine
): ProcessingTool {
  const webgpu = tool.engines?.WebGPU;
  const supports = webgpu?.supports;
  if (engine !== 'WebGPU' || !supports || !tool.engines?.CPU) return tool;
  return {
    ...tool,
    engines: {
      ...tool.engines,
      WebGPU: {
        ...webgpu,
        supports(input) {
          if (!supports(input))
            throw new RangeError(
              [
                tool.name + ' does not support these inputs on WebGPU.',
                webgpu.difference,
                'Choose the CPU engine.'
              ]
                .filter(Boolean)
                .join(' ')
            );
          return true;
        }
      }
    }
  };
}

export function isFieldActive(field: ToolField, values: ToolValues) {
  return !field.when || values[field.when.key] === field.when.value;
}

// The same row snapshot is checked across tools while browsing, including a filtered mixed layer.
const observed = new WeakMap<readonly number[], WeakMap<MapLayer, Set<string>>>();
function numericNames(input: ToolInput) {
  let byLayer = observed.get(input.rows);
  if (!byLayer) {
    byLayer = new WeakMap();
    observed.set(input.rows, byLayer);
  }
  let names = byLayer.get(input.layer);
  if (!names) {
    names = new Set(
      input.layer.columns
        .filter(column => input.rows.some(row => Number.isFinite(column.values[row])))
        .map(column => column.key)
    );
    byLayer.set(input.layer, names);
  }
  return names;
}

export function fieldOptions(
  field: ToolField,
  input: ToolInput,
  values: ToolValues
): readonly {value: string; label: string}[] {
  const {layer, layers} = input;
  if (field.type === 'select') return field.options ?? [];
  if (field.type === 'layer') {
    const candidates =
      field.allowSelf && !layers.some(item => item.id === layer.id) ? [...layers, layer] : layers;
    return candidates
      .filter(
        item =>
          (field.allowSelf || item.id !== layer.id) &&
          (!field.kinds || field.kinds.includes(item.id === layer.id ? input.kind : item.kind))
      )
      .map(item => ({
        value: item.id,
        label:
          item.name +
          ' · ' +
          (item.id === layer.id ? 'current rows' : item.count.toLocaleString() + ' rows')
      }));
  }
  const binding = field.from ? values[field.from] : layer.id;
  const source = binding === layer.id ? layer : layers.find(candidate => candidate.id === binding);
  if (!source) return [];
  let keys: readonly string[] = source.keys;
  if (field.type === 'numeric') {
    keys = source === layer ? [...numericNames(input)] : source.columns.map(item => item.key);
  } else if (field.type === 'date') {
    keys = [...new Set([...source.dates, ...source.columns].map(item => item.key))];
  }
  return keys.map(key => ({label: key, value: key}));
}

export function activeSettings(tool: ProcessingTool, values: ToolValues): ToolValues {
  return Object.fromEntries(
    tool.fields
      .filter(field => isFieldActive(field, values) && Object.hasOwn(values, field.key))
      .map(({key}) => [key, values[key]])
  );
}

export function getToolDefaults(
  tool: ProcessingTool,
  input: ToolInput,
  overrides: ToolValues = {}
): ToolValues {
  const values: ToolValues = {};
  const taken = new Set<string>();
  for (const field of tool.fields) {
    // Resolve dependent choices against the supplied layer, regardless of argument order.
    const key = (value: string) =>
      (field.type === 'layer' ? 'layer' : (field.from ?? 'input')) + ':' + value;
    if (Object.hasOwn(overrides, field.key)) {
      const value = overrides[field.key];
      values[field.key] = value;
      if (typeof value === 'string' && field.type !== 'select' && field.type !== 'text')
        taken.add(key(value));
      continue;
    }
    if (field.type === 'boolean' || field.type === 'text' || field.type === 'number') {
      values[field.key] = field.default ?? (field.type === 'boolean' ? false : '');
      continue;
    }
    const options = fieldOptions(field, input, values);
    const match =
      options.find(option => option.value === field.default) ??
      (field.optional && field.default === undefined
        ? undefined
        : options.find(
            option =>
              option.value.toLowerCase() === String(field.default ?? field.key).toLowerCase()
          ));
    const preferred =
      field.type === 'numeric' && !field.from
        ? options.find(
            option => option.value === input.layer.style.field && !taken.has(key(option.value))
          )
        : undefined;
    const candidate =
      match ??
      (field.optional
        ? undefined
        : (preferred ?? options.find(option => !taken.has(key(option.value))) ?? options[0]));
    values[field.key] = candidate?.value ?? '';
    if (candidate && field.type !== 'select') taken.add(key(candidate.value));
  }
  return values;
}

export function getInputIssue(tool: ProcessingTool, input: ToolInput): string | undefined {
  if (!input.rows.length) return 'Clear or adjust the filters to include features.';
  if (tool.kinds && !tool.kinds.includes(input.kind))
    return 'Choose a ' + tool.kinds.join(' or ') + ' layer.';
  if (input.rows.length < (tool.minimumRows ?? 1))
    return 'Include at least ' + tool.minimumRows + ' features.';
  return tool.check?.(input);
}

export function getToolIssue(
  tool: ProcessingTool,
  input: ToolInput,
  values?: ToolValues
): string | undefined {
  const reason = getInputIssue(tool, input);
  if (reason) return reason;
  const data = values ?? getToolDefaults(tool, input);
  for (const field of tool.fields) {
    if (!isFieldActive(field, data)) continue;
    const value = data[field.key];
    if ((value === undefined || value === '') && field.optional) continue;
    if (field.type === 'number') {
      if (!values) continue;
      if (typeof value !== 'number' || !Number.isFinite(value))
        return 'Enter a number for ' + field.label + '.';
      if (field.min !== undefined && value < field.min)
        return field.label + ' must be at least ' + field.min + '.';
      if (field.max !== undefined && value > field.max)
        return field.label + ' must be at most ' + field.max + '.';
      if (field.step === 1 && !Number.isInteger(value))
        return field.label + ' must be a whole number.';
    } else if (field.type === 'text') {
      if (values && (typeof value !== 'string' || !value.trim()))
        return 'Enter ' + field.label + '.';
    } else if (field.type === 'boolean') {
      if (values && typeof value !== 'boolean') return 'Choose ' + field.label + '.';
    } else {
      const options = fieldOptions(field, input, data);
      if (!options.length) {
        if (field.type === 'layer')
          return (
            'Add ' +
            (field.kinds?.length ? 'a ' + field.kinds.join(' or ') : 'another') +
            ' layer for ' +
            field.label +
            '.'
          );
        return (
          'No compatible ' +
          (field.type === 'numeric' ? 'numeric ' : '') +
          'fields for ' +
          field.label +
          '.'
        );
      }
      if (values && !options.some(item => item.value === value))
        return 'Choose a valid option for ' + field.label + '.';
    }
  }
  if (values) return tool.validate?.(input, values);
  return undefined;
}
