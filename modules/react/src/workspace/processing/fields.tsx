// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {fieldOptions, isFieldActive} from './parameters';
import type {ProcessingTool, ToolEngine, ToolField, ToolInput, ToolValues} from './types';
import './fields.css';

export function ToolEngineField({
  tool,
  engine,
  onChange
}: {
  tool: ProcessingTool;
  engine?: ToolEngine;
  onChange: (engine?: ToolEngine) => void;
}) {
  const difference = tool.engines?.[engine ?? tool.engine]?.difference;
  if (!tool.engines?.WebGPU || !tool.engines.CPU)
    return difference ? <small>{difference}</small> : null;
  return (
    <label>
      Engine{' '}
      <select
        aria-label="Engine"
        value={engine ?? ''}
        onChange={event =>
          onChange(
            event.target.value === '' ? undefined : event.target.value === 'CPU' ? 'CPU' : 'WebGPU'
          )
        }
      >
        <option value="">Automatic · prefer WebGPU</option>
        <option value="WebGPU">WebGPU</option>
        <option value="CPU">CPU</option>
      </select>
      {difference && <small>{difference}</small>}
    </label>
  );
}

export function ToolFields({
  tool,
  input,
  values,
  onChange
}: {
  tool: ProcessingTool;
  input: ToolInput;
  values: ToolValues;
  onChange: (values: ToolValues) => void;
}): React.ReactElement {
  function change(field: ToolField, value: ToolValues[string]) {
    const next = {...values, [field.key]: value};
    if (field.type === 'layer') {
      for (const dependent of tool.fields.filter(item => item.from === field.key)) {
        const choices = fieldOptions(dependent, input, next);
        if (!choices.some(choice => choice.value === next[dependent.key]))
          next[dependent.key] = dependent.optional ? '' : (choices[0]?.value ?? '');
      }
    }
    onChange(next);
  }
  return (
    <div className="lab-fields">
      {tool.fields
        .filter(item => isFieldActive(item, values))
        .map(field => {
          const value = values[field.key];
          const control = {'aria-label': field.label};
          const options =
            field.type === 'number' || field.type === 'text' || field.type === 'boolean'
              ? []
              : fieldOptions(field, input, values);
          const missing =
            value !== undefined && value !== '' && !options.some(item => item.value === value);
          return (
            <label key={field.key} className={'lab-parameter lab-' + field.type}>
              <span>
                {field.label}
                {field.optional && <small>Optional</small>}
              </span>
              {field.type === 'boolean' ? (
                <input
                  {...control}
                  type="checkbox"
                  checked={value === true}
                  onChange={event => change(field, event.target.checked)}
                />
              ) : field.type === 'number' ? (
                <input
                  {...control}
                  type="number"
                  min={field.min}
                  max={field.max}
                  step={field.step ?? 'any'}
                  value={String(value ?? '')}
                  onChange={event =>
                    change(field, event.target.value === '' ? '' : event.target.valueAsNumber)
                  }
                />
              ) : field.type === 'text' ? (
                <input
                  {...control}
                  value={String(value ?? '')}
                  onChange={event => change(field, event.target.value)}
                />
              ) : (
                <select
                  {...control}
                  value={String(value ?? '')}
                  onChange={event => change(field, event.target.value)}
                >
                  {(field.optional || value === '' || value === undefined) && (
                    <option value="">{field.optional ? 'None' : 'Choose…'}</option>
                  )}
                  {missing && (
                    <option value={String(value)} disabled>
                      {String(value)} · unavailable
                    </option>
                  )}
                  {options.map(choice => (
                    <option value={choice.value} key={choice.value}>
                      {choice.label}
                    </option>
                  ))}
                </select>
              )}
              {field.hint && <small>{field.hint}</small>}
            </label>
          );
        })}
    </div>
  );
}
