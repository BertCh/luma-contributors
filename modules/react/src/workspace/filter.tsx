// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {formatAttributeValue} from '../map/features';
import type {AttributeQuery, AttributeRule} from './attributes';
import type {MapLayer} from './session';

export type AttributeFilterProps = {
  layer: MapLayer;
  query: AttributeQuery | null;
  onChange: (query: AttributeQuery | null) => void;
};

const OPERATORS = {
  equals: 'equals',
  notEqual: 'does not equal',
  contains: 'contains',
  startsWith: 'starts with',
  above: 'is greater than',
  atLeast: 'is at least',
  below: 'is less than',
  atMost: 'is at most',
  between: 'is between',
  missing: 'is missing',
  present: 'is present'
} satisfies Record<AttributeRule['operator'], string>;

function describeRule(rule: AttributeRule) {
  const label = `${formatAttributeValue(rule.field)} ${OPERATORS[rule.operator]}`;
  if (rule.operator === 'missing' || rule.operator === 'present') return label;
  if (rule.operator === 'between') {
    const [minimum, maximum] = rule.value;
    return `${label} ${formatAttributeValue(minimum)} and ${formatAttributeValue(maximum)}`;
  }
  return 'value' in rule ? `${label} ${formatAttributeValue(rule.value)}` : label;
}

export function AttributeFilter({layer, query, onChange}: AttributeFilterProps) {
  const [operator, setOperator] = React.useState<AttributeRule['operator']>('equals');
  const {match = 'all', rules = []} = query ?? {};
  const numeric = ['above', 'atLeast', 'below', 'atMost', 'between'].includes(operator);
  function addRule(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const field = String(data.get('field'));
    const value = String(data.get('value'));
    let rule: AttributeRule;
    switch (operator) {
      case 'missing':
      case 'present':
        rule = {field, operator};
        break;
      case 'between':
        rule = {field, operator, value: [Number(value), Number(data.get('maximum'))]};
        break;
      case 'below':
      case 'atMost':
      case 'above':
      case 'atLeast':
        rule = {field, operator, value: Number(value)};
        break;
      default:
        rule = {field, operator, value};
    }
    onChange({match, rules: [...rules, rule]});
  }
  const [input, setInput] = React.useState('');
  if (!layer.keys.length) return null;
  return (
    <details className="gis-attributes">
      <summary>Attribute filters{rules.length ? ` (${rules.length})` : ''}</summary>
      {rules.length > 1 && (
        <label>
          Match{' '}
          <select
            aria-label="Match rules"
            value={match}
            onChange={event =>
              onChange({match: event.currentTarget.value === 'any' ? 'any' : 'all', rules})
            }
          >
            <option value="all">all rules</option>
            <option value="any">any rule</option>
          </select>
        </label>
      )}
      {rules.map((rule, index) => {
        const description = describeRule(rule);
        return (
          <div key={index} className="gis-line">
            <span>{description}</span>
            <button
              type="button"
              className="gis-action"
              aria-label={`Remove rule ${index + 1}: ${description}`}
              onClick={() =>
                onChange(
                  rules.length === 1
                    ? null
                    : {match, rules: rules.filter((_, position) => position !== index)}
                )
              }
            >
              ×
            </button>
          </div>
        );
      })}
      <form className="gis-form" onSubmit={addRule}>
        <select
          name="field"
          aria-label="Filter field"
          defaultValue={layer.style.field || layer.keys[0]}
        >
          {layer.keys.map(key => (
            <option key={key} value={key}>
              {key}
            </option>
          ))}
        </select>
        <select
          aria-label="Filter condition"
          value={operator}
          onChange={event => {
            setOperator(event.currentTarget.value as AttributeRule['operator']);
            setInput('');
          }}
        >
          {Object.entries(OPERATORS).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
        {operator !== 'missing' && operator !== 'present' && (
          <div className="gis-line">
            <input
              name="value"
              aria-label="Filter value"
              placeholder={operator === 'between' ? 'Minimum' : 'Value'}
              type={numeric ? 'number' : 'text'}
              step={numeric ? 'any' : undefined}
              required
              value={input}
              onChange={event => setInput(event.currentTarget.value)}
            />
            {operator === 'between' && (
              <input
                name="maximum"
                aria-label="Maximum value"
                placeholder="Maximum"
                type="number"
                step="any"
                min={input}
                required
              />
            )}
          </div>
        )}
        <button className="gis-primary" type="submit">
          Add rule
        </button>
      </form>
    </details>
  );
}
