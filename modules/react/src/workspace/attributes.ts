// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as mapFeatures from '../map/features';
import {compareWithThreshold, isWithinThresholdRange} from './threshold';
import {preserveVectorSummary} from './processing/vector-common';
import type {MapDataset, MapLayer} from './session';

export type AttributeRule = {field: string} & (
  | {operator: 'missing' | 'present'}
  | {operator: 'equals' | 'notEqual' | 'contains' | 'startsWith'; value: string}
  | {operator: 'below' | 'atMost' | 'above' | 'atLeast'; value: number}
  | {operator: 'between'; value: readonly [number, number]}
);

export type AttributeQuery = {match: 'all' | 'any'; rules: readonly AttributeRule[]};

function isMissing(value: unknown) {
  return (
    value == null ||
    (typeof value === 'string' && !value.trim()) ||
    (typeof value === 'number' && !Number.isFinite(value))
  );
}

function formatRuleValue(value: unknown): string | undefined {
  if (typeof value !== 'object') return String(value);
  try {
    if (
      'formatAttributeValue' in mapFeatures &&
      typeof mapFeatures.formatAttributeValue === 'function'
    ) {
      return mapFeatures.formatAttributeValue(value);
    }
    return JSON.stringify(value)?.slice(0, 1024);
  } catch {
    return undefined;
  }
}

function compileRule(layer: MapLayer, rule: AttributeRule) {
  const {field, operator} = rule;
  if (!layer.keys.includes(field)) throw new Error(`Unknown attribute: ${field}`);
  const read = (row: number) => {
    const properties = layer.features[row].properties;
    return Object.hasOwn(properties, field) ? properties[field] : undefined;
  };
  switch (operator) {
    case 'missing':
    case 'present':
      return (row: number) => isMissing(read(row)) === (operator === 'missing');
    case 'equals':
    case 'notEqual':
    case 'contains':
    case 'startsWith': {
      const target = rule.value.toLowerCase();
      return (row: number) => {
        const value = read(row);
        if (isMissing(value)) return false;
        const text = formatRuleValue(value)?.toLowerCase();
        if (text === undefined) return false;
        if (operator === 'contains') return text.includes(target);
        if (operator === 'startsWith') return text.startsWith(target);
        return (text === target) === (operator === 'equals');
      };
    }
    case 'between': {
      const [minimum, maximum] = rule.value;
      if (!Number.isFinite(minimum) || !Number.isFinite(maximum) || minimum > maximum)
        throw new Error('Expected ordered finite attribute bounds.');
      return (row: number) =>
        isWithinThresholdRange(mapFeatures.readNumericAttribute(read(row)), minimum, maximum);
    }
    case 'above':
    case 'atLeast':
    case 'below':
    case 'atMost': {
      if (!Number.isFinite(rule.value)) throw new Error('Expected a finite attribute threshold.');
      const comparison = {above: '>', atLeast: '>=', below: '<', atMost: '<='} as const;
      return (row: number) =>
        compareWithThreshold(
          mapFeatures.readNumericAttribute(read(row)),
          comparison[operator],
          rule.value
        );
    }
    default:
      throw new Error('Unknown attribute operator.');
  }
}

export function compileAttributeQuery(layer: MapLayer, query: AttributeQuery) {
  if (query.match !== 'all' && query.match !== 'any') throw new Error('Expected all or any.');
  const rules = query.rules.map(rule => compileRule(layer, rule));
  if (!rules.length) return () => true;
  return query.match === 'all'
    ? (row: number) => rules.every(test => test(row))
    : (row: number) => rules.some(test => test(row));
}

export const FIELD_OPERATIONS = {
  add: 'Sum',
  subtract: 'Difference',
  multiply: 'Product',
  divide: 'Ratio',
  percentChange: 'Percent change from second field',
  normalizedDifference: 'Normalized difference'
};

export type FieldExpression =
  | number
  | {field: string}
  | {
      operator: keyof typeof FIELD_OPERATIONS;
      left: FieldExpression;
      right: FieldExpression;
    };

function compileExpression(layer: MapLayer, expression: FieldExpression): (row: number) => number {
  if (typeof expression === 'number') {
    if (!Number.isFinite(expression)) throw new Error('Expected a finite constant.');
    return () => expression;
  }
  if ('field' in expression) {
    const column = layer.columns.find(item => item.key === expression.field);
    if (!column) throw new Error(`Unknown numeric field: ${expression.field}`);
    return row => column.values[row];
  }
  const {operator} = expression;
  if (!Object.hasOwn(FIELD_OPERATIONS, operator)) throw new Error('Unknown field operation.');
  const left = compileExpression(layer, expression.left);
  const right = compileExpression(layer, expression.right);
  return row => {
    const first = left(row);
    const second = right(row);
    if (!Number.isFinite(first) || !Number.isFinite(second)) return NaN;
    switch (operator) {
      case 'add':
        return first + second;
      case 'subtract':
        return first - second;
      case 'multiply':
        return first * second;
      case 'divide':
        return first / second;
      case 'percentChange': {
        const difference = first - second;
        return (Number.isFinite(difference) ? difference / second : first / second - 1) * 100;
      }
      case 'normalizedDifference': {
        const difference = first - second;
        const total = first + second;
        if (Number.isFinite(difference) && Number.isFinite(total)) return difference / total;
        // Halving both inputs keeps the arithmetic in range and preserves close differences.
        return (first / 2 - second / 2) / (first / 2 + second / 2);
      }
    }
  };
}

export function getFieldNameProblem(
  layer: Pick<MapLayer, 'keys'>,
  name: string
): string | undefined {
  const field = name.trim();
  if (!field) return 'Enter a new numeric field name.';
  if (/^(fips|geoid)$/i.test(field))
    return 'FIPS and GEOID are reserved for identifiers. Choose a new numeric field name.';
  if (layer.keys.includes(field)) return 'Field already exists. Choose a new numeric field name.';
  return undefined;
}

export function calculateField(
  layer: MapLayer,
  name: string,
  expression: FieldExpression,
  rows: readonly number[] = layer.features.map((_, index) => index)
): MapDataset {
  const field = name.trim();
  const problem = getFieldNameProblem(layer, field);
  if (problem) throw new Error(problem);
  const evaluate = compileExpression(layer, expression);
  let valid = 0;
  const features = rows.map(row => {
    const feature = layer.features[row];
    if (!feature) throw new Error(`Unknown row: ${row}`);
    const value = evaluate(row);
    if (Number.isFinite(value)) valid++;
    return {
      ...feature,
      properties: {...feature.properties, [field]: Number.isFinite(value) ? value : null}
    };
  });
  if (!valid) throw new Error('No finite results. Check the inputs and denominators.');
  return preserveVectorSummary(
    layer,
    {name: field, source: layer.name, features, style: {...layer.style, field}},
    [field]
  );
}
