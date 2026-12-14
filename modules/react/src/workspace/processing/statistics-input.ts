// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSum} from '../../statistics/numeric';
import type {MapDataset} from '../session';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';
import type {ToolInput, ToolRun, ToolValues} from './types';

export function getColumn({layer}: ToolInput, name: ToolValues[string]) {
  const column = layer.columns.find(item => item.key === name);
  if (!column) throw new Error('Choose a numeric field on ' + layer.name + '.');
  return column.values;
}

export function packObservations(input: ToolInput, name: ToolValues[string]) {
  const values = getColumn(input, name);
  return Float32Array.from(input.rows, row => values[row]);
}

export function getHostObservations(input: ToolInput, name: ToolValues[string]) {
  const values = getColumn(input, name);
  return Float64Array.from(input.rows, row => values[row]);
}

export function packLogExposure(exposure: number) {
  return Math.fround(Math.log(exposure));
}

export function getCriterion(values: ToolValues) {
  return values['criterion'] === 'rook' ? 'rook' : 'queen';
}

export function getPermutations(values: ToolValues, fallback = 99) {
  const count = Number(values['permutations'] ?? fallback);
  if (![0, 99, 499, 999].includes(count)) throw new Error('Choose a supported permutation count.');
  return count;
}

export function asNumber(value: number | null | undefined) {
  return value != null && Number.isFinite(value) ? value : null;
}

export function formatNumber(value: number | null | undefined) {
  return value != null && Number.isFinite(value)
    ? Number(value.toPrecision(5)).toString()
    : 'Undefined';
}

export function checkVariable(
  values: Float32Array | Float64Array,
  minimum: number,
  nonnegative = false
) {
  let count = 0;
  let first = 0;
  let varies = false;
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    if (nonnegative && value < 0)
      return 'Gi* permutations require nonnegative values. Use analytic inference or change the field.';
    if (!count) first = value;
    varies ||= first !== value;
    count++;
  }
  if (count < minimum)
    return 'Include at least ' + minimum + ' finite values in the selected field.';
  if (!varies)
    return values instanceof Float32Array
      ? 'Choose values that differ at float32 precision.'
      : 'Choose values that differ.';
  return undefined;
}

export function getLocalPatternField(correction: string, alpha: number) {
  return 'Pattern (' + correction + ' ' + alpha * 100 + '%)';
}

export function getRateFields(values: ToolValues) {
  const scale = Number(values['scale'] ?? 1000);
  return [
    'Expected events',
    'Excess risk',
    'Raw per ' + scale,
    'Smoothed per ' + scale,
    'Local rate weight'
  ] as const;
}

export function checkRates(input: ToolInput, values: ToolValues, minimum: number) {
  if (values['cases'] === values['population'])
    return 'Choose different event and population fields.';
  const cases = getColumn(input, values['cases']);
  const population = getColumn(input, values['population']);
  let count = 0;
  let hasCases = false;
  for (const row of input.rows) {
    if (!Number.isFinite(cases[row]) || !Number.isFinite(population[row])) continue;
    if (cases[row] < 0 || population[row] < 0) return 'Events and populations must be nonnegative.';
    if (!population[row]) continue;
    hasCases ||= cases[row] > 0;
    count++;
  }
  if (count < minimum)
    return 'Include at least ' + minimum + ' complete pairs with positive population.';
  return hasCases ? undefined : 'Include at least one event in a populated area.';
}

/** Global empirical Bayes with a nonnegative prior variance, as in GPUEmpiricalBayesRates. */
export function calculateRates(input: ToolRun, excess = false): MapDataset {
  const {layer, rows, values, signal} = input;
  signal.throwIfAborted();
  const issue = checkRates(input, values, 2);
  if (issue) throw new Error(issue);
  const cases = getColumn(input, values['cases']);
  const population = getColumn(input, values['population']);
  const scale = Number(values['scale'] ?? 1000);
  const valid = (row: number) =>
    population[row] > 0 && Number.isFinite(population[row]) && Number.isFinite(cases[row]);
  const totalCases = createSum();
  const totalPopulation = createSum();
  let count = 0;
  for (const row of rows) {
    if (!valid(row)) continue;
    totalCases.add(cases[row]);
    totalPopulation.add(population[row]);
    count++;
  }
  const pooled = totalCases.value() / totalPopulation.value();
  const variation = createSum();
  for (const row of rows) {
    if (valid(row)) variation.add(population[row] * (cases[row] / population[row] - pooled) ** 2);
  }
  const prior = Math.max(0, (variation.value() - pooled * count) / totalPopulation.value());
  if (!(pooled > 0 && scale > 0 && Number.isFinite(prior) && Number.isFinite(pooled * scale)))
    throw new Error('Rate inputs exceed the numeric range. Check units and scale.');
  const [expectedField, riskField, rawField, smoothedField, weightField] = getRateFields(values);
  const features = rows.map(row => {
    const feature = layer.features[row];
    const included = valid(row);
    const expected = included ? pooled * population[row] : NaN;
    const raw = included ? cases[row] / population[row] : NaN;
    const weight = prior > 0 ? prior / (prior + pooled / population[row]) : 0;
    const smoothed = pooled + weight * (raw - pooled);
    return {
      ...feature,
      properties: {
        ...feature.properties,
        [expectedField]: asNumber(expected),
        [riskField]: asNumber(cases[row] / expected),
        [rawField]: asNumber(raw * scale),
        [smoothedField]: asNumber(smoothed * scale),
        [weightField]: included ? weight : null
      }
    };
  });
  return {
    name: (excess ? 'Excess risk' : 'Smoothed rates') + ' · ' + values['cases'],
    source:
      layer.name +
      ' · ' +
      values['cases'] +
      ' / ' +
      values['population'] +
      '. Global empirical Bayes with a clamped prior. Ratios above one exceed expected events. Missing pairs and zero populations excluded.',
    features,
    style: {field: excess ? riskField : smoothedField, method: 'quantile', palette: 'Ember'},
    summary: [
      {label: 'Valid pairs', value: count},
      {label: 'Excluded', value: rows.length - count},
      {label: 'Pooled per ' + scale, value: formatNumber(pooled * scale)},
      {label: 'Prior variance', value: formatNumber(prior)},
      ...(getPreservedFieldSummary(layer) ?? [])
    ]
  };
}
