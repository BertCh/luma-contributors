// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapDataset} from '../../session';
import {asNumber, getColumn, packLogExposure, packObservations} from '../statistics-input';
import type {ToolInput, ToolRun, ToolValues} from '../types';
import {bind, checkColumnCapacity, type ColumnGraph} from './column-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {isAtMostFloat32} from './pack';

export type ModelKind = 'linear' | 'poisson' | 'probit';

export function getModelFields(values: ToolValues) {
  const response = values['response'];
  const names = [values['predictor'], values['second'], values['third']]
    .filter(Boolean)
    .map(String);
  if (response === undefined || !names.length)
    throw new Error('Choose a response and at least one predictor.');
  if (new Set([response, ...names]).size !== names.length + 1)
    throw new Error('Choose distinct response and predictor fields.');
  return names;
}

export function checkModelCapacity(
  device: Device,
  rowCount: number,
  predictorCount: number,
  kind: ModelKind
) {
  // Bound the packed design, outputs, reduction scratch and the small fixed workspaces.
  // At workspace width (up to three predictors), 192 bytes per row leaves room for readback.
  const maximum = kind === 'poisson' ? GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT : 2 ** 24;
  checkColumnCapacity(
    device,
    'WebGPU regression',
    rowCount,
    maximum,
    Math.max(4096, rowCount * Math.max(predictorCount * 4, 16)),
    4096 + rowCount * 192
  );
  if (rowCount <= predictorCount + 1)
    throw new Error('Include more complete rows or remove a predictor.');
}

export function packModel(
  input: ToolInput & {values: ToolValues},
  names: readonly string[],
  kind: ModelKind
) {
  const {rows, values} = input;
  const responseField = values['response'];
  const response = packObservations(input, responseField);
  const originalResponse = kind === 'linear' ? undefined : getColumn(input, responseField);
  const exposure =
    kind === 'poisson' && values['exposure'] ? getColumn(input, values['exposure']) : undefined;
  const columns = names.map(name => getColumn(input, name));
  const predictors = new Float32Array(rows.length * columns.length);
  const offset = exposure && new Float32Array(rows.length);
  let completeCount = 0;
  let hasPositiveCount = false;
  for (const [index, row] of rows.entries()) {
    const observed = originalResponse?.[row];
    if (observed !== undefined && Number.isFinite(observed)) {
      const maximum = kind === 'probit' ? 1 : 2 ** 24;
      if (!Number.isInteger(observed) || observed < 0 || observed > maximum)
        throw new Error(
          kind === 'probit'
            ? 'Choose a response coded 0 or 1.'
            : 'Use whole event counts between 0 and 16,777,216.'
        );
    }
    let complete = Number.isFinite(response[index]);
    for (const [columnIndex, column] of columns.entries()) {
      const value = Math.fround(column[row]);
      if (
        kind === 'poisson' &&
        Number.isFinite(column[row]) &&
        !isAtMostFloat32(Math.abs(value), 1024)
      )
        throw new Error('Standardize predictors with absolute values above 1,024 before fitting.');
      predictors[index * columns.length + columnIndex] = value;
      complete &&= Number.isFinite(value);
    }
    if (exposure && offset) {
      const sample = exposure[row];
      const logExposure = packLogExposure(sample);
      if (Number.isFinite(sample) && !isAtMostFloat32(Math.abs(logExposure), 20))
        throw new Error(
          'Choose a positive exposure whose natural logarithm is between −20 and 20.'
        );
      offset[index] = logExposure;
      complete &&= Number.isFinite(logExposure);
    }
    if (complete) {
      completeCount++;
      hasPositiveCount ||= response[index] > 0;
    }
  }
  if (completeCount <= columns.length + 1)
    throw new Error('Include more complete rows or remove a predictor.');
  if (kind === 'poisson' && !hasPositiveCount)
    throw new Error('Include at least one event on complete rows.');
  return {predictors, response, offset, completeCount};
}

export function createModelStorage({graph, storage}: ColumnGraph) {
  function float(name: string, values: number | Float32Array) {
    const buffer = storage(name, values);
    return {buffer, view: bind(graph, buffer, 'float32')};
  }
  function unsigned(name: string, values: number | Uint32Array = 1) {
    const buffer = storage(name, values);
    return {buffer, view: bind(graph, buffer, 'uint32')};
  }
  return {float, unsigned};
}

type OutcomeResult = {
  fitted: Float32Array;
  coefficients: Float32Array;
  standardErrors?: Float32Array;
  count: number;
  iterations: number;
};

export function assembleOutcome(
  {rows, layer, values}: ToolRun,
  names: readonly string[],
  {response, offset}: ReturnType<typeof packModel>,
  result: OutcomeResult,
  binary: boolean,
  contributor: string
): MapDataset {
  const name = binary ? 'Probit' : 'Poisson';
  const field = (binary ? 'Probability · ' : 'Fitted count · ') + values['response'];
  return {
    name: name + ' · ' + values['response'],
    source:
      layer.name +
      ' · ' +
      name +
      ' regression with an intercept on ' +
      result.count +
      ' complete rows. Predictors include ' +
      names.join(', ') +
      '.' +
      (offset ? ' Log exposure offset from ' + values['exposure'] + '.' : '') +
      ' WebGPU ran ' +
      contributor +
      '.',
    style: {field, method: binary ? 'equal' : 'quantile', palette: 'Viridis'},
    summary: [
      {label: 'Fitted rows', value: result.count},
      {label: 'Excluded', value: rows.length - result.count},
      {label: 'Iterations', value: result.iterations},
      ...(getPreservedFieldSummary(layer, [field]) ?? [])
    ],
    table: ['Intercept', ...names].map((term, index) => ({
      Term: term,
      Estimate: asNumber(result.coefficients[index]),
      ...(result.standardErrors ? {'Std. error': asNumber(result.standardErrors[index])} : {})
    })),
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {
          ...feature.properties,
          [field]: asNumber(result.fitted[index]),
          [name + ' residual']: asNumber(response[index] - result.fitted[index])
        }
      };
    })
  };
}
