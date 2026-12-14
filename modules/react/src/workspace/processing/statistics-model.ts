// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeContiguityWeightsOnCPU,
  computeSpatialWeightsAlgebraOnCPU,
  computeOrdinaryLeastSquaresOnCPU,
  computeProbitRegressionOnCPU,
  computeGlobalPoissonGLMOnCPU,
  getGPUGlobalPoissonGLMParameterValues,
  GLOBAL_POISSON_GLM_STATUS,
  getGPUOrdinaryLeastSquaresModelResult,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ADJUSTED_R_SQUARED,
  getChiSquareSurvival
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {packMapPolygons} from '../../map/polygons';
import {getMoments} from '../../statistics/numeric';
import {getSpatialLag} from '../../statistics/spatial-lag';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';
import {
  asNumber,
  formatNumber,
  getColumn,
  getCriterion,
  getHostObservations,
  getPermutations,
  packLogExposure,
  packObservations
} from './statistics-input';
import type {MapDataset} from '../session';
import type {ToolRun} from './types';

const MAXIMUM_EDGES = 1_000_000;

function buildTopology(input: ToolRun) {
  const {layer, rows, values, signal} = input;
  signal.throwIfAborted();
  const {vertices, ...offsets} = packMapPolygons(rows.map(row => layer.features[row]));
  const weights = computeContiguityWeightsOnCPU(
    {positions: vertices, ...offsets},
    {
      criterion: getCriterion(values),
      capacity: Math.min(rows.length * 32, MAXIMUM_EDGES),
      pairCapacity: 4 * MAXIMUM_EDGES
    }
  );
  if (weights.status.overflow[0] || weights.status.candidateOverflow[0])
    throw new Error('Too many shared boundaries. Filter to a smaller region.');
  if (!weights.status.requiredCount[0])
    throw new Error('No neighbors found. Choose polygons sharing vertices or edges.');
  return weights;
}

function getRing(topology: ReturnType<typeof buildTopology>, order: number) {
  if (!Number.isInteger(order) || order < 1 || order > 6)
    throw new Error('Choose an order from 1 to 6.');
  const rows = topology.offsets.length - 1;
  const result =
    order === 1
      ? topology
      : computeSpatialWeightsAlgebraOnCPU(
          {weights: topology},
          {
            operation: 'higherOrder',
            order,
            capacity: Math.min(rows * 64 * order, MAXIMUM_EDGES),
            workCapacity: MAXIMUM_EDGES
          }
        );
  const {offsets, neighbors, status} = result;
  if (status.candidateOverflow[0] || status.overflow[0])
    throw new Error(
      'The neighbor ring exceeds the analysis capacity. Choose a smaller region or lower order.'
    );
  return {offsets, neighbors: neighbors.subarray(0, offsets[rows])};
}

export function runContiguityLag(input: ToolRun): MapDataset {
  const {values, rows, layer} = input;
  const order = Number(values['order'] ?? 1);
  const spatialWeights = getRing(buildTopology(input), order);
  const observations = getHostObservations(input, values['field']);
  const mean = getSpatialLag(observations, spatialWeights);
  const field = 'Order ' + order + ' mean · ' + values['field'];
  if (!mean.some(Number.isFinite)) throw new Error('No finite pairs at this order.');
  return {
    name: field,
    source:
      layer.name +
      ' · ' +
      getCriterion(values) +
      ' adjacency, exact order ' +
      order +
      '. Equal weights among neighbors with values.',
    spatialWeights,
    style: {field, palette: 'Ocean'},
    summary: getPreservedFieldSummary(layer),
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {
          ...feature.properties,
          [field]: asNumber(mean[index]),
          'Difference from neighbors': asNumber(observations[index] - mean[index]),
          'Neighbors at order': spatialWeights.offsets[index + 1] - spatialWeights.offsets[index]
        }
      };
    })
  };
}

/**
 * Row-standardized Moran statistic for a symmetric binary ring. Keep a fixed graph
 * during randomization. Missing endpoints and islands never take part in a shuffle.
 */
async function measureRing(
  {offsets, neighbors}: ReturnType<typeof getRing>,
  observations: Float32Array | Float64Array,
  permutations: number,
  signal: AbortSignal
) {
  const degree = new Uint32Array(observations.length);
  const included: number[] = [];
  for (let row = 0; row < observations.length; row++) {
    if (!Number.isFinite(observations[row])) continue;
    for (let edge = offsets[row]; edge < offsets[row + 1]; edge++)
      if (Number.isFinite(observations[neighbors[edge]])) degree[row]++;
    if (degree[row]) included.push(row);
  }
  const count = included.length;
  const moments = getMoments(included.map(row => observations[row]));
  if (count < 3 || !moments.deviation)
    return {count, statistic: null, expected: null, normal: null, permutation: null};
  const centered = new Float64Array(observations.length);
  let reciprocalSquares = 0;
  let marginalSquares = 0;
  for (const row of included) {
    centered[row] = moments.center(observations[row]);
    let incoming = 0;
    for (let edge = offsets[row]; edge < offsets[row + 1]; edge++) {
      const other = degree[neighbors[edge]];
      if (!other) continue;
      incoming += 1 / other;
      reciprocalSquares += 0.5 * (1 / degree[row] + 1 / other) ** 2;
    }
    marginalSquares += (1 + incoming) ** 2;
  }
  function calculate() {
    let total = 0;
    for (const row of included) {
      let sum = 0;
      for (let edge = offsets[row]; edge < offsets[row + 1]; edge++)
        sum += centered[neighbors[edge]];
      total += (centered[row] * sum) / degree[row];
    }
    return total / moments.sumSquares;
  }
  const statistic = calculate();
  const expected = -1 / (count - 1);
  const variance =
    (count ** 2 * reciprocalSquares - count * marginalSquares + 3 * count ** 2) /
      ((count ** 2 - 1) * count ** 2) -
    expected ** 2;
  const normal =
    variance > Number.EPSILON
      ? getChiSquareSurvival((statistic - expected) ** 2 / variance, 1)
      : null;
  // Seed 1 xorshift32, two-sided distance from the random-label expectation.
  let state = 1;
  let extreme = 0;
  const threshold = Math.abs(statistic - expected) - 1e-12;
  let lastYield = performance.now();
  for (let draw = 0; draw < permutations; draw++) {
    if (performance.now() - lastYield > 24) {
      await new Promise(resolve => setTimeout(resolve, 0));
      signal.throwIfAborted();
      lastYield = performance.now();
    }
    for (let position = count - 1; position > 0; position--) {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      const first = included[position];
      const second = included[Math.floor(((state >>> 0) / 2 ** 32) * (position + 1))];
      const value = centered[first];
      centered[first] = centered[second];
      centered[second] = value;
    }
    if (Math.abs(calculate() - expected) >= threshold) extreme++;
  }
  return {
    count,
    statistic,
    expected,
    normal,
    permutation: permutations ? (extreme + 1) / (permutations + 1) : null
  };
}

export async function runCorrelogram(input: ToolRun): Promise<MapDataset> {
  const {layer, values, rows, progress, signal} = input;
  const topology = buildTopology(input);
  const observations = getHostObservations(input, values['field']);
  const maximum = Number(values['order'] ?? 3);
  const permutations = getPermutations(values);
  const table = [];
  const statistics: Record<string, number | null> = {};
  let firstLag: Float64Array | undefined;
  for (let order = 1; order <= maximum; order++) {
    progress?.((order - 1) / maximum, 'Measuring adjacency order ' + order);
    await new Promise(resolve => setTimeout(resolve, 0));
    signal.throwIfAborted();
    const ring = getRing(topology, order);
    if (order === 1) firstLag = getSpatialLag(observations, ring);
    const measure = await measureRing(ring, observations, permutations, signal);
    table.push({
      Order: order,
      Included: measure.count,
      'Moran’s I': measure.statistic,
      Expected: measure.expected,
      'Normal p': measure.normal,
      'Permutation p': measure.permutation
    });
    statistics['Moran’s I · order ' + order] = measure.statistic;
  }
  if (!firstLag || !table.some(item => item['Moran’s I'] !== null))
    throw new Error('No order has at least three connected, varying observations.');
  const field = 'First-order mean · ' + values['field'];
  return {
    name: 'Correlogram · ' + values['field'],
    source:
      layer.name +
      ' · ' +
      getCriterion(values) +
      ' adjacency by exact order. Missing endpoints and islands excluded at each order. Two-sided p-values, no correction across orders. ' +
      permutations +
      ' permutations with seed 1. Map shows first-order means.',
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {...feature.properties, ...statistics, [field]: asNumber(firstLag[index])}
      };
    }),
    style: {field, palette: 'Ocean'},
    summary: [
      ...table.map(item => ({
        label: 'Order ' + item.Order + ' · Moran’s I',
        value: formatNumber(item['Moran’s I'])
      })),
      ...(getPreservedFieldSummary(layer) ?? [])
    ],
    table
  };
}

function prepareModel(input: ToolRun) {
  const {rows, values, signal} = input;
  signal.throwIfAborted();
  const names = [values['predictor'], values['second'], values['third']]
    .filter(Boolean)
    .map(String);
  const response = packObservations(input, values['response']);
  const columns = names.map(name => getColumn(input, name));
  const predictors = new Float32Array(rows.length * names.length);
  rows.forEach((row, index) =>
    columns.forEach((column, position) => {
      predictors[index * names.length + position] = column[row];
    })
  );
  return {names, predictors, response};
}

export function runOutcomeModel(input: ToolRun, binary: boolean): MapDataset {
  const {rows, layer, values} = input;
  const {names, predictors, response} = prepareModel(input);
  const exposure = !binary && values['exposure'] ? getColumn(input, values['exposure']) : undefined;
  const offset = exposure
    ? Float32Array.from(rows, row => packLogExposure(exposure[row]))
    : undefined;
  const options = {predictorCount: names.length};
  const result = binary
    ? computeProbitRegressionOnCPU({predictors, response}, options)
    : computeGlobalPoissonGLMOnCPU(
        {predictors, response, offset, parameters: getGPUGlobalPoissonGLMParameterValues()},
        options
      );
  if ('status' in result) {
    if (result.status[0] === 4)
      throw new Error(
        'Predictors separate the two outcomes. Include more observations or remove a predictor.'
      );
    if (result.status[0])
      throw new Error(
        'No stable probit fit. Include both outcomes and check for redundant predictors.'
      );
  } else {
    if (result.code[0] !== GLOBAL_POISSON_GLM_STATUS.OK || !result.converged[0])
      throw new Error(
        'No stable Poisson fit. Include positive counts and check exposure and predictors.'
      );
  }
  const fitted = 'fitted' in result ? result.fitted : result.fittedMeans;
  const count = 'summary' in result ? result.summary[0] : result.validCount[0];
  const iterations = 'summary' in result ? result.summary[3] : result.iterationCount[0];
  const name = binary ? 'Probit' : 'Poisson';
  const field = (binary ? 'Probability · ' : 'Fitted count · ') + values['response'];
  return {
    name: name + ' · ' + values['response'],
    source:
      layer.name +
      ' · ' +
      name +
      ' regression with an intercept on ' +
      count +
      ' complete rows. Predictors include ' +
      names.join(', ') +
      '.' +
      (exposure ? ' Log exposure offset from ' + values['exposure'] + '.' : ''),
    style: {field, method: binary ? 'equal' : 'quantile', palette: 'Viridis'},
    summary: [
      {label: 'Fitted rows', value: count},
      {label: 'Excluded', value: rows.length - count},
      {label: 'Iterations', value: iterations},
      ...(getPreservedFieldSummary(layer, [field]) ?? [])
    ],
    table: ['Intercept', ...names].map((term, index) => {
      const entry: Record<string, string | number | null> = {
        Term: term,
        Estimate: asNumber(result.coefficients[index])
      };
      if ('standardErrors' in result) entry['Std. error'] = asNumber(result.standardErrors[index]);
      return entry;
    }),
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {
          ...feature.properties,
          [field]: asNumber(fitted[index]),
          [name + ' residual']: asNumber(response[index] - fitted[index])
        }
      };
    })
  };
}

export async function runRegression(input: ToolRun, spatial: boolean): Promise<MapDataset> {
  const {rows, layer, values, signal, progress} = input;
  const {names, predictors, response} = prepareModel(input);
  const result = computeOrdinaryLeastSquaresOnCPU({predictors, response});
  if (result.status[0])
    throw new Error(
      'The model needs more complete rows or independent predictors. Remove redundant fields.'
    );
  const model = getGPUOrdinaryLeastSquaresModelResult(result, {predictorNames: names});
  if (!Number.isFinite(model.rSquared))
    throw new Error('Choose a response with variation on complete rows.');
  const adjusted = result.summary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ADJUSTED_R_SQUARED];
  const summary = [
    {label: 'Fitted rows', value: formatNumber(model.rowCount)},
    {label: 'R²', value: formatNumber(model.rSquared)},
    {label: 'Adjusted R²', value: formatNumber(adjusted)},
    {label: 'AICc', value: formatNumber(model.correctedAkaikeInformationCriterion)},
    {label: 'Condition number', value: formatNumber(model.conditioning?.conditionNumber)},
    {label: 'Jarque–Bera p', value: formatNumber(model.tests['jarqueBera'].pValue)},
    {label: 'Breusch–Pagan p', value: formatNumber(model.tests['breuschPagan'].pValue)},
    {label: 'Koenker–Bassett p', value: formatNumber(model.tests['koenkerBassett'].pValue)}
  ];
  const diagnosis: Record<string, number | null> = {};
  let detail = '';
  if (spatial) {
    progress?.(0.5, 'Testing residual clustering');
    const permutations = getPermutations(values);
    const measure = await measureRing(
      getRing(buildTopology(input), 1),
      result.residuals,
      permutations,
      signal
    );
    diagnosis['Residual Moran’s I'] = measure.statistic;
    diagnosis['Residual Moran permutation p'] = measure.permutation;
    summary.push(
      {label: 'Residual Moran’s I', value: formatNumber(measure.statistic)},
      {label: 'Permutation p', value: formatNumber(measure.permutation)},
      {label: 'Connected residuals', value: formatNumber(measure.count)}
    );
    detail =
      ' Residual Moran’s I uses ' +
      getCriterion(values) +
      ' neighbors and ' +
      permutations +
      ' two-sided residual shuffles, seed 1. Exploratory diagnostic.';
  }
  const field = 'Residual · ' + values['response'];
  const fittedField = 'Fitted · ' + values['response'];
  const predictionField = 'Prediction · ' + values['response'];
  return {
    name: 'Regression · ' + values['response'],
    source:
      layer.name +
      ' · Ordinary least squares with intercept on ' +
      model.rowCount +
      ' complete rows. ' +
      values['response'] +
      ' explained by ' +
      names.join(', ') +
      '. R² ' +
      formatNumber(model.rSquared) +
      '.' +
      (model.status.illConditioned ? ' Ill-conditioned fit. Check for collinearity.' : '') +
      detail,
    summary: [
      ...summary,
      ...(getPreservedFieldSummary(layer, [field, fittedField, predictionField, 'Model R²']) ?? [])
    ],
    table: model.coefficients.map(coefficient => ({
      Term: coefficient.name,
      Estimate: asNumber(coefficient.estimate),
      'Std. error': asNumber(coefficient.standardError),
      't statistic': asNumber(coefficient.statistic),
      'Two-sided p': asNumber(coefficient.pValue)
    })),
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {
          ...feature.properties,
          [field]: asNumber(result.residuals[index]),
          [fittedField]: asNumber(result.fitted[index]),
          [predictionField]: asNumber(result.predictions[index]),
          'Model R²': model.rSquared,
          ...diagnosis
        }
      };
    }),
    style: {field, method: 'symmetric', palette: 'Diverging'}
  };
}
