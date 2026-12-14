// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {statisticsTools} from '../src/workspace/processing/statistics';
import type {ToolValues} from '../src/workspace/processing/types';

function prepare(id: string, rows = [0, 1, 2, 3, 4, 5], settings: ToolValues = {}) {
  const layer = createLayer(
    {
      name: 'Tracts',
      features: [0, 1, 2, 3, 4, 10].map((left, index) => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [left, 0],
              [left + 1, 0],
              [left + 1, 1],
              [left, 1],
              [left, 0]
            ]
          ]
        },
        properties: {
          Sample: index,
          Measured: index === 5 ? null : [0, 2, 6, 7, 10][index],
          Population: [100, 100, 0, 100, 100, 100][index],
          Cases: [10, 30, 999, 10, 10, null][index],
          Binary: [0, 1, 1, 1, 1, 0][index],
          Count: 2 ** index,
          Exposure: 2,
          Signed: index - 1,
          Rounded: 1 + index * 1e-10
        }
      }))
    },
    'tracts'
  );
  const tool = statisticsTools.find(tool => tool.id === id)!;
  const input = {layer, layers: [layer], rows, kind: layer.kind};
  const controller = new AbortController();
  const values = {...getToolDefaults(tool, input), ...settings};
  return {
    issue: getToolIssue(tool, input, values),
    controller,
    values,
    run: async () => tool.run({...input, values, signal: controller.signal})
  };
}

it('binds the statistics tools and validates fields against the selected sample', () => {
  expect(statisticsTools).toHaveLength(12);
  for (const tool of statisticsTools) {
    const settings: ToolValues = {};
    if (tool.id === 'rate-clusters') settings['cases'] = 'Sample';
    if (tool.id === 'probit-regression') settings['response'] = 'Binary';
    expect(prepare(tool.id, undefined, settings).issue, tool.id).toBeUndefined();
  }
  expect(prepare('rate-clusters').issue).toContain('5 complete pairs');
  expect(prepare('local-moran', undefined, {field: 'Rounded'}).issue).toContain('float32');
  expect(prepare('local-moran', [0, 1, 2, 3, 5], {field: 'Measured'}).issue).toContain('finite');
  expect(prepare('getis-ord', undefined, {field: 'Signed'}).issue).toContain('nonnegative');
  expect(
    prepare('getis-ord', undefined, {field: 'Signed', permutations: '0'}).issue
  ).toBeUndefined();
  expect(prepare('rate-smoothing', undefined, {cases: 'Signed'}).issue).toContain('nonnegative');
  expect(
    prepare('regression', undefined, {response: 'Sample', predictor: 'Sample'}).issue
  ).toContain('distinct');
});

it('predicts count means with log exposure and calibrated binary probabilities', async () => {
  const counts = prepare('poisson-regression', undefined, {
    response: 'Count',
    predictor: 'Sample',
    exposure: 'Exposure'
  });
  expect(counts.issue).toBeUndefined();
  const fitted = await counts.run();
  expect(fitted.table![0]['Estimate']).toBeCloseTo(-Math.log(2), 4);
  expect(fitted.table![1]['Estimate']).toBeCloseTo(Math.log(2), 4);
  expect(fitted.features[5].properties['Fitted count · Count']).toBeCloseTo(32, 3);
  const binary = prepare('probit-regression', undefined, {response: 'Binary', predictor: 'Sample'});
  expect(binary.issue).toBeUndefined();
  const probabilities = await binary.run();
  expect(probabilities.table![1]['Estimate']).toBeCloseTo(0, 5);
  expect(probabilities.features[3].properties['Probability · Binary']).toBeCloseTo(2 / 3, 4);
  expect(prepare('probit-regression', undefined, {response: 'Count'}).issue).toContain('0 or 1');
  expect(prepare('poisson-regression', undefined, {exposure: 'Population'}).issue).toContain(
    'positive exposure'
  );
}, 30000);

it('keeps the filtered order, excludes invalid populations and shrinks rates using only eligible pairs', async () => {
  const input = prepare('rate-smoothing', [1, 0, 2, 5]);
  expect(input.values).toMatchObject({cases: 'Cases', population: 'Population'});
  const result = await input.run();
  expect(result.features.map(feature => feature.properties['Raw per 1000'])).toEqual([
    300,
    100,
    null,
    null
  ]);
  // Pooled rate .2, weighted variance .01, prior .008, shrinkage weight .8.
  const rates = result.features.map(feature => feature.properties['Smoothed per 1000']);
  expect(rates[0]).toBeCloseTo(280);
  expect(rates[1]).toBeCloseTo(120);
  expect(rates.slice(2)).toEqual([null, null]);
  const risk = await prepare('excess-risk', [1, 0, 2, 5]).run();
  expect(risk.features.map(feature => feature.properties['Excess risk'])).toEqual([
    1.5,
    0.5,
    null,
    null
  ]);
  const constant = await prepare('rate-smoothing', [0, 3, 4]).run();
  expect(constant.features[0].properties['Local rate weight']).toBe(0);
});

it('uses exact rings, drops islands from the Moran statistic and returns a deterministic test', async () => {
  const rows = [0, 1, 2, 3, 5];
  const lag = await prepare('contiguity-lag', rows, {order: 2}).run();
  expect(lag.features.map(feature => feature.properties[lag.style!.field!])).toEqual([
    2,
    3,
    0,
    1,
    null
  ]);
  expect(Array.from(lag.spatialWeights!.neighbors)).toEqual([2, 3, 0, 1]);
  const input = prepare('correlogram', rows);
  const result = await input.run();
  expect(result.table![0]).toMatchObject({Included: 4, Expected: -1 / 3});
  expect(result.table![0]['Moran’s I']).toBeCloseTo(0.4);
  expect(result.table![0]['Normal p']).toBeCloseTo(0.077, 2);
  expect(result.table![1]['Moran’s I']).toBeCloseTo(-0.6);
  expect(result.table![2]['Moran’s I']).toBeNull();
  expect((await input.run()).table).toEqual(result.table);
  await expect(prepare('contiguity-lag', [0, 2, 5]).run()).rejects.toThrow('No neighbors');
}, 30000);

it('fits OLS, predicts omitted responses and tests only complete connected residuals', async () => {
  const input = prepare('spatial-regression', undefined, {
    response: 'Measured',
    predictor: 'Sample'
  });
  const result = await input.run();
  expect(result.table![0]['Estimate']).toBeCloseTo(0);
  expect(result.table![1]['Estimate']).toBeCloseTo(2.5);
  expect(result.features[5].properties['Fitted · Measured']).toBeNull();
  expect(result.features[5].properties['Prediction · Measured']).toBeCloseTo(12.5);
  expect(result.features[2].properties['Residual · Measured']).toBeCloseTo(1);
  expect(result.features[0].properties['Residual Moran permutation p']).toBeGreaterThan(0);
  const redundant = prepare('regression', undefined, {
    response: 'Measured',
    predictor: 'Sample',
    second: 'Signed'
  });
  await expect(redundant.run()).rejects.toThrow('independent');
  input.controller.abort();
  await expect(input.run()).rejects.toMatchObject({name: 'AbortError'});
}, 30000);
