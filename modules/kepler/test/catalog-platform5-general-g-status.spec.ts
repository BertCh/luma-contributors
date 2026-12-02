// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {runCatalogOperationAsync} from '../src/analysis/catalog-bindings';
import type {CatalogFeatureCollection} from '../src/analysis/catalog-geojson';
import {PLATFORM5_LISA_BINDINGS} from '../src/analysis/catalog-platform5-lisa';

test('General G reports negative rows and recovers on the next run while joins stay valid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const binding = PLATFORM5_LISA_BINDINGS.find(
    entry => entry.id === 'global-join-counts-getis-ord'
  )!;
  const parameters = {
    valueProperty: 'value',
    neighborhood: 'distance-band',
    distanceBand: 1.5,
    coordinateSystem: 'planar'
  };
  const runValues = (values: number[]) => {
    // Four consecutive points yield three undirected joins, one of each color combination.
    const features: CatalogFeatureCollection = {
      type: 'FeatureCollection',
      features: values.map((value, index) => ({
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {value}
      }))
    };
    return runCatalogOperationAsync(binding, parameters, {features}, {device});
  };

  const negative = await runValues([-1, -2, 0, 0]);
  expect(negative.engine).toBe('gpu');
  expect(negative.diagnostics).toEqual([
    expect.objectContaining({
      code: 'general-g-negative-values',
      count: 2,
      message: 'Getis-Ord General G requires nonnegative values. 2 rows have negative values.'
    })
  ]);
  const negativeColumns = negative.tables[0].columns;
  expect(negativeColumns['statistic']).toEqual([
    'getis-ord-g',
    'join-count-black-black',
    'join-count-black-white',
    'join-count-white-white'
  ]);
  expect(negativeColumns['value']).toEqual([null, 1, 1, 1]);

  const nonnegative = await runValues([1, 2, 0, 0]);
  expect(nonnegative.engine).toBe('gpu');
  expect(nonnegative.diagnostics).toEqual([]);
  const nonnegativeColumns = nonnegative.tables[0].columns;
  expect(nonnegativeColumns['value'][0]).toBeCloseTo(1, 6);
  for (const column of ['value', 'expected', 'variance', 'z_score', 'p_value']) {
    expect(negativeColumns[column][0]).toBeNull();
    expect(negativeColumns[column].slice(1)).toEqual(nonnegativeColumns[column].slice(1));
  }
});
