// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPU_GLOBAL_SPATIAL_STATISTIC_FIELD,
  GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT,
  GPU_LOCAL_PERMUTATION_NOT_TESTED
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createNullWebGPUDevice} from '../../analysis/src/testing/gpu-contributor-test-utils';
import {CatalogGpuSession} from '../src/analysis/catalog-gpu-session';
import {PLATFORM5_LISA_BINDINGS} from '../src/analysis/catalog-platform5-lisa';
import type {CatalogFeatureCollection} from '../src/analysis/catalog-geojson';

test('catalog reports the General G invalid count and keeps the join counts on repeat runs', async () => {
  const device = createNullWebGPUDevice();
  const binding = PLATFORM5_LISA_BINDINGS.find(
    entry => entry.id === 'global-join-counts-getis-ord'
  )!;
  const parameters = {
    valueProperty: 'value',
    neighborhood: 'distance-band',
    distanceBand: 1.5,
    coordinateSystem: 'planar'
  } as const;
  const add = vi.spyOn(GPUCommandGraph.prototype, 'add');
  // Only submission and readback are substituted. The contributor and graph wiring are real.
  const run = vi.spyOn(CatalogGpuSession.prototype, 'run').mockImplementation(() => {});
  const summary = new Float32Array(GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT.length).fill(NaN);
  const generalStatistic =
    GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT.getisOrdG + GPU_GLOBAL_SPATIAL_STATISTIC_FIELD.statistic;
  const floats = vi.spyOn(CatalogGpuSession.prototype, 'readFloat32').mockResolvedValue(summary);
  const integers = vi
    .spyOn(CatalogGpuSession.prototype, 'readUint32')
    .mockResolvedValue(Uint32Array.of(2, 2, 2));
  const scalar = vi
    .spyOn(CatalogGpuSession.prototype, 'readScalar')
    .mockResolvedValueOnce(2)
    .mockResolvedValueOnce(0);
  try {
    const runValues = (values: number[]) => {
      const features: CatalogFeatureCollection = {
        type: 'FeatureCollection',
        features: values.map((value, index) => ({
          geometry: {type: 'Point', coordinates: [index, 0]},
          properties: {value}
        }))
      };
      return binding.runGpu!({device}, {features}, parameters);
    };

    const negative = await runValues([-1, -2, 0, 0]);
    const diagnostic = {
      code: 'general-g-negative-values',
      severity: 'warning',
      count: 2,
      message: 'Getis-Ord General G requires nonnegative values. 2 rows have negative values.'
    };
    expect(negative.diagnostics).toEqual([diagnostic]);
    expect(negative.tables[0].columns['value']).toEqual([null, 1, 1, 1]);

    summary[generalStatistic] = 1;
    const nonnegative = await runValues([1, 2, 0, 0]);
    expect(nonnegative.diagnostics).toEqual([]);
    expect(nonnegative.tables[0].columns['value']).toEqual([1, 1, 1, 1]);
    expect(negative.diagnostics).toEqual([diagnostic]);
    expect(scalar.mock.calls.map(([output]) => output.buffer.id)).toEqual([
      'catalog-join-counts-invalid-count',
      'catalog-join-counts-invalid-count'
    ]);
    for (const [output] of scalar.mock.calls)
      expect(add).toHaveBeenCalledWith(
        expect.objectContaining({
          props: expect.objectContaining({
            output: expect.objectContaining({status: {invalidCount: output.view}})
          })
        })
      );
  } finally {
    for (const spy of [integers, floats, scalar, run, add]) spy.mockRestore();
    device.destroy();
  }
});

test.each([
  {
    probability: 0.05,
    significant: [1, 0, 0, 1],
    probabilities: [0.05, 0.9, NaN, 0.05],
    expected: [true, true, null, false]
  },
  {
    probability: 0.04,
    significant: [0, 1, 1, 0],
    probabilities: [0.04, 0.01, 0.01, 0.04],
    expected: [false, false, true, true]
  }
])('catalog preserves producer significance at p=$probability', async ({
  probability,
  significant,
  probabilities,
  expected
}) => {
  const device = createNullWebGPUDevice();
  const features: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [1, 2, 3, 4].map((value, index) => ({
      // Canonical x order is source rows [1,3,2,0]; publication must restore [0,1,2,3].
      geometry: {type: 'Point', coordinates: [[3, 0, 2, 1][index], 0]},
      properties: {value}
    }))
  };
  const add = vi.spyOn(GPUCommandGraph.prototype, 'add');
  // Only submission/readback are substituted. The contributor and graph wiring are real.
  const run = vi.spyOn(CatalogGpuSession.prototype, 'run').mockImplementation(() => {});
  const ineligibleCount = probabilities.filter(Number.isNaN).length;
  const scalar = vi
    .spyOn(CatalogGpuSession.prototype, 'readScalar')
    .mockImplementation(async output => {
      if (output.buffer.id === 'catalog-local-lisa-complete') return 1;
      if (output.buffer.id === 'catalog-local-lisa-ineligible-count') return ineligibleCount;
      return 0;
    });
  const floats = vi
    .spyOn(CatalogGpuSession.prototype, 'readFloat32')
    .mockImplementation(async output =>
      Float32Array.from(
        output.buffer.id.includes('pseudo-p-values') ? probabilities : [42, 43, 44, 45]
      )
    );
  const integers = vi
    .spyOn(CatalogGpuSession.prototype, 'readUint32')
    .mockImplementation(async output => {
      if (output.buffer.id === 'catalog-local-lisa-exceedances')
        return Uint32Array.from(probabilities, value =>
          Number.isNaN(value) ? GPU_LOCAL_PERMUTATION_NOT_TESTED : 1
        );
      expect(output.buffer.id).toBe('catalog-local-lisa-significant');
      return Uint32Array.from(significant);
    });
  try {
    const binding = PLATFORM5_LISA_BINDINGS.find(entry => entry.id === 'local-lisa-variants')!;
    const result = await binding.runGpu!(
      {device},
      {features},
      {
        variant: 'local-getis-ord-g',
        valueProperty: 'value',
        neighborhood: 'knn',
        neighborCount: 1,
        coordinateSystem: 'planar',
        permutations: probability === 0.05 ? 39 : 49,
        seed: 4,
        significance: probability
      }
    );
    // Exact rational expectations: 1/20 < float32(.05)=.05000000074505806,
    // while 1/25 > float32(.04)=.03999999910593033. Readback rounding cannot decide these.
    expect(result.tables[0].columns['p_value']).toEqual(
      [probabilities[3], probabilities[0], probabilities[2], probabilities[1]].map(value =>
        Number.isFinite(value) ? Math.fround(value) : null
      )
    );
    expect(result.tables[0].columns['significant']).toEqual(expected);
    expect(result.tables[0].columns['source_index']).toEqual([0, 1, 2, 3]);
    expect(result.tables[0].columns['statistic']).toEqual([45, 42, 44, 43]);
    expect(result.summary).toMatchObject({ineligibleCount});
    expect(integers).toHaveBeenCalledTimes(2);
    expect(add).toHaveBeenCalledWith(
      expect.objectContaining({
        props: expect.objectContaining({
          output: expect.objectContaining({
            significant: expect.anything(),
            status: expect.objectContaining({
              complete: expect.anything(),
              ineligibleCount: expect.anything()
            })
          })
        })
      })
    );
  } finally {
    for (const spy of [integers, floats, scalar, run, add]) spy.mockRestore();
    device.destroy();
  }
});
