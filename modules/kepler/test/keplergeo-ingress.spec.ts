// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../analysis/src/testing/require-test-device';
import {parseCatalogFeatureCollection} from '../src/analysis/catalog-geojson';
import {runGeometryMeasures} from '../src/analysis/catalog-geometry';
import {runGpuGeometryMeasures} from '../src/analysis/catalog-gpu-geometry';
import {INGRESS_FEATURES, INGRESS_MEASURES} from './keplergeo-ingress-reference';

test('WebGPU geometry measures keep the loaded row order, holes, parts and nulls', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const collection = parseCatalogFeatureCollection(JSON.stringify(INGRESS_FEATURES));
  const cpu = runGeometryMeasures(collection, 'planar');
  const gpu = await runGpuGeometryMeasures({device}, collection, 'planar');
  const {length, ...exactMeasures} = INGRESS_MEASURES;
  for (const [name, expected] of Object.entries(exactMeasures)) {
    expect(cpu.tables[0].columns[name], name).toEqual(expected);
    expect(gpu.tables[0].columns[name], name).toEqual(expected);
  }
  expect(cpu.tables[0].columns['length']).toEqual(length);
  const gpuLengths = gpu.tables[0].columns['length'];
  expect(gpuLengths).toHaveLength(length.length);
  for (const [row, expected] of length.entries()) {
    if (expected === null) expect(gpuLengths[row]).toBeNull();
    else expect(gpuLengths[row]).toBeCloseTo(expected, 4);
  }
  const expectedGeometry = INGRESS_FEATURES.features.map(({geometry}) =>
    geometry === null ? null : JSON.stringify(geometry)
  );
  for (const output of [cpu, gpu]) {
    expect(output.tables[0].columns['geometry']).toEqual(expectedGeometry);
    expect(output.diagnostics.filter(diagnostic => diagnostic.code === 'empty-geometry')).toEqual([
      {
        code: 'empty-geometry',
        severity: 'warning',
        count: 2,
        message: 'Features without coordinates have null measures.'
      }
    ]);
  }
});
