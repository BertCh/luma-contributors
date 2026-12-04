// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createGraphBufferImporter,
  submitGraph
} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/resources';
import {addSensorPredictionExtraction} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sensor-exposure-journey/sensor-exposure-handoffs';
import {runSensorExposureJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sensor-exposure-journey/sensor-exposure-journey.compute';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {predictSensorExposureOnCPU, summarizeSensorExposureOnCPU} from './sensor-exposure-oracle';
import referenceGrid from './sensor-exposure-reference-grid.json';

it('takes exact station rows through kriging, covered-population means and between-zone Gini', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {fixture, stations, prediction, zones, inequality} = await runSensorExposureJourney(device);

  if (import.meta.env['VITE_SENSOR_EXPOSURE_GSTAT_CAPTURE'] === '1') {
    // biome-ignore lint/suspicious/noConsole: capture supplies the exact GPU values to the R oracle.
    console.info(
      `SENSOR_EXPOSURE_GSTAT ${prediction.values.join(',')} ${prediction.variance.join(',')}`
    );
  }

  expect([...stations.rowSlots]).toEqual([3, 0, 0xffffffff, 2, 0, 0xffffffff]);
  expect([...stations.validity]).toEqual([1, 0, 1, 1]);
  expect([...stations.validCount]).toEqual([2, 0, 1, 1]);
  expect(stations.status.invalidCount).toBe(1);
  expect(stations.values[0]).toBeCloseTo(18, 5);
  expect(stations.values[1]).toBeNaN();
  expect(stations.values[2]).toBeCloseTo(18, 5);
  expect(stations.values[3]).toBeCloseTo(30, 5);
  expect([...stations.relativeTimes]).toEqual([4, 3, 2, 1, 0, 1]);
  expect(stations.relativeTemporalContext).toMatchObject({
    encoding: 'float32-relative',
    epoch: 4294967294n,
    unit: 'second'
  });

  const expected = predictSensorExposureOnCPU(fixture);
  expect([...prediction.validity]).toEqual(expected.map(cell => cell.validity));
  expect([...prediction.status]).toEqual(expected.map(cell => (cell.validity ? 0 : 1)));
  expect(prediction.neighborCount).toBeInstanceOf(Float32Array);
  expect([...prediction.neighborCount]).toEqual(expected.map(cell => cell.neighborCount));
  expect(referenceGrid.cells).toHaveLength(prediction.values.length);
  for (const [index, cell] of referenceGrid.cells.entries()) {
    if (cell.prediction !== null && cell.variance !== null) {
      expect(Math.abs(prediction.values[index] - cell.prediction)).toBeLessThan(5e-5);
      expect(Math.abs(prediction.variance[index] - cell.variance)).toBeLessThan(1e-5);
    } else {
      expect(cell.prediction).toBeNull();
      expect(cell.variance).toBeNull();
      expect(prediction.values[index]).toBeNaN();
      expect(prediction.variance[index]).toBeNaN();
    }
  }

  const expectedZonal = summarizeSensorExposureOnCPU(
    fixture.cells,
    expected,
    fixture.zoneNames.length
  );
  expect([...zones.totalPopulation]).toEqual([120, 240, 130, 120]);
  expect([...zones.coveredPopulation]).toEqual([120, 240, 50, 0]);
  expect([...zones.validCount]).toEqual([6, 6, 2, 0]);
  for (const [zone, expectedZone] of expectedZonal.zones.entries()) {
    expect(zones.totalPopulation[zone]).toBe(expectedZone.totalPopulation);
    expect(zones.coveredPopulation[zone]).toBe(expectedZone.coveredPopulation);
    if (expectedZone.coveredPopulation === 0) {
      expect(zones.mean[zone]).toBeNaN();
    } else {
      expect(Math.abs(zones.mean[zone] - expectedZone.mean)).toBeLessThan(5e-5);
    }
  }
  expect(inequality.count).toBe(3);
  expect(inequality.count).toBe(expectedZonal.count);
  expect(Math.abs(inequality.gini - expectedZonal.gini)).toBeLessThan(5e-6);
}, 120_000);

it('requires both a successful solve and a finite prediction at the zonal handoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const id = 'sensor-exposure-extraction-test';
  const resources = new SpatialAnalysisResources(device, id);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id});
    const borrow = createGraphBufferImporter(graph);
    const status = Uint32Array.of(2, 0, 0, 0, 0);
    const krigingRows = Float32Array.of(
      12,
      1,
      1,
      2,
      Infinity,
      1,
      1,
      2,
      30,
      1,
      1,
      2,
      -Infinity,
      1,
      1,
      2,
      NaN,
      1,
      1,
      2
    );
    const values = resources.createBuffer('values', status.byteLength);
    const validity = resources.createBuffer('validity', status.byteLength);
    addSensorPredictionExtraction(
      graph,
      borrow(resources.createBuffer('kriging-rows', krigingRows), 'float32x4'),
      borrow(resources.createBuffer('kriging-status', status), 'uint32'),
      borrow(values, 'float32'),
      borrow(validity, 'uint32')
    );
    submitGraph(device, resources.track(await graph.compileAsync()));
    const [readValues, readValidity] = await Promise.all([
      readPackedBuffer(values, 0, 'float32', status.length),
      readPackedBuffer(validity, 0, 'uint32', status.length)
    ]);
    expect([...readValues]).toEqual([NaN, NaN, 30, NaN, NaN]);
    expect([...readValidity]).toEqual([0, 0, 1, 0, 0]);
  } finally {
    resources.destroy();
  }
}, 120_000);
