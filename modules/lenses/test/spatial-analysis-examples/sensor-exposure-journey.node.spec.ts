// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/resources';
import {
  createSensorExposureFixture,
  SENSOR_EXPOSURE_ID
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sensor-exposure-journey/sensor-exposure-data';
import {declareSensorExposureJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sensor-exposure-journey/sensor-exposure-journey.compute';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/index';
import {predictSensorExposureOnCPU, summarizeSensorExposureOnCPU} from './sensor-exposure-oracle';
import referenceGrid from './sensor-exposure-reference-grid.json';

it('declares the complete journey with distinct input and scratch buffer IDs', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph<undefined>(device, {id: SENSOR_EXPOSURE_ID});
  const resources = new SpatialAnalysisResources(device, SENSOR_EXPOSURE_ID);
  try {
    const {outputBuffers} = declareSensorExposureJourney(graph, resources);
    expect(new Set(Object.values(outputBuffers)).size).toBe(16);
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('keeps the exact original instants on opposite sides of an Int64 word boundary', () => {
  const {observations, predictionTime, periodAxis, spatialContext, cells} =
    createSensorExposureFixture();
  expect(observations.map(({time}) => time)).toEqual([
    4294967298n,
    4294967297n,
    4294967296n,
    4294967295n,
    4294967294n,
    4294967295n
  ]);
  expect(predictionTime).toBe(4294967296n);
  expect(periodAxis).toEqual({kind: 'fixed', origin: 4294967294n, width: 4n, count: 2});
  expect(spatialContext).toMatchObject({
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters'
  });
  expect(cells[0].center).toEqual([50, 50]);
  expect(cells[15].center).toEqual([750, 150]);
});

it('derives the station-centre predictions from an exact two-observation system', () => {
  const predictions = predictSensorExposureOnCPU(createSensorExposureFixture());
  // The in-station correlation is 11/128. At the western station the two cross correlations
  // are 40/128 and 81/128, giving weights 4229/16263 and 9928/16263. East reverses the lags.
  expect(predictions[0].prediction).toBeCloseTo(10 + 136052 / 16263, 12);
  expect(predictions[4].prediction).toBeCloseTo(10 + 164004 / 16263, 12);
  expect(predictions[0].variance).toBeCloseTo(4 * (1 - 973328 / 2081664), 12);
  expect(predictions[4].variance).toBeCloseTo(predictions[0].variance, 12);
  expect(predictions.map(({neighborCount}) => neighborCount)).toEqual([
    2, 2, 4, 2, 2, 2, 2, 0, 2, 2, 4, 2, 2, 2, 2, 0
  ]);
  expect(predictions[7]).toEqual({prediction: NaN, variance: NaN, validity: 0, neighborCount: 0});
});

it('matches the frozen prediction and variance grid with an independent closed-form check', () => {
  const predictions = predictSensorExposureOnCPU(createSensorExposureFixture());
  expect(referenceGrid.cells).toHaveLength(predictions.length);
  for (const [index, cell] of referenceGrid.cells.entries()) {
    if (cell.prediction !== null && cell.variance !== null) {
      expect(predictions[index].prediction).toBeCloseTo(cell.prediction, 12);
      expect(predictions[index].variance).toBeCloseTo(cell.variance, 12);
    } else {
      expect(cell).toEqual({prediction: null, variance: null});
      expect(predictions[index].validity).toBe(0);
    }
  }
});

it('uses only covered population in the mean and in the population-weighted Gini', () => {
  const result = summarizeSensorExposureOnCPU(
    [
      {zone: 0, population: 1},
      {zone: 0, population: 3},
      {zone: 0, population: 100},
      {zone: 0, population: 0},
      {zone: 1, population: 2},
      {zone: 2, population: 10}
    ],
    [
      {prediction: 2, validity: 1},
      {prediction: 6, validity: 1},
      {prediction: 999, validity: 0},
      {prediction: 42, validity: 1},
      {prediction: 10, validity: 1},
      {prediction: NaN, validity: 0}
    ],
    3
  );
  expect(result.zones).toEqual([
    {totalPopulation: 104, coveredPopulation: 4, exposureSum: 20, mean: 5, validCount: 3},
    {totalPopulation: 2, coveredPopulation: 2, exposureSum: 20, mean: 10, validCount: 1},
    {totalPopulation: 10, coveredPopulation: 0, exposureSum: 0, mean: NaN, validCount: 0}
  ]);
  expect(result.count).toBe(2);
  expect(result.gini).toBeCloseTo(1 / 6, 14);
});
