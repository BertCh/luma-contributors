// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it, vi} from 'vitest';
import {GPUKriging} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import {prepareCuratedKrigingGpuSamples} from '../../src/curated/bindings/curated-kriging-with-diagnostics-gpu';
import {CatalogGpuSession} from '../../src/analysis/catalog-gpu-session';
import * as recipePreparation from '../../../analysis/src/gpu-spatial-analysis/recipes/prepared-recipe';
import {getCoreDefaultBuffer} from '../../../analysis/src/analysis-core/contracts/network-topology';
import {
  getCatalogBinding,
  normalizeCatalogParameters,
  runCatalogOperationAsync
} from '../../src/analysis/catalog-bindings';
import {createKeplerCuratedAnalysisSample} from '../../src/curated/curated-analysis-samples';
import {getKeplerCuratedAnalysis} from '../../src/curated/curated-analyses';
import {
  buildKeplerCuratedAnalysisRequest,
  createKeplerCuratedAnalysisMapping,
  updateKeplerCuratedAnalysisMapping
} from '../../src/curated/curated-analysis-mapping';
import {profileKeplerFeatureCollection} from '../../src/profile/dataset-profile';
import type {CatalogFeatureCollection} from '../../src/analysis/catalog-geojson';
import {
  prepareCuratedKriging,
  computeFrameEmpiricalVariogram,
  computeLeaveOneOut
} from '../../src/curated/bindings/curated-kriging-with-diagnostics-binding';
import {KRIGING_POINTS} from './curated-bindings-oracle-data';
import {
  getMaximumRelativeError,
  getNumbers,
  getResultTable,
  makePoints,
  recordBindingMargin,
  runCuratedBinding
} from './curated-bindings-test-support';

// Oracles: /usr/bin/python3 .typecheck/b1-oracles.py (KRIGING_POINTS): 40 planar points and a
// stated spherical variogram (nugget 0.2, partial sill 4, range 600). The oracle solves the
// ordinary kriging system [Gamma 1; 1' 0][lambda; mu] = [gamma0; 1] with numpy.linalg.solve over
// all 40 points (a neighbour count of 64 makes the binding's neighbourhood global), predicts
// sum(lambda z), the variance sum(lambda gamma0) + mu on the grid, and does the same for each
// point with that point removed (leave-one-out, no refit).

const ID = 'curated-kriging-with-diagnostics';
const STATED = {
  coordinateSystem: 'planar',
  variogram: 'stated',
  model: 'spherical',
  nugget: KRIGING_POINTS.nugget,
  sill: KRIGING_POINTS.sill,
  range: KRIGING_POINTS.range,
  cellSize: KRIGING_POINTS.cellSize,
  neighborCount: 64,
  valueProperty: 'z',
  maximumLag: KRIGING_POINTS.maximumLag,
  binCount: KRIGING_POINTS.binCount
};

function getPoints(): CatalogFeatureCollection {
  return makePoints(KRIGING_POINTS.x, KRIGING_POINTS.y, index => ({z: KRIGING_POINTS.z[index]}));
}

function relativeToScale(actual: readonly number[], expected: readonly number[]): number {
  // Relative to the larger of the value and one, so a near-zero variance does not dominate.
  let worst = 0;
  actual.forEach((value, index) => {
    worst = Math.max(
      worst,
      Math.abs(value - expected[index]) / Math.max(Math.abs(expected[index]), 1)
    );
  });
  return worst;
}

describe('curated-kriging-with-diagnostics against a direct NumPy solve of the kriging system', () => {
  const result = runCuratedBinding(ID, STATED, {points: getPoints()});

  it('predicts the value and the kriging variance of every grid cell to 1e-8', () => {
    const cells = getResultTable(result, 'kriging-cells');
    expect(cells.rowCount).toBe(KRIGING_POINTS.cells.length);
    const order = KRIGING_POINTS.cells.map(cell => cell.row * KRIGING_POINTS.columns + cell.column);
    expect(
      (cells.columns['row'] as number[]).map(
        (row, index) => row * KRIGING_POINTS.columns + (cells.columns['column'] as number[])[index]
      )
    ).toEqual(order);
    const valueError = relativeToScale(
      getNumbers(cells, 'value'),
      KRIGING_POINTS.cells.map(cell => cell.value)
    );
    const varianceError = relativeToScale(
      getNumbers(cells, 'variance'),
      KRIGING_POINTS.cells.map(cell => cell.variance)
    );
    recordBindingMargin('kriging grid value max error', valueError);
    recordBindingMargin('kriging grid variance max error', varianceError);
    expect(valueError).toBeLessThan(1e-8);
    expect(varianceError).toBeLessThan(1e-8);
  });

  it('gives leave-one-out predictions and variances equal to a refit-free NumPy computation to 1e-8', () => {
    const table = getResultTable(result, 'cross-validation');
    expect(table.rowCount).toBe(40);
    const predictionError = relativeToScale(
      getNumbers(table, 'predicted'),
      KRIGING_POINTS.loo.predicted
    );
    const varianceError = relativeToScale(
      getNumbers(table, 'kriging_variance'),
      KRIGING_POINTS.loo.variance
    );
    recordBindingMargin('kriging leave-one-out prediction max error', predictionError);
    recordBindingMargin('kriging leave-one-out variance max error', varianceError);
    expect(predictionError).toBeLessThan(1e-8);
    expect(varianceError).toBeLessThan(1e-8);
    // The error is predicted minus observed, and the standardised error divides by the kriging deviation.
    const errors = getNumbers(table, 'error');
    errors.forEach((error, index) =>
      expect(
        Math.abs(error - (KRIGING_POINTS.loo.predicted[index] - KRIGING_POINTS.z[index]))
      ).toBeLessThan(1e-8)
    );
    const standardized = getNumbers(table, 'standardized_error');
    standardized.forEach((value, index) =>
      expect(
        Math.abs(value - errors[index] / Math.sqrt(KRIGING_POINTS.loo.variance[index]))
      ).toBeLessThan(1e-7)
    );
  });

  it('reports the root mean square error, the mean error and the mean standardised error of the oracle', () => {
    const summary = result.summary;
    const expected = KRIGING_POINTS.summary;
    expect(Math.abs((summary['rootMeanSquareError'] as number) - expected.rmse)).toBeLessThan(1e-8);
    expect(Math.abs((summary['meanError'] as number) - expected.meanError)).toBeLessThan(1e-8);
    expect(
      Math.abs((summary['meanStandardizedError'] as number) - expected.meanStandardizedError)
    ).toBeLessThan(1e-7);
    expect(
      Math.abs(
        (summary['rootMeanSquareStandardizedError'] as number) - expected.rmsStandardizedError
      )
    ).toBeLessThan(1e-7);
    expect(
      Math.abs((summary['valueStandardDeviation'] as number) - expected.standardDeviation)
    ).toBeLessThan(1e-10);
    expect(summary['crossValidationCount']).toBe(40);
    expect(summary['model']).toBe('spherical');
  });

  it('publishes the empirical Matheron variogram of the oracle to 1e-10 and the model beside it', () => {
    const table = getResultTable(result, 'variogram');
    expect(table.rowCount).toBe(KRIGING_POINTS.empirical.length);
    expect(table.columns['bin']).toEqual(KRIGING_POINTS.empirical.map(entry => entry.bin));
    expect(table.columns['pair_count']).toEqual(
      KRIGING_POINTS.empirical.map(entry => entry.pairCount)
    );
    expect(
      getMaximumRelativeError(
        getNumbers(table, 'distance'),
        KRIGING_POINTS.empirical.map(entry => entry.distance)
      )
    ).toBeLessThan(1e-10);
    expect(
      getMaximumRelativeError(
        getNumbers(table, 'semivariance'),
        KRIGING_POINTS.empirical.map(entry => entry.semivariance)
      )
    ).toBeLessThan(1e-10);
    const distances = getNumbers(table, 'distance');
    const model = getNumbers(table, 'model_semivariance');
    model.forEach((value, index) => {
      const ratio = distances[index] / KRIGING_POINTS.range;
      const shape = ratio >= 1 ? 1 : 1.5 * ratio - 0.5 * ratio ** 3;
      expect(Math.abs(value - (KRIGING_POINTS.nugget + KRIGING_POINTS.sill * shape))).toBeLessThan(
        1e-12
      );
    });
  });
});

describe('computeFrameEmpiricalVariogram and computeLeaveOneOut', () => {
  it('bins pairs by distance, leaves empty bins NaN and counts each pair once', () => {
    const empirical = computeFrameEmpiricalVariogram(
      [0, 1, 2, 10],
      [0, 0, 0, 0],
      [0, 1, 4, 5],
      4,
      4
    );
    // Pairs within lag 4: (0,1) h=1 gamma .5; (0,2) h=2 gamma 8; (1,2) h=1 gamma 4.5; bins of width 1.
    expect(Array.from(empirical.pairCounts)).toEqual([0, 2, 1, 0]);
    expect(empirical.semivariances[1]).toBeCloseTo((0.5 + 4.5) / 2, 12);
    expect(empirical.distances[2]).toBeCloseTo(2, 12);
    expect(Number.isNaN(empirical.distances[0])).toBe(true);
    expect(Number.isNaN(empirical.semivariances[3])).toBe(true);
  });

  it('predicts a point from the others and reports a point with no neighbour in reach as failed', () => {
    const sample = {
      x: Float64Array.from([0, 10, 20, 1000]),
      y: new Float64Array(4),
      value: Float64Array.from([1, 2, 3, 100]),
      sourceIndex: Int32Array.from([0, 1, 2, 3]),
      partIndex: new Int32Array(4),
      count: 4,
      droppedCount: 0
    };
    const result = computeLeaveOneOut(sample, {
      model: 'spherical',
      nugget: 0,
      sill: 1,
      range: 50,
      neighborCount: 8,
      searchRadius: 100
    });
    expect(result.failedCount).toBe(1);
    expect(Number.isNaN(result.predicted[3])).toBe(true);
    expect(Number.isFinite(result.predicted[1])).toBe(true);
  });
});

describe('curated-kriging-with-diagnostics fitted variogram', () => {
  it('fits a model, and the grid and cross-validation then follow the oracle for the fitted parameters', () => {
    const result = runCuratedBinding(
      ID,
      {...STATED, variogram: 'fit', model: 'auto', nugget: 0, sill: 1, range: 1000},
      {points: getPoints()}
    );
    expect(['spherical', 'exponential', 'gaussian']).toContain(result.summary['model']);
    expect(result.summary['sill']).toBeGreaterThan(0);
    expect(result.summary['range']).toBeGreaterThan(0);
    expect(result.summary['fitCriterion']).toBeTypeOf('number');
    // Same data, the fitted parameters stated: the two runs must agree, so the fit only chooses parameters.
    const stated = runCuratedBinding(
      ID,
      {
        ...STATED,
        model: result.summary['model'],
        nugget: result.summary['nugget'],
        sill: result.summary['sill'],
        range: result.summary['range']
      },
      {points: getPoints()}
    );
    expect(stated.tables).toEqual(result.tables);
  });

  it('recovers the planted range and sill from a Gaussian-process sample within a generous band', () => {
    // 300 points of a planar field with exponential-like spatial correlation, built by smoothing white noise on a grid.
    const size = 18;
    const noise: number[][] = [];
    let state = 12345;
    const next = () => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 4294967296 - 0.5;
    };
    for (let row = 0; row < size + 8; row++)
      noise.push(Array.from({length: size + 8}, () => next() * 6));
    const xs: number[] = [];
    const ys: number[] = [];
    const zs: number[] = [];
    for (let row = 0; row < size; row++)
      for (let column = 0; column < size; column++) {
        let sum = 0;
        for (let dr = 0; dr < 5; dr++)
          for (let dc = 0; dc < 5; dc++) sum += noise[row + dr][column + dc];
        xs.push(column * 100);
        ys.push(row * 100);
        zs.push(sum + next() * 0.2);
      }
    const result = runCuratedBinding(
      ID,
      {
        coordinateSystem: 'planar',
        valueProperty: 'z',
        cellSize: 300,
        neighborCount: 12,
        binCount: 12
      },
      {points: makePoints(xs, ys, index => ({z: zs[index]}))}
    );
    // The smoothing window is 5 cells of 100 m, so correlation ends near 500 m.
    const range = result.summary['range'] as number;
    recordBindingMargin('kriging fitted range on the smoothed-noise field (m)', range);
    expect(range).toBeGreaterThan(250);
    expect(range).toBeLessThan(1500);
    expect(result.summary['rootMeanSquareError']).toBeLessThan(
      result.summary['valueStandardDeviation'] as number
    );
  });
});

describe('curated-kriging-with-diagnostics declared behaviour', () => {
  it('merges coincident samples to their mean, once, and says so', () => {
    const xs = [...KRIGING_POINTS.x, KRIGING_POINTS.x[0]];
    const ys = [...KRIGING_POINTS.y, KRIGING_POINTS.y[0]];
    const zs = [...KRIGING_POINTS.z, KRIGING_POINTS.z[0] + 2];
    const result = runCuratedBinding(ID, STATED, {
      points: makePoints(xs, ys, index => ({z: zs[index]}))
    });
    expect(result.diagnostics.find(item => item.code === 'coincident-samples')?.count).toBe(1);
    expect(result.summary['sampleCount']).toBe(40);
    // Every input feature has a row: the 40 locations and the merged sample, with a status.
    const table = getResultTable(result, 'cross-validation');
    expect(table.rowCount).toBe(41);
    expect(table.columns['status'][0]).toBe('analysed');
    expect(table.columns['status'][40]).toBe('merged-into-earlier-sample');
    expect(table.columns['location_sample_count'][0]).toBe(2);
    expect(Math.abs(Number(table.columns['observed'][0]) - (KRIGING_POINTS.z[0] + 1))).toBeLessThan(
      1e-12
    );
    expect(
      Math.abs(Number(table.columns['observed'][40]) - (KRIGING_POINTS.z[0] + 2))
    ).toBeLessThan(1e-12);
    expect(table.columns['predicted'][40]).toBe(table.columns['predicted'][0]);
    expect(table.columns['error'][40]).toBeNull();
  });

  it('skips features without a value, counted, and throws named errors for too few, constant and unfittable data', () => {
    const points = getPoints();
    points.features[0].properties = {z: 'x'};
    points.features[1].properties = {};
    const result = runCuratedBinding(ID, STATED, {points});
    expect(result.diagnostics.find(item => item.code === 'feature-dropped')?.count).toBe(2);
    expect(result.summary['sampleCount']).toBe(38);
    const few = makePoints([0, 1, 2, 3, 4, 5, 6], [0, 1, 0, 1, 0, 1, 0], index => ({z: index}));
    expect(() => runCuratedBinding(ID, {...STATED}, {points: few})).toThrow(
      /7 distinct sample locations; at least 8 are needed/
    );
    const constant = makePoints(KRIGING_POINTS.x, KRIGING_POINTS.y, () => ({z: 5}));
    expect(() =>
      runCuratedBinding(ID, {...STATED, variogram: 'fit', model: 'auto'}, {points: constant})
    ).toThrow(/the values of z are all equal, so no variogram can be fitted/);
    expect(() =>
      runCuratedBinding(
        ID,
        {...STATED, variogram: 'fit', model: 'auto', maximumLag: 1e-6},
        {points: getPoints()}
      )
    ).toThrow(/no variogram model could be fitted/);
    expect(() => runCuratedBinding(ID, {...STATED, model: 'auto'}, {points: getPoints()})).toThrow(
      /a stated variogram needs a model/
    );
    expect(() =>
      runCuratedBinding(ID, {...STATED, valueProperty: ''}, {points: getPoints()})
    ).toThrow(/parameter valueProperty must name a column/);
  });

  it('predicts with a stated variogram even when the values are constant, with zero errors', () => {
    const constant = makePoints(KRIGING_POINTS.x, KRIGING_POINTS.y, () => ({z: 5}));
    const result = runCuratedBinding(ID, STATED, {points: constant});
    expect(result.summary['rootMeanSquareError']).toBeLessThan(1e-9);
    expect(result.summary['valueStandardDeviation']).toBe(0);
  });

  it('throws a capacity error for too many cells and honours a search radius with nodata cells', () => {
    expect(() => runCuratedBinding(ID, {...STATED, cellSize: 4}, {points: getPoints()})).toThrow(
      /cells exceed the 40000/
    );
    const local = runCuratedBinding(ID, {...STATED, searchRadius: 150}, {points: getPoints()});
    const cells = getResultTable(local, 'kriging-cells');
    expect(cells.rowCount).toBeLessThan(KRIGING_POINTS.cells.length);
    const sampleCounts = getNumbers(cells, 'sample_count');
    expect(Math.min(...sampleCounts)).toBeGreaterThanOrEqual(1);
  });
});

it('keeps squared measurement units with a stated variogram whose sill differs from empirical variance', () => {
  const points = getPoints();
  const base = runCuratedBinding(ID, {...STATED, sill: 3, nugget: 0.1}, {points});
  const multiplier = 10;
  const scaled = runCuratedBinding(
    ID,
    {...STATED, sill: 3 * multiplier ** 2, nugget: 0.1 * multiplier ** 2},
    {
      points: {
        ...points,
        features: points.features.map(feature => ({
          ...feature,
          properties: {...feature.properties, z: Number(feature.properties?.['z']) * multiplier}
        }))
      }
    }
  );
  for (const tableId of ['kriging-cells', 'cross-validation']) {
    const baseTable = getResultTable(base, tableId);
    const scaledTable = getResultTable(scaled, tableId);
    const varianceColumn = tableId === 'kriging-cells' ? 'variance' : 'kriging_variance';
    const predictionColumn = tableId === 'kriging-cells' ? 'value' : 'predicted';
    baseTable.columns[varianceColumn].forEach((value, index) =>
      expect(Number(scaledTable.columns[varianceColumn][index])).toBeCloseTo(
        Number(value) * multiplier ** 2,
        8
      )
    );
    baseTable.columns[predictionColumn].forEach((value, index) =>
      expect(Number(scaledTable.columns[predictionColumn][index])).toBeCloseTo(
        Number(value) * multiplier,
        8
      )
    );
  }
});

it('AX-87: canonical sample order still stabilizes variogram accumulation after the tie fix', () => {
  const indices = Array.from({length: KRIGING_POINTS.x.length}, (_, index) => index);
  const evaluate = (order: number[]) =>
    computeFrameEmpiricalVariogram(
      order.map(index => KRIGING_POINTS.x[index]),
      order.map(index => KRIGING_POINTS.y[index]),
      order.map(index => KRIGING_POINTS.z[index]),
      KRIGING_POINTS.binCount,
      KRIGING_POINTS.maximumLag
    );
  const first = evaluate(indices);
  const reversed = evaluate([...indices].reverse());
  const distanceDelta = Math.max(
    ...Array.from(first.distances, (value, bin) =>
      Number.isFinite(value) ? Math.abs(value - reversed.distances[bin]) : 0
    )
  );
  const semivarianceDelta = Math.max(
    ...Array.from(first.semivariances, (value, bin) =>
      Number.isFinite(value) ? Math.abs(value - reversed.semivariances[bin]) : 0
    )
  );
  recordBindingMargin('AX-87 input-order variogram distance maximum absolute delta', distanceDelta);
  recordBindingMargin(
    'AX-87 input-order variogram semivariance maximum absolute delta',
    semivarianceDelta
  );
  expect(Math.max(distanceDelta, semivarianceDelta)).toBeGreaterThan(0);
  const canonicalize = (order: number[]) =>
    [...order].sort(
      (firstIndex, secondIndex) =>
        KRIGING_POINTS.x[firstIndex] - KRIGING_POINTS.x[secondIndex] ||
        KRIGING_POINTS.y[firstIndex] - KRIGING_POINTS.y[secondIndex]
    );
  expect(evaluate(canonicalize(indices))).toEqual(evaluate(canonicalize([...indices].reverse())));
});

describe('curated kriging GPU preparation and engine contract (no hardware execution)', () => {
  const binding = getCatalogBinding(ID)!;

  it('registers the real GPU runner while keeping the NumPy-qualified CPU reference', () => {
    expect(binding.engine).toBe('gpu-or-cpu');
    expect(binding.gpuContributorNames).toEqual(['GPUKriging']);
    expect(binding.runGpu).toBeTypeOf('function');
    expect(binding.run).toBeTypeOf('function');
  });

  it('maps the sample and an independently named and translated dataset into shared preparation', () => {
    const analysis = getKeplerCuratedAnalysis('kriging-with-diagnostics')!;
    const independent = getPoints();
    independent.features = independent.features.map((feature, index) => ({
      ...feature,
      id: `sensor-${index}`,
      geometry: {
        type: 'Point',
        coordinates: [KRIGING_POINTS.x[index] + 500000, KRIGING_POINTS.y[index] + 4000000]
      },
      properties: {temperature: KRIGING_POINTS.z[index]}
    }));
    const sample = createKeplerCuratedAnalysisSample('rain-gauges')[
      'points'
    ] as CatalogFeatureCollection;
    for (const [datasetId, points, column, coordinateSystem] of [
      ['gauges', sample, 'rainfall', 'EPSG:4326'],
      ['survey', independent, 'temperature', 'planar']
    ] as const) {
      const profiles = [
        profileKeplerFeatureCollection(points, {
          datasetId,
          label: datasetId,
          coordinateSystem,
          declarations: {rowSemantics: 'surface-samples', measurement: {[column]: 'amount'}}
        })
      ];
      let mapping = createKeplerCuratedAnalysisMapping(analysis, profiles);
      mapping = updateKeplerCuratedAnalysisMapping(
        mapping,
        {slot: 'points', datasetId},
        analysis,
        profiles
      );
      mapping = updateKeplerCuratedAnalysisMapping(
        mapping,
        {slot: 'points', role: 'value', columns: [column]},
        analysis,
        profiles
      );
      expect(mapping.ready).toBe(true);
      const request = buildKeplerCuratedAnalysisRequest(analysis, mapping, {
        parameterOverrides: {coordinateSystem, cellSize: 250}
      });
      expect(request.inputDatasetIds).toEqual({points: datasetId});
      expect(request.parameters['valueProperty']).toBe(column);
      const prepared = prepareCuratedKriging(
        {points},
        normalizeCatalogParameters(binding, request.parameters)
      );
      expect(prepared.sample.count).toBe(points.features.length);
      expect(prepared.settings.neighborCount).toBe(16);
      expect(prepared.fitCriterion).toBeTypeOf('number');
      expect(prepared.context.grid.columns * prepared.context.grid.rows).toBeLessThanOrEqual(40000);
    }
  });

  it('keeps the local 16-neighbour CPU oracle aligned with the independent NumPy fixture in the GPU spec', () => {
    const result = runCuratedBinding(ID, {...STATED, neighborCount: 16}, {points: getPoints()});
    const cells = getResultTable(result, 'kriging-cells');
    const validation = getResultTable(result, 'cross-validation');
    expect(Number(cells.columns['value'][0])).toBeCloseTo(12.384809982652644, 10);
    expect(Number(cells.columns['variance'][0])).toBeCloseTo(1.3259431828349366, 10);
    expect(Number(validation.columns['predicted'][0])).toBeCloseTo(11.072616026804125, 10);
    expect(Number(validation.columns['kriging_variance'][0])).toBeCloseTo(1.299387091712623, 10);
  });

  it('rejects GPU neighbour requests above 16 before allocation and exposes the CPU fallback reason', async () => {
    const device = createNullWebGPUDevice();
    const allocation = vi.spyOn(device, 'createBuffer');
    try {
      const parameters = normalizeCatalogParameters(binding, STATED);
      await expect(binding.runGpu!({device}, {points: getPoints()}, parameters)).rejects.toThrow(
        /curated-kriging-with-diagnostics.*neighborCount.*16/
      );
      expect(allocation).not.toHaveBeenCalled();
      const result = await runCatalogOperationAsync(
        binding,
        STATED,
        {points: getPoints()},
        {device}
      );
      expect(result.engine).toBe('cpu-reference');
      expect(result.dispatchedContributors).toEqual([]);
      expect(result.fallbackReason).toMatch(/neighborCount.*16/);
      expect(result.diagnostics.some(diagnostic => diagnostic.code === 'gpu-fallback')).toBe(true);
    } finally {
      allocation.mockRestore();
      device.destroy();
    }
  });

  for (const failureStage of ['submission', 'readback'] as const) {
    it(`constructs GPUKriging through the recipe and releases every buffer on ${failureStage} failure`, async () => {
      const device = createNullWebGPUDevice();
      const createBuffer = device.createBuffer.bind(device);
      const destroyChecks: Array<() => void> = [];
      const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
        const buffer = createBuffer(properties);
        const destroy = vi.spyOn(buffer, 'destroy');
        destroyChecks.push(() => expect(destroy).toHaveBeenCalledOnce());
        return buffer;
      });
      const dispatch = vi.spyOn(GPUKriging.prototype, 'getCommandNodes');
      let submittedSession: CatalogGpuSession | undefined;
      const submission = vi.spyOn(CatalogGpuSession.prototype, 'run').mockImplementation(function (
        this: CatalogGpuSession
      ) {
        submittedSession = this;
        if (failureStage === 'submission') throw new Error('injected submission failure');
      });
      const readback = vi
        .spyOn(CatalogGpuSession.prototype, 'readFloat32')
        .mockRejectedValue(new Error('injected readback failure'));
      const scalar = vi.spyOn(CatalogGpuSession.prototype, 'readScalar').mockResolvedValue(0);
      try {
        const parameters = normalizeCatalogParameters(binding, {...STATED, neighborCount: 16});
        await expect(binding.runGpu!({device}, {points: getPoints()}, parameters)).rejects.toThrow(
          `injected ${failureStage} failure`
        );
        // Preparation expands on a separate graph before the committed contributor expands.
        // There must still be exactly one expansion on the graph submitted by this session.
        expect(dispatch).toHaveBeenCalledTimes(2);
        const [preflightGraph, committedGraph] = dispatch.mock.calls.map(([graph]) => graph);
        expect(preflightGraph).not.toBe(committedGraph);
        expect(preflightGraph.device).toBe(device);
        expect(committedGraph).toBe(submittedSession?.graph);
        expect(
          dispatch.mock.calls.filter(([graph]) => graph === submittedSession?.graph)
        ).toHaveLength(1);
        expect(submission).toHaveBeenCalledOnce();
        expect(destroyChecks.length).toBeGreaterThan(10);
        for (const check of destroyChecks) check();
      } finally {
        scalar.mockRestore();
        readback.mockRestore();
        submission.mockRestore();
        dispatch.mockRestore();
        allocation.mockRestore();
        device.destroy();
      }
    });
  }
});

it.each([
  'fitted rain gauges',
  'stated projected measurements'
] as const)('prepared kriging preserves the single-declaration uploads and caller plan for %s', async fixture => {
  const binding = getCatalogBinding(ID)!;
  const fitted = fixture === 'fitted rain gauges';
  const points = fitted
    ? (createKeplerCuratedAnalysisSample('rain-gauges')['points'] as CatalogFeatureCollection)
    : makePoints(
        KRIGING_POINTS.x.map(value => value + 500000),
        KRIGING_POINTS.y.map(value => value + 4000000),
        index => ({temperature: KRIGING_POINTS.z[index]})
      );
  const parameters = normalizeCatalogParameters(
    binding,
    fitted
      ? {coordinateSystem: 'EPSG:4326', cellSize: 250, neighborCount: 16, valueProperty: 'rainfall'}
      : {...STATED, cellSize: 200, neighborCount: 16, valueProperty: 'temperature'}
  );
  async function capturePlan(prepare: boolean) {
    const device = createNullWebGPUDevice();
    const uploads = new Map<object, number[]>();
    const originalInputs = new Map<string, object>();
    const parameterUploadChecks: (() => void)[] = [];
    const allocate = device.createBuffer.bind(device);
    vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
      const buffer = allocate(properties);
      if (properties instanceof ArrayBuffer || ArrayBuffer.isView(properties)) return buffer;
      if (properties.data && properties.id && !originalInputs.has(properties.id))
        originalInputs.set(properties.id, buffer);
      if (properties.data && ArrayBuffer.isView(properties.data))
        uploads.set(
          buffer,
          Array.from(
            new Uint8Array(
              properties.data.buffer,
              properties.data.byteOffset,
              properties.data.byteLength
            )
          )
        );
      if (properties.id === `${ID}-parameters`) {
        const write = vi.spyOn(buffer, 'write');
        parameterUploadChecks.push(() => expect(write).not.toHaveBeenCalled());
      }
      return buffer;
    });
    if (!prepare)
      vi.spyOn(recipePreparation, 'addPreparedRecipe').mockImplementation((graph, props, declare) =>
        declare(graph, props)
      );
    const expansion = vi.spyOn(GPUKriging.prototype, 'getCommandNodes');
    let submittedSession: CatalogGpuSession | undefined;
    vi.spyOn(CatalogGpuSession.prototype, 'run').mockImplementation(function (
      this: CatalogGpuSession
    ) {
      submittedSession = this;
      throw new Error('inspect before submission');
    });
    function describeView(view: GraphDataView | undefined) {
      return view
        ? {
            id: view.buffer.id,
            format: view.format,
            length: view.length,
            byteOffset: view.byteOffset,
            byteStride: view.byteStride,
            rowByteLength: view.rowByteLength
          }
        : null;
    }
    function describeInput(view: GraphDataView, name: string) {
      const buffer = getCoreDefaultBuffer(view.buffer.defaultBuffer!);
      expect(buffer).toBe(originalInputs.get(`${ID}-${name}`));
      const bytes = uploads.get(buffer);
      expect(bytes).toBeDefined();
      return {view: describeView(view), bytes};
    }
    try {
      await expect(binding.runGpu!({device}, {points}, parameters)).rejects.toThrow(
        'inspect before submission'
      );
      const plans = expansion.mock.calls.map(([graph], index) => {
        const contributor = expansion.mock.contexts[index] as GPUKriging;
        const props = contributor.props;
        return {
          caller: graph === submittedSession?.graph,
          plan: {
            id: contributor.id,
            maximumNeighborCount: contributor.maximumNeighborCount,
            cellCount: contributor.cellCount,
            estimatedCommandNodeCount: contributor.estimatedCommandNodeCount,
            spatialContext: {...contributor.spatialContext},
            grid: {...props.grid, affine: [...props.grid.affine]},
            indexGridSize: [...props.indexGridSize],
            indexBounds: [...props.indexBounds],
            invocationTileSize: props.invocationTileSize,
            positions: describeInput(props.positions, 'positions'),
            values: describeInput(props.values, 'observed'),
            parameters: describeInput(props.parameters, 'parameters'),
            mask: describeView(props.mask),
            output: {
              values: describeView(props.output.values),
              variance: describeView(props.output.variance),
              prediction: describeView(props.output.crossValidationPrediction),
              predictionVariance: describeView(props.output.crossValidationVariance),
              invalidCount: describeView(props.output.status?.invalidCount),
              unresolvedCount: describeView(props.output.status?.unresolvedCount)
            }
          }
        };
      });
      expect(submittedSession).toBeDefined();
      expect(parameterUploadChecks).toHaveLength(1);
      for (const check of parameterUploadChecks) check();
      return plans;
    } finally {
      vi.restoreAllMocks();
      device.destroy();
    }
  }
  const single = await capturePlan(false);
  const prepared = await capturePlan(true);
  expect(single).toHaveLength(1);
  expect(single[0].caller).toBe(true);
  expect(prepared.map(value => value.caller)).toEqual([false, true]);
  expect(prepared[0].plan).toStrictEqual(single[0].plan);
  expect(prepared[1].plan).toStrictEqual(single[0].plan);
});

describe('review regressions: float32 kriging input conversion', () => {
  const binding = getCatalogBinding(ID)!;
  const locations = [
    [0, 0],
    [0.5, 0.5],
    [1.5, 0.5],
    [2.5, 0.5],
    [0, 2],
    [1, 3],
    [3, 2],
    [2, 3]
  ];
  const parameters = {
    coordinateSystem: 'planar',
    valueProperty: 'z',
    variogram: 'stated',
    model: 'spherical',
    nugget: 0,
    sill: 1,
    range: 10,
    neighborCount: 8,
    cellSize: 1
  };
  const makeMeasurements = (values: number[], coordinates = locations) =>
    makePoints(
      coordinates.map(position => position[0]),
      coordinates.map(position => position[1]),
      index => ({z: values[index]})
    );

  it('finding 1: preserves small measurements beside a first measurement of 1e8', () => {
    const points = makeMeasurements([1e8, 1, 2, 3, 4, 5, 6, 7]);
    const prepared = prepareCuratedKriging(
      {points},
      normalizeCatalogParameters(binding, parameters)
    );
    const packed = prepareCuratedKrigingGpuSamples(prepared.sample, 1);
    expect(packed.valueOrigin).toBe(0);
    expect(Array.from(packed.sampleValues, value => value + packed.valueOrigin)).toEqual(
      Array.from(prepared.sample.value)
    );
    // The same exact grid hits that previously reconstructed as zero remain the measurements.
    const result = runCuratedBinding(ID, parameters, {points});
    const cells = getResultTable(result, 'kriging-cells');
    expect(Number(cells.columns['value'][0])).toBeCloseTo(1, 5);
    expect(Number(cells.columns['variance'][0])).toBeLessThan(1e-12);
  });

  it('finding 1: retains small variation in a field with a common large measurement baseline', () => {
    const points = makeMeasurements([
      1e9 + 1,
      1e9 + 2,
      1e9 + 3,
      1e9 + 4,
      1e9 + 5,
      1e9 + 6,
      1e9 + 7,
      1e9 + 8
    ]);
    const prepared = prepareCuratedKriging(
      {points},
      normalizeCatalogParameters(binding, parameters)
    );
    const packed = prepareCuratedKrigingGpuSamples(prepared.sample, 1);
    expect(packed.valueOrigin).toBe(1e9 + 1);
    expect(Array.from(packed.sampleValues, value => value + packed.valueOrigin)).toEqual(
      Array.from(prepared.sample.value)
    );
  });

  it('finding 1: falls back visibly before allocation when no measurement origin fits float32', async () => {
    const points = makeMeasurements([1e40, 1, 2, 3, 4, 5, 6, 7]);
    const device = createNullWebGPUDevice();
    const allocation = vi.spyOn(device, 'createBuffer');
    try {
      await expect(
        binding.runGpu!({device}, {points}, normalizeCatalogParameters(binding, parameters))
      ).rejects.toThrow(
        /curated-kriging-with-diagnostics: valueProperty.*round-trip.*float32.*0.000001/
      );
      const result = await runCatalogOperationAsync(binding, parameters, {points}, {device});
      expect(result.engine).toBe('cpu-reference');
      expect(result.dispatchedContributors).toEqual([]);
      expect(result.fallbackReason).toMatch(/valueProperty.*round-trip.*float32/);
      expect(
        result.diagnostics.find(diagnostic => diagnostic.code === 'gpu-fallback')?.message
      ).toMatch(/round-trip/);
      expect(allocation).not.toHaveBeenCalled();
    } finally {
      allocation.mockRestore();
      device.destroy();
    }
  });

  it('finding 2: rejects newly coincident float32 locations and preserves the CPU exact hit and positive leave-one-out variance', async () => {
    const coordinates = [
      [0, 0],
      [0.5, 0.5],
      [0.50000001, 0.5],
      [1.5, 0.5],
      [2.5, 0.5],
      [0, 2],
      [1, 3],
      [3, 2]
    ];
    const points = makeMeasurements([0, 1, 3, 2, 3, 4, 5, 6], coordinates);
    const settings = {...parameters, nugget: 1};
    const prepared = prepareCuratedKriging({points}, normalizeCatalogParameters(binding, settings));
    expect(prepared.sample.count).toBe(8);
    expect(
      prepared.context.diagnostics.some(diagnostic => diagnostic.code === 'coincident-samples')
    ).toBe(false);
    const device = createNullWebGPUDevice();
    const allocation = vi.spyOn(device, 'createBuffer');
    try {
      await expect(
        binding.runGpu!({device}, {points}, normalizeCatalogParameters(binding, settings))
      ).rejects.toThrow(/curated-kriging-with-diagnostics: points.*distinct.*collide in float32/);
      const result = await runCatalogOperationAsync(binding, settings, {points}, {device});
      expect(result.engine).toBe('cpu-reference');
      expect(result.dispatchedContributors).toEqual([]);
      expect(result.fallbackReason).toMatch(/distinct.*collide in float32/);
      expect(
        result.diagnostics.find(diagnostic => diagnostic.code === 'gpu-fallback')?.message
      ).toMatch(/collide in float32/);
      expect(Number(getResultTable(result, 'kriging-cells').columns['value'][0])).toBeCloseTo(1, 8);
      expect(
        Number(getResultTable(result, 'cross-validation').columns['kriging_variance'][1])
      ).toBeGreaterThan(0);
      expect(allocation).not.toHaveBeenCalled();
    } finally {
      allocation.mockRestore();
      device.destroy();
    }
  });

  it('finding 2: permits rounded x coordinates when y still distinguishes the locations', () => {
    const coordinates = [
      [0, 0],
      [0.5, 0.5],
      [0.50000001, 1],
      [1.5, 0.5],
      [2.5, 0.5],
      [0, 2],
      [1, 3],
      [3, 2]
    ];
    const points = makeMeasurements([0, 1, 3, 2, 3, 4, 5, 6], coordinates);
    const prepared = prepareCuratedKriging(
      {points},
      normalizeCatalogParameters(binding, parameters)
    );
    expect(() => prepareCuratedKrigingGpuSamples(prepared.sample, 1)).not.toThrow();
  });
});

it('curated GPU kriging keeps invalid cells, unresolved cells and validation failures distinct', async () => {
  // Hand-worked status fixture: two invalid cells, one unresolved cell, and three failed
  // leave-one-out predictions. The remaining 37 of the 40 observations are valid.
  const binding = getCatalogBinding(ID)!;
  const points = getPoints();
  points.features.forEach((feature, index) => {
    feature.properties = {z: index + 1};
  });
  const parameters = normalizeCatalogParameters(binding, {
    ...STATED,
    nugget: 0,
    sill: 1,
    neighborCount: 16
  });
  const prepared = prepareCuratedKriging({points}, parameters);
  const device = createNullWebGPUDevice();
  vi.spyOn(CatalogGpuSession.prototype, 'run').mockImplementation(() => {});
  vi.spyOn(CatalogGpuSession.prototype, 'readFloat32').mockImplementation(async output => {
    const values = new Float32Array(output.length);
    const name = output.buffer.id;
    if (name.endsWith('-predictions')) {
      for (let index = 0; index < output.length; index++)
        values[index] = prepared.sample.value[index] + 2;
    } else if (name.endsWith('-prediction-variance') || name.endsWith('-variance')) values.fill(4);
    else if (name.endsWith('-values')) values.fill(10);
    // Three omitted cell rows (two invalid, one unresolved), and three failed validation rows.
    if (
      ['-predictions', '-prediction-variance', '-values', '-variance'].some(suffix =>
        name.endsWith(suffix)
      )
    )
      values.fill(NaN, 0, 3);
    // Recipe residual is observed - predicted = -2; its variance is 4.
    if (name.endsWith('-bias')) values[0] = -2;
    if (name.endsWith('-mean-absolute-error') || name.endsWith('-root-mean-squared-error'))
      values[0] = 2;
    return values;
  });
  vi.spyOn(CatalogGpuSession.prototype, 'readScalar').mockImplementation(async output => {
    const name = output.buffer.id;
    if (name.endsWith('-kriging-invalidCount')) return 2;
    if (name.endsWith('-kriging-uncertainCount')) return 1;
    if (name.endsWith('-validation-summary-invalidCount')) return 3;
    if (name.endsWith('-valid-count') || name.endsWith('-standardized-count')) return 37;
    return 0;
  });
  try {
    const result = await binding.runGpu!({device}, {points}, parameters);
    const invalid = result.diagnostics.find(item => item.code === 'insufficient-kriging-neighbors');
    const unresolved = result.diagnostics.find(item => item.code === 'singular-kriging-system');
    expect(invalid?.count).toBe(2);
    expect(invalid?.message).toMatch(/lack of data or invalid settings/);
    expect(unresolved?.count).toBe(1);
    expect(unresolved?.message).toMatch(/ill-conditioned/);
    expect(unresolved?.message).toMatch(/materially negative variance/);
    expect(result.diagnostics.find(item => item.code === 'leave-one-out-failed')?.count).toBe(3);
    expect(result.summary['gpuInvalidCellCount']).toBe(2);
    expect(result.summary['gpuUnresolvedCellCount']).toBe(1);
    expect(result.summary['gpuInvalidValidationCount']).toBe(3);
    // A direct GPU binding returns tables before the catalog adds its execution envelope.
    const cells = getResultTable(result, 'kriging-cells');
    const validation = getResultTable(result, 'cross-validation');
    const grid = prepared.context.grid;
    expect(cells.rowCount).toBe(grid.columns * grid.rows - 3);
    expect(validation.rowCount).toBe(40);
    expect(
      Array.from(validation.columns['predicted']).filter(value => value === null)
    ).toHaveLength(3);
    expect(Array.from(validation.columns['error']).filter(value => value === null)).toHaveLength(3);
    expect(
      Array.from(validation.columns['kriging_variance']).filter(value => value === null)
    ).toHaveLength(3);
    const standardized = Array.from(validation.columns['standardized_error']);
    expect(standardized.filter(value => value !== null)).toHaveLength(37);
    for (const value of standardized.filter(value => value !== null)) {
      expect(Number.isFinite(value)).toBe(true);
      expect(value).toBe(1); // Error 2 divided by standard deviation sqrt(4).
    }
    expect(Array.from(cells.columns['value'])).toEqual(Array(cells.rowCount).fill(10));
    expect(Array.from(cells.columns['variance'])).toEqual(Array(cells.rowCount).fill(4));
    expect(result.summary['meanError']).toBe(2);
    expect(result.summary['rootMeanSquareError']).toBe(2);
    for (let row = 0; row < validation.rowCount; row++) {
      const predicted = validation.columns['predicted'][row];
      const error = validation.columns['error'][row];
      const variance = validation.columns['kriging_variance'][row];
      if (predicted === null) {
        expect(error).toBeNull();
        expect(variance).toBeNull();
      } else {
        expect(Number.isFinite(predicted)).toBe(true);
        expect(predicted).toBe(Number(validation.columns['observed'][row]) + 2);
        expect(error).toBe(2);
        expect(variance).toBe(4);
      }
    }
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('B3: CPU kriging fallback counts twelve empty cells separately from eight validation failures', async () => {
  // Centers are (column+0.5,row+0.5) on a 4x3 grid, and every sample has integer
  // coordinates. Their minimum distance sqrt(0.5) exceeds search radius 0.1.
  // Eight distinct samples are at least 1 apart, so all eight leave-one-out solves fail.
  const points = makePoints([0, 1, 2, 3, 0, 1, 2, 3], [0, 0, 0, 0, 2, 2, 2, 2], index => ({
    z: index + 1
  }));
  const device = createNullWebGPUDevice();
  try {
    const binding = getCatalogBinding(ID)!;
    const result = await runCatalogOperationAsync(
      binding,
      {...STATED, cellSize: 1, searchRadius: 0.1, neighborCount: 20},
      {points},
      {device}
    );
    expect(result.engine).toBe('cpu-reference');
    expect(result.fallbackReason).toMatch(/neighborCount.*16/);
    expect(getResultTable(result, 'kriging-cells').rowCount).toBe(0);
    const validation = getResultTable(result, 'cross-validation');
    expect(validation.rowCount).toBe(8);
    expect(Array.from(validation.columns['predicted'])).toEqual(Array(8).fill(null));
    expect(
      result.diagnostics.find(item => item.code === 'insufficient-kriging-neighbors')?.count
    ).toBe(12);
    expect(result.diagnostics.find(item => item.code === 'leave-one-out-failed')?.count).toBe(8);
    expect(result.diagnostics.some(item => item.code === 'singular-kriging-system')).toBe(false);
  } finally {
    device.destroy();
  }
});
