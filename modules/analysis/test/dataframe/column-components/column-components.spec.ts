// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUColumnCorrelation} from '../../../src/dataframe-analysis/column-components/gpu-column-correlation';
import {GPUColumnPCA} from '../../../src/dataframe-analysis/column-components/gpu-column-pca';
import {
  GPUSpatialKMeans,
  getGPUSpatialKMeansParameterValues
} from '../../../src/gpu-spatial-analysis/spatial-clustering/gpu-spatial-kmeans';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {
  type ColumnScene,
  computeCompleteCaseCovariance,
  computePairwiseCorrelation,
  NUMPY_REFERENCE,
  NUMPY_SCENE,
  PAIRWISE_SCENE,
  projectColumnScores,
  REPEATED_SCENE,
  sumLoadingOuterProducts
} from './column-components-oracle';

function expectClose(
  actual: readonly number[],
  expected: readonly number[],
  absolute = 2e-5,
  relative = 2e-5
): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, reference] of expected.entries()) {
    const value = actual[index];
    if (Number.isNaN(reference)) {
      expect(value, `at ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(value), `at ${index}`).toBe(true);
      expect(Math.abs(value - reference), `at ${index}`).toBeLessThanOrEqual(
        absolute + relative * Math.abs(reference)
      );
    }
  }
}

function createFixture(
  device: Device,
  scene: ColumnScene,
  componentCount = scene.columnCount,
  maximumIterations?: number,
  cluster = false
) {
  const {columnCount} = scene;
  const rowCount = scene.values.length / columnCount;
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  try {
    const graph = new GPUCommandGraph(device);
    const square = columnCount ** 2;
    const atEndIfEmpty = <Format extends 'float32' | 'uint32'>(view: GraphDataView<Format>) =>
      view.length === 0
        ? graph.createDataView(view.buffer, {
            format: view.format,
            length: 0,
            byteOffset: view.buffer.byteLength
          })
        : view;
    const input = (name: string, data: Float32Array | Uint32Array) => {
      const buffer =
        data.length > 0 ? createInputBuffer(device, data) : createOutputBuffer(device, 0);
      return [name, track(buffer)] as const;
    };
    const values = atEndIfEmpty(
      importGraphBuffer(graph, ...input('values', scene.values), 'float32', scene.values.length)
    );
    const maskBuffer = scene.mask ? input('mask', scene.mask) : undefined;
    const mask = maskBuffer
      ? atEndIfEmpty(importGraphBuffer(graph, ...maskBuffer, 'uint32', scene.values.length))
      : undefined;
    const scalar = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const buffer = track(createOutputBuffer(device, length));
      if (rowCount === 0) buffer.write(new Uint32Array(Math.max(length, 1)).fill(17));
      return {
        view: atEndIfEmpty(importGraphBuffer(graph, name, buffer, format, length)),
        read: (count = length) =>
          format === 'uint32' ? readUint32(buffer, count) : readFloat32(buffer, count)
      };
    };
    const correlation = scalar('correlation', 'float32', square);
    const pairCounts = scalar('pair-counts', 'uint32', square);
    const pairValidity = scalar('pair-validity', 'uint32', square);
    graph.add(
      new GPUColumnCorrelation({
        columnCount,
        values,
        mask,
        output: {
          correlation: correlation.view,
          pairCounts: pairCounts.view,
          validity: pairValidity.view
        }
      })
    );

    const covariance = scalar('covariance', 'float32', square);
    const mean = scalar('mean', 'float32', columnCount);
    const eigenvalues = scalar('eigenvalues', 'float32', componentCount);
    const loadings = scalar('loadings', 'float32', componentCount * columnCount);
    const explainedVarianceRatio = scalar('ratio', 'float32', componentCount);
    const rowValidity = scalar('row-validity', 'uint32', rowCount);
    const sourceRows = scalar('source-rows', 'uint32', rowCount);
    const validCount = scalar('valid-count', 'uint32', 1);
    const fitValidity = scalar('fit-validity', 'uint32', 1);
    const complete = scalar('complete', 'uint32', 1);
    const converged = scalar('converged', 'uint32', 1);
    const iterationLimitReached = scalar('limited', 'uint32', 1);
    const iterationCount = scalar('iterations', 'uint32', 1);

    // Use a nonzero logical offset inside the binding, including for the float32x2 consumer.
    const scoresBuffer = track(createOutputBuffer(device, rowCount * componentCount + 2));
    scoresBuffer.write(Float32Array.of(81, 82));
    const scoresHandle = graph.importBuffer(
      {
        id: 'scores',
        byteLength: scoresBuffer.byteLength,
        usage: scoresBuffer.usage
      },
      scoresBuffer
    );
    const scores = graph.createDataView(scoresHandle, {
      format: 'float32',
      length: rowCount * componentCount,
      byteOffset: 8
    });
    const packedPairs =
      componentCount === 2
        ? graph.createDataView(scoresHandle, {
            format: 'float32x2',
            length: rowCount,
            byteOffset: 8
          })
        : undefined;
    graph.add(
      new GPUColumnPCA({
        columnCount,
        componentCount,
        values,
        mask,
        maximumIterations,
        output: {
          covariance: covariance.view,
          mean: mean.view,
          eigenvalues: eigenvalues.view,
          loadings: loadings.view,
          explainedVarianceRatio: explainedVarianceRatio.view,
          scores: packedPairs ?? scores,
          validity: rowValidity.view,
          sourceRows: sourceRows.view,
          validCount: validCount.view,
          status: {
            validity: fitValidity.view,
            complete: complete.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            iterationCount: iterationCount.view
          }
        }
      })
    );
    const labels = cluster ? scalar('labels', 'uint32', rowCount) : undefined;
    if (labels && packedPairs) {
      const centers = track(createOutputBuffer(device, 4));
      const parameterValues = getGPUSpatialKMeansParameterValues({seed: 1, tolerance: 0});
      const parameters = track(createInputBuffer(device, parameterValues));
      graph.add(
        new GPUSpatialKMeans({
          positions: packedPairs,
          clusterCount: 2,
          initialization: 'first-valid',
          maximumIterations: 3,
          parameters: importGraphBuffer(
            graph,
            'k-means-parameters',
            parameters,
            'uint32',
            parameterValues.length
          ),
          output: {
            centers: importGraphBuffer(graph, 'centers', centers, 'float32x2', 2),
            labels: labels.view
          }
        })
      );
    }
    const compiled = graph.compile();
    return {
      async run(replay: {mask?: Uint32Array; values?: Buffer} = {}) {
        if (replay.mask) maskBuffer?.[1].write(replay.mask);
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {
          parameters: undefined,
          buffers: replay.values ? {values: replay.values} : undefined
        });
        device.submit(encoder.finish());
        const scoreWords = await readFloat32(scoresBuffer, rowCount * componentCount + 2);
        expect(scoreWords.slice(0, 2)).toEqual([81, 82]);
        if (rowCount === 0) {
          expect(await rowValidity.read(1)).toEqual([17]);
          expect(await sourceRows.read(1)).toEqual([17]);
        }
        return {
          correlation: await correlation.read(),
          pairCounts: await pairCounts.read(),
          pairValidity: await pairValidity.read(),
          covariance: await covariance.read(),
          mean: await mean.read(),
          eigenvalues: await eigenvalues.read(),
          loadings: await loadings.read(),
          explainedVarianceRatio: await explainedVarianceRatio.read(),
          scores: scoreWords.slice(2),
          validity: rowCount > 0 ? await rowValidity.read() : [],
          sourceRows: rowCount > 0 ? await sourceRows.read() : [],
          validCount: (await validCount.read())[0],
          status: {
            validity: (await fitValidity.read())[0],
            complete: (await complete.read())[0],
            converged: (await converged.read())[0],
            iterationLimitReached: (await iterationLimitReached.read())[0],
            iterationCount: (await iterationCount.read())[0]
          },
          labels: await labels?.read()
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

type ColumnGPUResult = Awaited<ReturnType<ReturnType<typeof createFixture>['run']>>;

function expectPearson(scene: ColumnScene, result: ColumnGPUResult): void {
  const oracle = computePairwiseCorrelation(scene);
  expect(result.pairCounts).toEqual(oracle.pairCounts);
  expect(result.pairValidity).toEqual(oracle.validity);
  expectClose(result.correlation, oracle.correlation);
}

function expectCompleteCaseFit(scene: ColumnScene, result: ColumnGPUResult): void {
  const oracle = computeCompleteCaseCovariance(scene);
  expect(result.validCount).toBe(oracle.completeRows.length);
  expect(result.sourceRows).toEqual(oracle.sourceRows);
  expect(result.validity).toEqual(oracle.validity);
  expectClose(result.mean, oracle.mean);
  expectClose(result.covariance, oracle.covariance);
  expectClose(
    result.scores,
    projectColumnScores(scene, oracle.mean, result.loadings, oracle.validity)
  );
  if (result.eigenvalues.length === scene.columnCount && oracle.completeRows.length >= 2) {
    const matrixScale = Math.max(1, ...oracle.covariance.map(Math.abs));
    expectClose(
      sumLoadingOuterProducts(result.loadings, result.eigenvalues, scene.columnCount),
      oracle.covariance,
      4e-6 * matrixScale,
      5e-5
    );
  }
}

it('uses pair-specific counts even when there is no complete case', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, PAIRWISE_SCENE);
  try {
    const result = await fixture.run();
    expectPearson(PAIRWISE_SCENE, result);
    expectCompleteCaseFit(PAIRWISE_SCENE, result);
    expect(result.status).toEqual({
      validity: 0,
      complete: 0,
      converged: 0,
      iterationLimitReached: 0,
      iterationCount: 0
    });
    expectClose(result.eigenvalues, [NaN, NaN, NaN, NaN]);
  } finally {
    fixture.destroy();
  }
});

it('matches NumPy covariance, eigenpairs and scores; rewrites results across mask replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, NUMPY_SCENE);
  try {
    const result = await fixture.run();
    expectPearson(NUMPY_SCENE, result);
    expectCompleteCaseFit(NUMPY_SCENE, result);
    expectClose(result.mean, NUMPY_REFERENCE.mean);
    expectClose(result.covariance, NUMPY_REFERENCE.covariance);
    expectClose(result.eigenvalues, NUMPY_REFERENCE.eigenvalues);
    expectClose(result.loadings, NUMPY_REFERENCE.loadings);
    expectClose(
      result.explainedVarianceRatio,
      NUMPY_REFERENCE.eigenvalues.map(value => value / 15.3)
    );
    expectClose(
      result.scores,
      projectColumnScores(
        NUMPY_SCENE,
        NUMPY_REFERENCE.mean,
        NUMPY_REFERENCE.loadings,
        result.validity
      )
    );
    expect(result.status).toMatchObject({
      validity: 1,
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });
    expect(result.status.iterationCount).toBeGreaterThan(0);

    const mask = new Uint32Array(NUMPY_SCENE.values.length);
    mask.fill(1, 0, 4);
    const replay = await fixture.run({mask});
    expectPearson({...NUMPY_SCENE, mask}, replay);
    expectCompleteCaseFit({...NUMPY_SCENE, mask}, replay);
    expect(replay.status).toEqual({
      validity: 0,
      complete: 0,
      converged: 0,
      iterationLimitReached: 0,
      iterationCount: 0
    });
    expectClose(replay.loadings, new Array(16).fill(NaN));
    expectClose(replay.explainedVarianceRatio, new Array(4).fill(NaN));
    expect(await fixture.run({mask: NUMPY_SCENE.mask})).toEqual(result);
  } finally {
    fixture.destroy();
  }
});

it('preserves the repeated-eigenvalue subspace in a two-component score view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, REPEATED_SCENE, 2);
  try {
    const result = await fixture.run();
    expectCompleteCaseFit(REPEATED_SCENE, result);
    expect(result.status.complete).toBe(1);
    expectClose(result.eigenvalues, [1.5, 1.5]);
    expectClose(result.explainedVarianceRatio, [0.5, 0.5]);
    expectClose(sumLoadingOuterProducts(result.loadings, [1, 1], 3), [
      2 / 3,
      -1 / 3,
      -1 / 3,
      -1 / 3,
      2 / 3,
      -1 / 3,
      -1 / 3,
      -1 / 3,
      2 / 3
    ]);
    expectClose(sumLoadingOuterProducts(result.loadings, result.eigenvalues, 3), result.covariance);
  } finally {
    fixture.destroy();
  }
});

it('converges the second component even when the first column dominates the matrix norm', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: ColumnScene = {
    columnCount: 3,
    values: Float32Array.of(8192, 0, 0, -8192, 0, 0, 0, 1, 1, 0, -1, -1)
  };
  const fixture = createFixture(device, scene, 2);
  try {
    const result = await fixture.run();
    expect(result.status).toMatchObject({
      validity: 1,
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });
    expect(result.status.iterationCount).toBeGreaterThan(0);
    expectClose(result.eigenvalues, [(2 * 8192 ** 2) / 3, 4 / 3]);
    const secondLoading = result.loadings.slice(3);
    const sign = secondLoading[1] < 0 ? -1 : 1;
    expectClose(
      secondLoading.map(value => sign * value),
      [0, Math.SQRT1_2, Math.SQRT1_2]
    );
    expectClose(
      result.scores.filter((value, index) => index % 2 === 1).map(value => sign * value),
      [0, 0, Math.SQRT2, -Math.SQRT2]
    );
  } finally {
    fixture.destroy();
  }
});

it('withholds certification when a weak block survives the shared sweep stopping test', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dominant = 2 ** 60;
  const weak = 2 ** -40;
  const fixture = createFixture(
    device,
    {
      columnCount: 3,
      values: Float32Array.of(dominant, 0, 0, -dominant, 0, 0, 0, weak, weak, 0, -weak, -weak)
    },
    2
  );
  try {
    const result = await fixture.run();
    expect(result.status.validity).toBe(1);
    expect(result.status.complete).toBe(result.status.converged);
    if (result.status.complete) {
      // A more accurate shared sweep can legitimately resolve the block in the future.
      expectClose([result.eigenvalues[1]], [(4 * weak ** 2) / 3], 0, 2e-5);
      const secondLoading = result.loadings.slice(3);
      const sign = secondLoading[1] < 0 ? -1 : 1;
      expectClose(
        secondLoading.map(value => sign * value),
        [0, Math.SQRT1_2, Math.SQRT1_2]
      );
    } else {
      expect(result.status.iterationLimitReached).toBe(0);
      expect(result.status.iterationCount).toBe(0);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves a small mixed-sign mean in the public mean and in scores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const {values, mean} of [
    {values: Float32Array.of(16777216, -16777215), mean: 0.5},
    {values: Float32Array.of(16777216, -16777215, 0), mean: Math.fround(1 / 3)}
  ]) {
    const fixture = createFixture(device, {columnCount: 1, values});
    try {
      const result = await fixture.run();
      expect(result.status.complete).toBe(1);
      expect(result.mean).toEqual([mean]);
      expect(result.loadings).toEqual([1]);
      if (values.length === 3) expectClose([result.scores[2]], [-1 / 3], 1e-7, 0);
    } finally {
      fixture.destroy();
    }
  }
});

it('feeds PCA scores directly into k-means across input rebindings and keeps masked rows in place', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: ColumnScene = {
    columnCount: 2,
    values: Float32Array.of(0, 0, 4, 0, 99, 0, 0, 0, 4, 0),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 0, 1, 1, 1, 1)
  };
  const fixture = createFixture(device, scene, 2, undefined, true);
  try {
    const result = await fixture.run();
    expectPearson(scene, result);
    expectCompleteCaseFit(scene, result);
    expect(result.labels).toEqual([0, 1, 0xffffffff, 0, 1]);
    expect(result.validity).toEqual([1, 1, 0, 1, 1]);
    expect(result.sourceRows).toEqual([0, 1, 2, 3, 4]);

    // Replace only the physical values buffer. Both statistics must see the new
    // values, and clustering must consume the new scores without a host copy.
    const changed = {...scene, values: Float32Array.of(5, 2, 1, 6, 99, 0, 1, 6, 5, 2)};
    const replacement = createInputBuffer(device, changed.values);
    try {
      const rebound = await fixture.run({values: replacement});
      expectPearson(changed, rebound);
      expectCompleteCaseFit(changed, rebound);
      expect(rebound.status.complete).toBe(1);
      expect(rebound.labels).toEqual([0, 1, 0xffffffff, 1, 0]);
      expect(await fixture.run({values: replacement})).toEqual(rebound);
      expect(await fixture.run()).toEqual(result);
    } finally {
      replacement.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('merges uneven tiles and preserves variance at a large column offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 2061;
  const values = new Float32Array(rowCount * 3);
  const mask = new Uint32Array(values.length).fill(1);
  for (let row = 0; row < rowCount; row++) {
    const start = 3 * row;
    values[start] = 2 ** 28 + 32 * (row % 7);
    values[start + 1] = 2 * (row % 7) + (row % 5);
    values[start + 2] = (row % 13) - 6;
    if (row >= 128 && row < 256) mask.fill(0, start, start + 3);
    if (row % 5 === 0) mask[start + 1] = 0;
    if (row % 11 === 0) values[start + 2] = NaN;
  }
  const scene: ColumnScene = {values, mask, columnCount: 3};
  const fixture = createFixture(device, scene);
  try {
    const result = await fixture.run();
    expect(result.status.complete).toBe(1);
    expectPearson(scene, result);
    expectCompleteCaseFit(scene, result);
    const roundedMean = Math.fround(computeCompleteCaseCovariance(scene).mean[0]);
    const float32UlpAtColumnOffset = 2 ** (28 - 23);
    expectClose([result.mean[0]], [roundedMean], float32UlpAtColumnOffset, 0);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes a zero sweep budget, a constant fit and an overflowing covariance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const limited = createFixture(device, REPEATED_SCENE, 2, 0);
  try {
    const result = await limited.run();
    expectCompleteCaseFit(REPEATED_SCENE, result);
    expect(result.status).toEqual({
      validity: 1,
      complete: 0,
      converged: 0,
      iterationLimitReached: 1,
      iterationCount: 0
    });
    expectClose(result.eigenvalues, [1, 1]);
    const axes = [result.loadings.slice(0, 3), result.loadings.slice(3)].map(loading => {
      const axis = loading.findIndex(value => value > 0.5);
      expect(axis).toBeGreaterThanOrEqual(0);
      expectClose(
        loading,
        [0, 1, 2].map(column => Number(column === axis))
      );
      return axis;
    });
    expect(new Set(axes).size).toBe(2);
    const expectedScores = [0, 1, 2].flatMap(row =>
      axes.map(axis => REPEATED_SCENE.values[3 * row + axis])
    );
    expectClose(result.scores, expectedScores);
    const squaredScoreNorms = [0, 1, 2].map(
      row => result.scores[2 * row] ** 2 + result.scores[2 * row + 1] ** 2
    );
    expectClose(
      squaredScoreNorms.sort((first, second) => first - second),
      [1, 1, 2]
    );
  } finally {
    limited.destroy();
  }
  const constant: ColumnScene = {columnCount: 1, values: Float32Array.of(-3, -3)};
  const constantFixture = createFixture(device, constant, 1, 0);
  try {
    const result = await constantFixture.run();
    expectCompleteCaseFit(constant, result);
    expectPearson(constant, result);
    expect(result.status).toEqual({
      validity: 1,
      complete: 1,
      converged: 1,
      iterationLimitReached: 0,
      iterationCount: 0
    });
    expect(result.loadings).toEqual([1]);
    expect(result.explainedVarianceRatio).toEqual([0]);
  } finally {
    constantFixture.destroy();
  }
  const huge = 2 ** 126;
  const extreme: ColumnScene = {columnCount: 2, values: Float32Array.of(-huge, huge, huge, -huge)};
  const extremeFixture = createFixture(device, extreme);
  try {
    const result = await extremeFixture.run();
    expectPearson(extreme, result);
    expect(result.pairCounts).toEqual([2, 2, 2, 2]);
    expect(result.pairValidity).toEqual([1, 1, 1, 1]);
    expectClose(result.correlation, [1, -1, -1, 1]);
    expect(result.validCount).toBe(2);
    expectClose(result.mean, [0, 0]);
    expectClose(result.covariance, [NaN, NaN, NaN, NaN]);
    expectClose(result.scores, [NaN, NaN, NaN, NaN]);
    expect(result.validity).toEqual([0, 0]);
    expect(result.status).toEqual({
      validity: 0,
      complete: 0,
      converged: 0,
      iterationLimitReached: 0,
      iterationCount: 0
    });
  } finally {
    extremeFixture.destroy();
  }
});

it('publishes empty results without touching backing storage of zero-row end slices', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: ColumnScene = {
    columnCount: 2,
    values: new Float32Array(0),
    mask: new Uint32Array(0)
  };
  const fixture = createFixture(device, scene);
  try {
    const result = await fixture.run();
    expectPearson(scene, result);
    expectCompleteCaseFit(scene, result);
    expectClose(result.eigenvalues, [NaN, NaN]);
    expectClose(result.loadings, [NaN, NaN, NaN, NaN]);
    expectClose(result.explainedVarianceRatio, [NaN, NaN]);
    expect(result.status).toEqual({
      validity: 0,
      complete: 0,
      converged: 0,
      iterationLimitReached: 0,
      iterationCount: 0
    });
  } finally {
    fixture.destroy();
  }
});
