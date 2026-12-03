// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPURasterEmbeddingAnomaly,
  getGPURasterEmbeddingAnomalyParameterValues
} from '../../../src/raster-analysis/embedding-anomaly/index';
import {GPURasterEmbeddingCovariance} from '../../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-covariance';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {createEmbeddingScaleHarness} from '../raster-embeddings/embedding-scale-test-utils';
import {
  getDistantBandReferenceFixture,
  getMahalanobisReference,
  getNearestLabelReference,
  getSingularSchurReferenceFixture,
  getWideEuclideanReferenceFixture,
  NON_POSITIVE_DEFINITE_COVARIANCES
} from './embedding-anomaly-reference';

function expectFloatRows(actual: number[], expected: readonly number[], precision = 5): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(actual[index]).toBeCloseTo(value, precision);
    }
  }
}

function createModelStatus(harness: ReturnType<typeof createEmbeddingScaleHarness>) {
  const validity = harness.packed('model-validity', 'uint32', [17]);
  const notPositiveDefinite = harness.packed('model-not-positive-definite', 'uint32', [17]);
  return {
    views: {validity: validity.view, notPositiveDefinite: notPositiveDefinite.view},
    async expectStatus(expected: {modelValidity: number; notPositiveDefinite: number}) {
      expect(await validity.read()).toEqual([expected.modelValidity]);
      expect(await notPositiveDefinite.read()).toEqual([expected.notPositiveDefinite]);
    }
  };
}

it('scores correlated vectors in uneven chunks, writes the chi-square tail, and resets invalid models on replay', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const chunkLengths = [2, 3];
  const pixelValues = [1, 1, 3, 2, 3, 0, 2, 2, NaN, 2];
  const meanValues = [1, 1];
  const covarianceValues = [4, 2, 2, 3];
  const maskValues = [1, 1, 1, 0, 1];
  const vectors = harness.rows('pixels', 'float32', chunkLengths, 2);
  vectors.write(pixelValues);
  const mask = harness.rows('mask', 'uint32', chunkLengths);
  mask.write(maskValues);
  const mean = harness.packed('mean', 'float32', meanValues);
  const covariance = harness.packed('covariance', 'float32', covarianceValues);
  const parameters = harness.packed('ridge-parameters', 'float32', [0]);
  const distance = harness.rows('distance', 'float32', chunkLengths);
  const validity = harness.rows('validity', 'uint32', chunkLengths);
  const pValue = harness.rows('p-value', 'float32', chunkLengths);
  const status = createModelStatus(harness);
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 5,
      dimensions: 2,
      vectors: vectors.view,
      mask: mask.view,
      model: {
        method: 'mahalanobis',
        mean: mean.view,
        covariance: covariance.view,
        parameters: parameters.view
      },
      output: {
        distance: distance.view,
        validity: validity.view,
        pValue: pValue.view,
        status: status.views
      }
    })
  );
  const compiled = harness.graph.compile();
  try {
    for (const [matrix, ridge] of [
      [covarianceValues, 0],
      [[1, 1, 1, 1], 0],
      [[1, 1, 1, 1], 1],
      [[4, 0, 2, 3], 0],
      [[4, NaN, 2, 3], 0],
      [covarianceValues, -1],
      [covarianceValues, 0]
    ] as const) {
      covariance.write(matrix);
      parameters.write(
        ridge < 0
          ? [ridge]
          : Array.from(getGPURasterEmbeddingAnomalyParameterValues({ridgeLambda: ridge}))
      );
      submitGraph(device, compiled);
      const expected = getMahalanobisReference(pixelValues, meanValues, matrix, ridge, maskValues);
      expectFloatRows(await distance.read(), expected.distance);
      expect(await validity.read()).toEqual(
        expected.distance.map(value => (Number.isFinite(value) ? 1 : 0))
      );
      // Chi-square(2) has survival function exp(-d²/2); the ridge case checks the computed
      // reference tail, without making any claim that it is a calibrated null probability.
      expectFloatRows(
        await pValue.read(),
        expected.distance.map(value => Math.exp((-value * value) / 2))
      );
      await status.expectStatus(expected);
    }
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it('consumes the existing GPU covariance in the same graph and regularizes a rank-one model', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const training = harness.packed('training', 'float32', [0, 0, 2, 2]);
  const pixelValues = [1, 1, 3, 1];
  const vectors = harness.packed('pixels', 'float32', pixelValues);
  const mean = harness.packed('mean', 'float32', [NaN, NaN]);
  const covariance = harness.packed('covariance', 'float32', [NaN, NaN, NaN, NaN]);
  const parameters = harness.packed('ridge-parameters', 'float32', [0]);
  const distance = harness.packed('distance', 'float32', [17, 17]);
  const validity = harness.packed('validity', 'uint32', [17, 17]);
  const status = createModelStatus(harness);
  harness.graph.add(
    new GPURasterEmbeddingCovariance({
      pixelCount: 2,
      dimensions: 2,
      vectors: training.view,
      output: {mean: mean.view, covariance: covariance.view}
    })
  );
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 2,
      dimensions: 2,
      vectors: vectors.view,
      model: {
        method: 'mahalanobis',
        mean: mean.view,
        covariance: covariance.view,
        parameters: parameters.view
      },
      output: {distance: distance.view, validity: validity.view, status: status.views}
    })
  );
  const compiled = harness.graph.compile();
  try {
    for (const ridge of [0, 1]) {
      parameters.write([ridge]);
      submitGraph(device, compiled);
      expectFloatRows(await mean.read(), [1, 1]);
      expectFloatRows(await covariance.read(), [2, 2, 2, 2]);
      const expected = getMahalanobisReference(pixelValues, [1, 1], [2, 2, 2, 2], ridge);
      await status.expectStatus(expected);
      expectFloatRows(await distance.read(), expected.distance);
      expect(await validity.read()).toEqual(ridge === 0 ? [0, 0] : [1, 1]);
    }
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it('preserves correlations between widely separated bands', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const fixture = getDistantBandReferenceFixture();
  const distance = harness.packed('distance', 'float32', [17, 17]);
  const validity = harness.packed('validity', 'uint32', [17, 17]);
  const status = createModelStatus(harness);
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 2,
      dimensions: fixture.dimensions,
      vectors: harness.packed('pixels', 'float32', fixture.vectors).view,
      model: {
        method: 'mahalanobis',
        mean: harness.packed('mean', 'float32', fixture.mean).view,
        covariance: harness.packed('covariance', 'float32', fixture.covariance).view
      },
      output: {distance: distance.view, validity: validity.view, status: status.views}
    })
  );
  const compiled = harness.graph.compile();
  try {
    submitGraph(device, compiled);
    const expected = getMahalanobisReference(fixture.vectors, fixture.mean, fixture.covariance);
    expectFloatRows(await distance.read(), expected.distance);
    expect(await validity.read()).toEqual([1, 1]);
    await status.expectStatus(expected);
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it.each([
  'euclidean',
  'cosine'
] as const)('finds nearest %s label with lowest index on ties and clears missing results on replay', async metric => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const chunkLengths = [2, 4];
  const pixelValues = [2, 2, 0, 0, 0, 1, -1, -1, NaN, 0, 2, 2];
  const labelValues = [NaN, 0, 2, 0, 0, 2, 0, 0];
  const maskValues = [1, 1, 1, 1, 1, 0];
  const vectors = harness.rows('pixels', 'float32', chunkLengths, 2);
  vectors.write(pixelValues);
  const mask = harness.rows('mask', 'uint32', chunkLengths);
  mask.write(maskValues);
  const labelVectors = harness.packed('labels', 'float32', labelValues);
  const distance = harness.rows('distance', 'float32', chunkLengths);
  const validity = harness.rows('validity', 'uint32', chunkLengths);
  const nearestLabelIndex = harness.rows('nearest-label-index', 'uint32', chunkLengths);
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 6,
      dimensions: 2,
      vectors: vectors.view,
      mask: mask.view,
      model: {method: 'nearest-label', labelCount: 4, labelVectors: labelVectors.view, metric},
      output: {
        distance: distance.view,
        validity: validity.view,
        nearestLabelIndex: nearestLabelIndex.view
      }
    })
  );
  const compiled = harness.graph.compile();
  try {
    for (const labels of [labelValues, new Array<number>(labelValues.length).fill(NaN)]) {
      labelVectors.write(labels);
      submitGraph(device, compiled);
      const expected = getNearestLabelReference(pixelValues, 2, labels, metric, maskValues);
      expectFloatRows(await distance.read(), expected.distance);
      expect(await nearestLabelIndex.read()).toEqual(expected.nearestLabelIndex);
      expect(await validity.read()).toEqual(
        expected.distance.map(value => (Number.isFinite(value) ? 1 : 0))
      );
    }
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it('keeps all 32 half-ULP Schur terms and clears singular results across ridge replay', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const fixture = getSingularSchurReferenceFixture();
  const parameters = harness.packed('ridge-parameters', 'float32', [0]);
  const distance = harness.packed('distance', 'float32', [17, 17]);
  const validity = harness.packed('validity', 'uint32', [17, 17]);
  const pValue = harness.packed('p-value', 'float32', [17, 17]);
  const status = createModelStatus(harness);
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 2,
      dimensions: fixture.dimensions,
      vectors: harness.packed('pixels', 'float32', fixture.vectors).view,
      model: {
        method: 'mahalanobis',
        mean: harness.packed('mean', 'float32', fixture.mean).view,
        covariance: harness.packed('covariance', 'float32', fixture.covariance).view,
        parameters: parameters.view
      },
      output: {
        distance: distance.view,
        validity: validity.view,
        pValue: pValue.view,
        status: status.views
      }
    })
  );
  const compiled = harness.graph.compile();
  try {
    for (const ridge of [0, 0.25, 0]) {
      parameters.write([ridge]);
      submitGraph(device, compiled);
      const expected = getMahalanobisReference(
        fixture.vectors,
        fixture.mean,
        fixture.covariance,
        ridge
      );
      await status.expectStatus(expected);
      expectFloatRows(await distance.read(), expected.distance);
      expect(await validity.read()).toEqual(ridge === 0 ? [0, 0] : [1, 1]);
      const probability = await pValue.read();
      if (ridge === 0) {
        expect(probability).toEqual([NaN, NaN]);
      } else {
        expect(probability[0]).toBe(1);
        expect(Number.isFinite(probability[1])).toBe(true);
      }
    }
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it.each([
  ...NON_POSITIVE_DEFINITE_COVARIANCES.map(fixture => ({
    ...fixture,
    mean: [0, 0],
    vectors: [0, 1],
    ridge: 0,
    expectedDistance: NaN,
    expectedPValue: NaN
  })),
  {
    name: 'a sub-ULP ridge on a rank-one covariance',
    mean: [0, 0],
    covariance: [1, 1, 1, 1],
    vectors: [0, 1],
    ridge: 2 ** -25,
    expectedDistance: 4096,
    expectedPValue: 0
  },
  {
    name: 'range of the centered pixel',
    mean: [-(2 ** 127)],
    covariance: [4],
    vectors: [2 ** 127],
    ridge: 0,
    expectedDistance: 2 ** 127,
    expectedPValue: 0
  },
  {
    name: 'range of the regularized diagonal',
    mean: [0],
    covariance: [2 ** 127],
    vectors: [2 ** 64],
    ridge: 2 ** 127,
    expectedDistance: 1,
    expectedPValue: 0.31731050786291415
  },
  {
    name: 'small positive pivot',
    mean: [0, 0],
    covariance: [1, 1, 1, 1 + 2 ** -22],
    vectors: [0, 1],
    ridge: 0,
    expectedDistance: 2048,
    expectedPValue: 0
  },
  {
    name: 'four degrees of freedom',
    mean: [0, 0, 0, 0],
    covariance: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    vectors: [2, 0, 0, 0],
    ridge: 0,
    expectedDistance: 2,
    expectedPValue: 3 * Math.exp(-2)
  }
])('scores Mahalanobis with $name and publishes the expected status', async fixture => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const distance = harness.packed('distance', 'float32', [17]);
  const validity = harness.packed('validity', 'uint32', [17]);
  const pValue = harness.packed('p-value', 'float32', [17]);
  const status = createModelStatus(harness);
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 1,
      dimensions: fixture.mean.length,
      vectors: harness.packed('pixels', 'float32', fixture.vectors).view,
      model: {
        method: 'mahalanobis',
        mean: harness.packed('mean', 'float32', fixture.mean).view,
        covariance: harness.packed('covariance', 'float32', fixture.covariance).view,
        parameters: harness.packed('ridge-parameters', 'float32', [fixture.ridge]).view
      },
      output: {
        distance: distance.view,
        validity: validity.view,
        pValue: pValue.view,
        status: status.views
      }
    })
  );
  const compiled = harness.graph.compile();
  try {
    submitGraph(device, compiled);
    const expected = getMahalanobisReference(
      fixture.vectors,
      fixture.mean,
      fixture.covariance,
      fixture.ridge
    );
    const valid = Number.isFinite(fixture.expectedDistance);
    await status.expectStatus({modelValidity: Number(valid), notPositiveDefinite: Number(!valid)});
    expect(await validity.read()).toEqual([Number(valid)]);
    expect(await distance.read()).toEqual([fixture.expectedDistance]);
    expect(expected.distance.map(Math.fround)).toEqual([fixture.expectedDistance]);
    expectFloatRows(await pValue.read(), [fixture.expectedPValue]);
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it.each([
  {
    name: 'the accumulation of 1,023 half-ULP squares',
    metric: 'euclidean',
    ...getWideEuclideanReferenceFixture(),
    winner: 1
  },
  {
    name: 'equal rounded Euclidean distances with different squared sums',
    metric: 'euclidean',
    query: [0, 0],
    labels: [1, 2 ** -13, 1, 0],
    winner: 1
  },
  {
    name: 'a cosine tie across proportional labels of different lengths',
    metric: 'cosine',
    query: [1, 1],
    labels: [3, 3, 1, 1],
    winner: 0
  },
  {
    name: 'squared-distance underflow',
    metric: 'euclidean',
    query: [0],
    labels: [2 ** -79, 2 ** -80],
    winner: 1
  },
  {
    name: 'squared-distance overflow',
    metric: 'euclidean',
    query: [0],
    labels: [2 ** 70],
    winner: 0
  },
  {
    name: 'near-parallel cosine cancellation',
    metric: 'cosine',
    query: [1, 0],
    labels: [1, 2 ** -28, 1, 0],
    winner: 1
  }
] as const)('ranks before rounding the output when $name would change the answer', async fixture => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const distance = harness.packed('distance', 'float32', [17]);
  const validity = harness.packed('validity', 'uint32', [17]);
  const nearestLabelIndex = harness.packed('nearest-label-index', 'uint32', [17]);
  harness.graph.add(
    new GPURasterEmbeddingAnomaly({
      pixelCount: 1,
      dimensions: fixture.query.length,
      vectors: harness.packed('pixels', 'float32', fixture.query).view,
      model: {
        method: 'nearest-label',
        metric: fixture.metric,
        labelVectors: harness.packed('labels', 'float32', fixture.labels).view,
        labelCount: fixture.labels.length / fixture.query.length
      },
      output: {
        distance: distance.view,
        validity: validity.view,
        nearestLabelIndex: nearestLabelIndex.view
      }
    })
  );
  const compiled = harness.graph.compile();
  try {
    submitGraph(device, compiled);
    const expected = getNearestLabelReference(
      fixture.query,
      fixture.query.length,
      fixture.labels,
      fixture.metric
    );
    expect(expected.nearestLabelIndex).toEqual([fixture.winner]);
    expect(await nearestLabelIndex.read()).toEqual([fixture.winner]);
    expect(await validity.read()).toEqual([1]);
    expect(await distance.read()).toEqual(expected.distance);
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});
