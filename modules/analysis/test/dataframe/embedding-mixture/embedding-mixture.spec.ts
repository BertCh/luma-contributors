// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUEmbeddingMixtureParameterValues,
  GPUEmbeddingMixture
} from '../../../src/dataframe-analysis/embedding-mixture/index';
import {createEmbeddingScaleHarness} from '../../gpu-raster/raster-embeddings/embedding-scale-test-utils';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeEmbeddingMixtureReference,
  getOverlappingMixtureClosedForm,
  IDENTICAL_FAR_TAIL_FIXTURE,
  OVERLAPPING_MIXTURE_FIXTURE,
  type EmbeddingMixtureFixture
} from './embedding-mixture-reference';

type MixtureResult = ReturnType<typeof computeEmbeddingMixtureReference>;

/** Guarded caller buffers also exercise nonzero word offsets on inputs and outputs. */
async function withMixtureGraph(
  fixture: EmbeddingMixtureFixture,
  check: (run: (next?: EmbeddingMixtureFixture) => Promise<MixtureResult>) => Promise<void>
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createEmbeddingScaleHarness(device);
  const rowCount = fixture.vectors.length / fixture.dimensions;
  const componentCount = fixture.initialWeights.length;
  const coefficientCount = componentCount * fixture.dimensions;
  const parameters = new GPUParameterBuffer(device, {
    id: 'mixture-parameters',
    format: 'float32',
    length: 2
  });
  try {
    const vectors = harness.packed('vectors', 'float32', fixture.vectors);
    const mask = fixture.mask && harness.packed('mask', 'uint32', fixture.mask);
    const initialWeights = harness.packed('initial-weights', 'float32', fixture.initialWeights);
    const initialMeans = harness.packed('initial-means', 'float32', fixture.initialMeans);
    const initialVariance = harness.packed('initial-variance', 'float32', fixture.initialVariance);
    const labels = harness.packed('labels', 'uint32', new Array<number>(rowCount).fill(18));
    const responsibilities = harness.packed(
      'responsibilities',
      'float32',
      new Array<number>(rowCount * componentCount).fill(18)
    );
    const weights = harness.packed(
      'weights',
      'float32',
      new Array<number>(componentCount).fill(18)
    );
    const means = harness.packed('means', 'float32', new Array<number>(coefficientCount).fill(18));
    const variance = harness.packed(
      'variance',
      'float32',
      new Array<number>(coefficientCount).fill(18)
    );
    const logLikelihood = harness.packed('log-likelihood', 'float32', [18]);
    const validity = harness.packed('validity', 'uint32', [18]);
    const invalidCount = harness.packed('invalid-count', 'uint32', [18]);
    const emptyComponentCount = harness.packed('empty-component-count', 'uint32', [18]);
    const iterationCount = harness.packed('iteration-count', 'uint32', [18]);
    const converged = harness.packed('converged', 'uint32', [18]);
    const iterationLimitReached = harness.packed('limit-reached', 'uint32', [18]);
    harness.graph.add(
      new GPUEmbeddingMixture({
        rowCount,
        dimensions: fixture.dimensions,
        componentCount,
        maximumIterations: fixture.maximumIterations,
        vectors: vectors.view,
        mask: mask?.view,
        initialWeights: initialWeights.view,
        initialMeans: initialMeans.view,
        initialVariance: initialVariance.view,
        parameters: parameters.importToGraph(harness.graph),
        output: {
          labels: labels.view,
          responsibilities: responsibilities.view,
          weights: weights.view,
          means: means.view,
          variance: variance.view,
          logLikelihood: logLikelihood.view,
          validity: validity.view,
          status: {
            invalidCount: invalidCount.view,
            emptyComponentCount: emptyComponentCount.view,
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    const compiled = harness.graph.compile();
    try {
      await check(async (next = fixture) => {
        vectors.write(next.vectors);
        if (next.mask) mask?.write(next.mask);
        initialWeights.write(next.initialWeights);
        initialMeans.write(next.initialMeans);
        initialVariance.write(next.initialVariance);
        // Write raw values here so replays can deliberately exercise GPU-side content refusal.
        parameters.write(Float32Array.of(next.regularization, next.tolerance));
        submitGraph(device, compiled);
        return {
          labels: Uint32Array.from(await labels.read()),
          responsibilities: Float64Array.from(await responsibilities.read()),
          weights: await weights.read(),
          means: await means.read(),
          variance: await variance.read(),
          logLikelihood: (await logLikelihood.read())[0],
          status: {
            validity: (await validity.read())[0],
            invalidCount: (await invalidCount.read())[0],
            emptyComponentCount: (await emptyComponentCount.read())[0],
            iterationCount: (await iterationCount.read())[0],
            converged: (await converged.read())[0],
            iterationLimitReached: (await iterationLimitReached.read())[0]
          }
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    harness.destroy();
  }
}

function expectFloatRows(actual: ArrayLike<number>, expected: ArrayLike<number>) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    const value = expected[index];
    if (Number.isNaN(value)) {
      expect(actual[index], `entry ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `entry ${index}`).toBe(true);
      // Absolute tolerance near zero and relative tolerance at scale for the float32 GPU.
      expect(Math.abs(actual[index] - value), `entry ${index}`).toBeLessThanOrEqual(
        2e-5 * Math.max(1, Math.abs(value))
      );
    }
  }
}

function expectMixture(
  actual: MixtureResult,
  expected: Pick<MixtureResult, 'means' | 'variance' | 'weights' | 'logLikelihood'> & {
    labels: ArrayLike<number>;
    responsibilities: ArrayLike<number>;
    status?: MixtureResult['status'];
  }
) {
  expect([...actual.labels]).toEqual(Array.from(expected.labels));
  for (const field of ['means', 'variance', 'weights', 'responsibilities'] as const) {
    expectFloatRows(actual[field], expected[field]);
  }
  expectFloatRows([actual.logLikelihood], [expected.logLikelihood]);
  if (expected.status) expect(actual.status).toEqual(expected.status);
}

it('fits overlapping diagonal components and publishes post-update likelihood and responsibilities', async () => {
  const fixture = OVERLAPPING_MIXTURE_FIXTURE;
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    expectMixture(result, getOverlappingMixtureClosedForm());
    expect(result.responsibilities[0]).toBeGreaterThan(0.5);
    expect(result.responsibilities[0]).toBeLessThan(0.99);
  });
});

it('merges the tail tile for unequal priors, component variances and three EM updates', async () => {
  const vectors: number[] = [];
  const mask = new Array<number>(257).fill(1);
  for (let row = 0; row < 256; row++) {
    vectors.push(row < 124 ? -3 + (row % 5) / 4 : 3 - (row % 7) / 4, (row % 9) / 8);
  }
  // The only row in the second tile must change both the means and the variance.
  vectors.push(9, 5);
  mask[0] = 0;
  mask[255] = 0;
  const fixture: EmbeddingMixtureFixture = {
    dimensions: 2,
    vectors,
    mask,
    initialWeights: [0.75, 0.5],
    initialMeans: [-2, 0, 2, 1],
    initialVariance: [0.75, 1.25, 2, 0.5],
    maximumIterations: 3,
    regularization: 0.125,
    tolerance: 0
  };
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    expect(result.labels[256]).toBe(1);
    expect(result.status.iterationLimitReached).toBe(1);
  });
});

it.each([
  {route: 'one tile', rowCount: 3, rows: [0, 1, 2]},
  {route: 'a tile partial carried into the merge', rowCount: 257, rows: [0, 128, 256]},
  {route: 'three separate tile partials', rowCount: 513, rows: [0, 256, 512]}
])('retains the weighted mean through cancellation in $route', async ({rowCount, rows}) => {
  const mask = new Array<number>(rowCount).fill(0);
  for (const row of rows) mask[row] = 1;
  function placeRows(values: readonly number[]) {
    const vectors = new Array<number>(rowCount).fill(0);
    rows.forEach((row, index) => {
      vectors[row] = values[index];
    });
    return vectors;
  }
  const magnitude = 2 ** 24;
  const fixture: EmbeddingMixtureFixture = {
    dimensions: 1,
    vectors: placeRows([magnitude, -magnitude, 1]),
    mask,
    initialWeights: [1],
    initialMeans: [0],
    initialVariance: [1],
    maximumIterations: 1,
    regularization: 1,
    tolerance: 0
  };
  // The three retained rows have unit responsibility and sum to one in either order.
  const expectedMean = Math.fround(1 / 3);
  await withMixtureGraph(fixture, async run => {
    for (const vectors of [fixture.vectors, placeRows([magnitude, 1, -magnitude])]) {
      const result = await run({...fixture, vectors});
      expect(result.status.validity).toBe(1);
      expect(result.status.iterationCount).toBe(1);
      expect(result.means[0]).toBeCloseTo(expectedMean, 7);
    }
  });
});

it('updates all coefficients when three dimensions are fit by two asymmetric components', async () => {
  const fixture: EmbeddingMixtureFixture = {
    dimensions: 3,
    vectors: [-9, -5, 1, -7, -1, 7, 10, 1, -6, 14, 7, 4, 12, 4, -1],
    initialWeights: [0.375, 0.625],
    initialMeans: [-10, -2, 2, 11, 5, -3],
    initialVariance: [0.5, 1, 1.5, 0.75, 1.25, 2],
    maximumIterations: 1,
    regularization: 0.25,
    tolerance: 0
  };
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    expect([...result.labels]).toEqual([0, 0, 1, 1, 1]);
    expectFloatRows(result.weights, [0.4, 0.6]);
    expectFloatRows(result.means, [-8, -3, 4, 12, 4, -1]);
    expectFloatRows(result.variance, [1.25, 4.25, 9.25, 8 / 3 + 0.25, 6.25, 50 / 3 + 0.25]);
  });
});

it('cancels a shared feature before it erases the feature that decides the label', async () => {
  const fixture: EmbeddingMixtureFixture = {
    dimensions: 2,
    vectors: [512, 1],
    initialWeights: [0.5, 0.5],
    initialMeans: [0, 0, 0, 1],
    initialVariance: [1 / 256, 1, 1 / 256, 1],
    maximumIterations: 0,
    regularization: 0.125,
    tolerance: 0
  };
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    const probability = 1 / (1 + Math.exp(-0.5));
    expect([...result.labels]).toEqual([1]);
    expectFloatRows(result.responsibilities, [1 - probability, probability]);
  });
});

it('normalizes far-tail scores at zero budget and breaks equal scores by component index', async () => {
  const fixture = IDENTICAL_FAR_TAIL_FIXTURE;
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    expect([...result.labels]).toEqual([1, 1]);
    expectFloatRows(result.responsibilities, [0.25, 0.75, 0.25, 0.75]);
    expect(result.status.iterationCount).toBe(0);
    expect(result.status.iterationLimitReached).toBe(1);
    const tied = {...fixture, initialWeights: [0.25, 0.25]};
    const tieResult = await run(tied);
    expectMixture(tieResult, computeEmbeddingMixtureReference(tied));
    expect([...tieResult.labels]).toEqual([0, 0]);
    expect(tieResult.weights).toEqual([0.5, 0.5]);
  });
});

it('retains the sub-ULP midpoint when it computes population variance', async () => {
  const spacing = 2 ** -11;
  const regularization = 2 ** -32;
  const fixture: EmbeddingMixtureFixture = {
    dimensions: 1,
    vectors: [4096, 4096 + spacing],
    initialWeights: [1],
    initialMeans: [0],
    initialVariance: [1],
    maximumIterations: 1,
    regularization,
    tolerance: 0
  };
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    const expected = computeEmbeddingMixtureReference(fixture);
    const expectedScaledVariance = 0.25 + regularization / spacing ** 2;
    expect(expected.variance[0] / spacing ** 2).toBe(expectedScaledVariance);
    expect(result.means).toEqual([Math.fround(expected.means[0])]);
    expect(result.variance[0] / spacing ** 2).toBeCloseTo(expectedScaledVariance, 5);
    expect(result.status).toEqual(expected.status);
  });
});

it('detects a likelihood gain that is smaller than the spacing of the published total', async () => {
  const dimensions = 128;
  const initialMean = new Array<number>(dimensions).fill(0);
  initialMean[0] = 2 ** -9;
  const fixture: EmbeddingMixtureFixture = {
    dimensions,
    vectors: new Array<number>(dimensions).fill(0),
    initialWeights: [1],
    initialMeans: initialMean,
    initialVariance: new Array<number>(dimensions).fill(1),
    maximumIterations: 1,
    regularization: 1,
    tolerance: 2 ** -25
  };
  const roundedCommonDensity = -dimensions * Math.fround(Math.log(2 * Math.PI) / 2);
  const gain = 2 ** -19;
  expect(gain / fixture.tolerance).toBe(64);
  expect(Math.fround(roundedCommonDensity - gain)).toBe(roundedCommonDensity);
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    expect(result.status.iterationCount).toBe(1);
    expect(result.status.converged).toBe(0);
    expect(result.status.iterationLimitReached).toBe(1);
  });
});

it('retires an empty component, keeps centered variance and clears outputs on replay', async () => {
  const center = 2 ** 20;
  const regularization = 0.25;
  const tolerance = 2 ** -12;
  const packed = getGPUEmbeddingMixtureParameterValues({regularization, tolerance});
  const fixture: EmbeddingMixtureFixture = {
    dimensions: 2,
    vectors: [center - 1, 0, center + 1, 0, center + 100, 42],
    mask: [7, 1, 0],
    initialWeights: [0.5, 0.5],
    // The second effective mass is positive (~2 * exp(-18)) but below 2^-24.
    initialMeans: [center, 0, center, 3],
    initialVariance: [1.25, 0.25, 1.25, 0.25],
    maximumIterations: 5,
    regularization: packed[0],
    tolerance: packed[1]
  };
  await withMixtureGraph(fixture, async run => {
    const result = await run();
    expectMixture(result, computeEmbeddingMixtureReference(fixture));
    expect(result.variance).toEqual([1.25, 0.25, 1.25, 0.25]);
    expect(result.means).toEqual([center, 0, center, 3]);
    expect(result.weights).toEqual([1, 0]);
    expect(result.status).toEqual({
      validity: 1,
      invalidCount: 0,
      emptyComponentCount: 1,
      iterationCount: 2,
      converged: 1,
      iterationLimitReached: 0
    });
    for (const invalid of [
      {...fixture, mask: [0, 0, 0]},
      {...fixture, initialWeights: [0, 0]},
      {...fixture, initialVariance: [0, 0.25, 1.25, 0.25]},
      {...fixture, regularization: 0},
      {...fixture, tolerance: NaN}
    ]) {
      expectMixture(await run(invalid), computeEmbeddingMixtureReference(invalid));
    }
    expectMixture(await run(), computeEmbeddingMixtureReference(fixture));
  });
});
