// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {GPURasterEmbeddingHead} from '../../../src/raster-analysis/embedding-head/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  FIT_CLASSIFIER,
  FIT_CLASSIFIER_ROWS,
  FIT_CLASSIFIER_TARGETS,
  FIT_CLASSIFIER_WEIGHTS,
  FIT_REGRESSION,
  FIT_REGRESSION_ROWS,
  FIT_REGRESSION_TARGETS,
  FIT_REGRESSION_WEIGHTS,
  GRID,
  LINEAR_CLASSIFIER,
  LINEAR_CLASSIFIER_WEIGHTS,
  TWO_LAYER_REGRESSION,
  TWO_LAYER_REGRESSION_WEIGHTS,
  VALIDITY,
  VECTORS,
  fitEmbeddingHeadOnCPU,
  inferEmbeddingHeadOnCPU
} from './embedding-head-reference';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;
const ADAM = {learningRate: 0.04, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, tolerance: 0};

function expectNear(
  actual: number[],
  expected: readonly number[],
  absolute: number,
  relative = absolute
) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    const reference = expected[index];
    if (Number.isNaN(reference)) {
      expect(value, `index ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(value), `nonfinite value at index ${index}`).toBe(true);
      expect(
        Math.abs(value - reference),
        `index ${index}: ${value} vs ${reference}`
      ).toBeLessThanOrEqual(absolute + relative * Math.abs(reference));
    }
  }
}

function makePredictionViews(fixture: SpatialFixture, bandCount: number, pixelCount = 6) {
  return {
    bands: Array.from({length: bandCount}, (_, channel) =>
      fixture.view('float32', new Float32Array(pixelCount).fill(-99), 12 + 4 * channel)
    ),
    labels: fixture.view('uint32', new Uint32Array(pixelCount).fill(77), 8),
    validity: fixture.view('uint32', new Uint32Array(pixelCount).fill(77), 4),
    complete: fixture.view('uint32', Uint32Array.of(77), 4)
  };
}

function makeFitViews(fixture: SpatialFixture, parameterCount: number, maximumIterations: number) {
  const weights = fixture.view('float32', new Float32Array(parameterCount).fill(-99), 12);
  const history = fixture.view('float32', new Float32Array(maximumIterations + 1).fill(-99), 24);
  const complete = fixture.view('uint32', Uint32Array.of(77), 4);
  const iterations = fixture.view('uint32', Uint32Array.of(77), 4);
  const converged = fixture.view('uint32', Uint32Array.of(77), 4);
  const invalidCount = fixture.view('uint32', Uint32Array.of(77), 4);
  const limited = fixture.view('uint32', Uint32Array.of(77), 4);
  return {
    weights,
    history,
    complete,
    output: {
      weights: weights.view,
      lossHistory: history.view,
      status: {
        complete: complete.view,
        iterationCount: iterations.view,
        converged: converged.view,
        invalidCount: invalidCount.view,
        iterationLimitReached: limited.view
      }
    },
    async readStatus() {
      const read = async (scalar: typeof complete) =>
        (await readIntegers(scalar.buffer, scalar.view.byteOffset))[0];
      return {
        complete: await read(complete),
        iterationCount: await read(iterations),
        converged: await read(converged),
        invalidCount: await read(invalidCount),
        iterationLimitReached: await read(limited)
      };
    }
  };
}

async function comparePrediction(
  prediction: ReturnType<typeof makePredictionViews>,
  oracle: ReturnType<typeof inferEmbeddingHeadOnCPU>,
  compareLabels: boolean
) {
  expect(
    await readIntegers(prediction.validity.buffer, prediction.validity.view.byteOffset)
  ).toEqual(oracle.validity);
  expect(
    await readIntegers(prediction.complete.buffer, prediction.complete.view.byteOffset)
  ).toEqual([oracle.complete]);
  if (compareLabels) {
    expect(await readIntegers(prediction.labels.buffer, prediction.labels.view.byteOffset)).toEqual(
      oracle.labels
    );
  }
  for (const [channel, band] of prediction.bands.entries()) {
    expectNear(await readFloats(band.buffer, band.view.byteOffset), oracle.bands[channel], 2e-5);
  }
}

it('publishes stable linear class probabilities and two-layer regression bands in the affine row order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const vectors = fixture.view('float32', VECTORS, 24);
    const validity = fixture.view('uint32', VALIDITY, 12);
    const linearWeights = fixture.view('float32', LINEAR_CLASSIFIER_WEIGHTS, 16);
    const regressionWeights = fixture.view('float32', TWO_LAYER_REGRESSION_WEIGHTS, 20);
    const fitComplete = fixture.view('uint32', Uint32Array.of(1), 12);
    const classification = makePredictionViews(fixture, 3);
    const linearHead = new GPURasterEmbeddingHead({
      id: 'linear-land-cover',
      mode: 'inference',
      model: LINEAR_CLASSIFIER,
      grid: GRID,
      vectors: vectors.view,
      validity: validity.view,
      weights: linearWeights.view,
      fitComplete: fitComplete.view,
      output: {
        probabilities: classification.bands.map(band => band.view),
        labels: classification.labels.view,
        validity: classification.validity.view,
        status: {complete: classification.complete.view}
      }
    });
    fixture.graph.add(linearHead);
    const regression = makePredictionViews(fixture, 2);
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        id: 'two-layer-regression',
        mode: 'inference',
        model: TWO_LAYER_REGRESSION,
        grid: GRID,
        vectors: vectors.view,
        validity: validity.view,
        weights: regressionWeights.view,
        output: {
          values: regression.bands.map(band => band.view),
          validity: regression.validity.view,
          status: {complete: regression.complete.view}
        }
      })
    );
    await fixture.run();

    expect(linearHead.raster?.metadata).toEqual(GRID);
    await comparePrediction(
      classification,
      inferEmbeddingHeadOnCPU(LINEAR_CLASSIFIER, VECTORS, LINEAR_CLASSIFIER_WEIGHTS, VALIDITY),
      true
    );
    await comparePrediction(
      regression,
      inferEmbeddingHeadOnCPU(
        TWO_LAYER_REGRESSION,
        VECTORS,
        TWO_LAYER_REGRESSION_WEIGHTS,
        VALIDITY
      ),
      false
    );

    // The certificate uses the coefficient's bits. Overflow behavior during the dot
    // product can vary across WebGPU implementations.
    linearWeights.buffer.write(
      Float32Array.of(-3.402823466e38),
      linearWeights.view.byteOffset + 2 * 4
    );
    await fixture.run();
    await comparePrediction(
      classification,
      inferEmbeddingHeadOnCPU(
        LINEAR_CLASSIFIER,
        VECTORS,
        LINEAR_CLASSIFIER_WEIGHTS,
        VALIDITY,
        false
      ),
      true
    );

    linearWeights.buffer.write(LINEAR_CLASSIFIER_WEIGHTS, linearWeights.view.byteOffset);
    vectors.buffer.write(Float32Array.of(2 ** 57), vectors.view.byteOffset);
    await fixture.run();
    const rejectedOutsideRange = VALIDITY.slice();
    rejectedOutsideRange[0] = 0;
    await comparePrediction(
      classification,
      inferEmbeddingHeadOnCPU(
        LINEAR_CLASSIFIER,
        VECTORS,
        LINEAR_CLASSIFIER_WEIGHTS,
        rejectedOutsideRange
      ),
      true
    );

    vectors.buffer.write(VECTORS, vectors.view.byteOffset);
    fitComplete.buffer.write(Uint32Array.of(0), fitComplete.view.byteOffset);
    regressionWeights.buffer.write(Float32Array.of(NaN), regressionWeights.view.byteOffset);
    await fixture.run();
    await comparePrediction(
      classification,
      inferEmbeddingHeadOnCPU(
        LINEAR_CLASSIFIER,
        VECTORS,
        LINEAR_CLASSIFIER_WEIGHTS,
        VALIDITY,
        false
      ),
      true
    );
    const nonfiniteModel = TWO_LAYER_REGRESSION_WEIGHTS.slice();
    nonfiniteModel[0] = NaN;
    await comparePrediction(
      regression,
      inferEmbeddingHeadOnCPU(TWO_LAYER_REGRESSION, VECTORS, nonfiniteModel, VALIDITY),
      false
    );
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('fits an MLP classifier on sparse labelled pixels and immediately predicts from the fitted weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const maximumIterations = 3;
    const fitted = makeFitViews(fixture, FIT_CLASSIFIER_WEIGHTS.length, maximumIterations);
    const predicted = makePredictionViews(fixture, 2);
    const vectors = fixture.view('float32', VECTORS, 12);
    const validity = fixture.view('uint32', VALIDITY, 12);
    const targets = fixture.view('uint32', FIT_CLASSIFIER_TARGETS, 20);
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        id: 'fit-land-cover',
        mode: 'fit',
        grid: GRID,
        model: FIT_CLASSIFIER,
        vectors: vectors.view,
        validity: validity.view,
        pixelRows: fixture.view('uint32', FIT_CLASSIFIER_ROWS, 48).view,
        targets: targets.view,
        initialWeights: fixture.view('float32', FIT_CLASSIFIER_WEIGHTS, 8).view,
        adamParameters: fixture.view('float32', getGPUAdamStepParameterValues(ADAM), 12).view,
        maximumIterations,
        output: fitted.output
      })
    );
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        id: 'predict-land-cover',
        mode: 'inference',
        grid: GRID,
        model: FIT_CLASSIFIER,
        vectors: vectors.view,
        validity: validity.view,
        weights: fitted.weights.view,
        fitComplete: fitted.complete.view,
        output: {
          probabilities: predicted.bands.map(band => band.view),
          labels: predicted.labels.view,
          validity: predicted.validity.view,
          status: {complete: predicted.complete.view}
        }
      })
    );
    const oracle = fitEmbeddingHeadOnCPU(
      FIT_CLASSIFIER,
      VECTORS,
      VALIDITY,
      FIT_CLASSIFIER_ROWS,
      FIT_CLASSIFIER_TARGETS,
      FIT_CLASSIFIER_WEIGHTS,
      maximumIterations,
      ADAM
    );
    const compareFit = async () => {
      expect(await fitted.readStatus()).toEqual(oracle.status);
      expectNear(
        await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
        oracle.weights,
        1e-5
      );
      expectNear(
        await readFloats(fitted.history.buffer, fitted.history.view.byteOffset),
        oracle.history,
        1e-5
      );
    };
    await fixture.run();
    expect(oracle.status).toEqual({
      complete: 1,
      invalidCount: 4,
      iterationCount: 3,
      converged: 0,
      iterationLimitReached: 1
    });
    expect(oracle.history[maximumIterations]).toBeLessThan(oracle.history[0]);
    await compareFit();
    await comparePrediction(
      predicted,
      inferEmbeddingHeadOnCPU(FIT_CLASSIFIER, VECTORS, oracle.weights, VALIDITY),
      true
    );

    targets.buffer.write(
      new Uint32Array(FIT_CLASSIFIER_TARGETS.length).fill(99),
      targets.view.byteOffset
    );
    await fixture.run();
    expect(await fitted.readStatus()).toEqual({
      complete: 0,
      invalidCount: 8,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    expectNear(
      await readFloats(fitted.history.buffer, fitted.history.view.byteOffset),
      [NaN, NaN, NaN, NaN],
      0
    );
    expectNear(
      await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
      Array.from(FIT_CLASSIFIER_WEIGHTS),
      0
    );
    await comparePrediction(
      predicted,
      inferEmbeddingHeadOnCPU(FIT_CLASSIFIER, VECTORS, oracle.weights, VALIDITY, false),
      true
    );

    targets.buffer.write(FIT_CLASSIFIER_TARGETS, targets.view.byteOffset);
    await fixture.run();
    await compareFit();
    await comparePrediction(
      predicted,
      inferEmbeddingHeadOnCPU(FIT_CLASSIFIER, VECTORS, oracle.weights, VALIDITY),
      true
    );
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('fits multiband regression, stops on a loss plateau and publishes the zero-budget starting iterate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const adam = {...ADAM, learningRate: 0.05, epsilon: 1, tolerance: 100};
    const controls = fixture.view('float32', getGPUAdamStepParameterValues(adam), 16);
    const vectors = fixture.view('float32', VECTORS, 32);
    const validity = fixture.view('uint32', VALIDITY);
    // The last 13 observations reverse the sign of the first weight's gradient.
    // An epsilon comparable to the gradients also exposes a missing band divisor.
    const firstTwoTiles = 512;
    const observationCount = 525;
    const rowData = Uint32Array.from({length: observationCount}, (_, index) =>
      index < firstTwoTiles ? FIT_REGRESSION_ROWS[index % FIT_REGRESSION_ROWS.length] : 0
    );
    const targetData = Float32Array.from({length: 2 * observationCount}, (_, index) =>
      index < 2 * firstTwoTiles
        ? FIT_REGRESSION_TARGETS[index % FIT_REGRESSION_TARGETS.length]
        : index % 2 === 0
          ? -30
          : 3
    );
    const rows = fixture.view('uint32', rowData, 32);
    const targets = fixture.view('float32', targetData, 12);
    const initial = fixture.view('float32', FIT_REGRESSION_WEIGHTS, 16);
    const budgets = [0, 4];
    const fits = budgets.map(maximumIterations => {
      const fitted = makeFitViews(fixture, FIT_REGRESSION_WEIGHTS.length, maximumIterations);
      fixture.graph.add(
        new GPURasterEmbeddingHead({
          id: `fit-regression-${maximumIterations}`,
          mode: 'fit',
          grid: GRID,
          model: FIT_REGRESSION,
          vectors: vectors.view,
          validity: validity.view,
          pixelRows: rows.view,
          targets: targets.view,
          initialWeights: initial.view,
          adamParameters: controls.view,
          maximumIterations,
          output: fitted.output
        })
      );
      return fitted;
    });

    await fixture.run();
    for (const [index, maximumIterations] of budgets.entries()) {
      const fitted = fits[index];
      const oracle = fitEmbeddingHeadOnCPU(
        FIT_REGRESSION,
        VECTORS,
        VALIDITY,
        rowData,
        targetData,
        FIT_REGRESSION_WEIGHTS,
        maximumIterations,
        adam
      );
      if (maximumIterations > 0) {
        const withoutFinalTile = fitEmbeddingHeadOnCPU(
          FIT_REGRESSION,
          VECTORS,
          VALIDITY,
          rowData.subarray(0, firstTwoTiles),
          targetData.subarray(0, 2 * firstTwoTiles),
          FIT_REGRESSION_WEIGHTS,
          1,
          adam
        );
        expect(withoutFinalTile.weights[0]).toBeGreaterThan(FIT_REGRESSION_WEIGHTS[0]);
        expect(oracle.weights[0]).toBeLessThan(FIT_REGRESSION_WEIGHTS[0]);
      }
      expect(await fitted.readStatus()).toEqual(oracle.status);
      expectNear(
        await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
        oracle.weights,
        2e-6
      );
      expectNear(
        await readFloats(fitted.history.buffer, fitted.history.view.byteOffset),
        oracle.history,
        2e-6
      );
    }
    expect(await fits[1].readStatus()).toEqual({
      complete: 1,
      invalidCount: 292,
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0
    });

    // Invalid per-frame optimizer controls make the iterative fit unusable without executing an update.
    controls.buffer.write(Float32Array.of(-1), controls.view.byteOffset);
    await fixture.run();
    expect(await fits[1].readStatus()).toEqual({
      complete: 0,
      invalidCount: 292,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    expectNear(
      await readFloats(fits[1].history.buffer, fits[1].history.view.byteOffset),
      [NaN, NaN, NaN, NaN, NaN],
      0
    );
    expect((await fits[0].readStatus()).complete).toBe(1);
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('retains the small cross-entropy tail and updates both biases for logits [0, -18]', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const fitted = makeFitViews(fixture, 4, 1);
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        mode: 'fit',
        grid: {...GRID, width: 1, height: 1},
        model: {kind: 'classification', dimensions: 1, classCount: 2},
        vectors: fixture.view('float32', Float32Array.of(0)).view,
        pixelRows: fixture.view('uint32', Uint32Array.of(0)).view,
        targets: fixture.view('uint32', Uint32Array.of(0)).view,
        initialWeights: fixture.view('float32', Float32Array.of(0, 0, 0, -18)).view,
        adamParameters: fixture.view('float32', getGPUAdamStepParameterValues()).view,
        maximumIterations: 1,
        output: fitted.output
      })
    );
    await fixture.run();
    const tail = Math.exp(-18);
    const nonTargetProbability = tail / (1 + tail);
    const biasUpdate = (0.001 * nonTargetProbability) / (nonTargetProbability + 1e-8);
    const model = await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset);
    const history = await readFloats(fitted.history.buffer, fitted.history.view.byteOffset);
    expect(await fitted.readStatus()).toEqual({
      complete: 1,
      invalidCount: 0,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1
    });
    expectNear(model, [0, 0, biasUpdate, -18 - biasUpdate], 2e-6, 0);
    expectNear(history, [Math.log1p(tail), Math.log1p(Math.exp(-18 - 2 * biasUpdate))], 1e-12, 0);
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('uses the same dot-product and bias order in zero-budget linear fit and inference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, width: 1, height: 1};
    const model = {kind: 'classification', dimensions: 2, classCount: 2} as const;
    const vectors = fixture.view('float32', Float32Array.of(1, 1), 12);
    const initialWeights = Float32Array.of(2 ** 24, 0, -(2 ** 24), 0, 1, 0.5);
    const initial = fixture.view('float32', initialWeights, 16);
    const fitted = makeFitViews(fixture, initialWeights.length, 0);
    const prediction = makePredictionViews(fixture, 2, 1);
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        id: 'linear-cancellation-fit',
        mode: 'fit',
        grid,
        model,
        vectors: vectors.view,
        pixelRows: fixture.view('uint32', Uint32Array.of(0)).view,
        targets: fixture.view('uint32', Uint32Array.of(0)).view,
        initialWeights: initial.view,
        adamParameters: fixture.view('float32', getGPUAdamStepParameterValues()).view,
        maximumIterations: 0,
        output: fitted.output
      })
    );
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        id: 'linear-cancellation-inference',
        mode: 'inference',
        grid,
        model,
        vectors: vectors.view,
        weights: fitted.weights.view,
        fitComplete: fitted.complete.view,
        output: {
          probabilities: prediction.bands.map(band => band.view),
          labels: prediction.labels.view,
          validity: prediction.validity.view,
          status: {complete: prediction.complete.view}
        }
      })
    );
    await fixture.run();
    const loss = Math.log1p(Math.exp(-0.5));
    expect(await fitted.readStatus()).toEqual({
      complete: 1,
      invalidCount: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });
    expectNear(
      await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
      Array.from(initialWeights),
      0
    );
    expectNear(
      await readFloats(fitted.history.buffer, fitted.history.view.byteOffset),
      [loss],
      2e-6
    );
    const first = 1 / (1 + Math.exp(-0.5));
    await comparePrediction(
      prediction,
      {
        bands: [[first], [1 - first]],
        labels: [0],
        validity: [1],
        complete: 1
      },
      true
    );

    initial.buffer.write(Float32Array.of(2 ** 57), initial.view.byteOffset);
    await fixture.run();
    expect(await fitted.readStatus()).toEqual({
      complete: 0,
      invalidCount: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    await comparePrediction(
      prediction,
      {
        bands: [[NaN], [NaN]],
        labels: [0xffffffff],
        validity: [0],
        complete: 0
      },
      true
    );
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('preserves a finite fit when a masked row would overflow or an unused derivative is out of range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...GRID, width: 2, height: 1};
    const adamParameters = fixture.view('float32', getGPUAdamStepParameterValues()).view;
    const weights = Float32Array.of(-1e20, 1e20, 1e20, 0);
    const common = {
      mode: 'fit',
      grid,
      model: {kind: 'regression', dimensions: 1, bandCount: 1, hiddenWidths: [1]},
      vectors: fixture.view('float32', Float32Array.of(1, 0)).view,
      validity: fixture.view('uint32', Uint32Array.of(1, 0)).view,
      initialWeights: fixture.view('float32', weights).view,
      adamParameters,
      maximumIterations: 0
    } as const;
    const fits = [Uint32Array.of(0), Uint32Array.of(0, 1)].map((indices, index) => {
      const fitted = makeFitViews(fixture, weights.length, 0);
      fixture.graph.add(
        new GPURasterEmbeddingHead({
          ...common,
          id: `masked-extreme-${index}`,
          pixelRows: fixture.view('uint32', indices).view,
          targets: fixture.view('float32', new Float32Array(indices.length)).view,
          output: fitted.output
        })
      );
      return fitted;
    });

    const biasFit = makeFitViews(fixture, 2, 1);
    const extremeWeight = Math.fround(1e38);
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        id: 'unused-input-gradient',
        mode: 'fit',
        grid: {...GRID, width: 1, height: 1},
        model: {kind: 'regression', dimensions: 1, bandCount: 1},
        vectors: fixture.view('float32', Float32Array.of(0)).view,
        pixelRows: fixture.view('uint32', Uint32Array.of(0)).view,
        targets: fixture.view('float32', Float32Array.of(10)).view,
        initialWeights: fixture.view('float32', Float32Array.of(extremeWeight, 0)).view,
        adamParameters,
        maximumIterations: 1,
        output: biasFit.output
      })
    );
    await fixture.run();
    for (const [index, fitted] of fits.entries()) {
      expect(await fitted.readStatus()).toEqual({
        complete: 1,
        invalidCount: index,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 1
      });
      expectNear(await readFloats(fitted.history.buffer, fitted.history.view.byteOffset), [0], 0);
      expectNear(
        await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
        Array.from(weights),
        0
      );
    }
    const bias = (0.001 * 20) / (20 + 1e-8);
    expect(await biasFit.readStatus()).toEqual({
      complete: 1,
      invalidCount: 0,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1
    });
    const result = await readFloats(biasFit.weights.buffer, biasFit.weights.view.byteOffset);
    expect(result[0]).toBe(extremeWeight);
    expectNear(result.slice(1), [bias], 2e-7, 0);
    expectNear(
      await readFloats(biasFit.history.buffer, biasFit.history.view.byteOffset),
      [100, (10 - bias) ** 2],
      3e-5,
      0
    );
  } finally {
    fixture.destroy();
  }
}, 60_000);
