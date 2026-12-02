// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';
import {
  getGPURasterNeuralFieldGridParameterValues,
  GPURasterNeuralField,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldModel
} from '../../../src/raster-analysis/neural-field';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  ANALYTIC_NEURAL_FIELD_CASES,
  makeAnalyticNeuralFieldCase,
  makeMaskedNeuralFieldCase,
  makeMinibatchNeuralFieldCase,
  makeSingleBandNeuralFieldCase,
  makeSirenPaddingCase
} from './neural-field-cases';
import {
  decodeNeuralFieldReference,
  fitNeuralFieldReference,
  getUnitPeakPSNR,
  makeUnitRasterGrid,
  type ReferenceFit
} from './neural-field-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const STATUS_OFFSET = 4;
const HISTORY_OFFSET = 12;
const VALUES_OFFSET = 16;

function addFit(fixture: Fixture, grid: GPURasterMetadata, options: ReferenceFit, id = 'fit') {
  const {view} = fixture;
  const initialWeights = view('float32', options.initialWeights, 12);
  const weights = view('float32', new Float32Array(options.initialWeights.length), 20);
  const lossHistory = view(
    'float32',
    new Float32Array(options.maximumIterations + 1),
    HISTORY_OFFSET
  );
  const adamParameters = view('float32', options.adamParameters);
  const minibatchParameters = view('uint32', options.minibatchParameters);
  const denseControls = view('float32', options.denseControls, 8);
  const frequencies = options.frequencies ? view('float32', options.frequencies, 4) : undefined;
  const status = {
    approximation: view('uint32', Uint32Array.of(9), STATUS_OFFSET),
    complete: view('uint32', Uint32Array.of(9), STATUS_OFFSET),
    converged: view('uint32', Uint32Array.of(9), STATUS_OFFSET),
    invalidCount: view('uint32', Uint32Array.of(9), STATUS_OFFSET),
    iterationCount: view('uint32', Uint32Array.of(9), STATUS_OFFSET),
    iterationLimitReached: view('uint32', Uint32Array.of(9), STATUS_OFFSET)
  };
  const storedBands = options.bands.map(band => ({
    values: view('float32', band.values, VALUES_OFFSET),
    validity: band.validity ? view('uint32', band.validity) : undefined
  }));
  const bands: GPURasterBufferBand<'float32'>[] = options.bands.map((band, index) => ({
    id: `band-${index}`,
    format: 'float32',
    storage: {kind: 'buffer', values: storedBands[index].values.view},
    validity: storedBands[index].validity?.view,
    noDataValue: band.noDataValue,
    scale: band.scale,
    offset: band.offset
  }));
  fixture.graph.add(
    new GPURasterNeuralField({
      id,
      mode: 'fit',
      model: options.model,
      grid,
      gridParameters: view('float32', options.gridParameters, 4).view,
      denseControls: denseControls.view,
      frequencies: frequencies?.view,
      bands,
      initialWeights: initialWeights.view,
      adamParameters: adamParameters.view,
      minibatchParameters: minibatchParameters.view,
      batchSize: options.batchSize,
      maximumIterations: options.maximumIterations,
      output: {
        weights: weights.view,
        lossHistory: lossHistory.view,
        status: {
          approximation: status.approximation.view,
          complete: status.complete.view,
          converged: status.converged.view,
          invalidCount: status.invalidCount.view,
          iterationCount: status.iterationCount.view,
          iterationLimitReached: status.iterationLimitReached.view
        }
      }
    })
  );
  return {
    initialWeights,
    weights,
    lossHistory,
    status,
    adamParameters,
    denseControls,
    frequencies,
    storedBands,
    readStatus: async () =>
      Object.fromEntries(
        await Promise.all(
          Object.entries(status).map(async ([name, port]) => [
            name,
            (await readIntegers(port.buffer, STATUS_OFFSET))[0]
          ])
        )
      )
  };
}

function addDecode(
  fixture: Fixture,
  fitted: Pick<ReturnType<typeof addFit>, 'weights' | 'denseControls' | 'frequencies'> & {
    status: Pick<ReturnType<typeof addFit>['status'], 'complete'>;
  },
  grid: GPURasterMetadata,
  gridParameters: Float32Array,
  model: ReferenceFit['model']
) {
  const values = fixture.view(
    'float32',
    new Float32Array(grid.width * grid.height * model.bandCount).fill(-123),
    VALUES_OFFSET
  );
  const complete = fixture.view('uint32', Uint32Array.of(9), STATUS_OFFSET);
  const approximation = fixture.view('uint32', Uint32Array.of(9), STATUS_OFFSET);
  const gridParametersPort = fixture.view('float32', gridParameters);
  fixture.graph.add(
    new GPURasterNeuralField({
      id: 'decode',
      mode: 'decode',
      model,
      grid,
      gridParameters: gridParametersPort.view,
      denseControls: fitted.denseControls.view,
      frequencies: fitted.frequencies?.view,
      weights: fitted.weights.view,
      fitComplete: fitted.status.complete.view,
      output: {
        values: values.view,
        status: {complete: complete.view, approximation: approximation.view}
      }
    })
  );
  return {values, complete, approximation, gridParameters: gridParametersPort};
}

function expectNear(values: number[], expected: ArrayLike<number>, tolerance: number) {
  expect(values).toHaveLength(expected.length);
  for (const [index, value] of values.entries()) {
    expect(Number.isFinite(value), `non-finite value at index ${index}`).toBe(true);
    expect(
      Math.abs(value - expected[index]),
      `absolute error at index ${index}`
    ).toBeLessThanOrEqual(tolerance);
  }
}

it('fits a jointly masked two-band batch, converges on replay, then suppresses a fit with no valid cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit} = makeMaskedNeuralFieldCase();
    const fitted = addFit(fixture, grid, fit);
    const decoded = addDecode(fixture, fitted, grid, fit.gridParameters, fit.model);
    const reference = fitNeuralFieldReference(fit);
    await fixture.run();
    expectNear(
      await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET),
      reference.history,
      1e-6
    );
    expectNear(
      await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
      reference.weights,
      1e-6
    );
    expect(await fitted.readStatus()).toEqual(reference.status);
    expectNear(
      await readFloats(decoded.values.buffer, VALUES_OFFSET),
      [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5],
      1e-6
    );
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([1]);
    expect(await readIntegers(decoded.approximation.buffer, STATUS_OFFSET)).toEqual([1]);

    fitted.adamParameters.buffer.write(
      getGPUAdamStepParameterValues({learningRate: 0.25, beta1: 0, beta2: 0, tolerance: 1})
    );
    await fixture.run();
    expect(await fitted.readStatus()).toMatchObject({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      complete: 1
    });
    const convergedLoss = await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET);
    expectNear(convergedLoss.slice(0, 2), [1, 0.5625], 1e-6);
    expect(convergedLoss[2]).toBeNaN();
    expectNear(
      await readFloats(decoded.values.buffer, VALUES_OFFSET),
      [0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25],
      1e-6
    );

    fitted.storedBands[1].validity!.buffer.write(new Uint32Array(4));
    await fixture.run();
    expect(await fitted.readStatus()).toMatchObject({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      complete: 0,
      invalidCount: 1
    });
    expect((await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET)).every(Number.isNaN)).toBe(
      true
    );
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([0]);
    expect((await readFloats(decoded.values.buffer, VALUES_OFFSET)).every(Number.isNaN)).toBe(true);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('matches CPU history for six seeded Fourier minibatches and rejects out-of-range phases on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit} = makeMinibatchNeuralFieldCase();
    const fitted = addFit(fixture, grid, fit);
    const decoded = addDecode(fixture, fitted, grid, fit.gridParameters, fit.model);
    const reference = fitNeuralFieldReference(fit);
    await fixture.run();
    const history = await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET);
    // Matrix FMA, transcendental evaluation and reduction order can differ by a few float32 ULPs.
    expectNear(history, reference.history, 4e-6);
    expectNear(
      await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset),
      reference.weights,
      4e-6
    );
    expect(await fitted.readStatus()).toEqual(reference.status);
    await fixture.run();
    expect(await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET)).toEqual(history);

    const frequencies = fitted.frequencies!;
    frequencies.buffer.write(Float32Array.of(1e6, 0, 0, 0), frequencies.view.byteOffset);
    await fixture.run();
    expect(await fitted.readStatus()).toMatchObject({
      iterationCount: 0,
      complete: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 1
    });
    expect((await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET)).every(Number.isNaN)).toBe(
      true
    );
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([0]);
    expect((await readFloats(decoded.values.buffer, VALUES_OFFSET)).every(Number.isNaN)).toBe(true);

    frequencies.buffer.write(fit.frequencies!, frequencies.view.byteOffset);
    await fixture.run();
    expect(await fitted.readStatus()).toEqual(reference.status);
    expect(await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET)).toEqual(history);
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it.each(
  ANALYTIC_NEURAL_FIELD_CASES
)('fits and decodes the $name at twice the sample grid resolution', async settings => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit, decodeGrid, decodeParameters, expected, minimumPSNR} =
      makeAnalyticNeuralFieldCase(settings);
    const fitted = addFit(fixture, grid, fit);
    const decoded = addDecode(fixture, fitted, decodeGrid, decodeParameters, fit.model);
    const reference = fitNeuralFieldReference(fit);
    const referenceDecode = decodeNeuralFieldReference(
      fit,
      decodeGrid.width,
      decodeGrid.height,
      decodeParameters,
      reference.weights
    );
    await fixture.run();
    const history = await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET);
    expectNear(history.slice(0, 5), reference.history.slice(0, 5), 4e-6);
    expect(history[history.length - 1]).toBeLessThan(history[0] / 12);
    expect(await fitted.readStatus()).toEqual(reference.status);
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([1]);
    const values = await readFloats(decoded.values.buffer, VALUES_OFFSET);
    expectNear(values, referenceDecode, 2e-3);
    expect(getUnitPeakPSNR(values, expected)).toBeGreaterThan(minimumPSNR);
  } finally {
    fixture.destroy();
  }
}, 120_000);

it('matches SIREN histories and status with and without padding at an accepted phase', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit} = makeSirenPaddingCase();
    const unpadded = addFit(fixture, grid, {...fit, batchSize: 1}, 'unpadded-fit');
    const padded = addFit(fixture, grid, fit, 'padded-fit');
    const expected = fitNeuralFieldReference(fit);
    await fixture.run();
    for (const result of [unpadded, padded]) {
      expect(await readFloats(result.lossHistory.buffer, HISTORY_OFFSET)).toEqual([0, 0]);
      expect(await result.readStatus()).toEqual(expected.status);
      expectNear(
        await readFloats(result.weights.buffer, result.weights.view.byteOffset),
        fit.initialWeights,
        0
      );
    }

    const badWeights = fit.initialWeights.slice();
    badWeights[4] = NaN;
    padded.initialWeights.buffer.write(badWeights, padded.initialWeights.view.byteOffset);
    await fixture.run();
    const invalid = fitNeuralFieldReference({...fit, initialWeights: badWeights});
    expect(await padded.readStatus()).toEqual(invalid.status);
    expect(await readFloats(padded.lossHistory.buffer, HISTORY_OFFSET)).toEqual([NaN, NaN]);

    padded.initialWeights.buffer.write(fit.initialWeights, padded.initialWeights.view.byteOffset);
    await fixture.run();
    expect(await padded.readStatus()).toEqual(expected.status);
    expect(await readFloats(padded.lossHistory.buffer, HISTORY_OFFSET)).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('decodes accepted multi-turn Fourier phases and independently certifies the decode grid on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const model: GPURasterNeuralFieldModel = {
      encoding: {kind: 'fourier', frequencyCount: 1},
      hiddenWidths: [],
      bandCount: 2
    };
    const referenceGrid = makeUnitRasterGrid(2, 2);
    const grid: GPURasterMetadata = {
      ...referenceGrid,
      affine: [0.25, -501.25, 251.125, 0, -0.25, 0.5]
    };
    const parameters = getGPURasterNeuralFieldGridParameterValues(grid, referenceGrid);
    expect(Array.from(parameters.slice(0, 3))).toEqual([0.25, -501.25, 0.625]);
    const initialized = initializeGPURasterNeuralField(model);
    const fitComplete = fixture.view('uint32', Uint32Array.of(1));
    const decoded = addDecode(
      fixture,
      {
        denseControls: fixture.view('float32', initialized.denseControls),
        frequencies: fixture.view('float32', Float32Array.of(2, 0)),
        weights: fixture.view('float32', Float32Array.of(1, 0, 0, 1, 0, 0)),
        status: {complete: fitComplete}
      },
      grid,
      parameters,
      model
    );
    // The four x coordinates produce 1.25, 1.75, -1001.25 and -1000.75 cycles.
    const expected = [0, 1, 0, -1, 0, -1, 0, 1];
    await fixture.run();
    expectNear(await readFloats(decoded.values.buffer, VALUES_OFFSET), expected, 1e-6);
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([1]);

    const outOfRange = parameters.slice();
    outOfRange[2] += 2000;
    decoded.gridParameters.buffer.write(outOfRange);
    await fixture.run();
    expect(await readIntegers(fitComplete.buffer)).toEqual([1]);
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([0]);
    expect((await readFloats(decoded.values.buffer, VALUES_OFFSET)).every(Number.isNaN)).toBe(true);

    decoded.gridParameters.buffer.write(parameters);
    await fixture.run();
    expect(await readIntegers(decoded.complete.buffer, STATUS_OFFSET)).toEqual([1]);
    expectNear(await readFloats(decoded.values.buffer, VALUES_OFFSET), expected, 1e-6);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('rejects invalid Adam tolerances and skip flags on replay with full or partial minibatches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit} = makeSingleBandNeuralFieldCase(
      Float32Array.of(0.5, -0.5),
      Uint32Array.of(1, 1)
    );
    const minibatch = {...fit, batchSize: 1, maximumIterations: 3};
    const fitted = addFit(fixture, grid, minibatch);
    const expected = fitNeuralFieldReference(minibatch);
    await fixture.run();
    expect(await fitted.readStatus()).toEqual(expected.status);
    expectNear(await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET), expected.history, 1e-6);

    for (const {index, value} of [
      {index: 4, value: NaN},
      {index: 4, value: -1},
      {index: 5, value: 2}
    ]) {
      const invalidParameters = fit.adamParameters.slice();
      invalidParameters[index] = value;
      fitted.adamParameters.buffer.write(invalidParameters);
      for (const validity of [Uint32Array.of(1, 1), Uint32Array.of(1, 0)]) {
        fitted.storedBands[0].validity!.buffer.write(validity);
        await fixture.run();
        expect(await fitted.readStatus()).toMatchObject({
          complete: 0,
          iterationCount: 0,
          invalidCount: 1,
          converged: 0,
          iterationLimitReached: 0
        });
        expect(await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET)).toEqual([
          NaN,
          NaN,
          NaN,
          NaN
        ]);
        expect(await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset)).toEqual(
          Array.from(fit.initialWeights)
        );
      }
    }

    fitted.adamParameters.buffer.write(fit.adamParameters);
    fitted.storedBands[0].validity!.buffer.write(Uint32Array.of(1, 1));
    await fixture.run();
    expect(await fitted.readStatus()).toEqual(expected.status);
    expectNear(await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET), expected.history, 1e-6);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it.each([63, 72])('preserves the MSE of 256 residuals of 2^-%d in GPU history', async exponent => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const residual = 2 ** -exponent;
    const {grid, fit} = makeSingleBandNeuralFieldCase(new Float32Array(256).fill(residual));
    const fitted = addFit(fixture, grid, fit);
    await fixture.run();
    const loss = (await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET))[0];
    expect(loss).toBe(residual * residual);
    expect(await fitted.readStatus()).toMatchObject({
      complete: 1,
      invalidCount: 0,
      iterationCount: 1
    });
  } finally {
    fixture.destroy();
  }
}, 30_000);

it.each([
  {targets: [2 ** -74, 0, 0, 0], expected: 0},
  {targets: [2 ** -74, 2 ** -90, 0, 0], expected: 2 ** -149},
  {targets: [2 ** -74, 2 ** -74, 2 ** -74, 0], expected: 2 ** -148}
])('rounds subnormal GPU MSE to $expected for targets $targets', async ({targets, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit} = makeSingleBandNeuralFieldCase(Float32Array.from(targets));
    const fitted = addFit(fixture, grid, fit);
    await fixture.run();
    expect((await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET))[0]).toBe(expected);
    expect(await fitted.readStatus()).toMatchObject({
      complete: 1,
      invalidCount: 0,
      iterationCount: 1
    });
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('includes the lone nonzero residual in the 257th reduction lane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const values = new Float32Array(257);
    const {grid, fit} = makeSingleBandNeuralFieldCase(values);
    const [seedLow, seedHigh, epoch] = fit.minibatchParameters;
    let largestKey = -1;
    let lastCell = 0;
    for (let cell = 0; cell < values.length; cell++) {
      const [key] = getPhilox4x32(
        [cell, epoch, 0, PHILOX_PURPOSES.fittingMinibatchOrder.id],
        [seedLow, seedHigh]
      );
      if (key >= largestKey) {
        largestKey = key;
        lastCell = cell;
      }
    }
    values[lastCell] = 2;
    const fitted = addFit(fixture, grid, fit);
    await fixture.run();
    const [initialLoss] = await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET);
    expectNear([initialLoss], [4 / 257], 1e-8);
    expect(await fitted.readStatus()).toMatchObject({
      complete: 1,
      invalidCount: 0,
      iterationCount: 1
    });
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('updates the two output biases using the MSE derivative and band count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, fit} = makeMaskedNeuralFieldCase();
    const fitted = addFit(fixture, grid, {
      ...fit,
      maximumIterations: 1,
      adamParameters: getGPUAdamStepParameterValues({
        learningRate: 0.25,
        beta1: 0,
        beta2: 0,
        epsilon: 1
      })
    });
    await fixture.run();
    expectNear(
      (await readFloats(fitted.weights.buffer, fitted.weights.view.byteOffset)).slice(-2),
      [0.125, -0.125],
      1e-6
    );
    expectNear(await readFloats(fitted.lossHistory.buffer, HISTORY_OFFSET), [1, 0.765625], 1e-6);
    expect(await fitted.readStatus()).toMatchObject({complete: 1, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
}, 30_000);
