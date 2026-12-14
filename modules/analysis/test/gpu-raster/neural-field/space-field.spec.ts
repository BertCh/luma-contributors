// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/index';
import {
  getGPURasterNeuralFieldGridParameterValues,
  getGPURasterNeuralFieldSphereGridParameterValues,
  GPURasterNeuralField,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldDecodeProps
} from '../../../src/raster-analysis/neural-field/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  evaluateSpaceField,
  fitSpaceFieldReference,
  SPACE_FIELD_GRID,
  SPACE_FIELD_INITIAL,
  SPACE_FIELD_LEARNING_RATE,
  SPACE_FIELD_MASK,
  SPACE_FIELD_MODEL,
  SPACE_FIELD_ORIGIN,
  SPACE_FIELD_TIMES
} from './space-field-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const TIME_BYTE_OFFSET = 8;
const WGSL_TRIG_ABSOLUTE_ERROR = 2 ** -11;
const FLOAT32_ARITHMETIC_MARGIN = 2e-6;
const TIME_CONTEXT: GPUTemporalContext = {
  unit: 'nanosecond',
  epoch: 'unix',
  encoding: 'int64-words',
  axis: {kind: 'irregular'}
};

function getTimeWords(times: readonly bigint[]): Uint32Array {
  return getInt64TimeWords(BigInt64Array.from(times));
}

function makeTimeView(fixture: Fixture, times: readonly bigint[]) {
  const storage = fixture.view('uint32', getTimeWords(times), TIME_BYTE_OFFSET);
  return {
    buffer: storage.buffer,
    view: fixture.graph.createDataView(storage.view.buffer, {
      format: 'uint32x2',
      length: times.length,
      byteOffset: TIME_BYTE_OFFSET
    })
  };
}

function makeDecodeOutput(fixture: Fixture, length: number) {
  const values = fixture.view('float32', new Float32Array(length).fill(-123));
  const complete = fixture.view('uint32', Uint32Array.of(9));
  const approximation = fixture.view('uint32', Uint32Array.of(9));
  return {
    values,
    complete,
    approximation,
    output: {
      values: values.view,
      status: {complete: complete.view, approximation: approximation.view}
    }
  };
}

function expectNear(actual: number[], expected: ArrayLike<number>, tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(tolerance);
  }
}

function getSirenDecodeTolerance(weights: Float32Array): number {
  const maximumReadout = Math.max(Math.abs(weights[4]), Math.abs(weights[5]));
  return maximumReadout * WGSL_TRIG_ABSOLUTE_ERROR + FLOAT32_ARITHMETIC_MARGIN;
}

function addFit(
  fixture: Fixture,
  times: readonly bigint[],
  samples: Float32Array,
  mask?: Uint32Array
) {
  const {view, graph} = fixture;
  const initialization = initializeGPURasterNeuralField(SPACE_FIELD_MODEL, {sineFrequency: 1});
  const observationTimes = makeTimeView(fixture, times);
  const timeNormalization = makeTimeView(fixture, [0n, 0n]);
  const gridParameters = view(
    'float32',
    getGPURasterNeuralFieldGridParameterValues(SPACE_FIELD_GRID)
  );
  const denseControls = view('float32', initialization.denseControls);
  const weights = view('float32', new Float32Array(8));
  const lossHistory = view('float32', new Float32Array(2));
  const status = {
    complete: view('uint32', Uint32Array.of(9)),
    approximation: view('uint32', Uint32Array.of(9)),
    iterationCount: view('uint32', Uint32Array.of(9)),
    converged: view('uint32', Uint32Array.of(9)),
    iterationLimitReached: view('uint32', Uint32Array.of(9)),
    invalidCount: view('uint32', Uint32Array.of(9))
  };
  const fit = new GPURasterNeuralField({
    id: 'space-field-fit',
    mode: 'fit',
    grid: SPACE_FIELD_GRID,
    model: SPACE_FIELD_MODEL,
    gridParameters: gridParameters.view,
    denseControls: denseControls.view,
    frames: {
      layout: 'frame-major',
      values: view('float32', samples, 12).view,
      mask: mask ? view('uint32', mask, 4).view : undefined,
      observationTimes: observationTimes.view,
      temporalContext: TIME_CONTEXT
    },
    initialWeights: view('float32', SPACE_FIELD_INITIAL).view,
    minibatchParameters: view('uint32', initialization.minibatchParameters).view,
    adamParameters: view(
      'float32',
      getGPUAdamStepParameterValues({
        learningRate: SPACE_FIELD_LEARNING_RATE,
        beta1: 0,
        beta2: 0,
        epsilon: 1
      })
    ).view,
    batchSize: samples.length / SPACE_FIELD_MODEL.bandCount,
    maximumIterations: 1,
    output: {
      weights: weights.view,
      timeNormalization: timeNormalization.view,
      lossHistory: lossHistory.view,
      status: {
        approximation: status.approximation.view,
        complete: status.complete.view,
        iterationCount: status.iterationCount.view,
        converged: status.converged.view,
        iterationLimitReached: status.iterationLimitReached.view,
        invalidCount: status.invalidCount.view
      }
    }
  });
  graph.add(fit);
  expect(fit.fittedModel!.timeNormalization).toBe(timeNormalization.view);
  return {
    fit,
    observationTimes,
    timeNormalization,
    gridParameters,
    denseControls,
    weights,
    lossHistory,
    status
  };
}

function importFitView<Format extends 'float32' | 'uint32' | 'uint32x2'>(
  {graph}: Fixture,
  id: string,
  {buffer, view}: {buffer: Buffer; view: GraphDataView<Format>}
): GraphDataView<Format> {
  const handle = graph.importBuffer(
    {id, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return graph.createDataView(handle, {
    format: view.format,
    length: view.length,
    byteOffset: view.byteOffset
  });
}

function addDecodeFromFit(fixture: Fixture, fitted: ReturnType<typeof addFit>, time: bigint) {
  const descriptor = fitted.fit.fittedModel!;
  const query = makeTimeView(fixture, [time]);
  const decoded = makeDecodeOutput(fixture, 4);
  fixture.graph.add(
    new GPURasterNeuralField({
      id: 'space-field-query',
      mode: 'decode',
      model: descriptor.model,
      temporalContext: descriptor.temporalContext,
      grid: SPACE_FIELD_GRID,
      gridParameters: importFitView(fixture, 'fitted-grid', fitted.gridParameters),
      weights: importFitView(fixture, 'fitted-weights', fitted.weights),
      denseControls: importFitView(fixture, 'fitted-controls', fitted.denseControls),
      fitComplete: importFitView(fixture, 'fitted-complete', fitted.status.complete),
      timeNormalization: importFitView(
        fixture,
        'fitted-time-normalization',
        fitted.timeNormalization
      ),
      queryTime: query.view,
      output: decoded.output
    })
  );
  return {query, decoded};
}

it('fits once and repeats endpoint queries in a decode-only graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fitFixture = makeSpatialFixture(device);
  const decodeFixture = makeSpatialFixture(device);
  try {
    const reference = fitSpaceFieldReference();
    const fitted = addFit(fitFixture, SPACE_FIELD_TIMES, reference.samples, SPACE_FIELD_MASK);
    const {weights, timeNormalization, lossHistory, status} = fitted;
    await fitFixture.run();
    const fittedWeights = Float32Array.from(await readFloats(weights.buffer));
    // With |residual| <= 0.5 here, sine and cosine error contribute at most twice the trig
    // bound to a gradient. The one-step Adam update is Lipschitz with the learning rate.
    const weightTolerance =
      2 * WGSL_TRIG_ABSOLUTE_ERROR * SPACE_FIELD_LEARNING_RATE + FLOAT32_ARITHMETIC_MARGIN;
    expectNear(Array.from(fittedWeights), reference.weights, weightTolerance);
    expectNear(await readFloats(lossHistory.buffer), reference.history, 0.001);
    const normalizationWords = Array.from(
      getTimeWords([SPACE_FIELD_TIMES[0], SPACE_FIELD_TIMES[3]])
    );
    expect(await readIntegers(timeNormalization.buffer, TIME_BYTE_OFFSET)).toEqual(
      normalizationWords
    );
    expect(await readIntegers(status.complete.buffer)).toEqual([1]);
    expect(await readIntegers(status.approximation.buffer)).toEqual([1]);
    expect(await readIntegers(status.iterationCount.buffer)).toEqual([1]);
    expect(await readIntegers(status.converged.buffer)).toEqual([0]);
    expect(await readIntegers(status.iterationLimitReached.buffer)).toEqual([1]);
    expect(await readIntegers(status.invalidCount.buffer)).toEqual([0]);

    const {query, decoded} = addDecodeFromFit(decodeFixture, fitted, SPACE_FIELD_ORIGIN);
    const endpoints = new Map<number, number[]>();
    for (const offset of [0, 12, 6, -3, 12, 0]) {
      query.buffer.write(getTimeWords([SPACE_FIELD_ORIGIN + BigInt(offset)]), TIME_BYTE_OFFSET);
      await decodeFixture.run();
      expect(await readIntegers(decoded.complete.buffer)).toEqual([1]);
      expect(await readIntegers(decoded.approximation.buffer)).toEqual([1]);
      expect(await readIntegers(timeNormalization.buffer, TIME_BYTE_OFFSET)).toEqual(
        normalizationWords
      );
      const actual = await readFloats(decoded.values.buffer);
      expectNear(
        actual,
        evaluateSpaceField(fittedWeights, offset),
        getSirenDecodeTolerance(fittedWeights)
      );
      const previous = endpoints.get(offset);
      const words = await readIntegers(decoded.values.buffer);
      if (previous) expect(words).toEqual(previous);
      else if (offset === 0 || offset === 12) endpoints.set(offset, words);
    }
  } finally {
    decodeFixture.destroy();
    fitFixture.destroy();
  }
}, 30_000);

it('stops updates and suppresses decode for duplicate and reversed interior acquisitions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fitFixture = makeSpatialFixture(device);
  const decodeFixture = makeSpatialFixture(device);
  try {
    const {samples} = fitSpaceFieldReference();
    const fitted = addFit(fitFixture, [0n, 3n, 8n, 12n], samples, SPACE_FIELD_MASK);
    const {observationTimes, timeNormalization, weights, lossHistory, status} = fitted;
    const {query, decoded} = addDecodeFromFit(decodeFixture, fitted, 12n);
    await fitFixture.run();
    await decodeFixture.run();
    expect(await readIntegers(decoded.complete.buffer)).toEqual([1]);
    const endpointWords = await readIntegers(decoded.values.buffer);

    for (const malformed of [
      [0n, 3n, 3n, 12n],
      [0n, 8n, 3n, 12n]
    ]) {
      observationTimes.buffer.write(getTimeWords(malformed), TIME_BYTE_OFFSET);
      await fitFixture.run();
      await decodeFixture.run();
      expect(await readIntegers(status.complete.buffer)).toEqual([0]);
      expect(await readIntegers(status.invalidCount.buffer)).toEqual([1]);
      expect(await readIntegers(status.iterationCount.buffer)).toEqual([0]);
      expect(await readIntegers(status.converged.buffer)).toEqual([0]);
      expect(await readIntegers(status.iterationLimitReached.buffer)).toEqual([0]);
      expect(await readFloats(weights.buffer)).toEqual(Array.from(SPACE_FIELD_INITIAL));
      expect((await readFloats(lossHistory.buffer)).every(Number.isNaN)).toBe(true);
      expect(await readIntegers(decoded.complete.buffer)).toEqual([0]);
      expect((await readFloats(decoded.values.buffer)).every(Number.isNaN)).toBe(true);
    }

    const movedTimes = [101n, 104n, 109n, 113n];
    observationTimes.buffer.write(getTimeWords(movedTimes), TIME_BYTE_OFFSET);
    query.buffer.write(getTimeWords([movedTimes[3]]), TIME_BYTE_OFFSET);
    await fitFixture.run();
    await decodeFixture.run();
    expect(await readIntegers(timeNormalization.buffer, TIME_BYTE_OFFSET)).toEqual(
      Array.from(getTimeWords([movedTimes[0], movedTimes[3]]))
    );
    expect(await readIntegers(decoded.complete.buffer)).toEqual([1]);
    expect(await readIntegers(decoded.values.buffer)).toEqual(endpointWords);
  } finally {
    decodeFixture.destroy();
    fitFixture.destroy();
  }
}, 30_000);

it('fits a signed acquisition axis and decodes the middle acquisition at a quarter interval', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fitFixture = makeSpatialFixture(device);
  const decodeFixture = makeSpatialFixture(device);
  try {
    // Truth equals the initializer at normalized times 0, 1/4 and 1, so initial loss is
    // bounded by the squared forward error. Using the frame index would give 1/2 in the middle.
    const samples = Float32Array.from(
      [0, 3, 12].flatMap(offset => evaluateSpaceField(SPACE_FIELD_INITIAL, offset))
    );
    const fitted = addFit(fitFixture, [-3n, 0n, 9n], samples);
    await fitFixture.run();
    expect(await readIntegers(fitted.status.complete.buffer)).toEqual([1]);
    expect(await readIntegers(fitted.timeNormalization.buffer, TIME_BYTE_OFFSET)).toEqual(
      Array.from(getTimeWords([-3n, 9n]))
    );
    const [initialLoss] = await readFloats(fitted.lossHistory.buffer);
    expect(initialLoss).toBeGreaterThanOrEqual(0);
    expect(initialLoss).toBeLessThanOrEqual(getSirenDecodeTolerance(SPACE_FIELD_INITIAL) ** 2);
    const weights = Float32Array.from(await readFloats(fitted.weights.buffer));
    const {decoded} = addDecodeFromFit(decodeFixture, fitted, 0n);
    await decodeFixture.run();
    expect(await readIntegers(decoded.complete.buffer)).toEqual([1]);
    expectNear(
      await readFloats(decoded.values.buffer),
      evaluateSpaceField(weights, 3),
      getSirenDecodeTolerance(weights)
    );
  } finally {
    decodeFixture.destroy();
    fitFixture.destroy();
  }
}, 30_000);

it('decodes fixed Fourier time coefficients and keeps time at a WGS84 pole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {view, graph} = fixture;
    const normalization = makeTimeView(fixture, [SPACE_FIELD_TIMES[0], SPACE_FIELD_TIMES[3]]);
    const query = makeTimeView(fixture, [SPACE_FIELD_ORIGIN + 6n]);
    const common = {
      mode: 'decode',
      queryTime: query.view,
      timeNormalization: normalization.view,
      temporalContext: TIME_CONTEXT
    } as const;
    const fourierModel = {
      ...SPACE_FIELD_MODEL,
      bandCount: 1,
      hiddenWidths: [],
      encoding: {kind: 'fourier', frequencyCount: 2}
    } as const;
    const fourier = makeDecodeOutput(fixture, 2);
    const fourierProps: GPURasterNeuralFieldDecodeProps = {
      ...common,
      id: 'space-fourier',
      model: fourierModel,
      grid: SPACE_FIELD_GRID,
      gridParameters: view('float32', getGPURasterNeuralFieldGridParameterValues(SPACE_FIELD_GRID))
        .view,
      denseControls: view('float32', initializeGPURasterNeuralField(fourierModel).denseControls)
        .view,
      frequencies: view('float32', Float32Array.of(1 / 4, 1 / 16, 1 / 8, -1 / 8, 3 / 16, 1 / 2))
        .view,
      weights: view('float32', Float32Array.of(0, 1, 0.5, 0, 0)).view,
      output: fourier.output
    };
    graph.add(new GPURasterNeuralField(fourierProps));

    const sphereModel = {
      ...SPACE_FIELD_MODEL,
      bandCount: 1,
      coordinateFrame: 'unit-sphere'
    } as const;
    const pole = {...SPACE_FIELD_GRID, affine: [180, 0, 0, 0, -1, 90] as const};
    const sphere = makeDecodeOutput(fixture, 2);
    graph.add(
      new GPURasterNeuralField({
        ...common,
        id: 'space-sphere',
        model: sphereModel,
        grid: pole,
        gridParameters: view('float32', getGPURasterNeuralFieldSphereGridParameterValues(pole))
          .view,
        denseControls: view(
          'float32',
          initializeGPURasterNeuralField(sphereModel, {sineFrequency: 1}).denseControls
        ).view,
        weights: view('float32', Float32Array.of(0, 0, 0.125, 0.5, 0, 1, 0)).view,
        output: sphere.output
      })
    );
    await fixture.run();
    expect(await readIntegers(fourier.complete.buffer)).toEqual([1]);
    // At t = 1/2 and x = ±1/2, the two phases in cycles are (-1/16, 5/16) and
    // (3/16, 3/16). The readout is sin(first angle) + 0.5 * cos(second angle).
    expectNear(
      await readFloats(fourier.values.buffer),
      [
        Math.sin(-Math.PI / 8) + 0.5 * Math.cos((5 * Math.PI) / 8),
        Math.sin((3 * Math.PI) / 8) + 0.5 * Math.cos((3 * Math.PI) / 8)
      ],
      1.5 * WGSL_TRIG_ABSOLUTE_ERROR + FLOAT32_ARITHMETIC_MARGIN
    );
    expect(await readIntegers(sphere.complete.buffer)).toEqual([1]);
    expectNear(
      await readFloats(sphere.values.buffer),
      [Math.sin(0.375), Math.sin(0.375)],
      WGSL_TRIG_ABSOLUTE_ERROR + FLOAT32_ARITHMETIC_MARGIN
    );

    normalization.buffer.write(
      getTimeWords([SPACE_FIELD_ORIGIN, SPACE_FIELD_ORIGIN]),
      TIME_BYTE_OFFSET
    );
    await fixture.run();
    for (const decoded of [fourier, sphere]) {
      expect(await readIntegers(decoded.complete.buffer)).toEqual([0]);
      expect((await readFloats(decoded.values.buffer)).every(Number.isNaN)).toBe(true);
    }
  } finally {
    fixture.destroy();
  }
}, 30_000);
