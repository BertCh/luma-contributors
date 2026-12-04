// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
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
  evaluateSphereHarmonic,
  evaluateSphereSiren,
  fitSphereHarmonicStep,
  sampleSphereReference,
  SPHERE_DECODE_GRID,
  SPHERE_FIT_GRID,
  SPHERE_HARMONIC_WEIGHTS,
  SPHERE_INITIAL_WEIGHTS,
  SPHERE_LEARNING_RATE,
  SPHERE_MODEL,
  SPHERE_NEAR_POLE_GRID,
  SPHERE_SEAM_GRID,
  SPHERE_SHEARED_GRID
} from './sphere-field-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type DecodeInputs = Pick<
  GPURasterNeuralFieldDecodeProps,
  'model' | 'weights' | 'denseControls' | 'fitComplete'
> & {trainingGrid?: Readonly<GPURasterMetadata>};

const VALUES_OFFSET = 16;
const WEIGHTS_OFFSET = 20;
const WGSL_SINE_ABSOLUTE_ERROR = 2 ** -11;
// The hidden sine error is multiplied by 16. Each horizontal coordinate has two sine factors
// with errors <= 2^-11 and the vertical coordinate has one. The remaining margin covers
// the factor error product, f32 arithmetic, and conversion to radians.
const HARMONIC_DECODE_TOLERANCE = (16 + 2 * (0.5 + 0.25) + 0.75) * WGSL_SINE_ABSOLUTE_ERROR + 1e-4;
// One optimizer update combines both trigonometric functions with reductions. These tighter
// thresholds are regression targets for the centrally qualified device and browser.
const CENTRAL_FIT_TOLERANCE = 3e-6;
const CENTRAL_FITTED_DECODE_TOLERANCE = 6e-5;
const CENTRAL_SAME_WEIGHTS_TOLERANCE = 4e-6;

function addDecode(fixture: Fixture, id: string, grid: GPURasterMetadata, inputs: DecodeInputs) {
  const {view, graph} = fixture;
  const {trainingGrid, ...modelInputs} = inputs;
  const parameterValues =
    inputs.model.coordinateFrame === 'unit-sphere'
      ? getGPURasterNeuralFieldSphereGridParameterValues(grid)
      : getGPURasterNeuralFieldGridParameterValues(grid, trainingGrid);
  const values = view(
    'float32',
    new Float32Array(grid.width * grid.height * inputs.model.bandCount).fill(-123),
    VALUES_OFFSET
  );
  const complete = view('uint32', Uint32Array.of(9));
  const approximation = view('uint32', Uint32Array.of(9));
  const gridParameters = view('float32', parameterValues);
  graph.add(
    new GPURasterNeuralField({
      ...modelInputs,
      id,
      mode: 'decode',
      grid,
      gridParameters: gridParameters.view,
      output: {
        values: values.view,
        status: {complete: complete.view, approximation: approximation.view}
      }
    })
  );
  return {values, complete, approximation, gridParameters};
}

function expectNear(values: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(values.length).toBe(expected.length);
  for (let index = 0; index < values.length; index++) {
    expect(Number.isFinite(values[index]), `prediction or parameter ${index}`).toBe(true);
    expect(
      Math.abs(values[index] - expected[index]),
      `absolute error at ${index}`
    ).toBeLessThanOrEqual(tolerance);
  }
}

it('decodes synthetic SIREN weights at both poles, across the seam and on a sheared grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {denseControls} = initializeGPURasterNeuralField(SPHERE_MODEL, {sineFrequency: 1});
    const inputs = {
      model: SPHERE_MODEL,
      weights: fixture.view('float32', SPHERE_HARMONIC_WEIGHTS, WEIGHTS_OFFSET).view,
      denseControls: fixture.view('float32', denseControls, 8).view
    };
    const grids = [SPHERE_DECODE_GRID, SPHERE_SEAM_GRID, SPHERE_SHEARED_GRID];
    const stages = grids.map((grid, index) =>
      addDecode(fixture, `sphere-decode-${index}`, grid, inputs)
    );
    await fixture.run();
    for (const [index, grid] of grids.entries()) {
      const {values, complete, approximation} = stages[index];
      const actual = await readFloats(values.buffer, VALUES_OFFSET);
      const positions = sampleSphereReference(grid);
      expectNear(
        actual,
        positions.map(position => evaluateSphereSiren(position, SPHERE_HARMONIC_WEIGHTS)),
        HARMONIC_DECODE_TOLERANCE
      );
      // The analytic harmonic differs by at most 16 * (sqrt(14) / 64)^3 / 6.
      expectNear(actual, positions.map(evaluateSphereHarmonic), HARMONIC_DECODE_TOLERANCE + 6e-4);
      expect(await readIntegers(complete.buffer)).toEqual([1]);
      expect(await readIntegers(approximation.buffer)).toEqual([1]);
      if (index === 0) {
        for (const column of [1, 2, 3, 4]) {
          expect(actual[column]).toBe(actual[0]);
          expect(actual[10 + column]).toBe(actual[10]);
        }
        expect(actual[5]).toBe(actual[9]);
      } else if (grid === SPHERE_SEAM_GRID) {
        expect(Math.abs(actual[0] - actual[2])).toBeLessThan(0.03);
      }
    }
    // Width three makes the last cell evaluate a column index of two.
    const {values, gridParameters, complete} = stages[1];
    for (const invalidParameters of [
      Float32Array.of(1, 0, 179, 0, -60, Infinity),
      Float32Array.of(1, NaN, 179, 0, -60, 30),
      Float32Array.of(2 ** 127, 0, 179, 0, -60, 30)
    ]) {
      gridParameters.buffer.write(invalidParameters);
      await fixture.run();
      expect(await readIntegers(complete.buffer)).toEqual([0]);
      expect((await readFloats(values.buffer, VALUES_OFFSET)).every(Number.isNaN)).toBe(true);
    }
    gridParameters.buffer.write(getGPURasterNeuralFieldSphereGridParameterValues(SPHERE_SEAM_GRID));
    await fixture.run();
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect((await readFloats(values.buffer, VALUES_OFFSET)).every(Number.isFinite)).toBe(true);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('preserves longitude at a representable near-pole latitude with a high-frequency SIREN', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sineFrequency = 1e6;
    const {denseControls} = initializeGPURasterNeuralField(SPHERE_MODEL, {sineFrequency});
    const {values, complete, gridParameters} = addDecode(
      fixture,
      'near-pole',
      SPHERE_NEAR_POLE_GRID,
      {
        model: SPHERE_MODEL,
        weights: fixture.view('float32', Float32Array.of(1, 0, 0, 0, 1, 0)).view,
        denseControls: fixture.view('float32', denseControls).view
      }
    );
    const magnitude = Math.sin(sineFrequency * Math.sin((2 ** -15 * Math.PI) / 180));
    await fixture.run();
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    // WGSL permits 2^-11 error in the hidden sine and in the longitude cosine factor.
    expectNear(await readFloats(values.buffer, VALUES_OFFSET), [magnitude, -magnitude], 0.002);

    gridParameters.buffer.write(Float32Array.of(180, 0, 0, 0, 1, 90 + 2 ** -15));
    await fixture.run();
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    const poles = await readFloats(values.buffer, VALUES_OFFSET);
    expect(poles[0]).toBe(poles[1]);
    expectNear(poles, [0, 0], WGSL_SINE_ABSOLUTE_ERROR + 1e-6);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('fits a degree-one harmonic for one full-batch update and hands off weights and frame to decode', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {view, graph} = fixture;
    const reference = fitSphereHarmonicStep(SPHERE_FIT_GRID, SPHERE_INITIAL_WEIGHTS);
    const initialization = initializeGPURasterNeuralField(SPHERE_MODEL, {sineFrequency: 1});
    const gridParameters = view(
      'float32',
      getGPURasterNeuralFieldSphereGridParameterValues(SPHERE_FIT_GRID)
    );
    const weights = view('float32', new Float32Array(6), WEIGHTS_OFFSET);
    const lossHistory = view('float32', new Float32Array(2));
    const status = {
      complete: view('uint32', Uint32Array.of(9)),
      approximation: view('uint32', Uint32Array.of(9)),
      converged: view('uint32', Uint32Array.of(9)),
      invalidCount: view('uint32', Uint32Array.of(9)),
      iterationCount: view('uint32', Uint32Array.of(9)),
      iterationLimitReached: view('uint32', Uint32Array.of(9))
    };
    const fit = new GPURasterNeuralField({
      id: 'sphere-fit',
      mode: 'fit',
      grid: SPHERE_FIT_GRID,
      model: SPHERE_MODEL,
      gridParameters: gridParameters.view,
      denseControls: view('float32', initialization.denseControls, 8).view,
      initialWeights: view('float32', SPHERE_INITIAL_WEIGHTS, 12).view,
      bands: [
        {
          id: 'harmonic',
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', reference.samples, 4).view},
          validity: view('uint32', new Uint32Array(12).fill(1)).view
        }
      ],
      minibatchParameters: view('uint32', initialization.minibatchParameters).view,
      adamParameters: view(
        'float32',
        getGPUAdamStepParameterValues({
          learningRate: SPHERE_LEARNING_RATE,
          beta1: 0,
          beta2: 0,
          epsilon: 1
        })
      ).view,
      batchSize: 12,
      maximumIterations: 1,
      output: {
        weights: weights.view,
        lossHistory: lossHistory.view,
        status: {
          complete: status.complete.view,
          approximation: status.approximation.view,
          converged: status.converged.view,
          invalidCount: status.invalidCount.view,
          iterationCount: status.iterationCount.view,
          iterationLimitReached: status.iterationLimitReached.view
        }
      }
    });
    graph.add(fit);
    const decoded = addDecode(fixture, 'sphere-fit-decode', SPHERE_DECODE_GRID, fit.fittedModel!);
    await fixture.run();

    const actualWeights = await readFloats(weights.buffer, WEIGHTS_OFFSET);
    expectNear(actualWeights, reference.weights, CENTRAL_FIT_TOLERANCE);
    expectNear(await readFloats(lossHistory.buffer), reference.history, CENTRAL_FIT_TOLERANCE);
    const actual = await readFloats(decoded.values.buffer, VALUES_OFFSET);
    const positions = sampleSphereReference(SPHERE_DECODE_GRID);
    expectNear(
      actual,
      positions.map(position => evaluateSphereSiren(position, reference.weights)),
      CENTRAL_FITTED_DECODE_TOLERANCE
    );
    const storedWeights = Float32Array.from(actualWeights);
    expectNear(
      actual,
      positions.map(position => evaluateSphereSiren(position, storedWeights)),
      CENTRAL_SAME_WEIGHTS_TOLERANCE
    );
    expect(await readIntegers(status.complete.buffer)).toEqual([1]);
    expect(await readIntegers(status.approximation.buffer)).toEqual([1]);
    expect(await readIntegers(status.converged.buffer)).toEqual([0]);
    expect(await readIntegers(status.invalidCount.buffer)).toEqual([0]);
    expect(await readIntegers(status.iterationCount.buffer)).toEqual([1]);
    expect(await readIntegers(status.iterationLimitReached.buffer)).toEqual([1]);
    expect(await readIntegers(decoded.complete.buffer)).toEqual([1]);

    // The same graph evaluates the new parameter contents. Latitude 100 is invalid.
    gridParameters.buffer.write(Float32Array.of(120, 0, -180, 0, -90, 100));
    await fixture.run();
    expect(await readIntegers(status.complete.buffer)).toEqual([0]);
    expect(await readIntegers(status.invalidCount.buffer)).toEqual([1]);
    expect(await readIntegers(status.iterationCount.buffer)).toEqual([0]);
    expect(await readIntegers(status.iterationLimitReached.buffer)).toEqual([0]);
    expect((await readFloats(lossHistory.buffer)).every(Number.isNaN)).toBe(true);
    expect(await readIntegers(decoded.complete.buffer)).toEqual([0]);
    expect((await readFloats(decoded.values.buffer, VALUES_OFFSET)).every(Number.isNaN)).toBe(true);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('preserves planar words and decodes a translated destination in the stored reference frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const model = {bandCount: 1, hiddenWidths: [1], encoding: {kind: 'siren'}} as const;
    const {denseControls} = initializeGPURasterNeuralField(model, {sineFrequency: 1});
    const inputs = {
      model,
      weights: fixture.view('float32', Float32Array.of(1, 0, 0, 1, 0)).view,
      denseControls: fixture.view('float32', denseControls).view
    };
    const trainingGrid: GPURasterMetadata = {
      width: 2,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'point'
    };
    const implicit = addDecode(fixture, 'implicit-planar', trainingGrid, inputs);
    const explicit = addDecode(fixture, 'explicit-planar', trainingGrid, {
      ...inputs,
      model: {...model, coordinateFrame: 'planar'}
    });
    const translated = addDecode(
      fixture,
      'translated-planar',
      {...trainingGrid, affine: [1, 0, 1, 0, 1, 0]},
      {...inputs, trainingGrid, model: {...model, coordinateFrame: 'planar'}}
    );
    const exactBias = addDecode(fixture, 'planar-exact-bias', trainingGrid, {
      ...inputs,
      weights: fixture.view('float32', Float32Array.of(1, 0, 0, 0, 0.375)).view
    });
    await fixture.run();
    expect(await readIntegers(implicit.complete.buffer)).toEqual([1]);
    expect(await readIntegers(explicit.complete.buffer)).toEqual([1]);
    expect(await readIntegers(translated.complete.buffer)).toEqual([1]);
    expect(await readIntegers(exactBias.complete.buffer)).toEqual([1]);
    const originalWords = await readIntegers(implicit.values.buffer, VALUES_OFFSET);
    expect(await readIntegers(explicit.values.buffer, VALUES_OFFSET)).toEqual(originalWords);
    expect((await readIntegers(translated.values.buffer, VALUES_OFFSET))[0]).toBe(originalWords[1]);
    expect(await readIntegers(exactBias.values.buffer, VALUES_OFFSET)).toEqual([
      0x3ec00000, 0x3ec00000
    ]);
    expectNear(
      await readFloats(implicit.values.buffer, VALUES_OFFSET),
      [Math.sin(-0.5), Math.sin(0.5)],
      WGSL_SINE_ABSOLUTE_ERROR + 1e-6
    );
    expectNear(
      await readFloats(translated.values.buffer, VALUES_OFFSET),
      [Math.sin(0.5), Math.sin(1.5)],
      WGSL_SINE_ABSOLUTE_ERROR + 1e-6
    );
  } finally {
    fixture.destroy();
  }
}, 30_000);
