// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUVolumeSplatFit,
  getGPUVolumeSplatFitParameterValues,
  type GPUVolumeSplatFitOutput
} from '../../../src/splat-analysis/volume-fit/index';
import {
  GPUVolumeSplatFitSequence,
  type GPUVolumeSplatFitSequenceProps
} from '../../../src/splat-analysis/volume-fit/sequence/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  evaluateGaussianSum,
  type ReferenceGaussian,
  type ReferenceVolume
} from './volume-splat-fit-reference';
import {measureFrameError, sampleAnalyticVolume} from './volume-splat-fit-sequence-reference';
import {makeSequenceOutput, type VolumeFitTestFormat} from './volume-splat-fit-sequence-test-utils';

const BYTE_OFFSET = 12;
const GUARD_WORD = 0x12345678;

function makeFixture(device: Device) {
  const fixture = makeSpatialFixture(device);
  const allocations = new Map<GraphDataView, Buffer>();
  function outputView<Format extends VolumeFitTestFormat>(format: Format, length: number) {
    const components = format === 'float32x3' ? 3 : format === 'float32x4' ? 4 : 1;
    const {buffer, view: packedWords} = fixture.view(
      'uint32',
      new Uint32Array(length * components + 1).fill(GUARD_WORD),
      BYTE_OFFSET
    );
    const view = fixture.graph.createDataView(packedWords.buffer, {
      format,
      length,
      byteOffset: BYTE_OFFSET
    });
    allocations.set(view, buffer);
    return view;
  }
  async function read(view: GraphDataView, raw = false) {
    const buffer = allocations.get(view);
    if (!buffer) throw new Error('Expected an output from the volume fit sequence fixture');
    const readOutput = raw || view.format === 'uint32' ? readIntegers : readFloats;
    const words = await readOutput(buffer, BYTE_OFFSET);
    const guard =
      readOutput === readIntegers
        ? GUARD_WORD
        : new Float32Array(new Uint32Array([GUARD_WORD]).buffer)[0];
    expect(words.pop()).toBe(guard);
    return words;
  }
  async function snapshotSingleFrame({
    splats,
    densityScale,
    error,
    status
  }: GPUVolumeSplatFitOutput) {
    const views = [
      ...Object.values(splats),
      densityScale,
      ...Object.values(error),
      ...Object.values(status)
    ];
    return Promise.all(views.map(view => read(view, true)));
  }
  async function readGaussians(output: GPUVolumeSplatFitOutput): Promise<ReferenceGaussian[]> {
    const [positions, scales, opacities, densityScale] = await Promise.all([
      read(output.splats.positions),
      read(output.splats.scales),
      read(output.splats.opacities),
      read(output.densityScale)
    ]);
    return opacities.map((opacity, splat) => {
      const first = 3 * splat;
      return {
        centre: [positions[first], positions[first + 1], positions[first + 2]],
        sigma: [scales[first], scales[first + 1], scales[first + 2]],
        amplitude: opacity * densityScale[0]
      };
    });
  }
  async function readError(error: GPUVolumeSplatFitOutput['error']) {
    const [maximum, rootMeanSquare, signalToNoise, count, limited] = await Promise.all([
      read(error.maximumAbsoluteError),
      read(error.rootMeanSquaredError),
      read(error.peakSignalToNoiseRatio),
      read(error.validCount),
      read(error.precisionLimited)
    ]);
    return {
      maximumAbsoluteError: maximum[0],
      rootMeanSquaredError: rootMeanSquare[0],
      peakSignalToNoiseRatio: signalToNoise[0],
      validCount: count[0],
      precisionLimited: limited[0]
    };
  }
  function frame(volume: ReferenceVolume, splatCount: number) {
    const tileCount = volume.dimensions.reduce((count, axis) => count * Math.ceil(axis / 4), 1);
    const density = fixture.view('float32', volume.values, BYTE_OFFSET);
    return {
      density,
      frame: {
        volume: {
          values: density.view,
          validity: volume.validity && fixture.view('uint32', volume.validity, BYTE_OFFSET).view
        },
        output: makeSequenceOutput(outputView, splatCount, tileCount)
      }
    };
  }
  return {...fixture, frame, read, readError, readGaussians, snapshotSingleFrame};
}

function expectFiniteNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function expectMeasuredError(
  actual: Awaited<ReturnType<ReturnType<typeof makeFixture>['readError']>>,
  expected: ReturnType<typeof measureFrameError>
) {
  expect(actual.validCount).toBe(expected.validCount);
  expect(actual.precisionLimited).toBe(0);
  if (expected.validCount === 0) {
    expect(actual.maximumAbsoluteError).toBeNaN();
    expect(actual.rootMeanSquaredError).toBeNaN();
    expect(actual.peakSignalToNoiseRatio).toBeNaN();
    return;
  }
  expectFiniteNear(actual.maximumAbsoluteError, expected.maximumAbsoluteError, 3e-6);
  expectFiniteNear(actual.rootMeanSquaredError, expected.rootMeanSquaredError, 3e-6);
  if (expected.peakSignalToNoiseRatio === Infinity) {
    expect(actual.peakSignalToNoiseRatio).toBe(Infinity);
  } else {
    expectFiniteNear(actual.peakSignalToNoiseRatio, expected.peakSignalToNoiseRatio, 0.002);
  }
}

it('tracks a translated analytic Gaussian', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const dimensions = [5, 3, 3] as const;
    const origin = [-8, 2, 4] as const;
    const cellSize = 2;
    const initial = {centre: [-3, 5, 7], sigma: [2, 2, 2], amplitude: 2} as const;
    const translated = {...initial, centre: [-1, 5, 7], amplitude: 4} as const;
    // Anchor the initial seed at the exact peak. The second frame trains on the entire volume.
    const validity = new Uint32Array(45);
    validity[2 + 5 * (1 + 3)] = 1;
    const first = {
      dimensions,
      values: sampleAnalyticVolume(dimensions, [initial], origin, cellSize),
      validity
    };
    const second = {
      dimensions,
      values: sampleAnalyticVolume(dimensions, [translated], origin, cellSize)
    };
    const frames = [fixture.frame(first, 1).frame, fixture.frame(second, 1).frame];
    const commonProps = {
      search: 'exhaustive',
      dimensions,
      splatCount: 1,
      batchSize: 45,
      maximumIterations: 128,
      parameters: fixture.view(
        'float32',
        getGPUVolumeSplatFitParameterValues({origin, cellSize, learningRate: 0.035}),
        BYTE_OFFSET
      ).view
    } as const;
    fixture.graph.add(new GPUVolumeSplatFitSequence({...commonProps, frames}));
    await fixture.run();

    expect(await fixture.readGaussians(frames[0].output)).toEqual([initial]);
    expectMeasuredError(
      await fixture.readError(frames[0].output.frameError),
      measureFrameError(first, [initial], origin, cellSize)
    );

    const [tracked] = await fixture.readGaussians(frames[1].output);
    for (const axis of [0, 1, 2]) {
      expectFiniteNear(tracked.centre[axis], translated.centre[axis], 0.04);
      expectFiniteNear(tracked.sigma[axis], translated.sigma[axis], 0.09);
    }
    expectFiniteNear(tracked.amplitude, translated.amplitude, 0.12);
    expect(await fixture.read(frames[1].output.status.validity)).toEqual([1]);
    expect(await fixture.read(frames[1].output.status.iterationCount)).toEqual([128]);
    const expected = measureFrameError(second, [tracked], origin, cellSize);
    const actual = await fixture.readError(frames[1].output.frameError);
    expectMeasuredError(actual, expected);
    expect(actual.rootMeanSquaredError).toBeLessThan(0.04);
    expect(
      measureFrameError(second, [initial], origin, cellSize).rootMeanSquaredError
    ).toBeGreaterThan(0.5);
  } finally {
    fixture.destroy();
  }
});

it('retains optimized geometry across a failure and matches standalone words after a nonzero update', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const dimensions = [3, 1, 1] as const;
    const learningRate = 0.05;
    const peak = new Float32Array([0, 1, 0]);
    const training = {dimensions, values: peak, validity: new Uint32Array([0, 1, 1])};
    const volumes = [
      training,
      {dimensions, values: new Float32Array(3).fill(NaN)},
      {dimensions, values: new Float32Array(3)},
      {dimensions, values: peak, validity: new Uint32Array([0, 1, 0])}
    ];
    const frames = volumes.map(volume => fixture.frame(volume, 1).frame);
    const [trained, failed, zero, resumed] = frames.map(frame => frame.output);
    const seed = fixture.frame(training, 1).frame;
    const standalone = fixture.frame(training, 1).frame;
    const singleFrame = fixture.frame(training, 1).frame;
    const settings = {
      search: 'exhaustive',
      dimensions,
      splatCount: 1,
      batchSize: 3,
      maximumIterations: 1,
      parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues({learningRate})).view
    } as const;
    fixture.graph.add(new GPUVolumeSplatFitSequence({...settings, frames}));
    fixture.graph.add(new GPUVolumeSplatFit({...settings, ...standalone}));
    fixture.graph.add(
      new GPUVolumeSplatFit({...settings, ...seed, id: 'zero-budget-seed', maximumIterations: 0})
    );
    fixture.graph.add(
      new GPUVolumeSplatFitSequence({...settings, id: 'one-frame-sequence', frames: [singleFrame]})
    );
    await fixture.run();

    const readGeometryWords = ({splats}: GPUVolumeSplatFitOutput) =>
      Promise.all([fixture.read(splats.positions, true), fixture.read(splats.scales, true)]);
    const trainedWords = await readGeometryWords(trained);
    const [seedPositions, seedScales] = await readGeometryWords(seed.output);
    expect(trainedWords[0]).not.toEqual(seedPositions);
    expect(trainedWords[1]).not.toEqual(seedScales);
    expect(await fixture.read(trained.status.iterationCount)).toEqual([1]);

    // The centre voxel is the only seed and has zero residual there. At distance one,
    // the residual and each x-centre/log-scale/amplitude derivative are exp(-1/2).
    // The factor of two from squared error cancels the two-voxel mean.
    const gradient = Math.exp(-1);
    const epsilon = 1e-8;
    const step = (learningRate * gradient) / (gradient + epsilon);
    const optimizedCentre = 1.5 - step;
    const optimizedScale = Math.exp(-step);
    const [optimized] = await fixture.readGaussians(trained);
    expectFiniteNear(optimized.centre[0], optimizedCentre, 2e-6);
    expectFiniteNear(optimized.sigma[0], optimizedScale, 2e-6);
    expectFiniteNear(optimized.amplitude, 1 - step, 2e-6);

    const standaloneWords = await fixture.snapshotSingleFrame(standalone.output);
    expect(await fixture.snapshotSingleFrame(singleFrame.output)).toEqual(standaloneWords);
    expect(await fixture.snapshotSingleFrame(trained)).toEqual(standaloneWords);

    expect(await fixture.read(failed.status.validity)).toEqual([0]);
    expect(await fixture.read(zero.status.validity)).toEqual([1]);
    expect(await fixture.read(zero.status.iterationCount)).toEqual([0]);
    expect(await fixture.read(zero.splats.opacities)).toEqual([0]);
    expect(await readGeometryWords(zero)).toEqual(trainedWords);

    // From zero amplitude the new peak produces only an amplitude gradient at its one included
    // voxel. With fresh moments, centre and scale have exact zero updates.
    const distanceInSigmas = (1.5 - optimizedCentre) / optimizedScale;
    const gradientMagnitude = 2 * Math.exp(-0.5 * distanceInSigmas ** 2);
    const [recovered] = await fixture.readGaussians(resumed);
    expect(await fixture.read(resumed.status.iterationCount)).toEqual([1]);
    expect(await readGeometryWords(resumed)).toEqual(trainedWords);
    expectFiniteNear(
      recovered.amplitude,
      (learningRate * gradientMagnitude) / (gradientMagnitude + epsilon),
      2e-6
    );
  } finally {
    fixture.destroy();
  }
});

it('holds distinct slots on repeated data, skips failed frames and clears accepted state on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const dimensions = [5, 1, 1] as const;
    const constant = new Float32Array([1, 0, 0, 0, 0.01]);
    const invalid = new Float32Array([NaN, -1, Infinity, NaN, -2]);
    const moved = new Float32Array([0, 0, 0, 0, 2]);
    const zero = new Float32Array(5);
    const volumes: ReferenceVolume[] = [constant, constant, invalid, moved, zero, constant].map(
      values => ({dimensions, values})
    );
    const entries = volumes.map(volume => fixture.frame(volume, 3));
    const frames = entries.map(entry => entry.frame);
    const outputs = frames.map(frame => frame.output);
    const props: GPUVolumeSplatFitSequenceProps = {
      search: 'exhaustive',
      frames,
      dimensions,
      splatCount: 3,
      batchSize: 5,
      maximumIterations: 0,
      parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues({seed: 0})).view
    };
    fixture.graph.add(new GPUVolumeSplatFitSequence(props));
    await fixture.run();

    // Seed 0 selects the dim voxel in slot 2 (its rank fraction is about 0.99572).
    const initialPositions = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 4.5, 0.5, 0.5];
    expect(await fixture.read(outputs[0].splats.positions)).toEqual(initialPositions);
    expect(await fixture.snapshotSingleFrame(outputs[1])).toEqual(
      await fixture.snapshotSingleFrame(outputs[0])
    );
    expect(await fixture.read(outputs[2].status.validity)).toEqual([0]);
    expect(await fixture.read(outputs[2].status.invalidCount)).toEqual([5]);
    expect(await fixture.read(outputs[2].splats.positions)).toEqual(new Array(9).fill(0));
    expect(await fixture.read(outputs[2].densityScale)).toEqual([0]);
    expect(await fixture.read(outputs[3].splats.positions)).toEqual(initialPositions);
    expect(await fixture.read(outputs[3].splats.opacities, true)).toEqual(
      await fixture.read(outputs[0].splats.opacities, true)
    );
    expect(await fixture.read(outputs[3].densityScale)).toEqual([2]);
    expect(await fixture.read(outputs[3].status.iterationLimitReached)).toEqual([1]);
    expect(await fixture.read(outputs[4].splats.positions)).toEqual(initialPositions);
    expect(await fixture.read(outputs[4].status.converged)).toEqual([1]);
    expect(await fixture.read(outputs[5].splats.positions)).toEqual(initialPositions);
    expect(await fixture.read(outputs[5].splats.opacities)).toEqual([0, 0, 0]);

    for (const [index, output] of outputs.entries()) {
      const coefficients = await fixture.readGaussians(output);
      expectMeasuredError(
        await fixture.readError(output.frameError),
        measureFrameError(volumes[index], coefficients)
      );
    }
    // With three initial failures on replay, the first usable frame must cold-start at the
    // only positive voxel. Any carry leaking from the preceding encoding has a different slot 0.
    entries[0].density.buffer.write(invalid, BYTE_OFFSET);
    entries[1].density.buffer.write(invalid, BYTE_OFFSET);
    await fixture.run();
    expect(await fixture.read(outputs[0].status.validity)).toEqual([0]);
    expect(await fixture.read(outputs[1].status.validity)).toEqual([0]);
    expect(await fixture.read(outputs[3].splats.positions)).toEqual([
      4.5, 0.5, 0.5, 4.5, 0.5, 0.5, 4.5, 0.5, 0.5
    ]);
    expectMeasuredError(
      await fixture.readError(outputs[1].frameError),
      measureFrameError(volumes[2], [])
    );
  } finally {
    fixture.destroy();
  }
});

it('propagates a precision-limited tile into whole-frame metrics without dropping its voxels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const dimensions = [20, 1, 1] as const;
    const values = new Float32Array(20);
    values[0] = 1e30;
    const {frame} = fixture.frame({dimensions, values}, 1);
    fixture.graph.add(
      new GPUVolumeSplatFitSequence({
        search: 'exhaustive',
        frames: [frame],
        dimensions,
        splatCount: 1,
        batchSize: 1,
        maximumIterations: 0,
        parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues()).view
      })
    );
    await fixture.run();
    const [gaussian] = await fixture.readGaussians(frame.output);
    const expectedNormalizedTail = Math.exp(-128);
    const decodedTail = evaluateGaussianSum([16.5, 0.5, 0.5], [gaussian]);
    const minimumNormal = 2 ** -126;
    expectFiniteNear(decodedTail / (values[0] * expectedNormalizedTail), 1, 1e-7);
    expect(decodedTail / values[0]).toBeLessThan(minimumNormal);
    expect(decodedTail).toBeGreaterThanOrEqual(minimumNormal);
    const tileFlags = await fixture.read(frame.output.error.precisionLimited);
    expect(tileFlags[0]).toBe(0);
    expect(tileFlags[4]).toBe(1);
    expect(await fixture.readError(frame.output.frameError)).toEqual({
      maximumAbsoluteError: NaN,
      rootMeanSquaredError: NaN,
      peakSignalToNoiseRatio: NaN,
      validCount: 20,
      precisionLimited: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('flags subnormal whole-frame RMSE and reports error within the normal range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  try {
    const dimensions = [4, 1, 1] as const;
    const minimumNormal = 2 ** -126;
    const volumes = [0, minimumNormal, 4 * minimumNormal].map(peak => ({
      dimensions,
      values: new Float32Array([peak, 0, 0, 0])
    }));
    const frames = volumes.map(volume => fixture.frame(volume, 1).frame);
    fixture.graph.add(
      new GPUVolumeSplatFitSequence({
        search: 'exhaustive',
        dimensions,
        frames,
        splatCount: 1,
        batchSize: 4,
        maximumIterations: 0,
        parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues()).view
      })
    );
    await fixture.run();

    const [, subnormal, normal] = frames.map(frame => frame.output);
    expect(await fixture.read(subnormal.status.validity)).toEqual([1]);
    expect(await fixture.read(subnormal.splats.opacities)).toEqual([0]);
    expect(await fixture.read(subnormal.error.precisionLimited)).toEqual([0]);
    expect(measureFrameError(volumes[1], []).rootMeanSquaredError).toBe(2 ** -127);
    expect(await fixture.readError(subnormal.frameError)).toEqual({
      maximumAbsoluteError: NaN,
      rootMeanSquaredError: NaN,
      peakSignalToNoiseRatio: NaN,
      validCount: 4,
      precisionLimited: 1
    });

    const normalError = await fixture.readError(normal.frameError);
    expect(normalError.validCount).toBe(4);
    expect(normalError.precisionLimited).toBe(0);
    expect(normalError.maximumAbsoluteError).toBe(4 * minimumNormal);
    expectFiniteNear(normalError.rootMeanSquaredError / minimumNormal, 2, 1e-6);
    expectFiniteNear(normalError.peakSignalToNoiseRatio, 20 * Math.log10(2), 1e-4);
  } finally {
    fixture.destroy();
  }
});
