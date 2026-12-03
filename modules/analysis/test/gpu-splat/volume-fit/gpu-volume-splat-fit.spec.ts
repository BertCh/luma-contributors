// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUVolumeSplatFit,
  getGPUVolumeSplatFitParameterValues,
  type GPUVolumeSplatFitOutput,
  type GPUVolumeSplatFitProps
} from '../../../src/splat-analysis/volume-fit/index';
import {VOLUME_FIT_DRAW_WGSL} from '../../../src/splat-analysis/volume-fit/volume-fit-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  evaluateGaussianSum,
  fitReferenceVolume,
  getReferenceVoxelCentre,
  measureReferenceVolume,
  type ReferenceGaussian,
  type ReferenceVolume
} from './volume-splat-fit-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const OFFSET = 12;
const GUARD = 173;

function makeOutput(fixture: Fixture, splatCount: number, tileCount: number) {
  function field<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    rows: number
  ) {
    const components = format === 'float32x3' ? 3 : format === 'float32x4' ? 4 : 1;
    const words = rows * components;
    const allocation =
      format === 'uint32'
        ? fixture.view('uint32', new Uint32Array(words + 1).fill(GUARD), OFFSET)
        : fixture.view('float32', new Float32Array(words + 1).fill(GUARD), OFFSET);
    return {
      view: fixture.graph.createDataView(allocation.view.buffer, {
        format,
        length: rows,
        byteOffset: OFFSET
      }),
      read: async () => {
        const values = await (format === 'uint32' ? readIntegers : readFloats)(
          allocation.buffer,
          OFFSET
        );
        expect(values[words]).toBe(GUARD);
        return values.slice(0, words);
      }
    };
  }
  const positions = field('float32x3', splatCount);
  const scales = field('float32x3', splatCount);
  const rotations = field('float32x4', splatCount);
  const opacities = field('float32', splatCount);
  const densityScale = field('float32', 1);
  const maximumAbsoluteError = field('float32', tileCount);
  const rootMeanSquaredError = field('float32', tileCount);
  const peakSignalToNoiseRatio = field('float32', tileCount);
  const validCount = field('uint32', tileCount);
  const precisionLimited = field('uint32', tileCount);
  const validity = field('uint32', 1);
  const iterationCount = field('uint32', 1);
  const converged = field('uint32', 1);
  const iterationLimitReached = field('uint32', 1);
  const invalidCount = field('uint32', 1);
  const approximation = field('uint32', 1);
  const output: GPUVolumeSplatFitOutput = {
    splats: {
      positions: positions.view,
      scales: scales.view,
      rotations: rotations.view,
      opacities: opacities.view
    },
    densityScale: densityScale.view,
    error: {
      maximumAbsoluteError: maximumAbsoluteError.view,
      rootMeanSquaredError: rootMeanSquaredError.view,
      peakSignalToNoiseRatio: peakSignalToNoiseRatio.view,
      validCount: validCount.view,
      precisionLimited: precisionLimited.view
    },
    status: {
      validity: validity.view,
      iterationCount: iterationCount.view,
      converged: converged.view,
      iterationLimitReached: iterationLimitReached.view,
      invalidCount: invalidCount.view,
      approximation: approximation.view
    }
  };
  return {
    output,
    read: async () => {
      const [
        centres,
        sigmas,
        quaternionWords,
        amplitudes,
        peak,
        maximum,
        rootMeanSquare,
        signalToNoise,
        count,
        limited,
        ...status
      ] = await Promise.all([
        positions.read(),
        scales.read(),
        rotations.read(),
        opacities.read(),
        densityScale.read(),
        maximumAbsoluteError.read(),
        rootMeanSquaredError.read(),
        peakSignalToNoiseRatio.read(),
        validCount.read(),
        precisionLimited.read(),
        validity.read(),
        iterationCount.read(),
        converged.read(),
        iterationLimitReached.read(),
        invalidCount.read(),
        approximation.read()
      ]);
      const gaussians: ReferenceGaussian[] = amplitudes.map((opacity, splat) => {
        const position = splat * 3;
        expect(quaternionWords.slice(splat * 4, splat * 4 + 4)).toEqual([1, 0, 0, 0]);
        return {
          centre: [centres[position], centres[position + 1], centres[position + 2]],
          sigma: [sigmas[position], sigmas[position + 1], sigmas[position + 2]],
          amplitude: opacity * peak[0]
        };
      });
      return {
        gaussians,
        opacities: amplitudes,
        rotations: quaternionWords,
        peak: peak[0],
        maximum,
        rootMeanSquare,
        signalToNoise,
        count,
        limited,
        status: status.flat()
      };
    }
  };
}

function expectFiniteNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(
    tolerance * Math.max(1, Math.abs(expected))
  );
}

function expectGaussiansNear(
  actual: ReferenceGaussian[],
  expected: ReferenceGaussian[],
  tolerance: number
) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((gaussian, splat) => {
    for (let axis = 0; axis < 3; axis++) {
      expectFiniteNear(actual[splat].centre[axis], gaussian.centre[axis], tolerance);
      expectFiniteNear(actual[splat].sigma[axis], gaussian.sigma[axis], tolerance);
    }
    expectFiniteNear(actual[splat].amplitude, gaussian.amplitude, tolerance);
  });
}

function expectReport(
  result: Awaited<ReturnType<ReturnType<typeof makeOutput>['read']>>,
  volume: ReferenceVolume,
  origin: readonly [number, number, number] = [0, 0, 0],
  cellSize = 1
) {
  const expected = measureReferenceVolume(volume, result.gaussians, origin, cellSize);
  expect(result.peak).toBe(expected.peak);
  expect(result.limited).toEqual(expected.tiles.map(() => 0));
  for (const [tile, reference] of expected.tiles.entries()) {
    expect(result.count[tile]).toBe(reference.validCount);
    if (reference.validCount === 0) {
      expect(result.maximum[tile]).toBeNaN();
      expect(result.rootMeanSquare[tile]).toBeNaN();
      expect(result.signalToNoise[tile]).toBeNaN();
      continue;
    }
    expectFiniteNear(result.maximum[tile], reference.maximumAbsoluteError, 2e-5);
    expectFiniteNear(result.rootMeanSquare[tile], reference.rootMeanSquaredError, 2e-5);
    if (reference.peakSignalToNoiseRatio === Infinity) {
      expect(result.signalToNoise[tile]).toBe(Infinity);
    } else {
      expectFiniteNear(result.signalToNoise[tile], reference.peakSignalToNoiseRatio, 2e-5);
    }
  }
}

it('initializes coincident splats from nonzero mass and measures summed density on clipped 3D tiles', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [5, 2, 5] as const;
    const values = new Float32Array(50);
    values[49] = 4;
    values[0] = NaN;
    values[17] = -1;
    values[18] = Infinity; // Masked and excluded from invalidCount.
    const validity = new Uint32Array(50).fill(1);
    validity[18] = 0;
    // The x-edge/z-interior tile is empty while the adjacent final corner tile is usable.
    for (const index of [4, 9, 14, 19, 24, 29, 34, 39]) validity[index] = 0;
    const density = fixture.view('float32', values, OFFSET);
    const mask = fixture.view('uint32', validity, OFFSET);
    const origin = [-4, 3, 5] as const;
    const cellSize = 2;
    const settings = getGPUVolumeSplatFitParameterValues({origin, cellSize, seed: 0xfedc0123});
    const parameters = fixture.view('float32', settings, OFFSET);
    const result = makeOutput(fixture, 2, 4);
    fixture.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions,
        splatCount: 2,
        batchSize: 7,
        maximumIterations: 0,
        volume: {values: density.view, validity: mask.view},
        parameters: parameters.view,
        output: result.output
      })
    );
    await fixture.run();
    const initialized = await result.read();
    expect(initialized.count).toEqual([29, 0, 8, 2]);
    expect(initialized.status).toEqual([1, 0, 0, 1, 2, 1]);
    expect(initialized.gaussians).toEqual([
      {centre: [5, 6, 14], sigma: [2, 2, 2], amplitude: 2},
      {centre: [5, 6, 14], sigma: [2, 2, 2], amplitude: 2}
    ]);
    expectReport(initialized, {dimensions, values, validity}, origin, cellSize);

    const malformed = settings.slice();
    malformed[7] = 1.5;
    parameters.buffer.write(malformed, OFFSET);
    await fixture.run();
    const invalid = await result.read();
    expect(invalid.status).toEqual([0, 0, 0, 0, 2, 0]);
    expect(invalid.peak).toBe(0);
    expect(invalid.count).toEqual([0, 0, 0, 0]);
    expect(invalid.limited).toEqual([0, 0, 0, 0]);
    for (const metric of [invalid.maximum, invalid.rootMeanSquare, invalid.signalToNoise]) {
      expect(metric.every(Number.isNaN)).toBe(true);
    }
    expect(invalid.opacities).toEqual([0, 0]);
    expect(invalid.rotations).toEqual([1, 0, 0, 0, 1, 0, 0, 0]);
    for (const gaussian of invalid.gaussians) {
      expect(gaussian.centre).toEqual([0, 0, 0]);
      expect(gaussian.sigma).toEqual([1, 1, 1]);
    }

    parameters.buffer.write(settings, OFFSET);
    await fixture.run();
    expect(await result.read()).toEqual(initialized);
  } finally {
    fixture.destroy();
  }
});

it('evaluates one projected Adam update against the full batch and publishes the post-update error', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [3, 1, 1] as const;
    // One excluded row forces a padded minibatch slot. The loss divisor is two.
    const values = new Float32Array([4, 0, 0]);
    const validity = new Uint32Array([1, 1, 0]);
    const volume = {dimensions, values, validity};
    const parameters = fixture.view(
      'float32',
      getGPUVolumeSplatFitParameterValues({
        learningRate: 0.1,
        tolerance: 0.05
      })
    );
    const input = {
      values: fixture.view('float32', values).view,
      validity: fixture.view('uint32', validity).view
    };
    const [result, twoUpdates] = [1, 2].map(maximumIterations => {
      const destination = makeOutput(fixture, 1, 1);
      fixture.graph.add(
        new GPUVolumeSplatFit({
          id: `padded-batch-${maximumIterations}`,
          search: 'exhaustive',
          dimensions,
          splatCount: 1,
          batchSize: 3,
          maximumIterations,
          volume: input,
          parameters: parameters.view,
          output: destination.output
        })
      );
      return destination;
    });
    await fixture.run();
    const fitted = await result.read();
    expectGaussiansNear(
      fitted.gaussians,
      fitReferenceVolume(volume, {
        seed: 0,
        initialSigma: 1,
        learningRate: Math.fround(0.1),
        splatCount: 1,
        batchSize: 3,
        maximumIterations: 1
      }),
      2e-5
    );
    expect(fitted.status).toEqual([1, 1, 0, 1, 0, 1]);
    expect(fitted.gaussians[0].centre).toEqual([0.5, 0.5, 0.5]);
    expectFiniteNear(fitted.gaussians[0].sigma[0], Math.exp(-0.1), 2e-5);
    expectFiniteNear(fitted.gaussians[0].amplitude, 3.6, 2e-5);
    expectReport(fitted, volume);
    expect(fitted.rootMeanSquare[0]).toBeLessThan((4 * Math.exp(-0.5)) / Math.sqrt(2));
    // Usable-row MSE drops by about 0.060, above tolerance. A divisor of three
    // reduces the drop to about 0.040 and incorrectly stops after one update.
    const fittedTwice = await twoUpdates.read();
    expect(fittedTwice.status[1]).toBe(2);
    expectGaussiansNear(
      fittedTwice.gaussians,
      fitReferenceVolume(volume, {
        seed: 0,
        initialSigma: 1,
        learningRate: Math.fround(0.1),
        splatCount: 1,
        batchSize: 3,
        maximumIterations: 2
      }),
      2e-5
    );
  } finally {
    fixture.destroy();
  }
});

it('matches seeded finite-difference minibatch fits and resets Adam after training and all-zero replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [5, 3, 2] as const;
    const distinctGaussians: ReferenceGaussian[] = [
      {centre: [1.8, 1.6, 0.78], sigma: [0.9, 0.7, 0.65], amplitude: 4},
      {centre: [4.1, 2.3, 1.3], sigma: [0.6, 1.2, 0.9], amplitude: 1.5}
    ];
    const values = Float32Array.from({length: 30}, (_, voxel) =>
      evaluateGaussianSum(getReferenceVoxelCentre(voxel, dimensions), distinctGaussians)
    );
    const volume = {dimensions, values};
    const valuesInput = fixture.view('float32', values, OFFSET);
    const learningRate = Math.fround(0.03125);
    const settings = (seed: number) =>
      getGPUVolumeSplatFitParameterValues({
        seed,
        initialSigma: 1.25,
        learningRate,
        tolerance: 1
      });
    const layout = {splatCount: 2, batchSize: 7, maximumIterations: 8};
    const parameters = fixture.view('float32', settings(12), OFFSET);
    const result = makeOutput(fixture, 2, 2);
    fixture.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions,
        ...layout,
        volume: {values: valuesInput.view},
        parameters: parameters.view,
        output: result.output
      })
    );
    for (const seed of [12, 0x12345678]) {
      parameters.buffer.write(settings(seed), OFFSET);
      await fixture.run();
      const fitted = await result.read();
      expect(fitted.status).toEqual([1, 8, 0, 1, 0, 1]);
      expectGaussiansNear(
        fitted.gaussians,
        fitReferenceVolume(volume, {
          ...layout,
          seed,
          learningRate,
          initialSigma: 1.25
        }),
        5e-4
      );
      expectReport(fitted, volume);
    }
    const beforeZero = await result.read();
    const zeros = new Float32Array(values.length);
    valuesInput.buffer.write(zeros, OFFSET);
    await fixture.run();
    const allZero = await result.read();
    expect(allZero.status).toEqual([1, 0, 1, 0, 0, 0]);
    expectReport(allZero, {dimensions, values: zeros});
    expect(allZero.opacities).toEqual([0, 0]);
    valuesInput.buffer.write(values, OFFSET);
    await fixture.run();
    expect(await result.read()).toEqual(beforeZero);
  } finally {
    fixture.destroy();
  }
});

it('stops on a full-batch plateau and publishes an empty fit if every voxel becomes ineligible', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [1, 1, 1] as const;
    const density = fixture.view('float32', new Float32Array([9]));
    const validity = fixture.view('uint32', new Uint32Array([1]));
    const parameters = fixture.view(
      'float32',
      getGPUVolumeSplatFitParameterValues({tolerance: 1e-5})
    );
    const [result, longerBudget] = [1, 5].map(maximumIterations => {
      const destination = makeOutput(fixture, 2, 1);
      const props: GPUVolumeSplatFitProps = {
        id: `plateau-${maximumIterations}`,
        search: 'exhaustive',
        dimensions,
        splatCount: 2,
        batchSize: 1,
        maximumIterations,
        volume: {values: density.view, validity: validity.view},
        parameters: parameters.view,
        output: destination.output
      };
      fixture.graph.add(new GPUVolumeSplatFit(props));
      return destination;
    });
    await fixture.run();
    const converged = await result.read();
    expect(converged.status).toEqual([1, 1, 1, 0, 0, 1]);
    expect(converged.maximum).toEqual([0]);
    expect(converged.signalToNoise).toEqual([Infinity]);
    expect(await longerBudget.read()).toEqual(converged);
    validity.buffer.write(new Uint32Array([0]));
    await fixture.run();
    const empty = await result.read();
    expect(empty.status).toEqual([0, 0, 0, 0, 0, 0]);
    expect(empty.count).toEqual([0]);
    expect(empty.rootMeanSquare[0]).toBeNaN();
    validity.buffer.write(new Uint32Array([1]));
    await fixture.run();
    expect(await result.read()).toEqual(converged);
  } finally {
    fixture.destroy();
  }
});

it('measures a small residual whose ratio to the volume peak underflows in float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [20, 1, 1] as const;
    const values = new Float32Array(20);
    values[0] = 1e30;
    values[19] = 1e-30;
    const result = makeOutput(fixture, 1, 5);
    fixture.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions,
        splatCount: 1,
        batchSize: 1,
        maximumIterations: 0,
        volume: {values: fixture.view('float32', values).view},
        parameters: fixture.view(
          'float32',
          getGPUVolumeSplatFitParameterValues({initialSigma: 0.25})
        ).view,
        output: result.output
      })
    );
    await fixture.run();
    const fitted = await result.read();
    expect(fitted.count).toEqual([4, 4, 4, 4, 4]);
    expectFiniteNear(fitted.maximum[4] / values[19], 1, 1e-5);
    expectFiniteNear(fitted.rootMeanSquare[4] / values[19], 0.5, 1e-5);
    expectFiniteNear(fitted.signalToNoise[4], 20 * Math.log10((2 * values[0]) / values[19]), 1e-5);
  } finally {
    fixture.destroy();
  }
});

it('retains the residual of three published float32 one-third opacities', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [1, 1, 1] as const;
    const values = new Float32Array([1]);
    const result = makeOutput(fixture, 3, 1);
    fixture.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions,
        splatCount: 3,
        batchSize: 1,
        maximumIterations: 0,
        volume: {values: fixture.view('float32', values).view},
        parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues()).view,
        output: result.output
      })
    );
    await fixture.run();
    const fitted = await result.read();
    expect(fitted.opacities).toEqual(Array.from({length: 3}, () => Math.fround(1 / 3)));
    const reference = measureReferenceVolume({dimensions, values}, fitted.gaussians).tiles[0];
    expect(reference.maximumAbsoluteError).toBe(2 ** -25);
    expect(fitted.limited).toEqual([0]);
    expectFiniteNear(fitted.maximum[0] / reference.maximumAbsoluteError, 1, 1e-6);
    expectFiniteNear(fitted.rootMeanSquare[0] / reference.rootMeanSquaredError, 1, 1e-6);
    expectFiniteNear(fitted.signalToNoise[0], reference.peakSignalToNoiseRatio, 1e-6);
  } finally {
    fixture.destroy();
  }
});

it('flags a Gaussian tail that would underflow before conversion to source units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [20, 1, 1] as const;
    const values = new Float32Array(20);
    values[0] = 1e30;
    const result = makeOutput(fixture, 1, 5);
    fixture.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions,
        splatCount: 1,
        batchSize: 1,
        maximumIterations: 0,
        volume: {values: fixture.view('float32', values).view},
        parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues()).view,
        output: result.output
      })
    );
    await fixture.run();
    const fitted = await result.read();
    const lastTile = measureReferenceVolume({dimensions, values}, fitted.gaussians).tiles[4];
    expectFiniteNear(lastTile.maximumAbsoluteError / (values[0] * Math.exp(-128)), 1, 1e-6);
    expect(fitted.count[4]).toBe(4);
    expect(fitted.limited[0]).toBe(0);
    expect(fitted.limited[4]).toBe(1);
    expect(fitted.maximum[4]).toBeNaN();
    expect(fitted.rootMeanSquare[4]).toBeNaN();
    expect(fitted.signalToNoise[4]).toBeNaN();
  } finally {
    fixture.destroy();
  }
});

it('preserves the bright voxel probability against a million faint background voxels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [128, 128, 64] as const;
    const values = new Float32Array(1_048_576).fill(1e-8);
    values[0] = 1;
    const result = makeOutput(fixture, 8, 16_384);
    fixture.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions,
        splatCount: 8,
        batchSize: 1,
        maximumIterations: 0,
        volume: {values: fixture.view('float32', values).view},
        parameters: fixture.view('float32', getGPUVolumeSplatFitParameterValues({seed: 0})).view,
        output: result.output
      })
    );
    await fixture.run();
    const fitted = await result.read();
    const brightProbability = 1 / (1 + (values.length - 1) * values[1]);
    expect(brightProbability).toBeCloseTo(0.9896, 4);
    // The fixed seed's rank fractions include 0.99572 in slot 2. The other seven
    // are below 0.84. A one-ticket floor would put these draws outside the bright interval.
    expect(fitted.gaussians.map(({centre}) => centre.every(axis => axis === 0.5))).toEqual([
      true,
      true,
      false,
      true,
      true,
      true,
      true,
      true
    ]);
  } finally {
    fixture.destroy();
  }
});

it('uses the next Philox word when a minibatch rank rejects the first one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const settings = fixture.view('float32', getGPUVolumeSplatFitParameterValues({seed: 1943}));
    const result = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      createWGSLKernelNode(fixture.graph, {
        id: 'volume-fit-rank-rejection',
        operation: 'GPUVolumeSplatFit',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('settings', settings.view),
          getWGSLKernelBinding('rank', result.view, 'read_write')
        ],
        declarations: VOLUME_FIT_DRAW_WGSL,
        body: 'rank[rankOffset] = drawVolumeRank(0u, 0u, 4u, 1000000u);'
      })
    );
    await fixture.run();
    expect(await readIntegers(result.buffer)).toEqual([161_537]);
  } finally {
    fixture.destroy();
  }
});
