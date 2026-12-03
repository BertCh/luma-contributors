// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatTransportMorph,
  getGPUSplatTransportMorphParameterValues,
  type GPUSplatTransportMorphOutput
} from '../../../src/splat-analysis/transport-morph/index';
import {getSplatCovarianceValues} from '../../../src/splat-analysis/operations/splat-covariance-wgsl';
import type {GPUSplatScene} from '../../../src/splat-analysis/operations/splat-scene';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  coincidentAnisotropicScenes,
  getReferenceMarginalError,
  isEligibleSplat,
  rectangularScenes,
  referenceMorph,
  splat,
  type ReferenceSplat
} from './splat-transport-morph-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const OFFSET = 12;
const GUARD = 173;

function uploadVector<Format extends 'float32x3' | 'float32x4'>(
  fixture: Fixture,
  format: Format,
  data: readonly number[],
  trailingGuard = false
) {
  const words = new Float32Array(trailingGuard ? [...data, GUARD] : data);
  const {buffer, view} = fixture.view('float32', words, OFFSET);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format,
      byteOffset: OFFSET,
      length: data.length / (format === 'float32x3' ? 3 : 4)
    }),
    read: () => readFloats(buffer, OFFSET)
  };
}

function uploadScene(fixture: Fixture, rows: readonly ReferenceSplat[], packedColor = false) {
  const scale = uploadVector(
    fixture,
    'float32x3',
    rows.flatMap(row => row.scale)
  );
  const mask = fixture.view(
    'uint32',
    Uint32Array.from(rows, row => row.mask),
    OFFSET
  );
  const rgba = packedColor
    ? fixture.view(
        'uint32',
        Uint32Array.from(rows, row =>
          row.color.reduce(
            (word, value, component) => word | (Math.round(value * 255) << (8 * component)),
            0
          )
        ),
        OFFSET
      ).view
    : undefined;
  const scene: GPUSplatScene = {
    positions: uploadVector(
      fixture,
      'float32x3',
      rows.flatMap(row => row.position)
    ).view,
    scales: scale.view,
    rotations: uploadVector(
      fixture,
      'float32x4',
      rows.flatMap(row => row.rotation)
    ).view,
    opacities: fixture.view(
      'float32',
      Float32Array.from(rows, row => row.opacity),
      OFFSET
    ).view,
    colors: rgba
      ? fixture.graph.createDataView(rgba.buffer, {
          format: 'unorm8x4',
          length: rows.length,
          byteOffset: OFFSET
        })
      : uploadVector(
          fixture,
          'float32x4',
          rows.flatMap(row => row.color)
        ).view,
    mask: mask.view
  };
  return {scene, mask: mask.buffer, scale: scale.buffer};
}

function uploadOutput(fixture: Fixture, sourceCount: number, destinationCount: number) {
  const pairCount = sourceCount * destinationCount;
  const positions = uploadVector(
    fixture,
    'float32x3',
    new Array<number>(3 * pairCount).fill(GUARD),
    true
  );
  const scales = uploadVector(fixture, 'float32x3', new Array<number>(3 * pairCount).fill(GUARD));
  const rotations = uploadVector(
    fixture,
    'float32x4',
    new Array<number>(4 * pairCount).fill(GUARD)
  );
  const colors = uploadVector(fixture, 'float32x4', new Array<number>(4 * pairCount).fill(GUARD));
  const barycentricPositions = uploadVector(
    fixture,
    'float32x3',
    new Array<number>(3 * sourceCount).fill(GUARD)
  );
  const mass = fixture.view('float32', new Float32Array(pairCount).fill(GUARD), OFFSET);
  const opacities = fixture.view('float32', new Float32Array(pairCount).fill(GUARD), OFFSET);
  const validity = fixture.view('uint32', new Uint32Array(pairCount).fill(GUARD), OFFSET);
  const sourceRows = fixture.view('uint32', new Uint32Array(pairCount).fill(GUARD), OFFSET);
  const destinationRows = fixture.view('uint32', new Uint32Array(pairCount).fill(GUARD), OFFSET);
  const error = fixture.view('float32', new Float32Array([GUARD]), OFFSET);
  const status = fixture.view('uint32', new Uint32Array(7).fill(GUARD), OFFSET);
  const statusWord = (index: number) =>
    fixture.graph.createDataView(status.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: OFFSET + index * 4
    });
  const output: GPUSplatTransportMorphOutput = {
    positions: positions.view,
    scales: scales.view,
    rotations: rotations.view,
    colors: colors.view,
    opacities: opacities.view,
    transportMass: mass.view,
    validity: validity.view,
    sourceRows: sourceRows.view,
    destinationRows: destinationRows.view,
    barycentricPositions: barycentricPositions.view,
    maximumMarginalError: error.view,
    status: {
      iterationCount: statusWord(0),
      converged: statusWord(1),
      iterationLimitReached: statusWord(2),
      invalidCount: statusWord(3),
      unresolvedCount: statusWord(4),
      complete: statusWord(5),
      approximation: statusWord(6)
    }
  };
  return {
    output,
    positions: positions.read,
    scales: scales.read,
    rotations: rotations.read,
    colors: colors.read,
    barycentricPositions: barycentricPositions.read,
    transportMass: () => readFloats(mass.buffer, OFFSET),
    opacities: () => readFloats(opacities.buffer, OFFSET),
    validity: () => readIntegers(validity.buffer, OFFSET),
    sourceRows: () => readIntegers(sourceRows.buffer, OFFSET),
    destinationRows: () => readIntegers(destinationRows.buffer, OFFSET),
    error: () => readFloats(error.buffer, OFFSET),
    status: () => readIntegers(status.buffer, OFFSET)
  };
}

function expectNear(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(actual[index], `entry ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `entry ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `entry ${index}`).toBeLessThanOrEqual(
        tolerance * Math.max(1, Math.abs(value))
      );
    }
  });
}

async function compareBatch(
  output: ReturnType<typeof uploadOutput>,
  source: readonly ReferenceSplat[],
  destination: readonly ReferenceSplat[],
  fraction: number,
  epsilon: number,
  maximumIterations: number,
  tolerance: number
) {
  const expected = referenceMorph(
    source,
    destination,
    fraction,
    epsilon,
    maximumIterations,
    tolerance
  );
  const [
    positions,
    scales,
    rotations,
    colors,
    opacities,
    transportMass,
    validity,
    sourceRows,
    destinationRows,
    barycentricPositions,
    error
  ] = await Promise.all([
    output.positions(),
    output.scales(),
    output.rotations(),
    output.colors(),
    output.opacities(),
    output.transportMass(),
    output.validity(),
    output.sourceRows(),
    output.destinationRows(),
    output.barycentricPositions(),
    output.error()
  ]);
  expect(positions.at(-1)).toBe(GUARD);
  expectNear(transportMass, expected.mass, 3e-5);
  expectNear(barycentricPositions, expected.barycentricPositions, 8e-5);
  expectNear(error, [expected.maximumMarginalError], 3e-5);
  // Allow the fixed-point truncation and a few float32 ULPs on the final conversion.
  const publishedError = getReferenceMarginalError(transportMass, source, destination);
  expectNear(error, [publishedError], 5e-12 + publishedError * 2 ** -21);
  const sourcePopulation = source.filter(isEligibleSplat).length;
  const destinationPopulation = destination.filter(isEligibleSplat).length;

  expected.pairs.forEach((pair, pairRow) => {
    const position = positions.slice(3 * pairRow, 3 * pairRow + 3);
    const scale = scales.slice(3 * pairRow, 3 * pairRow + 3) as [number, number, number];
    const rotation = rotations.slice(4 * pairRow, 4 * pairRow + 4) as [
      number,
      number,
      number,
      number
    ];
    const color = colors.slice(4 * pairRow, 4 * pairRow + 4);
    if (!pair || expected.mass[pairRow] === 0) {
      expect(transportMass[pairRow]).toBe(0);
      expect(validity[pairRow]).toBe(0);
      expect(sourceRows[pairRow]).toBe(0xffffffff);
      expect(destinationRows[pairRow]).toBe(0xffffffff);
      expect(position).toEqual([0, 0, 0]);
      expect(scale).toEqual([0, 0, 0]);
      expect(rotation).toEqual([1, 0, 0, 0]);
      expect(color).toEqual([0, 0, 0, 0]);
      expect(opacities[pairRow]).toBe(0);
      return;
    }
    const sourceRowIndex = Math.floor(pairRow / destination.length);
    const destinationRowIndex = pairRow % destination.length;
    expect(transportMass[pairRow]).toBeGreaterThan(0);
    expect(validity[pairRow]).toBe(1);
    expect(sourceRows[pairRow]).toBe(sourceRowIndex);
    expect(destinationRows[pairRow]).toBe(destinationRowIndex);
    expect(scale.every(value => Number.isFinite(value) && value > 0)).toBe(true);
    expectNear(position, pair.position, 2e-6);
    expectNear(color, pair.color, 2e-6);
    expectNear([Math.hypot(...rotation)], [1], 2e-6);
    expectNear(getSplatCovarianceValues(scale, rotation), pair.covariance, 4e-5);
    const sourceRow = source[sourceRowIndex];
    const destinationRow = destination[destinationRowIndex];
    const opacity =
      expected.mass[pairRow] *
      ((1 - fraction) * sourceRow.opacity * sourcePopulation +
        fraction * destinationRow.opacity * destinationPopulation);
    expectNear([opacities[pairRow]], [Math.min(1, opacity)], 8e-5);
  });
}

it('uses Bures covariance cost and follows the noncommuting covariance geodesic across t replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {source, destination} = coincidentAnisotropicScenes();
    const epsilon = 0.5;
    const tolerance = 1e-5;
    const settings = (t: number) =>
      getGPUSplatTransportMorphParameterValues({t, epsilon, tolerance});
    const parameters = fixture.view('float32', settings(0.5), OFFSET);
    const output = uploadOutput(fixture, source.length, destination.length);
    fixture.graph.add(
      new GPUSplatTransportMorph({
        search: 'exhaustive',
        source: uploadScene(fixture, source).scene,
        destination: uploadScene(fixture, destination, true).scene,
        parameters: parameters.view,
        maximumIterations: 8,
        output: output.output
      })
    );
    for (const fraction of [0.5, 0, 1, 0.5]) {
      parameters.buffer.write(settings(fraction), OFFSET);
      await fixture.run();
      await compareBatch(output, source, destination, fraction, epsilon, 8, tolerance);
      expect(await output.status()).toEqual([1, 1, 0, 0, 0, 1, 1]);
      const mass = await output.transportMass();
      expect(mass[1] - mass[0]).toBeGreaterThan(0.3);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves a rectangular coupling on budget exit and distinguishes convergence on the same data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {source, destination} = rectangularScenes();
    const fraction = 0.4;
    const epsilon = 2.5;
    const tolerance = 1e-5;
    const sourceInput = uploadScene(fixture, source).scene;
    const destinationInput = uploadScene(fixture, destination).scene;
    const parameters = fixture.view(
      'float32',
      getGPUSplatTransportMorphParameterValues({t: fraction, epsilon, tolerance}),
      OFFSET
    );
    const budgets = [0, 1, 64];
    const outputs = budgets.map(maximumIterations => {
      const output = uploadOutput(fixture, source.length, destination.length);
      fixture.graph.add(
        new GPUSplatTransportMorph({
          id: `morph-iterations-${maximumIterations}`,
          search: 'exhaustive',
          source: sourceInput,
          destination: destinationInput,
          parameters: parameters.view,
          maximumIterations,
          output: output.output
        })
      );
      return output;
    });

    await fixture.run();
    for (const [index, budget] of budgets.entries()) {
      await compareBatch(outputs[index], source, destination, fraction, epsilon, budget, tolerance);
    }
    expect(await outputs[0].status()).toEqual([0, 0, 1, 0, 0, 0, 1]);
    expect(await outputs[1].status()).toEqual([1, 0, 1, 0, 0, 0, 1]);
    // A 2 × 3 table's flat index 3 is source 1 / destination 0.
    expectNear((await outputs[2].positions()).slice(9, 12), [1.8, 2, 0], 2e-6);
    expect((await outputs[2].sourceRows())[3]).toBe(1);
    expect((await outputs[2].destinationRows())[3]).toBe(0);
    const convergence = await outputs[2].status();
    expect(convergence[0]).toBeGreaterThan(1);
    expect(convergence[0]).toBeLessThanOrEqual(64);
    expect(convergence.slice(1)).toEqual([1, 0, 0, 0, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('recovers a coupling when all unshifted float32 affinities underflow and clears replayed results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = [splat([0, 0, 0]), splat([1, 0, 0])];
    const destination = [splat([12, 0, 0]), splat([14, 0, 0])];
    const sourceInput = uploadScene(fixture, source);
    const destinationInput = uploadScene(fixture, destination);
    const settings = getGPUSplatTransportMorphParameterValues();
    const parameters = fixture.view('float32', settings, OFFSET);
    const output = uploadOutput(fixture, source.length, destination.length);
    fixture.graph.add(
      new GPUSplatTransportMorph({
        search: 'exhaustive',
        source: sourceInput.scene,
        destination: destinationInput.scene,
        parameters: parameters.view,
        maximumIterations: 64,
        output: output.output
      })
    );
    await fixture.run();
    await compareBatch(output, source, destination, 0.5, 1, 64, 1e-5);
    // Squared distances are 144, 196, 121 and 169. Uniform marginals make the
    // diagonal/off-diagonal mass ratio the square root of the coupling's cross ratio.
    const [diagonal, offDiagonal] = await output.transportMass();
    expect(diagonal / offDiagonal).toBeCloseTo(Math.exp(2), 2);
    const [iterations, ...status] = await output.status();
    expect(iterations).toBeGreaterThan(1);
    expect(iterations).toBeLessThanOrEqual(64);
    expect(status).toEqual([1, 0, 0, 0, 1, 1]);

    parameters.buffer.write(new Float32Array([0.5, 0, 1e-4]), OFFSET);
    await fixture.run();
    expect(await output.status()).toEqual([0, 0, 0, 0, 0, 0, 0]);
    expect(await output.validity()).toEqual([0, 0, 0, 0]);
    expect(await output.transportMass()).toEqual([0, 0, 0, 0]);
    expectNear(await output.barycentricPositions(), new Array<number>(6).fill(NaN), 0);
    expect((await output.error())[0]).toBeNaN();

    parameters.buffer.write(new Float32Array([0.5, 0.01, 1e-4]), OFFSET);
    await fixture.run();
    expect(await output.status()).toEqual([0, 0, 0, 0, 4, 0, 0]);
    expect(await output.validity()).toEqual([0, 0, 0, 0]);

    parameters.buffer.write(settings, OFFSET);
    sourceInput.scale.write(new Float32Array([-1]), OFFSET);
    await fixture.run();
    await compareBatch(
      output,
      [{...source[0], scale: [-1, 1, 1]}, source[1]],
      destination,
      0.5,
      1,
      64,
      1e-5
    );
    expect(await output.status()).toEqual([1, 1, 0, 1, 0, 0, 1]);
    expect(await output.validity()).toEqual([0, 0, 1, 1]);

    sourceInput.mask.write(new Uint32Array([0, 0]), OFFSET);
    await fixture.run();
    expect(await output.status()).toEqual([0, 0, 0, 0, 0, 0, 0]);
    expect(await output.validity()).toEqual([0, 0, 0, 0]);
    expect((await output.error())[0]).toBeNaN();
  } finally {
    fixture.destroy();
  }
});

it('reconstructs a full three-dimensional covariance at the scale-ratio boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = [
      splat([1, -2, 3], {scale: [2, 0.03125, 0.5], rotation: [2, 1, 2, -1], opacity: 0.75})
    ];
    const destination = [
      splat([-3, 1, 2], {scale: [0.4, 2, 0.2], rotation: [1, 3, -1, 2], opacity: 0.5})
    ];
    const fraction = 0.35;
    const epsilon = 2;
    const tolerance = 1e-5;
    const parameters = fixture.view(
      'float32',
      getGPUSplatTransportMorphParameterValues({t: fraction, epsilon, tolerance}),
      OFFSET
    );
    const output = uploadOutput(fixture, 1, 1);
    fixture.graph.add(
      new GPUSplatTransportMorph({
        search: 'exhaustive',
        source: uploadScene(fixture, source).scene,
        destination: uploadScene(fixture, destination).scene,
        parameters: parameters.view,
        maximumIterations: 2,
        output: output.output
      })
    );
    await fixture.run();
    await compareBatch(output, source, destination, fraction, epsilon, 2, tolerance);
    expect(await output.status()).toEqual([1, 1, 0, 0, 0, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

function addMorphCase(
  fixture: Fixture,
  id: string,
  source: readonly ReferenceSplat[],
  destination: readonly ReferenceSplat[],
  epsilon: number,
  maximumIterations: number
) {
  const output = uploadOutput(fixture, source.length, destination.length);
  fixture.graph.add(
    new GPUSplatTransportMorph({
      id,
      search: 'exhaustive',
      source: uploadScene(fixture, source).scene,
      destination: uploadScene(fixture, destination).scene,
      parameters: fixture.view(
        'float32',
        getGPUSplatTransportMorphParameterValues({epsilon}),
        OFFSET
      ).view,
      maximumIterations,
      output: output.output
    })
  );
  return output;
}

it('matches a large Gaussian to itself with either co-oriented or rotated axes of symmetry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = splat([0, 0, 0], {scale: [65536, 65536, 65535.984375]});
    const rotated: ReferenceSplat = {...shape, rotation: [1, 0, 0, 1]};
    const source = [shape];
    const epsilon = 5e-7;
    const identical = addMorphCase(fixture, 'identical', source, [shape], epsilon, 4);
    const equivalent = addMorphCase(fixture, 'equivalent', source, [rotated], epsilon, 4);
    await fixture.run();
    for (const [output, destination] of [
      [identical, shape],
      [equivalent, rotated]
    ] as const) {
      await compareBatch(output, source, [destination], 0.5, epsilon, 4, 1e-5);
      expect(await output.transportMass()).toEqual([1]);
      expect(await output.status()).toEqual([1, 1, 0, 0, 0, 1, 1]);
    }
    expect(await identical.scales()).toEqual([...shape.scale]);
  } finally {
    fixture.destroy();
  }
});

it('preserves coupling and convergence under a constant cost shift and measures the zero-budget plan', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = [splat([0, 0, 0])];
    const near = Array.from({length: 3}, () => splat([0, 0, 0]));
    const far = Array.from({length: 3}, () => splat([32, 0, 0]));
    const unshifted = addMorphCase(fixture, 'unshifted', source, near, 1, 4);
    const shifted = addMorphCase(fixture, 'shifted', source, far, 1, 4);
    const zeroBudget = addMorphCase(fixture, 'zero-budget', source, far, 1, 0);

    await fixture.run();
    await compareBatch(unshifted, source, near, 0.5, 1, 4, 1e-5);
    await compareBatch(shifted, source, far, 0.5, 1, 4, 1e-5);
    await compareBatch(zeroBudget, source, far, 0.5, 1, 0, 1e-5);
    expect(await shifted.status()).toEqual([1, 1, 0, 0, 0, 1, 1]);
    expect(await shifted.status()).toEqual(await unshifted.status());
    expect(await shifted.transportMass()).toEqual(await unshifted.transportMass());
    expect(await zeroBudget.status()).toEqual([0, 0, 1, 0, 0, 0, 1]);
    const storedMass = await zeroBudget.transportMass();
    expect(storedMass).toEqual(new Array<number>(3).fill(Math.fround(1 / 3)));
    const expectedError = getReferenceMarginalError(storedMass, source, far);
    expect(expectedError).toBe(2 ** -25);
    expectNear(await zeroBudget.error(), [expectedError], 1e-12);
  } finally {
    fixture.destroy();
  }
});

it('publishes a mass-one pair at cost 900 and clears pairs with subnormal mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const near = [splat([0, 0, 0])];
    const far = [splat([30, 0, 0])];
    const singleton = addMorphCase(fixture, 'cost-900', near, far, 1, 4);
    const separated = [splat([0, 0, 0]), splat([10, 0, 0])];
    const cutoff = addMorphCase(fixture, 'pair-cutoff', separated, separated, 1, 4);
    const tiny = 2 ** -126;
    const tinyDestinations = [splat([tiny, 0, 0]), splat([tiny, 0, 0])];
    const tinyMap = addMorphCase(fixture, 'map-underflow', near, tinyDestinations, 1, 4);
    const maskedSource = [splat([0, 0, 0]), splat([3, 0, 0], {mask: 0})];
    const masked = addMorphCase(fixture, 'masked', maskedSource, separated, 1, 4);

    await fixture.run();
    await compareBatch(singleton, near, far, 0.5, 1, 4, 1e-5);
    expect(await singleton.transportMass()).toEqual([1]);
    await compareBatch(cutoff, separated, separated, 0.5, 1, 4, 1e-5);
    expect(await cutoff.validity()).toEqual([1, 0, 0, 1]);
    await compareBatch(masked, maskedSource, separated, 0.5, 1, 4, 1e-5);
    expect(await masked.validity()).toEqual([1, 1, 0, 0]);

    // The map may lose subnormal weighted coordinates on FTZ backends. Mass and its
    // completeness certificate are still well defined, and the axis must stay finite.
    expectNear(await tinyMap.transportMass(), [0.5, 0.5], 1e-6);
    expect(await tinyMap.status()).toEqual([1, 1, 0, 0, 0, 1, 1]);
    const [east, north, height] = await tinyMap.barycentricPositions();
    expect(east === 0 || Math.abs(east - tiny) <= tiny * 2 ** -20).toBe(true);
    expect(north).toBe(0);
    expect(height).toBe(0);
  } finally {
    fixture.destroy();
  }
});
