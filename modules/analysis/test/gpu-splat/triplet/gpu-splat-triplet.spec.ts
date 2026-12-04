// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatFromTriplet,
  GPUSplatToTriplet,
  type GPUSplatFromTripletOutput,
  type GPUSplatToTripletOutput
} from '../../../src/splat-analysis/operations/splat-triplet/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {makeSplatTransformRotationView} from '../gpu-splat-transform-test-utils';
import {
  ALMOST_COLLINEAR_POINTS,
  COLLAPSED_POINTS,
  INDEFINITE_TILTED_POINTS,
  INDEFINITE_XY_POINTS,
  NONFINITE_POINTS,
  ORTHOGONAL_CASES,
  OUT_OF_RANGE_POINTS,
  ROUNDED_MAXIMUM_EDGE_POINTS,
  ROUNDED_RANK_ONE_POINTS,
  ROUNDING_LIMIT_ROW,
  SCENE_ROWS,
  SHEARED_POINTS,
  SMALL_ORTHOGONAL_POINTS,
  SOURCE_COVARIANCE,
  TILTED_SHEARED_POINTS
} from './splat-triplet-fixtures';
import {
  deformTriplet,
  encodeTripletOnCPU,
  reconstructTripletOnCPU,
  transformOrthogonalCovarianceOnCPU,
  type Triplet
} from './splat-triplet-reference';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;

function expectClose(actual: readonly number[], expected: readonly number[], label: string) {
  expect(actual.length, label).toBe(expected.length);
  // Absolute tolerance for small/zero components and relative tolerance for values above one.
  for (const [index, value] of actual.entries()) {
    const word = `${label} word ${index}`;
    expect(Number.isFinite(value), word).toBe(true);
    expect(Math.abs(value - expected[index]), word).toBeLessThanOrEqual(
      2e-5 * Math.max(1, Math.abs(expected[index]))
    );
  }
}

function makeEncoderDestinations(fixture: SpatialFixture, rowCount: number) {
  const positions = fixture.view('float32x3', new Float32Array(9 * rowCount).fill(NaN), 4);
  const validity = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 8);
  const materialIds = fixture.view('uint32', new Uint32Array(rowCount), 4);
  const sourceIds = fixture.view('uint32', new Uint32Array(rowCount), 8);
  const invalidCount = fixture.view('uint32', Uint32Array.of(0xffffffff), 4);
  const output: GPUSplatToTripletOutput = {
    positions: positions.view,
    validity: validity.view,
    materialIds: materialIds.view,
    sourceIds: sourceIds.view,
    status: {invalidCount: invalidCount.view}
  };
  return {
    output,
    readPositions: () => readFloats(positions.buffer, 4),
    readValidity: () => readIntegers(validity.buffer, 8),
    readMaterialIds: () => readIntegers(materialIds.buffer, 4),
    readSourceIds: () => readIntegers(sourceIds.buffer, 8),
    readInvalidCount: () => readIntegers(invalidCount.buffer, 4)
  };
}

function makeDecoderDestinations(fixture: SpatialFixture, rowCount: number) {
  const positions = fixture.view('float32x3', new Float32Array(3 * rowCount).fill(NaN), 4);
  const covariance = fixture.view('float32x3', new Float32Array(6 * rowCount).fill(NaN), 8);
  const normals = fixture.view('float32x3', new Float32Array(3 * rowCount).fill(NaN), 12);
  const validity = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 8);
  const degenerate = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 4);
  const materialIds = fixture.view('uint32', new Uint32Array(rowCount), 4);
  const sourceIds = fixture.view('uint32', new Uint32Array(rowCount), 8);
  const invalidCount = fixture.view('uint32', Uint32Array.of(0xffffffff), 4);
  const unresolvedCount = fixture.view('uint32', Uint32Array.of(0xffffffff), 8);
  const output: GPUSplatFromTripletOutput = {
    positions: positions.view,
    covariance: covariance.view,
    normals: normals.view,
    validity: validity.view,
    degenerate: degenerate.view,
    materialIds: materialIds.view,
    sourceIds: sourceIds.view,
    status: {invalidCount: invalidCount.view, unresolvedCount: unresolvedCount.view}
  };
  return {
    output,
    readGeometry: () =>
      Promise.all([
        readFloats(positions.buffer, 4),
        readFloats(covariance.buffer, 8),
        readFloats(normals.buffer, 12)
      ]),
    readValidity: () => readIntegers(validity.buffer, 8),
    readDegenerate: () => readIntegers(degenerate.buffer, 4),
    readMaterialIds: () => readIntegers(materialIds.buffer, 4),
    readSourceIds: () => readIntegers(sourceIds.buffer, 8),
    readInvalidCount: () => readIntegers(invalidCount.buffer, 4),
    readUnresolvedCount: () => readIntegers(unresolvedCount.buffer, 8)
  };
}

async function expectReconstruction(
  destination: ReturnType<typeof makeDecoderDestinations>,
  expected: readonly ReturnType<typeof reconstructTripletOnCPU>[],
  materialIds: readonly number[],
  sourceIds: readonly number[]
) {
  const [
    [centres, covariance, normals],
    validity,
    degenerate,
    outputMaterials,
    outputSources,
    invalidCount,
    unresolvedCount
  ] = await Promise.all([
    destination.readGeometry(),
    destination.readValidity(),
    destination.readDegenerate(),
    destination.readMaterialIds(),
    destination.readSourceIds(),
    destination.readInvalidCount(),
    destination.readUnresolvedCount()
  ]);
  expectClose(
    centres,
    expected.flatMap(row => row.centre),
    'centres'
  );
  expectClose(
    covariance,
    expected.flatMap(row => row.covariance),
    'packed covariances'
  );
  expectClose(
    normals,
    expected.flatMap(row => row.normal),
    'oriented normals'
  );
  expect(validity).toEqual(expected.map(row => row.validity));
  expect(degenerate).toEqual(expected.map(row => row.degenerate));
  expect(outputMaterials).toEqual(materialIds);
  expect(outputSources).toEqual(sourceIds);
  expect(invalidCount).toEqual([expected.reduce((count, row) => count + row.invalid, 0)]);
  expect(unresolvedCount).toEqual([expected.reduce((count, row) => count + row.degenerate, 0)]);
  return {covariance, normals, validity};
}

it('round-trips ordered splat triplets and passes validity and identities through the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const materialIds = SCENE_ROWS.map(row => row.materialId);
    const sourceIds = SCENE_ROWS.map(row => row.sourceId);
    const positions = fixture.view(
      'float32x3',
      Float32Array.from(SCENE_ROWS.flatMap(row => row.centre)),
      4
    );
    const scales = fixture.view(
      'float32x3',
      Float32Array.from(SCENE_ROWS.flatMap(row => row.scales)),
      8
    );
    const rotations = makeSplatTransformRotationView(
      fixture,
      SCENE_ROWS.flatMap(row => row.rotation),
      12
    );
    const mask = fixture.view('uint32', Uint32Array.from(SCENE_ROWS.map(row => row.mask)), 4);
    const source = fixture.view('uint32', Uint32Array.from(sourceIds), 12);
    const material = fixture.view('uint32', Uint32Array.from(materialIds), 8);
    const encoded = makeEncoderDestinations(fixture, SCENE_ROWS.length);
    const decoded = makeDecoderDestinations(fixture, SCENE_ROWS.length);
    fixture.graph.add(
      new GPUSplatToTriplet({
        scene: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          materialIds: material.view,
          sourceIds: source.view,
          mask: mask.view
        },
        output: encoded.output
      })
    );
    fixture.graph.add(
      new GPUSplatFromTriplet({
        triplets: {
          positions: encoded.output.positions,
          mask: encoded.output.validity,
          materialIds: encoded.output.materialIds,
          sourceIds: encoded.output.sourceIds
        },
        output: decoded.output
      })
    );
    await fixture.run();
    const expected = SCENE_ROWS.map(({centre, scales, rotation, mask}) =>
      encodeTripletOnCPU(centre, scales, rotation, mask !== 0)
    );
    const [points, validity, outputMaterials, outputSources, invalidCount] = await Promise.all([
      encoded.readPositions(),
      encoded.readValidity(),
      encoded.readMaterialIds(),
      encoded.readSourceIds(),
      encoded.readInvalidCount()
    ]);
    expectClose(
      points,
      expected.flatMap(row => row.points.flat()),
      'ordered points'
    );
    expect(validity).toEqual(expected.map(row => row.validity));
    expect(outputMaterials).toEqual(materialIds);
    expect(outputSources).toEqual(sourceIds);
    expect(invalidCount).toEqual([2]);
    const reconstructed = await expectReconstruction(
      decoded,
      expected.map(row => reconstructTripletOnCPU(row.points, row.validity !== 0)),
      materialIds,
      sourceIds
    );
    expectClose(reconstructed.covariance.slice(0, 6), [2.08, 1.44, 0, 2.92, 0, 0], 'XY plane');
    expectClose(reconstructed.covariance.slice(6, 12), [4, 0, 0, 0, 0, 9], 'XZ plane');
    const roundingRow = SCENE_ROWS.indexOf(ROUNDING_LIMIT_ROW);
    expect(validity[roundingRow]).toBe(1);
    expect(reconstructed.validity[roundingRow]).toBe(1);
    // At 8192 the endpoints round to two spacings instead of the requested 1.5.
    const roundedCovariance = reconstructed.covariance.slice(
      6 * roundingRow,
      6 * (roundingRow + 1)
    );
    expect(roundedCovariance[0]).toBe(2 ** -18);
    expect(roundedCovariance[3]).toBe(2 ** -18);
    expect(roundedCovariance[0] / ROUNDING_LIMIT_ROW.scales[0] ** 2).toBe(16 / 9);
    expect(roundedCovariance[3] / ROUNDING_LIMIT_ROW.scales[1] ** 2).toBe(16 / 9);

    // A replay that masks the two rejected rows clears the previous invalid total.
    mask.buffer.write(Uint32Array.of(2, 1, 1, 1, 0, 0, 0, 1), 4);
    await fixture.run();
    expect(await encoded.readInvalidCount()).toEqual([0]);
    expect(await encoded.readValidity()).toEqual(validity);
  } finally {
    fixture.destroy();
  }
});

it('reconstructs a caller-deformed buffer and clears previous failures on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {centre, scales, rotation} = SCENE_ROWS[0];
    const original = encodeTripletOnCPU(centre, scales, rotation).points;
    const points: readonly Triplet[] = [
      ...ORTHOGONAL_CASES.map(({linear, translation}) =>
        deformTriplet(original, linear, translation)
      ),
      SHEARED_POINTS,
      TILTED_SHEARED_POINTS,
      COLLAPSED_POINTS,
      ALMOST_COLLINEAR_POINTS,
      NONFINITE_POINTS,
      NONFINITE_POINTS,
      OUT_OF_RANGE_POINTS,
      SMALL_ORTHOGONAL_POINTS,
      ROUNDED_MAXIMUM_EDGE_POINTS,
      NONFINITE_POINTS,
      INDEFINITE_XY_POINTS,
      INDEFINITE_TILTED_POINTS,
      ROUNDED_RANK_ONE_POINTS
    ];
    const materialIds = [7, 7, 10, 10, 11, 12, 13, 14, 0xffffffff, 4, 5, 6, 9, 9, 9];
    const sourceIds = [43, 18, 200, 55, 91, 2, 17, 1, 0x80000001, 59, 77, 82, 92, 93, 94];
    const mask = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1];
    const input = fixture.view('float32x3', Float32Array.from(points.flat(2)), 8);
    const decoded = makeDecoderDestinations(fixture, points.length);
    fixture.graph.add(
      new GPUSplatFromTriplet({
        triplets: {
          positions: input.view,
          materialIds: fixture.view('uint32', Uint32Array.from(materialIds), 4).view,
          sourceIds: fixture.view('uint32', Uint32Array.from(sourceIds), 8).view,
          mask: fixture.view('uint32', Uint32Array.from(mask), 4).view
        },
        output: decoded.output
      })
    );
    await fixture.run();
    const {covariance, normals, validity} = await expectReconstruction(
      decoded,
      points.map((triplet, index) => reconstructTripletOnCPU(triplet, mask[index] !== 0)),
      materialIds,
      sourceIds
    );
    for (const [index, {linear, expectedNormal}] of ORTHOGONAL_CASES.entries()) {
      expectClose(
        covariance.slice(index * 6, (index + 1) * 6),
        transformOrthogonalCovarianceOnCPU(SOURCE_COVARIANCE, linear),
        'closed-form covariance under the orthogonal motion'
      );
      expectClose(normals.slice(index * 3, (index + 1) * 3), expectedNormal, 'winding');
    }
    const shearOffset = 6 * points.indexOf(SHEARED_POINTS);
    const tiltedShearOffset = 6 * points.indexOf(TILTED_SHEARED_POINTS);
    expectClose(covariance.slice(shearOffset, shearOffset + 6), [1, 0, 0, 1, 0, 0], 'GASP shear');
    // Compute the XY determinant in float64 directly from the returned float32 words.
    const getReturnedXYDeterminant = (offset: number) =>
      covariance[offset] * covariance[offset + 3] - covariance[offset + 1] ** 2;
    expect(getReturnedXYDeterminant(shearOffset)).toBeGreaterThan(0);
    const indefiniteRow = points.indexOf(INDEFINITE_XY_POINTS);
    expect(getReturnedXYDeterminant(6 * indefiniteRow)).toBe(0);
    for (const rejected of [
      INDEFINITE_XY_POINTS,
      INDEFINITE_TILTED_POINTS,
      ROUNDED_RANK_ONE_POINTS
    ]) {
      const row = points.indexOf(rejected);
      expect(validity[row]).toBe(0);
      expect(covariance.slice(6 * row, 6 * (row + 1))).toEqual([0, 0, 0, 0, 0, 0]);
    }
    expectClose(
      covariance.slice(tiltedShearOffset, tiltedShearOffset + 6),
      [2, 3, -2, 5, -5, 10],
      'GASP tilted shear'
    );
    // Exact check for these powers of two so zero in place of a variance fails.
    const smallOffset = 6 * points.indexOf(SMALL_ORTHOGONAL_POINTS);
    expect(covariance[smallOffset]).toBe(2 ** -120);
    expect(covariance[smallOffset + 3]).toBe(2 ** -118);
    const maximumRow = points.indexOf(ROUNDED_MAXIMUM_EDGE_POINTS);
    expect(validity[maximumRow]).toBe(1);
    expect(covariance[6 * maximumRow]).toBe(2 ** 126);
    expect(await decoded.readUnresolvedCount()).toEqual([2]);
    expect(await decoded.readInvalidCount()).toEqual([6]);

    const replay = points.map(() => original);
    input.buffer.write(Float32Array.from(replay.flat(2)), 8);
    await fixture.run();
    await expectReconstruction(
      decoded,
      replay.map((triplet, index) => reconstructTripletOnCPU(triplet, mask[index] !== 0)),
      materialIds,
      sourceIds
    );
  } finally {
    fixture.destroy();
  }
});

it('clears all packed counters for an empty encode and decode', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const encoded = makeEncoderDestinations(fixture, 0);
    const decoded = makeDecoderDestinations(fixture, 0);
    fixture.graph.add(
      new GPUSplatToTriplet({
        scene: {
          positions: fixture.view('float32x3', new Float32Array(0)).view,
          scales: fixture.view('float32x3', new Float32Array(0)).view,
          rotations: makeSplatTransformRotationView(fixture, []).view,
          materialIds: fixture.view('uint32', new Uint32Array(0)).view,
          sourceIds: fixture.view('uint32', new Uint32Array(0)).view
        },
        output: encoded.output
      })
    );
    fixture.graph.add(
      new GPUSplatFromTriplet({
        triplets: {
          positions: encoded.output.positions,
          materialIds: encoded.output.materialIds,
          sourceIds: encoded.output.sourceIds
        },
        output: decoded.output
      })
    );
    await fixture.run();
    expect(await encoded.readInvalidCount()).toEqual([0]);
    expect(await decoded.readInvalidCount()).toEqual([0]);
    expect(await decoded.readUnresolvedCount()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
