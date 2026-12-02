// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatCollisionQuery,
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
  getGPUSplatCollisionQueryParameterValues,
  type GPUSplatCollisionPoses,
  type GPUSplatCollisionQueryOutput
} from '../../../src/splat-analysis/collision-query';
import type {GPUSplatScene} from '../../../src/splat-analysis/operations/splat-scene';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  addScaled,
  axisRotation,
  collisionPrecisionCases,
  ellipsoid,
  referenceBatch,
  separatedThinCollisionPair,
  supportOffset,
  type Ellipsoid,
  type SplatEllipsoid,
  type Vector3
} from './splat-collision-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const GUARD = 173;
const MARGIN_TOLERANCE = 2e-5;

function uploadQueries(fixture: Fixture, shapes: readonly Ellipsoid[]): GPUSplatCollisionPoses {
  const rotationWords = new Float32Array(Math.max(4, shapes.length * 4));
  rotationWords.set(shapes.flatMap(shape => shape.rotation));
  const rotations = fixture.view('float32', rotationWords, 16);
  return {
    positions: fixture.view(
      'float32x3',
      new Float32Array(shapes.flatMap(shape => shape.position)),
      8
    ).view,
    radii: fixture.view('float32x3', new Float32Array(shapes.flatMap(shape => shape.radii)), 12)
      .view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: shapes.length,
      byteOffset: 16
    })
  };
}

function uploadScene(fixture: Fixture, shapes: readonly SplatEllipsoid[]): GPUSplatScene {
  const {positions, radii, rotations} = uploadQueries(fixture, shapes);
  return {
    positions,
    scales: radii,
    rotations,
    opacities: fixture.view('float32', new Float32Array(shapes.map(shape => shape.opacity ?? 1)), 4)
      .view,
    ...(shapes.some(shape => shape.mask !== undefined)
      ? {
          mask: fixture.view('uint32', new Uint32Array(shapes.map(shape => shape.mask ?? 1)), 12)
            .view
        }
      : {})
  };
}

function uploadOutput(fixture: Fixture, length: number) {
  const collides = fixture.view('uint32', new Uint32Array(length).fill(GUARD), 4);
  const counts = fixture.view('uint32', new Uint32Array(length).fill(GUARD), 8);
  const validity = fixture.view('uint32', new Uint32Array(length).fill(GUARD), 12);
  const marginWords = fixture.view('float32', new Float32Array(length + 1).fill(GUARD), 16);
  const statusWords = fixture.view('uint32', new Uint32Array(3).fill(GUARD));
  const statusWord = (byteOffset: number) =>
    fixture.graph.createDataView(statusWords.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset
    });
  const output: GPUSplatCollisionQueryOutput = {
    collides: collides.view,
    collisionCount: counts.view,
    validity: validity.view,
    nearestMargin: fixture.graph.createDataView(marginWords.view.buffer, {
      format: 'float32',
      length,
      byteOffset: 16
    }),
    status: {
      invalidCount: statusWord(0),
      unresolvedCount: statusWord(4),
      overflow: statusWord(8)
    }
  };
  return {
    output,
    readCollides: () => readIntegers(collides.buffer, 4),
    readCounts: () => readIntegers(counts.buffer, 8),
    readValidity: () => readIntegers(validity.buffer, 12),
    readMargins: () => readFloats(marginWords.buffer, 16),
    readStatus: () => readIntegers(statusWords.buffer)
  };
}

async function expectResult(
  result: ReturnType<typeof uploadOutput>,
  expected: ReturnType<typeof referenceBatch>
) {
  expect(await result.readStatus()).toEqual([
    expected.invalidCount,
    expected.unresolvedCount,
    expected.overflow
  ]);
  const margins = await result.readMargins();
  expect(margins.at(-1)).toBe(GUARD);
  if (expected.rows.length === 0) return;
  expect(await result.readCollides()).toEqual(expected.rows.map(row => row.collides));
  expect(await result.readCounts()).toEqual(expected.rows.map(row => row.collisionCount));
  expect(await result.readValidity()).toEqual(expected.rows.map(row => row.validity));
  expect(margins).toHaveLength(expected.rows.length + 1);
  expected.rows.forEach((row, index) => {
    const actual = margins[index];
    if (Number.isNaN(row.nearestMargin)) {
      expect(Number.isNaN(actual), `pose ${index}`).toBe(true);
    } else if (row.nearestMargin === Infinity) {
      expect(actual, `pose ${index}`).toBe(Infinity);
    } else {
      expect(Number.isFinite(actual), `pose ${index}`).toBe(true);
      const error = Math.abs(actual - row.nearestMargin);
      expect(error, `pose ${index} margin ${actual} vs ${row.nearestMargin}`).toBeLessThanOrEqual(
        MARGIN_TOLERANCE * Math.max(1, Math.abs(row.nearestMargin))
      );
    }
  });
}

it('matches sphere and rotated-pair margins, caps counts, and refreshes results on sigma replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unit: Vector3 = [1, 1, 1];
    const origin: Vector3 = [0, 0, 0];
    const sphereRadii: Vector3 = [0.5, 0.5, 0.5];
    const rotated = ellipsoid([15, 5, 0], [0.9, 0.32, 0.57], axisRotation([2, -3, 1], 1.02));
    const rotatedAtSigma = {...rotated, radii: [1.8, 0.64, 1.14] as const};
    const poseTemplate = ellipsoid(origin, [1.52, 0.7, 1.12], axisRotation([1, 1, -2], 0.63));
    const direction: Vector3 = [0.6, 0, 0.8];
    const contact = addScaled(
      addScaled(rotated.position, supportOffset(rotatedAtSigma, direction), 1),
      supportOffset(poseTemplate, direction),
      1
    );
    const splats: SplatEllipsoid[] = Array.from({length: 260}, () => ({
      ...ellipsoid([NaN, 0, 0], sphereRadii),
      mask: 0
    }));
    splats[0] = {...ellipsoid(origin, sphereRadii), opacity: 0};
    splats[1] = {...ellipsoid(origin, sphereRadii), opacity: 1.01};
    splats[258] = rotated;
    splats[259] = {...ellipsoid([1, 0, 0], sphereRadii), mask: 7};
    const queries = [
      ellipsoid(origin, unit),
      ellipsoid([3, 0, 0], unit),
      ellipsoid([3.00005, 0, 0], unit),
      ellipsoid([3.001, 0, 0], unit),
      {...poseTemplate, position: addScaled(contact, direction, -0.002)},
      {...poseTemplate, position: addScaled(contact, direction, 0.002)},
      ellipsoid([40, 3, 0], unit),
      ellipsoid(origin, unit, [0, 0, 0, 0])
    ];
    const parameters = fixture.view(
      'float32',
      getGPUSplatCollisionQueryParameterValues({sigmaLevel: 2, maximumCollisionCount: 1}),
      16
    );
    const result = uploadOutput(fixture, queries.length);
    fixture.graph.add(
      new GPUSplatCollisionQuery({
        search: 'exhaustive',
        scene: uploadScene(fixture, splats),
        queries: uploadQueries(fixture, queries),
        parameters: parameters.view,
        output: result.output
      })
    );
    const tolerance = GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE;
    const atTwoSigma = referenceBatch(queries, splats, 2, 1, tolerance);
    expect(atTwoSigma.rows.map(row => row.collides)).toEqual([1, 1, 1, 0, 1, 0, 0, 0]);
    expect(atTwoSigma.overflow).toBe(1);
    expect(atTwoSigma.invalidCount).toBe(2);
    expect(atTwoSigma.rows[1].nearestMargin).toBeCloseTo(0, 12);
    expect(atTwoSigma.rows[2].nearestMargin).toBeGreaterThan(0);
    for (const sigmaLevel of [2, 1, NaN, 2]) {
      parameters.buffer.write(new Float32Array([sigmaLevel, 1]), 16);
      await fixture.run();
      await expectResult(result, referenceBatch(queries, splats, sigmaLevel, 1, tolerance));
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes empty, masked and unresolved diagnostics while preserving resolved collision flags', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unit: Vector3 = [1, 1, 1];
    const origin: Vector3 = [0, 0, 0];
    const queries = [ellipsoid(origin, unit), ellipsoid(origin, [1, -2, 1])];
    const splats = [
      ellipsoid([0.6, 0, 0], unit),
      ellipsoid([4, 0, 0], [1, 1e-6, 1]),
      ellipsoid(origin, [0, 1, 1])
    ];
    const maskedSplats = [{...splats[2], mask: 0}];
    const cases = [
      {id: 'thin', queries, splats},
      {id: 'masked', queries, splats: maskedSplats},
      {id: 'empty-scene', queries, splats: []},
      {id: 'empty-queries', queries: [], splats},
      {id: 'empty-batch', queries: [], splats: []}
    ].map(batch => {
      const result = uploadOutput(fixture, batch.queries.length);
      fixture.graph.add(
        new GPUSplatCollisionQuery({
          search: 'exhaustive',
          id: batch.id,
          maximumCollisionCount: 0,
          scene: uploadScene(fixture, batch.splats),
          queries: uploadQueries(fixture, batch.queries),
          output: result.output
        })
      );
      return {...batch, result};
    });
    await fixture.run();
    for (const batch of cases) {
      const expected = referenceBatch(
        batch.queries,
        batch.splats,
        3,
        0,
        GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE
      );
      if (batch.id === 'thin') {
        expect(expected.rows[0]).toEqual({
          collides: 1,
          collisionCount: 0,
          nearestMargin: NaN,
          validity: 0
        });
        expect(expected).toMatchObject({invalidCount: 2, unresolvedCount: 1, overflow: 1});
      }
      await expectResult(batch.result, expected);
    }
  } finally {
    fixture.destroy();
  }
});

it('marks ambiguous thin poses unresolved and evaluates subnormal and wide centre differences', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cases = collisionPrecisionCases().map(testCase => {
      const result = uploadOutput(fixture, testCase.queries.length);
      fixture.graph.add(
        new GPUSplatCollisionQuery({
          search: 'exhaustive',
          id: testCase.id,
          sigmaLevel: testCase.sigmaLevel,
          maximumCollisionCount: 2,
          scene: uploadScene(fixture, testCase.splats),
          queries: uploadQueries(fixture, testCase.queries),
          output: result.output
        })
      );
      return {...testCase, result};
    });
    await fixture.run();
    for (const testCase of cases) {
      await expectResult(
        testCase.result,
        referenceBatch(
          testCase.queries,
          testCase.splats,
          testCase.sigmaLevel,
          2,
          GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE
        )
      );
      expect(await testCase.result.readCollides(), testCase.id).toEqual(testCase.flags);
      expect(await testCase.result.readValidity(), testCase.id).toEqual(testCase.validity);
      expect(await testCase.result.readStatus(), testCase.id).toEqual([
        0,
        testCase.unresolvedCount,
        0
      ]);
      const margins = await testCase.result.readMargins();
      testCase.margins.forEach((expected, index) => {
        if (Number.isNaN(expected)) expect(margins[index], testCase.id).toBeNaN();
        else expect(margins[index], testCase.id).toBeCloseTo(expected, 5);
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('resolves the separated thin rotated pair only if it can report a miss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {query, splat} = separatedThinCollisionPair();
    const result = uploadOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatCollisionQuery({
        search: 'exhaustive',
        sigmaLevel: 1,
        scene: uploadScene(fixture, [splat]),
        queries: uploadQueries(fixture, [query]),
        output: result.output
      })
    );
    await fixture.run();
    expect(await result.readCollides()).toEqual([0]);
    expect(await result.readCounts()).toEqual([0]);
    const [validity] = await result.readValidity();
    const [margin] = await result.readMargins();
    expect([0, 1]).toContain(validity);
    expect(await result.readStatus()).toEqual([0, 1 - validity, 0]);
    if (validity) {
      expect(margin).toBeGreaterThan(GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE);
    } else {
      expect(margin).toBeNaN();
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes a count of two for an unmasked scene and revises the cap on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unit: Vector3 = [1, 1, 1];
    const splats = [ellipsoid([-1, 0, 0], unit), ellipsoid([1, 0, 0], unit)];
    const queries = [ellipsoid([0, 0, 0], unit)];
    const scene = uploadScene(fixture, splats);
    expect(scene.mask).toBeUndefined();
    const parameters = fixture.view(
      'float32',
      getGPUSplatCollisionQueryParameterValues({sigmaLevel: 1, maximumCollisionCount: 2}),
      4
    );
    const result = uploadOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatCollisionQuery({
        search: 'exhaustive',
        scene,
        queries: uploadQueries(fixture, queries),
        parameters: parameters.view,
        output: result.output
      })
    );
    const replays = [
      {cap: 2, hit: 1, count: 2, status: [0, 0, 0]},
      {cap: 1, hit: 1, count: 1, status: [0, 0, 1]},
      {cap: 1.5, hit: 0, count: 0, status: [0, 2, 0]},
      {cap: 2, hit: 1, count: 2, status: [0, 0, 0]}
    ];
    for (const replay of replays) {
      parameters.buffer.write(new Float32Array([replay.cap]), 8);
      await fixture.run();
      await expectResult(
        result,
        referenceBatch(queries, splats, 1, replay.cap, GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE)
      );
      expect(await result.readCollides()).toEqual([replay.hit]);
      expect(await result.readCounts()).toEqual([replay.count]);
      expect(await result.readStatus()).toEqual(replay.status);
    }
  } finally {
    fixture.destroy();
  }
});
