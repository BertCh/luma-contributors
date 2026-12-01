// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatRaycastParameterValues,
  GPUSplatRaycast,
  GPU_SPLAT_RAYCAST_STATUS,
  type GPUSplatRayGridSettings
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addRaycast,
  expectRaycastNumber,
  makeRaycastOutputs,
  uploadRaycastGrid,
  uploadRaycastScene
} from './gpu-splat-raycast-test-utils';
import type {SplatReferenceScene} from './reference/splat-reference';
import quadrature from './gpu-splat-raycast-oracle.json';
import {castSplatRayOnCPU, type SplatReferenceRay} from './reference/splat-ray-reference';
import {makeSplatTestRandomScene, packSplatTestScene} from './reference/splat-test-scenes';

const STATUS = GPU_SPLAT_RAYCAST_STATUS;
// These absolute budgets cover the float32 Gaussian solve and accumulation in the seeded scene.
// The float64 oracle has at most 30 responses per ray, 31 density terms, 15 units of peak
// distance, and 2.7 units of total density. At unit roundoff 2^-24, combining the opacity
// terms costs about 2e-6, and adding the density terms about 5e-6. The remaining budget
// allows for rotation, up to 7.4:1 anisotropy, and the exp/erfc evaluations. The distance
// allowance is about 112 unit roundoffs at the maximum peak distance.
const OPACITY_TOLERANCE = 3e-5;
const DISTANCE_TOLERANCE = 1e-4;
const DENSITY_TOLERANCE = 2e-4;
// The small analytic scenes sum at most four responses. At their scale this allows a few
// float32 roundings of a distance, and includes the complementary error function fit.
const CLOSED_FORM_TOLERANCE = 3e-6;

function makeTestScene(depths: number[], opacities: number[], scale = 0.5): SplatReferenceScene {
  return packSplatTestScene({
    positions: depths.flatMap(depth => [0, depth, 0]),
    scales: depths.flatMap(() => [scale, scale, scale]),
    rotations: depths.flatMap(() => [1, 0, 0, 0]),
    opacities
  });
}

const makeRay = (
  origin: SplatReferenceRay['origin'],
  direction: SplatReferenceRay['direction'],
  tMax = 30
): SplatReferenceRay => ({origin, direction, tMin: 0, tMax});

function getSeededRays(): SplatReferenceRay[] {
  let state = 0x6edc4001;
  const sample = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  return Array.from({length: 200}, () =>
    makeRay(
      [Math.fround(8 * sample() - 4), -6, Math.fround(6 * sample() - 3)],
      [Math.fround(sample() * 0.45 - 0.225), 1, Math.fround(sample() * 0.35 - 0.175)],
      30
    )
  );
}

it('matches all segment products and ordered expected hits on 200 seeded rays in a seeded scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene(makeSplatTestRandomScene());
    const rays = getSeededRays();
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-6, -2, -5], cellSize: 1},
      [12, 15, 10]
    );
    const result = addRaycast(fixture, uploadRaycastScene(fixture, grid.scene), grid.port, rays);
    await fixture.run();
    const values = await result.read();
    expect(values.loss).toEqual([0]);
    for (const [index, ray] of rays.entries()) {
      const expected = castSplatRayOnCPU(grid.scene, ray, grid.settings);
      const label = `seeded ray ${index}, origin ${ray.origin}, direction ${ray.direction}`;
      expectRaycastNumber(
        values.transmission[index],
        expected.segmentTransmittance,
        OPACITY_TOLERANCE,
        `${label} transmission`
      );
      expectRaycastNumber(
        values.opacity[index],
        1 - expected.segmentTransmittance,
        OPACITY_TOLERANCE,
        `${label} opacity`
      );
      expectRaycastNumber(
        values.density[index],
        expected.densityIntegral,
        DENSITY_TOLERANCE,
        `${label} density`
      );
      const maximum = expected.responses.reduce<(typeof expected.responses)[number] | undefined>(
        (best, response) => (!best || response.weight > best.weight ? response : best),
        undefined
      );
      if (!maximum || expected.opacity < 1 / 255) {
        expect(values.rows[index], `${label} missing row`).toBe(0xffffffff);
        expect(Number.isNaN(values.distances[index]), `${label} missing distance`).toBe(true);
        expect(values.codes[index], `${label} no-hit status`).toBe(STATUS.NO_HIT);
        continue;
      }
      const distance =
        expected.responses.reduce((sum, response) => sum + response.t * response.weight, 0) /
        expected.responses.reduce((sum, response) => sum + response.weight, 0);
      expectRaycastNumber(
        values.distances[index],
        distance,
        DISTANCE_TOLERANCE,
        `${label} expected distance`
      );
      expect(values.rows[index], `${label} maximum-weight row at distance ${distance}`).toBe(
        maximum.row
      );
      expect(values.codes[index], `${label} hit status`).toBe(0);
      const norm = Math.hypot(...ray.direction);
      for (let axis = 0; axis < 3; axis++) {
        expectRaycastNumber(
          values.positions[3 * index + axis],
          ray.origin[axis] + (distance * ray.direction[axis]) / norm,
          DISTANCE_TOLERANCE,
          `${label} hit position axis ${axis}`
        );
      }
      const normal = values.normals.slice(index * 3, index * 3 + 3);
      expectRaycastNumber(Math.hypot(...normal), 1, OPACITY_TOLERANCE, `${label} unit normal`);
      expect(
        normal.reduce((sum, value, axis) => sum + value * ray.direction[axis], 0),
        `${label} normal ${normal} must face the origin`
      ).toBeLessThanOrEqual(OPACITY_TOLERANCE);
    }
  } finally {
    fixture.destroy();
  }
});

it('integrates the isotropic centre, offset and half-line, and counts a multi-cell row once', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeTestScene([0], [0.8], 0.5);
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-2, -2, -2], cellSize: 0.5},
      [8, 8, 8]
    );
    const rays = [
      makeRay([0, -5, 0], [0, 2, 0], 10),
      makeRay([0.5, -5, 0], [0, 1, 0], 10),
      makeRay([0, 0, 0], [0, 1, 0], 10),
      makeRay([0, 0.25, 0], [0, 1, 0], 10),
      makeRay([0, -5, 0], [0, -1, 0], 10),
      makeRay([0, 0, 0], [0, 0, 0], 10)
    ];
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), grid.port, rays);
    await fixture.run();
    const actual = await cast.read();
    const integral = 0.8 * 0.5 * Math.sqrt(2 * Math.PI);
    // Multiplying the same alpha in every cell would give 0.2^8 instead of 0.2.
    const transmissions = [0.2, 1 - 0.8 * Math.exp(-0.5), 0.2, 1, 1, 1];
    const integrals = [
      integral,
      integral * Math.exp(-0.5),
      integral / 2,
      castSplatRayOnCPU(scene, rays[3]).densityIntegral,
      0,
      0
    ];
    for (const [index, expected] of transmissions.entries()) {
      expectRaycastNumber(
        actual.transmission[index],
        expected,
        CLOSED_FORM_TOLERANCE,
        `ray ${index} transmission`
      );
      expectRaycastNumber(
        actual.density[index],
        integrals[index],
        CLOSED_FORM_TOLERANCE,
        `ray ${index} integral`
      );
    }
    expect(actual.codes).toEqual([
      0,
      0,
      0,
      STATUS.NO_HIT,
      STATUS.MISSED_GRID | STATUS.NO_HIT,
      STATUS.INVALID_RAY | STATUS.NO_HIT
    ]);
    expect(actual.rows).toEqual([0, 0, 0, 0xffffffff, 0xffffffff, 0xffffffff]);
  } finally {
    fixture.destroy();
  }
});

it('composites the three sheets in t order, matches endpoint form and resolves nearest threshold crossings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeTestScene([10, 6, 3], [0.5, 0.75, 0.3]);
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-8, -2, -8], cellSize: 16}, [1, 1, 1]);
    const upload = uploadRaycastScene(fixture, scene);
    const rays = [makeRay([0, 0, 0], [0, 3, 0], 12)];
    const expected = addRaycast(fixture, upload, grid.port, rays, {id: 'expected'});
    const median = addRaycast(fixture, upload, grid.port, rays, {id: 'median', hitMode: 'median'});
    const endpoints = addRaycast(
      fixture,
      upload,
      grid.port,
      [...rays, makeRay([1, 1, 1], [0, 0, 0], 0)],
      {id: 'endpoints', hitMode: 'maximum-weight'},
      {},
      true
    );
    const surface = addRaycast(
      fixture,
      upload,
      grid.port,
      rays,
      {id: 'surface', hitMode: 'first-surface'},
      {firstSurfaceOpacity: 0.9}
    );
    await fixture.run();
    const [weighted, middle, endpoint, first] = await Promise.all([
      expected.read(),
      median.read(),
      endpoints.read(),
      surface.read()
    ]);
    const theoretical = 4.925 / 0.9125;
    for (const [label, values, distance, row] of [
      ['weighted', weighted, theoretical, 1],
      ['median', middle, 6, 1],
      ['endpoint maximum', endpoint, 6, 1],
      ['first surface 90%', first, 10, 0]
    ] as const) {
      // A list-order compositor hits the farthest sheet at 10 first; it cannot produce median 6.
      expectRaycastNumber(values.transmission[0], 0.0875, CLOSED_FORM_TOLERANCE, `${label} T`);
      expectRaycastNumber(
        values.distances[0],
        distance,
        CLOSED_FORM_TOLERANCE,
        `${label} distance`
      );
      expect(values.rows[0], label).toBe(row);
      expect(values.codes[0], label).toBe(0);
    }
    expect(endpoint.codes[1]).toBe(STATUS.ZERO_LENGTH | STATUS.NO_HIT);
    expect(endpoint.transmission[1]).toBe(1);
    expect(endpoint.opacity[1]).toBe(0);
    expectRaycastNumber(
      endpoint.density[0],
      weighted.density[0],
      CLOSED_FORM_TOLERANCE,
      'endpoint density equals direction form'
    );
  } finally {
    fixture.destroy();
  }
});

it('owns an exact parallel cell plane on the higher side and finds density when the maximum is outside the grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      ...makeTestScene([3, -0.25], [0.8, 0.7]),
      positions: [1, 3, 0, 0, -0.25, 0]
    });
    const settings: GPUSplatRayGridSettings = {origin: [-1, 0, -1], cellSize: 1, supportSigma: 2};
    const grid = uploadRaycastGrid(fixture, scene, settings, [3, 5, 2]);
    const rays = [makeRay([0, 0, 0], [0, 1, 0], 5), makeRay([0, 5, 0], [0, -1, 0], 5)];
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), grid.port, rays);
    await fixture.run();
    const actual = await cast.read();
    for (const [index, ray] of rays.entries()) {
      const reference = castSplatRayOnCPU(scene, ray, {supportSigma: settings.supportSigma});
      expectRaycastNumber(
        actual.transmission[index],
        reference.segmentTransmittance,
        CLOSED_FORM_TOLERANCE,
        `boundary ray ${index} T`
      );
      expectRaycastNumber(
        actual.density[index],
        reference.densityIntegral,
        CLOSED_FORM_TOLERANCE,
        `boundary ray ${index} density`
      );
      expect(actual.rows[index], `boundary ray ${index} hit row`).toBe(0);
    }
    expect(actual.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps nearest responses under the response cap and rewrites results and grid-loss flags on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeTestScene([6, 3], [0.75, 0.6]);
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-8, -2, -8], cellSize: 16}, [1, 1, 1]);
    const upload = uploadRaycastScene(fixture, scene);
    const rays = [makeRay([0, 0, 0], [0, 1, 0])];
    const median = addRaycast(fixture, upload, grid.port, rays, {
      id: 'normal-median',
      hitMode: 'median'
    });
    const capped = addRaycast(fixture, upload, grid.port, rays, {
      id: 'capped-median',
      hitMode: 'median',
      maximumCellResponses: 1
    });
    await fixture.run();
    const initial = await capped.read();
    const full = await median.read();
    // Row order gives the median at 6. Near-first order gives it at 3.
    expectRaycastNumber(full.distances[0], 3, CLOSED_FORM_TOLERANCE, 'uncapped nearest median');
    expectRaycastNumber(initial.distances[0], 3, CLOSED_FORM_TOLERANCE, 'retained nearest median');
    expectRaycastNumber(
      initial.transmission[0],
      0.1,
      CLOSED_FORM_TOLERANCE,
      'segment transmission includes both responses'
    );
    expect(initial.codes).toEqual([STATUS.TRUNCATED]);
    expect(initial.loss).toEqual([1]);

    capped.parameters.buffer.write(getGPUSplatRaycastParameterValues({minimumAlpha: 0.7}));
    grid.candidateOverflow.buffer.write(Uint32Array.of(1));
    grid.complete.buffer.write(Uint32Array.of(0));
    await fixture.run();
    const overflow = await capped.read();
    expectRaycastNumber(
      overflow.distances[0],
      6,
      CLOSED_FORM_TOLERANCE,
      'changed alpha threshold on replay'
    );
    expect(overflow.codes).toEqual([STATUS.TRUNCATED]);
    expect(overflow.loss).toEqual([1]);

    grid.candidateOverflow.buffer.write(Uint32Array.of(0));
    grid.complete.buffer.write(Uint32Array.of(1));
    capped.origins.buffer.write(Float32Array.of(100, 0, 0));
    await fixture.run();
    const replay = await capped.read();
    expect(replay.codes).toEqual([STATUS.MISSED_GRID | STATUS.NO_HIT]);
    expect(replay.rows).toEqual([0xffffffff]);
    expect(Number.isNaN(replay.distances[0])).toBe(true);
    expect(replay.transmission).toEqual([1]);
    expect(replay.opacity).toEqual([0]);
    expect(replay.density).toEqual([0]);
    expect(replay.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('reports both walk limits and preserves full transmission beyond ordered termination', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeTestScene([1, 2, 3, 4], [0.98, 0.98, 0.98, 0.5], 0.15);
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-2, 0, -2], cellSize: 1}, [4, 6, 4]);
    const upload = uploadRaycastScene(fixture, scene);
    const rays = [makeRay([0, 0, 0], [0, 1, 0], 6)];
    const full = addRaycast(fixture, upload, grid.port, rays, {id: 'full-ray'});
    const cellCap = addRaycast(fixture, upload, grid.port, rays, {
      id: 'cell-cap',
      maximumRayCells: 2
    });
    const singleCell = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-3, -1, -3], cellSize: 8},
      [1, 1, 1]
    );
    const listCap = addRaycast(fixture, upload, singleCell.port, rays, {
      id: 'list-cap',
      maximumCellSplats: 1
    });
    await fixture.run();
    const exact = await full.read();
    const short = await cellCap.read();
    const prefix = await listCap.read();
    // Three 0.98 responses stop compositing. Full transmission still includes the fourth.
    const weightSum = 0.98 + 0.02 * 0.98 + 0.02 ** 2 * 0.98;
    const weighted = (0.98 + 2 * 0.02 * 0.98 + 3 * 0.02 ** 2 * 0.98) / weightSum;
    expectRaycastNumber(
      exact.transmission[0],
      0.02 ** 3 * 0.5,
      5e-9,
      'full transmission after floor'
    );
    expectRaycastNumber(
      exact.distances[0],
      weighted,
      CLOSED_FORM_TOLERANCE,
      'hit mean stops at floor'
    );
    expect(exact.loss).toEqual([0]);
    expect(short.codes).toEqual([STATUS.TRUNCATED]);
    expect(short.loss).toEqual([1]);
    expect(prefix.codes).toEqual([STATUS.TRUNCATED]);
    expect(prefix.loss).toEqual([1]);
    expect(prefix.rows).toEqual([0]);
    expectRaycastNumber(
      prefix.transmission[0],
      0.02,
      CLOSED_FORM_TOLERANCE,
      'list prefix keeps row zero'
    );
  } finally {
    fixture.destroy();
  }
});

it('matches independent quadrature on an oblique thin splat and short segments', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene(quadrature.scene);
    const rays = quadrature.cases.map(({origin, direction, tMin, tMax}) => ({
      origin: [origin[0], origin[1], origin[2]] as const,
      direction: [direction[0], direction[1], direction[2]] as const,
      tMin,
      tMax
    }));
    // A thin tilted Gaussian has an oblique maximum far from its projected centre.
    // Direct quadrature also detects cancellation in the difference of nearly equal erfs.
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-3, -1, -3], cellSize: 0.5},
      [12, 12, 12]
    );
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), grid.port, rays);
    await fixture.run();
    const result = await cast.read();
    expect(result.loss).toEqual([0]);
    for (const [index, reference] of quadrature.cases.entries()) {
      const label = `quadrature segment ${index} [${reference.tMin}, ${reference.tMax}]`;
      expectRaycastNumber(
        result.density[index],
        reference.density,
        8e-9 + 4e-5 * reference.density,
        `${label} density (8e-9 absolute + 4e-5 relative)`
      );
      expectRaycastNumber(
        result.transmission[index],
        reference.transmittance,
        OPACITY_TOLERANCE,
        `${label} transmission`
      );
      if (reference.distance === null) {
        expect(result.rows[index], label).toBe(0xffffffff);
        expect(result.codes[index], label).toBe(STATUS.NO_HIT);
        expect(Number.isNaN(result.distances[index]), label).toBe(true);
      } else {
        expect(result.rows[index], label).toBe(0);
        expect(result.codes[index], label).toBe(0);
        expectRaycastNumber(
          result.distances[index],
          reference.distance,
          DISTANCE_TOLERANCE,
          `${label} maximum`
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves centre-line opacity for a millimetre sphere several kilometres away', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const centre = [2000, 4000, 6000] as const;
    const scene = packSplatTestScene({
      positions: centre,
      scales: [1 / 1024, 1 / 1024, 1 / 1024],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    });
    const grid = uploadRaycastGrid(fixture, scene, {origin: [0, 0, 0], cellSize: 8192}, [1, 1, 1]);
    const cast = addRaycast(
      fixture,
      uploadRaycastScene(fixture, scene),
      grid.port,
      [makeRay([0, 0, 0], [1, 2, 3], 8000)],
      {hitMode: 'maximum-weight'}
    );
    await fixture.run();
    const result = await cast.read();
    const expectedDistance = Math.hypot(...centre);
    const float32UnitRoundoff = 2 ** -24;
    // The scene-space anchor is exact. Its conversion to distance includes a square root
    // and a multiplication, bounded here by three float32 unit roundoffs of the distance.
    expectRaycastNumber(
      result.distances[0],
      expectedDistance,
      3 * float32UnitRoundoff * expectedDistance,
      'distant centre distance'
    );
    // The input ray is exactly collinear, so m² is zero regardless of the sphere's scale.
    expectRaycastNumber(
      result.transmission[0],
      1 - Math.fround(0.8),
      float32UnitRoundoff,
      'distant centre transmission'
    );
    expect(result.rows).toEqual([0]);
    expect(result.codes).toEqual([0]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('includes a sphere at the segment endpoint and ties coincident peaks by row across scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sphere = packSplatTestScene({
      positions: [3, 0, 0],
      scales: [0.7, 0.7, 0.7],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    });
    const coincident = packSplatTestScene({
      positions: [3, 0, 0, 3, 0, 0],
      scales: [1, 1, 1, 0.7, 0.7, 0.7],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.75, 0.75]
    });
    const settings = {origin: [-2, -4, -4], cellSize: 12} as const;
    const endpoint = addRaycast(
      fixture,
      uploadRaycastScene(fixture, sphere),
      uploadRaycastGrid(fixture, sphere, settings, [1, 1, 1]).port,
      [{...makeRay([0, 0, 0], [1, 0, 0], 4), tMin: 3}],
      {id: 'exact-endpoint', hitMode: 'maximum-weight'}
    );
    const median = addRaycast(
      fixture,
      uploadRaycastScene(fixture, coincident),
      uploadRaycastGrid(fixture, coincident, settings, [1, 1, 1]).port,
      [makeRay([0, 0, 0], [1, 0, 0], 4)],
      {id: 'equal-peak-rows', hitMode: 'median'}
    );
    await fixture.run();
    const [boundary, tie] = await Promise.all([endpoint.read(), median.read()]);
    expect(boundary.rows, 'the inclusive near endpoint contains the sphere peak').toEqual([0]);
    expect(boundary.codes).toEqual([0]);
    expect(boundary.distances).toEqual([3]);
    expect(boundary.transmission).toEqual([1 - Math.fround(0.8)]);
    // Both peaks have t = 3. Row zero sorts first and its alpha of 0.75 reaches the median.
    expect(tie.rows, 'equal peaks use scene row as the second sort key').toEqual([0]);
    expect(tie.codes).toEqual([0]);
    expect(tie.distances).toEqual([3]);
    expect(tie.transmission).toEqual([0.25 ** 2]);
  } finally {
    fixture.destroy();
  }
});

it('accepts equality at default minimum opacity and at a capped first-surface threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const settings = {origin: [-2, -2, -2], cellSize: 6} as const;
    const thresholdAlpha = Math.fround(1 / 255);
    const rays = [makeRay([0, 0, 0], [1, 0, 0], 2)];
    const runThreshold = (opacity: number, firstSurface: boolean) => {
      const scene = packSplatTestScene({
        positions: [1, 0, 0],
        scales: [1, 1, 1],
        rotations: [1, 0, 0, 0],
        opacities: [opacity]
      });
      return addRaycast(
        fixture,
        uploadRaycastScene(fixture, scene),
        uploadRaycastGrid(fixture, scene, settings, [1, 1, 1]).port,
        rays,
        {
          id: firstSurface ? 'capped-first' : 'minimum-opacity',
          hitMode: firstSurface ? 'first-surface' : 'maximum-weight'
        },
        firstSurface ? {firstSurfaceOpacity: 0.99} : {}
      );
    };
    const minimum = runThreshold(thresholdAlpha, false);
    const capped = runThreshold(1, true);
    await fixture.run();
    const [minimumResult, cappedResult] = await Promise.all([minimum.read(), capped.read()]);
    for (const [result, expectedOpacity, label] of [
      [minimumResult, thresholdAlpha, 'default minimum'],
      [cappedResult, Math.fround(0.99), 'first-surface threshold at cap']
    ] as const) {
      // One centre response adds exactly its encoded alpha to the initial zero weight.
      expect(result.opacity, label).toEqual([expectedOpacity]);
      expect(result.rows, label).toEqual([0]);
      expect(result.distances, label).toEqual([1]);
      expect(result.codes, label).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps median NO_HIT across output selections and produces unordered transmission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [1, 0, 0],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [0.25]
    });
    const uploaded = uploadRaycastScene(fixture, scene);
    const {port} = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-2, -2, -2], cellSize: 8},
      [1, 1, 1]
    );
    const common = {
      scene: uploaded,
      rayGrid: port,
      origins: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
      directions: fixture.view('float32x3', Float32Array.of(1, 0, 0)).view,
      hitMode: 'median' as const,
      tMax: 2
    };
    const onlyStatus = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const rows = fixture.view('uint32', Uint32Array.of(0));
    const withRows = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const transmission = fixture.view('float32', Float32Array.of(-1));
    fixture.graph.add(
      new GPUSplatRaycast({
        id: 'median-status-only',
        ...common,
        output: {rowStatus: onlyStatus.view}
      })
    );
    fixture.graph.add(
      new GPUSplatRaycast({
        id: 'median-with-row',
        ...common,
        output: {rowStatus: withRows.view, hitRows: rows.view}
      })
    );
    fixture.graph.add(
      new GPUSplatRaycast({
        id: 'unordered-transmission',
        ...common,
        output: {transmittances: transmission.view}
      })
    );
    await fixture.run();
    expect(await readIntegers(onlyStatus.buffer), 'an unreached median with status alone').toEqual([
      STATUS.NO_HIT
    ]);
    expect(await readIntegers(withRows.buffer), 'an unreached median with a row output').toEqual([
      STATUS.NO_HIT
    ]);
    expect(await readIntegers(rows.buffer)).toEqual([0xffffffff]);
    expect(
      await readFloats(transmission.buffer),
      'unordered complement of exact alpha 0.25'
    ).toEqual([0.75]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {cellSize: 8, dimensions: [1, 1, 1] as const, description: 'in the segment cell'},
  {cellSize: 1, dimensions: [7, 4, 4] as const, description: 'outside the segment cells'}
])('integrates an off-segment peak $description', async ({cellSize, dimensions}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeTestScene([0], [1], 1);
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-2, -2, -2], cellSize, supportSigma: 1},
      dimensions
    );
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), grid.port, [
      {...makeRay([0, 0, 0], [1, 0, 0], 3), tMin: 2}
    ]);
    await fixture.run();
    const result = await cast.read();
    // sqrt(pi/2) * [erf(3/sqrt(2)) - erf(2/sqrt(2))].
    // The terms are evaluated as erfc(2/sqrt(2)) ~= 0.0455 and erfc(3/sqrt(2)) ~= 0.0027.
    // A 2e-7 absolute bound covers the 1.2e-7 relative error of erfc and float32 rounding.
    expectRaycastNumber(result.density[0], 0.0536424314189408, 2e-7, 'off-segment Gaussian tail');
    expect(result.transmission).toEqual([1]);
    expect(result.codes).toEqual([STATUS.NO_HIT]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('returns exact transmission through a complete empty grid without charging cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeTestScene([], []);
    const {port} = uploadRaycastGrid(fixture, scene, {origin: [0, 0, 0], cellSize: 1}, [2, 1, 1]);
    const transmission = fixture.view('float32', Float32Array.of(-1));
    fixture.graph.add(
      new GPUSplatRaycast({
        scene: uploadRaycastScene(fixture, scene),
        rayGrid: port,
        origins: fixture.view('float32x3', Float32Array.of(0.25, 0.5, 0.5)).view,
        directions: fixture.view('float32x3', Float32Array.of(1, 0, 0)).view,
        tMax: 1.5,
        maximumRayCells: 1,
        output: {transmittances: transmission.view}
      })
    );
    await fixture.run();
    expect(
      await readFloats(transmission.buffer),
      'empty scene across two cells with a one-cell cap'
    ).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 0, 0, 0], normal: [-1, 0, 0], tolerance: 0, heading: 'identity'},
  {rotation: [1, 0, 0, 1], normal: [0, -1, 0], tolerance: 4 * 2 ** -24, heading: 'quarter turn'}
])('uses the hit row shortest axis ($heading) and rewrites vector sentinels', async ({
  rotation,
  normal,
  tolerance
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [1, 1, 0],
      scales: [0.25, 1, 2],
      rotations: rotation,
      opacities: [0.8]
    });
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-2, -2, -2], cellSize: 8}, [1, 1, 1]);
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), grid.port, [
      makeRay([0, 0, 0], [1, 1, 0], 4)
    ]);
    await fixture.run();
    const hit = await cast.read();
    expect(hit.rows).toEqual([0]);
    expect(hit.codes).toEqual([0]);
    // The local x axis stays x for identity and becomes y for the quarter turn.
    // Both point away from the ray origin before the sign flip.
    for (const [axis, component] of normal.entries()) {
      expectRaycastNumber(
        hit.normals[axis],
        component,
        tolerance,
        `shortest-axis normal component ${axis}`
      );
    }
    cast.origins.buffer.write(Float32Array.of(20, 1, 0));
    await fixture.run();
    const missed = await cast.read();
    expect(missed.codes).toEqual([STATUS.MISSED_GRID | STATUS.NO_HIT]);
    expect(missed.rows).toEqual([0xffffffff]);
    for (const [label, vector] of [
      ['position', missed.positions],
      ['normal', missed.normals]
    ] as const) {
      for (const [axis, value] of vector.entries()) {
        expect(Number.isNaN(value), `missed ray ${label} axis ${axis} was ${value}`).toBe(true);
      }
    }
  } finally {
    fixture.destroy();
  }
});

function makeXAxisScene(distances: readonly number[], opacities: readonly number[]) {
  return packSplatTestScene({
    positions: distances.flatMap(distance => [distance, 0, 0]),
    scales: distances.flatMap(() => [1, 1, 1]),
    rotations: distances.flatMap(() => [1, 0, 0, 0]),
    opacities
  });
}

it('includes the same sphere at distance 27 in endpoint and direction form', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const target = [2, 10, 25] as const;
    const scene = packSplatTestScene({
      positions: target,
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    });
    const uploaded = uploadRaycastScene(fixture, scene);
    const {port} = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-4, -4, -4], cellSize: 40},
      [1, 1, 1]
    );
    const endpoints = makeRaycastOutputs(fixture, 1);
    fixture.graph.add(
      new GPUSplatRaycast({
        id: 'exact-target',
        scene: uploaded,
        rayGrid: port,
        rayForm: 'segment-endpoints',
        origins: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
        targets: fixture.view('float32x3', Float32Array.from(target)).view,
        hitMode: 'maximum-weight',
        output: endpoints.output
      })
    );
    const directions = addRaycast(fixture, uploaded, port, [makeRay([0, 0, 0], target, 27)], {
      id: 'exact-direction',
      hitMode: 'maximum-weight'
    });
    await fixture.run();
    for (const [label, result] of [
      ['endpoint', await endpoints.read()],
      ['direction', await directions.read()]
    ] as const) {
      // 2² + 10² + 25² = 27². The maximum is exactly at the inclusive endpoint.
      expect(result.rows, label).toEqual([0]);
      expect(result.distances, label).toEqual([27]);
      expect(result.transmission, label).toEqual([1 - Math.fround(0.8)]);
      expect(result.codes, label).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('includes the exact off-axis ellipsoid peak and ties it with the sphere by row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const ellipsoid = packSplatTestScene({
      positions: [4, -2.75, 0],
      scales: [4, 12, 4],
      rotations: [1, 0, 0, 0],
      opacities: [0.75]
    });
    const tieScene = packSplatTestScene({
      positions: [3, 4, 0, 4, -2.75, 0],
      scales: [1, 1, 1, 4, 12, 4],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.75, 0.75]
    });
    const grid = {origin: [-64, -64, -64], cellSize: 128} as const;
    const ray = makeRay([0, 0, 0], [3, 4, 0], 6);
    const boundary = addRaycast(
      fixture,
      uploadRaycastScene(fixture, ellipsoid),
      uploadRaycastGrid(fixture, ellipsoid, grid, [1, 1, 1]).port,
      [{...ray, tMin: 5}],
      {id: 'ellipsoid-endpoint', hitMode: 'maximum-weight'}
    );
    const tie = addRaycast(
      fixture,
      uploadRaycastScene(fixture, tieScene),
      uploadRaycastGrid(fixture, tieScene, grid, [1, 1, 1]).port,
      [ray],
      {id: 'ellipsoid-tied-peak', hitMode: 'median'}
    );
    await fixture.run();
    const endpoint = await boundary.read();
    // At (3, 4, 0) the derivative is 3/16 - 27/144 = 0 and m²=97/256.
    expect(endpoint.rows).toEqual([0]);
    expect(endpoint.distances).toEqual([5]);
    expect(endpoint.codes).toEqual([0]);
    expectRaycastNumber(
      endpoint.transmission[0],
      1 - 0.75 * Math.exp(-97 / 512),
      4e-7,
      'exact metric peak transmission'
    );
    const tied = await tie.read();
    expect(tied.rows, 'spherical row wins the exact metric-distance tie').toEqual([0]);
    expect(tied.distances).toEqual([5]);
    expect(tied.codes).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps a millimetre-scale perpendicular offset in a kilometre-scale subtraction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [8193, 8193, 0],
      scales: [1 / 1024, 1 / 1024, 1 / 1024],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    });
    const {port} = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-1, -1, -1], cellSize: 16384},
      [1, 1, 1]
    );
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), port, [
      makeRay([2 ** -11, 0, 0], [1, 1, 0], 12000)
    ]);
    await fixture.run();
    const result = await cast.read();
    // The perpendicular offset is 2^-11 / sqrt(2), exactly 1/sqrt(8) in sigma units.
    expectRaycastNumber(
      result.transmission[0],
      1 - Math.fround(0.8) * Math.exp(-1 / 16),
      4e-7,
      'offset transmission'
    );
    expect(result.rows).toEqual([0]);
    expect(result.codes).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'strictly outside',
    centre: [1, 2 ** -14, 2],
    scale: 1,
    expectedRow: 0xffffffff,
    transmission: 1,
    density: 0
  },
  {
    name: 'exact tangent',
    centre: [308 / 128, 435 / 128, 2],
    scale: 533 / 128,
    expectedRow: 0,
    transmission: 1 - Math.exp(-0.5),
    density: 2.3359840524
  }
])('classifies $name to spherical support', async ({
  centre,
  scale,
  expectedRow,
  transmission,
  density
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: centre,
      scales: [scale, scale, scale],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const {port} = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-8, -8, -8], cellSize: 24, supportSigma: 1},
      [1, 1, 1]
    );
    const cast = addRaycast(
      fixture,
      uploadRaycastScene(fixture, scene),
      port,
      [makeRay([0, 0, 0], [0, 0, 1], 4)],
      {hitMode: 'maximum-weight'}
    );
    await fixture.run();
    const result = await cast.read();
    expect(result.rows).toEqual([expectedRow]);
    expect(result.codes).toEqual([expectedRow === 0 ? 0 : STATUS.NO_HIT]);
    expect(result.loss).toEqual([0]);
    // 308² + 435² = 533², whereas 1 + 2^-28 is strictly above one.
    // The tangent's integral keeps its analytic erfc and float32 error allowance.
    expectRaycastNumber(
      result.transmission[0],
      transmission,
      density ? 4e-7 : 0,
      'support transmission'
    );
    expectRaycastNumber(result.density[0], density, density ? 2e-6 : 0, 'support density');
  } finally {
    fixture.destroy();
  }
});

it('orders close median and strict-floor decisions before rounding the products', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const secondOpacity = Math.fround(0.3333333134651184);
    const floorSecond = Math.fround(0.6875000596046448);
    const floorThird = Math.fround(0.9679999947547913);
    const floorLast = Math.fround(0.8);
    const medianScene = makeXAxisScene([1, 2, 3], [0.25, secondOpacity, 0.75]);
    const floorScene = makeXAxisScene([1, 2, 3, 1000], [1, floorSecond, floorThird, floorLast]);
    const setup = (
      scene: SplatReferenceScene,
      id: string,
      hitMode: 'expected' | 'median',
      tMax: number
    ) =>
      addRaycast(
        fixture,
        uploadRaycastScene(fixture, scene),
        uploadRaycastGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 1200}, [1, 1, 1]).port,
        [makeRay([0, 0, 0], [1, 0, 0], tMax)],
        {id, hitMode}
      );
    const median = setup(medianScene, 'precise-median', 'median', 4);
    const floor = setup(floorScene, 'precise-floor', 'expected', 1100);
    await fixture.run();
    const middle = await median.read();
    const transmissionBeforeMedian = 0.75 * (1 - secondOpacity);
    expect(transmissionBeforeMedian).toBeGreaterThan(0.5);
    expect(middle.rows).toEqual([2]);
    expect(middle.distances).toEqual([3]);
    expectRaycastNumber(
      middle.transmission[0],
      transmissionBeforeMedian * 0.25,
      2 ** -25,
      'full median-scene transmission'
    );
    const stopped = await floor.read();
    const firstThreeTransmission = 0.01 * (1 - floorSecond) * (1 - floorThird);
    const expectedMean =
      (0.99 + 2 * 0.01 * floorSecond + 3 * 0.01 * (1 - floorSecond) * floorThird) /
      (1 - firstThreeTransmission);
    expect(firstThreeTransmission).toBeLessThan(1e-4);
    expectRaycastNumber(
      stopped.distances[0],
      expectedMean,
      4 * 2 ** -24,
      'ordered mean excludes the fourth, distant response'
    );
    expectRaycastNumber(
      stopped.transmission[0],
      firstThreeTransmission * (1 - floorLast),
      5e-12,
      'full transmission includes the fourth response'
    );
    expect(stopped.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps both status routes independent of the ordered cell-response cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeXAxisScene([1, 2], [0.3, 0.3]);
    const {port} = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-4, -4, -4], cellSize: 12},
      [1, 1, 1]
    );
    const input = {
      scene: uploadRaycastScene(fixture, scene),
      rayGrid: port,
      origins: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
      directions: fixture.view('float32x3', Float32Array.of(1, 0, 0)).view,
      tMax: 3,
      hitMode: 'median' as const,
      maximumCellResponses: 1
    };
    const transmission = fixture.view('float32', Float32Array.of(-1));
    const runs = [false, true].map(withTransmission => {
      const status = fixture.view('uint32', Uint32Array.of(0xffffffff));
      const loss = fixture.view('uint32', Uint32Array.of(0xffffffff));
      fixture.graph.add(
        new GPUSplatRaycast({
          id: withTransmission ? 'median-status-and-transmission' : 'median-status-without-hit',
          ...input,
          output: {
            status: {candidateOverflow: loss.view},
            rowStatus: status.view,
            ...(withTransmission ? {transmittances: transmission.view} : {})
          }
        })
      );
      return {status, loss, withTransmission};
    });
    await fixture.run();
    for (const {status, loss, withTransmission} of runs) {
      expect(
        await readIntegers(status.buffer),
        `median exists, with transmission output ${withTransmission}`
      ).toEqual([0]);
      expect(
        await readIntegers(loss.buffer),
        `no ordering loss, with transmission output ${withTransmission}`
      ).toEqual([0]);
    }
    expectRaycastNumber(
      (await readFloats(transmission.buffer))[0],
      (1 - Math.fround(0.3)) ** 2,
      2 ** -25,
      'both responses contribute to segment transmission'
    );
  } finally {
    fixture.destroy();
  }
});

it('flags and skips a duplicate row in a caller-supplied CSR list', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeXAxisScene([1], [0.5]);
    const {port} = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-4, -4, -4], cellSize: 12},
      [1, 1, 1]
    );
    const doubledCount = fixture.view('uint32', Uint32Array.of(2));
    const malformed = {
      ...port,
      sceneRows: fixture.view('uint32', Uint32Array.of(0, 0)).view,
      cellOffsets: fixture.view('uint32', Uint32Array.of(0, 2)).view,
      status: {...port.status, count: doubledCount.view, requiredCount: doubledCount.view}
    };
    const ray = makeRay([0, 0, 0], [1, 0, 0], 2);
    const cast = addRaycast(fixture, uploadRaycastScene(fixture, scene), malformed, [ray]);
    await fixture.run();
    const result = await cast.read();
    expect(result.transmission, 'duplicate response must not be multiplied').toEqual([0.5]);
    expectRaycastNumber(
      result.density[0],
      castSplatRayOnCPU(scene, ray).densityIntegral,
      4e-7,
      'duplicate row must not be integrated twice'
    );
    expect(result.codes).toEqual([STATUS.TRUNCATED]);
    expect(result.loss).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('reports NO_HIT when the ordered first surface lies beyond the transparency floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = makeXAxisScene([1, 2, 3, 4], [1, 1, 1, 1]);
    const grid = uploadRaycastGrid(
      fixture,
      reference,
      {origin: [-4, -4, -4], cellSize: 12},
      [1, 1, 1]
    );
    const scene = uploadRaycastScene(fixture, grid.scene);
    const cast = addRaycast(
      fixture,
      scene,
      grid.port,
      [makeRay([0, 0, 0], [1, 0, 0], 5)],
      {hitMode: 'first-surface'},
      {firstSurfaceOpacity: 0.9999995, minimumOpacity: 0}
    );
    const segmentStatus = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatRaycast({
        id: 'segment-threshold-only',
        scene,
        rayGrid: grid.port,
        origins: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
        directions: fixture.view('float32x3', Float32Array.of(1, 0, 0)).view,
        tMax: 5,
        hitMode: 'first-surface',
        firstSurfaceOpacity: 0.9999995,
        minimumOpacity: 0,
        output: {rowStatus: segmentStatus.view}
      })
    );
    await fixture.run();
    const result = await cast.read();
    expect(result.codes).toEqual([STATUS.NO_HIT]);
    expect(result.rows).toEqual([0xffffffff]);
    expect(result.distances).toEqual([NaN]);
    expect(result.loss).toEqual([0]);
    expectRaycastNumber(result.transmission[0], 1e-8, 2e-15, 'all four segment responses');
    expect(await readIntegers(segmentStatus.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uploads distinct constructor alpha thresholds with the shared first-surface default', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = makeXAxisScene([1, 2, 5], [0.15, 0.4, 0.9]);
    const grid = uploadRaycastGrid(
      fixture,
      reference,
      {origin: [-4, -4, -4], cellSize: 12},
      [1, 1, 1]
    );
    const scene = uploadRaycastScene(fixture, grid.scene);
    const origins = fixture.view('float32x3', Float32Array.of(0, 0, 0)).view;
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0)).view;
    const results = [0.1, 0.2].map(minimumAlpha => {
      const transmittances = fixture.view('float32', Float32Array.of(NaN));
      const hitDistances = fixture.view('float32', Float32Array.of(NaN));
      fixture.graph.add(
        new GPUSplatRaycast({
          id: `constructor-alpha-${minimumAlpha}`,
          scene,
          rayGrid: grid.port,
          origins,
          directions,
          tMax: 6,
          hitMode: 'first-surface',
          minimumAlpha,
          output: {transmittances: transmittances.view, hitDistances: hitDistances.view}
        })
      );
      return {transmittances, hitDistances};
    });
    await fixture.run();
    for (const [index, {transmittances, hitDistances}] of results.entries()) {
      const tail = (1 - Math.fround(0.4)) * (1 - Math.fround(0.9));
      const expected = index === 0 ? tail * (1 - Math.fround(0.15)) : tail;
      expectRaycastNumber(
        (await readFloats(transmittances.buffer))[0],
        expected,
        2 ** -27,
        `threshold case ${index}`
      );
      // Opacity after the first two responses is .49 or .4. Both reach the shared .5 default at 5.
      expect(await readFloats(hitDistances.buffer)).toEqual([5]);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the weight residual to select the maximum-weight hit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = makeXAxisScene([2, 5], [0.25, Math.fround(1 / 3)]);
    const grid = uploadRaycastGrid(
      fixture,
      reference,
      {origin: [-4, -4, -4], cellSize: 12},
      [1, 1, 1]
    );
    const cast = addRaycast(
      fixture,
      uploadRaycastScene(fixture, grid.scene),
      grid.port,
      [makeRay([0, 0, 0], [1, 0, 0], 6)],
      {hitMode: 'maximum-weight'}
    );
    await fixture.run();
    const result = await cast.read();
    // The second weight is 0.25 + 2^-27, which rounds to 0.25 in one float32 word.
    expect(0.75 * Math.fround(1 / 3)).toBe(0.25 + 2 ** -27);
    expect(result.rows).toEqual([1]);
    expect(result.distances).toEqual([5]);
    expect(result.codes).toEqual([0]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
