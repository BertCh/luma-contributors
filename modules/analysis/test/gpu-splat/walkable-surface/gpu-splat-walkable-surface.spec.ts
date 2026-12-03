// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURasterTravelTime} from '../../../src/raster-analysis/travel-time/gpu-raster-travel-time';
import {getGPURasterTravelTimeParameterValues} from '../../../src/raster-analysis/travel-time/travel-time-parameters';
import {
  getGPUSplatWalkableSurfaceLatticeParameterValues,
  getGPUSplatWalkableSurfaceParameterValues,
  GPUSplatWalkableSurface
} from '../../../src/splat-analysis/walkable-surface/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  CONTACT_BAND_CAPSULES,
  CONTACT_BAND_SPLATS,
  NAVIGATION_CAPSULES,
  NAVIGATION_RASTER,
  NAVIGATION_SETTINGS,
  NAVIGATION_SPLATS,
  referenceCapsuleCollisions,
  referenceWalkableRaster,
  type ReferenceCapsule,
  type ReferenceRaster,
  type ReferenceSettings,
  type ReferenceSplat
} from './splat-walkable-surface-oracle';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const GUARD = 173;
// Allow rounding in the analytic float32 slice. The looser slowness tolerance also covers
// division by a quantized cosine.
const ELEVATION_TOLERANCE = 2e-5;
const SLOWNESS_TOLERANCE = 1e-4;

function uploadScene(fixture: Fixture, splats: ReferenceSplat[]) {
  const positions = fixture.view(
    'float32x3',
    new Float32Array(splats.flatMap(splat => splat.center)),
    4
  );
  const scales = fixture.view(
    'float32x3',
    new Float32Array(splats.flatMap(splat => splat.scale)),
    8
  );
  const quaternionWords = new Float32Array(Math.max(splats.length * 4, 4));
  quaternionWords.set(splats.flatMap(splat => splat.rotation ?? [1, 0, 0, 0]));
  const rotations = fixture.view('float32', quaternionWords, 12);
  return {
    positions: positions.view,
    scales: scales.view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: splats.length,
      byteOffset: 12
    }),
    opacities: fixture.view('float32', new Float32Array(splats.map(splat => splat.opacity ?? 1)))
      .view,
    mask: fixture.view('uint32', new Uint32Array(splats.map(splat => splat.mask ?? 1)), 4).view
  };
}

function uploadCapsules(fixture: Fixture, queries: ReferenceCapsule[]) {
  const positions = fixture.view(
    'float32x3',
    new Float32Array(queries.flatMap(query => query.center)),
    8
  );
  return {
    positions,
    capsules: {
      search: 'exhaustive' as const,
      positions: positions.view,
      radii: fixture.view('float32', new Float32Array(queries.map(query => query.radius)), 4).view,
      halfLengths: fixture.view(
        'float32',
        new Float32Array(queries.map(query => query.halfLength)),
        12
      ).view
    }
  };
}

function uploadOutputs(fixture: Fixture, raster: ReferenceRaster, capsuleCount?: number) {
  const cellCount = raster.grid.width * raster.grid.height;
  const integers = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(GUARD), 4);
  const floats = (length: number) =>
    fixture.view('float32', new Float32Array(length).fill(GUARD), 8);
  const mainStatus = {
    invalidCount: integers(1),
    unresolvedCount: integers(1),
    candidateOverflow: integers(1),
    approximation: integers(1),
    iterationCount: integers(1),
    converged: integers(1),
    iterationLimitReached: integers(1),
    complete: integers(1)
  };
  const occupancy = integers(cellCount * raster.layerCount);
  const elevation = floats(cellCount);
  const slowness = floats(cellCount);
  const validity = integers(cellCount);
  const regionLabels = integers(cellCount);
  const collision =
    capsuleCount === undefined
      ? undefined
      : {
          collides: integers(capsuleCount),
          validity: integers(capsuleCount),
          invalidCount: integers(1),
          unresolvedCount: integers(1),
          complete: integers(1)
        };
  return {
    output: {
      occupancy: occupancy.view,
      elevation: elevation.view,
      slowness: slowness.view,
      validity: validity.view,
      regionLabels: regionLabels.view,
      status: {
        invalidCount: mainStatus.invalidCount.view,
        unresolvedCount: mainStatus.unresolvedCount.view,
        candidateOverflow: mainStatus.candidateOverflow.view,
        approximation: mainStatus.approximation.view,
        iterationCount: mainStatus.iterationCount.view,
        converged: mainStatus.converged.view,
        iterationLimitReached: mainStatus.iterationLimitReached.view,
        complete: mainStatus.complete.view
      },
      collisions: collision && {
        collides: collision.collides.view,
        validity: collision.validity.view,
        status: {
          invalidCount: collision.invalidCount.view,
          unresolvedCount: collision.unresolvedCount.view,
          complete: collision.complete.view
        }
      }
    },
    readOccupancy: () => readIntegers(occupancy.buffer, 4),
    readElevation: () => readFloats(elevation.buffer, 8),
    readSlowness: () => readFloats(slowness.buffer, 8),
    readValidity: () => readIntegers(validity.buffer, 4),
    readLabels: () => readIntegers(regionLabels.buffer, 4),
    readStatus: async (kind: keyof typeof mainStatus) =>
      (await readIntegers(mainStatus[kind].buffer, 4))[0],
    readCapsules: async () =>
      collision && {
        collides: collision.collides.view.length
          ? await readIntegers(collision.collides.buffer, 4)
          : [],
        validity: collision.validity.view.length
          ? await readIntegers(collision.validity.buffer, 4)
          : [],
        invalidCount: (await readIntegers(collision.invalidCount.buffer, 4))[0],
        unresolvedCount: (await readIntegers(collision.unresolvedCount.buffer, 4))[0],
        complete: (await readIntegers(collision.complete.buffer, 4))[0]
      }
  };
}

function expectFloats(actual: number[], expected: number[], tolerance: number): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(Number.isNaN(actual[index]), `cell ${index}`).toBe(true);
    } else {
      expect(Number.isFinite(actual[index]), `cell ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `cell ${index}`).toBeLessThanOrEqual(tolerance);
    }
  });
}

async function expectRaster(
  result: ReturnType<typeof uploadOutputs>,
  expected: ReturnType<typeof referenceWalkableRaster>
) {
  expect(await result.readOccupancy()).toEqual(expected.occupancy);
  expect(await result.readValidity()).toEqual(expected.validity);
  expect(await result.readLabels()).toEqual(expected.regionLabels);
  expectFloats(await result.readElevation(), expected.elevation, ELEVATION_TOLERANCE);
  expectFloats(await result.readSlowness(), expected.slowness, SLOWNESS_TOLERANCE);
}

it('matches interval, cost, region and capsule oracles on the same compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid} = NAVIGATION_RASTER;
    const result = uploadOutputs(fixture, NAVIGATION_RASTER, NAVIGATION_CAPSULES.length);
    const scene = uploadScene(fixture, NAVIGATION_SPLATS);
    const {positions, capsules} = uploadCapsules(fixture, NAVIGATION_CAPSULES);
    const parameters = fixture.view(
      'float32',
      getGPUSplatWalkableSurfaceParameterValues(NAVIGATION_SETTINGS),
      8
    );
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...NAVIGATION_RASTER,
        scene,
        parameters: parameters.view,
        capsules,
        output: result.output
      })
    );
    const seedMask = new Uint32Array(16);
    seedMask[0] = 1;
    const times = fixture.view('float32', new Float32Array(16), 4);
    const reachable = fixture.view('uint32', new Uint32Array(16));
    fixture.graph.add(
      new GPURasterTravelTime({
        grid,
        mediumKind: 'slowness',
        medium: {
          id: 'splat-slowness',
          format: 'float32',
          storage: {kind: 'buffer', values: result.output.slowness},
          validity: result.output.validity
        },
        seedMask: fixture.view('uint32', seedMask).view,
        parameters: fixture.view('float32', getGPURasterTravelTimeParameterValues({}, grid)).view,
        maximumIterations: 16,
        output: {
          travelTimes: times.view,
          validity: reachable.view,
          status: {
            converged: fixture.view('uint32', new Uint32Array(1)).view,
            iterationLimitReached: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );

    await fixture.run();
    await expectRaster(
      result,
      referenceWalkableRaster(NAVIGATION_SPLATS, NAVIGATION_RASTER, NAVIGATION_SETTINGS)
    );
    expect(await result.readCapsules()).toEqual({
      ...referenceCapsuleCollisions(NAVIGATION_SPLATS, NAVIGATION_CAPSULES, NAVIGATION_SETTINGS),
      invalidCount: 1,
      unresolvedCount: 0,
      complete: 0
    });
    expect(await result.readStatus('invalidCount')).toBe(0);
    expect(await result.readStatus('unresolvedCount')).toBe(0);
    expect(await result.readStatus('candidateOverflow')).toBe(0);
    expect(await result.readStatus('converged')).toBe(1);
    expect(await result.readStatus('iterationLimitReached')).toBe(0);
    expect(await result.readStatus('iterationCount')).toBeGreaterThan(0);
    expect(await result.readStatus('iterationCount')).toBeLessThanOrEqual(32);
    expect(await result.readStatus('approximation')).toBe(1);
    expect(await result.readStatus('complete')).toBe(0);
    const travelTimes = await readFloats(times.buffer, 4);
    expect(travelTimes[0]).toBe(0);
    expect(travelTimes[1]).toBeCloseTo(2, 5);
    expect(Number.isNaN(travelTimes[6])).toBe(true);
    expect((await readIntegers(reachable.buffer))[6]).toBe(0);

    const relaxed: ReferenceSettings = {
      ...NAVIGATION_SETTINGS,
      minimumHeadroom: 0.1,
      maximumStepHeight: 0.65,
      maximumSlopeDegrees: 65
    };
    const validCapsules = NAVIGATION_CAPSULES.map(
      (query, index): ReferenceCapsule => (index === 7 ? {...query, center: [30, 5, 2]} : query)
    );
    positions.buffer.write(new Float32Array(validCapsules.flatMap(query => query.center)), 8);
    parameters.buffer.write(getGPUSplatWalkableSurfaceParameterValues(relaxed), 8);
    await fixture.run();
    await expectRaster(
      result,
      referenceWalkableRaster(NAVIGATION_SPLATS, NAVIGATION_RASTER, relaxed)
    );
    expect((await result.readLabels()).slice(0, 8)).toEqual([0, 0, 0, 0, 0, 0xffffffff, 6, 6]);
    expect(await result.readCapsules()).toEqual({
      ...referenceCapsuleCollisions(NAVIGATION_SPLATS, validCapsules, relaxed),
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });
    expect(await result.readStatus('complete')).toBe(1);

    parameters.buffer.write(new Float32Array([0]), 8);
    await fixture.run();
    expect(await result.readOccupancy()).toEqual(Array<number>(128).fill(0));
    expect(await result.readValidity()).toEqual(Array<number>(16).fill(0));
    expect(await result.readLabels()).toEqual(Array<number>(16).fill(0xffffffff));
    expectFloats(await result.readElevation(), Array<number>(16).fill(NaN), ELEVATION_TOLERANCE);
    expectFloats(await result.readSlowness(), Array<number>(16).fill(NaN), SLOWNESS_TOLERANCE);
    expect(await result.readCapsules()).toEqual({
      collides: Array<number>(8).fill(1),
      validity: Array<number>(8).fill(0),
      invalidCount: 0,
      unresolvedCount: 8,
      complete: 0
    });
    expect(await result.readStatus('complete')).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('flags partial occupancy after a reach failure and still checks that geometry for capsules', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster: ReferenceRaster = {
      grid: {width: 4, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      minimumElevation: 0,
      layerHeight: 0.5,
      layerCount: 6
    };
    const splats: ReferenceSplat[] = [{center: [0.5, 0.5, 0.4375], scale: [3, 0.3, 0.125]}];
    const queries: ReferenceCapsule[] = [
      {center: [2.8, 0.5, 0.4375], radius: 0.1, halfLength: 0.3}
    ];
    const result = uploadOutputs(fixture, raster, queries.length);
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...raster,
        ...NAVIGATION_SETTINGS,
        maximumReachCells: 1,
        scene: uploadScene(fixture, splats),
        capsules: uploadCapsules(fixture, queries).capsules,
        output: result.output
      })
    );
    await fixture.run();
    expect((await result.readOccupancy()).slice(0, 8)).toEqual([1, 1, 0, 0, 1, 1, 0, 0]);
    expect(await result.readValidity()).toEqual([0, 0, 0, 0]);
    expect(await result.readLabels()).toEqual(Array<number>(4).fill(0xffffffff));
    expect(await result.readStatus('candidateOverflow')).toBe(1);
    expect(await result.readStatus('unresolvedCount')).toBe(0);
    expect(await result.readStatus('complete')).toBe(0);
    expect(await result.readCapsules()).toEqual({
      ...referenceCapsuleCollisions(splats, queries, NAVIGATION_SETTINGS),
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('uses empty-scene identities and withholds decisions on unsupported live geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const queries: ReferenceCapsule[] = [{center: [2, 0, 1], radius: 0.2, halfLength: 0.3}];
    const {capsules} = uploadCapsules(fixture, queries);
    const empty = uploadOutputs(fixture, NAVIGATION_RASTER, queries.length);
    const unsupported = uploadOutputs(fixture, NAVIGATION_RASTER, queries.length);
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...NAVIGATION_RASTER,
        ...NAVIGATION_SETTINGS,
        id: 'no-splats',
        scene: uploadScene(fixture, []),
        capsules,
        output: empty.output
      })
    );
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...NAVIGATION_RASTER,
        ...NAVIGATION_SETTINGS,
        id: 'unsupported-splats',
        scene: uploadScene(fixture, [
          {center: [0.5, 1.5, 1], scale: [0.5, 0.2, 0.0001]},
          {center: [NaN, 0, 0], scale: [0.2, 0.2, 0.2]}
        ]),
        capsules,
        output: unsupported.output
      })
    );
    await fixture.run();
    await expectRaster(empty, referenceWalkableRaster([], NAVIGATION_RASTER, NAVIGATION_SETTINGS));
    expect(await empty.readStatus('complete')).toBe(1);
    expect(await empty.readCapsules()).toEqual({
      collides: [0],
      validity: [1],
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });
    expect(await unsupported.readStatus('invalidCount')).toBe(1);
    expect(await unsupported.readStatus('unresolvedCount')).toBe(1);
    expect(await unsupported.readStatus('candidateOverflow')).toBe(0);
    expect(await unsupported.readStatus('complete')).toBe(0);
    expect(await unsupported.readValidity()).toEqual(Array<number>(16).fill(0));
    expect(await unsupported.readCapsules()).toEqual({
      collides: [1],
      validity: [0],
      invalidCount: 0,
      unresolvedCount: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('switches decks and sigma on replay and preserves small separations at a long capsule endpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster: ReferenceRaster = {
      grid: {width: 1, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      minimumElevation: 0,
      layerHeight: 0.5,
      layerCount: 6
    };
    const settings = {...NAVIGATION_SETTINGS, maximumFloorElevation: 3};
    const splats: ReferenceSplat[] = [
      {center: [0, 0, 0.25], scale: [0.2, 0.2, 0.125]},
      {center: [0, 0, 1.75], scale: [0.2, 0.2, 0.125]},
      {center: [20, 0, -0.0007], scale: [0.0001, 0.0001, 0.0001]},
      {center: [22, 0, 0.0007], scale: [0.0001, 0.0001, 0.0001]}
    ];
    const queries: ReferenceCapsule[] = [
      {center: [20, 0, 32768], radius: 0.0001, halfLength: 32768},
      {center: [22, 0, 32768], radius: 0.0001, halfLength: 32768}
    ];
    const result = uploadOutputs(fixture, raster, queries.length);
    const parameters = fixture.view('float32', getGPUSplatWalkableSurfaceParameterValues(settings));
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...raster,
        scene: uploadScene(fixture, splats),
        parameters: parameters.view,
        capsules: uploadCapsules(fixture, queries).capsules,
        output: result.output
      })
    );
    await fixture.run();
    await expectRaster(result, referenceWalkableRaster(splats, raster, settings));
    expectFloats(await result.readElevation(), [0.375], ELEVATION_TOLERANCE);
    expect(await result.readCapsules()).toEqual({
      ...referenceCapsuleCollisions(splats, queries, settings),
      collides: [0, 1],
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });

    const upper = {...settings, sigmaLevel: 2, minimumFloorElevation: 1};
    parameters.buffer.write(getGPUSplatWalkableSurfaceParameterValues(upper));
    await fixture.run();
    await expectRaster(result, referenceWalkableRaster(splats, raster, upper));
    expect(await result.readOccupancy()).toEqual([1, 1, 0, 1, 1, 0]);
    expectFloats(await result.readElevation(), [2], ELEVATION_TOLERANCE);

    const blocked = {...upper, minimumHeadroom: 1.1};
    parameters.buffer.write(getGPUSplatWalkableSurfaceParameterValues(blocked));
    await fixture.run();
    await expectRaster(result, referenceWalkableRaster(splats, raster, blocked));
    expect(await result.readValidity()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('retains small splats during horizontal localization and replays a changed lattice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster: ReferenceRaster = {
      grid: {width: 2, height: 1, affine: [1024, 0, -1024, 0, 1, 0], pixelInterpretation: 'point'},
      minimumElevation: 0,
      layerHeight: 0.25,
      layerCount: 4
    };
    const splats: ReferenceSplat[] = [
      {
        center: [6 / 65536, 0, 0.125],
        scale: [7 / 65536, 7 / 65536, 7 / 65536]
      }
    ];
    const queries: ReferenceCapsule[] = [{center: [0, 0, 0.125], radius: 0.125, halfLength: 0}];
    const settings = {...NAVIGATION_SETTINGS, minimumHeadroom: 0.5, maximumSlopeDegrees: 65};
    const pack = (grid: ReferenceRaster['grid'], minimumElevation = raster.minimumElevation) =>
      getGPUSplatWalkableSurfaceLatticeParameterValues(
        grid,
        minimumElevation,
        raster.layerHeight,
        raster.layerCount
      );
    const lattice = fixture.view('float32', pack(raster.grid), 8);
    const result = uploadOutputs(fixture, raster, queries.length);
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...raster,
        ...settings,
        scene: uploadScene(fixture, splats),
        capsules: uploadCapsules(fixture, queries).capsules,
        latticeParameters: lattice.view,
        output: result.output
      })
    );
    await fixture.run();
    // The x=0 column is inside by 1/65536 m. Rounding center - origin before FMA
    // alone would put it outside by the same amount.
    expect(await result.readOccupancy()).toEqual([0, 1, 0, 0, 0, 0, 0, 0]);
    expect(await result.readValidity()).toEqual([0, 1]);
    expect(await result.readStatus('complete')).toBe(1);

    const translated: ReferenceRaster['grid'] = {
      ...raster.grid,
      affine: [1024, 0, -1023.5, 0, 1, 0]
    };
    lattice.buffer.write(pack(translated), 8);
    await fixture.run();
    expect(await result.readOccupancy()).toEqual(Array<number>(8).fill(0));
    expect(await result.readValidity()).toEqual([0, 0]);
    expect(await result.readStatus('complete')).toBe(1);

    lattice.buffer.write(pack(raster.grid, -0.25), 8);
    await fixture.run();
    expect(await result.readOccupancy()).toEqual([0, 0, 0, 1, 0, 0, 0, 0]);
    expect(await result.readStatus('complete')).toBe(1);

    // Zero column spacing is an invalid replacement, even when the original grid is valid.
    lattice.buffer.write(new Float32Array([0]), 8 + 2 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expect(await result.readOccupancy()).toEqual(Array<number>(8).fill(0));
    expect(await result.readValidity()).toEqual([0, 0]);
    expect(await result.readStatus('candidateOverflow')).toBe(0);
    expect(await result.readStatus('complete')).toBe(0);
    expect(await result.readCapsules()).toEqual({
      collides: [1],
      validity: [1],
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('excludes a wide splat tangent to the upper grid boundary before checking reach', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster: ReferenceRaster = {
      grid: {width: 4, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      minimumElevation: 0,
      layerHeight: 1,
      layerCount: 4
    };
    const floor: ReferenceSplat = {center: [0, 0, 0.25], scale: [0.125, 0.125, 0.125]};
    const above: ReferenceSplat = {center: [0, 0, 5], scale: [4, 0.5, 1]};
    const mask = fixture.view('uint32', Uint32Array.of(1, 0));
    const result = uploadOutputs(fixture, raster);
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...raster,
        ...NAVIGATION_SETTINGS,
        maximumReachCells: 1,
        scene: {...uploadScene(fixture, [floor, above]), mask: mask.view},
        output: result.output
      })
    );
    const expected = referenceWalkableRaster([floor], raster, NAVIGATION_SETTINGS);
    expect(expected.validity).toEqual([1, 0, 0, 0]);
    for (const includeAbove of [0, 1]) {
      mask.buffer.write(Uint32Array.of(1, includeAbove));
      await fixture.run();
      await expectRaster(result, expected);
      expect(await result.readStatus('candidateOverflow')).toBe(0);
      expect(await result.readStatus('unresolvedCount')).toBe(0);
      expect(await result.readStatus('complete')).toBe(1);
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects a sub-quantum excess step and reports partial labels at a one-round budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster: ReferenceRaster = {
      grid: {width: 2, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      minimumElevation: 0,
      layerHeight: 1,
      layerCount: 3
    };
    const splats: ReferenceSplat[] = [
      {center: [0, 0, -0.125 + 2 ** -20], scale: [0.125, 0.125, 0.125]},
      {center: [1, 0, 0.125 + 2 ** -19], scale: [0.125, 0.125, 0.125]}
    ];
    const result = uploadOutputs(fixture, raster);
    const parameters = fixture.view(
      'float32',
      getGPUSplatWalkableSurfaceParameterValues(NAVIGATION_SETTINGS)
    );
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...raster,
        maximumIterations: 1,
        parameters: parameters.view,
        scene: uploadScene(fixture, splats),
        output: result.output
      })
    );
    await fixture.run();
    expect((await result.readOccupancy()).slice(0, 2)).toEqual([1, 1]);
    expect(await result.readValidity()).toEqual([0, 0]);
    expect(await result.readLabels()).toEqual([0xffffffff, 0xffffffff]);

    // At the exact step limit the cells connect. The sole solver round hooks the
    // second cell to the first and records a change, so it cannot certify convergence.
    const settings = {...NAVIGATION_SETTINGS, maximumStepHeight: 0.25 + 2 ** -20};
    parameters.buffer.write(getGPUSplatWalkableSurfaceParameterValues(settings));
    await fixture.run();
    expect(await result.readValidity()).toEqual([1, 1]);
    expect(await result.readLabels()).toEqual([0, 0]);
    expect(await result.readStatus('iterationCount')).toBe(1);
    expect(await result.readStatus('iterationLimitReached')).toBe(1);
    expect(await result.readStatus('converged')).toBe(0);
    expect(await result.readStatus('complete')).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('publishes hit, uncertain and clear decisions around the capsule contact threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = uploadOutputs(fixture, NAVIGATION_RASTER, CONTACT_BAND_CAPSULES.length);
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...NAVIGATION_RASTER,
        ...NAVIGATION_SETTINGS,
        scene: uploadScene(fixture, CONTACT_BAND_SPLATS),
        capsules: uploadCapsules(fixture, CONTACT_BAND_CAPSULES).capsules,
        output: result.output
      })
    );
    await fixture.run();
    expect(await result.readCapsules()).toEqual({
      collides: [1, 1, 0],
      validity: [1, 0, 1],
      invalidCount: 0,
      unresolvedCount: 1,
      complete: 0
    });
    expect(await result.readStatus('complete')).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('refuses a live positive subnormal opacity threshold on every adapter', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = uploadOutputs(fixture, NAVIGATION_RASTER, 1);
    const splats: ReferenceSplat[] = [
      {
        center: [0.5, 1.5, 0.4],
        scale: [0.125, 0.125, 0.125],
        opacity: 0
      }
    ];
    const capsules: ReferenceCapsule[] = [{center: [0.5, 1.5, 0.4], radius: 0.125, halfLength: 0}];
    const parameters = fixture.view(
      'float32',
      getGPUSplatWalkableSurfaceParameterValues({
        ...NAVIGATION_SETTINGS,
        minimumOpacity: 0
      }),
      8
    );
    fixture.graph.add(
      new GPUSplatWalkableSurface({
        ...NAVIGATION_RASTER,
        parameters: parameters.view,
        scene: uploadScene(fixture, splats),
        capsules: uploadCapsules(fixture, capsules).capsules,
        output: result.output
      })
    );
    await fixture.run();
    expect((await result.readOccupancy())[0]).toBe(1);
    expect(await result.readCapsules()).toEqual({
      collides: [1],
      validity: [1],
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });

    parameters.buffer.write(Uint32Array.of(1), 8 + Uint32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expect(await result.readOccupancy()).toEqual(Array<number>(128).fill(0));
    expect(await result.readStatus('complete')).toBe(0);
    expect(await result.readCapsules()).toEqual({
      collides: [1],
      validity: [0],
      invalidCount: 0,
      unresolvedCount: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});
