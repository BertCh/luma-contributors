// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatRayGrid,
  GPUSplatSolarExposure,
  getGPUSplatRayGridParameterValues,
  getGPUSplatSolarExposureParameterValues,
  getSplatSunDirections,
  GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS,
  GPU_SPLAT_SOLAR_EXPOSURE_STATUS,
  type GPUSplatRayGridPort,
  type GPUSplatRayGridSettings,
  type GPUSplatSolarExposureProps,
  type GPUSplatSolarExposureSettings
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addRaycast,
  expectRaycastNumber,
  uploadRaycastGrid,
  uploadRaycastScene
} from './gpu-splat-raycast-test-utils';
import {castSplatRayOnCPU} from './reference/splat-ray-reference';
import type {SplatReferenceScene} from './reference/splat-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

const GRID_SETTINGS = {origin: [-4, -4, -4] as const, cellSize: 1};
const GRID_DIMENSIONS = [8, 8, 8] as const;
const UP = [0, 0, 1] as const;
// Bounds float32 ray response and accumulation error for the small fixtures below.
const EXPOSURE_TOLERANCE = 2e-5;

function makeSolarFixture(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scene: SplatReferenceScene,
  directions: readonly number[] | Float32Array,
  options: {
    targets?: readonly number[];
    normals?: readonly number[];
    incidence?: GPUSplatSolarExposureProps['incidence'];
    settings?: GPUSplatSolarExposureSettings;
    maximumRayCells?: number;
    omitGridInvalidCount?: boolean;
    grid?: {port: GPUSplatRayGridPort; deviceScene?: GPUSplatSolarExposureProps['scene']};
    gridSettings?: GPUSplatRayGridSettings;
    gridDimensions?: readonly [number, number, number];
    stageSettings?: boolean;
  } = {}
) {
  const {incidence, settings, maximumRayCells} = options;
  const grid =
    options.grid ??
    uploadRaycastGrid(
      fixture,
      scene,
      options.gridSettings ?? GRID_SETTINGS,
      options.gridDimensions ?? GRID_DIMENSIONS
    );
  const targets = fixture.view('float32x3', Float32Array.from(options.targets ?? [0, 0, 0]));
  const packedDirections = fixture.view(
    'float32',
    directions.length ? Float32Array.from(directions) : new Float32Array(4)
  );
  const directionCount = directions.length / 4;
  const sunDirections = fixture.graph.createDataView(packedDirections.view.buffer, {
    format: 'float32x4',
    length: directionCount
  });
  const parameters = fixture.view('float32', getGPUSplatSolarExposureParameterValues(settings));
  const count = targets.view.length;
  const floats = () => fixture.view('float32', new Float32Array(count).fill(-99));
  const words = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(0xffffffff));
  const exposures = floats();
  const unobstructedExposures = floats();
  const sunlitWeights = floats();
  const validity = words(count);
  const targetStatus = words(count);
  const candidateOverflow = words(1);
  const invalidCount = words(1);
  fixture.graph.add(
    new GPUSplatSolarExposure({
      id: `solar-${targets.view.buffer.id}`,
      scene: options.grid?.deviceScene ?? uploadRaycastScene(fixture, scene),
      rayGrid: options.omitGridInvalidCount
        ? {...grid.port, status: {...grid.port.status, invalidCount: undefined}}
        : grid.port,
      targets: targets.view,
      normals: options.normals
        ? fixture.view('float32x3', Float32Array.from(options.normals)).view
        : undefined,
      sunDirections,
      directionCount,
      ...settings,
      parameters: options.stageSettings ? undefined : parameters.view,
      incidence,
      maximumRayCells,
      output: {
        exposures: exposures.view,
        unobstructedExposures: unobstructedExposures.view,
        sunlitWeights: sunlitWeights.view,
        validity: validity.view,
        targetStatus: targetStatus.view,
        status: {candidateOverflow: candidateOverflow.view, invalidCount: invalidCount.view}
      }
    })
  );
  return {
    packedDirections,
    parameters,
    targets,
    async read() {
      return {
        exposures: await readFloats(exposures.buffer),
        unobstructed: await readFloats(unobstructedExposures.buffer),
        sunlit: await readFloats(sunlitWeights.buffer),
        validity: await readIntegers(validity.buffer),
        targetStatus: await readIntegers(targetStatus.buffer),
        candidateOverflow: await readIntegers(candidateOverflow.buffer),
        invalidCount: await readIntegers(invalidCount.buffer)
      };
    }
  };
}

function makeProducedGrid(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scene: SplatReferenceScene,
  settings: GPUSplatRayGridSettings,
  dimensions: readonly [number, number, number] = [1, 1, 1]
) {
  const deviceScene = uploadRaycastScene(fixture, scene);
  const parameters = fixture.view('float32', getGPUSplatRayGridParameterValues(settings));
  const offsets = fixture.view(
    'uint32',
    new Uint32Array(dimensions.reduce((a, b) => a * b, 1) + 1)
  );
  const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff));
  const complete = scalar();
  const grid = new GPUSplatRayGrid({
    id: `solar-grid-${parameters.view.buffer.id}`,
    scene: deviceScene,
    dimensions,
    parameters: parameters.view,
    output: {
      cellOffsets: offsets.view,
      sceneRows: fixture.view('uint32', new Uint32Array(64)).view,
      status: {
        count: scalar().view,
        requiredCount: scalar().view,
        overflow: scalar().view,
        candidateOverflow: scalar().view,
        invalidCount: scalar().view,
        complete: complete.view
      }
    }
  });
  fixture.graph.add(grid);
  return {port: grid.port, deviceScene, offsets, complete};
}

function makeScene(rows: readonly {centre: number[]; scale: number[]; opacity: number}[]) {
  return packSplatTestScene({
    positions: rows.flatMap(row => row.centre),
    scales: rows.flatMap(row => row.scale),
    rotations: rows.flatMap(() => [1, 0, 0, 0]),
    opacities: rows.map(row => row.opacity)
  });
}

function checkExposure(actual: number, expected: number, label: string) {
  expectRaycastNumber(actual, expected, EXPOSURE_TOLERANCE, label);
}

function checkZeroExposures(values: readonly number[], count: number, label: string) {
  // The sums specify numeric zero. Metal can produce either sign for an empty sum.
  // Normalize signed zero for exact comparison, preserving nonzero values and NaN.
  expect(
    values.map(value => (value === 0 ? 0 : value)),
    label
  ).toEqual(Array<number>(count).fill(0));
}

it('accumulates eight open-sky hours and applies surface incidence only to exposure', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const inclined = [Math.sqrt(3) / 2, 0, 0.5];
    const first = makeSolarFixture(
      fixture,
      makeScene([]),
      [...UP, 2, ...inclined, 6, 0, 0, -1, 100, ...UP, 0],
      {incidence: 'none'}
    );
    // A horizontal unit normal has cosine sin(30°) = 1/2. Wrong: use cos(elevation),
    // or apply the cosine to the separately reported hours of direct sun.
    const surface = makeSolarFixture(fixture, makeScene([]), [...inclined, 6], {
      normals: [0, 0, 2],
      incidence: 'surface'
    });
    await fixture.run();
    const open = await first.read();
    checkExposure(open.exposures[0], 8, 'two daylight samples and no below-horizon contribution');
    checkExposure(open.unobstructed[0], 8, 'unobstructed hours');
    checkExposure(open.sunlit[0], 8, 'all positive daylight hours are sunlit');
    expect(open.validity, JSON.stringify(open)).toEqual([1]);
    expect(open.targetStatus, JSON.stringify(open)).toEqual([0]);
    expect(open.candidateOverflow, JSON.stringify(open)).toEqual([0]);
    expect(open.invalidCount, JSON.stringify(open)).toEqual([0]);
    const tilted = await surface.read();
    checkExposure(tilted.exposures[0], 3, 'exposure on a horizontal surface at 30 degrees');
    checkExposure(tilted.unobstructed[0], 3, 'unobstructed exposure uses the same cosine');
    checkExposure(tilted.sunlit[0], 6, 'sunlit hours are independent of incidence');
  } finally {
    fixture.destroy();
  }
});

it('preserves the float32 exposure of a clear tilted target surface', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([]);
    const grid = makeProducedGrid(fixture, scene, {origin: [-1, -1, -1], cellSize: 2});
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {
      grid,
      normals: [2, 0, 7],
      incidence: 'surface'
    });
    await fixture.run();
    // 8a7fbbd7f scales [2, 0, 7] to [0.5, 0, 1.75] before inverse square root.
    // The quaternion fast path rounded this clear-sky exposure one float32 ULP higher.
    expect(await solar.read()).toMatchObject({
      exposures: [0.9615238904953003],
      validity: [1],
      targetStatus: [0],
      candidateOverflow: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('gives near-zero beam availability below a layered opaque ceiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Four sheets are needed since each opacity is capped at 0.99. A vertical ray through
    // the centres has T=(1−0.99)^4, rather than the complement of only the nearest sheet.
    const scene = makeScene(
      [1, 1.5, 2, 2.5].map(height => ({
        centre: [0, 0, height],
        scale: [2, 2, 0.03],
        opacity: 1
      }))
    );
    const solar = makeSolarFixture(fixture, scene, [...UP, 8]);
    await fixture.run();
    const result = await solar.read();
    expectRaycastNumber(result.exposures[0], 8e-8, 2e-10, 'four capped opaque responses');
    checkExposure(result.unobstructed[0], 8, 'unobstructed hours beneath the ceiling');
    checkZeroExposures(result.sunlit, 1, 'T = 1e-8 falls below the default 0.5 threshold');
    expect(result.validity, JSON.stringify(result)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes a south-wall hit from east and north rays and agrees with the float64 ray oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const diagonal = Math.SQRT1_2;
    const directions = [
      [0, -diagonal, diagonal],
      [diagonal, 0, diagonal],
      [0, diagonal, diagonal]
    ] as const;
    const scene = makeScene([{centre: [0, -1, 1], scale: [1, 0.025, 1], opacity: 1}]);
    const weights = [3, 2, 4];
    // Only the south ray reaches the thin wall at y=-1, z=1. The east ray is parallel
    // and too far away, and the north ray points away. A hemisphere-wide shadow is wrong.
    const solar = makeSolarFixture(
      fixture,
      scene,
      directions.flatMap((direction, row) => [...direction, weights[row]]),
      {settings: {startOffset: 0.125, maximumDistance: 5}}
    );
    const isolated = directions.map(direction =>
      makeSolarFixture(fixture, scene, [...direction, 1], {
        settings: {startOffset: 0.125, maximumDistance: 5}
      })
    );
    await fixture.run();
    const result = await solar.read();
    checkExposure(result.exposures[0], 6.03, 'south wall transmits 1% of the three south hours');
    checkExposure(result.sunlit[0], 6, 'east and north hours are sunlit');
    checkExposure(result.unobstructed[0], 9, 'all three weights without the wall');
    for (const [row, direction] of directions.entries()) {
      const origin = direction.map(component => component * 0.125) as [number, number, number];
      const expected = castSplatRayOnCPU(scene, {origin, direction, tMax: 5}).segmentTransmittance;
      const pair = await isolated[row].read();
      checkExposure(pair.exposures[0], expected, `pair ${row} direction ${direction}`);
      expect(pair.targetStatus, JSON.stringify(pair)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('attenuates canopy sunlight and rewrites weights, outputs and loss on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([{centre: [0, 0, 1], scale: [0.2, 0.2, 0.2], opacity: 0.4}]);
    const grid = uploadRaycastGrid(fixture, scene, GRID_SETTINGS, GRID_DIMENSIONS);
    const solar = makeSolarFixture(fixture, scene, [...UP, 5], {
      grid,
      targets: [0, 0, 0, NaN, 0, 0, 9, 9, 9]
    });
    await fixture.run();
    const first = await solar.read();
    checkExposure(first.exposures[0], 3, 'canopy T=1−0.4, not binary occlusion');
    checkExposure(first.sunlit[0], 5, 'T=0.6 clears the 0.5 threshold');
    expect(first.validity, JSON.stringify(first)).toEqual([1, 0, 0]);
    expect(first.targetStatus, JSON.stringify(first)).toEqual([
      0,
      GPU_SPLAT_SOLAR_EXPOSURE_STATUS.INVALID_TARGET,
      GPU_SPLAT_SOLAR_EXPOSURE_STATUS.OUTSIDE_GRID
    ]);
    expect(first.invalidCount, 'a target error is separate from the scene count').toEqual([0]);
    expect(first.exposures.slice(1).every(Number.isNaN), 'missing target exposures').toBe(true);

    solar.parameters.buffer.write(getGPUSplatSolarExposureParameterValues({sunlitThreshold: 0.7}));
    grid.complete.buffer.write(Uint32Array.of(0));
    await fixture.run();
    const shaded = await solar.read();
    checkExposure(shaded.exposures[0], 3, 'threshold changes classification only');
    checkZeroExposures([shaded.sunlit[0]], 1, 'T=0.6 falls below the 0.7 threshold');
    expect(shaded.candidateOverflow, JSON.stringify(shaded)).toEqual([1]);
    expect(shaded.targetStatus[0], JSON.stringify(shaded)).toBe(
      GPU_SPLAT_SOLAR_EXPOSURE_STATUS.TRUNCATED
    );
    expect(shaded.validity[0], JSON.stringify(shaded)).toBe(0);

    grid.complete.buffer.write(Uint32Array.of(1));
    solar.targets.buffer.write(Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 0));
    solar.packedDirections.buffer.write(Float32Array.of(0, 0, -1, 10));
    await fixture.run();
    const night = await solar.read();
    checkZeroExposures(night.exposures, 3, 'no daylight exposure after replay');
    checkZeroExposures(night.unobstructed, 3, 'no unobstructed daylight exposure after replay');
    checkZeroExposures(night.sunlit, 3, 'no sunlit weight after replay');
    expect(night.targetStatus, JSON.stringify(night)).toEqual([0, 0, 0]);
    expect(night.validity, JSON.stringify(night)).toEqual([1, 1, 1]);
    expect(night.candidateOverflow, JSON.stringify(night)).toEqual([0]);
    expect(night.invalidCount, JSON.stringify(night)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('propagates each grid loss word on replay with a daylight schedule, an empty schedule and zero targets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([{centre: [0, 0, 1], scale: [0.2, 0.2, 0.2], opacity: 0.25}]);
    const uploadedGrid = uploadRaycastGrid(fixture, scene, GRID_SETTINGS, GRID_DIMENSIONS);
    const unresolvedCount = fixture.view('uint32', Uint32Array.of(0));
    const gridInvalidCount = fixture.view('uint32', Uint32Array.of(0));
    const grid = {
      ...uploadedGrid,
      port: {
        ...uploadedGrid.port,
        status: {
          ...uploadedGrid.port.status,
          unresolvedCount: unresolvedCount.view,
          invalidCount: gridInvalidCount.view
        }
      }
    };
    const daylight = makeSolarFixture(fixture, scene, [...UP, 1], {grid});
    const nighttime = makeSolarFixture(fixture, scene, [], {grid});
    const noTargets = makeSolarFixture(fixture, scene, [...UP, 1], {grid, targets: []});

    async function checkReplay(label: string, loss: 0 | 1, invalidCount: number) {
      await fixture.run();
      const expectedTarget = {
        candidateOverflow: [loss],
        targetStatus: [loss ? GPU_SPLAT_SOLAR_EXPOSURE_STATUS.TRUNCATED : 0],
        validity: [1 - loss],
        invalidCount: [invalidCount]
      };
      const day = await daylight.read();
      expect(day, label).toMatchObject({
        ...expectedTarget,
        exposures: [0.75],
        unobstructed: [1],
        sunlit: [1]
      });
      const night = await nighttime.read();
      expect(night, label).toMatchObject(expectedTarget);
      checkZeroExposures(night.exposures, 1, label);
      checkZeroExposures(night.unobstructed, 1, label);
      checkZeroExposures(night.sunlit, 1, label);
      expect(await noTargets.read(), label).toMatchObject({
        candidateOverflow: [loss],
        invalidCount: [invalidCount]
      });
    }

    await checkReplay('complete grid', 0, 0);
    for (const [name, flag, cleanValue, lossValue] of [
      ['overflow', grid.overflow, 0, 1],
      ['candidateOverflow', grid.candidateOverflow, 0, 1],
      ['unresolvedCount', unresolvedCount, 0, 2],
      ['complete', grid.complete, 1, 0]
    ] as const) {
      flag.buffer.write(Uint32Array.of(lossValue));
      await checkReplay(name, 1, 0);
      flag.buffer.write(Uint32Array.of(cleanValue));
      await checkReplay(`cleared ${name}`, 0, 0);
    }
    gridInvalidCount.buffer.write(Uint32Array.of(1));
    await checkReplay('invalidCount is diagnostic only', 0, 1);
  } finally {
    fixture.destroy();
  }
});

it('reports a local traversal limit and counts unmasked invalid scene rows without grid diagnostics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [0, 0, 2, 0, 0, 1, 0, 0, 1],
      scales: [0.1, 0.1, 0.1, 0.1, 0, 0.1, 0.1, 0, 0.1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.8, 1, 1],
      mask: [1, 1, 0]
    });
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {
      maximumRayCells: 1,
      omitGridInvalidCount: true
    });
    await fixture.run();
    const truncated = await solar.read();
    expect(truncated.candidateOverflow, JSON.stringify(truncated)).toEqual([1]);
    expect(truncated.targetStatus, JSON.stringify(truncated)).toEqual([
      GPU_SPLAT_SOLAR_EXPOSURE_STATUS.TRUNCATED
    ]);
    expect(truncated.validity, JSON.stringify(truncated)).toEqual([0]);
    expect(truncated.invalidCount, 'the masked zero-scale row must stay excluded').toEqual([1]);

    solar.parameters.buffer.write(getGPUSplatSolarExposureParameterValues({maximumDistance: 0.25}));
    await fixture.run();
    const complete = await solar.read();
    expect(complete.candidateOverflow, JSON.stringify(complete)).toEqual([0]);
    expect(complete.targetStatus, JSON.stringify(complete)).toEqual([0]);
    expect(complete.validity, JSON.stringify(complete)).toEqual([1]);
    expect(complete.invalidCount, 'scene invalid count must be replaced each run').toEqual([1]);
    checkExposure(complete.exposures[0], 1, 'short segment stays within the first cell');
  } finally {
    fixture.destroy();
  }
});

it('keeps the grazing ray on its original line when skipping 5 mm of a target surface', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const target = [2048, 0, 0] as const;
    const direction = [0.7074600458145142, 0, 0.7067533135414124] as const;
    const scene = packSplatTestScene({
      positions: target,
      scales: [0.001, 1, 1],
      rotations: [Math.cos(Math.PI / 8), 0, Math.sin(Math.PI / 8), 0],
      opacities: [0.8]
    });
    const startOffset = 0.005;
    const maximumDistance = 1;
    const solar = makeSolarFixture(fixture, scene, [...direction, 1], {
      settings: {startOffset, maximumDistance},
      targets: target,
      gridSettings: {origin: [2046, -2, -2], cellSize: 4},
      gridDimensions: [1, 1, 1]
    });
    // With the target and centre coincident, the closest point is t*=0 for any covariance.
    // Rounding a translated origin independently per axis can instead produce a forward hit.
    const expected = castSplatRayOnCPU(scene, {
      origin: target,
      direction,
      tMin: startOffset,
      tMax: startOffset + maximumDistance
    });
    expect(expected.segmentTransmittance).toBe(1);
    await fixture.run();
    const result = await solar.read();
    expect(result.exposures, JSON.stringify(result)).toEqual([1]);
    expect(result.sunlit, JSON.stringify(result)).toEqual([1]);
    expect(result.validity, JSON.stringify(result)).toEqual([1]);
    expect(result.targetStatus, JSON.stringify(result)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('consumes a zero-row host nighttime schedule and still validates targets and the grid on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const schedule = getSplatSunDirections({
      latitudeDegrees: 0,
      longitudeDegrees: 0,
      start: Date.UTC(2024, 2, 20, 0),
      end: Date.UTC(2024, 2, 20, 1),
      stepMinutes: 5
    });
    expect(schedule).toHaveLength(0);
    const scene = makeScene([]);
    const grid = uploadRaycastGrid(fixture, scene, GRID_SETTINGS, GRID_DIMENSIONS);
    const solar = makeSolarFixture(fixture, scene, schedule, {grid});
    await fixture.run();
    const night = await solar.read();
    checkZeroExposures(night.exposures, 1, 'empty sum for a valid nighttime target');
    checkZeroExposures(night.unobstructed, 1, 'empty unobstructed sum for a nighttime target');
    checkZeroExposures(night.sunlit, 1, 'empty sunlit sum for a nighttime target');
    expect(night.validity, JSON.stringify(night)).toEqual([1]);
    expect(night.targetStatus, JSON.stringify(night)).toEqual([0]);
    expect(night.candidateOverflow, JSON.stringify(night)).toEqual([0]);
    expect(night.invalidCount, JSON.stringify(night)).toEqual([0]);

    grid.complete.buffer.write(Uint32Array.of(0));
    // Both operands fit float32 separately, but their sum does not.
    solar.parameters.buffer.write(Float32Array.of(3e38, 3e38, 1 / 255, 0.5));
    await fixture.run();
    const invalid = await solar.read();
    expect(invalid.targetStatus, JSON.stringify(invalid)).toEqual([
      GPU_SPLAT_SOLAR_EXPOSURE_STATUS.TRUNCATED | GPU_SPLAT_SOLAR_EXPOSURE_STATUS.INVALID_TARGET
    ]);
    expect(invalid.validity, JSON.stringify(invalid)).toEqual([0]);
    expect(invalid.candidateOverflow, JSON.stringify(invalid)).toEqual([1]);
    expect(invalid.invalidCount, JSON.stringify(invalid)).toEqual([0]);
    expect(Number.isNaN(invalid.exposures[0]), 'invalid nighttime settings must publish NaN').toBe(
      true
    );
  } finally {
    fixture.destroy();
  }
});

it('integrates a full polar summer day with shade and a full polar night', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const start = Date.UTC(2024, 5, 20);
    const summer = getSplatSunDirections({
      latitudeDegrees: 90,
      longitudeDegrees: 0,
      start,
      end: start + 24 * 3600000,
      stepMinutes: 30
    });
    const winter = getSplatSunDirections({
      latitudeDegrees: -90,
      longitudeDegrees: 0,
      start,
      end: start + 24 * 3600000,
      stepMinutes: 30
    });
    expect(summer.length / 4).toBe(48);
    expect(winter).toHaveLength(0);
    const scene = makeScene([{centre: [0.5, 0.5, 1.5], scale: [1, 1, 1], opacity: 1}]);
    const grid = makeProducedGrid(
      fixture,
      scene,
      {origin: [-2, -2, -1], cellSize: 2, supportSigma: 1},
      [6, 2, 2]
    );
    const options = {
      grid,
      targets: [0.5, 0.5, 0.5, 6.5, 0.5, 0.5],
      incidence: 'none' as const,
      settings: {maximumDistance: 2}
    };
    const day = makeSolarFixture(fixture, scene, summer, options);
    const night = makeSolarFixture(fixture, scene, winter, options);
    await fixture.run();

    // The blocker is a unit sphere one metre above the first target. The ray peaks at
    // distance up, with squared Gaussian distance 1 - up². The second target is open.
    let shadedHours = 0;
    for (let word = 0; word < summer.length; word += 4) {
      const up = summer[word + 2] / Math.hypot(summer[word], summer[word + 1], summer[word + 2]);
      const transmittance = 1 - Math.exp(-0.5 * (1 - up ** 2));
      expect(transmittance).toBeLessThan(0.5);
      shadedHours += summer[word + 3] * transmittance;
    }
    const daylight = await day.read();
    checkExposure(daylight.exposures[0], shadedHours, 'shaded exposure hours');
    checkExposure(daylight.exposures[1], 24, 'open exposure hours');
    expect(daylight.unobstructed).toEqual([24, 24]);
    checkZeroExposures(daylight.sunlit.slice(0, 1), 1, 'shaded direct sun hours');
    expect(daylight.sunlit[1]).toBe(24);
    const darkness = await night.read();
    checkZeroExposures(darkness.exposures, 2, 'polar night exposure hours');
    checkZeroExposures(darkness.unobstructed, 2, 'polar night unobstructed hours');
    checkZeroExposures(darkness.sunlit, 2, 'polar night direct sun hours');
    for (const result of [daylight, darkness]) {
      expect(result.validity).toEqual([1, 1]);
      expect(result.targetStatus).toEqual([0, 0]);
      expect(result.candidateOverflow).toEqual([0]);
      expect(result.invalidCount).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves the combined attenuation of eight individually sub-ULP responses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const opacity = 2 ** -26;
    const scene = makeScene(
      Array.from({length: 8}, () => ({
        centre: [0, 0, 1],
        scale: [0.1, 0.1, 0.1],
        opacity
      }))
    );
    const sunlitThreshold = 1 - 2 ** -24;
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {
      settings: {minimumAlpha: 0, sunlitThreshold}
    });
    const expected = Math.fround((1 - opacity) ** 8);
    expect(expected).toBe(1 - 2 ** -23);
    expect(Math.fround(1 - opacity)).toBe(1); // A product of individually rounded complements loses every hit.
    await fixture.run();
    const result = await solar.read();
    expect(result.exposures, JSON.stringify(result)).toEqual([expected]);
    expect(result.unobstructed, JSON.stringify(result)).toEqual([1]);
    checkZeroExposures(
      result.sunlit,
      1,
      `T = ${expected} falls below threshold ${sunlitThreshold}`
    );
    expect(result.validity, JSON.stringify(result)).toEqual([1]);
    expect(result.targetStatus, JSON.stringify(result)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the grid-relative upper face for target validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cellSize = Math.fround(0.2);
    const roundedFace = Math.fround(1000 + cellSize);
    const preceding = roundedFace - 2 ** -14; // One float32 ULP at this magnitude.
    expect(roundedFace - 1000).toBeGreaterThan(cellSize);
    expect(preceding - 1000).toBeLessThan(cellSize);
    const solar = makeSolarFixture(fixture, makeScene([]), [...UP, 1], {
      targets: [roundedFace, 0.1, 0.1, preceding, 0.1, 0.1],
      gridSettings: {origin: [1000, 0, 0], cellSize},
      gridDimensions: [1, 1, 1]
    });
    await fixture.run();
    const result = await solar.read();
    expect(result.targetStatus, JSON.stringify(result)).toEqual([
      GPU_SPLAT_SOLAR_EXPOSURE_STATUS.OUTSIDE_GRID,
      0
    ]);
    expect(result.validity, JSON.stringify(result)).toEqual([0, 1]);
    expect(
      Number.isNaN(result.exposures[0]),
      `target x = ${roundedFace} is outside the actual face`
    ).toBe(true);
    expect(result.exposures[1], `target x = ${preceding} is inside the face`).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('rejects the exact excluded upper face of a real ray grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([
      {centre: [0.5, 1.125, 0.5], scale: [0.125, 0.125, 0.125], opacity: 1}
    ]);
    const grid = makeProducedGrid(fixture, scene, {
      origin: [0, 0, 0],
      cellSize: 1,
      supportSigma: 1
    });
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {
      grid,
      targets: [0.5, 1, 0.25, 0.5, 1 - 2 ** -24, 0.25, 0.5, 0, 0.25]
    });
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 0]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
    expect(await solar.read()).toMatchObject({
      exposures: [NaN, 1, 1],
      unobstructed: [NaN, 1, 1],
      sunlit: [NaN, 1, 1],
      targetStatus: [GPU_SPLAT_SOLAR_EXPOSURE_STATUS.OUTSIDE_GRID, 0, 0],
      validity: [0, 1, 1],
      candidateOverflow: [0],
      invalidCount: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {opacity: 0.2, threshold: 0.48000001907348633},
  {opacity: 0.1, threshold: 0.5400000214576721}
])('decides the sunlit threshold before rounding transmission with opacity $opacity', async ({
  opacity,
  threshold
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([
      {centre: [0, 0, 1], scale: [0.125, 0.125, 0.125], opacity: 0.4},
      {centre: [0, 0, 2], scale: [0.125, 0.125, 0.125], opacity}
    ]);
    const grid = makeProducedGrid(fixture, scene, {origin: [-1, -1, 0], cellSize: 4});
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {
      grid,
      settings: {maximumDistance: 3, sunlitThreshold: threshold}
    });
    const raycast = addRaycast(fixture, grid.deviceScene, grid.port, [
      {origin: [0, 0, 0], direction: UP, tMax: 3}
    ]);
    const exact = (1 - Math.fround(0.4)) * (1 - Math.fround(opacity));
    const rounded = Math.fround(exact);
    expect(exact).toBeLessThan(threshold);
    // The second case ties the published word and must still fail on the negative residual.
    if (opacity === 0.1) expect(rounded).toBe(threshold);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 2]);
    expect((await raycast.read()).transmission).toEqual([rounded]);
    const shaded = await solar.read();
    expect(shaded).toMatchObject({
      exposures: [rounded],
      unobstructed: [1],
      validity: [1],
      targetStatus: [0],
      candidateOverflow: [0]
    });
    checkZeroExposures(shaded.sunlit, 1, 'precise transmission is below the threshold');

    solar.parameters.buffer.write(
      getGPUSplatSolarExposureParameterValues({maximumDistance: 3, sunlitThreshold: 0.25})
    );
    await fixture.run();
    expect(await solar.read()).toMatchObject({exposures: [rounded], sunlit: [1], validity: [1]});
  } finally {
    fixture.destroy();
  }
});

it('rejects collapsed and overflowing live intervals and recovers to the staged result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([{centre: [0, 0, 0.5], scale: [0.125, 0.125, 0.125], opacity: 0.25}]);
    const grid = makeProducedGrid(fixture, scene, {origin: [-1, -1, 0], cellSize: 2});
    const recovery = {startOffset: 1, maximumDistance: 2 ** -23};
    const live = makeSolarFixture(fixture, scene, [...UP, 1], {grid});
    const staged = makeSolarFixture(fixture, scene, [...UP, 1], {
      grid,
      settings: recovery,
      stageSettings: true
    });
    await fixture.run();
    expect(await live.read()).toMatchObject({exposures: [0.75], validity: [1]});
    const maximumFloat32 = Math.fround(3.4028234663852886e38);
    for (const [startOffset, maximumDistance] of [
      [1, 2 ** -25],
      [maximumFloat32, maximumFloat32]
    ]) {
      live.parameters.buffer.write(Float32Array.of(startOffset, maximumDistance, 1 / 255, 0.5));
      await fixture.run();
      expect(await live.read(), `start ${startOffset}, length ${maximumDistance}`).toMatchObject({
        exposures: [NaN],
        unobstructed: [NaN],
        sunlit: [NaN],
        validity: [0],
        targetStatus: [GPU_SPLAT_SOLAR_EXPOSURE_STATUS.INVALID_TARGET],
        candidateOverflow: [0],
        invalidCount: [0]
      });
    }
    live.parameters.buffer.write(getGPUSplatSolarExposureParameterValues(recovery));
    await fixture.run();
    const expected = {
      exposures: [1],
      unobstructed: [1],
      sunlit: [1],
      validity: [1],
      targetStatus: [0],
      candidateOverflow: [0],
      invalidCount: [0]
    };
    expect(await live.read()).toEqual(expected);
    expect(await staged.read()).toEqual(expected);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], thinAxis: 2, direction: UP},
  // Keep the nearly eastward ray above the horizon so Solar traces it.
  {rotation: [1, 7, 5, 5], thinAxis: 0, direction: [1, 0, 2 ** -48]}
] as const)('samples a thin rotated splat with the shared axes for $rotation', async ({
  rotation,
  thinAxis,
  direction
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thin = 2 ** -20;
    const scene = packSplatTestScene({
      positions: thinAxis === 2 ? [thin, 0, 1] : [1, 0, thin],
      scales: thinAxis === 2 ? [1, 1, thin] : [thin, 1, 1],
      rotations: rotation,
      opacities: [0.75]
    });
    const grid = makeProducedGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 8});
    const startOffset = 1 - 2 ** -22;
    const maximumDistance = 2 ** -21;
    const solar = makeSolarFixture(fixture, scene, [...direction, 1], {
      grid,
      settings: {startOffset, maximumDistance}
    });
    const expected = castSplatRayOnCPU(scene, {
      origin: [0, 0, 0],
      direction,
      tMin: startOffset,
      tMax: startOffset + maximumDistance
    });
    expect(expected.allResponses).toHaveLength(1);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1]);
    const result = await solar.read();
    expectRaycastNumber(
      result.exposures[0],
      expected.segmentTransmittance,
      2e-7,
      'thin-axis transmission'
    );
    expect(result).toMatchObject({validity: [1], targetStatus: [0], candidateOverflow: [0]});
  } finally {
    fixture.destroy();
  }
});

it('sums a full 8192-direction batch without losing minutes to rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const count = GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS;
    const weight = Math.fround(0.1);
    const schedule = Array.from({length: count}, () => [...UP, weight]).flat();
    // A power of two times the uploaded weight shifts only the exponent and is exact in float32.
    const expected = count * weight;
    expect(Math.fround(expected)).toBe(expected);
    const solar = makeSolarFixture(fixture, makeScene([]), schedule);
    await fixture.run();
    const result = await solar.read();
    expect(result.exposures, JSON.stringify(result)).toEqual([expected]);
    expect(result.unobstructed, JSON.stringify(result)).toEqual([expected]);
    expect(result.sunlit, JSON.stringify(result)).toEqual([expected]);
    expect(result.validity, JSON.stringify(result)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('evaluates the off-centre Gaussian and includes a ray exactly at the sunlit threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [0, 1, 1],
      scales: [1, 0.25, 1],
      rotations: [Math.SQRT1_2, 0, 0, Math.SQRT1_2],
      opacities: [0.5]
    });
    const origins = [
      [0, 0, 0],
      [0, 1, 0]
    ] as const;
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {targets: origins.flat()});
    // Rotation puts the one-sigma axis along y. The first ray is exactly one sigma away;
    // constant opacity within the support would give 0.5 for both targets.
    const expected = [1 - 0.5 * Math.exp(-0.5), 0.5];
    await fixture.run();
    const result = await solar.read();
    for (const [index, origin] of origins.entries()) {
      const reference = castSplatRayOnCPU(scene, {
        origin,
        direction: UP,
        tMax: 4
      }).segmentTransmittance;
      checkExposure(
        result.exposures[index],
        expected[index],
        `analytic Gaussian at target ${index}`
      );
      checkExposure(result.exposures[index], reference, `float64 ray reference at target ${index}`);
    }
    expect(result.sunlit, JSON.stringify(result)).toEqual([1, 1]);
    expect(result.validity, JSON.stringify(result)).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('certifies exposure within the supplied grid when an occluder lies farther along the same segment', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeScene([{centre: [0, 0, 2], scale: [0.1, 0.1, 0.1], opacity: 0.8}]);
    const settings = {maximumDistance: 3};
    const solar = makeSolarFixture(fixture, scene, [...UP, 1], {
      settings,
      gridSettings: {origin: [-1, -1, -1], cellSize: 2},
      gridDimensions: [1, 1, 1]
    });
    const fullSegment = castSplatRayOnCPU(scene, {origin: [0, 0, 0], direction: UP, tMax: 3});
    checkExposure(
      fullSegment.segmentTransmittance,
      0.2,
      'unclipped ray through the out-of-grid occluder'
    );
    await fixture.run();
    const result = await solar.read();
    expect(result.exposures, JSON.stringify(result)).toEqual([1]);
    expect(result.validity, JSON.stringify(result)).toEqual([1]);
    expect(result.targetStatus, JSON.stringify(result)).toEqual([0]);
    expect(result.candidateOverflow, JSON.stringify(result)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
