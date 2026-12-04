// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import type {UrbanSunStep} from '@luma-contributors/analysis/gpu-terrain';
import {runUrbanSunJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/urban-sun-journey/urban-sun-journey.compute';
import {
  URBAN_SUN_GRID,
  URBAN_SUN_STEPS
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/urban-sun-journey/urban-sun-data';
import {createUrbanSunPlan} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/urban-sun-journey/urban-sun-plan';
import {
  materializeUrbanSunRoofs,
  materializeUrbanSunStreets
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/urban-sun-journey/urban-sun-summaries';
import {grassFixture, integrateGrassBeam} from './urban-sun-journey-grass-reference';
import {
  ANALYTICAL_BEAM_RECEIVERS,
  computeUrbanSunReference,
  FLAT_FIELD_ENERGY,
  getUrbanSunReferenceCell
} from './urban-sun-journey-reference';

it('packs distinct weights for repeated azimuths and counts only daylight', () => {
  const plan = createUrbanSunPlan();
  expect(plan).toEqual({
    daylightHours: 2.75,
    diffuseIrradiance: 80,
    stepCount: 5,
    sunTable: Float32Array.of(
      90,
      30,
      0.5,
      1000,
      90,
      60,
      1.25,
      1000,
      270,
      60,
      0.75,
      1000,
      270,
      30,
      0.25,
      1000,
      270,
      -30,
      0.5,
      0
    )
  });
  expect(createUrbanSunPlan([URBAN_SUN_STEPS[4]]).daylightHours).toBe(0);
});

it('rejects schedules outside the bounded scene contract', () => {
  const step = URBAN_SUN_STEPS[0];
  const id = 'urban-sun-journey';
  expect(() => createUrbanSunPlan([])).toThrow(`${id} steps.length must be an integer in [1, 96]`);
  expect(() => createUrbanSunPlan(Array.from({length: 97}, () => step))).toThrow(
    `${id} steps.length must be an integer in [1, 96]`
  );
  expect(() => createUrbanSunPlan([step], -1)).toThrow(
    `${id} diffuseIrradiance must be a finite number in [0, 2000]`
  );
  for (const azimuthDegrees of [89, -45, 360, NaN, null as unknown as number]) {
    expect(() => createUrbanSunPlan([{...step, azimuthDegrees}])).toThrow(
      `${id} steps[0].azimuthDegrees must be a finite numeric multiple of 45 in [0, 360)`
    );
  }
  expect(() => createUrbanSunPlan([{...step, altitudeDegrees: 91}])).toThrow(
    `${id} steps[0].altitudeDegrees must be a finite number in [-90, 90]`
  );
  expect(() => createUrbanSunPlan([{...step, durationHours: 25}])).toThrow(
    `${id} steps[0].durationHours must be a finite number in [${2 ** -126}, 24]`
  );
  expect(() => createUrbanSunPlan([{...step, durationHours: Number.MIN_VALUE}])).toThrow(
    `${id} steps[0].durationHours must be a finite number in [${2 ** -126}, 24]`
  );
  expect(() => createUrbanSunPlan([{...step, directNormalIrradiance: Infinity}])).toThrow(
    `${id} steps[0].directNormalIrradiance must be a finite number in [0, 2000]`
  );
});

it('reports non-array schedules and malformed rows by their prop paths', () => {
  for (const steps of [null, {length: 1}]) {
    expect(() => createUrbanSunPlan(steps as unknown as UrbanSunStep[])).toThrow(
      'urban-sun-journey steps must be an array of solar intervals'
    );
  }
  for (const steps of [new Array<UrbanSunStep>(1), [null], [0], [[]]]) {
    expect(() => createUrbanSunPlan(steps as unknown as UrbanSunStep[])).toThrow(
      'urban-sun-journey steps[0] must be a solar interval object'
    );
  }
});

it('rejects nonzero altitudes that WGSL can flush to zero', () => {
  for (const altitudeDegrees of [2 ** -140, -(2 ** -140), Number.MIN_VALUE]) {
    expect(() => createUrbanSunPlan([{...URBAN_SUN_STEPS[0], altitudeDegrees}])).toThrow(
      'urban-sun-journey steps[0].altitudeDegrees must be zero or normal in float32'
    );
  }
  expect(createUrbanSunPlan([{...URBAN_SUN_STEPS[0], altitudeDegrees: 0}]).daylightHours).toBe(0);
  expect(
    createUrbanSunPlan([{...URBAN_SUN_STEPS[0], altitudeDegrees: 2 ** -126}]).daylightHours
  ).toBe(0.5);
});

it('rejects an unknown fixture or malformed schedule before using the device', async () => {
  const device = {} as Parameters<typeof runUrbanSunJourney>[0];
  const fixture = 'unknown' as 'block';
  await expect(runUrbanSunJourney(device, {fixture})).rejects.toThrow(
    'urban-sun-journey fixture must be block or flat'
  );
  await expect(runUrbanSunJourney(device, {steps: new Array<UrbanSunStep>(1)})).rejects.toThrow(
    'urban-sun-journey steps[0] must be a solar interval object'
  );
});

it('checks the ray oracle against flat energy and the 36 m hall shadow', () => {
  const flat = computeUrbanSunReference(true);
  expect(flat.receivers[0]).toMatchObject({
    firstSunVisibility: 1,
    skyViewFactor: 1,
    irradianceSkyViewFactor: 1,
    sunHours: 2.75,
    shadowHours: 0
  });
  expect(flat.receivers[0].insolation).toBeCloseTo(FLAT_FIELD_ENERGY, 10);
  const {elevation, receivers} = computeUrbanSunReference();
  // First sun is 30° high. The closest high roof center is 60 m and 70 m away.
  expect(receivers[getUrbanSunReferenceCell(4, 6)].firstSunVisibility).toBe(0);
  expect(receivers[getUrbanSunReferenceCell(3, 6)].firstSunVisibility).toBe(1);
  // At 60°, the same roof blocks 20 m and clears 30 m.
  expect(receivers[getUrbanSunReferenceCell(8, 6)].shadowHours).toBe(1.75);
  expect(receivers[getUrbanSunReferenceCell(7, 6)].shadowHours).toBe(0.5);
  expect(elevation[getUrbanSunReferenceCell(11, 5)]).toBe(36);
  expect(elevation[getUrbanSunReferenceCell(13, 8)]).toBe(18);
  const shaded = receivers[getUrbanSunReferenceCell(9, 6)];
  expect(shaded.irradianceSkyViewFactor).toBeGreaterThan(shaded.skyViewFactor);
});

it('matches the closed-form beam energy at the selected cells', () => {
  const {receivers} = computeUrbanSunReference(false, 0);
  for (const {column, row, energy} of ANALYTICAL_BEAM_RECEIVERS) {
    expect(receivers[getUrbanSunReferenceCell(column, row)].insolation).toBeCloseTo(energy, 10);
  }
});

it('requires the r.sun fixture to match the scene grid, sun and beam settings', () => {
  expect(grassFixture.schemaVersion).toBe(1);
  const {width, height, affine} = URBAN_SUN_GRID;
  expect(grassFixture.settings).toMatchObject({
    grid: {width, height, affine, crs: 'EPSG:3857'},
    day: 81,
    latitudeDegrees: 0,
    longitudeDegrees: 0,
    declinationRadians: 0,
    slopeDegrees: 0,
    linkeTurbidity: 0,
    diffuseCoefficient: 0,
    albedo: 0,
    distanceStep: 1,
    terrainShadows: true
  });
  const intervals = grassFixture.settings.daylightIntervals;
  expect(intervals.map(interval => interval.solarTime)).toEqual([8, 10, 14, 16]);
  expect(intervals.map(({solarTime: _solarTime, ...step}) => step)).toEqual(
    URBAN_SUN_STEPS.filter(step => step.altitudeDegrees > 0)
  );
});

const grassMeasurements = grassFixture.measurements;
it.skipIf(!grassMeasurements)('matches actual r.sun beam witnesses against the closed form', () => {
  expect(grassMeasurements?.grassVersion).toMatch(/^\d+\.\d+/);
  expect(grassFixture.settings.solarConstant).toBeGreaterThan(0);
  expect(grassMeasurements?.witnesses.map(({column, row}) => ({column, row}))).toEqual(
    ANALYTICAL_BEAM_RECEIVERS.map(({column, row}) => ({column, row}))
  );
  for (const [index, witness] of (grassMeasurements?.witnesses ?? []).entries()) {
    expect(witness.beamIrradiance).toHaveLength(grassFixture.settings.daylightIntervals.length);
    expect(
      Math.abs(integrateGrassBeam(witness) - ANALYTICAL_BEAM_RECEIVERS[index].energy)
    ).toBeLessThan(0.002);
  }
});

it('weights a diagonal street across both axes and publishes missing support', () => {
  const validity = new Uint32Array(216);
  const shadowHours = new Float32Array(216).fill(NaN);
  const insolation = new Float32Array(216).fill(NaN);
  const skyViewFactor = new Float32Array(216).fill(NaN);
  const west = getUrbanSunReferenceCell(15, 4);
  const east = getUrbanSunReferenceCell(16, 4);
  validity[west] = validity[east] = 1;
  shadowHours[west] = 0.5;
  shadowHours[east] = 1.5;
  insolation[west] = 100;
  insolation[east] = 200;
  skyViewFactor[west] = 0.25;
  skyViewFactor[east] = 0.75;
  const streets = materializeUrbanSunStreets({shadowHours, insolation, skyViewFactor, validity});
  const roofs = materializeUrbanSunRoofs(
    Float32Array.of(12, 36),
    Uint32Array.of(0, 0),
    Float32Array.of(NaN, NaN),
    Float32Array.of(NaN, NaN),
    Float32Array.of(NaN, NaN)
  );
  const lane = streets[2];
  // The 10 m north-south band at y in [70, 80] has 3.5 m to the west of x=160
  // and 6.5 m to the east, expressed in north-south projection of the street.
  expect(lane.id).toBe('east-lane');
  expect(lane.lengthMeters).toBeCloseTo(Math.sqrt(4325), 10);
  expect(lane.validLengthMeters).toBeCloseTo((Math.sqrt(4325) * 10) / 65, 10);
  expect(lane.shadowHours).toBeCloseTo(1.15, 10);
  expect(lane.insolation).toBeCloseTo(165, 10);
  expect(lane.skyViewFactor).toBeCloseTo(0.575, 10);
  expect(roofs[0]).toMatchObject({
    validity: 0,
    validAreaMetersSquared: 0,
    shadowHours: NaN,
    energyWattHours: 0
  });
});
