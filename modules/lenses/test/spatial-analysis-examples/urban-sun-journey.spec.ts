// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {runUrbanSunJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/urban-sun-journey/urban-sun-journey.compute';
import {
  addUrbanSunJourneyRecipe,
  type UrbanSunJourneyGraphProps
} from '@luma-contributors/analysis/gpu-terrain';
import {
  addGraphCopy,
  createGraphBufferImporter,
  submitGraph
} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {readPackedBuffer} from '../../../analysis/src/analysis-core/kernels/packed-readback';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {grassFixture, integrateGrassBeam} from './urban-sun-journey-grass-reference';
import {
  ANALYTICAL_BEAM_RECEIVERS,
  computeUrbanSunReference,
  FLAT_FIELD_ENERGY,
  getUrbanSunReferenceCell
} from './urban-sun-journey-reference';

// Absolute tolerances allow the float32 horizon angle, trigonometry and energy accumulation.
const SKY_TOLERANCE = 2e-6;
const ENERGY_TOLERANCE = 0.002; // Wh/m²

function expectNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThan(tolerance);
}

it('integrates flat-field energy with unequal intervals and with night excluded', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {daylightHours, raster, roofs, streets} = await runUrbanSunJourney(device, {
    fixture: 'flat'
  });
  expect(daylightHours).toBe(2.75);
  expect(raster.elevation).toEqual(new Float32Array(216));
  expect(raster.validity).toEqual(new Uint32Array(216).fill(1));
  expect(raster.firstSunVisibility).toEqual(new Float32Array(216).fill(1));
  expect(raster.sunHours).toEqual(new Float32Array(216).fill(2.75));
  expect(raster.shadowHours).toEqual(new Float32Array(216));
  expect(raster.skyViewFactor).toEqual(new Float32Array(216).fill(1));
  expect(raster.irradianceSkyViewFactor).toEqual(new Float32Array(216).fill(1));
  for (const insolation of raster.insolation)
    expectNear(insolation, FLAT_FIELD_ENERGY, ENERGY_TOLERANCE);
  expect(roofs[0]).toMatchObject({
    id: 'workshop',
    heightMeters: 0,
    validity: 1,
    validAreaMetersSquared: 600
  });
  expect(roofs[1]).toMatchObject({
    id: 'hall',
    heightMeters: 0,
    validity: 1,
    validAreaMetersSquared: 1500
  });
  expectNear(roofs[0].energyWattHours, 600 * FLAT_FIELD_ENERGY, 600 * ENERGY_TOLERANCE);
  expectNear(streets[0].energyWattHoursPerMeter, 36 * FLAT_FIELD_ENERGY, 36 * ENERGY_TOLERANCE);
});

it('matches the block DSM, analytical cast and independent discrete-ray exposure at every cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {raster, roofs, streets, status} = await runUrbanSunJourney(device);
  const reference = computeUrbanSunReference();
  expect(status).toEqual({
    approximation: 1,
    stages: [{stage: 'urban-surface', status: {complete: 1, candidateOverflow: 0}}]
  });
  expect(raster.elevation).toEqual(reference.elevation);
  expect(raster.validity).toEqual(new Uint32Array(216).fill(1));
  for (const [cell, expected] of reference.receivers.entries()) {
    expect(raster.firstSunVisibility[cell]).toBe(expected.firstSunVisibility);
    expect(raster.shadowHours[cell]).toBe(expected.shadowHours);
    expect(raster.sunHours[cell]).toBe(expected.sunHours);
    expectNear(raster.skyViewFactor[cell], expected.skyViewFactor, SKY_TOLERANCE);
    expectNear(
      raster.irradianceSkyViewFactor[cell],
      expected.irradianceSkyViewFactor,
      SKY_TOLERANCE
    );
    expectNear(raster.insolation[cell], expected.insolation, ENERGY_TOLERANCE);
  }
  expect(raster.firstSunVisibility[getUrbanSunReferenceCell(4, 6)]).toBe(0);
  expect(raster.firstSunVisibility[getUrbanSunReferenceCell(3, 6)]).toBe(1);
  // The workshop's eastern two columns lose the first half-hour on both rows.
  expect(roofs[0].shadowSquareMeterHours).toBe(200);
  expect(roofs[1].shadowSquareMeterHours).toBe(0);
  expect(roofs.map(roof => roof.heightMeters)).toEqual([12, 36]);
  expect(roofs[1].insolation).toBeGreaterThan(roofs[0].insolation);
  // Hall Walk: 7+10 m shadowed for 0.5 h, 10+9 m shadowed for 1.75 h.
  expect(streets[0]).toMatchObject({id: 'hall-walk', validity: 1, lengthMeters: 36});
  expectNear(streets[0].validLengthMeters, 36, 1e-10);
  expectNear(streets[0].shadowMeterHours, 41.75, 1e-10);
  expectNear(streets[0].shadowHours, 41.75 / 36, 1e-10);
  expectNear(
    streets[0].energyWattHoursPerMeter,
    [7, 10, 10, 9].reduce(
      (sum, length, offset) =>
        sum + length * reference.receivers[getUrbanSunReferenceCell(6 + offset, 6)].insolation,
      0
    ),
    36 * ENERGY_TOLERANCE
  );
});

it('matches the closed-form beam-only irradiation at the witness cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {raster} = await runUrbanSunJourney(device, {diffuseIrradiance: 0});
  for (const {column, row, energy} of ANALYTICAL_BEAM_RECEIVERS) {
    expectNear(raster.insolation[getUrbanSunReferenceCell(column, row)], energy, ENERGY_TOLERANCE);
  }
});

const grassMeasurements = grassFixture.measurements;
it.skipIf(!grassMeasurements)(
  'compares beam-only irradiation to recorded GRASS r.sun output',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    expect(grassMeasurements?.witnesses).toHaveLength(ANALYTICAL_BEAM_RECEIVERS.length);
    const {raster} = await runUrbanSunJourney(device, {diffuseIrradiance: 0});
    for (const witness of grassMeasurements?.witnesses ?? []) {
      const {column, row} = witness;
      expectNear(
        raster.insolation[getUrbanSunReferenceCell(column, row)],
        integrateGrassBeam(witness),
        ENERGY_TOLERANCE
      );
    }
  }
);

it('retains short shaded intervals after 1024 visible hours', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const visible = {
    azimuthDegrees: 270,
    altitudeDegrees: 30,
    durationHours: 16,
    directNormalIrradiance: 1000
  };
  const shaded = {...visible, azimuthDegrees: 90, durationHours: 2 ** -15};
  const {daylightHours, raster} = await runUrbanSunJourney(device, {
    steps: [...Array.from({length: 64}, () => visible), ...Array.from({length: 32}, () => shaded)],
    diffuseIrradiance: 0
  });
  const cell = getUrbanSunReferenceCell(9, 6);
  expect(raster.validity[cell]).toBe(1);
  expect(daylightHours).toBe(1024 + 2 ** -10);
  expect(raster.sunHours[cell]).toBe(1024);
  expect(raster.shadowHours[cell]).toBe(2 ** -10);
});

it('honours north-up cast direction and caller-supplied DNI', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {raster} = await runUrbanSunJourney(device, {
    steps: [
      {azimuthDegrees: 0, altitudeDegrees: 30, durationHours: 1, directNormalIrradiance: 600},
      {azimuthDegrees: 180, altitudeDegrees: 30, durationHours: 0.5, directNormalIrradiance: 400}
    ],
    diffuseIrradiance: 0
  });
  // The hall is one row north of this cell and the southern ray is open.
  const cell = getUrbanSunReferenceCell(11, 8);
  expect(raster.validity[cell]).toBe(1);
  expect(raster.firstSunVisibility[cell]).toBe(0);
  expect(raster.shadowHours[cell]).toBe(1);
  expect(raster.sunHours[cell]).toBe(0.5);
  expectNear(raster.insolation[cell], 100, ENERGY_TOLERANCE);
});

it('adds a resident surface to a borrowed graph, publishes to a downstream copy and honours status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new SpatialAnalysisResources(device, 'urban-sun-resident');
  try {
    const graph = new GPUCommandGraph<undefined>(device);
    const borrow = createGraphBufferImporter(graph);
    const width = 3;
    const terrain = resources.createBuffer('terrain', Float32Array.of(0, 36, 0));
    const complete = resources.createBuffer('complete', Uint32Array.of(1));
    const overflow = resources.createBuffer('overflow', Uint32Array.of(0));
    const completeView = borrow(complete, 'uint32');
    const overflowView = borrow(overflow, 'uint32');
    const allocate = <Format extends 'float32' | 'uint32'>(name: string, format: Format) =>
      borrow(resources.createBuffer(name, width * 4), format);
    const validity = resources.createBuffer('validity', width * 4);
    const output = {
      firstSunVisibility: allocate('first-sun-visibility', 'float32'),
      skyViewFactor: allocate('sky-view-factor', 'float32'),
      irradianceSkyViewFactor: allocate('irradiance-sky-view-factor', 'float32'),
      sunHours: allocate('sun-hours', 'float32'),
      shadowHours: allocate('shadow-hours', 'float32'),
      insolation: allocate('insolation', 'float32'),
      validity: borrow(validity, 'uint32')
    };
    const props: UrbanSunJourneyGraphProps = {
      surface: {
        grid: {width, height: 1, affine: [10, 0, 0, 0, -10, 10], pixelInterpretation: 'area'},
        band: {
          id: 'resident-terrain',
          format: 'float32',
          storage: {kind: 'buffer', values: borrow(terrain, 'float32')}
        },
        status: {complete: completeView, candidateOverflow: overflowView}
      },
      steps: [
        {azimuthDegrees: 90, altitudeDegrees: 30, durationHours: 0.75, directNormalIrradiance: 1000}
      ],
      diffuseIrradiance: 0,
      output
    };
    expect(() =>
      addUrbanSunJourneyRecipe(graph, {
        ...props,
        surface: {
          ...props.surface,
          grid: {...props.surface.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}
        }
      })
    ).toThrow('coordinateReferenceSystem must identify planar linear coordinates');
    const journey = addUrbanSunJourneyRecipe(graph, props);
    expect(journey.outputs.shadowHours).toBe(output.shadowHours);
    expect(journey.status.stages[0].status.complete).toBe(completeView);
    expect(journey.status.stages[0].status.candidateOverflow).toBe(overflowView);
    const sink = resources.createBuffer('downstream-shadow', width * 4);
    addGraphCopy(graph, journey.outputs.shadowHours, borrow(sink, 'float32'), {
      id: 'consume-shadow'
    });
    const compiled = resources.track(await graph.compileAsync());
    submitGraph(device, compiled);
    expect(await readPackedBuffer(sink, 0, 'float32', width)).toEqual(Float32Array.of(0.75, 0, 0));
    expect(await readPackedBuffer(validity, 0, 'uint32', width)).toEqual(Uint32Array.of(1, 1, 1));

    for (const [completeValue, overflowValue] of [
      [0, 0],
      [1, 1],
      [1, 0]
    ]) {
      complete.write(Uint32Array.of(completeValue));
      overflow.write(Uint32Array.of(overflowValue));
      const valid = completeValue === 1 && overflowValue === 0;
      submitGraph(device, compiled);
      expect(await readPackedBuffer(sink, 0, 'float32', width)).toEqual(
        valid ? Float32Array.of(0.75, 0, 0) : Float32Array.of(NaN, NaN, NaN)
      );
      expect(await readPackedBuffer(validity, 0, 'uint32', width)).toEqual(
        new Uint32Array(width).fill(Number(valid))
      );
    }
  } finally {
    resources.destroy();
  }
});
