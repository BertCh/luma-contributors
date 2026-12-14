// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  createRectangularPlateModalModel,
  MATERIALS,
  type ModalModel
} from '../../src/modal-analysis/index';
import {
  createHarpSoundboardModel,
  createViolinBodyModel,
  ModalBodyCoupling
} from '../../src/physical-synthesis/modal-body';
import {ModalResonatorBank} from '../../src/physical-synthesis/modal-resonator-bank';
import {
  createTimpani,
  createTubularBell
} from '../../src/physical-synthesis/percussion-instruments';
import {createSoundboardModel} from '../../src/physical-synthesis/piano-string';
import {expectRelative} from '../modal-analysis/modal-test-helpers';

const SAMPLE_RATE = 48000;

function measureRinging(
  model: ModalModel,
  contactModel: 'half-sine' | 'dynamic',
  modeIndex: number
): {pressure: number; displacement: number} {
  const bank = new ModalResonatorBank(model, {sampleRate: SAMPLE_RATE, contactModel});
  bank.excite({kind: 'strike', time: 0, position: 0, vertexIndex: modeIndex, velocity: 0.5});
  const sample = new Float32Array(1);
  const amplitudes = new Float32Array(model.modeCount);
  let pressure = 0;
  let displacement = 0;
  // Ignore the contact transient and cover several free cycles of the lowest mode.
  for (let frame = 0; frame < SAMPLE_RATE / 4; frame++) {
    sample[0] = 0;
    bank.renderBlock(sample, 0, 1);
    if (frame > SAMPLE_RATE / 50) {
      bank.getModalAmplitudes(amplitudes);
      pressure = Math.max(pressure, Math.abs(sample[0]));
      displacement = Math.max(displacement, Math.abs(amplitudes[modeIndex]));
    }
  }
  expect(displacement).toBeGreaterThan(0);
  return {pressure, displacement};
}

const PLATE_LENGTH = 0.4;
const PLATE_WIDTH = 0.3;
const PLATE_THICKNESS = 0.0004;
const PLATE_MODAL_SCALE =
  2 / Math.sqrt(MATERIALS.steel.density * PLATE_THICKNESS * PLATE_LENGTH * PLATE_WIDTH);
const PLATE_VOLUME = (4 * PLATE_MODAL_SCALE * PLATE_LENGTH * PLATE_WIDTH) / Math.PI ** 2;

function createTestPlate(modeCount: number): ModalModel {
  const model = createRectangularPlateModalModel({
    lengthX: PLATE_LENGTH,
    lengthY: PLATE_WIDTH,
    thickness: PLATE_THICKNESS,
    material: MATERIALS.steel,
    modeCount,
    damping: {kind: 'loss-factor', lossFactor: 0},
    includeRadiationDamping: false
  });
  // Use independent modal forces to isolate each acoustic partial. Keep the complete model's
  // frequencies and radiation weights and only replace the shapes at the two force ports.
  return {
    ...model,
    vertexCount: modeCount,
    vertexPositions: Float32Array.of(0, 0, 0, PLATE_LENGTH, 0, 0).slice(0, 3 * modeCount),
    modeShapes: modeCount === 1 ? Float32Array.of(1) : Float32Array.of(1, 0, 0, 1)
  };
}

test.each([
  'half-sine',
  'dynamic'
] as const)('%s bank renders a single plate mode as pressure per modal velocity', contactModel => {
  const model = createTestPlate(1);
  const {pressure, displacement} = measureRinging(model, contactModel, 0);
  const angularFrequency = 2 * Math.PI * model.frequencies[0];
  const analyticWeight = (1.204 * angularFrequency * PLATE_VOLUME) / (4 * Math.PI);
  const measuredWeight = pressure / (angularFrequency * displacement);
  console.log(contactModel, 'bank pressure per modal velocity', measuredWeight, analyticWeight);
  // A free sinusoid has velocity amplitude ω|q|max. The 1% limits exclude a
  // displacement readout and the old pressure gain with an extra angular frequency.
  expectRelative(measuredWeight, model.radiationWeights[0], 0.01);
  expectRelative(measuredWeight, analyticWeight, 0.01);
});

test.each([
  'half-sine',
  'dynamic'
] as const)('%s bank preserves pressure amplitude well below Nyquist', contactModel => {
  const frequency = 6353;
  const weight = 0.23;
  const model = {
    ...createTestPlate(1),
    frequencies: Float64Array.of(frequency),
    radiationWeights: Float64Array.of(weight)
  };
  const {pressure, displacement} = measureRinging(model, contactModel, 0);
  // Exact free sinusoid derivative. The raw backward difference attenuates this
  // partial by 2.86%, beyond the 1% limit even with no pressure-unit error.
  const expected = weight * 2 * Math.PI * frequency;
  console.log(
    contactModel,
    '6353 Hz pressure-to-displacement ratio',
    pressure / displacement,
    expected
  );
  expectRelative(pressure / displacement, expected, 0.01);
});

test.each([
  'half-sine',
  'dynamic'
] as const)('%s bank gives the right compact dipole-to-monopole pressure level', contactModel => {
  const model = createTestPlate(2);
  const first = measureRinging(model, contactModel, 0);
  const second = measureRinging(model, contactModel, 1);
  const firstAngularFrequency = 2 * Math.PI * model.frequencies[0];
  const secondAngularFrequency = 2 * Math.PI * model.frequencies[1];
  // For the (2,1) shape, analytic integration of (x − a/2)·sin(2πx/a)·sin(πy/b)
  // gives −a²b/π². The spherical mean square of the direction cosine is 1/3.
  const dipole = (PLATE_MODAL_SCALE * PLATE_LENGTH ** 2 * PLATE_WIDTH) / Math.PI ** 2;
  const effectiveVolume = (secondAngularFrequency * dipole) / (343 * Math.sqrt(3));
  const expectedRatio =
    (secondAngularFrequency / firstAngularFrequency) ** 2 *
    (effectiveVolume / PLATE_VOLUME) *
    (second.displacement / first.displacement);
  const level = 20 * Math.log10(second.pressure / first.pressure);
  const expectedLevel = 20 * Math.log10(expectedRatio);
  console.log(contactModel, 'dipole-to-monopole level in dB', level, expectedLevel);
  // 0.5 dB excludes the extra ω, which raises the dipole by 6.36 dB.
  expect(
    Math.abs(level - expectedLevel),
    `${level} dB compared to ${expectedLevel} dB`
  ).toBeLessThan(0.5);
});

function integrateTubularBell(model: ModalModel): Float64Array {
  const segments = model.vertexCount - 1;
  const length = model.vertexPositions[3 * (model.vertexCount - 1)];
  // Roots of cos(β)cosh(β)=1 for a uniform free-free beam.
  const roots = [4.730040744862704, 7.853204624095838, 10.99560783800167, 14.13716549125746];
  return Float64Array.from(model.frequencies, (frequency, modeIndex) => {
    const root = roots[modeIndex];
    const coefficient = (Math.cosh(root) - Math.cos(root)) / (Math.sinh(root) - Math.sin(root));
    let squared = 0;
    const pointCount = segments * 64;
    for (const direction of [0.35, 0.65]) {
      const endPhase = (2 * Math.PI * frequency * length * direction) / 343;
      let real = 0;
      let imaginary = 0;
      for (let pointIndex = 0; pointIndex < pointCount; pointIndex++) {
        const position = (pointIndex + 0.5) / pointCount;
        const shape =
          (model.modeShapes[modeIndex] / 2) *
          (Math.cosh(root * position) +
            Math.cos(root * position) -
            coefficient * (Math.sinh(root * position) + Math.sin(root * position)));
        real += shape * Math.cos(endPhase * position);
        imaginary += shape * Math.sin(endPhase * position);
      }
      squared += real ** 2 + imaginary ** 2;
    }
    return Math.sqrt(squared) / pointCount;
  });
}

function integrateTimpani(
  model: ModalModel,
  radialSegments: number,
  angularSegments: number
): Float64Array {
  const radius = model.vertexPositions[3 * (1 + (radialSegments - 1) * angularSegments)];
  return Float64Array.from(model.frequencies, (frequency, modeIndex) => {
    const phase = (2 * Math.PI * frequency * radius) / (343 * Math.sqrt(2));
    let real = 0;
    let imaginary = 0;
    // Simpson radial quadrature and periodic azimuth quadrature of the sampled
    // head. The common area factor cancels in the ratio to the first mode.
    for (let ring = 1; ring <= radialSegments; ring++) {
      const radialFraction = ring / radialSegments;
      const radialWeight = radialFraction * (ring === radialSegments ? 1 : ring % 2 === 0 ? 2 : 4);
      for (let angleIndex = 0; angleIndex < angularSegments; angleIndex++) {
        const vertex = 1 + (ring - 1) * angularSegments + angleIndex;
        const shape = model.modeShapes[vertex * model.modeCount + modeIndex];
        const angle = (2 * Math.PI * angleIndex) / angularSegments;
        const argument = phase * radialFraction * Math.cos(angle);
        real += radialWeight * shape * Math.cos(argument);
        imaginary += radialWeight * shape * Math.sin(argument);
      }
    }
    return Math.hypot(real, imaginary);
  });
}

function compareRelativeWeights(
  frequencies: Float64Array,
  weights: Float64Array,
  integrals: Float64Array,
  tolerance: number
): void {
  const actual = Array.from(weights, weight => weight / weights[0]);
  const expected = Array.from(
    integrals,
    (integral, modeIndex) => (frequencies[modeIndex] * integral) / (frequencies[0] * integrals[0])
  );
  console.log('relative velocity gains', actual, 'independent pressure prediction', expected);
  for (let modeIndex = 1; modeIndex < weights.length; modeIndex++) {
    if (expected[modeIndex] === 0) {
      // Even sine orders cancel. Allow rounding in the Float32 sampled plate integrals.
      expect(Math.abs(actual[modeIndex])).toBeLessThan(1e-6);
    } else {
      expectRelative(actual[modeIndex], expected[modeIndex], tolerance);
    }
  }
  expect(weights[0]).toBe(1);
}

test.each([
  'tubular bell',
  'timpani'
] as const)('%s directional pressure approximation agrees with direct quadrature', instrument => {
  const {model} =
    instrument === 'tubular bell'
      ? createTubularBell(60, {modeCount: 4, radiationModel: 'line-volume'})
      : createTimpani(48, {modeCount: 4});
  const integrals =
    instrument === 'timpani' ? integrateTimpani(model, 24, 48) : integrateTubularBell(model);
  // Numerical regression for the models' chosen directions. The direct quadratures
  // are independent of the closed-form projections.
  // Both limits exclude the factor fₙ/f₁ missing from the volume-velocity readout.
  compareRelativeWeights(
    model.frequencies,
    model.radiationWeights,
    integrals,
    instrument === 'timpani' ? 0.00005 : 0.000006
  );
  expect(model).toHaveProperty('radiationWeightUnits', 'relative-pascal-per-modal-velocity');
});

test.each([
  'violin',
  'harp',
  'piano'
] as const)('%s body pressure weights agree with the analytic rectangular sine integrals', instrument => {
  const length = 1.2;
  const width = 0.8;
  const options = {lengthX: length, lengthY: width, modeCount: 12};
  const model =
    instrument === 'violin'
      ? createViolinBodyModel(options)
      : instrument === 'harp'
        ? createHarpSoundboardModel({...options, radiationModel: 'compact-monopole'})
        : createSoundboardModel(options);
  const orders: {orderX: number; orderY: number; spatialFrequency: number}[] = [];
  for (let orderX = 1; orderX <= 12; orderX++) {
    for (let orderY = 1; orderY <= 12; orderY++) {
      orders.push({
        orderX,
        orderY,
        spatialFrequency: (orderX / length) ** 2 + (orderY / width) ** 2
      });
    }
  }
  orders.sort((first, second) => first.spatialFrequency - second.spatialFrequency);
  const integrals = Float64Array.from(orders.slice(0, 12), ({orderX, orderY}) =>
    orderX % 2 && orderY % 2 ? 1 / (orderX * orderY) : 0
  );
  // Analytic ∫sin(nπx/a) dx, divided by the (1,1) integral.
  // About 10x the worst body Simpson error. Excludes volume-only weights.
  compareRelativeWeights(
    model.frequencies,
    model.radiationWeights,
    integrals,
    instrument === 'piano' ? 1e-12 : 0.01
  );
  expect(model).toHaveProperty('radiationWeightUnits', 'relative-pascal-per-modal-velocity');
});

test('explicit body volume-velocity weights convert to absolute pressure', () => {
  const model = createTestPlate(1);
  const body = new ModalBodyCoupling({
    model,
    sampleRate: SAMPLE_RATE,
    volumeVelocityWeights: Float64Array.of(PLATE_VOLUME)
  });
  body.scatter(0.1, 1);
  const velocities = new Float32Array(1);
  body.getModalVelocities(velocities);
  const expected = (1.204 * model.frequencies[0] * PLATE_VOLUME * velocities[0]) / 2;
  // The monopole pressure comes from differentiating Q. This excludes treating Q as Pa.
  console.log('body pressure from volume-velocity override', body.radiatedPressure, expected);
  expectRelative(body.radiatedPressure, expected, 1e-6);
  expect(body.radiatedVolumeVelocity).toBe(body.radiatedPressure);
});
