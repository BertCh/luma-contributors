// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  MALLETS,
  type MalletProperties,
  computeContactForce,
  computeHertzianContact
} from '../../src/physical-synthesis/hertzian-contact';

import {INTERACTION_FIELD} from '../../src/physical-synthesis/interaction-state';
import {MATERIALS} from '../../src/modal-analysis/materials';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {ModalResonatorBank} from '../../src/physical-synthesis/modal-resonator-bank';
import {createFreeFreeBarModel} from '../../src/physical-synthesis/percussion-models';

const SURFACE = {surfaceYoungsModulus: 2e11, surfacePoissonRatio: 0.29};

test.each([
  Infinity,
  0.04
])('half-sine impulse matches elastic collision with target mass %s kg', effectiveTargetMass => {
  const mallet = MALLETS['rubber-hard'];
  const impactVelocity = 2;
  const contact = computeHertzianContact({...SURFACE, mallet, impactVelocity, effectiveTargetMass});
  const stiffness = computeReferenceStiffness(mallet);
  const inertialMass = 1 / (1 / mallet.mass + 1 / effectiveTargetMass);
  const reference = integrateHertzImpact(stiffness, inertialMass, impactVelocity);
  const samples = 1000;
  const step = contact.contactDuration / samples;
  let impulse = 0;
  for (let sample = 0; sample < samples; sample++) {
    impulse += step * computeContactForce(contact, (sample + 0.5) * step);
  }
  console.log({
    effectiveTargetMass,
    impulse,
    reference,
    duration: contact.contactDuration,
    reportedImpulse: contact.impulse
  });
  // 0.5% excludes the old 17% excess and ignoring the finite target mass.
  expect(Math.abs(impulse / reference.impulse - 1)).toBeLessThan(0.005);
  expect(Math.abs(contact.impulse / reference.impulse - 1)).toBeLessThan(0.005);
  expect(Math.abs(contact.contactDuration / reference.duration - 1)).toBeLessThan(0.005);
});

function computeReferenceStiffness(mallet: MalletProperties): number {
  return (
    (4 * Math.sqrt(mallet.radius)) /
    (3 *
      ((1 - mallet.poissonRatio ** 2) / mallet.youngsModulus +
        (1 - SURFACE.surfacePoissonRatio ** 2) / SURFACE.surfaceYoungsModulus))
  );
}

function integrateHertzImpact(
  stiffness: number,
  mass: number,
  impactVelocity: number,
  frequencies: number[] = []
) {
  // Independent RK4 integration of the relative-coordinate Hertz ODE plus the force integral.
  const step = 1e-8;
  const acceleration = (compression: number) =>
    (-stiffness / mass) * Math.max(0, compression) ** 1.5;
  let compression = 0;
  let velocity = impactVelocity;
  let duration = 0;
  let impulse = 0;
  const forceReal = new Float64Array(frequencies.length);
  const forceImaginary = new Float64Array(frequencies.length);
  do {
    const firstAcceleration = acceleration(compression);
    const secondVelocity = velocity + (step * firstAcceleration) / 2;
    const secondAcceleration = acceleration(compression + (step * velocity) / 2);
    const thirdVelocity = velocity + (step * secondAcceleration) / 2;
    const thirdAcceleration = acceleration(compression + (step * secondVelocity) / 2);
    const fourthVelocity = velocity + step * thirdAcceleration;
    const fourthAcceleration = acceleration(compression + step * thirdVelocity);
    compression +=
      (step / 6) * (velocity + 2 * secondVelocity + 2 * thirdVelocity + fourthVelocity);
    const change =
      (step / 6) *
      (firstAcceleration + 2 * secondAcceleration + 2 * thirdAcceleration + fourthAcceleration);
    velocity += change;
    impulse -= mass * change;
    for (let index = 0; index < frequencies.length; index++) {
      const phase = 2 * Math.PI * frequencies[index] * (duration + step / 2);
      forceReal[index] -= mass * change * Math.cos(phase);
      forceImaginary[index] -= mass * change * Math.sin(phase);
    }
    duration += step;
  } while (compression > 0 && duration < 0.1);
  const spectrum = forceReal.map((real, index) => Math.hypot(real, forceImaginary[index]));
  return {impulse, duration, spectrum};
}

test('default re-strikes reproduce the Hertz contact time and nonlinear velocity dependence', () => {
  const mallet = MALLETS['rubber-hard'];
  const sampleRate = 384000;
  const bank = new ModalResonatorBank(createHeavyModel([500]), {sampleRate, mallet});
  const state = new Float32Array(bank.enableInteractionState().frameLength);
  const audio = new Float32Array(1);
  const stiffness = computeReferenceStiffness(mallet);
  const errors = [1, 4].map(velocity => {
    bank.excite({kind: 'strike', time: 0, position: 0, velocity, duration: 0.003});
    let samplesInContact = 0;
    for (let frame = 0; frame < sampleRate * 0.008; frame++) {
      bank.renderBlock(audio, 0, 1);
      bank.writeInteractionState(state, 0);
      samplesInContact += state[INTERACTION_FIELD.CONTACT_FRACTION];
    }
    const measured = samplesInContact / sampleRate;
    const reference = integrateHertzImpact(stiffness, mallet.mass, velocity).duration;
    console.log({velocity, measured, reference});
    return Math.abs(measured / reference - 1);
  });
  // One sample is under 0.25% here. 0.5% excludes a prescribed duration or velocity-independent pulse.
  expect(Math.max(...errors)).toBeLessThan(0.005);
});

test('the two contact models give the same short-impact limit on a nearly rigid target', () => {
  const mallet = MALLETS['brass-hammer'];
  const frequencies = [220, 607, 1189, 1965];
  const errors = frequencies.map(frequency => {
    const dynamic = measureRinging(frequency, mallet, 'dynamic');
    const halfSine = measureRinging(frequency, mallet, 'half-sine');
    return 20 * Math.log10(halfSine / dynamic);
  });
  console.log({hardMalletLevelErrorsDecibels: errors});
  // Dynamic Hertz supplies an independent force history. The old excess impulse raises all
  // levels by 1.36 dB in the short-contact limit.
  expect(Math.max(...errors.map(Math.abs))).toBeLessThan(1);
});

test('a steel bar radiates comparable hard-mallet partial levels through either contact model', () => {
  const bar = createFreeFreeBarModel({
    length: 1.28,
    width: 0.1,
    thickness: 0.06,
    modeCount: 4,
    material: MATERIALS.steel
  });
  bar.dampingRatios.fill(0);
  const mallet = MALLETS['brass-hammer'];
  const differences = bar.frequencies.map((frequency, mode) => {
    const model = {
      ...bar,
      radiationWeights: bar.radiationWeights.map((weight, index) => (index === mode ? weight : 0))
    };
    const dynamic = measureRinging(frequency, mallet, 'dynamic', model);
    const halfSine = measureRinging(frequency, mallet, 'half-sine', model);
    return 20 * Math.log10(halfSine / dynamic);
  });
  console.log({steelBarMalletLevelDifferencesDecibels: [...differences]});
  // Short contact on a roughly 60 kg steel bar. The previous pulse's roughly
  // 17% excess momentum would raise the short-contact levels by about 1.36 dB.
  expect(Math.max(...differences.map(Math.abs))).toBeLessThan(1);
});

test('a soft mallet shows upper-partial roll-off against the analytical half-sine spectrum', () => {
  const mallet = MALLETS.yarn;
  const frequencies = [200, 850];
  const halfSine = frequencies.map(frequency => measureRinging(frequency, mallet, 'half-sine'));
  const dynamic = frequencies.map(frequency => measureRinging(frequency, mallet, 'dynamic'));
  const targetMass = 1000;
  const reducedMass = 1 / (1 / mallet.mass + 1 / targetMass);
  const reference = integrateHertzImpact(
    computeReferenceStiffness(mallet),
    reducedMass,
    2,
    frequencies
  );
  const transform = (frequency: number) => {
    const cycles = frequency * reference.duration;
    return Math.abs(Math.cos(Math.PI * cycles) / (1 - 4 * cycles ** 2));
  };
  const expectedRatio = transform(frequencies[1]) / transform(frequencies[0]);
  const dynamicRatio = dynamic[1] / dynamic[0];
  const halfSineRatio = halfSine[1] / halfSine[0];
  const expectedDynamicRatio = reference.spectrum[1] / reference.spectrum[0];
  console.log({expectedRatio, dynamicRatio, halfSineRatio, expectedDynamicRatio});
  // The analytic transform predicts the fast path, while the dynamic Hertz pulse also
  // has a soft-mallet roll-off. A flat (impulsive) force spectrum would give a ratio of one.
  expect(Math.abs(20 * Math.log10(halfSineRatio / expectedRatio))).toBeLessThan(0.025);
  expect(Math.abs(20 * Math.log10(dynamicRatio / expectedDynamicRatio))).toBeLessThan(0.025);
});

test('the bank uses the signed, mass-weighted strike-point shapes within the render band', () => {
  const sampleRate = 48000;
  const mallet = MALLETS['rubber-hard'];
  const mass = 0.04;
  const model = {
    ...createHeavyModel([220, 607, sampleRate / 2]),
    modeShapes: Float32Array.of(0.5, -0.5, 3),
    modalMasses: Float64Array.of(mass / 2, mass / 2, mass / 2)
  };
  const bank = new ModalResonatorBank(model, {sampleRate, mallet, contactModel: 'half-sine'});
  const state = new Float32Array(bank.enableInteractionState().frameLength);
  const audio = new Float32Array(1);
  bank.excite({kind: 'strike', time: 0, position: 0, velocity: 2});
  let impulse = 0;
  for (let sample = 0; sample < sampleRate * 0.01; sample++) {
    bank.renderBlock(audio, 0, 1);
    bank.writeInteractionState(state, 0);
    impulse += state[INTERACTION_FIELD.NORMAL_FORCE] / sampleRate;
  }
  const reducedMass = 1 / (1 / mallet.mass + 1 / mass);
  const reference = integrateHertzImpact(computeReferenceStiffness(mallet), reducedMass, 2);
  // The two in-band shapes project a unit relative coordinate onto 0.04 kg.
  // 0.5% excludes rigid, unweighted, unsigned-sum and out-of-band inertance.
  console.log({bankImpulse: impulse, reference: reference.impulse});
  expect(Math.abs(impulse / reference.impulse - 1)).toBeLessThan(0.005);
});

function createHeavyModel(frequencies: number[]) {
  return {
    modeCount: frequencies.length,
    frequencies: Float64Array.from(frequencies),
    dampingRatios: new Float64Array(frequencies.length),
    vertexCount: 1,
    vertexPositions: new Float32Array(3),
    modeShapes: new Float32Array(frequencies.length).fill(1),
    modalMasses: new Float64Array(frequencies.length).fill(1000),
    radiationWeights: new Float64Array(frequencies.length).fill(1)
  };
}

function measureRinging(
  frequency: number,
  mallet: MalletProperties,
  contactModel: 'dynamic' | 'half-sine',
  model: ModalModel = createHeavyModel([frequency])
) {
  const sampleRate = 192000;
  const bank = new ModalResonatorBank(model, {
    sampleRate,
    mallet,
    contactModel
  });
  const audio = new Float32Array(Math.ceil(sampleRate * (0.015 + 2 / frequency)));
  bank.excite({kind: 'strike', time: 0, velocity: 2, position: 0.12});
  bank.renderBlock(audio, 0, audio.length);
  // No damping, so the half peak-to-peak of the free velocity is the line amplitude.
  const ringing = audio.subarray(Math.round(0.015 * sampleRate));
  return (Math.max(...ringing) - Math.min(...ringing)) / 2;
}
