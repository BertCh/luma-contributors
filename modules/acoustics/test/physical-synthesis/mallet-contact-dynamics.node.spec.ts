// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {MATERIALS} from '../../src/modal-analysis/materials';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {
  MALLETS,
  type MalletProperties,
  computeHertzianContact,
  computeImpliedRestitution
} from '../../src/physical-synthesis/hertzian-contact';
import {INTERACTION_FIELD as FIELD} from '../../src/physical-synthesis/interaction-state';
import {
  ModalResonatorBank,
  solveTubeLength
} from '../../src/physical-synthesis/modal-resonator-bank';
import {
  createFreeFreeBarModel,
  createUndercutBarModel
} from '../../src/physical-synthesis/percussion-models';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from '../../src/physical-synthesis/tuning';

const SAMPLE_RATE = 48000;
const STRIKE = {kind: 'strike', time: 0, position: 0.5, velocity: 1} as const;
const BAR = {
  length: 0.42,
  width: 0.06,
  thickness: 0.022,
  material: MATERIALS['wood-rosewood'],
  modeCount: 8
};

function createSingleMode(modalMass: number, frequency = 0, dampingRatio = 0): ModalModel {
  return {
    vertexCount: 1,
    vertexPositions: new Float32Array([0, 0, 0]),
    modeCount: 1,
    modeShapes: new Float32Array([1]),
    radiationWeights: new Float64Array([1]),
    modalMasses: new Float64Array([modalMass]),
    frequencies: new Float64Array([frequency]),
    dampingRatios: new Float64Array([dampingRatio])
  };
}

function computeRigidContact(mallet: MalletProperties, impactVelocity: number) {
  return computeHertzianContact({
    mallet,
    impactVelocity,
    surfaceYoungsModulus: MATERIALS.steel.youngsModulus,
    surfacePoissonRatio: MATERIALS.steel.poissonRatio
  });
}

function captureStrike(
  model: ModalModel,
  mallet: MalletProperties,
  impactVelocity: number,
  sampleRate = SAMPLE_RATE
) {
  const bank = new ModalResonatorBank(model, {sampleRate, mallet, contactModel: 'dynamic'});
  const layout = bank.enableInteractionState();
  const state = new Float32Array(layout.frameLength);
  const audio = new Float32Array(1);
  bank.excite({...STRIKE, velocity: impactVelocity});
  const frames: Float32Array[] = [];
  for (let frameIndex = 0; frameIndex < sampleRate * 0.04; frameIndex++) {
    audio[0] = 0;
    bank.renderBlock(audio, 0, 1);
    bank.writeInteractionState(state, 0);
    frames.push(state.slice());
    if (state[FIELD.CONTACT] === 0 && frameIndex > 0) {
      return {frames, state, layout};
    }
  }
  throw new Error('Mallet failed to separate');
}

test.each([
  ['rubber-hard', 1],
  ['yarn', 2.4],
  ['brass-hammer', 3.5]
] as const)('matches elastic rigid Hertz impact for %s at %s m/s', (name, impactVelocity) => {
  // Resolve the shortest force pulse well enough to measure duration and maxima at audio frames.
  const sampleRate = 384000;
  const mallet = MALLETS[name];
  const theory = computeRigidContact(mallet, impactVelocity);
  const {frames, state} = captureStrike(createSingleMode(1e6), mallet, impactVelocity, sampleRate);
  const before = frames[frames.length - 2];
  const beforeGap = -before[FIELD.EXCITER_POSITION] - before[FIELD.ELEMENT_DISPLACEMENT];
  const afterGap = -state[FIELD.EXCITER_POSITION] - state[FIELD.ELEMENT_DISPLACEMENT];
  expect(beforeGap).toBeGreaterThan(0);
  expect(afterGap).toBeLessThanOrEqual(0);
  const duration = (frames.length - 1 + beforeGap / (beforeGap - afterGap)) / sampleRate;
  const compression = Math.max(...frames.map(frame => frame[FIELD.COMPRESSION]));
  const force = Math.max(...frames.map(frame => frame[FIELD.PEAK_NORMAL_FORCE]));
  const errors = [
    duration / theory.contactDuration - 1,
    compression / theory.maximumCompression - 1,
    force / theory.peakForce - 1,
    state[FIELD.EXCITER_VELOCITY] / impactVelocity - 1
  ].map(Math.abs);
  console.log(
    `Rigid ${name} at ${impactVelocity} m/s: duration/compression/force/rebound errors ${errors.map(error => (100 * error).toFixed(4)).join(' / ')}%`
  );
  for (const error of errors.slice(0, 3)) {
    expect(error).toBeLessThan(0.01);
  }
  expect(errors[3]).toBeLessThan(0.005);
});

test.each([
  2, 0.5
])('conserves momentum against a free target of mass %s times the mallet mass', massRatio => {
  const mallet = MALLETS['rubber-hard'];
  const velocity = 2;
  const {state, layout} = captureStrike(
    createSingleMode(massRatio * mallet.mass),
    mallet,
    velocity
  );
  const targetVelocity = (2 * velocity) / (1 + massRatio);
  const malletVelocity = ((1 - massRatio) * velocity) / (1 + massRatio);
  // The reported exciter velocity points away from the target.
  const malletError = Math.abs(state[FIELD.EXCITER_VELOCITY] / -malletVelocity - 1);
  const targetError = Math.abs(state[layout.velocityOffset] / targetVelocity - 1);
  console.log(
    `Mass ratio ${massRatio}: mallet/target velocity errors ${(100 * malletError).toFixed(4)} / ${(100 * targetError).toFixed(4)}%`
  );
  expect(malletError).toBeLessThan(0.01);
  expect(targetError).toBeLessThan(0.01);
});

test('conserves elastic energy across a strike on an undamped bar', () => {
  const model = createFreeFreeBarModel(BAR);
  model.dampingRatios.fill(0);
  const mallet = MALLETS['rubber-hard'];
  const impactVelocity = 2;
  const {state, layout} = captureStrike(model, mallet, impactVelocity);
  const initialEnergy = 0.5 * mallet.mass * impactVelocity ** 2;
  let finalEnergy = 0.5 * mallet.mass * state[FIELD.EXCITER_VELOCITY] ** 2;
  for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
    const angularFrequency = 2 * Math.PI * model.frequencies[modeIndex];
    finalEnergy +=
      0.5 *
      (model.modalMasses?.[modeIndex] ?? 1) *
      (state[layout.velocityOffset + modeIndex] ** 2 +
        (angularFrequency * state[layout.displacementOffset + modeIndex]) ** 2);
  }
  const error = Math.abs(finalEnergy / initialEnergy - 1);
  console.log(`Bar energy error ${(100 * error).toFixed(4)}%`);
  expect(error).toBeLessThan(0.005);
  expect(finalEnergy - 0.5 * mallet.mass * state[FIELD.EXCITER_VELOCITY] ** 2).toBeGreaterThan(
    0.001 * initialEnergy
  );
});

test.each([0.9, 0.8])('recovers the near-elastic Hunt–Crossley restitution %s', restitution => {
  const impactVelocity = 1.6;
  const hysteresisDamping = (1.5 * (1 - restitution)) / impactVelocity;
  const mallet = {...MALLETS['rubber-hard'], hysteresisDamping};
  const implied = computeImpliedRestitution(hysteresisDamping, impactVelocity);
  const {state} = captureStrike(createSingleMode(1e6), mallet, impactVelocity);
  const measured = state[FIELD.EXCITER_VELOCITY] / impactVelocity;
  console.log(`Restitution approximation ${implied.toFixed(4)}, measured ${measured.toFixed(4)}`);
  expect(implied).toBeCloseTo(restitution, 12);
  // The first omitted term in the rigid Hunt–Crossley energy integral is +(1-e)².
  expect(Math.abs(measured - implied)).toBeLessThan((1 - implied) ** 2 + 0.001);
});

test.each([
  'yarn',
  'brass-hammer'
] as const)('the reported %s force reproduces the modal state and radiated velocity', name => {
  const mallet = {...MALLETS[name], hysteresisDamping: 0.1};
  const model = createSingleMode(0.8, 610, 0.025);
  const theory = computeRigidContact(mallet, STRIKE.velocity);
  const substeps = Math.ceil(32 / (theory.contactDuration * SAMPLE_RATE));
  expect(substeps > 1).toBe(name === 'brass-hammer');
  const bank = new ModalResonatorBank(model, {
    sampleRate: SAMPLE_RATE,
    mallet,
    contactModel: 'dynamic'
  });
  // A second voice at the substep rate exposes every ZOH force. The 48 kHz stream
  // exposes only its final substep force, which is insufficient for this convolution.
  const fineBank =
    substeps > 1
      ? new ModalResonatorBank(model, {
          sampleRate: SAMPLE_RATE * substeps,
          mallet,
          contactModel: 'dynamic'
        })
      : bank;
  const layout = bank.enableInteractionState();
  fineBank.enableInteractionState();
  const state = new Float32Array(layout.frameLength);
  const fineState = fineBank === bank ? state : new Float32Array(layout.frameLength);
  const audio = new Float32Array(1);
  const scratchAudio = new Float32Array(1);
  bank.excite(STRIKE);
  if (fineBank !== bank) {
    fineBank.excite(STRIKE);
  }
  const angularFrequency = 2 * Math.PI * model.frequencies[0];
  const decay = angularFrequency * model.dampingRatios[0];
  const dampedFrequency = Math.sqrt(angularFrequency ** 2 - decay ** 2);
  const stepResponse = (seconds: number) =>
    (1 -
      Math.exp(-decay * seconds) *
        (Math.cos(dampedFrequency * seconds) +
          (decay / dampedFrequency) * Math.sin(dampedFrequency * seconds))) /
    angularFrequency ** 2;
  const forces: number[] = [];
  let maximumDisplacement = 0;
  let maximumDisplacementError = 0;
  let maximumForceError = 0;
  const step = 1 / (SAMPLE_RATE * substeps);
  const modalMass = model.modalMasses?.[0] ?? 1;
  for (let frameIndex = 0; frameIndex < (substeps === 1 ? 200 : 48); frameIndex++) {
    audio[0] = 0;
    bank.renderBlock(audio, 0, 1);
    bank.writeInteractionState(state, 0);
    for (let substepIndex = 0; substepIndex < substeps; substepIndex++) {
      if (fineBank !== bank) {
        fineBank.renderBlock(scratchAudio, 0, 1);
        fineBank.writeInteractionState(fineState, 0);
      }
      const force = fineState[FIELD.NORMAL_FORCE];
      forces.push(force);
      const expectedForce = Math.max(
        0,
        theory.contactStiffness *
          fineState[FIELD.COMPRESSION] ** 1.5 *
          (1 + mallet.hysteresisDamping * fineState[FIELD.RELATIVE_VELOCITY])
      );
      if (expectedForce > 0) {
        maximumForceError = Math.max(maximumForceError, Math.abs(force / expectedForce - 1));
      } else {
        expect(force).toBe(0);
      }
    }
    expect(state[FIELD.NORMAL_FORCE]).toBe(fineState[FIELD.NORMAL_FORCE]);
    let reconstructed = 0;
    for (let forceIndex = 0; forceIndex < forces.length; forceIndex++) {
      const age = (forces.length - 1 - forceIndex) * step;
      reconstructed +=
        (forces[forceIndex] * (stepResponse(age + step) - stepResponse(age))) / modalMass;
    }
    maximumDisplacement = Math.max(maximumDisplacement, Math.abs(reconstructed));
    maximumDisplacementError = Math.max(
      maximumDisplacementError,
      Math.abs(reconstructed - state[layout.displacementOffset])
    );
    expect(audio[0]).toBe(state[layout.velocityOffset]);
  }
  expect(maximumDisplacement).toBeGreaterThan(0);
  console.log(
    `Force/displacement reconstruction errors ${(100 * maximumForceError).toFixed(6)} / ${((100 * maximumDisplacementError) / maximumDisplacement).toFixed(6)}%`
  );
  expect(maximumDisplacementError / maximumDisplacement).toBeLessThan(0.005);
  expect(maximumForceError).toBeLessThan(0.001);
});

test('reports trajectory, force peaks, and overlapping contact periods at 128 samples', () => {
  const model = createUndercutBarModel({...BAR, undercut: {length: 0.21, depth: 0.008}});
  const options = {sampleRate: SAMPLE_RATE, mallet: MALLETS.yarn, contactModel: 'dynamic'} as const;
  const fine = new ModalResonatorBank(model, options);
  const coarse = new ModalResonatorBank(model, options);
  const layout = fine.enableInteractionState();
  coarse.enableInteractionState();
  const fineState = new Float32Array(layout.frameLength);
  const coarseState = new Float32Array(layout.frameLength);
  const audio = new Float32Array(128);
  fine.renderBlock(audio, 0, 120);
  fine.excite(STRIKE);
  fine.writeInteractionState(fineState, 0);
  expect(fineState[FIELD.CONTACT]).toBe(1);
  expect(fineState[FIELD.EXCITER_POSITION]).toBe(0);
  expect(fineState[FIELD.EXCITER_VELOCITY]).toBe(-STRIKE.velocity);
  expect(fineState[FIELD.CONTACT_POSITION]).toBeCloseTo(STRIKE.position);
  expect(fineState[FIELD.CONTACT_POINT_X]).toBeCloseTo(BAR.length / 2);
  let previousPosition = fineState[FIELD.EXCITER_POSITION];
  let previousVelocity = fineState[FIELD.EXCITER_VELOCITY];
  let previousContact = fineState[FIELD.CONTACT];
  let maximumTrajectoryError = 0;
  const contactFrames: number[] = [];
  for (let blockIndex = 0; blockIndex < 4; blockIndex++) {
    let maximumForce = 0;
    let contactSamples = 0;
    const firstSample = blockIndex === 0 ? 120 : 0;
    if (blockIndex === 0) {
      coarse.renderBlock(audio, 0, firstSample);
      coarse.excite(STRIKE);
    }
    coarse.renderBlock(audio, firstSample, 128 - firstSample);
    coarse.writeInteractionState(coarseState, 0);
    for (let sampleIndex = firstSample; sampleIndex < 128; sampleIndex++) {
      fine.renderBlock(audio, sampleIndex, 1);
      fine.writeInteractionState(fineState, 0);
      maximumForce = Math.max(maximumForce, fineState[FIELD.NORMAL_FORCE]);
      const position = fineState[FIELD.EXCITER_POSITION];
      const velocity = fineState[FIELD.EXCITER_VELOCITY];
      if (
        fineState[FIELD.PEAK_NORMAL_FORCE] > 0 ||
        fineState[FIELD.CONTACT] > 0 ||
        previousContact > 0
      ) {
        contactSamples++;
      }
      const meanVelocity = (velocity + previousVelocity) / 2;
      maximumTrajectoryError = Math.max(
        maximumTrajectoryError,
        Math.abs((position - previousPosition) * SAMPLE_RATE - meanVelocity)
      );
      previousPosition = position;
      previousVelocity = velocity;
      previousContact = fineState[FIELD.CONTACT];
    }
    expect(coarseState[FIELD.PEAK_NORMAL_FORCE]).toBeGreaterThanOrEqual(maximumForce);
    expect(coarseState[FIELD.CONTACT_FRACTION]).toBeCloseTo(contactSamples / 128, 7);
    if (coarseState[FIELD.CONTACT_FRACTION] > 0) {
      contactFrames.push(blockIndex);
    }
    expect(coarseState[FIELD.EXCITER_POSITION]).toBe(fineState[FIELD.EXCITER_POSITION]);
  }
  expect(contactFrames).toEqual([0, 1, 2]);
  expect(maximumTrajectoryError).toBeLessThan(0.003 * STRIKE.velocity);
});

test('overlapping mallets on the same free target conserve momentum with the combined mass', () => {
  const mallet = MALLETS['rubber-hard'];
  const targetMass = 8 * mallet.mass;
  const bank = new ModalResonatorBank(createSingleMode(targetMass), {
    sampleRate: SAMPLE_RATE,
    mallet,
    contactModel: 'dynamic'
  });
  const layout = bank.enableInteractionState();
  const state = new Float32Array(layout.frameLength);
  const audio = new Float32Array(128);
  // The fifth simultaneous strike replaces the oldest. Its different speed would break the
  // four-hit symmetry if retained, or if all starts with the same frame were treated as newest.
  bank.excite({...STRIKE, velocity: 3});
  for (let strikeIndex = 0; strikeIndex < 4; strikeIndex++) {
    bank.excite(STRIKE);
  }
  bank.renderBlock(audio, 0, audio.length);
  bank.writeInteractionState(state, 0);
  expect(state[FIELD.CONTACT]).toBe(0);
  expect(state[FIELD.EXCITER_VELOCITY]).toBeCloseTo(1 / 3, 3);
  expect(state[layout.velocityOffset]).toBeCloseTo(2 / 3, 3);
  expect(state[FIELD.PEAK_NORMAL_FORCE]).toBeGreaterThan(0);
});

test.each([
  'dynamic',
  'half-sine'
] as const)('reports acoustic pressure from the %s tube audio state', contactModel => {
  const model = createSingleMode(0.2, 440, 0.04);
  const radius = 0.025;
  const qualityFactor = 40;
  const tubeFrequency = 330;
  const length = solveTubeLength(tubeFrequency, radius);
  const options = {sampleRate: SAMPLE_RATE, contactModel};
  const wet = new ModalResonatorBank(model, {
    ...options,
    tubeResonator: {length, radius, qualityFactor}
  });
  const dry = new ModalResonatorBank(model, options);
  const layout = wet.enableInteractionState();
  dry.enableInteractionState();
  const wetState = new Float32Array(layout.frameLength);
  const dryState = new Float32Array(layout.frameLength);
  const wetAudio = new Float32Array(1);
  const dryAudio = new Float32Array(1);
  wet.excite(STRIKE);
  dry.excite(STRIKE);
  const effectiveLength = SPEED_OF_SOUND_IN_AIR / (4 * tubeFrequency);
  const angularFrequency = 2 * Math.PI * tubeFrequency;
  const mouthParticipation = Math.cos((Math.PI * length) / (2 * effectiveLength));
  const pressureScale =
    (2 * AIR_DENSITY * (SPEED_OF_SOUND_IN_AIR * mouthParticipation) ** 2 * qualityFactor) /
    (effectiveLength * angularFrequency ** 2);
  let previousTube = 0;
  let peakPressure = 0;
  let peakError = 0;
  for (let frameIndex = 0; frameIndex < 480; frameIndex++) {
    wetAudio[0] = dryAudio[0] = 0;
    wet.renderBlock(wetAudio, 0, 1);
    dry.renderBlock(dryAudio, 0, 1);
    wet.writeInteractionState(wetState, 0);
    dry.writeInteractionState(dryState, 0);
    const tube = wetAudio[0] - dryAudio[0];
    const pressure = pressureScale * (tube - previousTube) * SAMPLE_RATE;
    peakPressure = Math.max(peakPressure, Math.abs(pressure));
    peakError = Math.max(peakError, Math.abs(wetState[FIELD.RESONATOR_PRESSURE] - pressure));
    expect(dryState[FIELD.RESONATOR_PRESSURE]).toBe(0);
    expect(wetState[layout.displacementOffset]).toBe(dryState[layout.displacementOffset]);
    previousTube = tube;
  }
  expect(peakPressure).toBeGreaterThan(0);
  expect(peakError / peakPressure).toBeLessThan(0.001);
  if (contactModel === 'half-sine') {
    expect(wetState[FIELD.EXCITER_POSITION]).toBe(0);
    expect(wetState[FIELD.EXCITER_VELOCITY]).toBe(0);
  }
});

test('infers impact speed from force, gives explicit velocity precedence and ignores duration', () => {
  const mallet = MALLETS['rubber-hard'];
  const bank = new ModalResonatorBank(createSingleMode(1e6), {
    sampleRate: SAMPLE_RATE,
    mallet,
    contactModel: 'dynamic'
  });
  const layout = bank.enableInteractionState();
  const state = new Float32Array(layout.frameLength);
  const {velocity, ...event} = STRIKE;
  const force = computeRigidContact(mallet, 3).peakForce;
  bank.excite({...event, force, duration: 0});
  bank.writeInteractionState(state, 0);
  expect(state[FIELD.EXCITER_VELOCITY]).toBeCloseTo(-3, 6);
  bank.excite({...event, force, velocity, duration: 0});
  bank.writeInteractionState(state, 0);
  expect(state[FIELD.EXCITER_VELOCITY]).toBe(-velocity);
});

test('renders forty bar strikes in ten seconds of audio with low interaction capture overhead', () => {
  const model = createFreeFreeBarModel(BAR);
  const audio = new Float32Array(128);
  const framesBetweenStrikes = SAMPLE_RATE / 4;
  function measureRender(contactModel: 'dynamic' | 'half-sine', capture: boolean): number {
    const bank = new ModalResonatorBank(model, {
      sampleRate: SAMPLE_RATE,
      mallet: MALLETS.yarn,
      contactModel
    });
    const state = capture ? new Float32Array(bank.enableInteractionState().frameLength) : undefined;
    let frame = 0;
    let nextStrike = 0;
    const start = process.cpuUsage();
    while (frame < 10 * SAMPLE_RATE) {
      if (frame === nextStrike) {
        bank.excite(STRIKE);
        nextStrike += framesBetweenStrikes;
      }
      const count = Math.min(128 - (frame % 128), nextStrike - frame, 10 * SAMPLE_RATE - frame);
      bank.renderBlock(audio, 0, count);
      frame += count;
      if (state && frame % 128 === 0) {
        bank.writeInteractionState(state, 0);
      }
    }
    const usage = process.cpuUsage(start);
    return 10e6 / (usage.user + usage.system);
  }
  // Warm all paths, then take the median of interleaved timings to reduce JIT and GC variance.
  measureRender('dynamic', false);
  measureRender('dynamic', true);
  measureRender('half-sine', false);
  const timings = Array.from({length: 5}, () => [
    measureRender('dynamic', false),
    measureRender('dynamic', true),
    measureRender('half-sine', false)
  ]);
  const [dynamic, capture, halfSine] = [0, 1, 2].map(
    index => timings.map(timing => timing[index]).sort((left, right) => left - right)[2]
  );
  const overhead = dynamic / capture - 1;
  console.log(
    `Bar speed: dynamic ${dynamic.toFixed(1)}×, capture ${capture.toFixed(1)}×, half-sine ${halfSine.toFixed(1)}×, capture overhead ${(100 * overhead).toFixed(1)}%`
  );
  expect(dynamic).toBeGreaterThan(20);
  expect(overhead).toBeLessThan(0.2);
});
