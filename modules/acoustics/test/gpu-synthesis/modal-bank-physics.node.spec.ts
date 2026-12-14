// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  clearExcitationRecords,
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {ModalBankTwin} from '../../src/gpu-synthesis/modal-bank-cpu';
import {MODAL_CONTACT_STATE} from '../../src/gpu-synthesis/modal-bank-parameters';
import {MATERIALS} from '../../src/modal-analysis/materials';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {MALLETS, computeHertzianContact} from '../../src/physical-synthesis/hertzian-contact';
import {ModalResonatorBank} from '../../src/physical-synthesis/modal-resonator-bank';
import {createFreeFreeBarModel} from '../../src/physical-synthesis/percussion-models';

const SAMPLE_RATE = 48000;

function createBar() {
  return createFreeFreeBarModel({
    length: 0.42,
    width: 0.06,
    thickness: 0.022,
    material: MATERIALS['wood-rosewood'],
    modeCount: 8
  });
}

function createMode(frequency: number, damping = 0, mass = 1): ModalModel {
  return {
    frequencies: Float64Array.of(frequency),
    dampingRatios: Float64Array.of(damping),
    vertexCount: 1,
    vertexPositions: new Float32Array(3),
    modeCount: 1,
    modalMasses: Float64Array.of(mass),
    modeShapes: Float32Array.of(1),
    radiationWeights: Float64Array.of(1)
  };
}

function relativeError(actual: Float32Array, reference: Float32Array) {
  let peak = 0;
  let error = 0;
  for (let index = 0; index < actual.length; index++) {
    peak = Math.max(peak, Math.abs(reference[index]));
    error = Math.max(error, Math.abs(actual[index] - reference[index]));
  }
  expect(peak).toBeGreaterThan(0);
  return error / peak;
}

function findSpectralPeak(output: Float32Array, expectedFrequency: number): number {
  const windowed = Float64Array.from(
    output,
    (sample, index) => sample * (0.5 - 0.5 * Math.cos((2 * Math.PI * index) / (output.length - 1)))
  );
  const binWidth = SAMPLE_RATE / output.length;
  let lower = expectedFrequency - binWidth;
  let upper = expectedFrequency + binWidth;
  const power = (frequency: number): number => {
    let real = 0;
    let imaginary = 0;
    const phaseStep = (2 * Math.PI * frequency) / SAMPLE_RATE;
    for (let index = 0; index < windowed.length; index++) {
      real += windowed[index] * Math.cos(index * phaseStep);
      imaginary += windowed[index] * Math.sin(index * phaseStep);
    }
    return real ** 2 + imaginary ** 2;
  };
  for (let iteration = 0; iteration < 23; iteration++) {
    const left = lower + (upper - lower) / 3;
    const right = upper - (upper - lower) / 3;
    if (power(left) < power(right)) lower = left;
    else upper = right;
  }
  return (lower + upper) / 2;
}

test('a hysteretic mallet on a rosewood bar matches the reference dynamic voice', () => {
  const model = createBar();
  const mallet = {...MALLETS['brass-hammer'], hysteresisDamping: 0.12};
  const outputGain = 0.73;
  const blockFrames = SAMPLE_RATE / 2;
  const twin = new ModalBankTwin([{model, mallet, outputGain}], {blockFrames});
  const reference = new ModalResonatorBank(model, {sampleRate: SAMPLE_RATE, mallet, outputGain});
  const vertexIndex = Math.floor(model.vertexCount / 3);
  const velocity = 1.7;
  const records = createExcitationRecords(1);
  writeExcitationRecord(records, 0, {
    elementIndex: 0,
    frameOffset: 0,
    kind: 'hammer',
    positionX: vertexIndex,
    amplitude: velocity
  });
  const output = new Float32Array(blockFrames);
  const expected = new Float32Array(blockFrames);
  reference.excite({kind: 'hammer', vertexIndex, velocity, time: 0, position: 0});
  reference.renderBlock(expected, 0, blockFrames);
  twin.renderBlock(records, output);
  const error = relativeError(output, expected);
  console.log({dynamicWaveformRelativeError: error});
  expect(error).toBeLessThanOrEqual(1e-3);
});

test('rigid-target dynamic contact matches Hertz duration, peak force and momentum', () => {
  const sampleRate = 384000;
  const mallet = MALLETS['rubber-hard'];
  const impactVelocity = 2.4;
  const mass = 1e6;
  const model = createMode(0, 0, mass);
  const twin = new ModalBankTwin([{model, mallet}], {sampleRate, blockFrames: 1});
  const offset = twin.layout.elements[0].contactOffset;
  const records = createExcitationRecords(1);
  writeExcitationRecord(records, 0, {
    elementIndex: 0,
    frameOffset: 0,
    kind: 'strike',
    positionX: 0,
    amplitude: impactVelocity
  });
  const output = new Float32Array(1);
  let duration = 0;
  let previousGap = 0;
  for (let frameIndex = 0; frameIndex < sampleRate / 100; frameIndex++) {
    twin.renderBlock(records, output);
    clearExcitationRecords(records);
    const gap = twin.state[offset + MODAL_CONTACT_STATE.penetration] - twin.state[0];
    if (twin.state[offset + MODAL_CONTACT_STATE.active] === 0) {
      expect(previousGap).toBeGreaterThan(0);
      expect(gap).toBeLessThanOrEqual(0);
      duration = (frameIndex + previousGap / (previousGap - gap)) / sampleRate;
      break;
    }
    previousGap = gap;
  }
  const theory = computeHertzianContact({
    mallet,
    impactVelocity,
    effectiveTargetMass: mass,
    surfaceYoungsModulus: MATERIALS.steel.youngsModulus,
    surfacePoissonRatio: MATERIALS.steel.poissonRatio
  });
  const errors = {
    duration: Math.abs(duration / theory.contactDuration - 1),
    peakForce: Math.abs(twin.state[offset + MODAL_CONTACT_STATE.peakForce] / theory.peakForce - 1),
    impulse: Math.abs((mass * twin.state[1]) / theory.impulse - 1)
  };
  console.log({rigidHertzRelativeErrors: errors});
  expect(Math.max(...Object.values(errors))).toBeLessThan(0.01);
});

test('the prescribed sample-averaged pulse approaches the legacy half-sine voice for a resolved low mode', () => {
  // The reference injects boundary impulses; the bank holds the mean over the interval.
  // A low mode resolves the difference while a loud, long pulse catches onset, units and scale.
  const model = createMode(8, 0.03);
  const sampleRate = 384000;
  const blockFrames = 16384;
  const force = 29;
  const duration = 0.013701;
  const twin = new ModalBankTwin([{model}], {sampleRate, blockFrames});
  const voice = new ModalResonatorBank(model, {sampleRate, contactModel: 'half-sine'});
  const records = createExcitationRecords(1);
  writeExcitationRecord(records, 0, {
    elementIndex: 0,
    frameOffset: 0,
    kind: 'strike',
    positionX: 0,
    amplitude: force,
    duration
  });
  const output = new Float32Array(blockFrames);
  const reference = new Float32Array(blockFrames);
  twin.renderBlock(records, output);
  voice.excite({kind: 'strike', vertexIndex: 0, force, duration, time: 0, position: 0});
  voice.renderBlock(reference, 0, blockFrames);
  // The half-sine voice reports the preceding phase of the response to boundary impulses.
  const error = relativeError(output.subarray(0, -1), reference.subarray(1));
  console.log({halfSineWaveformRelativeError: error});
  expect(error).toBeLessThanOrEqual(1e-4);
});

test.each([
  220, 701, 2053
])('rings at the physical pitch and decay rate of a %i Hz mode', frequency => {
  const dampingRatio = 0.0019;
  const blockFrames = 24576;
  const twin = new ModalBankTwin([{model: createMode(frequency, dampingRatio), driveVertex: 0}], {
    blockFrames
  });
  const output = new Float32Array(blockFrames);
  const drive = new Float32Array(blockFrames);
  drive[0] = 20;
  twin.renderBlock(createExcitationRecords(1), output, drive);
  const crossings: number[] = [];
  const peaks: number[] = [];
  let peak = 0;
  for (let index = 2; index < output.length; index++) {
    if (output[index - 1] < 0 && output[index] >= 0) {
      crossings.push(index - output[index] / (output[index] - output[index - 1]));
      peaks.push(peak);
      peak = 0;
    }
    peak = Math.max(peak, output[index]);
  }
  const first = 2;
  const last = Math.min(crossings.length - 2, 75);
  const measured = findSpectralPeak(output, frequency);
  const pitchError = 1200 * Math.log2(measured / frequency);
  const decay =
    (SAMPLE_RATE * Math.log(peaks[first] / peaks[last])) / (crossings[last] - crossings[first]);
  const decayError = decay / (2 * Math.PI * frequency * dampingRatio) - 1;
  console.log({frequency, pitchErrorCents: pitchError, decayRelativeError: decayError});
  expect(Math.abs(pitchError)).toBeLessThanOrEqual(0.1);
  expect(Math.abs(decayError)).toBeLessThanOrEqual(0.01);
});

test('sample timing is exact for dynamic and sub-sample prescribed strikes', () => {
  const blockFrames = 32;
  for (const duration of [0, 0.000005]) {
    const twin = new ModalBankTwin([{model: createMode(410)}], {blockFrames});
    const records = createExcitationRecords(2);
    const output = new Float32Array(blockFrames);
    const shifted = new Float32Array(blockFrames);
    const record = {
      elementIndex: 0,
      frameOffset: 6,
      kind: 'strike',
      positionX: 0,
      amplitude: 2,
      duration
    } as const;
    writeExcitationRecord(records, 1, {...record, elementIndex: 20, frameOffset: 0});
    writeExcitationRecord(records, 0, record);
    twin.renderBlock(records, output);
    twin.reset();
    writeExcitationRecord(records, 0, {...record, frameOffset: 7});
    twin.renderBlock(records, shifted);
    expect(output.findIndex(value => value !== 0)).toBe(6);
    expect(shifted.findIndex(value => value !== 0)).toBe(7);
    expect(shifted.subarray(1)).toEqual(output.subarray(0, -1));
  }
});

test('ten seconds of ringing and boundary contacts are bit-exact across block sizes', () => {
  const model = createBar();
  const vertices = [0, Math.floor(model.vertexCount / 2)];
  const frames = 4096 * Math.ceil((10 * SAMPLE_RATE) / 4096);
  const compare = (blockFrames: number) => {
    const twin = new ModalBankTwin([{model, mallet: MALLETS.yarn}], {blockFrames});
    const records = createExcitationRecords(3);
    const output = new Float32Array(frames);
    for (let start = 0; start < frames; start += blockFrames) {
      clearExcitationRecords(records);
      for (const [index, frame] of [511, 520, 4093].entries()) {
        const duration = index === 2 ? 0.002 : 0;
        if (frame < start + blockFrames && frame + duration * SAMPLE_RATE >= start) {
          writeExcitationRecord(records, index, {
            elementIndex: 0,
            frameOffset: frame - start,
            kind: 'strike',
            positionX: vertices[index % 2],
            amplitude: 1.8,
            duration
          });
        }
      }
      twin.renderBlock(records, output.subarray(start, start + blockFrames));
    }
    return output;
  };
  const fine = compare(512);
  const coarse = compare(4096);
  expect(fine.some(value => value !== 0)).toBe(true);
  expect(fine.every((value, index) => Object.is(value, coarse[index]))).toBe(true);
});

test('drops modes on the render-band cutoff and rejects bridge-force weights', () => {
  const model = createMode(0.45 * SAMPLE_RATE);
  const twin = new ModalBankTwin([{model, driveVertex: 0}], {blockFrames: 2});
  const output = new Float32Array(2);
  twin.renderBlock(createExcitationRecords(1), output, Float32Array.of(20, 20));
  expect([...output]).toEqual([0, 0]);
  expect(twin.layout.elements[0].modeCount).toBe(0);
  expect(
    () =>
      new ModalBankTwin([
        {model: {...model, radiationWeightUnits: 'newton-per-modal-displacement'}}
      ])
  ).toThrow(/pressure weights/);
});

test('a fractional-sample pulse and a point drive use the exact held-force response', () => {
  const frequency = 9000;
  const damping = 0.055;
  const mass = 0.31;
  const model = {
    ...createMode(frequency, damping, mass),
    modeShapes: Float32Array.of(-0.5),
    radiationWeights: Float64Array.of(3),
    radiationWeightUnits: 'relative-pascal-per-modal-velocity' as const,
    relativeRadiationOutputGain: 0.52
  };
  const outputGain = 0.7;
  const twin = new ModalBankTwin(
    [
      {model, outputGain, driveVertex: 0},
      {model, outputGain, driveVertex: 0, radiationLaw: 'acceleration'}
    ],
    {blockFrames: 1}
  );
  const records = createExcitationRecords(2);
  const step = 1 / SAMPLE_RATE;
  const duration = Math.fround(0.26 * step);
  const peakForce = 12.5;
  const drive = Float32Array.of(-0.6, -0.6);
  const output = new Float32Array(2);
  for (let elementIndex = 0; elementIndex < 2; elementIndex++) {
    writeExcitationRecord(records, elementIndex, {
      elementIndex,
      frameOffset: 0,
      kind: 'strike',
      positionX: 0,
      amplitude: peakForce,
      duration
    });
  }
  twin.renderBlock(records, output, drive);

  const forceAverage = (2 * peakForce * duration) / (Math.PI * step);
  const acceleration = (model.modeShapes[0] * (forceAverage + drive[0])) / mass;
  const omega = 2 * Math.PI * frequency;
  const decay = omega * damping;
  const dampedOmega = Math.sqrt(omega ** 2 - decay ** 2);
  const envelope = Math.exp(-decay * step);
  const integral = (envelope * Math.sin(dampedOmega * step)) / dampedOmega;
  const expectedDisplacement =
    (acceleration * (1 - envelope * Math.cos(dampedOmega * step) - decay * integral)) / omega ** 2;
  const expectedVelocity = acceleration * integral;
  const expectedAcceleration =
    acceleration - 2 * decay * expectedVelocity - omega ** 2 * expectedDisplacement;
  const pressureGain = model.radiationWeights[0] * model.relativeRadiationOutputGain * outputGain;
  expect(twin.state[0] / expectedDisplacement).toBeCloseTo(1, 6);
  expect(twin.state[1] / expectedVelocity).toBeCloseTo(1, 6);
  expect(output[0] / (expectedVelocity * pressureGain)).toBeCloseTo(1, 6);
  expect(output[1] / ((expectedAcceleration / omega) * pressureGain)).toBeCloseTo(1, 6);
});

test('the fifth concurrent mallet replaces the oldest and the remaining four exchange momentum together', () => {
  const mallet = MALLETS['rubber-hard'];
  const targetMass = 8 * mallet.mass;
  const model = createMode(0, 0, targetMass);
  const twin = new ModalBankTwin([{model, mallet}], {blockFrames: 128, excitationCapacity: 5});
  const records = createExcitationRecords(5);
  for (let index = 0; index < 5; index++) {
    writeExcitationRecord(records, index, {
      elementIndex: 0,
      frameOffset: 0,
      kind: 'strike',
      positionX: 0,
      amplitude: index === 0 ? 3 : 1
    });
  }
  twin.renderBlock(records, new Float32Array(128));
  const {contactOffset} = twin.layout.elements[0];
  const malletCount = 4;
  const expectedBody = (2 * malletCount * mallet.mass) / (targetMass + malletCount * mallet.mass);
  expect(twin.state[1] / expectedBody).toBeCloseTo(1, 2);
  for (let slot = 0; slot < malletCount; slot++) {
    const offset = contactOffset + slot * MODAL_CONTACT_STATE.length;
    expect(twin.state[offset + MODAL_CONTACT_STATE.active]).toBe(0);
    expect(twin.state[offset + MODAL_CONTACT_STATE.velocity] / (expectedBody - 1)).toBeCloseTo(
      1,
      2
    );
  }
});
