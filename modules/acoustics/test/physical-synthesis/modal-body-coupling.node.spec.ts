// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {createViolinString} from '../../src/physical-synthesis/bowed-instruments';
import {INTERACTION_FIELD as FIELD} from '../../src/physical-synthesis/interaction-state';
import {
  createHarpSoundboardModel,
  createViolinBodyModel,
  ModalBodyCoupling
} from '../../src/physical-synthesis/modal-body';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {createHarpString} from '../../src/physical-synthesis/string-instruments';
import {
  computeWaveImpedance,
  type StringPhysicalProperties
} from '../../src/physical-synthesis/string-physics';
import {WaveguideString} from '../../src/physical-synthesis/waveguide-string';
import {estimatePartialFrequency} from '../../src/signal-processing/peak-picking';
import {isNumericallyHealthy, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const FUNDAMENTAL = 240;
const PERIOD = SAMPLE_RATE / FUNDAMENTAL;
const STRING: StringPhysicalProperties = {
  length: 0.5,
  tension: 57.6,
  linearDensity: 0.001,
  diameter: 0.0005,
  youngsModulus: 0,
  frequencyIndependentDecayRate: 0,
  frequencyDependentDecayCoefficient: 0
};
const IMPEDANCE = computeWaveImpedance(STRING.tension, STRING.linearDensity);
const PLUCK = {time: 0, kind: 'pluck', position: 0.21, force: 1} as const;
const BOW = {time: 0, kind: 'bow', position: 0.1, velocity: 0.2, duration: 3} as const;

function createPointModel(
  frequencies: number[],
  masses: number[],
  damping: number[],
  bridgeShapes: number[] = frequencies.map(() => 1)
): ModalModel {
  return {
    frequencies: Float64Array.from(frequencies),
    dampingRatios: Float64Array.from(damping),
    modeCount: frequencies.length,
    vertexCount: 2,
    vertexPositions: new Float32Array([0, 0, 0, 0.4, 0, 0]),
    modeShapes: Float32Array.from([...frequencies.map(() => 0), ...bridgeShapes]),
    radiationWeights: new Float64Array(frequencies.length).fill(0.02),
    modalMasses: Float64Array.from(masses)
  };
}

test('a heavy body recovers the uncoupled plucked and bowed pickups', () => {
  const bodyModel = {
    model: createPointModel([320, 700], [1e12, 1e12], [0.02, 0.02]),
    bridgePoint: [0.39, 0, 0] as const,
    outputGain: 0,
    includeStringOutput: true
  };
  for (const [reference, coupled, event] of [
    [new WaveguideString(STRING), new WaveguideString(STRING, {bodyModel}), PLUCK],
    [createHarpString(60).voice, createHarpString(60, {bodyModel}).voice, PLUCK],
    [createViolinString('A').voice, createViolinString('A', {bodyModel}).voice, BOW]
  ] as const) {
    const expected = renderOffline(reference, [event], 0.6, SAMPLE_RATE);
    const actual = renderOffline(coupled, [event], 0.6, SAMPLE_RATE);
    let error = 0;
    let peak = 0;
    for (let frame = 0; frame < expected.length; frame++) {
      error = Math.max(error, Math.abs(expected[frame] - actual[frame]));
      peak = Math.max(peak, Math.abs(expected[frame]));
    }
    console.log(`Rigid-limit ${reference.constructor.name} relative peak error ${error / peak}`);
    expect(peak).toBeGreaterThan(0);
    expect(error / peak).toBeLessThan(1e-6);
  }
});

test('point scattering conserves the travelling-wave and modal energy of a lossless string', () => {
  // Fold an integer-delay string's two rails into one circuit. The nut inverts the
  // wave in transit and only the bridge changes its magnitude. Each stored sample
  // represents energy Z·v²·Δt, including the half-potential/half-kinetic split.
  const mass = (STRING.linearDensity * STRING.length) / 1000;
  const frequency = 1600;
  const coupling = new ModalBodyCoupling({
    model: createPointModel([frequency], [mass], [0]),
    bridgeVertexIndex: 1,
    sampleRate: SAMPLE_RATE
  });
  const waves = Float64Array.from(
    {length: PERIOD},
    (_, index) =>
      0.1 * Math.sin((2 * Math.PI * index) / PERIOD) +
      0.03 * Math.sin((22 * Math.PI * index) / PERIOD)
  );
  const displacements = new Float64Array(1);
  const velocities = new Float64Array(1);
  const waveEnergyScale = IMPEDANCE / SAMPLE_RATE;
  let stringEnergy =
    waveEnergyScale * waves.reduce((energy, velocity) => energy + velocity ** 2, 0);
  const initialEnergy = stringEnergy;
  let worstError = 0;
  for (let frame = 0; frame < SAMPLE_RATE; frame++) {
    const index = frame % PERIOD;
    const incident = waves[index];
    const reflected = coupling.scatter(incident, IMPEDANCE);
    waves[index] = -reflected;
    stringEnergy += waveEnergyScale * (reflected ** 2 - incident ** 2);
    coupling.getModalDisplacements(displacements);
    coupling.getModalVelocities(velocities);
    const bodyEnergy =
      (mass / 2) * (velocities[0] ** 2 + (2 * Math.PI * frequency * displacements[0]) ** 2);
    worstError = Math.max(worstError, Math.abs((stringEnergy + bodyEnergy) / initialEnergy - 1));
  }
  console.log(`Lossless coupled energy maximum relative error ${worstError}`);
  expect(worstError).toBeLessThan(0.01);
});

test('ZOH uses the held bridge force and the exact modal response', () => {
  const frequency = 2000;
  const mass = 0.003;
  const angularFrequency = 2 * Math.PI * frequency;
  const time = 1 / SAMPLE_RATE;
  for (const damping of [0, 0.5, 1, 1.5]) {
    const coupling = new ModalBodyCoupling({
      model: createPointModel([frequency], [mass], [damping], [0.5]),
      bridgePoint: [0.39, 0, 0],
      sampleRate: SAMPLE_RATE
    });
    const incident = 0.2;
    const reflected = coupling.scatter(incident, IMPEDANCE);
    const displacements = new Float64Array(1);
    const velocities = new Float64Array(1);
    coupling.getModalDisplacements(displacements);
    coupling.getModalVelocities(velocities);
    const phase = angularFrequency * time * Math.sqrt(Math.abs(1 - damping ** 2));
    const cosine = damping <= 1 ? Math.cos(phase) : Math.cosh(phase);
    const sineRatio = phase === 0 ? 1 : (damping < 1 ? Math.sin(phase) : Math.sinh(phase)) / phase;
    const decay = Math.exp(-damping * angularFrequency * time);
    const strength = (0.5 * IMPEDANCE * (incident - reflected)) / mass;
    expect(displacements[0]).toBeCloseTo(
      (strength / angularFrequency ** 2) *
        (1 - decay * (cosine + damping * angularFrequency * time * sineRatio)),
      15
    );
    expect(velocities[0]).toBeCloseTo(strength * decay * time * sineRatio, 13);
    expect(incident + reflected).toBeCloseTo((0.5 * displacements[0]) / time, 13);
    expect(coupling.radiatedVolumeVelocity).toBeCloseTo(0.02 * velocities[0], 14);
    coupling.reset();
    expect(coupling.scatter(0, IMPEDANCE)).toBe(0);
    expect(coupling.radiatedVolumeVelocity).toBe(0);
  }
});

function measureDecayRate(signal: Float32Array, frequency: number): number {
  const measure = (time: number) =>
    estimatePartialFrequency(sliceSeconds(signal, SAMPLE_RATE, time, 0.2), SAMPLE_RATE, frequency, {
      searchCents: 35
    }).magnitude;
  return Math.log(measure(0.2) / measure(0.75)) / 0.55;
}

test('weak bridge loading adds the predicted decay to two string partials away from body modes', () => {
  const model = createPointModel([160, 630], [0.012, 0.006], [0.18, 0.18]);
  const bodyModel = {model, bridgeVertexIndex: 1, outputGain: 0, includeStringOutput: true};
  const coupling = new ModalBodyCoupling({...bodyModel, sampleRate: SAMPLE_RATE});
  const reference = renderOffline(new WaveguideString(STRING), [PLUCK], 1, SAMPLE_RATE);
  const coupled = renderOffline(new WaveguideString(STRING, {bodyModel}), [PLUCK], 1, SAMPLE_RATE);
  for (const partial of [1, 2]) {
    const frequency = FUNDAMENTAL * partial;
    const angularFrequency = 2 * Math.PI * frequency;
    let expectedAdmittance = 0;
    let expectedReactance = 0;
    for (let mode = 0; mode < model.modeCount; mode++) {
      const resonance = 2 * Math.PI * model.frequencies[mode];
      const damping = 2 * model.dampingRatios[mode] * resonance;
      const stiffness = resonance ** 2 - angularFrequency ** 2;
      const denominator =
        model.modalMasses![mode] * (stiffness ** 2 + (damping * angularFrequency) ** 2);
      expectedAdmittance += (damping * angularFrequency ** 2) / denominator;
      expectedReactance += (stiffness * angularFrequency) / denominator;
    }
    const {real, imaginary} = coupling.computeBridgeAdmittance(frequency);
    expect(real).toBeCloseTo(expectedAdmittance, 12);
    expect(imaginary).toBeCloseTo(expectedReactance, 12);
    expect(IMPEDANCE * Math.hypot(real, imaginary)).toBeLessThan(0.1);
    // Gough, The Theory of String Resonances on Musical Instruments, Acustica 49 (1981).
    // The weak-loading result follows by expanding the bridge reflection (ZY−1)/(ZY+1)
    // to first order, once per round trip (1/f₀ seconds).
    const expected = 2 * FUNDAMENTAL * IMPEDANCE * expectedAdmittance;
    const measured = measureDecayRate(coupled, frequency) - measureDecayRate(reference, frequency);
    const error = Math.abs(measured / expected - 1);
    console.log(
      `Partial ${partial}: ${measured.toFixed(4)} vs ${expected.toFixed(4)} s⁻¹, ${(100 * error).toFixed(2)}% error`
    );
    expect(measured).toBeGreaterThan(0);
    expect(error).toBeLessThan(0.2);
  }
});

test('captured body motion has string partials and its pressure mix uses the captured velocities', () => {
  const model = createPointModel([237, 484, 831], [0.8, 0.8, 0.8], [0.035, 0.035, 0.035]);
  const voice = new WaveguideString(STRING, {bodyModel: {model, bridgeVertexIndex: 1}});
  const layout = voice.enableInteractionState({profilePointCount: 3});
  expect(layout.bodyModeCount).toBe(3);
  expect(voice.bodyModel).toBe(model);
  const stride = 8;
  const captureRate = SAMPLE_RATE / stride;
  const audio = new Float32Array(2 * SAMPLE_RATE);
  const frame = new Float32Array(layout.frameLength + 2).fill(99);
  const modalSignals = Array.from(
    {length: model.modeCount},
    () => new Float32Array(2 * captureRate)
  );
  voice.excite(PLUCK);
  for (let offset = 0; offset < audio.length; offset += stride) {
    voice.renderBlock(audio, offset, stride);
    voice.writeInteractionState(frame, 1);
    let radiation = 0;
    for (let mode = 0; mode < model.modeCount; mode++) {
      const velocity = frame[1 + layout.bodyVelocityOffset + mode];
      modalSignals[mode][offset / stride] = velocity;
      radiation += model.radiationWeights[mode] * velocity;
    }
    expect(frame[1 + layout.velocityOffset]).toBeCloseTo(
      modalSignals.reduce((sum, signal) => sum + signal[offset / stride], 0),
      7
    );
    // Plumbing check: the captured modal velocities and audio use the same body motion.
    expect(audio[offset + stride - 1]).toBeCloseTo(radiation, 8);
  }
  const displacements = frame.subarray(
    1 + layout.bodyDisplacementOffset,
    1 + layout.bodyVelocityOffset
  );
  expect(frame[1 + layout.displacementOffset]).toBeCloseTo(
    displacements.reduce((sum, value) => sum + value, 0),
    9
  );
  expect(frame[1 + FIELD.BRIDGE_FORCE]).not.toBe(0);
  expect(frame[0]).toBe(99);
  expect(frame.at(-1)).toBe(99);
  for (const partial of [1, 2]) {
    const frequency = FUNDAMENTAL * partial;
    const measure = (mode: number) =>
      estimatePartialFrequency(
        sliceSeconds(modalSignals[mode], captureRate, 0.2, 1.5),
        captureRate,
        frequency,
        {searchCents: 55}
      );
    const peak = measure(partial - 1);
    console.log(`Body mode ${partial}: peak ${peak.frequency.toFixed(3)} Hz`);
    expect(Math.abs(peak.frequency - frequency)).toBeLessThan(2);
    expect(peak.magnitude).toBeGreaterThan(4 * measure(2).magnitude);
    expect(peak.magnitude).toBeGreaterThan(measure(2 - partial).magnitude);
  }
  voice.reset();
  voice.writeInteractionState(frame, 1);
  expect(frame.subarray(1 + layout.bodyDisplacementOffset, -1).every(value => value === 0)).toBe(
    true
  );
});

test('instrument presets use simply supported spruce plate modes and radiate from the shared mesh motion', () => {
  for (const [model, length, width, thickness] of [
    [createViolinBodyModel(), 0.355, 0.206, 0.003],
    [createHarpSoundboardModel({radiationModel: 'compact-monopole'}), 1.4, 0.3, 0.007]
  ] as const) {
    const area = length * width;
    const normalization = 2 / Math.sqrt(450 * thickness * area);
    const frequency =
      ((Math.PI * thickness) / 2) *
      Math.sqrt(1.1e10 / (12 * 450 * (1 - 0.37 ** 2))) *
      (1 / length ** 2 + 1 / width ** 2);
    expect(model.frequencies[0]).toBeCloseTo(frequency, 9);
    expect(model.modeShapes[0]).toBeCloseTo(0, 9);
    const centre = Math.floor(model.vertexCount / 2) * model.modeCount;
    expect(model.modeShapes[centre]).toBeCloseTo(normalization, 5);
    expect(model.radiationWeights[0]).toBe(1);
    expect(model.relativeRadiationOutputGain).toBeCloseTo(
      (4 * area * normalization) / Math.PI ** 2,
      4
    );
    // Even sine orders cancel, to the precision of the sampled Float32 shapes.
    expect(Math.abs(model.radiationWeights[1])).toBeLessThan(2e-7);
  }

  for (const [coupled, uncoupled, event] of [
    [createHarpString(60, {body: 'harp-soundboard'}).voice, createHarpString(60).voice, PLUCK],
    [createViolinString('A', {bodyModel: 'violin-body'}).voice, createViolinString('A').voice, BOW]
  ] as const) {
    const layout = coupled.enableInteractionState();
    expect(layout.bodyModeCount).toBeGreaterThan(0);
    const frame = new Float32Array(layout.frameLength);
    const audio = new Float32Array(5 * SAMPLE_RATE);
    const baseline = new Float32Array(audio.length);
    // Warm both paths before measuring render time. Capture uses the same model state as audio.
    coupled.renderBlock(audio, 0, 1024);
    uncoupled.renderBlock(baseline, 0, 1024);
    coupled.reset();
    uncoupled.reset();
    coupled.excite(event);
    uncoupled.excite(event);
    let start = performance.now();
    uncoupled.renderBlock(baseline, 0, baseline.length);
    const uncoupledTime = performance.now() - start;
    start = performance.now();
    let bodyMotion = 0;
    for (let sample = 0; sample < audio.length; sample += 128) {
      coupled.renderBlock(audio, sample, Math.min(128, audio.length - sample));
      coupled.writeInteractionState(frame, 0);
      for (let mode = 0; mode < layout.bodyModeCount; mode++) {
        bodyMotion = Math.max(bodyMotion, Math.abs(frame[layout.bodyDisplacementOffset + mode]));
      }
    }
    const coupledTime = performance.now() - start;
    const speed = 5000 / coupledTime;
    console.log(
      `${coupled.constructor.name}: ${speed.toFixed(1)}× realtime with capture, ${(coupledTime / uncoupledTime).toFixed(2)}× uncoupled render time`
    );
    expect(speed).toBeGreaterThan(10);
    expect(bodyMotion).toBeGreaterThan(0);
    expect(isNumericallyHealthy(audio)).toBe(true);
    expect(audio.some(sample => sample !== 0)).toBe(true);
  }
});

test('acceleration radiation matches velocity at resonance and scales by f / f_mode below it', () => {
  const sampleRate = 48000;
  const modeFrequency = 200;
  const model = createPointModel([modeFrequency], [0.05], [0.02]);
  const harp = createHarpString(43, {sampleRate}).properties;
  const impedance = computeWaveImpedance(harp.tension, harp.linearDensity);
  const render = (radiationLaw: 'velocity' | 'acceleration' | undefined, frequency: number) => {
    const body = new ModalBodyCoupling({
      model,
      bridgeVertexIndex: 1,
      sampleRate,
      ...(radiationLaw && {radiationLaw})
    });
    const frames = 4 * sampleRate;
    const pressure = new Float64Array(frames);
    for (let frame = 0; frame < frames; frame++) {
      body.scatter(1e-3 * Math.sin((2 * Math.PI * frequency * frame) / sampleRate), impedance);
      pressure[frame] = body.radiatedPressure;
    }
    return pressure;
  };
  const amplitude = (pressure: Float64Array, frequency: number) => {
    // Steady state: the last two seconds, an integer number of periods at either frequency.
    const start = pressure.length / 2;
    let cosine = 0;
    let sine = 0;
    for (let frame = start; frame < pressure.length; frame++) {
      const phase = (2 * Math.PI * frequency * frame) / sampleRate;
      cosine += pressure[frame] * Math.cos(phase);
      sine += pressure[frame] * Math.sin(phase);
    }
    return (2 * Math.hypot(cosine, sine)) / (pressure.length - start);
  };

  for (const frequency of [modeFrequency, 0.3 * modeFrequency]) {
    const defaultPressure = render(undefined, frequency);
    expect(render('velocity', frequency)).toEqual(defaultPressure);
    const ratio =
      amplitude(render('acceleration', frequency), frequency) /
      amplitude(defaultPressure, frequency);
    expect(ratio).toBeCloseTo(frequency / modeFrequency, 2);
  }
});
