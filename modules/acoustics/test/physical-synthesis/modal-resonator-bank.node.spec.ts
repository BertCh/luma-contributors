// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createExcitationRecords} from '../../src/gpu-synthesis/excitation-records';
import {ModalBankTwin} from '../../src/gpu-synthesis/modal-bank-cpu';
import {MATERIALS, type ModalModel} from '../../src/modal-analysis/index';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {
  ModalResonatorBank,
  solveTubeLength
} from '../../src/physical-synthesis/modal-resonator-bank';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {computeModalDecayTime} from '../../src/physical-synthesis/tuning';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {createMarimbaElement} from '../gpu-synthesis/clip-parity-helpers';
import {isNumericallyHealthy, measureDecayTime, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const STRIKE: ExcitationEvent = {kind: 'strike', time: 0, position: 0};

function createModel(frequencies: number[], dampingRatio: number): ModalModel {
  const modeCount = frequencies.length;
  return {
    frequencies: Float64Array.from(frequencies),
    dampingRatios: new Float64Array(modeCount).fill(dampingRatio),
    modeCount,
    vertexCount: 1,
    vertexPositions: new Float32Array(3),
    modeShapes: new Float32Array(modeCount).fill(1),
    radiationWeights: new Float64Array(modeCount).fill(1),
    material: MATERIALS.steel
  };
}

const BANK_OPTIONS = {sampleRate: SAMPLE_RATE, mallet: MALLETS['rubber-hard']};

test.each([
  'dynamic',
  'half-sine'
] as const)('default %s pressure is bit-identical to explicit velocity, including the tube', contactModel => {
  const model = createModel([440, 1500], 0.01);
  const radius = 0.025;
  const options = {
    ...BANK_OPTIONS,
    contactModel,
    tubeResonator: {length: solveTubeLength(440, radius), radius}
  };
  const events = [STRIKE, {...STRIKE, time: 0.0001, velocity: 0.7}];
  const implicit = renderOffline(new ModalResonatorBank(model, options), events, 0.1, SAMPLE_RATE);
  const explicit = renderOffline(
    new ModalResonatorBank(model, {...options, radiationLaw: 'velocity'}),
    events,
    0.1,
    SAMPLE_RATE
  );
  expect(implicit.some(sample => sample !== 0)).toBe(true);
  const implicitBits = new Uint32Array(implicit.buffer);
  const explicitBits = new Uint32Array(explicit.buffer);
  expect(implicitBits.every((sample, frame) => sample === explicitBits[frame])).toBe(true);
});

test('steady sinusoidal drive gives acceleration radiation proportional to drive frequency', () => {
  const modeFrequency = 200;
  const dampingRatio = 0.08;
  const model = createModel([modeFrequency], dampingRatio);
  // Resolve the held input finely enough that its steps have negligible influence on the
  // measured fundamental. The damping separates the natural and damped frequencies.
  const sampleRate = 384000;
  const blockFrames = 1920;
  const twin = new ModalBankTwin(
    [
      {model, driveVertex: 0, radiationLaw: 'velocity'},
      {model, driveVertex: 0, radiationLaw: 'acceleration'}
    ],
    {sampleRate, blockFrames}
  );
  const records = createExcitationRecords(1);
  const pressure = new Float32Array(2 * blockFrames);
  const drive = new Float32Array(pressure.length);
  const ratios = [1, 0.3].map(expectedRatio => {
    twin.reset();
    const phaseStep = (2 * Math.PI * modeFrequency * expectedRatio) / sampleRate;
    const cosines = [0, 0];
    const sines = [0, 0];
    for (let block = 0; block < 40; block++) {
      for (let frame = 0; frame < blockFrames; frame++) {
        const force = Math.sin(phaseStep * (block * blockFrames + frame));
        drive[frame] = force;
        drive[blockFrames + frame] = force;
      }
      twin.renderBlock(records, pressure, drive);
      if (block < 30) continue;
      for (let frame = 0; frame < blockFrames; frame++) {
        const phase = phaseStep * (block * blockFrames + frame);
        for (let lawIndex = 0; lawIndex < 2; lawIndex++) {
          const sample = pressure[lawIndex * blockFrames + frame];
          cosines[lawIndex] += sample * Math.cos(phase);
          sines[lawIndex] += sample * Math.sin(phase);
        }
      }
    }
    const velocityMagnitude = Math.hypot(cosines[0], sines[0]);
    const accelerationMagnitude = Math.hypot(cosines[1], sines[1]);
    const ratio = accelerationMagnitude / velocityMagnitude;
    const phaseLead = Math.atan2(
      cosines[1] * sines[0] - sines[1] * cosines[0],
      cosines[1] * cosines[0] + sines[1] * sines[0]
    );
    expect(Math.abs(ratio / expectedRatio - 1)).toBeLessThan(expectedRatio === 1 ? 1e-3 : 1e-2);
    expect(Math.abs(phaseLead - Math.PI / 2)).toBeLessThan(0.01);
    return {driveFrequency: expectedRatio * modeFrequency, ratio, phaseLeadRadians: phaseLead};
  });
  console.log({accelerationToVelocitySteadyState: ratios});
});

test.each([
  [53, 'yarn'],
  [63, 'rubber-soft'],
  [74, 'rubber-hard'],
  [82, 'rubber-hard'],
  [84, 'rubber-hard']
] as const)('both radiation laws reinforce the ring of marimba MIDI %i (%s)', (pitch, mallet) => {
  const {model, tubeResonator} = createMarimbaElement(pitch);
  const strike = {...STRIKE, position: 0.4, velocity: 0.9};
  const angularStep = (2 * Math.PI * model.frequencies[0]) / SAMPLE_RATE;
  const start = SAMPLE_RATE * 0.1;
  const end = SAMPLE_RATE * 0.3;
  function measureFundamental(pressure: Float32Array) {
    let cosine = 0;
    let sine = 0;
    for (let frame = start; frame < end; frame++) {
      cosine += pressure[frame] * Math.cos(angularStep * frame);
      sine += pressure[frame] * Math.sin(angularStep * frame);
    }
    return [cosine, sine] as const;
  }

  const [velocity, acceleration] = (['velocity', 'acceleration'] as const).map(radiationLaw => {
    const options = {...BANK_OPTIONS, mallet: MALLETS[mallet], radiationLaw};
    const [wetCosine, wetSine] = measureFundamental(
      renderOffline(
        new ModalResonatorBank(model, {...options, tubeResonator}),
        [strike],
        0.3,
        SAMPLE_RATE
      )
    );
    const [dryCosine, drySine] = measureFundamental(
      renderOffline(new ModalResonatorBank(model, options), [strike], 0.3, SAMPLE_RATE)
    );
    const tubeCosine = wetCosine - dryCosine;
    const tubeSine = wetSine - drySine;
    const dry = Math.hypot(dryCosine, drySine);
    const wet = Math.hypot(wetCosine, wetSine);
    return {
      wet,
      gain: wet / dry,
      tubeGain: Math.hypot(tubeCosine, tubeSine) / dry,
      tubePhase: Math.atan2(
        drySine * tubeCosine - dryCosine * tubeSine,
        dryCosine * tubeCosine + drySine * tubeSine
      )
    };
  });

  expect(velocity.gain).toBeGreaterThan(1);
  expect(Math.abs(acceleration.gain / velocity.gain - 1)).toBeLessThan(0.05);
  expect(Math.abs(acceleration.wet / velocity.wet - 1)).toBeLessThan(0.05);
  expect(Math.abs(acceleration.tubeGain / velocity.tubeGain - 1)).toBeLessThan(0.05);
  expect(Math.abs(acceleration.tubePhase - velocity.tubePhase)).toBeLessThan(0.05);
});

test('half-sine acceleration samples the exact free state after a sub-sample impulse', () => {
  const frequency = 1700;
  const damping = 0.1;
  const mass = 0.5;
  const shape = -0.75;
  const weight = 3;
  const model = {
    ...createModel([frequency], damping),
    modalMasses: Float64Array.of(mass),
    modeShapes: Float32Array.of(shape),
    radiationWeights: Float64Array.of(weight)
  };
  const voice = new ModalResonatorBank(model, {
    ...BANK_OPTIONS,
    contactModel: 'half-sine',
    radiationLaw: 'acceleration'
  });
  const force = 20;
  const duration = 0.5 / SAMPLE_RATE;
  const pressure = renderOffline(
    voice,
    [{...STRIKE, force, duration}],
    8 / SAMPLE_RATE,
    SAMPLE_RATE
  );
  const initialVelocity = (2 * force * duration * shape) / (Math.PI * mass);
  const angularFrequency = 2 * Math.PI * frequency;
  const decay = damping * angularFrequency;
  const dampedFrequency = angularFrequency * Math.sqrt(1 - damping ** 2);
  expect(pressure[0]).toBe(0);
  for (let frame = 1; frame < pressure.length; frame++) {
    const time = frame / SAMPLE_RATE;
    const envelope = initialVelocity * Math.exp(-decay * time);
    const sine = Math.sin(dampedFrequency * time) / dampedFrequency;
    const displacement = envelope * sine;
    const velocity = envelope * (Math.cos(dampedFrequency * time) - decay * sine);
    const expected = weight * (-angularFrequency * displacement - 2 * damping * velocity);
    expect(pressure[frame] / expected).toBeCloseTo(1, 6);
  }
});

test.each([
  [440, 0.001],
  [440, 0.01],
  [1500, 0.001],
  [1500, 0.01]
])('recovers the %s Hz single-mode frequency and T60 at damping ratio %s', (frequency, dampingRatio) => {
  const voice = new ModalResonatorBank(createModel([frequency], dampingRatio), BANK_OPTIONS);
  const targetDecay = computeModalDecayTime(dampingRatio, frequency);
  const signal = renderOffline(voice, [STRIKE], Math.max(0.5, targetDecay), SAMPLE_RATE);
  const spectrum = sliceSeconds(signal, SAMPLE_RATE, 0.005, 0.5);
  const measured = estimateFundamentalFrequency(spectrum, SAMPLE_RATE, {
    minimumFrequency: frequency * 0.8,
    maximumFrequency: frequency * 1.2
  });
  const centsError = convertFrequencyRatioToCents(measured, frequency);
  const magnitude = estimatePartialFrequency(spectrum, SAMPLE_RATE, measured, {
    searchCents: 0
  }).magnitude;
  const decayError = measureDecayTime(signal, SAMPLE_RATE, 0.005) / targetDecay - 1;
  console.log(
    `Modal bank ${frequency} Hz, ζ=${dampingRatio}: ${centsError.toFixed(4)} cents, T60 error ${(100 * decayError).toFixed(3)}%`
  );
  expect(magnitude).toBeGreaterThan(0);
  expect(Math.abs(centsError)).toBeLessThan(0.5);
  expect(Math.abs(decayError)).toBeLessThan(0.05);
});

test('half-sine force routing regression uses signed mode shape and inverse modal mass at the resolved strike vertex', () => {
  const options = {...BANK_OPTIONS, contactModel: 'half-sine'} as const;
  const voice = new ModalResonatorBank(
    {
      ...createModel([440], 0.005),
      vertexCount: 4,
      vertexPositions: new Float32Array([2, 0, 0.5, 2, 1, 0, 2, 2, -0.5, 2, 2, 0]),
      modeShapes: new Float32Array([1, 0, 0.1, -0.5]),
      modalMasses: new Float64Array([2])
    },
    options
  );
  const reference = new ModalResonatorBank(createModel([440], 0.005), options);
  const base = renderOffline(
    reference,
    [{...STRIKE, force: 1, duration: 0.001}],
    0.01,
    SAMPLE_RATE
  );
  const vertex = renderOffline(
    voice,
    [{...STRIKE, force: 1, duration: 0.001, vertexIndex: 1, position: [2, 0, 0.5]}],
    0.01,
    SAMPLE_RATE
  );
  expect(vertex.every(sample => sample === 0)).toBe(true);
  voice.reset();
  const nearest = renderOffline(
    voice,
    [{...STRIKE, force: 1, duration: 0.001, position: [2, 0.01, 0.5]}],
    0.01,
    SAMPLE_RATE
  );
  expect(nearest).toEqual(Float32Array.from(base, sample => sample * 0.5));
  voice.reset();
  const alongLongestAxis = renderOffline(
    voice,
    [{...STRIKE, force: 1, duration: 0.001, position: 1}],
    0.01,
    SAMPLE_RATE
  );
  expect(alongLongestAxis).toEqual(Float32Array.from(base, sample => -0.25 * sample + 0));
});

test('half-sine plumbing adds overlapping hits with distinct force gains and respects contact duration and render offsets', () => {
  const model = {
    ...createModel([440], 0.005),
    vertexCount: 2,
    vertexPositions: new Float32Array([0, 0, 0, 1, 0, 0]),
    modeShapes: new Float32Array([1, -0.5])
  };
  const first = {...STRIKE, force: 10, duration: 0.001};
  const second: ExcitationEvent = {...first, kind: 'hammer', time: 0.0005, vertexIndex: 1};
  const render = (events: ExcitationEvent[]) =>
    renderOffline(
      new ModalResonatorBank(model, {...BANK_OPTIONS, contactModel: 'half-sine'}),
      events,
      0.01,
      SAMPLE_RATE
    );
  const both = render([first, second]);
  const firstOnly = render([first]);
  const secondOnly = render([second]);
  const doubled = render([{...first, force: 20}]);
  for (let frame = 0; frame < both.length; frame++) {
    expect(both[frame]).toBeCloseTo(firstOnly[frame] + secondOnly[frame], 8);
    expect(doubled[frame]).toBeCloseTo(2 * firstOnly[frame], 10);
  }
  expect(secondOnly.subarray(0, 24).every(sample => sample === 0)).toBe(true);
  const voice = new ModalResonatorBank(model, {...BANK_OPTIONS, contactModel: 'half-sine'});
  const output = new Float32Array(firstOnly.length + 2).fill(1);
  voice.excite(first);
  voice.renderBlock(output, 1, firstOnly.length);
  expect(output[0]).toBe(1);
  expect(output.at(-1)).toBe(1);
  for (let frame = 0; frame < firstOnly.length; frame++) {
    expect(output[frame + 1]).toBeCloseTo(firstOnly[frame] + 1, 6);
  }
});

test('returns displacement coordinates, retains sub-sample hits, and disables modes at the frequency limit', () => {
  const model = createModel([440, 0.45 * SAMPLE_RATE], 0.005);
  const voice = new ModalResonatorBank(model, {...BANK_OPTIONS, contactModel: 'half-sine'});
  const target = new Float32Array(3).fill(42);
  const output = renderOffline(
    voice,
    [{...STRIKE, duration: 0.5 / SAMPLE_RATE}],
    2 / SAMPLE_RATE,
    SAMPLE_RATE
  );
  voice.getModalAmplitudes(target);
  expect(output[0]).toBe(0);
  expect(output[1]).toBeGreaterThan(0);
  // Check the first free sample against a centred derivative of the analytic impulse
  // response. The impulse magnitude cancels. The backward difference misses by 0.14%.
  const samplePeriod = 1 / SAMPLE_RATE;
  const decayRate = 2 * Math.PI * 440 * 0.005;
  const dampedFrequency = 2 * Math.PI * 440 * Math.sqrt(1 - 0.005 ** 2);
  const response = (time: number) => Math.exp(-decayRate * time) * Math.sin(dampedFrequency * time);
  const step = samplePeriod / 1000;
  const derivative = (response(samplePeriod + step) - response(samplePeriod - step)) / (2 * step);
  const expectedRatio = (response(samplePeriod) * SAMPLE_RATE) / derivative;
  expect(target[0] / (output[1] / SAMPLE_RATE)).toBeCloseTo(expectedRatio, 6);
  expect(target[1]).toBe(0);
  expect(target[2]).toBe(42);
  voice.reset();
  voice.getModalAmplitudes(target);
  expect(target[0]).toBe(0);
  expect(renderOffline(voice, [], 0.01, SAMPLE_RATE).every(sample => sample === 0)).toBe(true);
});

test('the tube rings at its corrected quarter-wave frequency without driving bar displacement', () => {
  const model = createModel([440], 0.04);
  const frequency = 330;
  const radius = 0.025;
  const qualityFactor = 40;
  const wet = new ModalResonatorBank(model, {
    ...BANK_OPTIONS,
    tubeResonator: {length: solveTubeLength(frequency, radius), radius, qualityFactor}
  });
  const dry = new ModalResonatorBank(model, BANK_OPTIONS);
  const wetSignal = renderOffline(wet, [STRIKE], 0.42, SAMPLE_RATE);
  const drySignal = renderOffline(dry, [STRIKE], 0.42, SAMPLE_RATE);
  const tube = Float32Array.from(wetSignal, (sample, frame) => sample - drySignal[frame]);
  const tail = sliceSeconds(tube, SAMPLE_RATE, 0.1, 0.3);
  const peak = estimatePartialFrequency(tail, SAMPLE_RATE, frequency, {searchCents: 8});
  expect(peak.magnitude).toBeGreaterThan(1e-8);
  expect(Math.abs(convertFrequencyRatioToCents(peak.frequency, frequency))).toBeLessThan(0.5);
  const decayTime = computeModalDecayTime(1 / (2 * qualityFactor), frequency);
  expect(Math.abs(measureDecayTime(tail, SAMPLE_RATE) / decayTime - 1)).toBeLessThan(0.05);
  const wetAmplitudes = new Float32Array(1);
  const dryAmplitudes = new Float32Array(1);
  wet.getModalAmplitudes(wetAmplitudes);
  dry.getModalAmplitudes(dryAmplitudes);
  expect(wetAmplitudes).toEqual(dryAmplitudes);
});

test('renders 40 active modes at over 10× real time and flushes the long tail', () => {
  const voice = new ModalResonatorBank(
    createModel(
      Array.from({length: 40}, (_, index) => 220 + index * 120),
      0.01
    ),
    BANK_OPTIONS
  );
  const start = process.cpuUsage();
  const active = renderOffline(voice, [STRIKE], 0.5, SAMPLE_RATE);
  const activeUsage = process.cpuUsage(start);
  const audioPerCpuSecond = 5e5 / (activeUsage.user + activeUsage.system);
  const tail = renderOffline(voice, [], 29.5, SAMPLE_RATE);
  expect(isNumericallyHealthy(active)).toBe(true);
  expect(isNumericallyHealthy(tail)).toBe(true);
  expect(tail.subarray(-SAMPLE_RATE).every(sample => sample === 0)).toBe(true);
  const idleStart = process.cpuUsage();
  const idle = renderOffline(voice, [], 0.5, SAMPLE_RATE);
  const idleUsage = process.cpuUsage(idleStart);
  const idleAudioPerCpuSecond = 5e5 / (idleUsage.user + idleUsage.system);
  console.log(
    `40-mode bank: ${audioPerCpuSecond.toFixed(1)}× active, ${idleAudioPerCpuSecond.toFixed(1)}× idle`
  );
  expect(audioPerCpuSecond).toBeGreaterThan(10);
  expect(idleAudioPerCpuSecond).toBeGreaterThan(10);
  expect(idle.every(sample => sample === 0)).toBe(true);
});
