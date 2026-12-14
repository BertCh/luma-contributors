// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createViolinString} from '../../src/physical-synthesis/bowed-instruments';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {
  getInteractionExciterKind,
  INTERACTION_FIELD as FIELD,
  type InteractionStateVoice
} from '../../src/physical-synthesis/interaction-state';
import {createSoundboardModel, PianoString} from '../../src/physical-synthesis/piano-string';
import type {StringPhysicalProperties} from '../../src/physical-synthesis/string-physics';
import {WaveguideString} from '../../src/physical-synthesis/waveguide-string';

const SAMPLE_RATE = 48000;
const STRING: StringPhysicalProperties = {
  length: 0.6,
  tension: 72,
  linearDensity: 0.002,
  diameter: 0.0005,
  youngsModulus: 0,
  frequencyIndependentDecayRate: 0,
  frequencyDependentDecayCoefficient: 0
};
const HAMMER = {mass: 0.009, stiffness: 2e9, exponent: 2.5};
const PLUCK = {time: 0, kind: 'pluck', position: 0.3125, force: 2} as const;
const BOW = {time: 0, kind: 'bow', position: 0.1, velocity: 0.2} as const;
const STRIKE = {time: 0, kind: 'hammer', position: 0.118, velocity: 3} as const;

test('pluck frames show the rounded static triangle, zero initial velocity and its half-period reflection', () => {
  const width = 0.05;
  const voice = new WaveguideString(STRING, {pluckWidth: width, pickupPosition: 1});
  const layout = voice.enableInteractionState({profilePointCount: 65});
  const target = new Float32Array(layout.frameLength + 3).fill(99);
  const frame = target.subarray(2, 2 + layout.frameLength);
  const peak =
    (PLUCK.force * STRING.length * PLUCK.position * (1 - PLUCK.position)) / STRING.tension;
  const triangle = (position: number) =>
    Math.min(position / PLUCK.position, (1 - position) / (1 - PLUCK.position));
  // Integrate the raised-cosine contact footprint independently of the synthesis formula.
  const smooth = (position: number) => {
    let smoothed = 0;
    for (let sample = 0; sample < 256; sample++) {
      const fraction = (sample + 0.5) / 256 - 0.5;
      smoothed += triangle(position - width * fraction) * (1 + Math.cos(2 * Math.PI * fraction));
    }
    return smoothed / 256;
  };
  const peakScale = peak / smooth(PLUCK.position);
  const periodSamples = SAMPLE_RATE / voice.fundamental;
  const output = new Float32Array(Math.round(periodSamples / 2));
  const write = () => voice.writeInteractionState(target, 2);
  const shapeError = (reflected: boolean) => {
    let worst = 0;
    for (let point = 0; point < layout.displacementCount; point++) {
      const fraction = layout.profilePositions[point];
      const expected =
        fraction === 0 || fraction === 1
          ? 0
          : peakScale * (reflected ? -smooth(fraction) : smooth(1 - fraction));
      worst = Math.max(worst, Math.abs(frame[layout.displacementOffset + point] - expected) / peak);
    }
    return worst;
  };
  voice.excite(PLUCK);
  write();
  const initialError = shapeError(false);
  expect(initialError).toBeLessThan(0.01);
  expect(Math.max(...frame.subarray(layout.velocityOffset).map(Math.abs))).toBeLessThan(1e-7);
  expect(getInteractionExciterKind(frame)).toBe('pluck');
  expect(frame[FIELD.CONTACT_POSITION]).toBe(1 - PLUCK.position);
  expect(frame[FIELD.CONTACT_POINT_X]).toBeCloseTo((1 - PLUCK.position) * STRING.length, 7);
  expect(frame[FIELD.EXCITER_POSITION]).toBeCloseTo(peak, 5);
  expect(frame[FIELD.ELEMENT_DISPLACEMENT]).toBeCloseTo(peak, 5);
  expect(frame[FIELD.CONTACT]).toBe(0);
  expect(frame[FIELD.CONTACT_FRACTION]).toBe(0);
  expect(frame[FIELD.NORMAL_FORCE]).toBe(0);
  expect(frame[FIELD.PEAK_NORMAL_FORCE]).toBe(0);
  expect(target[1]).toBe(99);
  expect(target.at(-1)).toBe(99);
  voice.renderBlock(output, 0, 1);
  write();
  const firstSampleError = shapeError(false);
  expect(firstSampleError).toBeLessThan(0.01);
  expect(frame[FIELD.BRIDGE_FORCE] * 0.05).toBeCloseTo(output[0], 7);
  voice.renderBlock(output, 1, output.length - 1);
  write();
  const reflectionError = shapeError(true);
  console.log('Pluck relative profile errors', initialError, firstSampleError, reflectionError);
  expect(reflectionError).toBeLessThan(0.03);
});

test('a waveguide strike keeps the pluck layout and initially changes velocity only', () => {
  const voice = new WaveguideString(STRING);
  const layout = voice.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const velocity = 0.4;
  voice.excite({time: 0, kind: 'strike', position: PLUCK.position, velocity});
  voice.writeInteractionState(frame, 0);
  expect(getInteractionExciterKind(frame)).toBe('pluck');
  expect(frame[FIELD.CONTACT]).toBe(0);
  expect(frame[FIELD.CONTACT_POSITION]).toBe(1 - PLUCK.position);
  expect(frame[FIELD.EXCITER_POSITION]).toBe(0);
  expect(
    frame.subarray(layout.displacementOffset, layout.velocityOffset).every(value => value === 0)
  ).toBe(true);
  // The discrete derivative averages the raised-cosine peak across one rail cell.
  expect(Math.abs(frame[FIELD.ELEMENT_VELOCITY] / velocity - 1)).toBeLessThan(0.03);
});

test('bowed displacement has a periodic Helmholtz corner and the expected stick fraction', () => {
  const bowPosition = 0.12;
  const {voice, targetFrequency, defaultBowForce} = createViolinString('A', {
    body: false,
    bowPosition
  });
  const layout = voice.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const profile = frame.subarray(layout.displacementOffset, layout.velocityOffset);
  const steady = new Float32Array(Math.round(0.3 * SAMPLE_RATE));
  const output = new Float32Array(4);
  // A firm stroke slightly above the geometric midpoint of the Schelleng range.
  voice.excite({...BOW, position: bowPosition, pressure: 1.25 * defaultBowForce});
  voice.renderBlock(steady, 0, steady.length);
  const corners: number[] = [];
  const expectedLag = SAMPLE_RATE / (4 * targetFrequency);
  const periodCount = 24;
  const frames = Math.ceil(periodCount * expectedLag);
  const sticksByPeriod = new Float64Array(periodCount);
  const observationsByPeriod = new Float64Array(periodCount);
  let goodFits = 0;
  let sticks = 0;
  let worstRelativeVelocity = 0;
  for (let snapshot = 0; snapshot < frames; snapshot++) {
    voice.renderBlock(output, 0, 4);
    voice.writeInteractionState(frame, 0);
    const peak = Math.max(...profile.map(Math.abs));
    const [corner, residual] = fitCorner(layout.profilePositions, profile);
    goodFits += Number(residual < 0.05 * peak);
    corners.push(corner);
    const period = Math.floor(snapshot / expectedLag);
    observationsByPeriod[period]++;
    if (frame[FIELD.STICKING]) {
      sticks++;
      sticksByPeriod[period]++;
      worstRelativeVelocity = Math.max(
        worstRelativeVelocity,
        Math.abs(frame[FIELD.RELATIVE_VELOCITY])
      );
    }
  }
  const lag = estimateCornerPeriod(corners, expectedLag);
  const fitFraction = goodFits / frames;
  const periodError = Math.abs(lag / expectedLag - 1);
  const stickFraction = sticks / frames;
  let maximumStickFractionError = 0;
  for (let period = 0; period < periodCount; period++) {
    maximumStickFractionError = Math.max(
      maximumStickFractionError,
      Math.abs(sticksByPeriod[period] / observationsByPeriod[period] - (1 - bowPosition))
    );
  }
  console.log(
    'Bowed corner fit, relative period error, stick fraction, maximum fraction error and slip during stick',
    fitFraction,
    periodError,
    stickFraction,
    maximumStickFractionError,
    worstRelativeVelocity
  );
  expect(fitFraction).toBeGreaterThanOrEqual(0.9);
  expect(periodError).toBeLessThan(0.01);
  expect(maximumStickFractionError).toBeLessThan(0.05);
  expect(worstRelativeVelocity).toBeLessThan(1e-7);
});

function fitCorner(positions: Float32Array, profile: Float32Array): [number, number] {
  let bestCorner = 0;
  let lowestResidual = Infinity;
  for (let candidate = 1; candidate < 4 * (positions.length - 1); candidate++) {
    const corner = candidate / (4 * (positions.length - 1));
    // For a pinned string the two segments share one fitted height at the corner.
    let innerProduct = 0;
    let squareSum = 0;
    let profileSquareSum = 0;
    for (let point = 1; point < positions.length - 1; point++) {
      const position = positions[point];
      const basis = Math.min(position / corner, (1 - position) / (1 - corner));
      innerProduct += basis * profile[point];
      squareSum += basis * basis;
      profileSquareSum += profile[point] ** 2;
    }
    const residual = Math.sqrt(
      Math.max(0, profileSquareSum - innerProduct ** 2 / squareSum) / positions.length
    );
    if (residual < lowestResidual) {
      bestCorner = corner;
      lowestResidual = residual;
    }
  }
  return [bestCorner, lowestResidual];
}

function estimateCornerPeriod(corners: number[], expectedLag: number): number {
  const mean = corners.reduce((sum, corner) => sum + corner, 0) / corners.length;
  const correlation = (lag: number) => {
    let numerator = 0;
    let earlierEnergy = 0;
    let laterEnergy = 0;
    for (let index = lag; index < corners.length; index++) {
      const earlier = corners[index - lag] - mean;
      const later = corners[index] - mean;
      numerator += earlier * later;
      earlierEnergy += earlier ** 2;
      laterEnergy += later ** 2;
    }
    return numerator / Math.sqrt(earlierEnergy * laterEnergy);
  };
  let maximum = -Infinity;
  let bestLag = 0;
  for (let lag = Math.floor(0.8 * expectedLag); lag <= Math.ceil(1.2 * expectedLag); lag++) {
    const correlationValue = correlation(lag);
    if (correlationValue > maximum) {
      maximum = correlationValue;
      bestLag = lag;
    }
  }
  const lower = correlation(bestLag - 1);
  const upper = correlation(bestLag + 1);
  return bestLag + (0.5 * (lower - upper)) / (lower - 2 * maximum + upper);
}

test('bow friction uses the junction velocity jump and reports the normal-force envelope', () => {
  const {voice, properties} = createViolinString('G', {body: false});
  const layout = voice.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const output = new Float32Array(1);
  const pressure = voice.defaultBowForce;
  const impedance = Math.sqrt(properties.tension * properties.linearDensity);
  voice.excite({...BOW, pressure});
  let forceError = 0;
  let normalError = 0;
  let travel = 0;
  for (let sample = 0; sample < 16000; sample++) {
    // Read the incident rails before their write indices advance. No friction state is used.
    const freeVelocity =
      voice['fromBridge'].read(voice['fromBridgeDelay'] - 1) +
      voice['fromNut'].readInterpolated(voice['nutDelay'] - 1);
    output[0] = 0;
    voice.renderBlock(output, 0, 1);
    voice.writeInteractionState(frame, 0);
    forceError = Math.max(
      forceError,
      Math.abs(
        frame[FIELD.TANGENTIAL_FORCE] - 2 * impedance * (voice.bowPointVelocity - freeVelocity)
      )
    );
    normalError = Math.max(
      normalError,
      Math.abs(
        frame[FIELD.NORMAL_FORCE] - pressure * -Math.expm1(-(sample + 1) / (0.02 * SAMPLE_RATE))
      )
    );
    travel += frame[FIELD.EXCITER_VELOCITY] / SAMPLE_RATE;
  }
  console.log('Bow maximum tangential and normal force errors (N)', forceError, normalError);
  expect(forceError).toBeLessThan(1e-7);
  expect(normalError).toBeLessThan(1e-7);
  expect(frame[FIELD.EXCITER_POSITION]).toBeCloseTo(travel, 7);
  expect(frame[FIELD.CONTACT]).toBe(1);
  expect(frame[FIELD.CONTACT_FRACTION]).toBe(1);
  expect(frame[FIELD.PEAK_NORMAL_FORCE]).toBe(frame[FIELD.NORMAL_FORCE]);
  expect(frame[FIELD.ELEMENT_VELOCITY]).toBeCloseTo(voice.bowPointVelocity, 7);
  expect(frame[FIELD.BRIDGE_FORCE]).toBe(output[0]);

  voice.reset();
  voice.excite(PLUCK);
  voice.writeInteractionState(frame, 0);
  expect(getInteractionExciterKind(frame)).toBe('bow');
  expect(frame[FIELD.CONTACT]).toBe(0);
  expect(frame[FIELD.CONTACT_POSITION]).toBe(1 - PLUCK.position);
  const staticPeak =
    (PLUCK.force * properties.length * PLUCK.position * (1 - PLUCK.position)) / properties.tension;
  expect(Math.abs(frame[FIELD.EXCITER_POSITION] / staticPeak - 1)).toBeLessThan(0.01);
});

test('piano hammer force sums the unison compression law and conserves the hammer impulse', () => {
  const blowDistance = 0.042;
  const createVoice = () =>
    new PianoString([STRING, STRING], {
      sampleRate: SAMPLE_RATE,
      hammer: HAMMER,
      detuneCents: [-2, 2],
      soundboard: createSoundboardModel({modeCount: 4}),
      hammerBlowDistance: blowDistance
    });
  const voice = createVoice();
  const layout = voice.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const output = new Float32Array(1);
  const modes = new Float32Array(voice.modeCount);
  const {partialsPerString} = voice.getStringModeLayout();
  voice.excite(STRIKE);
  voice.writeInteractionState(frame, 0);
  expect(frame[FIELD.EXCITER_VELOCITY]).toBe(-STRIKE.velocity);
  expect(frame[FIELD.EXCITER_POSITION]).toBe(0);
  expect(frame[FIELD.CONTACT_POSITION]).toBeCloseTo(1 - STRIKE.position, 7);
  let impulse = 0;
  let contactSamples = 0;
  let forceError = 0;
  let peakForce = 0;
  let reportedPeak = 0;
  let rebound = 0;
  let separationSample = 0;
  const motionBefore = new Float32Array(voice.modeCount);
  for (let sample = 0; sample < SAMPLE_RATE / 20; sample++) {
    voice.getModalAmplitudes(modes);
    let expectedForce = 0;
    let maximumCompression = 0;
    let offset = 0;
    for (const partialCount of partialsPerString) {
      let displacement = 0;
      for (let partial = 1; partial <= partialCount; partial++) {
        displacement += modes[offset++] * Math.sin(partial * Math.PI * STRIKE.position);
      }
      const compression = Math.max(0, -frame[FIELD.EXCITER_POSITION] - displacement);
      maximumCompression = Math.max(maximumCompression, compression);
      expectedForce += HAMMER.stiffness * compression ** HAMMER.exponent;
    }
    voice.renderBlock(output, 0, 1);
    voice.writeInteractionState(frame, 0);
    if (frame[FIELD.CONTACT]) {
      contactSamples++;
      impulse += frame[FIELD.NORMAL_FORCE] / SAMPLE_RATE;
      forceError = Math.max(forceError, Math.abs(frame[FIELD.NORMAL_FORCE] - expectedForce));
      peakForce = Math.max(peakForce, expectedForce);
      reportedPeak = Math.max(reportedPeak, frame[FIELD.NORMAL_FORCE]);
      expect(frame[FIELD.COMPRESSION]).toBeCloseTo(maximumCompression, 8);
      expect(frame[FIELD.PEAK_NORMAL_FORCE]).toBe(frame[FIELD.NORMAL_FORCE]);
    } else if (contactSamples > 0) {
      rebound = frame[FIELD.EXCITER_VELOCITY];
      separationSample = sample;
      motionBefore.set(modes);
      break;
    }
  }
  const expectedImpulse = HAMMER.mass * (STRIKE.velocity + rebound);
  const momentumError = Math.abs(impulse / expectedImpulse - 1);
  console.log(
    'Piano hammer relative force and impulse errors',
    forceError / peakForce,
    momentumError
  );
  expect(peakForce).toBeGreaterThan(1);
  expect(forceError / peakForce).toBeLessThan(1e-5);
  expect(rebound).toBeGreaterThan(0);
  expect(momentumError).toBeLessThan(0.01);
  expect(contactSamples / SAMPLE_RATE).toBeCloseTo(voice.lastContactDuration, 10);
  expect(layout.bodyModeCount).toBe(4);
  voice.getModalAmplitudes(modes);
  const boardStart = partialsPerString.reduce((sum, count) => sum + count, 0);
  expect(modes.subarray(boardStart).some(Boolean)).toBe(true);
  for (let board = 0; board < layout.bodyModeCount; board++) {
    const mode = boardStart + board;
    expect(frame[layout.bodyDisplacementOffset + board]).toBe(modes[mode]);
    expect(frame[layout.bodyVelocityOffset + board]).toBeCloseTo(
      (modes[mode] - motionBefore[mode]) * SAMPLE_RATE,
      7
    );
  }
  for (let point = 0; point < layout.displacementCount; point++) {
    const positionFromNut = 1 - layout.profilePositions[point];
    let displacement = 0;
    let velocity = 0;
    let velocityRounding = 0;
    for (let mode = 0; mode < partialsPerString[0]; mode++) {
      const shape = Math.sin((mode + 1) * Math.PI * positionFromNut);
      displacement += shape * modes[mode];
      velocity += shape * (modes[mode] - motionBefore[mode]) * SAMPLE_RATE;
      velocityRounding += Math.abs(shape) * (Math.abs(modes[mode]) + Math.abs(motionBefore[mode]));
    }
    expect(frame[layout.displacementOffset + point]).toBeCloseTo(displacement, 9);
    // The modal snapshots are rounded to Float32 before differencing in this reference.
    // Account for each input rounding and the final Float32 velocity output.
    const roundingBound = (velocityRounding * SAMPLE_RATE + Math.abs(velocity)) * 2 ** -23;
    expect(Math.abs(frame[layout.velocityOffset + point] - velocity)).toBeLessThan(
      roundingBound + 1e-12
    );
  }
  voice.renderBlock(new Float32Array(SAMPLE_RATE), 0, SAMPLE_RATE);
  voice.writeInteractionState(frame, 0);
  expect(frame[FIELD.EXCITER_POSITION]).toBeCloseTo(blowDistance, 7);
  expect(frame[FIELD.EXCITER_VELOCITY]).toBe(0);

  const blockVoice = createVoice();
  blockVoice.enableInteractionState();
  blockVoice.excite(STRIKE);
  const block = new Float32Array(128 * Math.ceil((separationSample + 1) / 128));
  blockVoice.renderBlock(block, 0, block.length);
  blockVoice.writeInteractionState(frame, 0);
  expect(frame[FIELD.CONTACT]).toBe(0);
  expect(frame[FIELD.CONTACT_FRACTION]).toBe(Math.fround(contactSamples / block.length));
  expect(frame[FIELD.PEAK_NORMAL_FORCE]).toBe(reportedPeak);
  blockVoice.writeInteractionState(frame, 0);
  expect(frame[FIELD.CONTACT_FRACTION]).toBe(0);
  expect(frame[FIELD.PEAK_NORMAL_FORCE]).toBe(0);
});

test('piano adds the projected point-dashpot decay only after key release', () => {
  const duration = 0.2;
  const resistance = 0.06;
  const damperPosition = 0.28;
  const create = () =>
    new PianoString([STRING], {
      sampleRate: SAMPLE_RATE,
      hammer: HAMMER,
      bridgeConductance: 0,
      soundboard: false,
      maxPartialCount: 2,
      damperResistance: resistance,
      damperPosition
    });
  const undamped = create();
  const damped = create();
  const layout = damped.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const release = duration * SAMPLE_RATE;
  const output = new Float32Array(SAMPLE_RATE);
  const reference = new Float32Array(release);
  undamped.excite(STRIKE);
  damped.excite({...STRIKE, duration});
  undamped.renderBlock(reference, 0, release);
  damped.renderBlock(output, 0, release);
  expect(output.slice(0, release)).toEqual(reference);
  damped.writeInteractionState(frame, 0);
  expect(frame[FIELD.DAMPER]).toBe(0);
  damped.renderBlock(output, release, 720);
  damped.writeInteractionState(frame, 0);
  expect(frame[FIELD.DAMPER]).toBeCloseTo(0.5, 2);

  const firstWindow = 12000;
  const windowLength = 2400;
  const windowSpacing = 9600;
  damped.renderBlock(output, release + 720, firstWindow - release - 720);
  damped.writeInteractionState(frame, 0);
  expect(frame[FIELD.DAMPER]).toBe(1);
  const modes = new Float32Array(damped.modeCount);
  const measureWindow = (start: number) => {
    const power = new Float64Array(2);
    for (let sample = start; sample < start + windowLength; sample++) {
      damped.renderBlock(output, sample, 1);
      damped.getModalAmplitudes(modes);
      for (let partial = 0; partial < power.length; partial++) {
        power[partial] += modes[partial] ** 2;
      }
    }
    return power;
  };
  const early = measureWindow(firstWindow);
  damped.renderBlock(output, firstWindow + windowLength, windowSpacing - windowLength);
  const late = measureWindow(firstWindow + windowSpacing);
  for (let partial = 1; partial <= 2; partial++) {
    const measured =
      (0.5 * Math.log(early[partial - 1] / late[partial - 1]) * SAMPLE_RATE) / windowSpacing;
    const expected =
      (resistance * Math.sin(partial * Math.PI * damperPosition) ** 2) /
      (STRING.linearDensity * STRING.length);
    console.log('Piano damper decay (1/s), measured and projected', partial, measured, expected);
    expect(Math.abs(measured / expected - 1)).toBeLessThan(0.1);
  }
  damped.excite(STRIKE);
  damped.writeInteractionState(frame, 0);
  expect(frame[FIELD.DAMPER]).toBe(0);
});

const STRING_CASES: [string, () => InteractionStateVoice, ExcitationEvent][] = [
  ['waveguide', () => new WaveguideString(STRING), PLUCK],
  ['bowed', () => createViolinString('G', {body: false}).voice, BOW],
  [
    'piano',
    () => new PianoString([STRING, STRING], {sampleRate: SAMPLE_RATE, hammer: HAMMER}),
    STRIKE
  ]
];

test.each(
  STRING_CASES
)('%s capture preserves audio and stays within the render budget', (name, createVoice, event) => {
  const baseline = createVoice();
  const captured = createVoice();
  const layout = captured.enableInteractionState();
  expect(layout.displacementCount).toBe(33);
  const frame = new Float32Array(layout.frameLength);
  const blockSize = 128;
  const blockCount = 3072;
  const output = new Float32Array(blockSize * blockCount);
  const run = (voice: InteractionStateVoice, capture: boolean) => {
    output.fill(0);
    voice.reset();
    voice.excite(event);
    const start = performance.now();
    for (let block = 0; block < blockCount; block++) {
      voice.renderBlock(output, block * blockSize, blockSize);
      if (capture) {
        voice.writeInteractionState(frame, 0);
      }
    }
    return performance.now() - start;
  };
  run(baseline, false);
  const reference = output.slice();
  run(captured, true);
  expect(output).toEqual(reference);
  let baselineTime = Infinity;
  let captureTime = Infinity;
  for (let attempt = 0; attempt < 5; attempt++) {
    baselineTime = Math.min(baselineTime, run(baseline, false));
    captureTime = Math.min(captureTime, run(captured, true));
  }
  const speed = (1000 * output.length) / (SAMPLE_RATE * captureTime);
  const overhead = captureTime / baselineTime - 1;
  console.log(
    name,
    'baseline and capture speed (× real time), capture overhead',
    (1000 * output.length) / (SAMPLE_RATE * baselineTime),
    speed,
    overhead
  );
  expect(speed).toBeGreaterThan(1);
  expect(overhead).toBeLessThan(0.25);
});
