// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {ClarinetVoice, CLARINET_BORE_RADIUS} from '../../src/physical-synthesis/clarinet-voice';
import {FluteVoice, FLUTE_BORE_RADIUS} from '../../src/physical-synthesis/flute-voice';
import {
  getInteractionExciterKind,
  INTERACTION_FIELD as FIELD,
  type InteractionStateVoice
} from '../../src/physical-synthesis/interaction-state';
import {AIR_DENSITY} from '../../src/physical-synthesis/tuning';
import {
  computeBoreImpedance,
  OpenEndReflection,
  WindBore,
  solveClarinetBoreLength,
  solveFluteBoreLength
} from '../../src/physical-synthesis/wind-physics';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency
} from '../../src/signal-processing/peak-picking';

const SAMPLE_RATE = 48000;
const FREQUENCY = 440;
const REED_REST_OPENING = 0.0004;
const REED_WIDTH = 0.012;
const CLOSING_PRESSURE = 1.4e7 * REED_REST_OPENING;

test('bore sampling interpolates pressure and axial flow at nonuniform fractions', () => {
  const radius = CLARINET_BORE_RADIUS;
  const reflection = new OpenEndReflection(FREQUENCY, SAMPLE_RATE, radius, 0);
  const bore = new WindBore(FREQUENCY, SAMPLE_RATE, radius, reflection, 0, 1, 1, 4);
  const forwardDelay = bore['forwardTap'] + 1;
  const positions = new Float32Array([0, 0.5 / forwardDelay, 1.5 / forwardDelay, 1]);
  const target = new Float32Array(10).fill(99);
  bore.process(2);
  bore.process(4);
  bore.process(8);
  // The wavefront has yet to reach the far end. With p⁻ = 0, U = p/Z throughout.
  bore.writePressureAndFlowProfile(target, 1, 6, positions);
  const expected = [8, 6, 3, 0];
  const impedance = computeBoreImpedance(radius);
  for (let point = 0; point < expected.length; point++) {
    expect(target[1 + point]).toBeCloseTo(expected[point], 6);
    expect(target[6 + point] * impedance).toBeCloseTo(expected[point], 6);
  }
  expect(target[0]).toBe(99);
  expect(target[5]).toBe(99);
});

test('clarinet reed and bore agree with the coupled Bernoulli pressure and flow solution', () => {
  const voice = new ClarinetVoice(solveClarinetBoreLength(261.6256, CLARINET_BORE_RADIUS));
  const layout = voice.enableInteractionState({profilePointCount: 21});
  const frame = new Float32Array(layout.frameLength);
  const output = new Float32Array(128);
  const profile = frame.subarray(layout.displacementOffset, layout.velocityOffset);
  const peak = new Float64Array(layout.displacementCount);
  const impedance = computeBoreImpedance(CLARINET_BORE_RADIUS);
  const pressure = voice.computeThresholdPressure() * 1.06;
  voice.excite({time: 0, kind: 'breath', position: 0, pressure});
  for (let block = 0; block < 300; block++) {
    voice.renderBlock(output, 0, output.length);
  }
  let sumFlow = 0;
  let sumDrop = 0;
  let maximumOpeningError = 0;
  let maximumFlowError = 0;
  let minimumMouthpiecePressure = Infinity;
  let maximumMouthpiecePressure = -Infinity;
  const samples = 4800;
  for (let sample = 0; sample < samples; sample++) {
    voice.renderBlock(output, 0, 1);
    voice.writeInteractionState(frame, 0);
    const drop = frame[FIELD.MOUTH_PRESSURE] - profile[0];
    const opening = frame[FIELD.EXCITER_POSITION];
    const flow = frame[FIELD.VOLUME_FLOW];
    maximumOpeningError = Math.max(
      maximumOpeningError,
      Math.abs(opening - REED_REST_OPENING * Math.max(0, 1 - drop / CLOSING_PRESSURE))
    );
    maximumFlowError = Math.max(
      maximumFlowError,
      Math.abs(
        flow -
          REED_WIDTH * opening * Math.sign(drop) * Math.sqrt((2 * Math.abs(drop)) / AIR_DENSITY)
      ),
      Math.abs(flow - frame[layout.velocityOffset])
    );
    expect(opening).toBeGreaterThan(0);
    expect(opening).toBeLessThanOrEqual(REED_REST_OPENING);
    expect(frame[FIELD.CONTACT]).toBe(0);
    sumDrop += drop;
    sumFlow += flow;
    minimumMouthpiecePressure = Math.min(minimumMouthpiecePressure, profile[0]);
    maximumMouthpiecePressure = Math.max(maximumMouthpiecePressure, profile[0]);
    for (let point = 0; point < peak.length; point++) {
      peak[point] = Math.max(peak[point], Math.abs(profile[point]));
    }
  }
  const meanDrop = sumDrop / samples;
  const meanFlow =
    REED_WIDTH *
    REED_REST_OPENING *
    (1 - meanDrop / CLOSING_PRESSURE) *
    Math.sqrt((2 * meanDrop) / AIR_DENSITY);
  const meanError = Math.abs(sumFlow / samples / meanFlow - 1);
  const nodeRatio = peak[peak.length - 1] / Math.max(...peak);
  console.log(
    'Clarinet opening error (m), flow error (m³/s), relative mean flow error and bell node ratio',
    maximumOpeningError,
    maximumFlowError,
    meanError,
    nodeRatio
  );
  expect(getInteractionExciterKind(frame)).toBe('reed');
  expect(maximumOpeningError).toBeLessThan(1e-9);
  expect(maximumFlowError).toBeLessThan(1e-9);
  expect(meanError).toBeLessThan(0.1);
  // Profile regression: with radiation inertance, the physical ends sit inside
  // the extrapolated pressure nodes. The driven, broadband boundary pressure is
  // about 0.155 of the maximum. A closed-end pressure antinode would be near 1.
  expect(nodeRatio).toBeLessThan(0.2);
  expect(maximumMouthpiecePressure - minimumMouthpiecePressure).toBeGreaterThan(100);

  voice.excite({time: 0, kind: 'breath', position: 0, pressure: 1.5 * CLOSING_PRESSURE});
  let beats = 0;
  for (let sample = 0; sample < 4800; sample++) {
    voice.renderBlock(output, 0, 1);
    voice.writeInteractionState(frame, 0);
    if (frame[FIELD.CONTACT]) {
      beats++;
      expect(frame[FIELD.MOUTH_PRESSURE] - profile[0]).toBeGreaterThanOrEqual(
        CLOSING_PRESSURE - 0.001
      );
      expect(frame[FIELD.EXCITER_POSITION]).toBe(0);
      expect(frame[FIELD.VOLUME_FLOW]).toBe(0);
      expect(frame[layout.velocityOffset] * impedance).toBeCloseTo(0, 6);
      expect(frame[FIELD.CONTACT_FRACTION]).toBe(1);
    }
  }
  expect(beats).toBeGreaterThan(0);
});

test('flute jet travels at Bernoulli speed and deflects at the sounding frequency', () => {
  const voice = new FluteVoice(solveFluteBoreLength(FREQUENCY, FLUTE_BORE_RADIUS));
  const layout = voice.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const output = new Float32Array(SAMPLE_RATE);
  const profile = frame.subarray(layout.displacementOffset, layout.velocityOffset);
  const pressureEnergy = new Float64Array(layout.displacementCount);
  voice.excite({time: 0, kind: 'breath', position: 0});
  const start = SAMPLE_RATE / 2;
  voice.renderBlock(output, 0, start);
  const jet = new Float32Array(start);
  let maximumSpeedError = 0;
  let maximumFlow = 0;
  for (let sample = start; sample < output.length; sample++) {
    voice.renderBlock(output, sample, 1);
    voice.writeInteractionState(frame, 0);
    jet[sample - start] = frame[FIELD.EXCITER_POSITION];
    maximumSpeedError = Math.max(
      maximumSpeedError,
      Math.abs(
        frame[FIELD.EXCITER_VELOCITY] - Math.sqrt((2 * frame[FIELD.MOUTH_PRESSURE]) / AIR_DENSITY)
      )
    );
    maximumFlow = Math.max(maximumFlow, Math.abs(frame[FIELD.VOLUME_FLOW]));
    for (let point = 0; point < pressureEnergy.length; point++) {
      pressureEnergy[point] += profile[point] ** 2;
    }
  }
  const options = {minimumFrequency: 0.8 * FREQUENCY, maximumFrequency: 1.2 * FREQUENCY};
  const audioFrequency = estimateFundamentalFrequency(output.subarray(start), SAMPLE_RATE, options);
  const jetFrequency = estimateFundamentalFrequency(jet, SAMPLE_RATE, options);
  const frequencyError = Math.abs(convertFrequencyRatioToCents(jetFrequency, audioFrequency));
  const nodeRatio = Math.sqrt(
    Math.max(pressureEnergy[0], pressureEnergy[pressureEnergy.length - 1]) /
      Math.max(...pressureEnergy)
  );
  console.log(
    'Flute jet speed error (m/s), pitch difference (cents) and outer node ratio',
    maximumSpeedError,
    frequencyError,
    nodeRatio
  );
  expect(getInteractionExciterKind(frame)).toBe('jet');
  expect(maximumSpeedError).toBeLessThan(3e-6);
  expect(frequencyError).toBeLessThan(10);
  expect(Math.max(...jet.map(Math.abs))).toBeGreaterThan(1e-6);
  expect(maximumFlow).toBeGreaterThan(0);
  // Profile regression: with radiation inertance, the physical ends sit inside
  // the extrapolated pressure nodes. The driven, broadband boundary pressure is
  // about 0.155 of the maximum. A closed-end pressure antinode would be near 1.
  expect(nodeRatio).toBeLessThan(0.2);
});

const WIND_CASES: [string, () => InteractionStateVoice][] = [
  ['clarinet', () => new ClarinetVoice(solveClarinetBoreLength(FREQUENCY, CLARINET_BORE_RADIUS))],
  ['flute', () => new FluteVoice(solveFluteBoreLength(FREQUENCY, FLUTE_BORE_RADIUS))]
];

test.each(
  WIND_CASES
)('%s capture preserves audio and stays within the render budget', (name, createVoice) => {
  const baseline = createVoice();
  const captured = createVoice();
  const layout = captured.enableInteractionState();
  const frame = new Float32Array(layout.frameLength);
  const blockSize = 128;
  const blockCount = 3072;
  const output = new Float32Array(blockSize * blockCount);
  const run = (voice: InteractionStateVoice, capture: boolean) => {
    output.fill(0);
    voice.reset();
    voice.excite({time: 0, kind: 'breath', position: 0});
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
