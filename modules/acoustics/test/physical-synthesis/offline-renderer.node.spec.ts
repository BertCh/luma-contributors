// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  ExcitationEvent,
  InstrumentVoice
} from '@luma-contributors/acoustics/physical-synthesis';
import {renderOffline} from '@luma-contributors/acoustics/physical-synthesis';
import {expect, test} from 'vitest';
import {
  ChunkedRenderer,
  renderOfflineWithModalFrames
} from '../../src/physical-synthesis/offline-renderer';
import {createMarimbaBar} from '../../src/physical-synthesis/percussion-instruments';
import {createHarpString} from '../../src/physical-synthesis/string-instruments';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency
} from '../../src/signal-processing/index';
import {measureDecayTime} from './signal-analysis-helpers';

/** Damped sinusoid voice used to validate the renderer and the analysis helpers. */
class DampedSineVoice implements InstrumentVoice {
  private phase = 0;
  private amplitude = 0;
  constructor(
    readonly sampleRate: number,
    private readonly frequency: number,
    private readonly decayRate: number,
    readonly modeCount = 1
  ) {}
  excite(event: ExcitationEvent): void {
    this.amplitude += event.force ?? 1;
  }
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const decay = Math.exp(-this.decayRate / this.sampleRate);
    for (let frame = 0; frame < frameCount; frame++) {
      output[frameOffset + frame] += this.amplitude * Math.sin(this.phase);
      this.phase += (2 * Math.PI * this.frequency) / this.sampleRate;
      this.amplitude *= decay;
    }
  }
  getModalAmplitudes(target: Float32Array): void {
    for (let modeIndex = 0; modeIndex < this.modeCount; modeIndex++) {
      target[modeIndex] = this.amplitude / (modeIndex + 1);
    }
  }
  reset(): void {
    this.phase = 0;
    this.amplitude = 0;
  }
}

test('renderOffline applies events at their sample frame', () => {
  const voice = new DampedSineVoice(48000, 1000, 0);
  const output = renderOffline(voice, [{time: 0.01, kind: 'strike', position: 0}], 0.02, 48000);
  expect(output.length).toBe(960);
  expect(output.subarray(0, 480).every(value => value === 0)).toBe(true);
  expect(Math.abs(output[481])).toBeGreaterThan(0);
});

test('renderOffline rejects a mismatched sample rate', () => {
  expect(() => renderOffline(new DampedSineVoice(48000, 100, 0), [], 1, 44100)).toThrow();
});

test('analysis helpers recover frequency and T60 of a damped sinusoid', () => {
  const frequency = 261.6256;
  const decayTime = 1.5;
  const voice = new DampedSineVoice(48000, frequency, Math.log(1000) / decayTime);
  const output = renderOffline(voice, [{time: 0, kind: 'strike', position: 0}], 2, 48000);
  const measured = estimateFundamentalFrequency(output, 48000);
  expect(Math.abs(convertFrequencyRatioToCents(measured, frequency))).toBeLessThan(0.5);
  const shortFramePitch = estimateFundamentalFrequency(output.subarray(0, 48000), 48000, {
    minimumFrequency: 50,
    maximumFrequency: 1000
  });
  expect(Math.abs(convertFrequencyRatioToCents(shortFramePitch, frequency))).toBeLessThan(2);
  expect(measureDecayTime(output, 48000)).toBeCloseTo(decayTime, 1);
});

const SAMPLE_RATE = 48000;

test('samples modal coordinates at the end of each complete 128-sample period', () => {
  const durationFrames = 399;
  const events: ExcitationEvent[] = [
    {time: 128 / SAMPLE_RATE, kind: 'strike', position: 0, force: 2},
    {time: 0, kind: 'strike', position: 0},
    {time: 17.4 / SAMPLE_RATE, kind: 'strike', position: 0}
  ];
  const voice = new DampedSineVoice(SAMPLE_RATE, 1000, 17, 2);
  const expectedAudio = new Float32Array(durationFrames);
  const expectedModalFrames = new Float32Array(3 * voice.modeCount);
  const modalRow = new Float32Array(voice.modeCount);
  for (let frame = 0; frame < durationFrames; frame++) {
    for (const event of events) {
      if (Math.round(event.time * SAMPLE_RATE) === frame) {
        voice.excite(event);
      }
    }
    voice.renderBlock(expectedAudio, frame, 1);
    if ((frame + 1) % 128 === 0) {
      voice.getModalAmplitudes(modalRow);
      expectedModalFrames.set(modalRow, ((frame + 1) / 128 - 1) * voice.modeCount);
    }
  }

  voice.reset();
  const result = renderOfflineWithModalFrames(
    voice,
    events,
    durationFrames / SAMPLE_RATE,
    SAMPLE_RATE
  );
  expect(result.modeCount).toBe(2);
  expect(result.frameCount).toBe(3);
  expect(result.animationFrameRate).toBe(375);
  expect(result.modalFrames).toEqual(expectedModalFrames);
  expect(result.audio).toEqual(expectedAudio);
  expectStandaloneArray(result.audio);
  expectStandaloneArray(result.modalFrames);
});

test.each([
  {instrument: 'marimba', createVoice: () => createMarimbaBar(84).voice, kind: 'strike'},
  {instrument: 'harp', createVoice: () => createHarpString(60).voice, kind: 'pluck'}
] as const)('renders chunked and offline $instrument bit-identically', ({createVoice, kind}) => {
  const chunkFrames = 17 * 127;
  const durationFrames = 63 * chunkFrames + 91;
  const options = {animationFrameRate: 378, chunkSeconds: (chunkFrames - 45) / SAMPLE_RATE};
  const events: ExcitationEvent[] = [
    0,
    chunkFrames - 1,
    chunkFrames,
    chunkFrames + 1,
    3 * chunkFrames,
    53 * chunkFrames
  ].map(frame => ({time: frame / SAMPLE_RATE, kind, position: 0.31}));
  const expected = renderOfflineWithModalFrames(
    createVoice(),
    events,
    durationFrames / SAMPLE_RATE,
    SAMPLE_RATE,
    options
  );
  const renderer = new ChunkedRenderer(createVoice(), events, {
    ...options,
    sampleRate: SAMPLE_RATE,
    durationSeconds: durationFrames / SAMPLE_RATE
  });
  const audio = new Float32Array(expected.audio.length);
  const modalFrames = new Float32Array(expected.modalFrames.length);
  expect(expected.animationFrameRate).toBe(SAMPLE_RATE / 127);
  expect(renderer.isFinished).toBe(false);
  let audioOffset = 0;
  let modalOffset = 0;
  for (let chunk = renderer.renderNextChunk(); chunk; chunk = renderer.renderNextChunk()) {
    expect(chunk.startTime).toBe(audioOffset / SAMPLE_RATE);
    expect(chunk.audio.length).toBe(Math.min(chunkFrames, durationFrames - audioOffset));
    expect(chunk.modalFrames.length).toBe(chunk.frameCount * expected.modeCount);
    expectStandaloneArray(chunk.audio);
    expectStandaloneArray(chunk.modalFrames);
    const transferred = structuredClone(chunk, {
      transfer: [chunk.audio.buffer, chunk.modalFrames.buffer]
    });
    audio.set(transferred.audio, audioOffset);
    modalFrames.set(transferred.modalFrames, modalOffset);
    audioOffset += transferred.audio.length;
    modalOffset += transferred.modalFrames.length;
  }
  expect(renderer.isFinished).toBe(true);
  expect(renderer.renderedSeconds).toBe(durationFrames / SAMPLE_RATE);
  expect(audioOffset).toBe(expected.audio.length);
  expect(modalOffset).toBe(expected.modalFrames.length);
  expect(new Uint32Array(audio.buffer)).toEqual(new Uint32Array(expected.audio.buffer));
  expect(new Uint32Array(modalFrames.buffer)).toEqual(new Uint32Array(expected.modalFrames.buffer));
});

test('applies late events at the current frame and retains future events across chunks', () => {
  const voice = new DampedSineVoice(SAMPLE_RATE, 1000, 0);
  const renderer = new ChunkedRenderer(
    voice,
    [{time: 20 / SAMPLE_RATE, kind: 'strike', position: 0}],
    {
      sampleRate: SAMPLE_RATE,
      framePeriodFrames: 8,
      chunkSeconds: 8 / SAMPLE_RATE
    }
  );
  expect(renderer.renderNextChunk()?.modalFrames).toEqual(new Float32Array([0]));
  renderer.addEvents([
    {time: 0, kind: 'strike', position: 0, force: 2},
    {time: 25 / SAMPLE_RATE, kind: 'strike', position: 0, force: 4}
  ]);
  expect(renderer.renderNextChunk()?.modalFrames).toEqual(new Float32Array([2]));
  expect(renderer.renderNextChunk()?.modalFrames).toEqual(new Float32Array([3]));
  expect(renderer.renderNextChunk()?.modalFrames).toEqual(new Float32Array([7]));
  expect(renderer.isFinished).toBe(false);
  expect(renderer.renderedSeconds).toBe(32 / SAMPLE_RATE);
});

function expectStandaloneArray(array: Float32Array): void {
  expect(array.byteOffset).toBe(0);
  expect(array.buffer.byteLength).toBe(array.byteLength);
}
