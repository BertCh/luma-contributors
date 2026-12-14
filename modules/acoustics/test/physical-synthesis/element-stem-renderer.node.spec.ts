// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {MATERIALS} from '../../src/modal-analysis/materials';
import {
  type ElementStemSource,
  ElementStemRenderer,
  collectElementStemTransferables,
  renderElementStemsOffline
} from '../../src/physical-synthesis/element-stem-renderer';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import type {InstrumentVoice} from '../../src/physical-synthesis/instrument-voice';
import {
  INTERACTION_FIELD,
  type InteractionStateOptions,
  type InteractionStateVoice,
  createInteractionStateLayout,
  createProfilePositions
} from '../../src/physical-synthesis/interaction-state';
import {ModalResonatorBank} from '../../src/physical-synthesis/modal-resonator-bank';
import {ChunkedRenderer, renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {createFreeFreeBarModel} from '../../src/physical-synthesis/percussion-models';

const SAMPLE_RATE = 48000;

class StepVoice implements InstrumentVoice {
  readonly sampleRate = SAMPLE_RATE;
  readonly modeCount = 1;
  protected value = 0;

  excite(event: ExcitationEvent): void {
    this.value += event.force ?? 1;
  }

  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    for (let sampleIndex = frameOffset; sampleIndex < frameOffset + frameCount; sampleIndex++) {
      output[sampleIndex] += this.value;
    }
  }

  getModalAmplitudes(target: Float32Array): void {
    target[0] = this.value;
  }

  reset(): void {
    this.value = 0;
  }
}

class InteractionStepVoice extends StepVoice implements InteractionStateVoice {
  private layout = createInteractionStateLayout({
    exciterKind: 'mallet',
    displacementKind: 'none',
    displacementCount: 0
  });
  enableCount = 0;
  writeCount = 0;

  enableInteractionState(options?: InteractionStateOptions) {
    this.enableCount++;
    if (options?.profilePointCount !== undefined) {
      this.layout = createInteractionStateLayout({
        exciterKind: 'pluck',
        displacementKind: 'string-profile',
        displacementCount: options.profilePointCount,
        profilePositions: createProfilePositions(options.profilePointCount),
        elementLength: 1
      });
    }
    return this.layout;
  }

  writeInteractionState(target: Float32Array, offset: number): void {
    this.writeCount++;
    target[offset + INTERACTION_FIELD.NORMAL_FORCE] = this.value;
  }
}

function createStrike(frame: number, force = 1): ExcitationEvent {
  return {time: frame / SAMPLE_RATE, kind: 'strike', position: 0.31, force};
}

function createBarModel(length = 0.42, modeCount = 3) {
  return createFreeFreeBarModel({
    length,
    width: 0.045,
    thickness: 0.021,
    material: MATERIALS['wood-rosewood'],
    modeCount,
    lengthSegments: 12,
    widthSegments: 2
  });
}

function expectBitIdentical(actual: Float32Array, expected: Float32Array): void {
  expect(actual.byteLength).toBe(expected.byteLength);
  const actualBits = new Uint32Array(actual.buffer, actual.byteOffset, actual.length);
  const expectedBits = new Uint32Array(expected.buffer, expected.byteOffset, expected.length);
  const difference = actualBits.findIndex((value, index) => value !== expectedBits[index]);
  expect(difference).toBe(-1);
}

test('makes independent stems matching renderOffline and sums them sample by sample', () => {
  const durationFrames = 400;
  const durationSeconds = durationFrames / SAMPLE_RATE;
  const firstEvents = [createStrike(151, -1), createStrike(2.49, 2)];
  const secondEvents = [createStrike(2.51, -4), createStrike(128, 8)];
  const chunk = renderElementStemsOffline(
    [
      {elementId: 'first', voice: new StepVoice(), events: firstEvents},
      {elementId: 'second', voice: new StepVoice(), events: secondEvents},
      {elementId: 'silent', voice: new StepVoice()}
    ],
    durationSeconds,
    {sampleRate: SAMPLE_RATE}
  );
  const [first, second, silent] = chunk.stems;
  expectBitIdentical(
    first.audio,
    renderOffline(new StepVoice(), firstEvents, durationSeconds, SAMPLE_RATE)
  );
  expectBitIdentical(
    second.audio,
    renderOffline(new StepVoice(), secondEvents, durationSeconds, SAMPLE_RATE)
  );
  const combined = new Float32Array(durationFrames);
  for (const events of [firstEvents, secondEvents]) {
    const voice = new StepVoice();
    for (let sampleIndex = 0; sampleIndex < durationFrames; sampleIndex++) {
      for (const event of events) {
        if (Math.round(event.time * SAMPLE_RATE) === sampleIndex) {
          voice.excite(event);
        }
      }
      voice.renderBlock(combined, sampleIndex, 1);
    }
  }
  expectBitIdentical(
    Float32Array.from(first.audio, (value, index) => value + second.audio[index]),
    combined
  );
  expect(chunk.frameCount).toBe(3);
  expect(first.interaction).toBeNull();
  expect(first.modalFrames).toBeNull();
  expect([first.peakAmplitude, second.peakAmplitude, silent.peakAmplitude]).toEqual([2, 4, 0]);
});

test('matches manual dynamic bar capture and the existing renderer at sample boundaries', () => {
  const period = 128;
  const frameCount = 5;
  const durationFrames = frameCount * period + 17;
  const durationSeconds = durationFrames / SAMPLE_RATE;
  const model = createBarModel();
  const createVoice = () =>
    new ModalResonatorBank(model, {sampleRate: SAMPLE_RATE, contactModel: 'dynamic'});
  const events = [createStrike(17.49), createStrike(128), createStrike(350)];
  const manualVoice = createVoice();
  const layout = manualVoice.enableInteractionState();
  const expectedFrames = new Float32Array(frameCount * layout.frameLength);
  const manualAudio = new Float32Array(durationFrames);
  let nextEventIndex = 0;
  let renderedFrames = 0;
  for (let rowIndex = 0; rowIndex <= frameCount; rowIndex++) {
    const rowEnd = Math.min((rowIndex + 1) * period, durationFrames);
    while (nextEventIndex < events.length) {
      const event = events[nextEventIndex];
      const eventFrame = Math.round(event.time * SAMPLE_RATE);
      if (eventFrame >= rowEnd) {
        break;
      }
      manualVoice.renderBlock(manualAudio, renderedFrames, eventFrame - renderedFrames);
      manualVoice.excite(event);
      renderedFrames = eventFrame;
      nextEventIndex++;
    }
    manualVoice.renderBlock(manualAudio, renderedFrames, rowEnd - renderedFrames);
    renderedFrames = rowEnd;
    if (rowIndex < frameCount) {
      manualVoice.writeInteractionState(expectedFrames, rowIndex * layout.frameLength);
    }
  }
  const chunk = renderElementStemsOffline(
    [{elementId: 'bar', voice: createVoice(), events, captureModalFrames: true}],
    durationSeconds,
    {sampleRate: SAMPLE_RATE}
  );
  const [stem] = chunk.stems;
  const existing = new ChunkedRenderer(createVoice(), events, {
    sampleRate: SAMPLE_RATE,
    durationSeconds
  }).renderNextChunk();
  expect(stem.interaction?.layout).toEqual(layout);
  expect(stem.interaction?.startTime).toBe(period / SAMPLE_RATE);
  expect(stem.interaction?.frameCount).toBe(frameCount);
  expect(expectedFrames[INTERACTION_FIELD.PEAK_NORMAL_FORCE]).toBeGreaterThan(0);
  expectBitIdentical(stem.interaction?.frames ?? new Float32Array(), expectedFrames);
  expectBitIdentical(
    stem.modalFrames ?? new Float32Array(),
    existing?.modalFrames ?? new Float32Array()
  );
  expectBitIdentical(stem.audio, manualAudio);
  expectBitIdentical(
    stem.audio,
    renderOffline(createVoice(), events, durationSeconds, SAMPLE_RATE)
  );
});

test('keeps the same block schedule as ChunkedRenderer through a long bar decay', () => {
  const model = createBarModel(0.42, 8);
  const createVoice = () => new ModalResonatorBank(model, {sampleRate: SAMPLE_RATE});
  const events = [createStrike(17)];
  const options = {sampleRate: SAMPLE_RATE, framePeriodFrames: 257};
  const durationSeconds = 2;
  const chunk = renderElementStemsOffline(
    [
      {elementId: 'captured', voice: createVoice(), events},
      {elementId: 'audio-only', voice: createVoice(), events, captureInteractionState: false}
    ],
    durationSeconds,
    options
  );
  const reference = new ChunkedRenderer(createVoice(), events, {
    ...options,
    durationSeconds,
    chunkSeconds: durationSeconds
  }).renderNextChunk();
  if (!reference) {
    throw new Error('Expected a reference chunk');
  }
  for (const stem of chunk.stems) {
    expectBitIdentical(stem.audio, reference.audio);
  }
});

test.each([
  {period: 4, expectedForce: [2, -1]},
  {period: 1, expectedForce: [0, 0, 2, 2, 3, 3, -1, -1]}
])('captures analytically known step values with a $period-sample period', ({
  period,
  expectedForce
}) => {
  const durationFrames = 8;
  const voice = new InteractionStepVoice();
  const chunk = renderElementStemsOffline(
    [
      {
        elementId: 'step',
        voice,
        events: [createStrike(4), createStrike(6, -4), createStrike(1.6, 2)]
      }
    ],
    durationFrames / SAMPLE_RATE,
    {sampleRate: SAMPLE_RATE, framePeriodFrames: period}
  );
  const [stem] = chunk.stems;
  const stream = stem.interaction;
  expect(stream).not.toBeNull();
  if (!stream) {
    return;
  }
  expect(stem.audio).toEqual(Float32Array.of(0, 0, 2, 2, 3, 3, -1, -1));
  expect(stream.startTime).toBe(period / SAMPLE_RATE);
  expect(voice.enableCount).toBe(1);
  expect(voice.writeCount).toBe(expectedForce.length);
  for (let rowIndex = 0; rowIndex < expectedForce.length; rowIndex++) {
    expect(
      stream.frames[rowIndex * stream.layout.frameLength + INTERACTION_FIELD.NORMAL_FORCE]
    ).toBe(expectedForce[rowIndex]);
  }
});

test('concatenates three quarter-second chunks bit-identically with all captured rows', () => {
  const model = createBarModel();
  const period = 125;
  const chunkSeconds = 0.25;
  const durationSeconds = 0.75;
  const options = {sampleRate: SAMPLE_RATE, framePeriodFrames: period};
  const createSources = (): ElementStemSource[] => [
    {
      elementId: 'bar',
      voice: new ModalResonatorBank(model, {sampleRate: SAMPLE_RATE}),
      events: [
        createStrike(0),
        createStrike(11999),
        createStrike(12000),
        createStrike(12001),
        createStrike(35500)
      ],
      captureModalFrames: true
    }
  ];
  const full = renderElementStemsOffline(createSources(), durationSeconds, options).stems[0];
  const renderer = new ElementStemRenderer(createSources(), {
    ...options,
    chunkSeconds,
    durationSeconds
  });
  const allAudio = new Float32Array(full.audio.length);
  const allFrames = new Float32Array(full.interaction?.frames.length ?? 0);
  const allModal = new Float32Array(full.modalFrames?.length ?? 0);
  let audioOffset = 0;
  let framesOffset = 0;
  let modalOffset = 0;
  for (let chunkIndex = 0; chunkIndex < 3; chunkIndex++) {
    const chunk = renderer.renderNextChunk();
    expect(chunk?.startTime).toBe(chunkIndex * chunkSeconds);
    const stem = chunk?.stems[0];
    if (!stem?.interaction || !stem.modalFrames) {
      throw new Error('Expected all three chunk buffers');
    }
    expect(stem.interaction.startTime).toBe((audioOffset + period) / SAMPLE_RATE);
    expect(stem.interaction.layout).toBe(renderer.layouts.get(stem.elementId));
    allAudio.set(stem.audio, audioOffset);
    allFrames.set(stem.interaction.frames, framesOffset);
    allModal.set(stem.modalFrames, modalOffset);
    audioOffset += stem.audio.length;
    framesOffset += stem.interaction.frames.length;
    modalOffset += stem.modalFrames.length;
  }
  expect(renderer.renderedSeconds).toBe(durationSeconds);
  expect(renderer.isFinished).toBe(true);
  expect(renderer.renderNextChunk()).toBeNull();
  expectBitIdentical(allAudio, full.audio);
  expectBitIdentical(allFrames, full.interaction?.frames ?? new Float32Array());
  expectBitIdentical(allModal, full.modalFrames ?? new Float32Array());
});

test('transfers standalone payloads without detaching layouts or future chunks', () => {
  const disabled = new InteractionStepVoice();
  const renderer = new ElementStemRenderer(
    [
      {
        elementId: 'profile',
        voice: new InteractionStepVoice(),
        events: [createStrike(0)],
        interactionOptions: {profilePointCount: 3},
        captureModalFrames: true
      },
      {elementId: 'off', voice: disabled, captureInteractionState: false, captureModalFrames: true}
    ],
    {sampleRate: SAMPLE_RATE, chunkSeconds: 4 / SAMPLE_RATE, framePeriodFrames: 4}
  );
  const chunk = renderer.renderNextChunk();
  if (!chunk) {
    throw new Error('Expected a chunk to transfer');
  }
  const arrays = chunk.stems.flatMap(stem =>
    [stem.audio, stem.interaction?.frames, stem.modalFrames].filter(
      array => array !== undefined && array !== null
    )
  );
  const transfers = collectElementStemTransferables(chunk);
  expect(arrays).toHaveLength(5);
  expect(new Set(arrays.map(array => array.buffer)).size).toBe(arrays.length);
  for (const array of arrays) {
    expect(array.byteOffset).toBe(0);
    expect(array.buffer.byteLength).toBe(array.byteLength);
  }
  expect(new Set(transfers)).toEqual(new Set(arrays.map(array => array.buffer)));
  expect(transfers).toHaveLength(new Set(transfers).size);
  expect(
    collectElementStemTransferables({...chunk, stems: [...chunk.stems, chunk.stems[0]]})
  ).toHaveLength(transfers.length);
  const received = structuredClone(chunk, {transfer: transfers});
  expect(arrays.every(array => array.byteLength === 0)).toBe(true);
  expect(received.stems[0].audio).toEqual(Float32Array.of(1, 1, 1, 1));
  expect(received.stems[0].interaction?.layout.profilePositions).toEqual(
    Float32Array.of(0, 0.5, 1)
  );
  expect(renderer.renderNextChunk()?.stems[0].interaction?.layout.profilePositions).toEqual(
    Float32Array.of(0, 0.5, 1)
  );
  expect(renderer.layouts.has('off')).toBe(false);
  expect(disabled.enableCount).toBe(0);
  expect(disabled.writeCount).toBe(0);
});

test('applies queued and late events independently and preserves boundary rows', () => {
  const renderer = new ElementStemRenderer(
    [
      {
        elementId: 'first',
        voice: new InteractionStepVoice(),
        events: [createStrike(4, 2), createStrike(9, 8)],
        captureModalFrames: true
      },
      {elementId: 'second', voice: new StepVoice(), events: [createStrike(4, 16)]}
    ],
    {
      sampleRate: SAMPLE_RATE,
      chunkSeconds: 3 / SAMPLE_RATE,
      framePeriodFrames: 4,
      durationSeconds: 10 / SAMPLE_RATE
    }
  );
  expect(renderer.renderNextChunk()?.stems[0].modalFrames).toEqual(Float32Array.of(0));
  renderer.addEvents('first', [createStrike(0, 1), createStrike(4, 4)]);
  const second = renderer.renderNextChunk();
  expect(second?.stems[0].audio).toEqual(Float32Array.of(7, 7, 7, 7));
  expect(second?.stems[1].audio).toEqual(Float32Array.of(16, 16, 16, 16));
  const last = renderer.renderNextChunk();
  expect(last?.frameCount).toBe(0);
  expect(last?.stems[0].audio).toEqual(Float32Array.of(7, 15));
  expect(last?.stems[0].interaction?.frames.length).toBe(0);
  expect(renderer.renderNextChunk()).toBeNull();
});

test('validates the render clock and element ownership, including empty renders', () => {
  const voice = new InteractionStepVoice();
  const source = {elementId: 'first', voice};
  const options = {sampleRate: SAMPLE_RATE};
  expect(() => new ElementStemRenderer([source, source], options)).toThrow(/elementId/);
  expect(
    () => new ElementStemRenderer([source, {...source, elementId: 'second'}], options)
  ).toThrow(/voice/);
  expect(() => new ElementStemRenderer([source], {sampleRate: 44100})).toThrow(/sample rate/);
  expect(() => new ElementStemRenderer([source], {...options, framePeriodFrames: 0})).toThrow(
    /framePeriodFrames/
  );
  expect(() => new ElementStemRenderer([source], {...options, chunkSeconds: Infinity})).toThrow(
    /chunkSeconds/
  );
  expect(() => renderElementStemsOffline([source], -1, options)).toThrow(/durationSeconds/);
  const renderer = new ElementStemRenderer([source], options);
  expect(() => renderer.addEvents('missing', [])).toThrow(/missing/);
  expect(() => renderer.addEvents('first', [createStrike(NaN)])).toThrow(/event times/);
  const chunk = renderElementStemsOffline([source], 0, options);
  expect(chunk.frameCount).toBe(0);
  expect(chunk.stems[0].audio).toHaveLength(0);
  expect(chunk.stems[0].interaction?.frames).toHaveLength(0);
});

test('renders twelve marimba-like bars with interaction capture faster than real time', () => {
  const barCount = 12;
  const strikeCount = 200;
  const durationSeconds = 10;
  const models = Array.from({length: barCount}, (_, index) =>
    createBarModel(0.45 - index * 0.012, 8)
  );
  const events = models.map((): ExcitationEvent[] => []);
  for (let strikeIndex = 0; strikeIndex < strikeCount; strikeIndex++) {
    events[strikeIndex % barCount].push({
      time: (strikeIndex * durationSeconds) / strikeCount,
      kind: 'strike',
      position: 0.31,
      velocity: 1
    });
  }

  function measureCpuSeconds(captureInteractionState: boolean, seconds: number): number {
    const renderer = new ElementStemRenderer(
      models.map((model, index) => ({
        elementId: String(index),
        voice: new ModalResonatorBank(model, {sampleRate: SAMPLE_RATE, contactModel: 'dynamic'}),
        events: events[index],
        captureInteractionState
      })),
      {sampleRate: SAMPLE_RATE, durationSeconds: seconds}
    );
    const started = process.cpuUsage();
    while (renderer.renderNextChunk()) {
      // Discard each chunk after rendering, as when a worker transfers its payload.
    }
    const used = process.cpuUsage(started);
    return (used.user + used.system) / 1e6;
  }

  measureCpuSeconds(false, 1);
  measureCpuSeconds(true, 1);
  let offSeconds = 0;
  let onSeconds = 0;
  const trialCount = 4;
  for (let trial = 0; trial < trialCount; trial++) {
    if (trial % 2 === 0) {
      offSeconds += measureCpuSeconds(false, durationSeconds);
      onSeconds += measureCpuSeconds(true, durationSeconds);
    } else {
      onSeconds += measureCpuSeconds(true, durationSeconds);
      offSeconds += measureCpuSeconds(false, durationSeconds);
    }
  }
  const elementSeconds = trialCount * durationSeconds * barCount;
  const withoutCapture = elementSeconds / offSeconds;
  const withCapture = elementSeconds / onSeconds;
  const overhead = (onSeconds / offSeconds - 1) * 100;
  console.log(
    `Marimba throughput (element-stem audio seconds per CPU second): capture off ${withoutCapture.toFixed(1)}, capture on ${withCapture.toFixed(1)}. Capture overhead ${overhead.toFixed(1)}%.`
  );
  expect(withoutCapture).toBeGreaterThan(barCount);
  expect(withCapture).toBeGreaterThan(barCount);
});
