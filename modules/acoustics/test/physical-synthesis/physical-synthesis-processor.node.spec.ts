// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import type {InstrumentVoice} from '../../src/physical-synthesis/instrument-voice';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {createMarimbaBar} from '../../src/physical-synthesis/percussion-instruments';
import {
  createPhysicalSynthesisProcessorClass,
  type PhysicalSynthesisProcessorPort
} from '../../src/physical-synthesis/physical-synthesis-processor';
import type {
  PhysicalSynthesisProcessorRequest,
  PhysicalSynthesisProcessorResponse
} from '../../src/physical-synthesis/worklet-protocol';

const SAMPLE_RATE = 48000;
const QUANTUM_FRAMES = 128;
const DESCRIPTOR = {instrument: 'marimba-bar', note: 60} as const;

class FakePort implements PhysicalSynthesisProcessorPort {
  onmessage: PhysicalSynthesisProcessorPort['onmessage'] = null;
  readonly messages: PhysicalSynthesisProcessorResponse[] = [];
  postMessage(message: PhysicalSynthesisProcessorResponse): void {
    this.messages.push(structuredClone(message));
  }
  send(data: PhysicalSynthesisProcessorRequest): void {
    this.onmessage?.({data});
  }
}

class FakeProcessor {
  readonly port = new FakePort();
}

class TestVoice implements InstrumentVoice {
  readonly modeCount = 1;
  readonly sampleRate = SAMPLE_RATE;
  private amplitude = 0;
  excitationCount = 0;

  excite(event: ExcitationEvent): void {
    this.excitationCount++;
    this.amplitude += event.force ?? 1;
  }
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    for (let frame = frameOffset; frame < frameOffset + frameCount; frame++) {
      output[frame] += this.amplitude;
    }
  }
  getModalAmplitudes(target: Float32Array): void {
    target[0] = this.amplitude;
  }
  reset(): void {
    this.amplitude = 0;
  }
}

afterEach(() => vi.unstubAllGlobals());

test('uses the worklet clock and starts a real marimba strike at the right frame', () => {
  const startFrame = 48000;
  const event: ExcitationEvent = {
    kind: 'strike',
    position: 0.31,
    velocity: 1,
    time: (startFrame + QUANTUM_FRAMES + 17) / SAMPLE_RATE
  };
  vi.stubGlobal('sampleRate', SAMPLE_RATE);
  vi.stubGlobal('currentTime', startFrame / SAMPLE_RATE);
  const Processor = createPhysicalSynthesisProcessorClass(FakeProcessor);
  const processor = new Processor();
  const port = processor.port as FakePort;
  const left = new Float32Array(QUANTUM_FRAMES);
  const right = new Float32Array(QUANTUM_FRAMES);
  port.send({type: 'create-voice', voiceId: 'bar', descriptor: DESCRIPTOR, gain: 0.5});
  port.send({type: 'excite', voiceId: 'bar', event: {...event, vertexIndex: -1}});
  port.send({type: 'excite', voiceId: 'bar', event});
  expect(processor.process([], [[left, right]], {})).toBe(true);
  expect(port.messages).toEqual([]);
  expect(left.every(sample => sample === 0)).toBe(true);
  vi.stubGlobal('currentTime', (startFrame + QUANTUM_FRAMES) / SAMPLE_RATE);
  processor.process([], [[left, right]], {});

  const reference = renderOffline(
    createMarimbaBar(DESCRIPTOR.note).voice,
    [{...event, time: 17 / SAMPLE_RATE}],
    QUANTUM_FRAMES / SAMPLE_RATE,
    SAMPLE_RATE
  );
  expect(reference.some(sample => sample !== 0)).toBe(true);
  expect(left).toEqual(reference.map(sample => sample * 0.5));
  expect(right).toEqual(left);
  expect(port.messages).toEqual([{type: 'error', message: expect.stringContaining('vertexIndex')}]);
});

test('mixes out-of-order and late events on their exact sample and handles reset and removal', () => {
  const voice = new TestVoice();
  let clockFrame = 2400;
  const Processor = createPhysicalSynthesisProcessorClass(FakeProcessor);
  const processor = new Processor({
    processorOptions: {
      sampleRate: SAMPLE_RATE,
      getCurrentTime: () => clockFrame / SAMPLE_RATE,
      outputLimiter: false,
      createVoice: descriptor => (descriptor === DESCRIPTOR ? voice : new TestVoice())
    }
  });
  const port = processor.port as FakePort;
  port.send({type: 'create-voice', voiceId: 'first', descriptor: DESCRIPTOR, gain: 2});
  port.send({type: 'create-voice', voiceId: 'second', descriptor: {...DESCRIPTOR}, gain: 0.5});
  for (const {voiceId, frame, force} of [
    {voiceId: 'first', frame: 42, force: 1},
    {voiceId: 'first', frame: 19, force: 2},
    {voiceId: 'first', frame: 19, force: 3},
    {voiceId: 'second', frame: -3, force: 8},
    {voiceId: 'first', frame: QUANTUM_FRAMES, force: 8}
  ]) {
    port.send({
      type: 'excite',
      voiceId,
      event: {kind: 'strike', position: 0.5, time: (clockFrame + frame) / SAMPLE_RATE, force}
    });
  }
  const output = new Float32Array(QUANTUM_FRAMES);
  const outputs = [[output]];
  processor.process([], outputs, {});
  expect(output).toEqual(new Float32Array(QUANTUM_FRAMES).fill(4).fill(14, 19).fill(16, 42));
  expect(voice.excitationCount).toBe(3);
  clockFrame += QUANTUM_FRAMES;

  port.send({type: 'remove-voice', voiceId: 'second'});
  processor.process([], outputs, {});
  expect(output.every(sample => sample === 28)).toBe(true);
  clockFrame += QUANTUM_FRAMES;
  port.send({
    type: 'excite',
    voiceId: 'first',
    event: {kind: 'strike', position: 0.5, time: (clockFrame + 19) / SAMPLE_RATE}
  });
  port.send({type: 'reset'});
  processor.process([], outputs, {});
  expect(output.every(sample => sample === 0)).toBe(true);
  expect(voice.excitationCount).toBe(4);
});

test.each([
  60, 73
])('posts modal rows on the %i Hz audio clock without accumulating drift', rate => {
  let clockFrame = 2400;
  const startFrame = clockFrame;
  const voice = new TestVoice();
  const Processor = createPhysicalSynthesisProcessorClass(FakeProcessor);
  const processor = new Processor({
    processorOptions: {
      sampleRate: SAMPLE_RATE,
      getCurrentTime: () => clockFrame / SAMPLE_RATE,
      createVoice: () => voice
    }
  });
  const port = processor.port as FakePort;
  port.send({type: 'create-voice', voiceId: 'voice', descriptor: DESCRIPTOR});
  if (rate !== 60) {
    port.send({type: 'set-modal-frame-rate', framesPerSecond: rate});
  }
  const firstModalFrame = startFrame + Math.round(SAMPLE_RATE / rate);
  port.send({
    type: 'excite',
    voiceId: 'voice',
    event: {kind: 'strike', position: 0, time: firstModalFrame / SAMPLE_RATE, force: 7}
  });
  const outputs = [[new Float32Array(QUANTUM_FRAMES)]];
  while (clockFrame - startFrame < SAMPLE_RATE) {
    processor.process([], outputs, {});
    clockFrame += QUANTUM_FRAMES;
  }

  expect(port.messages).toHaveLength(rate);
  for (let index = 0; index < rate; index++) {
    expect(port.messages[index]).toEqual({
      type: 'modal-amplitudes',
      voiceId: 'voice',
      time: (startFrame + Math.round(((index + 1) * SAMPLE_RATE) / rate)) / SAMPLE_RATE,
      amplitudes: new Float32Array([index === 0 ? 0 : 7])
    });
  }
});

test('reuses voice and queue storage over 1000 quanta and reports overflow', () => {
  let clockFrame = 0;
  let modalBuffer: Float32Array | undefined;
  let modalCount = 0;
  const errors: string[] = [];
  const voice = new TestVoice();
  const createVoice = vi.fn(() => voice);
  const Processor = createPhysicalSynthesisProcessorClass(FakeProcessor);
  const processor = new Processor({
    processorOptions: {
      sampleRate: SAMPLE_RATE,
      getCurrentTime: () => clockFrame / SAMPLE_RATE,
      createVoice
    }
  });
  const port = processor.port as FakePort;
  port.postMessage = message => {
    if (message.type === 'modal-amplitudes') {
      modalBuffer ??= message.amplitudes;
      if (modalBuffer !== message.amplitudes) {
        throw new Error('Modal buffer changed during processing');
      }
      modalCount++;
    } else {
      errors.push(message.message);
    }
  };
  port.send({type: 'create-voice', voiceId: 'voice', descriptor: DESCRIPTOR});
  const outputs = [[new Float32Array(QUANTUM_FRAMES)]];
  const inputs: Float32Array[][] = [];
  const parameters = {};

  // Best-effort allocation check. The fake port skips the browser's required structured clone,
  // and the guard detects construction of Float32Arrays during processing.
  const guardedFloat32Array = new Proxy(Float32Array, {
    construct() {
      throw new Error('Float32Array allocated during processing');
    }
  });
  vi.stubGlobal('Float32Array', guardedFloat32Array);
  try {
    for (let quantum = 0; quantum < 1000; quantum++) {
      port.send({
        type: 'excite',
        voiceId: 'voice',
        event: {kind: 'strike', position: 0, time: (clockFrame + 1) / SAMPLE_RATE}
      });
      processor.process(inputs, outputs, parameters);
      clockFrame += QUANTUM_FRAMES;
    }
  } finally {
    vi.unstubAllGlobals();
  }

  expect(createVoice).toHaveBeenCalledTimes(1);
  expect(voice.excitationCount).toBe(1000);
  expect(modalCount).toBe(160);
  expect(errors).toEqual([]);
  for (let index = 0; index < 257; index++) {
    port.send({
      type: 'excite',
      voiceId: 'voice',
      event: {kind: 'strike', position: 0, time: (clockFrame + 1) / SAMPLE_RATE}
    });
  }
  expect(errors).toEqual([expect.stringContaining('Excitation queue is full')]);
  processor.process(inputs, outputs, parameters);
  expect(voice.excitationCount).toBe(1256);
});

test('the worklet entry registers the processor under the exported name', async () => {
  const register = vi.fn();
  vi.stubGlobal('registerProcessor', register);
  vi.stubGlobal('AudioWorkletProcessor', FakeProcessor);
  const worklet = await import('../../src/physical-synthesis/physical-synthesis-worklet');
  expect(worklet.PHYSICAL_SYNTHESIS_PROCESSOR_NAME).toBe('physical-synthesis-processor');
  expect(register).toHaveBeenCalledExactlyOnceWith(
    worklet.PHYSICAL_SYNTHESIS_PROCESSOR_NAME,
    expect.any(Function)
  );
});

test('limits the mixed peak and leaves quiet samples bit-transparent', () => {
  const Processor = createPhysicalSynthesisProcessorClass(FakeProcessor);
  const processor = new Processor({
    processorOptions: {
      sampleRate: SAMPLE_RATE,
      getCurrentTime: () => 0,
      createVoice: () => new TestVoice()
    }
  });
  const port = processor.port as FakePort;
  for (const voiceId of ['first', 'second']) {
    port.send({type: 'create-voice', voiceId, descriptor: DESCRIPTOR});
    port.send({
      type: 'excite',
      voiceId,
      event: {kind: 'strike', position: 0, time: 0, force: 0.125}
    });
    port.send({
      type: 'excite',
      voiceId,
      event: {kind: 'strike', position: 0, time: 32 / SAMPLE_RATE, force: 1.375}
    });
    port.send({
      type: 'excite',
      voiceId,
      event: {kind: 'strike', position: 0, time: 64 / SAMPLE_RATE, force: -3}
    });
  }
  const mono = new Float32Array(QUANTUM_FRAMES);
  const stereo = new Float32Array(QUANTUM_FRAMES);
  const outputs = [[mono, stereo]];
  const inputs: Float32Array[][] = [];
  const parameters = {};
  const guardedFloat32Array = new Proxy(Float32Array, {
    construct() {
      throw new Error('Float32Array allocated in process');
    }
  });
  vi.stubGlobal('Float32Array', guardedFloat32Array);
  try {
    processor.process(inputs, outputs, parameters);
  } finally {
    vi.unstubAllGlobals();
  }
  const peak = Math.max(...mono.map(Math.abs));
  console.log({workletPeak: peak, quietSample: mono[0]});
  expect(mono.subarray(0, 32)).toEqual(new Float32Array(32).fill(0.25));
  expect(mono[32]).toBeGreaterThan(0.8);
  expect(mono[64]).toBe(-mono[32]);
  expect(stereo).toEqual(mono);
  expect(peak).toBeLessThanOrEqual(1);
});

test('transfers a bounded pool of modal frames and resumes when a buffer is returned', () => {
  const Processor = createPhysicalSynthesisProcessorClass(FakeProcessor);
  const processor = new Processor({
    processorOptions: {
      sampleRate: SAMPLE_RATE,
      getCurrentTime: () => clockFrame / SAMPLE_RATE,
      createVoice: () => new TestVoice(),
      modalFrameTransport: 'transfer'
    }
  });
  let clockFrame = 0;
  const port = processor.port as FakePort;
  const transfers: number[] = [];
  const envelopes: PhysicalSynthesisProcessorResponse[] = [];
  const transferLists: (ArrayBuffer[] | undefined)[] = [];
  port.postMessage = (message: PhysicalSynthesisProcessorResponse, transfer?: ArrayBuffer[]) => {
    transfers.push(transfer?.length ?? 0);
    envelopes.push(message);
    transferLists.push(transfer);
    port.messages.push(structuredClone(message, {transfer}));
    if (message.type === 'modal-amplitudes' && transfer) {
      expect(message.amplitudes.byteLength).toBe(0);
    }
  };
  port.send({type: 'create-voice', voiceId: 'voice', descriptor: DESCRIPTOR});
  port.send({type: 'set-modal-frame-rate', framesPerSecond: SAMPLE_RATE / QUANTUM_FRAMES});
  const outputs = [[new Float32Array(QUANTUM_FRAMES)]];
  const processQuantum = () => {
    processor.process([], outputs, {});
    clockFrame += QUANTUM_FRAMES;
  };
  for (let quantum = 0; quantum < 8; quantum++) {
    processQuantum();
  }
  console.log({stalledModalFrames: port.messages.length, transfers});
  expect(transfers).toEqual([1, 1, 1]);
  const first = port.messages[0];
  if (first.type !== 'modal-amplitudes' || first.bufferId === undefined) {
    throw new Error('Missing modal frame');
  }
  const returned = structuredClone(
    {
      type: 'return-modal-buffer' as const,
      voiceId: first.voiceId,
      bufferId: first.bufferId,
      amplitudes: first.amplitudes
    },
    {transfer: [first.amplitudes.buffer]}
  );
  port.send(returned);
  port.send({
    type: 'excite',
    voiceId: 'voice',
    event: {kind: 'strike', position: 0, time: clockFrame / SAMPLE_RATE, force: 0.25}
  });
  processQuantum();
  expect(port.messages[3]).toMatchObject({
    type: 'modal-amplitudes',
    time: clockFrame / SAMPLE_RATE,
    amplitudes: new Float32Array([0.25])
  });
  expect(transfers).toEqual([1, 1, 1, 1]);
  expect(envelopes[3]).toBe(envelopes[0]);
  expect(transferLists[3]).toBe(transferLists[0]);

  // The previously returned token cannot release a slot that's now in flight again.
  port.send({
    ...returned,
    amplitudes: new Float32Array([0])
  });
  processQuantum();
  expect(port.messages).toHaveLength(4);
});
