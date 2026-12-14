// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from './excitation';
import {createInstrumentVoice} from './instrument-descriptor';
import type {InstrumentVoice} from './instrument-voice';
import type {
  PhysicalSynthesisProcessorRequest,
  PhysicalSynthesisProcessorResponse
} from './worklet-protocol';

// AudioWorkletGlobalScope supplies these independently of the DOM's Window globals.
declare const sampleRate: number;
declare const currentTime: number;

const MIX_BLOCK_FRAMES = 128;
const EXCITATION_QUEUE_CAPACITY = 256;
const DEFAULT_MODAL_FRAME_RATE = 60;
const MODAL_BUFFER_COUNT = 3;
const OUTPUT_LIMITER_KNEE = 0.8;

/** Minimal AudioWorklet message port, with no dependency on DOM types. */
export interface PhysicalSynthesisProcessorPort {
  onmessage: ((event: {data: PhysicalSynthesisProcessorRequest}) => void) | null;
  postMessage(message: PhysicalSynthesisProcessorResponse, transfer?: ArrayBuffer[]): void;
}

/** AudioWorkletNode options and optional overrides for the render environment. */
export interface PhysicalSynthesisProcessorOptions {
  processorOptions?: {
    sampleRate?: number;
    getCurrentTime?: () => number;
    createVoice?: typeof createInstrumentVoice;
    /** Applies a zero-latency soft peak ceiling of ±1 to the mix. Defaults to true. */
    outputLimiter?: boolean;
    /** Use recyclable modal frames by opting into the transfer-and-return protocol. */
    modalFrameTransport?: 'clone' | 'transfer';
  };
}

type ProcessorBase = new (
  options?: PhysicalSynthesisProcessorOptions
) => {
  readonly port: PhysicalSynthesisProcessorPort;
};

type SynthesisProcessor = InstanceType<ProcessorBase> & {
  process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Readonly<Record<string, Float32Array>>
  ): boolean;
};

type ModalAmplitudesMessage = Extract<
  PhysicalSynthesisProcessorResponse,
  {type: 'modal-amplitudes'}
>;
type ProcessorErrorMessage = Extract<PhysicalSynthesisProcessorResponse, {type: 'error'}>;

type ModalBufferSlot = {
  message: ModalAmplitudesMessage;
  transfer: [ArrayBuffer];
  available: boolean;
};

type VoiceState = {
  voiceId: string;
  voice: InstrumentVoice;
  gain: number;
  modalMessage?: ModalAmplitudesMessage;
  modalBuffers?: ModalBufferSlot[];
  events: (ExcitationEvent | undefined)[];
  eventFrames: Float64Array;
  eventCount: number;
};

/**
 * Creates an AudioWorklet processor class that mixes mono voices and copies the mix to every
 * channel. Its render loop reuses buffers and messages. Excitations scheduled during processing
 * call the voice's `excite` method on the audio thread.
 */
export function createPhysicalSynthesisProcessorClass(
  base: ProcessorBase
): new (
  options?: PhysicalSynthesisProcessorOptions
) => SynthesisProcessor {
  return class PhysicalSynthesisProcessor extends base {
    private readonly voices: VoiceState[] = [];
    private readonly scratch = new Float32Array(MIX_BLOCK_FRAMES);
    private readonly renderError: ProcessorErrorMessage = {type: 'error', message: ''};
    private readonly renderSampleRate: number;
    private readonly getCurrentTime: () => number;
    private readonly outputLimiter: boolean;
    private readonly transferModalFrames: boolean;
    private nextModalBufferId = 0;
    private readonly createVoice: typeof createInstrumentVoice;
    private samplesPerModalFrame: number;
    private modalOriginFrame = 0;
    private modalIndex = 0;
    private nextModalFrame = 0;

    constructor(options?: PhysicalSynthesisProcessorOptions) {
      super(options);
      const environment = options?.processorOptions;
      this.renderSampleRate = environment?.sampleRate ?? sampleRate;
      if (!(this.renderSampleRate > 0) || !Number.isFinite(this.renderSampleRate)) {
        throw new RangeError('Physical synthesis sample rate must be positive and finite');
      }
      this.getCurrentTime = environment?.getCurrentTime ?? (() => currentTime);
      this.outputLimiter = environment?.outputLimiter ?? true;
      this.transferModalFrames = environment?.modalFrameTransport === 'transfer';
      this.createVoice = environment?.createVoice ?? createInstrumentVoice;
      this.samplesPerModalFrame = Math.max(1, this.renderSampleRate / DEFAULT_MODAL_FRAME_RATE);
      this.port.onmessage = ({data}) => {
        try {
          this.handleMessage(data);
        } catch (error) {
          this.port.postMessage({type: 'error', message: String(error)});
        }
      };
    }

    process(
      _inputs: Float32Array[][],
      outputs: Float32Array[][],
      _parameters: Readonly<Record<string, Float32Array>>
    ): boolean {
      const channels = outputs[0];
      const mono = channels?.[0];
      if (!mono?.length) {
        return true;
      }
      mono.fill(0);
      const startFrame = this.getClockFrame();
      const endFrame = startFrame + mono.length;
      if (this.nextModalFrame <= startFrame) {
        this.restartModalClock(startFrame);
      }
      for (let frame = startFrame; frame < endFrame; ) {
        const blockEnd = Math.min(endFrame, frame + MIX_BLOCK_FRAMES, this.nextModalFrame);
        for (let voiceIndex = 0; voiceIndex < this.voices.length; voiceIndex++) {
          const state = this.voices[voiceIndex];
          this.renderVoice(state, frame, blockEnd);
          const outputOffset = frame - startFrame;
          for (let sampleIndex = 0; sampleIndex < blockEnd - frame; sampleIndex++) {
            mono[outputOffset + sampleIndex] += this.scratch[sampleIndex] * state.gain;
          }
        }
        frame = blockEnd;
        if (frame === this.nextModalFrame) {
          this.postModalFrames(frame / this.renderSampleRate);
          this.advanceModalClock();
        }
      }
      if (this.outputLimiter) {
        for (let sampleIndex = 0; sampleIndex < mono.length; sampleIndex++) {
          mono[sampleIndex] = limitOutputSample(mono[sampleIndex]);
        }
      }
      for (let channelIndex = 1; channelIndex < channels.length; channelIndex++) {
        channels[channelIndex].set(mono);
      }
      return true;
    }

    private handleMessage(message: PhysicalSynthesisProcessorRequest): void {
      switch (message.type) {
        case 'create-voice': {
          const {voiceId, descriptor, gain = 1} = message;
          if (!Number.isFinite(gain)) {
            throw new RangeError(`Voice ${voiceId} requires a finite gain`);
          }
          const voice = this.createVoice(descriptor, this.renderSampleRate);
          const state: VoiceState = {
            voiceId,
            voice,
            gain,
            events: Array<ExcitationEvent | undefined>(EXCITATION_QUEUE_CAPACITY).fill(undefined),
            eventFrames: new Float64Array(EXCITATION_QUEUE_CAPACITY),
            eventCount: 0
          };
          if (this.transferModalFrames) {
            state.modalBuffers = Array.from({length: MODAL_BUFFER_COUNT}, () => {
              const message = createModalMessage(voiceId, voice.modeCount);
              message.bufferId = 0;
              return {
                message,
                transfer: [message.amplitudes.buffer as ArrayBuffer],
                available: true
              };
            });
          } else {
            state.modalMessage = createModalMessage(voiceId, voice.modeCount);
          }
          const voiceIndex = this.findVoiceIndex(voiceId);
          this.voices[voiceIndex < 0 ? this.voices.length : voiceIndex] = state;
          break;
        }
        case 'excite': {
          const state = this.voices[this.findVoiceIndex(message.voiceId)];
          if (!state) {
            throw new Error(`Unknown voice: ${message.voiceId}`);
          }
          this.scheduleExcitation(state, message.event);
          break;
        }
        case 'remove-voice': {
          const voiceIndex = this.findVoiceIndex(message.voiceId);
          if (voiceIndex >= 0) {
            this.voices.splice(voiceIndex, 1);
          }
          break;
        }
        case 'return-modal-buffer': {
          const state = this.voices[this.findVoiceIndex(message.voiceId)];
          const amplitudes = message.amplitudes;
          if (
            !state?.modalBuffers ||
            !(amplitudes instanceof Float32Array) ||
            !(amplitudes.buffer instanceof ArrayBuffer) ||
            amplitudes.byteOffset !== 0 ||
            amplitudes.byteLength !== amplitudes.buffer.byteLength ||
            amplitudes.length !== state.voice.modeCount
          ) {
            break;
          }
          for (let index = 0; index < state.modalBuffers.length; index++) {
            const slot = state.modalBuffers[index];
            if (!slot.available && slot.message.bufferId === message.bufferId) {
              // Reuse the view deserialized by the port along with its transferred buffer.
              slot.message.amplitudes = amplitudes;
              slot.transfer[0] = amplitudes.buffer;
              slot.available = true;
              break;
            }
          }
          break;
        }
        case 'reset':
          for (const state of this.voices) {
            state.voice.reset();
            state.events.fill(undefined);
            state.eventCount = 0;
          }
          break;
        case 'set-modal-frame-rate': {
          const period = this.renderSampleRate / message.framesPerSecond;
          if (!(period >= 1) || !Number.isFinite(period)) {
            throw new RangeError('Modal frame rate must be positive and at most the sample rate');
          }
          this.samplesPerModalFrame = period;
          this.restartModalClock(this.getClockFrame());
          break;
        }
      }
    }

    private findVoiceIndex(voiceId: string): number {
      for (let index = 0; index < this.voices.length; index++) {
        if (this.voices[index].voiceId === voiceId) {
          return index;
        }
      }
      return -1;
    }

    private getClockFrame(): number {
      return Math.round(this.getCurrentTime() * this.renderSampleRate);
    }

    private restartModalClock(frame: number): void {
      this.modalOriginFrame = frame;
      this.modalIndex = 0;
      this.advanceModalClock();
    }

    private advanceModalClock(): void {
      // Round each boundary on the original clock to avoid drift at fractional sample periods.
      this.nextModalFrame = Math.round(
        this.modalOriginFrame + ++this.modalIndex * this.samplesPerModalFrame
      );
    }

    private postModalFrames(time: number): void {
      for (let voiceIndex = 0; voiceIndex < this.voices.length; voiceIndex++) {
        const {voice, modalMessage, modalBuffers} = this.voices[voiceIndex];
        if (modalMessage) {
          modalMessage.time = time;
          voice.getModalAmplitudes(modalMessage.amplitudes);
          this.port.postMessage(modalMessage);
        } else if (modalBuffers) {
          for (let slotIndex = 0; slotIndex < modalBuffers.length; slotIndex++) {
            const slot = modalBuffers[slotIndex];
            if (slot.available) {
              const message = slot.message;
              message.time = time;
              message.bufferId = ++this.nextModalBufferId;
              voice.getModalAmplitudes(message.amplitudes);
              slot.available = false;
              this.port.postMessage(message, slot.transfer);
              break;
            }
          }
        }
      }
    }

    private scheduleExcitation(state: VoiceState, event: ExcitationEvent): void {
      const eventFrame = Math.round(event.time * this.renderSampleRate);
      if (!Number.isSafeInteger(eventFrame)) {
        throw new RangeError('Excitation time must be finite seconds on the audio clock');
      }
      const clockTime = this.getCurrentTime();
      if (event.time <= clockTime) {
        const clockFrame = Math.round(clockTime * this.renderSampleRate);
        const dueCount = this.applyExcitations(state, 0, clockFrame);
        discardExcitations(state, dueCount);
        state.voice.excite(event);
        return;
      }
      if (state.eventCount === EXCITATION_QUEUE_CAPACITY) {
        throw new RangeError(`Excitation queue is full for voice ${state.voiceId}`);
      }
      let index = state.eventCount;
      // Insertion happens in the message handler, preserving arrival order at the same frame.
      while (index > 0 && state.eventFrames[index - 1] > eventFrame) {
        state.eventFrames[index] = state.eventFrames[index - 1];
        state.events[index] = state.events[index - 1];
        index--;
      }
      state.eventFrames[index] = eventFrame;
      state.events[index] = event;
      state.eventCount++;
    }

    private renderVoice(state: VoiceState, startFrame: number, endFrame: number): void {
      this.scratch.fill(0, 0, endFrame - startFrame);
      let eventIndex = 0;
      for (let frame = startFrame; frame < endFrame; ) {
        eventIndex = this.applyExcitations(state, eventIndex, frame);
        const nextFrame =
          eventIndex < state.eventCount
            ? Math.min(endFrame, state.eventFrames[eventIndex])
            : endFrame;
        state.voice.renderBlock(this.scratch, frame - startFrame, nextFrame - frame);
        frame = nextFrame;
      }
      discardExcitations(state, eventIndex);
    }

    private applyExcitations(state: VoiceState, eventIndex: number, frame: number): number {
      while (eventIndex < state.eventCount && state.eventFrames[eventIndex] <= frame) {
        try {
          state.voice.excite(state.events[eventIndex]!);
        } catch (error) {
          this.renderError.message = error instanceof Error ? error.message : 'Excitation failed';
          this.port.postMessage(this.renderError);
        }
        eventIndex++;
      }
      return eventIndex;
    }
  };
}

function discardExcitations(state: VoiceState, count: number): void {
  if (count > 0) {
    state.eventFrames.copyWithin(0, count, state.eventCount);
    state.events.copyWithin(0, count, state.eventCount);
    state.events.fill(undefined, state.eventCount - count, state.eventCount);
    state.eventCount -= count;
  }
}

function createModalMessage(voiceId: string, modeCount: number): ModalAmplitudesMessage {
  return {type: 'modal-amplitudes', voiceId, time: 0, amplitudes: new Float32Array(modeCount)};
}

function limitOutputSample(sample: number): number {
  const magnitude = Math.abs(sample);
  if (magnitude <= OUTPUT_LIMITER_KNEE) {
    return sample;
  }
  if (Number.isNaN(magnitude)) {
    return 0;
  }
  // The rational knee has unit slope at the join and approaches full scale smoothly.
  const headroom = 1 - OUTPUT_LIMITER_KNEE;
  return Math.sign(sample) * (1 - headroom / (1 + (magnitude - OUTPUT_LIMITER_KNEE) / headroom));
}
