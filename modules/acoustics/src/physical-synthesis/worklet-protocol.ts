// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from './excitation';
import type {InstrumentDescriptor} from './instrument-descriptor';

/** Name used to register and construct the physical synthesis AudioWorklet processor. */
export const PHYSICAL_SYNTHESIS_PROCESSOR_NAME = 'physical-synthesis-processor';

/**
 * Messages sent to the processor. Excitation times are in seconds on the AudioContext clock.
 * Future events are queued up to 256 per voice. A full queue reports an error for the new event.
 * Late events apply immediately. Reset clears voice state and queued excitations, keeping the
 * voice definitions. Gain is linear, and the modal rate defaults to 60 frames per second.
 */
export type PhysicalSynthesisProcessorRequest =
  | {type: 'create-voice'; voiceId: string; descriptor: InstrumentDescriptor; gain?: number}
  | {type: 'excite'; voiceId: string; event: ExcitationEvent}
  | {type: 'remove-voice'; voiceId: string}
  | {type: 'return-modal-buffer'; voiceId: string; bufferId: number; amplitudes: Float32Array}
  | {type: 'reset'}
  | {type: 'set-modal-frame-rate'; framesPerSecond: number};

/**
 * Messages posted from the processor. Modal frames contain displacement coordinates in voice
 * order and their sampling time in seconds on the AudioContext clock. Transfer-mode frames
 * include a bufferId. After consuming such a frame, send return-modal-buffer with the same
 * voiceId and bufferId, transferring amplitudes.buffer in the port's transfer list.
 */
export type PhysicalSynthesisProcessorResponse =
  | {
      type: 'modal-amplitudes';
      voiceId: string;
      time: number;
      amplitudes: Float32Array;
      bufferId?: number;
    }
  | {type: 'error'; message: string};
