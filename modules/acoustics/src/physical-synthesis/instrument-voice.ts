// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from './excitation';

/** Stateful instrument renderer with no DOM dependency, suitable for AudioWorkletGlobalScope. */
export interface InstrumentVoice {
  /** Render sample rate in samples per second. */
  readonly sampleRate: number;
  /** Number of modal amplitudes available for mesh deformation. */
  readonly modeCount: number;
  /** Applies or schedules the given physical excitation on the audio clock. */
  excite(event: ExcitationEvent): void;
  /** Adds audio samples into `output[frameOffset .. frameOffset + frameCount)` without allocating. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void;
  /** Writes the current modal coordinates qᵢ(t) to target entries 0 through modeCount − 1 for mesh deformation. */
  getModalAmplitudes(target: Float32Array): void;
  /** Clears the voice's synthesis state. */
  reset(): void;
}
