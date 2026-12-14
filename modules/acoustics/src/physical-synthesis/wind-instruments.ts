// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CLARINET_BORE_RADIUS, ClarinetVoice, type ClarinetVoiceOptions} from './clarinet-voice';
import {FLUTE_BORE_RADIUS, FluteVoice, type FluteVoiceOptions} from './flute-voice';
import {computeMidiNoteFrequency} from './tuning';
import {solveClarinetBoreLength, solveFluteBoreLength} from './wind-physics';

/**
 * Creates a clarinet voice for concert MIDI 50 (written E3 on B♭ clarinet) through MIDI 84
 * (concert C6). The whole range uses a virtual chalumeau bore. Returns length in metres,
 * target frequency in Hz and estimated onset pressure in pascals.
 */
export function createClarinet(
  midiNote: number,
  options: ClarinetVoiceOptions = {}
): {voice: ClarinetVoice; boreLength: number; targetFrequency: number; thresholdPressure: number} {
  const targetFrequency = computeMidiNoteFrequency(midiNote);
  const boreLength = solveClarinetBoreLength(
    targetFrequency,
    options.radius ?? CLARINET_BORE_RADIUS
  );
  const voice = new ClarinetVoice(boreLength, options);
  return {voice, boreLength, targetFrequency, thresholdPressure: voice.computeThresholdPressure()};
}

/**
 * Creates a flute voice for concert MIDI 60–96 (C4–C7). Returns the virtual bore length and
 * lip-to-labium jet length in metres, target frequency in Hz and nominal breath pressure in pascals.
 */
export function createFlute(
  midiNote: number,
  options: FluteVoiceOptions = {}
): {
  voice: FluteVoice;
  boreLength: number;
  targetFrequency: number;
  jetLength: number;
  nominalPressure: number;
} {
  const targetFrequency = computeMidiNoteFrequency(midiNote);
  const boreLength = solveFluteBoreLength(
    targetFrequency,
    options.radius ?? FLUTE_BORE_RADIUS,
    options.embouchureEndCorrection
  );
  const voice = new FluteVoice(boreLength, options);
  return {
    voice,
    boreLength,
    targetFrequency,
    jetLength: voice.jetLength,
    nominalPressure: voice.nominalPressure
  };
}
