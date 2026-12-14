// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Reference frequency of A4 in hertz used by the tuning solvers. */
export const REFERENCE_A4_FREQUENCY = 440;

/** MIDI note number of A4. */
export const REFERENCE_A4_MIDI_NOTE = 69;

/** Speed of sound in air at 20 °C in metres per second. */
export const SPEED_OF_SOUND_IN_AIR = 343;

/** Density of air at 20 °C in kilograms per cubic metre. */
export const AIR_DENSITY = 1.204;

/** Returns the twelve-tone equal-tempered frequency in hertz of a (possibly fractional) MIDI note. */
export function computeMidiNoteFrequency(
  midiNote: number,
  referenceFrequency: number = REFERENCE_A4_FREQUENCY
): number {
  return referenceFrequency * 2 ** ((midiNote - REFERENCE_A4_MIDI_NOTE) / 12);
}

/** Returns the interval from `referenceFrequency` to `frequency` in cents. */
export function computeCentsDifference(frequency: number, referenceFrequency: number): number {
  return 1200 * Math.log2(frequency / referenceFrequency);
}

/** Returns the T60 decay time in seconds of a mode with damping ratio ζ at the given frequency: 6.91 / (ζ ω). */
export function computeModalDecayTime(dampingRatio: number, frequency: number): number {
  return Math.log(1000) / (dampingRatio * 2 * Math.PI * frequency);
}
