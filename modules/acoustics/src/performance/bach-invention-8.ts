// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Score} from './score-types';
import {createScore} from './score-notation';

/*
 * J. S. Bach, Invention No. 8 in F major, BWV 779.
 *
 * Source edition: Bach-Gesellschaft Ausgabe, Band 3 (Leipzig: Breitkopf & Härtel, 1853),
 * Inventionen, BWV 779, page 10; public domain (scan IMSLP #00754). The note data below was
 * transcribed by hand from that scan for this repository; no existing digital encoding was copied.
 * The edition shows no ornaments in this invention. Accidentals are written out on every note
 * (the parser applies no key signature): B is B flat unless marked natural in the edition.
 * One string entry per measure; `|` bar lines are checked against 3/4.
 */

const UPPER_MEASURES = [
  // 1-5
  'r/8 F4/8 A4/8 F4/8 C5/8 F4/8',
  'F5/8 E5/16 D5/16 C5/16 D5/16 C5/16 Bb4/16 A4/16 Bb4/16 A4/16 G4/16',
  'F4/8 A4/8 C5/8 A4/8 F5/8 C5/8',
  'A5/16 C6/16 Bb5/16 C6/16 A5/16 C6/16 Bb5/16 C6/16 A5/16 C6/16 Bb5/16 C6/16',
  'F5/16 A5/16 G5/16 A5/16 F5/16 A5/16 G5/16 A5/16 F5/16 A5/16 G5/16 A5/16',
  // 6-10
  'D5/16 F5/16 E5/16 F5/16 D5/16 F5/16 E5/16 F5/16 D5/16 F5/16 E5/16 F5/16',
  'B4/8 G4/8 D5/8 B4/8 F5/8 D5/8',
  'G5/16 A5/16 G5/16 F5/16 E5/16 F5/16 E5/16 D5/16 C5/16 D5/16 C5/16 Bb4/16',
  'A4/8 D5/16 C5/16 B4/16 C5/16 B4/16 A4/16 G4/16 A4/16 G4/16 F4/16',
  'E4/16 F4/16 E4/16 D4/16 C4/8 C5/16 B4/16 C5/8 E4/8',
  // 11-15
  'F4/8 C5/8 E4/8 C5/8 D4/8 B4/8',
  'C5/4 r/4 r/4',
  'r/8 C5/8 E5/8 C5/8 G5/8 C5/8',
  'C6/8 B5/16 A5/16 G5/16 A5/16 G5/16 F5/16 E5/16 F5/16 E5/16 D5/16',
  'C5/16 Bb4/16 C5/16 A5/16 C5/16 A5/16 Bb4/16 A5/16 C5/16 A5/16 A4/16 A5/16',
  // 16-20
  'Bb4/8 G4/8 Bb4/8 G4/8 D5/8 G4/8',
  'G5/8 F5/16 Eb5/16 D5/16 Eb5/16 D5/16 C5/16 Bb4/16 C5/16 Bb4/16 A4/16',
  'G4/8 Bb4/8 D5/8 Bb4/8 G5/8 D5/8',
  'Bb5/8 C#5/8 Bb5/8 C#5/8 Bb5/8 C#5/8',
  'D5/8 A4/8 F5/8 D5/8 A5/8 F5/8',
  // 21-25
  'G5/16 F5/16 G5/16 Bb5/16 C5/16 Bb5/16 D5/16 Bb5/16 E5/16 Bb5/16 C5/16 Bb5/16',
  'F5/16 E5/16 F5/16 A5/16 B4/16 A5/16 C#5/16 A5/16 D5/16 A5/16 B4/16 A5/16',
  'E5/16 D5/16 E5/16 G5/16 A4/16 G5/16 B4/16 G5/16 C#5/16 G5/16 A4/16 G5/16',
  'F5/8 D5/8 Bb4/8 D5/8 G4/8 F5/8',
  'E5/8 C5/8 A4/8 C5/8 F4/8 Eb5/8',
  // 26-30
  'D5/16 F5/16 Eb5/16 F5/16 D5/16 F5/16 Eb5/16 F5/16 D5/16 F5/16 Eb5/16 F5/16',
  'Bb4/16 D5/16 C5/16 D5/16 Bb4/16 D5/16 C5/16 D5/16 Bb4/16 D5/16 C5/16 D5/16',
  'G4/16 Bb4/16 A4/16 Bb4/16 G4/16 Bb4/16 A4/16 Bb4/16 G4/16 Bb4/16 A4/16 Bb4/16',
  'E4/8 C4/8 G4/8 E4/8 Bb4/8 G4/8',
  'C5/16 D5/16 C5/16 Bb4/16 A4/16 Bb4/16 A4/16 G4/16 F4/16 G4/16 F4/16 Eb4/16',
  // 31-34
  'D4/8 G4/16 F4/16 E4/16 F4/16 E4/16 D4/16 C4/16 D4/16 C4/16 Bb3/16',
  'A3/16 Bb3/16 A3/16 G3/16 F3/8 F4/16 E4/16 F4/8 Bb3/8',
  'Bb3/8 F4/8 A3/8 F4/8 G3/8 E4/8',
  '[A3 C4 F4]/4 r/4 r/4'
] as const;

const LOWER_MEASURES = [
  // 1-5
  'r/2.',
  'r/8 F3/8 A3/8 F3/8 C4/8 F3/8',
  'F4/8 E4/16 D4/16 C4/16 D4/16 C4/16 Bb3/16 A3/16 Bb3/16 A3/16 G3/16',
  'F3/8 A3/8 C4/8 A3/8 F4/8 C4/8',
  'A4/16 C5/16 Bb4/16 C5/16 A4/16 C5/16 Bb4/16 C5/16 A4/16 C5/16 Bb4/16 C5/16',
  // 6-10
  'F4/16 A4/16 G4/16 A4/16 F4/16 A4/16 G4/16 A4/16 F4/16 A4/16 G4/16 A4/16',
  'D4/16 F4/16 E4/16 F4/16 D4/16 F4/16 E4/16 F4/16 D4/16 F4/16 E4/16 F4/16',
  'B3/8 G3/8 C4/8 G3/8 E4/8 C4/8',
  'F4/16 G4/16 F4/16 E4/16 D4/16 E4/16 D4/16 C4/16 B3/16 C4/16 B3/16 A3/16',
  'G3/8 C4/16 B3/16 A3/16 B3/16 A3/16 G3/16 F3/16 G3/16 F3/16 E3/16',
  // 11-15
  'D3/16 E3/16 D3/16 C3/16 G3/16 F3/16 E3/16 F3/16 G3/8 G2/8',
  'r/8 C3/8 E3/8 C3/8 G3/8 C3/8',
  'C4/8 B3/16 A3/16 G3/16 A3/16 G3/16 F3/16 E3/16 F3/16 E3/16 D3/16',
  'C3/8 E3/8 G3/8 E3/8 C4/8 G3/8',
  'Eb4/8 F#3/8 Eb4/8 F#3/8 Eb4/8 F#3/8',
  // 16-20
  'G3/8 F3/16 Eb3/16 D3/16 Eb3/16 D3/16 C3/16 Bb2/16 C3/16 Bb2/16 A2/16',
  'G2/8 G3/8 Bb3/8 G3/8 D4/8 G3/8',
  'G4/8 F4/16 Eb4/16 D4/16 Eb4/16 D4/16 C4/16 Bb3/16 C4/16 Bb3/16 A3/16',
  'G3/16 F3/16 G3/16 E4/16 G3/16 E4/16 F3/16 E4/16 G3/16 E4/16 E3/16 E4/16',
  'F3/16 E3/16 F3/16 D4/16 F3/16 D4/16 E3/16 D4/16 F3/16 D4/16 D3/16 D4/16',
  // 21-25
  'Bb3/8 G3/8 E3/8 G3/8 C3/8 E3/8',
  'A3/8 F3/8 D3/8 F3/8 B2/8 D3/8',
  'G3/8 E3/8 C#3/8 E3/8 A2/8 C#3/8',
  'D2/16 D3/16 C3/16 D3/16 G2/16 D3/16 A2/16 D3/16 Bb2/16 D3/16 G2/16 D3/16',
  'C2/16 C3/16 Bb2/16 C3/16 F2/16 C3/16 G2/16 C3/16 A2/16 C3/16 F2/16 C3/16',
  // 26-30
  'Bb2/8 D3/8 F3/8 D3/8 Bb3/8 F3/8',
  'D4/16 F4/16 Eb4/16 F4/16 D4/16 F4/16 Eb4/16 F4/16 D4/16 F4/16 Eb4/16 F4/16',
  'Bb3/16 D4/16 C4/16 D4/16 Bb3/16 D4/16 C4/16 D4/16 Bb3/16 D4/16 C4/16 D4/16',
  'G3/16 Bb3/16 A3/16 Bb3/16 G3/16 Bb3/16 A3/16 Bb3/16 G3/16 Bb3/16 A3/16 Bb3/16',
  'E3/8 C3/8 F3/8 C3/8 A3/8 F3/8',
  // 31-34
  'Bb3/16 C4/16 Bb3/16 A3/16 G3/16 A3/16 G3/16 F3/16 E3/16 F3/16 E3/16 D3/16',
  'C3/8 F3/16 E3/16 D3/16 E3/16 D3/16 C3/16 Bb2/16 C3/16 Bb2/16 A2/16',
  'G2/16 A2/16 G2/16 F2/16 C3/16 Bb2/16 A2/16 Bb2/16 C3/8 C2/8',
  'F2/4 r/4 r/4'
] as const;

/** Number of measures in BWV 779. */
export const BACH_INVENTION_8_MEASURE_COUNT = 34;

/** Default tempo of the bundled invention in quarter-note beats per minute. */
export const BACH_INVENTION_8_BEATS_PER_MINUTE = 104;

/** Instrument assignments offered by {@link createBachInvention8Arrangement}. */
export type BachInvention8Arrangement = 'percussion' | 'piano' | 'harpAndMarimba';

const ARRANGEMENT_INSTRUMENTS: Record<BachInvention8Arrangement, readonly [string, string]> = {
  piano: ['piano', 'piano'],
  // Marimba range A1..C7 (MIDI 33..96) covers the upper voice (F4..C6).
  percussion: ['marimba', 'piano'],
  harpAndMarimba: ['marimba', 'harp']
};

/**
 * Builds Invention No. 8 in F major, BWV 779, both voices complete, with the chosen instruments.
 * Parts are `upper` (right hand) and `lower` (left hand), in 3/4 at quarter = 104 BPM.
 */
export function createBachInvention8Arrangement(
  arrangement: BachInvention8Arrangement = 'percussion'
): Score {
  const [upperInstrument, lowerInstrument] = ARRANGEMENT_INSTRUMENTS[arrangement];
  return createScore({
    title: 'Invention No. 8 in F major, BWV 779',
    composer: 'Johann Sebastian Bach',
    beatsPerMinute: BACH_INVENTION_8_BEATS_PER_MINUTE,
    timeSignature: [3, 4],
    parts: [
      {id: 'upper', instrument: upperInstrument, notation: UPPER_MEASURES.join(' | ')},
      {id: 'lower', instrument: lowerInstrument, notation: LOWER_MEASURES.join(' | ')}
    ]
  });
}

/** Invention No. 8 in F major, BWV 779, with both voices on piano. */
export const BACH_INVENTION_8_SCORE: Score = createBachInvention8Arrangement('piano');
