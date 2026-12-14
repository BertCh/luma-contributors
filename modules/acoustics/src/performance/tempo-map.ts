// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TempoChange, TempoMap} from './score-types';

const cumulativeSecondsByMap = new WeakMap<TempoMap, readonly number[]>();

/**
 * Creates an immutable tempo map starting at beat zero. The last change at a duplicate beat wins.
 * Cumulative seconds are computed once. Each query takes O(log n) in the number of tempo changes,
 * with a binary search and one linear interpolation. Structural maps are prepared on demand.
 */
export function createTempoMap(changes: readonly TempoChange[]): TempoMap {
  const changesByBeat = new Map<number, TempoChange>();
  for (const {beat, beatsPerMinute} of changes) {
    if (!Number.isFinite(beat) || beat < 0) {
      throw new RangeError('Tempo change beat must be finite and nonnegative');
    }
    if (!Number.isFinite(beatsPerMinute) || beatsPerMinute <= 0) {
      throw new RangeError('Tempo change beatsPerMinute must be finite and positive');
    }
    changesByBeat.set(beat, Object.freeze({beat: beat === 0 ? 0 : beat, beatsPerMinute}));
  }
  if (!changesByBeat.has(0)) {
    throw new RangeError('The first tempo change must be at beat 0');
  }
  const orderedChanges = [...changesByBeat.values()].sort((left, right) => left.beat - right.beat);
  const tempoMap: TempoMap = Object.freeze({changes: Object.freeze(orderedChanges)});
  const cumulativeSeconds = [0];
  for (let index = 1; index < orderedChanges.length; index++) {
    const previous = orderedChanges[index - 1];
    const seconds =
      cumulativeSeconds[index - 1] +
      (orderedChanges[index].beat - previous.beat) * (60 / previous.beatsPerMinute);
    if (!Number.isFinite(seconds) || seconds <= cumulativeSeconds[index - 1]) {
      throw new RangeError('Tempo change seconds must be representable and strictly increasing');
    }
    cumulativeSeconds.push(seconds);
  }
  cumulativeSecondsByMap.set(tempoMap, cumulativeSeconds);
  return tempoMap;
}

/** Converts quarter-note beats to seconds. Negative beats use the first tempo. */
export function convertBeatsToSeconds(tempoMap: TempoMap, beat: number): number {
  const map = getPreparedMap(tempoMap);
  const {changes} = map;
  let lower = 0;
  let upper = changes.length;
  while (lower + 1 < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (changes[middle].beat <= beat) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  const change = changes[lower];
  return getCumulativeSeconds(map)[lower] + (beat - change.beat) * (60 / change.beatsPerMinute);
}

/** Converts seconds to quarter-note beats. Negative seconds use the first tempo. */
export function convertSecondsToBeats(tempoMap: TempoMap, seconds: number): number {
  const map = getPreparedMap(tempoMap);
  const cumulativeSeconds = getCumulativeSeconds(map);
  let lower = 0;
  let upper = cumulativeSeconds.length;
  while (lower + 1 < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (cumulativeSeconds[middle] <= seconds) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  const change = map.changes[lower];
  return change.beat + (seconds - cumulativeSeconds[lower]) / (60 / change.beatsPerMinute);
}

// Structural maps remain supported, including maps deserialized from JSON.
function getPreparedMap(tempoMap: TempoMap): TempoMap {
  return cumulativeSecondsByMap.has(tempoMap) ? tempoMap : createTempoMap(tempoMap.changes);
}

function getCumulativeSeconds(tempoMap: TempoMap): readonly number[] {
  return cumulativeSecondsByMap.get(tempoMap)!;
}
