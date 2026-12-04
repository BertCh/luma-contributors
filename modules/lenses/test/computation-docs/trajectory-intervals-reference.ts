// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Hand-derived reference for the three tracks in the crossing scene. Times here are seconds. */
export function referenceCrossing() {
  // Track 0 stays away. On the legs of track 1, x(t) is t−14 and 22−t respectively.
  // Track 2 stays at x=0 over [12,24]. Solving |x(t)| <= 2 gives these disjoint intervals.
  const intervals = [
    [12, 16],
    [20, 24]
  ] as const;
  const lowerTrackStart = 10;
  const sumLengths = (visits: readonly (readonly [number, number])[]) =>
    visits.reduce((total, [first, last]) => total + (last - first), 0);
  return {
    intervals,
    pairTracks: [1],
    pairPartners: [2],
    firstTimes: [intervals[0][0] - lowerTrackStart],
    closestTimes: [14 - lowerTrackStart],
    durations: [sumLengths(intervals)],
    minimumDistances: [0],
    pairCount: [1],
    pairRequiredCount: [1],
    pairOverflow: [0],
    entryOverflow: [0],
    hitOverflow: [0],
    candidateOverflow: [0]
  };
}

/** With lateral separation 0.75 and radius 1.25, horizontal displacement is limited to 1. */
export function referenceOffsetCrossing() {
  // sqrt(1.25² - 0.75²) = 1. The overlap begins at 12, before the first entry at 13.
  return {
    ...referenceCrossing(),
    intervals: [
      [13, 15],
      [21, 23]
    ] as const,
    minimumDistances: [0.75],
    firstTimes: [13 - 10],
    durations: [15 - 13 + (23 - 21)]
  };
}

export function referenceRecursions() {
  // For each fix, read the visits from the time needed to travel two metres along its own track.
  // The stationary tracks never leave the disc. The moving track reverses at the +4 m fix.
  const summaries = [
    {time: 2, end: 26, visits: [[2, 26]]},
    {time: 26, end: 26, visits: [[2, 26]]},
    {
      time: 10,
      end: 26,
      visits: [
        [10, 12],
        [24, 26]
      ]
    },
    {time: 18, end: 26, visits: [[16, 20]]},
    {
      time: 26,
      end: 26,
      visits: [
        [10, 12],
        [24, 26]
      ]
    },
    {time: 12, end: 24, visits: [[12, 24]]},
    {time: 24, end: 24, visits: [[12, 24]]}
  ];
  const exits = summaries.map(
    ({time, visits}) => visits.find(([first, last]) => first <= time && time <= last)![1]
  );
  return {
    revisits: summaries.map(({visits}) => visits.length - 1),
    residenceTimes: summaries.map(({visits}) =>
      visits.reduce((total, [first, last]) => total + (last - first), 0)
    ),
    firstPassageTimes: summaries.map(({time}, row) => exits[row] - time),
    firstPassageCensored: summaries.map(({end}, row) => Number(exits[row] === end)),
    candidateOverflow: [0]
  };
}

/** Exact input words, independently written around the carry at relative second 13. */
export const EXPECTED_TIMESTAMP_WORDS = [
  0xfffffff5, 10, 13, 11, 0xfffffffd, 10, 5, 11, 13, 11, 0xffffffff, 10, 11, 11
] as const;
