// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ClosestApproachTrack} from './closest-approach-oracle';

type EncounterFixture = {
  name: string;
  tracks: [ClosestApproachTrack, ClosestApproachTrack];
  radius: number;
};

export function horizontalTrack(
  coordinates: number[],
  times: number[],
  height = 0
): ClosestApproachTrack {
  return {positions: coordinates.map(coordinate => [coordinate, height]), times};
}

function stationaryTrack(coordinate: number, times: number[], height = 0): ClosestApproachTrack {
  return horizontalTrack(
    times.map(() => coordinate),
    times,
    height
  );
}

const longClock = 2 ** 25;
const lateStart = longClock + 4;
const smallMotion = 2 ** -26;
const translatedHeight = 2 ** 45;

export const clockIntervalFixtures: EncounterFixture[] = [
  {
    name: '05 uses endpoint weights at the short overlap',
    tracks: [horizontalTrack([-longClock, 4], [-longClock, 4]), stationaryTrack(0.75, [0, 1])],
    radius: 0.125
  },
  {
    name: '06 resolves motion at the midpoint of a long segment',
    tracks: [
      horizontalTrack([-longClock, longClock], [-longClock, longClock]),
      stationaryTrack(0.75, [0, 1])
    ],
    radius: 0.125
  },
  {
    name: '17/18 preserves the one-tick stationary overlap',
    tracks: [stationaryTrack(0, [-longClock, 4]), stationaryTrack(0, [0, 1])],
    radius: 1
  },
  {
    name: '18 excludes the one-tick gap',
    tracks: [stationaryTrack(0, [-longClock, 0]), stationaryTrack(0, [1, 2])],
    radius: 1
  },
  {
    name: '19 publishes the actual boundary four ticks after the rounded rebase',
    tracks: [
      stationaryTrack(0, [0, 2, lateStart + 32]),
      stationaryTrack(0, [lateStart, lateStart + 8])
    ],
    radius: 1
  },
  ...[2 ** 23, 2 ** 24].flatMap(height =>
    [0.25, 0.75].map(radius => ({
      name: `07 staggered translation ${height} at radius ${radius}`,
      tracks: [
        stationaryTrack(0, [1, 2], height),
        {
          positions: [
            [0, height],
            [0, height + 2]
          ],
          times: [0, 4]
        }
      ] as EncounterFixture['tracks'],
      radius
    }))
  ),
  {
    name: '16 retains the interpolated offset when overlap starts a quarter into a wide diagonal',
    tracks: [
      {
        positions: [
          [0, 2],
          [0, 4]
        ],
        times: [2 ** 25, 2 ** 27]
      },
      {
        positions: [
          [2 ** 26, 2 ** 26],
          [-(2 ** 26), -(2 ** 26)]
        ],
        times: [0, 2 ** 27]
      }
    ],
    radius: 2
  }
];

const shortRadius = 2 ** -61;
const diagonalExtent = 2 ** 26;

export const circleIntervalFixtures: EncounterFixture[] = [
  ...[1, 2 ** 105].map(span => ({
    name: `03 finds the closest end across span ${span}`,
    tracks: [
      horizontalTrack([0, smallMotion], [0, span], translatedHeight),
      stationaryTrack(1, [0, span], translatedHeight)
    ] as EncounterFixture['tracks'],
    radius: 2
  })),
  ...[1, -1].map(direction => ({
    name: `04 preserves half the span at the radius, direction ${direction}`,
    tracks: [
      horizontalTrack(
        [direction * smallMotion, -direction * smallMotion],
        [0, 2 ** 105],
        translatedHeight
      ),
      stationaryTrack(1, [0, 2 ** 105], translatedHeight)
    ] as EncounterFixture['tracks'],
    radius: 1
  })),
  ...[8192, 2 ** 30, 2 ** 80].map(extent => ({
    name: `01 preserves a two-unit centre crossing at extent ${extent}`,
    tracks: [
      horizontalTrack([extent, -extent], [0, 2 * extent]),
      stationaryTrack(0, [0, 2 * extent])
    ] as EncounterFixture['tracks'],
    radius: 1
  })),
  {
    name: '08 retains a tiny perpendicular offset on an axis-aligned crossing',
    tracks: [
      horizontalTrack([2 ** 80, -(2 ** 80)], [0, 2 ** 81]),
      stationaryTrack(0, [0, 2 ** 81], shortRadius / 2)
    ],
    radius: shortRadius
  },
  {
    name: '08 retains a tiny perpendicular offset on a diagonal crossing',
    tracks: [
      {
        positions: [
          [2 ** 100, 2 ** 100],
          [-(2 ** 100), -(2 ** 100)]
        ],
        times: [0, 2 ** 101]
      },
      stationaryTrack(0, [0, 2 ** 101], shortRadius / 2)
    ],
    radius: shortRadius
  },
  {
    name: '08 preserves a full two-radius chord around a tiny along-track offset',
    tracks: [
      horizontalTrack([2 ** 100, -(2 ** 100)], [0, 2 ** 101]),
      stationaryTrack(shortRadius / 2, [0, 2 ** 101])
    ],
    radius: shortRadius
  },
  ...[0, 4 * 2 ** -120].map(height => ({
    name: `09 wide diagonal with stationary offset ${height}`,
    tracks: [
      {
        positions: [
          [2 ** 120, 2 ** 120],
          [-(2 ** 120), -(2 ** 120)]
        ],
        times: [0, 2 ** 121]
      },
      stationaryTrack(0, [0, 2 ** 121], height)
    ] as EncounterFixture['tracks'],
    radius: 2 ** -120
  })),
  {
    name: '11 recovers a two-tick crossing when displacement exceeds float32',
    tracks: [horizontalTrack([2 ** 127, -(2 ** 127)], [0, 256]), stationaryTrack(0, [0, 256])],
    radius: 2 ** 120
  },
  ...[1, 2].map(height => ({
    name: `12 distinguishes a touch from a near miss at height ${height}`,
    tracks: [
      horizontalTrack([8192, -8192], [0, 16384], height),
      stationaryTrack(0, [0, 16384])
    ] as EncounterFixture['tracks'],
    radius: 1
  })),
  {
    name: '13 clips the exit at the end of a long segment',
    tracks: [horizontalTrack([8192, 0.5], [0, 8191.5]), stationaryTrack(0, [0, 8191.5])],
    radius: 1
  },
  ...[1, Math.fround(Math.SQRT2), 2].map(radius => ({
    name: `14 wide diagonal with a four-unit endpoint offset at radius ${radius}`,
    tracks: [
      {
        positions: [
          [diagonalExtent, diagonalExtent],
          [-diagonalExtent, -diagonalExtent + 4]
        ],
        times: [0, 2 * diagonalExtent]
      },
      stationaryTrack(0, [0, 2 * diagonalExtent])
    ] as EncounterFixture['tracks'],
    radius
  })),
  ...[2, 3].map(radius => ({
    name: `15 moving partner offsets the diagonal at radius ${radius}`,
    tracks: [
      {
        positions: [
          [0, 2],
          [0, 4]
        ],
        times: [0, 2 * diagonalExtent]
      },
      {
        positions: [
          [diagonalExtent, diagonalExtent],
          [-diagonalExtent, -diagonalExtent]
        ],
        times: [0, 2 * diagonalExtent]
      }
    ] as EncounterFixture['tracks'],
    radius
  }))
];

export const recursionIntervalFixtures = [
  ...[8192, 2 ** 30, 2 ** 80, 2 ** 100].map(extent => ({
    name: `02/10 residence and first passage at extent ${extent}`,
    track: horizontalTrack([0, extent, -extent], [0, extent, 3 * extent]),
    radius: extent === 2 ** 100 ? shortRadius : 1
  })),
  ...[1, 2].map(radius => ({
    name: `12 recursion at radius ${radius} for a long pass at height two`,
    track: {
      positions: [
        [0, 0],
        [0, 2],
        [8192, 2],
        [-8192, 2]
      ],
      times: [0, 2, 8194, 24578]
    } as ClosestApproachTrack,
    radius
  })),
  ...[1, Math.fround(Math.SQRT2), 2].map(radius => ({
    name: `14 recursion with a four-unit endpoint offset at radius ${radius}`,
    track: {
      positions: [
        [0, 0],
        [diagonalExtent, diagonalExtent],
        [-diagonalExtent, -diagonalExtent + 4]
      ],
      times: [0, diagonalExtent, 3 * diagonalExtent]
    } as ClosestApproachTrack,
    radius
  }))
];

const recursionClippingExtent = 2 ** 80;
export const recursionWidthClipFixtures = [
  {
    name: 'return ends before the chord centre',
    track: horizontalTrack(
      [0, recursionClippingExtent, 0.5],
      [0, recursionClippingExtent, 2 * recursionClippingExtent]
    ),
    radius: 1,
    expectedResidence: 1.5
  },
  {
    name: 'return ends beyond the chord centre',
    track: horizontalTrack(
      [0, recursionClippingExtent, -0.5],
      [0, recursionClippingExtent, 2 * recursionClippingExtent]
    ),
    radius: 1,
    expectedResidence: 2.5
  },
  {
    name: 'diagonal return retains its perpendicular offset at the end',
    track: {
      positions: [
        [0, 0],
        [recursionClippingExtent, recursionClippingExtent],
        [0, 0.5]
      ],
      times: [0, recursionClippingExtent, 2 * recursionClippingExtent]
    } satisfies ClosestApproachTrack,
    radius: 1,
    // Outgoing speed sqrt(2). On return the endpoint has along and perpendicular magnitudes
    // 1/sqrt(8), so its time inside is (sqrt(7/8) - 1/sqrt(8)) / sqrt(2).
    expectedResidence: Math.SQRT1_2 + (Math.sqrt(7) - 1) / 4
  }
];

export const scaledOverlapClockFixture: EncounterFixture = {
  name: '19 uses the actual overlap boundary after a change of time units',
  tracks: [
    stationaryTrack(0, [0, 2 ** -24, 1 + 36 * 2 ** -25]),
    stationaryTrack(0, [1 + 4 * 2 ** -25, 1 + 20 * 2 ** -25])
  ],
  radius: 1
};

export const rescaledNearMissFixture: EncounterFixture = {
  name: '07 rejects a staggered near miss below the former coordinate floor',
  tracks: [
    stationaryTrack(0, [1, 2], 1024),
    {
      positions: [
        [0, 1024],
        [0, 1024 + 2 ** -13]
      ],
      times: [0, 4]
    }
  ],
  radius: 2 ** -16
};

export const adjacentTangencyHeights = [1 - 2 ** -24, 1, 1 + 2 ** -23];

const publicationBase = 2 ** 25;
export const publicationMidpointFixture: EncounterFixture = {
  name: 'round a local root just above the float32 publication midpoint',
  tracks: [
    stationaryTrack(0, [0, publicationBase, publicationBase + 4]),
    horizontalTrack([2, 2 ** -50], [publicationBase, publicationBase + 4])
  ],
  radius: 1
};

const tiedEntryBase = 2 ** 52;
const longDuration = 2 ** 24;
export const tiedEntryPrecisionFixture: EncounterFixture = {
  name: 'sum the long hit and two one-tick hits at the same published entry time',
  tracks: [
    stationaryTrack(0, [
      0,
      tiedEntryBase,
      tiedEntryBase + longDuration,
      tiedEntryBase + longDuration + 1,
      tiedEntryBase + longDuration + 2
    ]),
    stationaryTrack(0, [tiedEntryBase, tiedEntryBase + longDuration + 2])
  ],
  radius: 1
};

export const wideEndpointResidualFixture: EncounterFixture = {
  name: 'reject a tangent outside the overlap whose endpoint residual spans more than 512 bits',
  tracks: [
    stationaryTrack(0, [1, 2]),
    {
      positions: [
        [2 ** 120, 0],
        [2 ** 120, 2 ** -100]
      ],
      times: [0, 2 ** 100]
    }
  ],
  radius: 2 ** 120
};
