// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUFeatureConflationParameters} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import {building, rectangle, type Feature, type Ring} from './feature-conflation-reference';

/** All seven classes; inputs have no coincident features within either dataset. */
export const CHANGE_SCENE = {
  left: [
    building(0, 0, 2, 1),
    building(10, 0, 12, 1),
    building(20, 0, 24, 2),
    building(30, 0, 32, 2),
    building(32, 0, 34, 2),
    building(40, 0, 42, 2),
    building(50, 0, 54, 1)
  ],
  right: [
    building(0, 0, 2, 1),
    building(10.5, 0, 12.5, 1),
    building(20, 0, 22, 2),
    building(22, 0, 24, 2),
    building(30, 0, 34, 2),
    building(50, 0, 52, 2),
    building(60, 0, 62, 2)
  ]
};

/** A transitive alternating path: L0--R0--L1--R1--L2--R2. */
export const CHAIN_SCENE = {
  left: [building(0, 0, 2, 1), building(2, 0, 4, 1), building(4, 0, 6, 1)],
  right: [building(1, 0, 3, 1), building(3, 0, 5, 1), building(5, 0, 7, 1)]
};

export const TIE_SCENE = {
  left: [building(0, 0, 2, 1), building(10, 0, 12, 1)],
  right: [
    building(0.5, 0, 2.5, 1),
    building(-0.5, 0, 1.5, 1),
    building(10.5, 0, 12.5, 1),
    building(9.5009765625, 0, 11.5009765625, 1)
  ]
};

const concave: Feature = [
  [
    [
      [0, 0],
      [3, 0],
      [3, 1],
      [1, 1],
      [1, 3],
      [0, 3]
    ]
  ]
];
const withHole: Feature = [[rectangle(10, 0, 14, 4), [...rectangle(11, 1, 13, 3)]]];
const multiple: Feature = [[rectangle(20, 0, 22, 1)], [[...rectangle(23, 0, 24, 1)].reverse()]];
const diamond: Feature = [
  [
    [
      [30, 1],
      [31, 0],
      [32, 1],
      [31, 2]
    ]
  ]
];
const slanted: Feature = [
  [
    [
      [40, 0],
      [44, 0],
      [45, 1],
      [41, 1]
    ]
  ]
];

function rightTriangle(horizontal: number, vertical: number): Feature {
  return [
    [
      [
        [horizontal, vertical],
        [horizontal + 4, vertical],
        [horizontal, vertical + 4]
      ]
    ]
  ];
}

const reflectedSlanted: Feature = [
  [
    [
      [40, 0],
      [44, 0],
      [45, -1],
      [41, -1]
    ]
  ]
];

export const GEOMETRY_SCENE = {
  left: [concave, withHole, multiple, diamond, slanted, rightTriangle(60, 0)],
  right: [
    building(0.5, 0.5, 2.5, 2.5),
    building(11, 1, 13, 3),
    building(20, 0, 24, 1),
    building(30, 0, 32, 2),
    reflectedSlanted,
    rightTriangle(61, 1)
  ]
};

const nearSquare = building(-0.500006, -0.5, 0.500006, 0.5);
const verticalRectangle = building(-0.25, -0.875, 0.25, 0.875);

export function anisotropyScene(angle: number) {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const rotate = (feature: Feature): Feature =>
    feature.map(polygon =>
      polygon.map(ring =>
        ring.map(([horizontal, vertical]) => [
          cosine * horizontal - sine * vertical,
          sine * horizontal + cosine * vertical
        ])
      )
    );
  return {left: [rotate(nearSquare)], right: [rotate(verticalRectangle)]};
}

export const PACKED_SPLIT_SCENE = {
  left: [building(0, 0, 2, 1)],
  right: [building(0, 0, 1, 1), building(1, 0, 2, 1)]
};
export const ROUNDS_TO_HALF = 0.50000001;
export const NEXT_FLOAT_ABOVE_HALF = 0.5 + 2 ** -24;

const distant = 2 ** 26;
const thinRing: Ring = [
  [distant, 0],
  [distant, 1],
  [1, 1],
  [1, distant],
  [0, distant],
  [0, 0]
];

export const THIN_RING_ROTATIONS = thinRing.map((_, start) => [
  ...thinRing.slice(start),
  ...thinRing.slice(0, start)
]);

export const CENTROID_CANCELLATION_PAIR: readonly [Feature, Feature] = [
  building(-distant, -distant, distant, distant),
  building(0, 0, 1, 1)
];

export const ALIGNED_WIDTH_PAIR = {
  left: building(0, 0, 7, 1),
  right: building(distant, 0, distant + 8, 1),
  parameters: {
    searchDistance: distant,
    minimumMatchScore: 0.2,
    minimumMovedAreaRatio: 0.8
  } satisfies GPUFeatureConflationParameters
};

const triangle: Ring = [
  [0, 0],
  [16384, 16382],
  [0, 1024]
];
const changedTriangle: Ring = [triangle[0], [8191, 8190], ...triangle.slice(1)];
export const BOUNDARY_DEVIATION_PAIR = {
  left: [[triangle]] satisfies Feature,
  right: [[changedTriangle]] satisfies Feature,
  parameters: {
    unchangedDistance: 0,
    minimumMovedAreaRatio: 1
  } satisfies GPUFeatureConflationParameters,
  expectedDistance: 2 / Math.hypot(16384, 16382)
};

const unitSquares = [building(0, 0, 1, 1), building(3, 0, 4, 1), building(6, 0, 7, 1)];
export const ONE_THIRD_SPLIT_SCENE = {left: [unitSquares.flat()], right: unitSquares};
