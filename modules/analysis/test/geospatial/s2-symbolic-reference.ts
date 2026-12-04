// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Direction = readonly [number, number, number];
type OrientationPoints = readonly [Direction, Direction, Direction];
type CrossingPoints = readonly [Direction, Direction, Direction, Direction];

const EAST: Direction = [1, 0, 0];
const WEST: Direction = [-1, 0, 0];
const NORTH: Direction = [0, 1, 0];
const POLE: Direction = [0, 0, 1];
const LEAST_FLOAT32 = 2 ** -149;
const FLOAT32_STEP = 2 ** -23;
const CANCELLATION_FIRST: Direction = [1, 1 - FLOAT32_STEP, 1 - 2 * FLOAT32_STEP];
const CANCELLATION_SECOND: Direction = [
  1 - FLOAT32_STEP,
  1 - 2 * FLOAT32_STEP,
  1 - 3 * FLOAT32_STEP
];

// Expected values follow the leading determinant term after S2 perturbation, or the
// exact unperturbed determinant for nonzero rows. No production code supplies the signs.
const ORIENTATION_CASES: readonly [
  points: OrientationPoints,
  geometric: number,
  symbolic: number,
  band: number
][] = [
  // WEST < NORTH < EAST. Raising WEST in z gives a negative determinant in
  // that order, so EAST, NORTH, WEST has positive sign.
  [[EAST, NORTH, WEST], 0, 1, 2],
  // Same geometry at subnormal scale. The leading cofactor is -2^-298 in sorted order.
  [
    [
      [LEAST_FLOAT32, 0, 0],
      [0, LEAST_FLOAT32, 0],
      [-LEAST_FLOAT32, 0, 0]
    ],
    0,
    1,
    2
  ],
  // First nonzero cofactor is in y. Flipping EAST to WEST preserves the final sign.
  [[EAST, POLE, [1, 0, 1]], 0, 1, 2],
  [[WEST, POLE, [1, 0, 1]], 0, 1, 2],
  // The two largest points are in the yz plane, so moving the smallest in x leads.
  [[[0, -1, 0], POLE, NORTH], 0, -1, 2],
  // Reversing the pole flips the x cofactor while the later -C_y stays negative.
  [[[0, -1, 0], [0, 0, -1], NORTH], 0, 1, 2],
  // With parallel largest points, the smallest point's negative y makes the
  // middle point's z perturbation decisive before products of perturbations.
  [[[0, -1, 0], [0.5, 0, 0], EAST], 0, -1, 2],
  // For x, y and z axis triples the first nonzero term has two perturbations.
  [[[0.25, 0, 0], [0.5, 0, 0], EAST], 0, 1, 2],
  [[[0, 0.25, 0], [0, 0.5, 0], NORTH], 0, -1, 2],
  [
    [
      [0, 0, -1],
      [0, 0, -0.5],
      [0, 0, -0.25]
    ],
    0,
    -1,
    2
  ],
  // With the largest on the positive z axis, the smallest's negative x makes
  // the middle point's y perturbation dominate the two-perturbation term.
  [[WEST, [0, 0, 0.5], POLE], 0, -1, 2],
  [[EAST, NORTH, [1, -0, 0]], 0, 0, 2],
  // A nonzero determinant below the band wins even when the symbolic tie would
  // have had the opposite sign.
  [[EAST, NORTH, [-1, 0, -LEAST_FLOAT32]], -1, -1, 2],
  // Equally spaced rows have exact determinant zero. In sorted order the
  // cofactor in z is one squared step and reversing that order flips the sign.
  // Decreasing the third z by one step instead gives an exact positive cubed
  // step, far below the guarded float64 bound for these near-unit coordinates.
  [
    [
      CANCELLATION_FIRST,
      CANCELLATION_SECOND,
      [1 - 2 * FLOAT32_STEP, 1 - 3 * FLOAT32_STEP, 1 - 4 * FLOAT32_STEP]
    ],
    0,
    -1,
    2
  ],
  [
    [
      CANCELLATION_FIRST,
      CANCELLATION_SECOND,
      [1 - 2 * FLOAT32_STEP, 1 - 3 * FLOAT32_STEP, 1 - 5 * FLOAT32_STEP]
    ],
    1,
    1,
    2
  ],
  [[EAST, NORTH, POLE], 1, 1, 1],
  [[EAST, NORTH, [Infinity, 0, 0]], 0, 0, 3]
];

const ORIENTATION_PERMUTATIONS = [
  [0, 1, 2, 1],
  [1, 2, 0, 1],
  [2, 0, 1, 1],
  [1, 0, 2, -1],
  [0, 2, 1, -1],
  [2, 1, 0, -1]
] as const;

const CROSSING_CASES: readonly [
  points: CrossingPoints,
  geometric: number,
  symbolic: number,
  band: number
][] = [
  // Interleaved equatorial arcs. Every triple in sorted y order has positive
  // sign (the z cofactor is the difference between the two larger y values).
  // The signs of ABC, ABD, CDA, CDB are therefore -, +, +, -.
  [
    [
      [1, -1, 0],
      [1, 0.5, 0],
      [1, -0.5, 0],
      [1, 1, 0]
    ],
    0,
    1,
    2
  ],
  // Adjacent disjoint equatorial arcs and nested equatorial arcs.
  [
    [
      [1, -1, 0],
      [1, -0.5, 0],
      [1, 0.5, 0],
      [1, 1, 0]
    ],
    0,
    0,
    2
  ],
  [
    [
      [1, -1, 0],
      [1, 1, 0],
      [1, -0.5, 0],
      [1, 0.5, 0]
    ],
    0,
    0,
    2
  ],
  // The symbolic equatorial sign puts the touching endpoint opposite the elevated endpoint.
  [[[1, -1, 0], [1, 1, 0], EAST, [1, 0, 1]], 0, 1, 2],
  // Raising the touching endpoint puts both endpoints on the same side.
  // The determinant 2^-21 is below the band and must survive refinement.
  [
    [
      [1, -1, 0],
      [1, 1, 0],
      [1, 0, 2 ** -22],
      [1, 0, 1]
    ],
    0,
    0,
    2
  ],
  // A shared vertex also prevents an interior crossing.
  [
    [
      [1, -1, 0],
      [1, 1, 0],
      [1, 1, -0],
      [1, 0, 1]
    ],
    0,
    0,
    2
  ],
  [[EAST, EAST, [1, 0, -1], [1, 0, 1]], 0, 0, 2],
  // Perturbing WEST in +z selects the northern semicircle for WEST–EAST.
  [[WEST, EAST, [0, -1, 1], [0, 1, 1]], 0, 1, 2],
  [[WEST, EAST, [0, -1, -1], [0, 1, -1]], 0, 0, 2],
  // The two great circles intersect at both ±x. These arcs select the same
  // antipode in the first row and different antipodes in the second.
  [
    [
      [1, -1, 0],
      [1, 1, 0],
      [1, 0, -1],
      [1, 0, 1]
    ],
    1,
    1,
    1
  ],
  [
    [
      [1, -1, 0],
      [1, 1, 0],
      [-1, 0, -1],
      [-1, 0, 1]
    ],
    0,
    0,
    0
  ],
  // A certified conflict rules out a crossing even when one side is exactly zero.
  [[EAST, NORTH, [1, 0, 1], [1, 0, 0.5]], 0, 0, 0],
  [[EAST, NORTH, [0, 0, 0], POLE], 0, 0, 3]
];

const CROSSING_PERMUTATIONS = [
  [0, 1, 2, 3],
  [1, 0, 2, 3],
  [0, 1, 3, 2],
  [1, 0, 3, 2],
  [2, 3, 0, 1],
  [3, 2, 0, 1],
  [2, 3, 1, 0],
  [3, 2, 1, 0]
] as const;

function packColumn(rows: readonly (readonly Direction[])[], column: number): Float32Array {
  return Float32Array.from(rows.flatMap(row => row[column]));
}

export function getS2SymbolicFixture(predicate: 'orientation' | 'crossing') {
  const rows =
    predicate === 'orientation'
      ? ORIENTATION_CASES.flatMap(([points, geometric, symbolic, band]) =>
          ORIENTATION_PERMUTATIONS.map(([first, second, third, parity]) => ({
            points: [points[first], points[second], points[third]],
            geometric: geometric ? parity * geometric : 0,
            symbolic: symbolic ? parity * symbolic : 0,
            band: Math.abs(band) === 1 ? parity * band : band
          }))
        )
      : CROSSING_CASES.flatMap(([points, geometric, symbolic, band]) =>
          CROSSING_PERMUTATIONS.map(([first, second, third, fourth]) => ({
            points: [points[first], points[second], points[third], points[fourth]],
            geometric,
            symbolic,
            band
          }))
        );
  const directions = rows.map(row => row.points);
  return {
    input: {
      first: packColumn(directions, 0),
      second: packColumn(directions, 1),
      third: packColumn(directions, 2),
      ...(predicate === 'crossing' ? {fourth: packColumn(directions, 3)} : {})
    },
    geometric: rows.map(row => row.geometric),
    symbolic: rows.map(row => row.symbolic),
    band: rows.map(row => row.band),
    validity: rows.map(row => Number(row.band !== 3)),
    uncertainCount: rows.filter(row => row.band === 2).length,
    invalidCount: rows.filter(row => row.band === 3).length
  };
}
