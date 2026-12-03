// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const SMALL = 2 ** -23;
const LEAST_FLOAT32 = 2 ** -149;

type Direction = [number, number, number];

function packDirections(rows: readonly (readonly Direction[])[]) {
  const column = (index: number) => Float32Array.from(rows.flatMap(row => row[index]));
  return {first: column(0), second: column(1), third: column(2)};
}

export function getS2OrientationFixture() {
  const east: Direction = [1, 0, 0];
  const north: Direction = [0, 1, 0];
  const radial: Direction = [0, 0, 1];
  const scale = 2 ** 23;
  const first: Direction = [1, 1 - 1 / scale, 1 - 2 / scale];
  const second: Direction = [1 - 1 / scale, 1 - 2 / scale, 1 - 3 / scale];
  const third: Direction = [1 - 2 / scale, 1 - 3 / scale, 1 - 5 / scale];
  // After clearing denominators, successive row differences are [1,1,1] and [1,1,2].
  // Their cross product is [1,-1,0], whose dot with the third integer row is 1.
  return {
    inputs: packDirections([
      [east, north, radial],
      [north, east, radial],
      [east, north, [1, 0, SMALL]],
      [east, north, [1, 0, -SMALL]],
      [first, second, third],
      [second, first, third],
      [east, north, [1, 1, 0]],
      [
        [LEAST_FLOAT32, 0, 0],
        [0, LEAST_FLOAT32, 0],
        [0, 0, LEAST_FLOAT32]
      ],
      [[0, 0, 0], north, radial],
      [[NaN, 0, 1], north, radial],
      [[1.5, 0, 1], north, radial],
      // These three distinct unit directions are exactly coplanar.
      [east, north, [-1, 0, 0]]
    ]),
    relation: [1, -1, 1, -1, 1, -1, 0, 1, 0, 0, 0, 0],
    validity: [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1],
    band: [1, -1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 2],
    uncertainCount: 7,
    invalidCount: 3
  };
}

export function getS2CrossingFixture() {
  // The first arc lies on the equator and crosses the positive x axis. The second
  // arc's meridian crosses at either +x or -x, with both endpoint pairs straddling
  // the other plane in the first two rows.
  const starts: Direction[] = [
    [1, 0, -1],
    [-1, 0, -1],
    [1, 0, 0],
    [1, 0, -SMALL],
    [0, 0, 1],
    [1, 0, -1],
    [0, 0, 0]
  ];
  const ends: Direction[] = [
    [1, 0, 1],
    [-1, 0, 1],
    [1, 0, 1],
    [1, 0, SMALL],
    [0, 0, -1],
    [1, 0, -0.5],
    [1, 0, 1],
    [1, 0, 0.5],
    [0, 1, 0]
  ];
  const rows = starts.map((start): Direction[] => [[1, -1, 0], [1, 1, 0], start]);
  // The first two determinants are 1 and 1/2, so the zero third determinant
  // cannot make this pair uncertain. Both C and D are north of the equator.
  rows.push([
    [1, 0, 0],
    [0, 1, 0],
    [1, 0, 1]
  ]);
  // Exchanging the arcs moves the zero into the first determinant.
  rows.push([
    [1, 0, 1],
    [1, 0, 0.5],
    [1, 0, 0]
  ]);
  return {
    inputs: {
      ...packDirections(rows),
      fourth: Float32Array.from(ends.flat())
    },
    relation: [1, 0, 0, 1, 0, 0, 0, 0, 0],
    validity: [1, 1, 1, 1, 1, 1, 0, 1, 1],
    band: [1, 0, 2, 2, 2, 0, 3, 0, 0],
    uncertainCount: 3,
    invalidCount: 1
  };
}

/** Encodes a fixture face, its base-four Hilbert digits, and a midpoint marker. */
export function fixtureS2Key(face: number, ...children: number[]): bigint {
  let prefix = BigInt(face);
  for (const child of children) prefix = prefix * 4n + BigInt(child);
  return (2n * prefix + 1n) * 4n ** BigInt(30 - children.length);
}

export function fixtureS2Words(keys: readonly bigint[], capacity = keys.length): Uint32Array {
  const words = new Uint32Array(capacity * 2);
  keys.forEach((key, row) => {
    words[2 * row] = Number(key % 2n ** 32n);
    words[2 * row + 1] = Number(key / 2n ** 32n);
  });
  return words;
}

/** Independently enumerates shallow cells' covered level-two leaf positions. */
export function getLevelTwoLeaves(keys: readonly bigint[]): number[] {
  const leaves = new Set<number>();
  const leafStride = 4n ** 28n;
  for (let index = 0; index < 6 * 16; index++) {
    const midpoint = BigInt(2 * index + 1) * leafStride;
    for (const cell of keys) {
      for (const width of [1n, 4n, 16n]) {
        const radius = width * leafStride;
        if (
          cell % (2n * radius) === radius &&
          midpoint > cell - radius &&
          midpoint < cell + radius
        ) {
          leaves.add(index);
        }
      }
    }
  }
  return [...leaves];
}
