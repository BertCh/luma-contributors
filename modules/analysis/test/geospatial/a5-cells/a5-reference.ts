// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The v0.8 north pole is face 0 and the south pole is face 9. Set the level-0 marker at bit 57.
export const NORTH_FACE = 0x0200000000000000n;
export const SOUTH_FACE = 0x2600000000000000n;

/** Resolution-one keys on the northern face. The reference numbers physical quintants
 * 0 and 1 as curve segments 4 and 3. Each key sets those bits at 58 and the marker at 56. */
export const NORTH_QUINTANTS = [0x1100000000000000n, 0x0d00000000000000n] as const;

/** The first quintant key, and the same header and marker with reserved bit 57 set. */
export const RESOLUTION_ONE_KEY = 0x0100000000000000n;
export const PHANTOM_RESOLUTION_ONE_KEY = 0x0300000000000000n;

// Literal input and ID pairs from the pinned upstream v0.8.0 fixture. The expected IDs are
// independent of the package installed in the test checkout.
// https://github.com/felixpalmer/a5/blob/v0.8.0/tests/fixtures/cell-to-lonlat.json
export const A5_INTERIOR_REFERENCE_POINTS = [
  {coordinates: [139.7623824402441, 35.677369792795794], resolution: 8, cell: 0x872f880000000000n},
  {coordinates: [-73.9857, 40.7484], resolution: 16, cell: 0x2610762858000000n},
  {coordinates: [2.3522, 48.8566], resolution: 20, cell: 0x63c20d14f7780000n}
] as const;

export function packA5Keys(keys: readonly bigint[]): Uint32Array {
  const words = new Uint32Array(keys.length * 2);
  const view = new DataView(words.buffer);
  keys.forEach((key, row) => view.setBigUint64(8 * row, key, true));
  return words;
}

const FIRST_CELL = 0x1000000000000002n;
const SECOND_CELL = 0xa000000000000002n;
const THIRD_CELL = 0xa000000080000002n;
const FOURTH_CELL = 0xb000000000000002n;
export const VALID_CELLS = new Set([FIRST_CELL, SECOND_CELL, THIRD_CELL, FOURTH_CELL]);
export const AGGREGATION_KEYS = [
  THIRD_CELL,
  SECOND_CELL,
  FIRST_CELL,
  SECOND_CELL,
  THIRD_CELL,
  0n,
  0xf000000000000002n,
  FIRST_CELL | 1n,
  SECOND_CELL,
  FOURTH_CELL,
  FOURTH_CELL,
  THIRD_CELL,
  FIRST_CELL
];
export const AGGREGATION_VALUES = [11, -2, 3, 5, -7, 99, 101, 103, NaN, Infinity, 23, 29, 31];
export const AGGREGATION_MASK = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 7, 3];

/** Independent CPU oracle: the fixture declares legitimate cells and groups with a bigint map. */
export function referenceA5Aggregation(mask: readonly number[], capacity: number) {
  const grouped = new Map<bigint, number[]>();
  let invalidCount = 0;
  for (const [row, key] of AGGREGATION_KEYS.entries()) {
    const value = AGGREGATION_VALUES[row];
    if (!VALID_CELLS.has(key) || !Number.isFinite(value) || !mask[row]) {
      invalidCount++;
      continue;
    }
    const group = grouped.get(key) ?? [];
    group.push(value);
    grouped.set(key, group);
  }
  const keys = [...grouped.keys()].sort((first, second) => (first < second ? -1 : 1));
  const count = Math.min(capacity, keys.length);
  const overflow = Number(count < keys.length);
  const cells = Array.from({length: capacity}, (_, row) => (row < count ? keys[row] : 0n));
  const groups = cells.map(key => grouped.get(key) ?? []);
  return {
    cells: [...packA5Keys(cells)],
    rowCount: groups.map(group => group.length),
    sum: groups.map(group => group.reduce((sum, value) => sum + value, 0)),
    minimum: groups.map(group => (group.length ? Math.min(...group) : 0)),
    maximum: groups.map(group => (group.length ? Math.max(...group) : 0)),
    status: {count, requiredCount: keys.length, overflow, invalidCount, complete: 1 - overflow}
  };
}
