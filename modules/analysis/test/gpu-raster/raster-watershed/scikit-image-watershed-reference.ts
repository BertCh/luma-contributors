// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type WatershedScene = {
  width: number;
  height: number;
  values: readonly number[];
  markers: readonly number[];
  validity?: readonly number[];
  noDataValue?: number;
  scale?: number;
  offset?: number;
  connectivity?: 4 | 8;
  maximumSteps?: number;
};

type FloodEntry = {cell: number; level: number; age: number};

/**
 * Small CPU oracle for scikit-image 0.26.0's non-compact, no-line flood. Its heap exchanges
 * entries in place, and neighbors are found by scanning a list of usable cell coordinates.
 * https://github.com/scikit-image/scikit-image/tree/v0.26.0/src/skimage/segmentation
 */
export function calculateScikitImageWatershed(scene: WatershedScene) {
  const {width, values, markers, validity, noDataValue, connectivity, maximumSteps} = scene;
  const sentinel = noDataValue === undefined ? undefined : Math.fround(noDataValue);
  const scale = Math.fround(scene.scale ?? 1);
  const offset = Math.fround(scene.offset ?? 0);
  const cells = values.map((value, cell) => {
    const raw = Math.fround(value);
    return {
      cell,
      column: cell % width,
      row: Math.floor(cell / width),
      level: Math.fround(Math.fround(raw * scale) + offset),
      usable:
        (validity?.[cell] ?? 1) !== 0 &&
        Number.isFinite(raw) &&
        raw !== sentinel &&
        markers[cell] < 0xfffffffe
    };
  });
  const usableCells = cells.filter(cell => cell.usable && Number.isFinite(cell.level));
  const labels = values.map(() => 0);
  const pending: FloodEntry[] = [];
  const compare = (first: FloodEntry, second: FloodEntry) =>
    first.level - second.level || first.age - second.age;
  const exchange = (first: number, second: number) => {
    [pending[first], pending[second]] = [pending[second], pending[first]];
  };
  function enqueue(entry: FloodEntry): void {
    let slot = pending.push(entry) - 1;
    while (slot > 0) {
      const parent = Math.floor((slot - 1) / 2);
      if (compare(pending[slot], pending[parent]) >= 0) break;
      exchange(slot, parent);
      slot = parent;
    }
  }
  function dequeue(): FloodEntry {
    exchange(0, pending.length - 1);
    const minimum = pending.pop()!;
    let slot = 0;
    while (slot < pending.length) {
      const preferred = [slot * 2 + 1, slot * 2 + 2].reduce(
        (best, child) =>
          child < pending.length && compare(pending[child], pending[best]) < 0 ? child : best,
        slot
      );
      if (preferred === slot) break;
      exchange(slot, preferred);
      slot = preferred;
    }
    return minimum;
  }
  for (const {cell, level} of usableCells) {
    if (markers[cell] === 0) continue;
    labels[cell] = markers[cell];
    enqueue({cell, level, age: 0});
  }
  let age = 1;
  for (let step = 0; pending.length && step < (maximumSteps ?? cells.length); step++) {
    const popped = dequeue();
    const origin = cells[popped.cell];
    const neighbors = usableCells
      .map(({cell, row, column, level}) => ({
        cell,
        level,
        rowDistance: Math.abs(origin.row - row),
        columnDistance: Math.abs(origin.column - column)
      }))
      .filter(
        ({cell, rowDistance, columnDistance}) =>
          labels[cell] === 0 &&
          rowDistance <= 1 &&
          columnDistance <= 1 &&
          (connectivity === 8 || rowDistance + columnDistance === 1)
      )
      .sort(
        (first, second) =>
          first.rowDistance + first.columnDistance - second.rowDistance - second.columnDistance
      );
    for (const {cell, level} of neighbors) {
      labels[cell] = labels[popped.cell];
      enqueue({cell, level: Math.max(popped.level, level), age: ++age});
    }
  }
  const converged = Number(pending.length === 0);
  if (!converged) {
    for (const {cell} of usableCells) {
      if (markers[cell] === 0) labels[cell] = 0xfffffffe;
    }
  }
  return {labels, converged: [converged], iterationLimitReached: [1 - converged]};
}

export const EQUAL_SEEDS_SCENE: WatershedScene = {
  width: 4,
  height: 1,
  values: [0, 0, 0, 0],
  markers: [90, 3, 0, 70]
};

type WatershedFixture = {
  name: string;
  scene: WatershedScene;
  labels: readonly number[];
};

function makeTraversalFixture(
  name: string,
  [lowerRow, lowerColumn]: readonly [number, number],
  [higherRow, higherColumn]: readonly [number, number],
  contestedLabel: number
): WatershedFixture {
  const width = 7;
  const height = 4;
  const values = new Array<number>(width * height).fill(0);
  const markers = new Array<number>(width * height).fill(0);
  const validity = new Array<number>(width * height).fill(0);
  const labels = new Array<number>(width * height).fill(0);
  // Explicit (row, column) addresses; every other cell is masked.
  for (const [row, column, elevation, marker, label] of [
    [1, 1, 0, 61, 61],
    [1, 4, 1, 17, 17],
    [2, 6, 1, 84, 84],
    [3, 4, 1, 3, 3],
    [lowerRow, lowerColumn, 0, 0, 61],
    [higherRow, higherColumn, 2, 0, 61],
    [2, 4, 1, 0, contestedLabel]
  ]) {
    const cell = row * width + column;
    values[cell] = elevation;
    markers[cell] = marker;
    validity[cell] = 1;
    labels[cell] = label;
  }
  return {name, scene: {width, height, values, markers, validity, connectivity: 8}, labels};
}

export const WATERSHED_SCENES: readonly WatershedFixture[] = [
  {
    name: 'the first discovery reaches a flat unmarked cell',
    scene: {width: 2, height: 1, values: [0, 0], markers: [7, 0]},
    labels: [7, 7]
  },
  {
    // The first seed has no unmarked neighbor. The last seed then replaces it at the
    // root, stays ahead of the equal middle seed and claims the gap.
    name: 'equal seed keys retain the replacement root',
    scene: EQUAL_SEEDS_SCENE,
    labels: [90, 3, 70, 70]
  },
  {
    // The high last seed replaces the low first seed. The left and right children tie
    // below the replacement, so the left child is promoted and claims the gap.
    name: 'sift-down promotes the left child when both child keys tie',
    scene: {
      width: 6,
      height: 1,
      values: [0, 1, 1, 1, 0, 2],
      markers: [90, 70, 0, 3, 0xffffffff, 50]
    },
    labels: [90, 70, 70, 3, 0, 50]
  },
  {
    // All discovered cells retain flood level 5. Equal-level seeds expand before
    // newly discovered cells, then the fronts advance in discovery order.
    name: 'downhill pixels retain the level of the pass',
    scene: {width: 5, height: 1, values: [5, 1, 1, 1, 5], markers: [90, 0, 0, 0, 2]},
    labels: [90, 90, 90, 2, 2]
  },
  {
    name: 'eight neighbors reach a diagonal through a masked corner',
    scene: {
      width: 3,
      height: 3,
      values: [0, -9999, 0, 0, 0, 0, 0, 0, 0],
      markers: [9, 0, 6, 0, 0, 0, 0xfffffffe, 0, 4],
      validity: [1, 1, 0, 0, 1, 0, 1, 0, 1],
      noDataValue: -9999,
      connectivity: 8
    },
    labels: [9, 0, 0, 0, 9, 0, 0, 0, 4]
  },
  // Hand-traced from the v0.26.0 heap. When seed 61 queues its higher neighbor
  // first, popping its lower neighbor leaves seed 17 at the root to claim (2,4).
  // Queuing the lower neighbor first makes seed 3 claim (2,4).
  makeTraversalFixture('orthogonals enter before diagonals', [0, 0], [1, 2], 17),
  makeTraversalFixture('orthogonals enter in row-major order', [0, 1], [1, 2], 3),
  makeTraversalFixture('diagonals enter in row-major order', [0, 0], [0, 2], 3),
  {
    // Both sample and nodata metadata are represented by the same float32 word.
    name: 'rounded raw nodata excludes a seed before calibration',
    scene: {
      width: 1,
      height: 1,
      values: [Math.fround(0.1)],
      markers: [7],
      noDataValue: 0.1,
      offset: 1
    },
    labels: [0]
  },
  {
    // The calibration yields [4, 2, 0] exactly, so the right seed is first.
    name: 'an exactly representable calibration changes seed priority',
    scene: {width: 3, height: 1, values: [0, 1, 2], markers: [9, 0, 3], scale: -2, offset: 4},
    labels: [9, 3, 3]
  }
];
