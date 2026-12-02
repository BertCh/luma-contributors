// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import type {
  GPURasterCellularAutomatonBoundary,
  GPURasterCellularAutomatonParameterOptions
} from '../../../src/raster-analysis/cellular-automaton/cellular-automaton-parameters';

const ORTHOGONAL_OFFSETS = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0]
] as const;
const DIAGONAL_OFFSETS = [
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1]
] as const;

type ReferenceOptions = GPURasterCellularAutomatonParameterOptions & {
  width: number;
  height: number;
  boundaryMode?: GPURasterCellularAutomatonBoundary;
  generation?: number;
  validity?: readonly number[];
};

export function runCellularAutomatonReference(
  initial: readonly number[],
  options: ReferenceOptions
) {
  const {
    width,
    height,
    validity,
    stateCount,
    transitions,
    stepCount,
    neighborhood = 'moore',
    neighborAggregation = 'count',
    boundaryMode = 'fixed',
    fixedState = 0,
    countedState = Math.min(1, stateCount - 1),
    seed = 0,
    generation = 0
  } = options;
  const offsets =
    neighborhood === 'moore' ? [...ORTHOGONAL_OFFSETS, ...DIAGONAL_OFFSETS] : ORTHOGONAL_OFFSETS;
  let values = [...initial];
  let changeCount = 0;
  const isEnabled = (index: number) => !validity || validity[index] !== 0;
  const invalidCount = values.filter(
    (state, index) => isEnabled(index) && state >= stateCount
  ).length;
  for (let step = 0; step < stepCount; step++) {
    const sample = (column: number, row: number): number | undefined => {
      if (column < 0 || column >= width || row < 0 || row >= height) {
        switch (boundaryMode) {
          case 'fixed':
            return fixedState;
          case 'wrap':
            column = (column + width) % width;
            row = (row + height) % height;
            break;
          case 'clamp':
            column = Math.max(0, Math.min(width - 1, column));
            row = Math.max(0, Math.min(height - 1, row));
            break;
        }
      }
      const neighbor = row * width + column;
      return isEnabled(neighbor) && values[neighbor] < stateCount ? values[neighbor] : undefined;
    };
    const result = values.map((state, index) => {
      if (!isEnabled(index) || state >= stateCount) return state;
      const column = index % width;
      const row = Math.floor(index / width);
      const samples = offsets.map(([horizontal, vertical]) =>
        sample(column + horizontal, row + vertical)
      );
      const aggregate =
        neighborAggregation === 'sum'
          ? samples.reduce<number>((sum, value) => sum + (value ?? 0), 0)
          : samples.filter(value => value === countedState).length;
      const {nextState, probability = 1} = transitions[state][aggregate];
      const [word] = getPhilox4x32([index, (generation + step) >>> 0, 0, 0], [seed, 0x43454c4c]);
      return (word >>> 8) / 2 ** 24 < probability ? nextState : state;
    });
    changeCount += result.filter((state, index) => state !== values[index]).length;
    values = result;
  }
  return {
    values,
    changeCount,
    iterationCount: stepCount,
    invalidCount,
    complete: Number(invalidCount === 0),
    generation: (generation + stepCount) >>> 0
  };
}

export function makeLifeRule() {
  return {
    stateCount: 2,
    transitions: [
      Array.from({length: 9}, (_, count) => ({nextState: Number(count === 3)})),
      Array.from({length: 9}, (_, count) => ({nextState: Number(count === 2 || count === 3)}))
    ]
  };
}

export function makeForestRule() {
  return {
    stateCount: 3,
    seed: 5683,
    countedState: 2,
    neighborAggregation: 'count' as const,
    transitions: [
      Array.from({length: 9}, () => ({nextState: 1, probability: 0.25})),
      Array.from({length: 9}, (_, count) => ({nextState: 2, probability: count ? 1 : 0.35})),
      Array.from({length: 9}, () => ({nextState: 0}))
    ]
  };
}

export const FOREST_INITIAL = [1, 0, 1, 0, 1, 2, 1, 0, 1, 1, 0, 1];
export const FOREST_GENERATION = 0xfffffffe;

export function makeNeighborCountRule(neighborhood: 'moore' | 'von-neumann') {
  const stateCount = neighborhood === 'moore' ? 9 : 5;
  return {
    stateCount,
    neighborhood,
    transitions: Array.from({length: stateCount}, () =>
      Array.from({length: stateCount}, (_, count) => ({nextState: count}))
    )
  };
}

export function makeBinaryRaster(width: number, height: number, live: readonly number[]): number[] {
  return Array.from({length: width * height}, (_, index) => Number(live.includes(index)));
}

export const GOSPER_GUN_PERIOD = 30;
export const GOSPER_GUN_GRID = {width: 56, height: 32};
const GOSPER_GUN_PADDING = 8;
const GOSPER_GUN_ROWS = [
  [24],
  [22, 24],
  [12, 13, 20, 21, 34, 35],
  [11, 15, 20, 21, 34, 35],
  [0, 1, 10, 16, 20, 21],
  [0, 1, 10, 14, 16, 17, 22, 24],
  [10, 16, 24],
  [11, 15],
  [12, 13]
];
const getPaddedGosperCell = (column: number, row: number) =>
  (row + GOSPER_GUN_PADDING) * GOSPER_GUN_GRID.width + column + GOSPER_GUN_PADDING;
const GOSPER_GUN_CELLS = GOSPER_GUN_ROWS.flatMap((columns, row) =>
  columns.map(column => getPaddedGosperCell(column, row))
);

export const GOSPER_GUN_INITIAL = makeBinaryRaster(
  GOSPER_GUN_GRID.width,
  GOSPER_GUN_GRID.height,
  GOSPER_GUN_CELLS
);

// After one period, the gun is restored and these five cells form the emitted glider.
export const GOSPER_GUN_AFTER_PERIOD = makeBinaryRaster(
  GOSPER_GUN_GRID.width,
  GOSPER_GUN_GRID.height,
  [
    ...GOSPER_GUN_CELLS,
    getPaddedGosperCell(23, 9),
    getPaddedGosperCell(24, 10),
    getPaddedGosperCell(25, 10),
    getPaddedGosperCell(23, 11),
    getPaddedGosperCell(24, 11)
  ]
);

// One label-2 cell in the second row. Its four orthogonal neighbors become 2 and it becomes 0.
export const MODULO_SUM_INITIAL = [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0];
export const MODULO_SUM_EXPECTED = [0, 0, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0, 0, 2, 0];

export const MODULO_SUM_RULE = {
  width: 5,
  height: 3,
  stateCount: 3,
  neighborhood: 'von-neumann',
  neighborAggregation: 'sum',
  transitions: Array.from({length: 3}, () =>
    Array.from({length: 9}, (_, sum) => ({nextState: sum % 3}))
  )
} as const;
