// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const PARALLEL_WORLDS_ID = 'parallel-worlds';
export const PARALLEL_WORLDS_CELL_COUNT = 5;
export const PARALLEL_WORLDS_BARRIER_CELL = 2;
export const PARALLEL_WORLDS_DEFAULT_DEADLINE = 1;
export const PARALLEL_WORLDS_MAXIMUM_DEADLINE = 20;
export const PARALLEL_WORLDS_BOUNDS = [-2.7, -2.7, 2.7, 2.9] as const;
export const ARRIVAL_RAMP_RANGE = [0.22, 0.9] as const;
export const FREQUENCY_RAMP_RANGE = [0.2, 0.82] as const;
export const BARRIER_COLOR = [89, 100, 116] as const;
export const UNREACHED_COLOR = [52, 58, 70] as const;
export const OMITTED_COLOR = [115, 72, 102] as const;

export const PARALLEL_WORLDS = {
  west: {label: 'West ignition', ignitionCells: [0], lengthToBreadth: 1},
  dual: {label: 'Two ignitions', ignitionCells: [0, 4], lengthToBreadth: 2},
  east: {label: 'East ignition', ignitionCells: [4], lengthToBreadth: 2}
} as const;

export type ParallelWorldId = keyof typeof PARALLEL_WORLDS;
export const PARALLEL_WORLDS_ORDER = ['west', 'dual', 'east'] as const;
export type ParallelWorldsOptions = {arrivalDeadline: number};
