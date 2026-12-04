// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUSpatialContext,
  GPUTemporalContext
} from '@luma-contributors/analysis/analysis-core';

export const CROSSING_DATASET = {
  id: 'synthetic-trajectory-crossing/1',
  source: 'Three synthetic planar tracks authored for this example',
  licence: 'MIT'
};

// The first track is distant. The second crosses the third twice at one metre per second.
// The low timestamp word rolls over within both encounter tracks, at relative second 13.
export const POSITIONS = [20, 20, 20, 20, -4, 0, 4, 0, -4, 0, 0, 0, 0, 0] as const;
export const RELATIVE_SECONDS = [2, 26, 10, 18, 26, 12, 24] as const;
export const TRACK_OFFSETS = [0, 2, 5, 7] as const;
export const TIME_WORD_ORIGIN = 11n * (1n << 32n) - 13n;
export const SPATIAL_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
} as const satisfies GPUSpatialContext;
export const TEMPORAL_CONTEXT = {
  unit: 'second',
  epoch: 'unix',
  encoding: 'int64-words',
  axis: {kind: 'irregular'}
} as const satisfies GPUTemporalContext;

export const ENCOUNTER_SETTINGS = {
  distance: 2,
  cellSize: 8,
  timeCellSize: 8,
  entryCapacity: 128,
  hitCapacity: 16
} as const;
export const PAIR_CAPACITY = 1;
export const RECURSION_SETTINGS = {radius: 2, maximumTrackSegments: 2} as const;
