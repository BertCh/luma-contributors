// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {WildlifeBarrier} from './wildlife-grid';

export type WildlifeJourneyOptions = {
  layer: 'utilization' | 'resistance' | 'current';
  barrier: WildlifeBarrier;
};

export const WILDLIFE_LOW_COLOR = [230, 241, 231] as const;
export const WILDLIFE_HIGH_COLOR = [14, 94, 82] as const;
export const WILDLIFE_BARRIER_COLOR = [63, 69, 77] as const;
export const WILDLIFE_CORRIDOR_COLOR = [234, 157, 39] as const;
export const WILDLIFE_SOURCE_COLOR = [30, 78, 159] as const;
export const WILDLIFE_SINK_COLOR = [145, 40, 117] as const;
