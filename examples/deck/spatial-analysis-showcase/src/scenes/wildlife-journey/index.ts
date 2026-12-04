// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {runWildlifeJourney} from './wildlife-journey.compute';
export {
  createWildlifeJourneyTracks,
  getWildlifeGridCells,
  prepareWildlifeResistance,
  WILDLIFE_CORRIDOR_THRESHOLD,
  WILDLIFE_GRID
} from './wildlife-grid';
export type {WildlifeBarrier, WildlifeCell} from './wildlife-grid';
