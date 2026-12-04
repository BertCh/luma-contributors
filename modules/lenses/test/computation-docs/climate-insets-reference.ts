// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DemoView} from '../../../../website/src/gpu/demos/kit';
import {
  EOF_SCREE_PANEL,
  EOF_TEMPORAL_PANEL,
  MEDOID_SPECTRA_PANEL
} from '../../../../website/src/gpu/runs/entries/raster-composites-climate/support/positioned-panel';

export const WORLD = {width: 2, height: 1};
export const GRID = {columns: 4, rows: 3};

export const VIEWS = [
  {name: 'wide', theme: 'light', width: 192, height: 80, worldWidth: 2, worldHeight: 1},
  {name: 'narrow', theme: 'dark', width: 96, height: 144, worldWidth: 2, worldHeight: 1}
] as const;

export const SCENES = [
  {
    name: 'EOF',
    panels: [EOF_TEMPORAL_PANEL, EOF_SCREE_PANEL],
    legacyPlots: [
      [0.03, 0.05, 0.4, 0.3],
      [0.62, 0.05, 0.97, 0.3]
    ],
    legacyFills: [
      [0.02, 0.025, 0.41, 0.325],
      [0.61, 0.025, 0.98, 0.325]
    ]
  },
  {
    name: 'medoid',
    panels: [MEDOID_SPECTRA_PANEL],
    legacyPlots: [[0.03, 0.06, 0.4, 0.44]],
    legacyFills: [[0.02, 0.035, 0.41, 0.465]]
  }
] as const;

export const CASES = VIEWS.flatMap(view => SCENES.map(scene => ({view, scene})));

// Fractions of the map (y up). The raster has four columns and three top-first rows.
export const RASTER_PROBES = [
  {position: [0.15, 0.14], index: 8, eofFill: true, medoidFill: true},
  {position: [0.68, 0.14], index: 10, eofFill: true, medoidFill: false},
  {position: [0.38, 0.4], index: 5, eofFill: false, medoidFill: true},
  {position: [0.83, 0.73], index: 3, eofFill: false, medoidFill: false},
  {position: [0.55, 0.19], index: 10, eofFill: false, medoidFill: false}
] as const;

/** Project legacy world vertices through a centered, uniformly scaled world rectangle. */
export function projectLegacyClimatePoint(view: DemoView, x: number, y: number): [number, number] {
  const pixelsPerWorldUnit = Math.min(view.width / view.worldWidth, view.height / view.worldHeight);
  return [
    view.width / 2 + (x - view.worldWidth / 2) * pixelsPerWorldUnit,
    view.height / 2 - (y - view.worldHeight / 2) * pixelsPerWorldUnit
  ];
}
