// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DemoTheme} from '../../../../demos/kit';
import type {LinesRunLayer, RasterRunLayer, RunBuilder} from '../../../define-run';
import {getRunPanelWorldBounds, type RunPanelRectangle} from '../../../run-panel';
import {getPanelRectangle, getThemeColor} from './panel';

export const EOF_TEMPORAL_PANEL = [0.03, 0.05, 0.4, 0.3] as const;
export const EOF_SCREE_PANEL = [0.62, 0.05, 0.97, 0.3] as const;
export const MEDOID_SPECTRA_PANEL = [0.03, 0.06, 0.4, 0.44] as const;

type ClimateWorld = {width: number; height: number};

/** Chart and frame coordinates in the climate scenes' zero-origin drawing world. */
export function getClimatePanelWorldBounds(panel: RunPanelRectangle, world: ClimateWorld) {
  return getRunPanelWorldBounds(panel, {
    ...world,
    worldWidth: world.width,
    worldHeight: world.height
  });
}

/** One shared color cell for the fills, with a packed outline for each padded panel. */
export function uploadClimatePanelBacking(
  builder: Pick<RunBuilder, 'upload'>,
  world: ClimateWorld,
  plots: readonly RunPanelRectangle[]
) {
  const panels = plots.map(getPanelRectangle);
  const frame = Float32Array.from(
    panels.flatMap(panel => {
      const [left, bottom, right, top] = getClimatePanelWorldBounds(panel, world);
      return [
        left,
        bottom,
        right,
        bottom,
        right,
        bottom,
        right,
        top,
        right,
        top,
        left,
        top,
        left,
        top,
        left,
        bottom
      ];
    })
  );
  return {
    panels,
    fill: builder.upload('panel-values', 'uint32', Uint32Array.of(0)),
    frame: builder.upload('panel-frame', 'float32x4', frame)
  };
}

/** Draw all fills before the frame and the caller's chart layers. */
export function getClimatePanelLayers(
  backing: ReturnType<typeof uploadClimatePanelBacking>,
  theme: DemoTheme
): [...RasterRunLayer[], LinesRunLayer] {
  const fills = backing.panels.map<RasterRunLayer>(panel => ({
    layer: 'raster',
    values: backing.fill,
    columns: 1,
    rows: 1,
    panel,
    ramp: 'categorical',
    range: [0, 1],
    categories: [getThemeColor(theme.background, 0.88)]
  }));
  return [
    ...fills,
    {
      layer: 'lines',
      segments: backing.frame,
      count: backing.panels.length * 4,
      color: getThemeColor(theme.muted, 0.9)
    }
  ];
}
