// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import type {Device} from '@luma.gl/core/api';
import * as React from 'react';
import type {MapCamera, MapSize} from '../projection';
import type {MapOverlay, RenderMapProps} from '../render';
import type {MapBatch} from './attributes';
import {buildGridLayers, buildPlaceLabels} from './decorations';
import {
  buildContextLayers,
  buildHighlightLayers,
  buildMapBackground,
  buildOverlayLayers,
  buildPickingLayers,
  filterLayer,
  MAP_COLORS
} from './layers';
import {DeckMapSurface} from './surface';

type SurfaceProps = React.ComponentProps<typeof DeckMapSurface>;
type FrameProps = Omit<SurfaceProps, 'camera' | 'layerFilter' | 'layers' | 'overlays' | 'size'> &
  Pick<RenderMapProps, 'layers' | 'context' | 'basemap' | 'showGrid' | 'showLabels'> & {
    view: MapCamera;
    size: MapSize;
    layer: MapOverlay | undefined;
    layerGeometry: readonly MapBatch[] | undefined;
    layerLengths: string;
    device: Device | null;
    compare: boolean;
    highlightRows: readonly number[];
    showHighlights: () => boolean;
  };

export function DeckMapFrame({
  layers,
  context,
  basemap,
  showGrid,
  showLabels,
  size,
  layer,
  layerGeometry,
  layerLengths,
  view,
  device,
  compare,
  highlightRows,
  showHighlights,
  ...surface
}: FrameProps) {
  const [water, , , , halo] = MAP_COLORS[basemap];
  const backdrop = React.useMemo(() => buildMapBackground(view, size, water), [view, size, water]);
  const outlines = React.useMemo(() => buildContextLayers(context, basemap), [context, basemap]);
  const overlays = React.useMemo(
    () => buildOverlayLayers(layers, halo, compare, device),
    [layers, halo, compare, device, layerGeometry, layerLengths]
  );
  const picking = React.useMemo(() => buildPickingLayers(layer), [layer, layerGeometry]);
  const marks = React.useMemo(
    () => buildHighlightLayers(layer, highlightRows),
    [layer, layerGeometry, highlightRows]
  );
  const grid = React.useMemo(
    () => (showGrid ? buildGridLayers(view, size, basemap) : []),
    [showGrid, view, size, basemap]
  );
  const places = React.useMemo(
    () => (showLabels ? buildPlaceLabels(context, view, size, basemap) : []),
    [showLabels, context, view, size, basemap]
  );
  const highlightLayers = React.useMemo(() => new Set(marks.map(mark => mark.id)), [marks]);
  const layerFilter = React.useCallback<SurfaceProps['layerFilter']>(
    context =>
      (showHighlights() || !highlightLayers.has(context.layer.id)) &&
      filterLayer(context, overlays.primary, overlays.comparison),
    [highlightLayers, overlays, showHighlights]
  );
  const deckLayers = React.useMemo(
    () => [
      backdrop,
      ...outlines.background,
      ...overlays.layers,
      ...outlines.borders,
      ...grid,
      ...places,
      ...marks,
      ...picking
    ],
    [backdrop, outlines, overlays, grid, places, marks, picking]
  );
  return (
    <DeckMapSurface
      {...surface}
      split={compare ? surface.split : undefined}
      camera={view}
      size={size}
      layers={deckLayers}
      overlays={layers}
      layerFilter={layerFilter}
    />
  );
}
