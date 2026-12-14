// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

export {
  type MapFeature,
  parseMapFeatures,
  getFeatureBounds,
  getFeatureCenter,
  measureFeature,
  exportMapFeatures,
  joinPointCounts,
  joinPointStatistics,
  aggregateGrid
} from './features';
export {
  type Coordinate,
  type Bounds,
  type MapCamera,
  type MapSize,
  project,
  unproject,
  fitBounds,
  getTransform,
  getScaleBar,
  measureDistance,
  measureArea,
  formatMeasurement,
  inPolygon,
  getGeometryKind
} from './projection';
export {packMapPolygons} from './polygons';
export {hasArea, hasSelfIntersection, selectMapRows, type MapSelectionMode} from './selection';
export {
  type MapStyle,
  createMapStyle,
  validateMapStyle,
  getMapEncoding,
  LayerManager,
  type LayerManagerProps,
  StyleEditor,
  type StyleEditorProps
} from './layers';
export {MapIcon, MAP_TOOLS, type MapTool, MapToolbar} from './toolbar';
export {type MapHandle, type MapViewportProps, MapViewport} from './viewport';
export type {Basemap, MapContext, MapOverlay} from './render';
export {
  DeckMapViewport,
  type DeckMapViewportProps,
  type ResidentOverlay,
  type ResidentMapColors
} from './deck';
