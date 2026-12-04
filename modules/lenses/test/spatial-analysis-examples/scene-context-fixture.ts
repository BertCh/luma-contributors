// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SceneContext} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/scene';

export function createSceneContextFixture<Options>(
  overrides: Pick<
    SceneContext<Options>,
    'device' | 'options' | 'signal' | 'forceSynthetic' | 'getViewState'
  > &
    Partial<SceneContext<Options>>
): SceneContext<Options> {
  const ignore = () => {};
  return {
    datasets: {
      get: id => {
        throw new Error(`Unexpected dataset ${id}`);
      }
    },
    theme: () => 'light',
    ground: () => 'light',
    getViewport: () => null,
    requestLayers: ignore,
    setReadout: ignore,
    setLegendExtent: ignore,
    refreshLegends: ignore,
    setLegendData: ignore,
    setOptions: ignore,
    flyTo: ignore,
    setChart: ignore,
    refreshTooltip: ignore,
    limits: overrides.device.limits,
    setStatus: ignore,
    setAnnotations: ignore,
    setMapDragEnabled: ignore,
    setHighlight: ignore,
    setAnnotationTime: ignore,
    fitBounds: ignore,
    setCost: ignore,
    setTimelineData: ignore,
    reducedMotion: () => true,
    getMetersPerPixel: () => 1,
    setFurniture: ignore,
    setAnnotationHalo: ignore,
    getCompare: () => null,
    ...overrides
  };
}
