// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineScene} from '../scene';
import type {LivingAtlasOptions} from './index';
import {LIVING_ATLAS_CAMERA_PATH} from './living-atlas-data';

export default defineScene<LivingAtlasOptions>({
  id: 'living-atlas',
  title: 'Living Atlas',
  chapter: 'geometry',
  order: 17,
  summary:
    'Pan and zoom a synthetic harbour with persistent labels, scale-dependent building detail, and bundled routes.',
  contributors: ['GPUTemporalLabelPlacement', 'GPUMapGeneralization', 'GPUEdgeBundling'],
  datasets: [],
  initialView: LIVING_ATLAS_CAMERA_PATH[0],
  basemap: {style: 'none', labels: 'none'},
  options: [
    {kind: 'button', id: 'replayCamera', label: 'Replay camera path'},
    {
      kind: 'toggle',
      id: 'showStraightRoutes',
      label: 'Show straight routes',
      default: false,
      apply: 'param'
    }
  ],
  readouts: [
    {id: 'labelCount', label: 'Visible labels', format: 'integer'},
    {id: 'buildingCount', label: 'Represented buildings', format: 'integer'},
    {id: 'changes', label: 'Labels admitted / released'},
    {id: 'complete', label: 'Placement and typification', hood: true}
  ],
  legends: state => [
    {
      kind: 'categories',
      title: 'Harbour',
      entries: [
        {label: 'Representative buildings', color: [73, 164, 169], shape: 'swatch'},
        {label: 'Bundled flows', color: [206, 110, 52], shape: 'line'},
        ...(state.showStraightRoutes
          ? [
              {
                label: 'Straight routes',
                color: [112, 129, 146] as const,
                shape: 'line' as const
              }
            ]
          : [])
      ]
    }
  ],
  story: [
    {
      id: 'overview',
      title: 'Read the harbour',
      textAlternative:
        'Three representative building footprints and three bundled routes span the harbour. The Market and Quay labels sit on opposite sides of their nearby anchors.',
      body: 'At harbour scale, the map keeps three representative building footprints. Market and Quay compete for room on the same side of their anchors.',
      camera: LIVING_ATLAS_CAMERA_PATH[0],
      readouts: ['labelCount', 'buildingCount'],
      controls: ['replayCamera']
    },
    {
      id: 'detail',
      title: 'Keep a label in place',
      textAlternative:
        'The map zooms in around Market and Quay. The central label anchors spread apart, with Quay retaining its left-side placement after the overview.',
      body: 'Zooming in raises the building target from three to six across the harbour. Quay has room on either side now. When the atlas has already placed it on the left, it keeps that side as long as the box fits.',
      camera: LIVING_ATLAS_CAMERA_PATH[1],
      readouts: ['labelCount', 'buildingCount', 'changes'],
      controls: []
    },
    {
      id: 'pan',
      title: 'Pan past the terminals',
      textAlternative:
        'The view pans toward Depot, leaving more space on the west side while the Marina end of the harbour moves toward the right edge.',
      body: 'The scene projects the same four feature slots at every camera position. At an edge, the label can move inward. It leaves the drawing when neither side can fit its box.',
      camera: LIVING_ATLAS_CAMERA_PATH[2],
      readouts: ['labelCount', 'changes'],
      controls: []
    },
    {
      id: 'flows',
      title: 'Trace the bundled routes',
      textAlternative:
        'Three orange bundled paths cross the harbour. Each path bends between its fixed endpoints, which also anchor the optional straight overlay.',
      body: 'Overlay the straight routes to see where the interior control points moved during bundling. The terminals stay fixed as you move the map.',
      camera: LIVING_ATLAS_CAMERA_PATH[3],
      controls: ['showStraightRoutes', 'replayCamera']
    }
  ],
  async create(context) {
    const {createLivingAtlas} = await import('./index');
    return createLivingAtlas(context);
  }
});
