// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MolmoGroundingDocument} from '../../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/index';

// Camera has focal lengths 2 px and principal point (2, 1.5). The front face of
// a 2 × 1 × 1 m box is at z = 2 m. Its rear face projects wholly inside the front.
export const SYNTHETIC_WIDTH = 4;
export const SYNTHETIC_HEIGHT = 3;
export const SYNTHETIC_MASK = [
  [0, 0, 0, 0],
  [0, 1, 1, 0],
  [0, 0, 0, 0]
] as const;

const centerPixel = {mm_ix: 0, x: 2, y: 1.5, x_norm: 0.5, y_norm: 0.5};

/** Hand-authored grounding for the synthetic geometry. No model was used. */
export const SYNTHETIC_ANSWER: MolmoGroundingDocument = {
  type: 'text',
  text: '<points id="1">box</points>\n<points3d id="2">front</points>\n<pointsn id="3">front</points>\n<seg id="4">box</seg>\n<box3d id="5">box</box3d>',
  multi_modal: [
    {type: 'points', label: 'box', grounding_id: 1, confidence: null, coordinates: [centerPixel]},
    {type: 'points_3d', label: 'front', grounding_id: 2, coordinates: [{...centerPixel, depth: 2}]},
    {
      type: 'points_normal',
      label: 'front',
      grounding_id: 3,
      coordinates: [{...centerPixel, nx: 0, ny: 0, nz: -1}]
    },
    // Column-major foreground indices 4 and 7 give counts [4, 1, 2, 1, 4].
    {type: 'segmentation', label: 'box', grounding_id: 4, masks: [{size: [3, 4], counts: '41202'}]},
    {
      type: 'bounding_boxes_3d',
      label: 'box',
      grounding_id: 5,
      K: [
        [2, 0, 2],
        [0, 2, 1.5],
        [0, 0, 1]
      ],
      coordinates: [
        {
          mm_ix: 0,
          center_2d: [2, 1.5],
          center_2d_norm: [0.5, 0.5],
          center: [0, 0, 2.5],
          depth: 2.5,
          size: [2, 1, 1],
          rotation: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
          ]
        }
      ]
    },
    {
      type: 'camera_intrinsics',
      label: null,
      coordinates: [{mm_ix: 0, hfov: 90, vfov: 2 * Math.atan(0.75) * (180 / Math.PI)}]
    }
  ]
};
