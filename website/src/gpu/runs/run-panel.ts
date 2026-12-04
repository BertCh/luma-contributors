// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {getViewScale, type DemoView} from '../demos/kit';

/** Bounds as fractions of the view's world rectangle, with y increasing upwards. */
export type RunPanelRectangle = readonly [left: number, bottom: number, right: number, top: number];

export function validateRunPanel(panel: RunPanelRectangle): void {
  const [left, bottom, right, top] = panel;
  validateRequirement(
    'run-panel',
    left >= 0 && bottom >= 0 && right <= 1 && top <= 1 && left < right && bottom < top,
    'panel must have increasing bounds in [0, 1]'
  );
}

export function getRunPanelWorldBounds(
  panel: RunPanelRectangle,
  view: DemoView
): RunPanelRectangle {
  const [left, bottom, right, top] = panel;
  const [originX, originY] = view.origin ?? [0, 0];
  return [
    originX + left * view.worldWidth,
    originY + bottom * view.worldHeight,
    originX + right * view.worldWidth,
    originY + top * view.worldHeight
  ];
}

/** Place a full-clip-space raster in the panel, including the view's letterbox margins. */
export function getRunPanelViewport(
  panel: RunPanelRectangle,
  view: DemoView,
  framebufferWidth: number,
  framebufferHeight: number
): [number, number, number, number] {
  const [left, bottom, right, top] = panel;
  const [scaleX, scaleY] = getViewScale(view);
  return [
    (0.5 + (left - 0.5) * scaleX) * framebufferWidth,
    (0.5 + (0.5 - top) * scaleY) * framebufferHeight,
    (right - left) * scaleX * framebufferWidth,
    (top - bottom) * scaleY * framebufferHeight
  ];
}
