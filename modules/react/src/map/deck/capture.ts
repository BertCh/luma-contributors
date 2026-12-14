// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {drawHighlight, type MapOverlay, type RenderMapProps, renderMap} from '../render';
import {getResidentSource} from './resident';

export type MapFrame = RenderMapProps & {
  activeLayer?: MapOverlay;
  device: Device | null;
  highlightRows: readonly number[];
};

export function hasCompatibleResidentColors(frame: MapFrame) {
  return frame.layers.every(overlay => {
    const source = getResidentSource(overlay);
    return !source || source.buffer.device === frame.device;
  });
}

export function canReplayMap(frame: MapFrame) {
  return !frame.layers.some(getResidentSource);
}

/** Render the committed CPU inputs when Deck has not displayed them yet. */
export function replayMap(
  output: HTMLCanvasElement,
  bitmap: CanvasRenderingContext2D,
  frame: MapFrame,
  includeHighlights = true
) {
  renderMap(output, frame);
  bitmap.resetTransform();
  const {activeLayer, camera, highlightRows, size} = frame;
  if (includeHighlights && highlightRows.length && activeLayer) {
    const marks = output.ownerDocument.createElement('canvas');
    marks.width = output.width;
    marks.height = output.height;
    drawHighlight(marks, activeLayer, highlightRows, camera, size);
    bitmap.drawImage(marks, 0, 0);
  }
}
