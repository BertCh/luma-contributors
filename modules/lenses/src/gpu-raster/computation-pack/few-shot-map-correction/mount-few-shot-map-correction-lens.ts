// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {getClassColors} from '../../../computation-views/scales/ramps';
import type {
  FewShotMapCorrectionEdit,
  FewShotMapCorrectionFrame,
  FewShotMapCorrectionLens
} from './few-shot-map-correction-lens';

// The side length bounds the preview image. The full raster and ranked IDs stay available in frame.
const MAXIMUM_PREVIEW_SIDE = 384;
const VISIBLE_SUGGESTION_COUNT = 12;

/** Mounts the raster preview and edit controls. Unmount before destroying the lens. */
export function mountFewShotMapCorrectionLens(
  target: HTMLElement,
  lens: FewShotMapCorrectionLens
): () => void {
  const document = target.ownerDocument;
  const panel = document.createElement('section');
  panel.setAttribute('aria-label', 'Few-shot map correction');
  const map = document.createElement('canvas');
  const scale = MAXIMUM_PREVIEW_SIDE / Math.max(lens.width, lens.height);
  map.width = Math.max(1, Math.round(lens.width * scale));
  map.height = Math.max(1, Math.round(lens.height * scale));
  map.style.maxWidth = '100%';
  map.style.height = 'auto';
  map.style.display = 'block';
  map.tabIndex = 0;
  map.setAttribute('aria-label', 'Class map. Use arrow keys to inspect cells.');
  const canvasContext = map.getContext('2d');
  validateRequirement(lens.id, canvasContext !== null, 'map preview requires a canvas 2D context');
  const context = canvasContext;

  const inspector = document.createElement('output');
  inspector.setAttribute('aria-label', 'Selected cell');
  inspector.setAttribute('aria-live', 'polite');
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  const message = document.createElement('p');
  message.setAttribute('role', 'alert');
  const suggestionHeading = document.createElement('h3');
  suggestionHeading.textContent = 'Suggested locations';
  const suggestions = document.createElement('ol');

  const classLabel = document.createElement('label');
  classLabel.textContent = ' Label class ';
  const classPicker = document.createElement('select');
  classLabel.append(classPicker);
  const colors = getClassColors('romao', lens.classes.length + 1);
  lens.classes.forEach((name, classIndex) => {
    const option = document.createElement('option');
    option.value = String(classIndex);
    option.textContent = name;
    classPicker.append(option);
  });

  const slotLabel = document.createElement('label');
  slotLabel.textContent = ' Label slot ';
  const slotPicker = document.createElement('select');
  slotLabel.append(slotPicker);
  for (let slot = 0; slot < lens.labelCapacity; slot++) {
    const option = document.createElement('option');
    option.value = String(slot);
    option.textContent = String(slot);
    slotPicker.append(option);
  }

  const set = document.createElement('button');
  const erase = document.createElement('button');
  set.type = erase.type = 'button';
  set.textContent = 'Set label';
  erase.textContent = 'Erase label';
  const controls = document.createElement('fieldset');
  const legend = document.createElement('legend');
  legend.textContent = 'Map labels';
  controls.append(legend, slotLabel, classLabel, set, erase);

  const image = context.createImageData(map.width, map.height);
  let displayedFrame: FewShotMapCorrectionFrame | undefined;
  let selected = 0;
  let submitting = false;
  let disposed = false;

  function updateControls() {
    controls.disabled = submitting || displayedFrame === undefined;
  }

  function refreshMap() {
    displayedFrame = lens.frame;
    const frame = displayedFrame;
    image.data.fill(225);
    for (let row = 0; row < map.height; row++) {
      for (let column = 0; column < map.width; column++) {
        const pixelId = pixelAtPreview(column, row);
        const offset = 4 * (row * map.width + column);
        image.data[offset + 3] = 255;
        if (frame && frame.validity[pixelId]) {
          const color = colors[frame.labels[pixelId]];
          const weight = 0.35 + 0.65 * frame.margin[pixelId];
          image.data[offset] = 225 + (color[0] - 225) * weight;
          image.data[offset + 1] = 225 + (color[1] - 225) * weight;
          image.data[offset + 2] = 225 + (color[2] - 225) * weight;
        }
      }
    }

    const shown = Math.min(frame?.suggestions.count ?? 0, VISIBLE_SUGGESTION_COUNT);
    suggestions.replaceChildren();
    for (let rank = 0; frame && rank < shown; rank++) {
      const pixelId = frame.suggestions.ids[rank];
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `Cell ${pixelId} · margin ${frame.margin[pixelId].toFixed(3)}`;
      button.addEventListener('click', event => {
        lens.selectPixel(pixelId, frame.revision, event.detail ? 'pointer' : 'keyboard');
      });
      item.append(button);
      suggestions.append(item);
    }

    status.textContent = frame
      ? `${shown} of ${frame.suggestions.requiredCount} suggestions. ` +
        `${frame.status.invalidCount} rejected edits.`
      : 'Waiting for the first classification.';
    updateControls();
    refreshSelection();
  }

  function refreshSelection() {
    const frame = displayedFrame;
    const pixelId = lens.coordinator.getParam(lens.pixelParam);
    if (
      typeof pixelId === 'number' &&
      Number.isInteger(pixelId) &&
      pixelId >= 0 &&
      pixelId < lens.width * lens.height
    ) {
      selected = pixelId;
    }
    context.putImageData(image, 0, 0);
    if (!frame) return;
    const cellWidth = map.width / lens.width;
    const cellHeight = map.height / lens.height;
    const shown = Math.min(frame.suggestions.count, VISIBLE_SUGGESTION_COUNT);
    context.fillStyle = '#161616';
    for (let rank = 0; rank < shown; rank++) {
      const suggestionPixel = frame.suggestions.ids[rank];
      context.beginPath();
      context.arc(
        ((suggestionPixel % lens.width) + 0.5) * cellWidth,
        (Math.floor(suggestionPixel / lens.width) + 0.5) * cellHeight,
        3,
        0,
        2 * Math.PI
      );
      context.fill();
    }
    context.strokeStyle = '#161616';
    context.lineWidth = 2;
    context.strokeRect(
      (selected % lens.width) * cellWidth,
      Math.floor(selected / lens.width) * cellHeight,
      Math.max(1, cellWidth),
      Math.max(1, cellHeight)
    );
    const position = lens.positionForPixel(selected);
    const location = `Cell ${selected} (${position.join(', ')})`;
    if (frame.validity[selected]) {
      const probabilities = lens.classes.map(
        (name, classIndex) =>
          `${name} ${frame.probabilities[selected * lens.classes.length + classIndex].toFixed(3)}`
      );
      const className = lens.classes[frame.labels[selected]];
      const margin = frame.margin[selected].toFixed(3);
      inspector.textContent = `${location} · ${className} · margin ${margin} · ${probabilities.join(' / ')}`;
    } else {
      inspector.textContent = `${location} · Unclassified`;
    }
  }

  function pixelAtPreview(column: number, row: number): number {
    const sourceColumn = Math.floor(((column + 0.5) * lens.width) / map.width);
    const sourceRow = Math.floor(((row + 0.5) * lens.height) / map.height);
    return sourceRow * lens.width + sourceColumn;
  }

  map.addEventListener('click', event => {
    if (!displayedFrame) return;
    const bounds = map.getBoundingClientRect();
    if (bounds.width === 0 || bounds.height === 0) return;
    const column = Math.floor(((event.clientX - bounds.left) * map.width) / bounds.width);
    const row = Math.floor(((event.clientY - bounds.top) * map.height) / bounds.height);
    const previewColumn = Math.max(0, Math.min(map.width - 1, column));
    const previewRow = Math.max(0, Math.min(map.height - 1, row));
    lens.selectPixel(pixelAtPreview(previewColumn, previewRow), displayedFrame.revision, 'pointer');
  });
  map.addEventListener('keydown', event => {
    if (!displayedFrame) return;
    const column = selected % lens.width;
    const row = Math.floor(selected / lens.width);
    let pixelId = selected;
    switch (event.key) {
      case 'ArrowLeft':
        pixelId -= Number(column > 0);
        break;
      case 'ArrowRight':
        pixelId += Number(column + 1 < lens.width);
        break;
      case 'ArrowUp':
        pixelId -= row > 0 ? lens.width : 0;
        break;
      case 'ArrowDown':
        pixelId += row + 1 < lens.height ? lens.width : 0;
        break;
      default:
        return;
    }
    event.preventDefault();
    lens.selectPixel(pixelId, displayedFrame.revision, 'keyboard');
  });
  async function apply(kind: 'set' | 'erase', event: MouseEvent) {
    if (submitting || !displayedFrame) return;
    submitting = true;
    message.textContent = '';
    updateControls();
    try {
      const slot = Number(slotPicker.value);
      const edit: FewShotMapCorrectionEdit =
        kind === 'erase'
          ? {kind, slot}
          : {
              kind: 'set-pixel',
              slot,
              classIndex: Number(classPicker.value),
              pixelId: selected
            };
      const writer = event.detail ? 'pointer' : 'keyboard';
      const commit = await lens.applyEdits(displayedFrame.revision, [edit], writer);
      if (disposed) return;
      if (commit.status === 'stale') {
        refreshMap();
        message.textContent = 'The map changed. Review the current cell before editing again.';
      } else {
        // A linked view can throw before the coordinator reaches this mount's subscriber.
        if (displayedFrame !== commit.frame) refreshMap();
        if (commit.notificationFailure) {
          const {error} = commit.notificationFailure;
          const detail = error instanceof Error ? error.message : String(error);
          message.textContent = `Labels applied. A linked view could not be updated. ${detail}`;
        }
      }
    } catch (error) {
      if (!disposed) message.textContent = error instanceof Error ? error.message : String(error);
    } finally {
      submitting = false;
      if (!disposed) updateControls();
    }
  }

  set.addEventListener('click', event => void apply('set', event));
  erase.addEventListener('click', event => void apply('erase', event));

  panel.append(map, inspector, controls, message, suggestionHeading, status, suggestions);
  refreshMap();
  const unsubscribe = lens.coordinator.subscribe(event => {
    if (event.type !== 'param') return;
    if (event.name === lens.revisionParam) refreshMap();
    if (event.name === lens.pixelParam) refreshSelection();
  });
  target.append(panel);

  return () => {
    disposed = true;
    unsubscribe();
    panel.remove();
  };
}
