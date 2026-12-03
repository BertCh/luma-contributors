// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Display sizes shared by the capture harness and the catalog, without loading the text renderer.

/** The card width the label sizes are designed for, in CSS pixels (catalog card at 1440 px). */
export const CARD_DISPLAY_WIDTH = 265;

export const RUN_POSTER_LAYOUTS = {
  card: {displayWidth: CARD_DISPLAY_WIDTH, aspectRatio: 16 / 9},
  compact: {displayWidth: 111, aspectRatio: 16 / 10},
  hero: {displayWidth: 887, aspectRatio: 16 / 9}
} as const;

export type RunPosterSize = keyof typeof RUN_POSTER_LAYOUTS;

// These runs get extra captures. The site checks the shipped files before showing a variant.
const RUNS_TO_CAPTURE_AT_EXTRA_SIZES = new Set([
  'instrumental-variables-covariance',
  'inverse-problem-testing',
  'probit-regression',
  'seemingly-unrelated-regression',
  'study-window-preparation'
]);

export function shouldCaptureSizedRunPosters(id: string): boolean {
  return RUNS_TO_CAPTURE_AT_EXTRA_SIZES.has(id);
}

export function getRunHintPlacement(id: string): 'inside' | 'below' {
  return id === 'inverse-problem-testing' ? 'below' : 'inside';
}

/** A legacy `?poster=1` capture uses the standard catalog width. */
export function getRunPosterLayout(query: string | null) {
  if (query === null) return undefined;
  const size = query === 'compact' || query === 'hero' ? query : 'card';
  return RUN_POSTER_LAYOUTS[size];
}

export function getRunPosterFilename(id: string, theme: 'dark' | 'light', size: RunPosterSize) {
  const suffix = size === 'card' ? '' : `-${size}`;
  return `${id}-${theme}${suffix}.webp`;
}
