// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Index by the contributor's esda quadrant code. Zero includes untested rows. */
export const CLUSTER_COLORS: readonly [number, number, number][] = [
  [202, 211, 216],
  [197, 54, 43],
  [245, 162, 102],
  [32, 83, 153],
  [101, 182, 204]
];
export const CLUSTER_LABELS = [
  'Not significant or untested',
  'High–high',
  'Low–high',
  'Low–low',
  'High–low'
] as const;

/** Use the same packed probabilities and alpha as the live shaders. */
export function classifySignificance(probability: number | null | undefined, alpha: number) {
  if (probability == null || !(probability >= 0 && probability <= 1)) return 'Untested';
  return Math.fround(probability) <= Math.fround(alpha) ? 'Significant' : 'Not significant';
}

export function isSignificant(probability: number | null | undefined, alpha: number): boolean {
  return classifySignificance(probability, alpha) === 'Significant';
}

export function classifyHotSpot(
  zScore: number | null | undefined,
  probability: number | null | undefined,
  alpha: number
) {
  if (zScore == null || !Number.isFinite(zScore)) return 'Untested';
  const significance = classifySignificance(probability, alpha);
  if (significance !== 'Significant') return significance;
  if (zScore > 0) return 'Hot spot';
  if (zScore < 0) return 'Cold spot';
  return 'Not significant';
}
