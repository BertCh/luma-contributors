// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Inclusive bounds in displayed standard deviations, including the clamped ±3σ tails. */
export type MoranBrush = readonly [
  minimumValue: number,
  minimumLag: number,
  maximumValue: number,
  maximumLag: number
];

const FULL_EXTENT: MoranBrush = [-3, -3, 3, 3];

/** Padding in CSS pixels, shared with the GPU point transform. */
export const POINT_PADDING = 6;

/** The shader can test the same bounds with or without a brush. */
export function getMoranBrushBounds(brush?: MoranBrush | null): MoranBrush {
  if (!brush) return FULL_EXTENT;
  const [minimumValue, minimumLag, maximumValue, maximumLag] = brush;
  if (
    brush.length !== 4 ||
    ![minimumValue, minimumLag, maximumValue, maximumLag].every(
      value => Number.isFinite(value) && value >= -3 && value <= 3
    ) ||
    minimumValue > maximumValue ||
    minimumLag > maximumLag
  ) {
    throw new RangeError('MoranBrush requires ordered value and lag bounds within [-3, 3]');
  }
  return brush;
}

/** Convert a drag in canvas-local CSS pixels. A click or a line has no brush area. */
export function getDragBounds(
  width: number,
  height: number,
  startX: number,
  startY: number,
  endX: number,
  endY: number
): MoranBrush | null {
  if (
    width <= POINT_PADDING * 2 ||
    height <= POINT_PADDING * 2 ||
    Math.abs(startX - endX) < 3 ||
    Math.abs(startY - endY) < 3
  )
    return null;
  function standardize(position: number, size: number) {
    const fraction = (position - POINT_PADDING) / (size - POINT_PADDING * 2);
    return Math.min(3, Math.max(-3, fraction * 6 - 3));
  }
  const left = standardize(Math.min(startX, endX), width);
  const right = standardize(Math.max(startX, endX), width);
  // Canvas coordinates increase down the page, spatial lag increases upwards.
  const bottom = -standardize(Math.max(startY, endY), height);
  const top = -standardize(Math.min(startY, endY), height);
  return left < right && bottom < top ? [left, bottom, right, top] : null;
}
