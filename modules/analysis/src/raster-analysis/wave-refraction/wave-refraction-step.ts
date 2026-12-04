// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * First threshold crossing of bilinear depth inside one footprint, or 2 for a wet segment.
 * Bilinear interpolation is a convex combination, so four wet corners certify the whole
 * footprint. Otherwise form the quadratic in local coordinates to avoid cancellation from
 * sampling and subtracting rounded global positions.
 *
 * @internal
 */
export function getFootprintDryFraction(
  depths: readonly [number, number, number, number],
  startColumn: number,
  startRow: number,
  endColumn: number,
  endRow: number,
  minimumDepth: number
): number {
  if (depths.every(depth => depth > minimumDepth)) return 2;
  const northwest = depths[0] - minimumDepth;
  const northeast = depths[1] - minimumDepth;
  const southwest = depths[2] - minimumDepth;
  const southeast = depths[3] - minimumDepth;
  const scale = Math.max(
    Math.abs(northwest),
    Math.abs(northeast),
    Math.abs(southwest),
    Math.abs(southeast)
  );
  if (!(scale > 0)) return 0;
  const topLeft = northwest / scale;
  const topRight = northeast / scale;
  const bottomLeft = southwest / scale;
  const bottomRight = southeast / scale;
  const topSlope = topRight - topLeft;
  const bottomSlope = bottomRight - bottomLeft;
  const leftSlope = bottomLeft - topLeft;
  const rightSlope = bottomRight - topRight;
  const crossSlope = bottomSlope - topSlope;
  // Weighted endpoints preserve small depths at cell centres next to much deeper corners.
  const first =
    (topLeft * (1 - startColumn) + topRight * startColumn) * (1 - startRow) +
    (bottomLeft * (1 - startColumn) + bottomRight * startColumn) * startRow;
  if (!(first > 0)) return 0;
  const last =
    (topLeft * (1 - endColumn) + topRight * endColumn) * (1 - endRow) +
    (bottomLeft * (1 - endColumn) + bottomRight * endColumn) * endRow;
  const columnDelta = endColumn - startColumn;
  const rowDelta = endRow - startRow;
  const quadratic = crossSlope * columnDelta * rowDelta;
  // Blend the edge derivatives directly. At a clamped face the unused edge must not
  // cancel the small slope of the sampled edge, especially beside missing elevation.
  const linear =
    (topSlope * (1 - startRow) + bottomSlope * startRow) * columnDelta +
    (leftSlope * (1 - startColumn) + rightSlope * startColumn) * rowDelta;
  if (last > 0) {
    if (!(quadratic > 0)) return 2;
    const vertex = -linear / (2 * quadratic);
    if (!(vertex > 0 && vertex < 1) || first + 0.5 * linear * vertex > 0) return 2;
  }
  // Use the form without a cancelling subtraction, including descending linear profiles.
  const discriminant = Math.max(0, linear * linear - 4 * quadratic * first);
  const root = Math.sqrt(discriminant);
  const crossing = linear > 0 ? (-linear - root) / (2 * quadratic) : (2 * first) / (-linear + root);
  return Math.min(1, Math.max(0, crossing));
}

/** Float32 equivalent of `getFootprintDryFraction`. @internal */
export const FOOTPRINT_DRY_FRACTION_WGSL = /* wgsl */ `
fn getFootprintDryFraction(
  corners: vec4<f32>, start: vec2<f32>, end: vec2<f32>, minimumDepth: f32
) -> f32 {
  if (all(corners > vec4<f32>(minimumDepth))) { return 2.0; }
  let relative = corners - vec4<f32>(minimumDepth);
  let magnitude = abs(relative);
  let scale = max(max(magnitude.x, magnitude.y), max(magnitude.z, magnitude.w));
  if (!(scale > 0.0)) { return 0.0; }
  let normalized = relative / scale;
  let topSlope = normalized.y - normalized.x;
  let bottomSlope = normalized.w - normalized.z;
  let leftSlope = normalized.z - normalized.x;
  let rightSlope = normalized.w - normalized.y;
  let crossSlope = bottomSlope - topSlope;
  let first = (normalized.x * (1.0 - start.x) + normalized.y * start.x) * (1.0 - start.y) +
    (normalized.z * (1.0 - start.x) + normalized.w * start.x) * start.y;
  if (!(first > 0.0)) { return 0.0; }
  let last = (normalized.x * (1.0 - end.x) + normalized.y * end.x) * (1.0 - end.y) +
    (normalized.z * (1.0 - end.x) + normalized.w * end.x) * end.y;
  let delta = end - start;
  let quadratic = crossSlope * delta.x * delta.y;
  let linear = (topSlope * (1.0 - start.y) + bottomSlope * start.y) * delta.x +
    (leftSlope * (1.0 - start.x) + rightSlope * start.x) * delta.y;
  if (last > 0.0) {
    if (!(quadratic > 0.0)) { return 2.0; }
    let vertex = -linear / (2.0 * quadratic);
    if (!(vertex > 0.0 && vertex < 1.0) || first + 0.5 * linear * vertex > 0.0) { return 2.0; }
  }
  let discriminant = max(0.0, linear * linear - 4.0 * quadratic * first);
  let root = sqrt(discriminant);
  if (linear > 0.0) { return clamp((-linear - root) / (2.0 * quadratic), 0.0, 1.0); }
  return clamp((2.0 * first) / (-linear + root), 0.0, 1.0);
}
`;
