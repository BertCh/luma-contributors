// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * The incoming spectral ray's true rectangle chord. Exact zero alone is parallel. Snap only
 * the slab that owns the entry (both at an exact corner). The entry and chord length are
 * kept separate from the tracing position so a dry entrance cannot be skipped.
 *
 * @internal
 */
export function getSpectralRayEntry(
  originColumn: number,
  originRow: number,
  directionColumn: number,
  directionRow: number,
  width: number,
  height: number
): {column: number; row: number; enter: number; chord: number} | null {
  if (
    (directionColumn === 0 && (originColumn <= 0 || originColumn >= width)) ||
    (directionRow === 0 && (originRow <= 0 || originRow >= height))
  )
    return null;
  const faceColumn = directionColumn < 0 ? width : 0;
  const faceRow = directionRow < 0 ? height : 0;
  const nearColumn =
    directionColumn === 0 ? -Infinity : (faceColumn - originColumn) / directionColumn;
  const nearRow = directionRow === 0 ? -Infinity : (faceRow - originRow) / directionRow;
  const farColumn =
    directionColumn === 0 ? Infinity : (width - faceColumn - originColumn) / directionColumn;
  const farRow = directionRow === 0 ? Infinity : (height - faceRow - originRow) / directionRow;
  const enter = Math.max(nearColumn, nearRow);
  const chord = Math.min(farColumn, farRow) - enter;
  if (!(chord > 0)) return null;

  const entersColumn = enter === nearColumn;
  const entersRow = enter === nearRow;
  const entryColumn = entersColumn ? faceColumn : originColumn + enter * directionColumn;
  const entryRow = entersRow ? faceRow : originRow + enter * directionRow;
  return entryColumn >= 0 && entryColumn <= width && entryRow >= 0 && entryRow <= height
    ? {column: entryColumn, row: entryRow, enter, chord}
    : null;
}

/** Column, row, chord entry parameter and chord length (zero for a miss). @internal */
export const SPECTRAL_ENTRY_WGSL = /* wgsl */ `
fn getSpectralRayEntry(origin: vec2<f32>, direction: vec2<f32>, extent: vec2<f32>) -> vec4<f32> {
  if ((direction.x == 0.0 && (origin.x <= 0.0 || origin.x >= extent.x)) ||
      (direction.y == 0.0 && (origin.y <= 0.0 || origin.y >= extent.y))) {
    return vec4<f32>(0.0);
  }
  let faceColumn = select(0.0, extent.x, direction.x < 0.0);
  let faceRow = select(0.0, extent.y, direction.y < 0.0);
  var nearColumn = -1.0e30;
  var nearRow = -1.0e30;
  var farColumn = 1.0e30;
  var farRow = 1.0e30;
  if (direction.x != 0.0) {
    nearColumn = (faceColumn - origin.x) / direction.x;
    farColumn = (extent.x - faceColumn - origin.x) / direction.x;
  }
  if (direction.y != 0.0) {
    nearRow = (faceRow - origin.y) / direction.y;
    farRow = (extent.y - faceRow - origin.y) / direction.y;
  }
  let enter = max(nearColumn, nearRow);
  let chord = min(farColumn, farRow) - enter;
  if (!(chord > 0.0)) { return vec4<f32>(0.0); }

  let column = select(origin.x + enter * direction.x, faceColumn, enter == nearColumn);
  let row = select(origin.y + enter * direction.y, faceRow, enter == nearRow);
  let admitted = column >= 0.0 && column <= extent.x && row >= 0.0 && row <= extent.y;
  return vec4<f32>(column, row, enter, select(0.0, chord, admitted));
}
`;
