// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const FOOTPRINT_ROW_WGSL = /* wgsl */ `
// Keep GPUPolygonRasterization's row ranges and crossing budget exact even when both
// sides of a scene-space row center round to the same normalized ordinate.
fn preserveFootprintRow(value: f32, normalized: f32, origin: f32, size: f32) -> f32 {
  let row = u32(clamp(ceil(normalized - 0.5), 0.0, f32(HEIGHT)));
  if ((row == 0u || compareVoxelPlane(value, origin, size, f32(row) - 0.5) > 0) &&
      (row == HEIGHT || compareVoxelPlane(value, origin, size, f32(row) + 0.5) <= 0)) {
    return normalized;
  }
  let exactRow = getVoxelThreshold(value, origin, size, HEIGHT, 0.5, false);
  if (exactRow < row) { return f32(exactRow) + 0.5; }
  // The next float above the preceding center has the exact desired ceil(y - 0.5).
  return bitcast<f32>(bitcast<u32>(f32(exactRow) - 0.5) + 1u);
}
`;

export const FOOTPRINT_COVERAGE_WGSL = /* wgsl */ `
fn crossesFootprintRay(first: vec2f, second: vec2f, origin: vec2f, size: f32, center: vec2f) -> bool {
  let firstAbove = compareVoxelPlane(first.y, origin.y, size, center.y) > 0;
  let secondAbove = compareVoxelPlane(second.y, origin.y, size, center.y) > 0;
  if (firstAbove == secondAbove) { return false; }
  // Count crossings strictly to the right. The lower endpoint belongs to the row.
  let side = orientVoxelGridProjection(first, second, origin, size, center);
  // Parentheses keep WGSL template disambiguation from consuming the comparisons.
  return select((side < 0), (side > 0), secondAbove);
}

fn loadFootprintPosition(vertex: u32) -> vec2f {
  let start = positionsOffset + 2u * vertex;
  return vec2f(positions[start], positions[start + 1u]);
}

fn coversFootprintCenter(firstPolygon: u32, endPolygon: u32, origin: vec2f, size: f32, center: vec2f) -> bool {
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let endRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    var covered = false;
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffsets[ringOffsetsOffset + ring];
      let endVertex = ringOffsets[ringOffsetsOffset + ring + 1u];
      var previous = loadFootprintPosition(endVertex - 1u);
      for (var vertex = firstVertex; vertex < endVertex; vertex++) {
        let current = loadFootprintPosition(vertex);
        covered = covered != crossesFootprintRay(previous, current, origin, size, center);
        previous = current;
      }
    }
    if (covered) { return true; }
  }
  return false;
}
`;
