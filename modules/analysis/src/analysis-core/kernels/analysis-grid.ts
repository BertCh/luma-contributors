// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Map an inclusive analysis extent to a zero-based cell, scaling extreme bounds before subtraction. */
export const ANALYSIS_GRID_COORDINATE_WGSL = /* wgsl */ `
fn getAnalysisGridCoordinate(value: f32, low: f32, high: f32, size: u32) -> u32 {
  if (value <= low || low == high) { return 0u; }
  if (value >= high) { return size - 1u; }
  let scale = select(1.0, 0.125, max(abs(low), abs(high)) >= 0x1p125f);
  let fraction = (value * scale - low * scale) / (high * scale - low * scale);
  return min(size - 1u, u32(fraction * f32(size)));
}
`;
