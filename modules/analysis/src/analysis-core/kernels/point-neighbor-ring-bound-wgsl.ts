// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Lower bound on the distance along one axis to a point outside the visited cells. Include
 * `IS_FINITE_VALUE_WGSL` in the kernel. The caller takes the smaller bound over its axes and
 * stops only when the current squared distance is strictly smaller than the squared bound.
 *
 * @internal
 */
export const POINT_NEIGHBOR_RING_BOUND_WGSL = /* wgsl */ `
// The square of this cap is finite (3.0625e38) and exceeds the point-pattern distance ceiling.
// Cap the clearance before squaring, including when the entire axis has been visited.
const POINT_NEIGHBOR_MAXIMUM_CLEARANCE: f32 = 1.75e19;

fn getPointNeighborAxisClearance(
  position: f32, minimum: f32, maximum: f32, cellSize: f32,
  firstCell: i32, lastCell: i32, axisLastCell: i32
) -> f32 {
  if (firstCell == 0 && lastCell == axisLastCell) {
    return POINT_NEIGHBOR_MAXIMUM_CLEARANCE;
  }
  let positionOffset = position - minimum;
  let extent = maximum - minimum;
  if (!isFiniteValue(positionOffset) || !isFiniteValue(extent) || !(cellSize > 0.0)) {
    return 0.0;
  }
  // Reconstruct only internal cell faces, in the same local coordinates as cell assignment.
  // The extent term covers rounding of subtraction, division, face reconstruction and the
  // distance comparison (it allows 32 float32 unit-scale spacings). The cell term also pads
  // the face at a rounded cell boundary. The normal-float floor covers flushed subnormals.
  let slack = extent * 0.000003814697265625 + cellSize * 0.0009765625 + 1.17549435e-38;
  var clearance = POINT_NEIGHBOR_MAXIMUM_CLEARANCE;
  if (firstCell > 0) {
    let boundary = f32(firstCell) * cellSize;
    if (!isFiniteValue(boundary)) { return 0.0; }
    let gap = max(positionOffset - boundary, 0.0);
    clearance = min(clearance, gap - slack);
  }
  if (lastCell < axisLastCell) {
    let boundary = f32(lastCell + 1) * cellSize;
    if (!isFiniteValue(boundary)) { return 0.0; }
    let gap = max(boundary - positionOffset, 0.0);
    clearance = min(clearance, gap - slack);
  }
  return max(clearance, 0.0);
}
`;
