// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Symbolic ray from the side of a hole edge at extreme magnitudes. Its probe is the
 * exact midpoint plus an infinitesimal normal toward the filled face, with the
 * existing downward/rightward tie convention. Requires the ring bindings and wide arithmetic.
 * @internal
 */
export const RING_WIDE_SHELL_WGSL = /* wgsl */ `
fn ringWideProbeAbove(probe: ExactProbe, height: f32) -> bool {
  let firstOrder = ringWideCompare(height, probe.start.y);
  let secondOrder = ringWideCompare(height, probe.end.y);
  if (firstOrder >= 0 && secondOrder >= 0 && (firstOrder != 0 || secondOrder != 0)) { return true; }
  if (firstOrder <= 0 && secondOrder <= 0 && (firstOrder != 0 || secondOrder != 0)) { return false; }
  var order = 0;
  if (firstOrder != 0) {
    var heightDifference: RingWideSum;
    let oneBits = 0x3f800000u;
    let heightBits = bitcast<u32>(height);
    ringWideAddProduct(&heightDifference, heightBits, 0x40000000u, false);
    ringWideAddProduct(&heightDifference, bitcast<u32>(probe.start.y), oneBits, true);
    ringWideAddProduct(&heightDifference, bitcast<u32>(probe.end.y), oneBits, true);
    order = ringWideSign(&heightDifference);
  }
  if (order != 0) { return order > 0; }
  return probe.side * ringWideCompare(probe.end.x, probe.start.x) <= 0;
}

fn ringWideQuarterTurn(point: vec2f) -> vec2f {
  // A CCW rotation, with a bitwise sign change to retain a subnormal component.
  return vec2f(bitcast<f32>(bitcast<u32>(point.y) ^ 0x80000000u), point.x);
}

fn ringWideProbeSide(probe: ExactProbe, first: vec2f, second: vec2f) -> i32 {
  // Twice the determinant of the true midpoint, by linearity in the third point.
  var sum: RingWideSum;
  ringWideAddOrientation(&sum, first, second, probe.start);
  ringWideAddOrientation(&sum, first, second, probe.end);
  let side = ringWideSign(&sum);
  if (side != 0) { return side; }
  // cross(edge, rotated probe edge) is dot(edge, probe edge), giving the side
  // of the infinitesimal normal when the midpoint lies exactly on the edge line.
  let normalSide = ringWideCross(
    first, second, ringWideQuarterTurn(probe.start), ringWideQuarterTurn(probe.end)
  );
  if (normalSide != 0) { return normalSide * probe.side; }
  let horizontalOrder = ringWideCompare(second.x, first.x);
  return select(ringWideCompare(second.y, first.y), -horizontalOrder, horizontalOrder != 0);
}

fn ringWideContainsProbe(probe: ExactProbe, first: u32, last: u32) -> bool {
  if (last < first + 3u) { return false; }
  var inside = false;
  var previous = getRingVertex(last - 1u);
  var previousAbove = ringWideProbeAbove(probe, previous.y);
  for (var row = first; row < last; row++) {
    let current = getRingVertex(row);
    let currentAbove = ringWideProbeAbove(probe, current.y);
    if (currentAbove != previousAbove) {
      let side = ringWideProbeSide(probe, previous, current);
      let upward = ringWideCompare(current.y, previous.y) > 0;
      if ((upward && side > 0) || (!upward && side < 0)) { inside = !inside; }
    }
    previous = current;
    previousAbove = currentAbove;
  }
  return inside;
}

fn ringWideBoundsContain(outer: vec4f, inner: vec4f) -> bool {
  return ringWideCompare(outer.x, inner.x) <= 0 && ringWideCompare(outer.y, inner.y) <= 0 &&
    ringWideCompare(outer.z, inner.z) >= 0 && ringWideCompare(outer.w, inner.w) >= 0;
}
`;
