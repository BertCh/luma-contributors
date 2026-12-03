// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Indexes the A5 0.8 triangular lattice and checks the actual pentagon. The published
 * dggs module supplies orientation, quaternary moves, key decode and pentagon vertices.
 */
export const A5_POINT_TO_CELL_CURVE_WGSL = /* wgsl */ `
const A5_MISSING_KEY = vec2u(0xffffffffu);

fn a5HeaderKey(header: u32) -> vec2u {
  return vec2u(header << 26u, 0u) | dggs_u64_shift_left(vec2u(0u, 1u), A5_MARKER_BIT);
}

// The official A5 digit walk cuts each oriented parent triangle along the three lattice
// line families i, j and i+j. Four times a triangle's interior probe is always integral.
fn a5ProbeDigit(relative: vec2i, flips: vec2i, halfEdge: i32) -> u32 {
  let diagonal = (relative.x + relative.y) * flips.x;
  let first = relative.x * flips.y;
  let second = relative.y * flips.x;
  let leading = select(diagonal, second, flips.x != flips.y);
  let trailing = select(second, diagonal, flips.x != flips.y);
  if (leading < halfEdge) { return 0u; }
  if (first > halfEdge) { return 3u; }
  return select(1u, 2u, trailing > halfEdge);
}

fn a5ProbeKey(probe: vec2i, cellHeader: vec2u, orientation: u32) -> vec2u {
  let flipAxes = dggs_a5_is_flip_ij_orientation(orientation);
  let invertSecond = dggs_a5_is_invert_j_orientation(orientation);
  let reversed = dggs_a5_is_reverse_orientation(orientation);
  var point = select(probe, probe.yx, flipAxes);
  if (invertSecond) {
    point.y = i32(4u << A5_CURVE_LEVELS) - point.x - point.y;
  }
  var digits: array<u32, 28>;
  var pivot = vec2i(0);
  var flips = vec2i(1);
  for (var remaining = A5_CURVE_LEVELS; remaining > 0u; remaining -= 1u) {
    let digitIndex = remaining - 1u;
    let halfEdge = i32(4u << digitIndex);
    let digit = a5ProbeDigit(point - pivot, flips, halfEdge);
    digits[digitIndex] = digit;
    let latticeStep = dggs_a5_kj_to_ij(dggs_a5_quaternary_to_kj(digit, flips));
    pivot += latticeStep * halfEdge;
    flips *= dggs_a5_quaternary_to_flips(digit);
  }

  // Inverse permutations of the published dggs A5 decoder, applied from the leaf up.
  let inverse = array<u32, 8>(0u, 1u, 7u, 2u, 3u, 4u, 5u, 6u);
  let inverseSwapped = array<u32, 8>(0u, 1u, 2u, 4u, 5u, 6u, 7u, 3u);
  for (var digitIndex = 0u; digitIndex < A5_CURVE_LEVELS; digitIndex += 1u) {
    let parent = digits[digitIndex];
    flips *= dggs_a5_quaternary_to_flips(parent);
    if (digitIndex == 0u) { continue; }
    let useMiddlePair = invertSecond != (flips.x != flips.y);
    let firstParent = select(0u, 1u, useMiddlePair);
    if (parent < firstParent || parent > firstParent + 1u) { continue; }
    let source = 4u * (parent - firstParent) + digits[digitIndex - 1u];
    let destination = select(inverse[source], inverseSwapped[source], flipAxes);
    digits[digitIndex - 1u] = destination % 4u;
    digits[digitIndex] = firstParent + destination / 4u;
  }

  var key = cellHeader;
  for (var digitIndex = 0u; digitIndex < A5_CURVE_LEVELS; digitIndex += 1u) {
    let digit = select(digits[digitIndex], 3u - digits[digitIndex], reversed);
    key |= dggs_u64_shift_left(vec2u(0u, digit), A5_MARKER_BIT + 1u + 2u * digitIndex);
  }
  return key;
}

struct A5SplitLatticePoint {
  whole: vec2i,
  fraction: vec2f,
};

fn a5SplitLatticePoint(point: A5LatticePoint) -> A5SplitLatticePoint {
  // Subtract with integer-backed split arithmetic before collapsing to f32. Native
  // reassociation can otherwise round away several lattice units in the low words.
  let high = vec2f(point.first.x, point.second.x);
  let highWhole = floor(high);
  let firstResidual = sub_fp64(point.first, vec2f(highWhole.x, 0.0));
  let secondResidual = sub_fp64(point.second, vec2f(highWhole.y, 0.0));
  let residual = vec2f(firstResidual.x + firstResidual.y, secondResidual.x + secondResidual.y);
  let lowWhole = floor(residual);
  return A5SplitLatticePoint(vec2i(highWhole) + vec2i(lowWhole), residual - lowWhole);
}

fn a5InsidePentagon(key: vec2u, point: A5SplitLatticePoint) -> bool {
  let cell = dggs_a5_deserialize(key);
  let anchor = dggs_a5_make_anchor(key, cell, dggs_a5_segment_to_anchor_info(cell));
  let difference = point.whole - anchor.offset;
  if (any(abs(difference) > vec2i(3))) { return false; }
  let coordinates = vec2f(difference) + point.fraction;
  var planar = vec2f((coordinates.x + coordinates.y) * A5_EDGE.x,
    (coordinates.x - coordinates.y) * A5_CORNER_HEIGHT.x);
  // Invert the decoded anchor's rigid transform on the query, then use the
  // published canonical polygon. This avoids subtracting world-scale f32 vertices.
  let mixedFlips = anchor.flips.x != anchor.flips.y;
  if (mixedFlips) {
    planar += f32(anchor.flips.y) * vec2f(A5_EDGE.x, -A5_CORNER_HEIGHT.x);
  }
  if (anchor.flips.y == -1) { planar = -planar; }
  let reflected = select(anchor.q > 1u, anchor.q == 0u || anchor.q == 3u, mixedFlips);
  if (reflected) { planar.y = -planar.y; }
  let scale = f32(1u << A5_CURVE_LEVELS);
  let margin = A5_PROJECTION_MARGIN * scale + 0.00001;
  var first = dggs_a5_get_base_pentagon_vertex(4u);
  for (var vertex = 0u; vertex < 5u; vertex += 1u) {
    let second = dggs_a5_get_base_pentagon_vertex(vertex);
    let edge = second - first;
    let delta = planar - first;
    // The dggs boundary loop is clockwise in planar coordinates.
    let crossDistance = delta.x * edge.y - delta.y * edge.x;
    if (!(crossDistance > margin * length(edge))) { return false; }
    first = second;
  }
  return true;
}

fn a5ProbeTriangle(
  square: vec2i, upper: bool, point: A5SplitLatticePoint, header: vec2u, orientation: u32
) -> vec2u {
  let scale = i32(1u << A5_CURVE_LEVELS);
  if (any(square < vec2i(0)) || square.x + square.y + select(0, 1, upper) >= scale) {
    return A5_MISSING_KEY;
  }
  let probe = 4 * square + vec2i(select(1, 3, upper));
  let key = a5ProbeKey(probe, header, orientation);
  return select(A5_MISSING_KEY, key, a5InsidePentagon(key, point));
}

fn a5FindPentagon(lattice: A5LatticePoint, header: vec2u, orientation: u32) -> vec2u {
  let point = a5SplitLatticePoint(lattice);
  let upper = point.fraction.x + point.fraction.y >= 1.0;
  let first = a5ProbeTriangle(point.whole, upper, point, header, orientation);
  if (any(first != A5_MISSING_KEY)) { return first; }

  // The triangular estimate can miss a pentagon that protrudes beyond its triangle.
  // Try the two probe points of each surrounding lattice square, at most 49 more tests.
  // The unscaled pentagon spans less than two units on either lattice axis.
  for (var row = -2; row <= 2; row += 1) {
    for (var column = -2; column <= 2; column += 1) {
      for (var triangleIndex = 0u; triangleIndex < 2u; triangleIndex += 1u) {
        if (row == 0 && column == 0 && ((triangleIndex == 1u) == upper)) { continue; }
        let square = point.whole + vec2i(column, row);
        let key = a5ProbeTriangle(square, triangleIndex == 1u, point, header, orientation);
        if (any(key != A5_MISSING_KEY)) { return key; }
      }
    }
  }
  return A5_MISSING_KEY;
}

fn a5Lookup(coordinates: vec2f) -> vec2u {
  if (abs(coordinates.y) == 90.0) {
    if (A5_RESOLUTION != 0u) { return A5_MISSING_KEY; }
    return a5HeaderKey(select(0u, 9u, coordinates.y < 0.0));
  }
  let point = a5NearestFacePoint(a5UnitPoint(coordinates));
  if (!point.resolved) { return A5_MISSING_KEY; }
  if (A5_RESOLUTION == 0u) { return a5HeaderKey(point.face); }

  let first = dggs_a5_get_origin_first_quintant(point.face);
  let step = dggs_a5_get_origin_step(point.face);
  let relative = u32((step * (i32(point.quintant) - i32(first)) + 5) % 5);
  let header = a5HeaderKey(5u * point.face + relative);
  if (A5_RESOLUTION == 1u) { return header; }

  let orientation = dggs_a5_get_origin_orientation(point.face, relative);
  return a5FindPentagon(a5ProjectToLattice(point.tangent), header, orientation);
}
`;
