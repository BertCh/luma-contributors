// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getSizeRouteWGSL} from './polygon-triangulation-monotone-wgsl';

/** Polygons with more vertices than this use the z-order hash (same threshold as Earcut). */
const Z_ORDER_HASH_MINIMUM_VERTICES = 80;

/** Earcut declarations and body, kept separate from graph routing. @internal */
export function getTriangulationWGSL(options: {
  vertexCount: number;
  polygonCount: number;
  ringCount: number;
  indexLength: number;
  nodeCount: number;
  useZOrderHash: boolean;
  maximumWork: number;
  writeTriangleCount: boolean;
  routingPass?: 'first' | 'fallback';
  minimumVertices: number;
}): string {
  return /* wgsl */ `
const VERTEX_COUNT: u32 = ${options.vertexCount}u;
const POLYGON_COUNT: u32 = ${options.polygonCount}u;
const INDEX_LENGTH: u32 = ${options.indexLength}u;
const SCRATCH_NODE_COUNT: u32 = ${options.nodeCount}u;
const Z_BASE: u32 = ${4 * options.nodeCount}u;
const USE_Z_HASH: bool = ${options.useZOrderHash};
const Z_HASH_MINIMUM_VERTICES: u32 = ${Z_ORDER_HASH_MINIMUM_VERTICES}u;
const WORK_LIMIT: u32 = ${options.maximumWork}u;
const NONE: u32 = 0xffffffffu;
${options.routingPass === 'first' ? getSizeRouteWGSL(options.minimumVertices, true) : ''}
var<private> nodeBase: u32;
var<private> nodeCursor: u32;
var<private> nodeLimit: u32;
var<private> workDone: u32;
var<private> failed: bool;
var<private> incomplete: bool;
var<private> filteredOut: bool;
var<private> triangleBase: u32;
var<private> triangleSlots: u32;
var<private> trianglesWritten: u32;
var<private> hashed: bool;
var<private> hashMinimum: vec2f;
var<private> hashScale: f32;

// Node n lives in scratch words 4n..4n+3: next, previous, vertex row, spare (hole queue, ring stack).
fn nextOf(node: u32) -> u32 { return scratch[scratchOffset + 4u * node]; }
fn prevOf(node: u32) -> u32 { return scratch[scratchOffset + 4u * node + 1u]; }
fn vertexOf(node: u32) -> u32 { return scratch[scratchOffset + 4u * node + 2u]; }
fn setNext(node: u32, value: u32) { scratch[scratchOffset + 4u * node] = value; }
// z-order list of node n: z, previous in z order, next in z order (NONE-terminated).
fn zOf(node: u32) -> u32 { return scratch[scratchOffset + Z_BASE + 3u * node]; }
fn prevZOf(node: u32) -> u32 { return scratch[scratchOffset + Z_BASE + 3u * node + 1u]; }
fn nextZOf(node: u32) -> u32 { return scratch[scratchOffset + Z_BASE + 3u * node + 2u]; }
fn setZ(node: u32, value: u32) { scratch[scratchOffset + Z_BASE + 3u * node] = value; }
fn setPrevZ(node: u32, value: u32) { scratch[scratchOffset + Z_BASE + 3u * node + 1u] = value; }
fn setNextZ(node: u32, value: u32) { scratch[scratchOffset + Z_BASE + 3u * node + 2u] = value; }
fn setPrev(node: u32, value: u32) { scratch[scratchOffset + 4u * node + 1u] = value; }
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn pointOf(node: u32) -> vec2f { return vertexAt(vertexOf(node)); }
fn samePoint(first: vec2f, second: vec2f) -> bool { return first.x == second.x && first.y == second.y; }
fn spend(amount: u32) {
  if (failed) { return; }
  // Check before addition: WORK_LIMIT may be the uint32 maximum.
  if (amount > WORK_LIMIT - workDone) { failed = true; return; }
  workDone += amount;
}

// Sign of Earcut's area(p, q, r), which is minus the orientation: negative at a convex vertex
// of the (counter-clockwise) working order. A predicate that cannot be certified (non-finite
// coordinates) fails the polygon: no decision may rest on it.
fn areaSign(p: vec2f, q: vec2f, r: vec2f) -> i32 {
  let result = orientSign(p, q, r);
  if (result == 2) {
    failed = true;
    return 0;
  }
  return -result;
}
fn orientOf(p: vec2f, q: vec2f, r: vec2f) -> i32 {
  let result = orientSign(p, q, r);
  if (result == 2) {
    failed = true;
    return 0;
  }
  return result;
}

fn createNode(vertex: u32) -> u32 {
  if (nodeCursor >= nodeLimit) {
    failed = true;
    return nodeBase;
  }
  let node = nodeCursor;
  nodeCursor += 1u;
  scratch[scratchOffset + 4u * node + 2u] = vertex;
  if (hashed) {
    setPrevZ(node, NONE);
    setNextZ(node, NONE);
  }
  return node;
}
fn insertNode(vertex: u32, last: u32) -> u32 {
  let node = createNode(vertex);
  if (last == NONE) {
    setPrev(node, node);
    setNext(node, node);
  } else {
    let following = nextOf(last);
    setNext(node, following);
    setPrev(node, last);
    setPrev(following, node);
    setNext(last, node);
  }
  return node;
}
fn removeNode(node: u32) {
  if (hashed) {
    let previousZ = prevZOf(node);
    let followingZ = nextZOf(node);
    if (previousZ != NONE) { setNextZ(previousZ, followingZ); }
    if (followingZ != NONE) { setPrevZ(followingZ, previousZ); }
  }
  setPrev(nextOf(node), prevOf(node));
  setNext(prevOf(node), nextOf(node));
}
fn equalNodes(first: u32, second: u32) -> bool { return samePoint(pointOf(first), pointOf(second)); }

// Winding of a ring at its lexicographically smallest vertex: 1 counter-clockwise, -1 clockwise,
// 0 undetermined, 2 uncertain.
fn ringWinding(start: u32, count: u32) -> i32 {
  var extreme = 0u;
  for (var k = 1u; k < count; k++) {
    let candidate = vertexAt(start + k);
    let best = vertexAt(start + extreme);
    if (candidate.x < best.x || (candidate.x == best.x && candidate.y < best.y)) { extreme = k; }
  }
  let center = vertexAt(start + extreme);
  var previous = extreme;
  var next = extreme;
  var foundPrevious = false;
  var foundNext = false;
  for (var step = 1u; step < count; step++) {
    if (!foundPrevious) {
      previous = (extreme + count - step) % count;
      foundPrevious = !samePoint(vertexAt(start + previous), center);
    }
    if (!foundNext) {
      next = (extreme + step) % count;
      foundNext = !samePoint(vertexAt(start + next), center);
    }
  }
  if (!foundPrevious || !foundNext) { return 0; }
  return orientSign(vertexAt(start + previous), center, vertexAt(start + next));
}

// Circular list of a ring in counter-clockwise (shell) or clockwise (hole) working order.
fn linkedList(start: u32, count: u32, wantCounterClockwise: bool) -> u32 {
  if (count == 0u) { return NONE; }
  let winding = ringWinding(start, count);
  var forward = true;
  if (winding == 1 || winding == -1) { forward = (winding == 1) == wantCounterClockwise; }
  var last = NONE;
  for (var k = 0u; k < count; k++) {
    let row = select(start + count - 1u - k, start + k, forward);
    last = insertNode(row, last);
  }
  if (last != NONE && equalNodes(last, nextOf(last))) {
    removeNode(last);
    last = nextOf(last);
  }
  return last;
}

// Removes collinear and coincident nodes; with end == start the whole ring until stable. The
// ring keeps its boundary as a sum of directed segments: two collinear edges add up to the edge
// that replaces them, also where one folds back over the other.
fn filterPoints(start: u32, endIn: u32) -> u32 {
  var end = endIn;
  let full = end == start;
  var p = start;
  loop {
    if (failed) { break; }
    spend(1u);
    var again = false;
    let following = nextOf(p);
    if (p != following &&
        (equalNodes(p, following) || areaSign(pointOf(prevOf(p)), pointOf(p), pointOf(following)) == 0)) {
      if (full || p == end) { end = prevOf(p); }
      filteredOut = true;
      removeNode(p);
      p = prevOf(p);
      again = true;
    } else if (full || p != end) {
      p = following;
      again = !full;
    }
    if (!(again || p != end)) { break; }
  }
  return end;
}

fn pointInTriangle(a: vec2f, b: vec2f, c: vec2f, p: vec2f) -> bool {
  return orientOf(p, c, a) >= 0 && orientOf(p, a, b) >= 0 && orientOf(p, b, c) >= 0;
}

fn isEar(ear: u32) -> bool {
  let a = prevOf(ear);
  let c = nextOf(ear);
  let pa = pointOf(a);
  let pb = pointOf(ear);
  let pc = pointOf(c);
  let low = min(pa, min(pb, pc));
  let high = max(pa, max(pb, pc));
  var p = nextOf(c);
  while (p != a) {
    spend(1u);
    if (failed) { return false; }
    let pp = pointOf(p);
    if (pp.x >= low.x && pp.x <= high.x && pp.y >= low.y && pp.y <= high.y && !samePoint(pa, pp) &&
        pointInTriangle(pa, pb, pc, pp) &&
        areaSign(pointOf(prevOf(p)), pp, pointOf(nextOf(p))) >= 0) {
      return false;
    }
    p = nextOf(p);
  }
  return true;
}

// Morton code of a point on a 32768 x 32768 grid over the shell's bounding box. Quantisation is
// monotone in each coordinate (and clamped), so every point inside a box has a code between the
// codes of the box's low and high corners.
fn spreadBits(value: u32) -> u32 {
  var x = value;
  x = (x | (x << 8u)) & 0x00ff00ffu;
  x = (x | (x << 4u)) & 0x0f0f0f0fu;
  x = (x | (x << 2u)) & 0x33333333u;
  x = (x | (x << 1u)) & 0x55555555u;
  return x;
}
fn zOrderOf(point: vec2f) -> u32 {
  let scaled = clamp((point - hashMinimum) * hashScale, vec2f(0.0), vec2f(32767.0));
  return spreadBits(u32(scaled.x)) | (spreadBits(u32(scaled.y)) << 1u);
}

// Earcut's indexCurves: every node of the ring gets a code and joins a list sorted by it (stable
// bottom-up merge sort of the linked list).
fn indexCurves(start: u32) {
  var p = start;
  loop {
    spend(1u);
    setZ(p, zOrderOf(pointOf(p)));
    setPrevZ(p, prevOf(p));
    setNextZ(p, nextOf(p));
    p = nextOf(p);
    if (p == start) { break; }
  }
  setNextZ(prevZOf(start), NONE);
  setPrevZ(start, NONE);
  var list = start;
  var inSize = 1u;
  loop {
    var left = list;
    list = NONE;
    var tail = NONE;
    var merges = 0u;
    while (left != NONE) {
      merges += 1u;
      var right = left;
      var leftSize = 0u;
      for (var i = 0u; i < inSize; i++) {
        leftSize += 1u;
        right = nextZOf(right);
        if (right == NONE) { break; }
      }
      var rightSize = inSize;
      while (leftSize > 0u || (rightSize > 0u && right != NONE)) {
        spend(1u);
        var element = NONE;
        if (leftSize != 0u && (rightSize == 0u || right == NONE || zOf(left) <= zOf(right))) {
          element = left;
          left = nextZOf(left);
          leftSize -= 1u;
        } else {
          element = right;
          right = nextZOf(right);
          rightSize -= 1u;
        }
        if (tail != NONE) { setNextZ(tail, element); } else { list = element; }
        setPrevZ(element, tail);
        tail = element;
      }
      left = right;
    }
    setNextZ(tail, NONE);
    if (failed || merges <= 1u) { break; }
    inSize *= 2u;
  }
}

fn blocksEar(p: u32, a: u32, c: u32, pa: vec2f, pb: vec2f, pc: vec2f, low: vec2f, high: vec2f) -> bool {
  spend(1u);
  let pp = pointOf(p);
  return p != a && p != c && pp.x >= low.x && pp.x <= high.x && pp.y >= low.y && pp.y <= high.y &&
    !samePoint(pa, pp) && pointInTriangle(pa, pb, pc, pp) &&
    areaSign(pointOf(prevOf(p)), pp, pointOf(nextOf(p))) >= 0;
}

// Same decision as isEar, but only visits the nodes whose z-order code lies in the code range of
// the triangle's bounding box (Earcut's isEarHashed).
fn isEarHashed(ear: u32) -> bool {
  let a = prevOf(ear);
  let c = nextOf(ear);
  let pa = pointOf(a);
  let pb = pointOf(ear);
  let pc = pointOf(c);
  let low = min(pa, min(pb, pc));
  let high = max(pa, max(pb, pc));
  let minZ = zOrderOf(low);
  let maxZ = zOrderOf(high);
  var before = prevZOf(ear);
  var after = nextZOf(ear);
  while (before != NONE && zOf(before) >= minZ && after != NONE && zOf(after) <= maxZ) {
    if (failed) { return false; }
    if (blocksEar(before, a, c, pa, pb, pc, low, high)) { return false; }
    before = prevZOf(before);
    if (blocksEar(after, a, c, pa, pb, pc, low, high)) { return false; }
    after = nextZOf(after);
  }
  while (before != NONE && zOf(before) >= minZ) {
    if (failed) { return false; }
    if (blocksEar(before, a, c, pa, pb, pc, low, high)) { return false; }
    before = prevZOf(before);
  }
  while (after != NONE && zOf(after) <= maxZ) {
    if (failed) { return false; }
    if (blocksEar(after, a, c, pa, pb, pc, low, high)) { return false; }
    after = nextZOf(after);
  }
  return true;
}

fn isEarTest(ear: u32) -> bool {
  if (hashed) { return isEarHashed(ear); }
  return isEar(ear);
}

// Bounding-box test only: the caller has already established collinearity with areaSign().
fn onSegment(p: vec2f, q: vec2f, r: vec2f) -> bool {
  return q.x <= max(p.x, r.x) && q.x >= min(p.x, r.x) && q.y <= max(p.y, r.y) && q.y >= min(p.y, r.y);
}
fn segmentsIntersect(p1: vec2f, q1: vec2f, p2: vec2f, q2: vec2f, includeBoundary: bool) -> bool {
  let o1 = areaSign(p1, q1, p2);
  let o2 = areaSign(p1, q1, q2);
  let o3 = areaSign(p2, q2, p1);
  let o4 = areaSign(p2, q2, q1);
  if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) { return true; }
  if (!includeBoundary) { return false; }
  if (o1 == 0 && onSegment(p1, p2, q1)) { return true; }
  if (o2 == 0 && onSegment(p1, q2, q1)) { return true; }
  if (o3 == 0 && onSegment(p2, p1, q2)) { return true; }
  if (o4 == 0 && onSegment(p2, q1, q2)) { return true; }
  return false;
}

fn locallyInside(a: u32, b: u32) -> bool {
  let pa = pointOf(a);
  let pb = pointOf(b);
  let before = pointOf(prevOf(a));
  let after = pointOf(nextOf(a));
  if (areaSign(before, pa, after) < 0) {
    return areaSign(pa, pb, after) >= 0 && areaSign(pa, before, pb) >= 0;
  }
  return areaSign(pa, pb, before) < 0 || areaSign(pa, after, pb) < 0;
}

// Sign of twice orient(edgeStart, edgeEnd, midpoint(first, second)). Expand the two endpoint
// determinants together: each endpoint contributes four products, and the two edge-only
// products occur twice. The orientation kernel's integer accumulators give the exact sign for
// product-exponent spans up to ORIENT_MAXIMUM_SPAN. A wider span sets failed, which publishes
// route 2 on the first pass and preserves the monotone fallback. As in the shared orientation
// kernel, WGSL devices may flush subnormal coordinates during float negation before bitcast.
fn getMidpointOrientation(edgeStart: vec2f, edgeEnd: vec2f, first: vec2f, second: vec2f) -> i32 {
  let left = array<f32, 10>(edgeStart.x, edgeStart.y,
    edgeEnd.x, edgeEnd.y, edgeStart.y, edgeStart.x,
    edgeEnd.x, edgeEnd.y, edgeStart.y, edgeStart.x);
  let right = array<f32, 10>(edgeEnd.y, -edgeEnd.x,
    first.y, -first.x, first.x, -first.y,
    second.y, -second.x, second.x, -second.y);
  var exponents: array<i32, 10>;
  var minimumExponent = 100000;
  var maximumExponent = -100000;
  for (var term = 0u; term < 10u; term++) {
    let leftMagnitude = bitcast<u32>(left[term]) & 0x7fffffffu;
    let rightMagnitude = bitcast<u32>(right[term]) & 0x7fffffffu;
    if (leftMagnitude == 0u || rightMagnitude == 0u) { continue; }
    let exponent = i32(max(leftMagnitude >> 23u, 1u) + max(rightMagnitude >> 23u, 1u)) -
      300 + select(0, 1, term < 2u);
    exponents[term] = exponent;
    minimumExponent = min(minimumExponent, exponent);
    maximumExponent = max(maximumExponent, exponent);
  }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) {
    failed = true;
    return 0;
  }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var term = 0u; term < 10u; term++) {
    let leftBits = bitcast<u32>(left[term]);
    let rightBits = bitcast<u32>(right[term]);
    let leftMagnitude = leftBits & 0x7fffffffu;
    let rightMagnitude = rightBits & 0x7fffffffu;
    if (leftMagnitude == 0u || rightMagnitude == 0u) { continue; }
    let product = multiply24(
      (leftMagnitude & 0x7fffffu) | select(0u, 0x800000u, leftMagnitude >= 0x800000u),
      (rightMagnitude & 0x7fffffu) | select(0u, 0x800000u, rightMagnitude >= 0x800000u));
    let shift = u32(exponents[term] - minimumExponent);
    if (((leftBits ^ rightBits) & 0x80000000u) != 0u) {
      accumulateShifted(&negative, product.x, product.y, shift);
    } else {
      accumulateShifted(&positive, product.x, product.y, shift);
    }
  }
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) { return select(-1, 1, plus > minus); }
  }
  return 0;
}

// Test the finite operands before adding: only like signs with a largest exponent of 127
// can exceed the finite range. Measure the gap to the largest float32 in its significand units.
fn getRoundedMidpointComponent(first: f32, second: f32) -> f32 {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let largerBits = max(firstBits, secondBits);
  let largerExponent = (largerBits >> 23u) & 0xffu;
  if (largerExponent == 254u && (firstBits ^ secondBits) >> 31u == 0u) {
    let smallerBits = min(firstBits, secondBits);
    let smallerMagnitude = smallerBits & 0x7fffffffu;
    let exponentDifference = largerExponent - (smallerMagnitude >> 23u);
    let gap = 0x7fffffu - (largerBits & 0x7fffffu);
    let smallerSignificand = (smallerMagnitude & 0x7fffffu) | 0x800000u;
    // A positive excess can overflow even when a device rounds some such sums to the largest
    // finite value. Subtract one before shifting to test for a strictly positive excess.
    if ((gap == 0u && smallerMagnitude != 0u) ||
        (exponentDifference < 24u && ((smallerSignificand - 1u) >> exponentDifference) >= gap)) {
      // Halve the larger normal operand in its encoding to prevent reassociation into an
      // overflowing add. The addition then computes the same result as adding the two halves.
      return bitcast<f32>(largerBits - 0x00800000u) + bitcast<f32>(smallerBits) * 0.5;
    }
  }
  return (first + second) * 0.5;
}

fn getMidpointRoundingSign(middle: f32, first: f32, second: f32) -> i32 {
  // Scale small operands exactly to keep the shared addition-error helper in its normal range.
  // A term more than 25 exponents below the other is handled by exactCompareToMidpoint.
  if (max(abs(first), abs(second)) <= 1.0) {
    return exactCompareToMidpoint(middle * 16777216.0, first * 16777216.0, second * 16777216.0);
  }
  return exactCompareToMidpoint(middle, first, second);
}

// Ray parity at the diagonal midpoint, with the same Simulation-of-Simplicity ties for both
// paths. A representable midpoint keeps the existing orientation predicate. With a rounded
// midpoint, only vertices at the rounded height need the exact height comparison.
fn middleInside(a: u32, b: u32, useExactMidpoint: bool, sawRoundedMidpoint: ptr<function, bool>) -> bool {
  let first = pointOf(a);
  let second = pointOf(b);
  let middle = vec2f(
    getRoundedMidpointComponent(first.x, second.x),
    getRoundedMidpointComponent(first.y, second.y));
  let roundedHeightOrder = getMidpointRoundingSign(middle.y, first.y, second.y);
  let rounded = roundedHeightOrder != 0 ||
    getMidpointRoundingSign(middle.x, first.x, second.x) != 0;
  if (rounded) { *sawRoundedMidpoint = true; }
  let heightOrder = select(0i, roundedHeightOrder, useExactMidpoint);
  var p = a;
  var inside = false;
  loop {
    spend(1u);
    if (failed) { return false; }
    let following = nextOf(p);
    let edgeStart = pointOf(p);
    let edgeEnd = pointOf(following);
    let startAbove = edgeStart.y > middle.y || (edgeStart.y == middle.y && heightOrder >= 0);
    let endAbove = edgeEnd.y > middle.y || (edgeEnd.y == middle.y && heightOrder >= 0);
    if (startAbove != endAbove) {
      var orientation = 0i;
      if (useExactMidpoint && rounded) {
        orientation = getMidpointOrientation(edgeStart, edgeEnd, first, second);
      } else {
        orientation = orientOf(edgeStart, edgeEnd, middle);
      }
      let side = sosPointSide(orientation, edgeStart, edgeEnd);
      let isUpward = edgeEnd.y > edgeStart.y;
      if ((isUpward && side > 0) || (!isUpward && side < 0)) {
        inside = !inside;
      }
    }
    p = following;
    if (p == a) { break; }
  }
  return inside;
}

fn intersectsPolygon(a: u32, b: u32) -> bool {
  let pa = pointOf(a);
  let pb = pointOf(b);
  let low = min(pa, pb);
  let high = max(pa, pb);
  let indexA = vertexOf(a);
  let indexB = vertexOf(b);
  var p = a;
  loop {
    spend(1u);
    if (failed) { return true; }
    let following = nextOf(p);
    let edgeStart = pointOf(p);
    let edgeEnd = pointOf(following);
    let outside = (edgeStart.x > high.x && edgeEnd.x > high.x) || (edgeStart.x < low.x && edgeEnd.x < low.x) ||
      (edgeStart.y > high.y && edgeEnd.y > high.y) || (edgeStart.y < low.y && edgeEnd.y < low.y);
    if (!outside) {
      let indexFrom = vertexOf(p);
      let indexTo = vertexOf(following);
      if (indexFrom != indexA && indexTo != indexA && indexFrom != indexB && indexTo != indexB &&
          segmentsIntersect(edgeStart, edgeEnd, pa, pb, true)) {
        return true;
      }
    }
    p = following;
    if (p == a) { break; }
  }
  return false;
}

fn isValidDiagonal(a: u32, b: u32, useExactMidpoint: bool, sawRoundedMidpoint: ptr<function, bool>) -> bool {
  let pa = pointOf(a);
  let pb = pointOf(b);
  let zeroLength = samePoint(pa, pb) &&
    areaSign(pointOf(prevOf(a)), pa, pointOf(nextOf(a))) > 0 &&
    areaSign(pointOf(prevOf(b)), pb, pointOf(nextOf(b))) > 0;
  if (vertexOf(nextOf(a)) == vertexOf(b)) { return false; }
  // Two nodes at one point (rings that touch at a vertex, or a bridge at a shared vertex) can
  // only be split in Earcut's special case, where both sectors are reflex and the split pairs
  // the edges at the point the other way. Between two convex sectors the split would turn one
  // loop inside out. Earcut leaves that case to its float midpoint test at the shared point;
  // the exact midpoint parity below perturbs the point to one side and can say inside.
  if (samePoint(pa, pb) && !zeroLength) { return false; }
  if (!(zeroLength || (locallyInside(a, b) && locallyInside(b, a) &&
      (areaSign(pointOf(prevOf(a)), pa, pointOf(prevOf(b))) != 0 ||
       areaSign(pa, pointOf(prevOf(b)), pb) != 0)))) {
    return false;
  }
  if (intersectsPolygon(a, b)) { return false; }
  return zeroLength || middleInside(a, b, useExactMidpoint, sawRoundedMidpoint);
}

// Splits (a, b) in two rings (or merges a hole ring into the shell); returns b's duplicate.
fn splitPolygon(a: u32, b: u32) -> u32 {
  let a2 = createNode(vertexOf(a));
  let b2 = createNode(vertexOf(b));
  let an = nextOf(a);
  let bp = prevOf(b);
  setNext(a, b);
  setPrev(b, a);
  setNext(a2, an);
  setPrev(an, a2);
  setNext(b2, a2);
  setPrev(a2, b2);
  setNext(bp, b2);
  setPrev(b2, bp);
  return b2;
}

fn emitTriangle(first: u32, second: u32, third: u32) {
  if (trianglesWritten >= triangleSlots) {
    failed = true;
    return;
  }
  let slot = triangleBase + 3u * trianglesWritten;
  indices[indicesOffset + slot] = first;
  indices[indicesOffset + slot + 1u] = second;
  indices[indicesOffset + slot + 2u] = third;
  trianglesWritten += 1u;
}

// Whether Earcut's cureLocalIntersections would act: two edges of the ring, one node apart, cross
// properly. Earcut writes the triangle (a, p, b) across the crossing and drops the two nodes
// between. That triangle and the piece dropped do not add up to the ring they replace, so a
// triangulation that contains one is never a tiling: the caller fails the polygon instead. On a
// valid polygon the working ring only crosses itself after an ear that was no ear, and every
// wrong triangulation found for valid polygons with touching rings (frc-geometry-01) had passed
// through this step.
fn hasLocalIntersection(start: u32) -> bool {
  var p = start;
  loop {
    spend(1u);
    if (failed) { break; }
    let a = prevOf(p);
    let following = nextOf(p);
    let b = nextOf(following);
    if (segmentsIntersect(pointOf(a), pointOf(p), pointOf(following), pointOf(b), false) &&
        locallyInside(a, b) && locallyInside(b, a)) {
      return true;
    }
    p = nextOf(p);
    if (p == start) { break; }
  }
  return false;
}

// Preserve the established split order. If the search exhausts the ring after testing a
// rounded midpoint, try exact midpoint parity before returning (NONE, NONE).
// A rescue frees shared monotone capacity, so another polygon in the batch may take a different valid route.
fn findSplit(start: u32) -> vec2<u32> {
  var useExactMidpoint = false;
  var sawRoundedMidpoint = false;
  loop {
    var a = start;
    loop {
      var b = nextOf(nextOf(a));
      while (b != prevOf(a)) {
        spend(1u);
        if (failed) { return vec2<u32>(NONE, NONE); }
        if (vertexOf(a) != vertexOf(b) && isValidDiagonal(a, b, useExactMidpoint, &sawRoundedMidpoint)) {
          return vec2<u32>(a, b);
        }
        b = nextOf(b);
      }
      a = nextOf(a);
      if (a == start) { break; }
    }
    if (useExactMidpoint || !sawRoundedMidpoint) { break; }
    useExactMidpoint = true;
  }
  return vec2<u32>(NONE, NONE);
}

fn pushRing(depth: u32, head: u32) {
  if (nodeBase + depth >= nodeLimit) {
    failed = true;
    return;
  }
  scratch[scratchOffset + 4u * (nodeBase + depth) + 3u] = head;
}
fn popRing(depth: u32) -> u32 {
  return scratch[scratchOffset + 4u * (nodeBase + depth) + 3u];
}

// Earcut's earcutLinked, with the recursion of splitEarcut replaced by a stack of ring heads.
fn clipEars(first: u32) {
  var ear = first;
  var depth = 0u;
  loop {
    if (hashed) { indexCurves(ear); }
    var stop = ear;
    var cured = false;
    loop {
      if (failed) { break; }
      spend(1u);
      let before = prevOf(ear);
      let after = nextOf(ear);
      if (before == after) { break; }
      var earFound = false;
      if (areaSign(pointOf(before), pointOf(ear), pointOf(after)) < 0) {
        earFound = isEarTest(ear);
      }
      if (earFound) {
        emitTriangle(vertexOf(before), vertexOf(ear), vertexOf(after));
        removeNode(ear);
        ear = after;
        stop = after;
        continue;
      }
      ear = after;
      if (ear == stop) {
        filteredOut = false;
        ear = filterPoints(ear, ear);
        if (filteredOut) {
          stop = ear;
          continue;
        }
        if (!cured) {
          // Where Earcut would cure a local intersection the polygon fails (hasLocalIntersection).
          // Otherwise the ring is scanned once more, as Earcut does after its cure pass.
          if (hasLocalIntersection(ear)) { failed = true; }
          stop = ear;
          cured = true;
          continue;
        }
        let diagonal = findSplit(ear);
        if (diagonal.x == NONE) {
          incomplete = true;
          break;
        }
        let other = splitPolygon(diagonal.x, diagonal.y);
        let keptHead = filterPoints(diagonal.x, nextOf(diagonal.x));
        let otherHead = filterPoints(other, nextOf(other));
        pushRing(depth, otherHead);
        depth += 1u;
        ear = keptHead;
        stop = keptHead;
        cured = false;
      }
    }
    if (failed || incomplete || depth == 0u) { break; }
    depth -= 1u;
    ear = popRing(depth);
  }
}

// The first node after 'node' that is not at the point of 'node': a ring can repeat a vertex.
fn nextDistinctOf(node: u32) -> u32 {
  var following = nextOf(node);
  while (following != node && equalNodes(following, node)) {
    spend(1u);
    if (failed) { break; }
    following = nextOf(following);
  }
  return following;
}

fn isLeftOf(first: u32, second: u32) -> bool {
  let a = pointOf(first);
  let b = pointOf(second);
  if (a.x != b.x) { return a.x < b.x; }
  if (a.y != b.y) { return a.y < b.y; }
  // Two holes that meet at their leftmost vertex: Earcut's order by the slope of the edge that
  // leaves it. Both edges point into x >= a.x (straight up at most), so the smaller slope is the
  // clockwise one, and the exact orientation decides it where two f32 quotients can tie. The
  // edge that leaves the vertex is the one to the next different point: with the leftmost vertex
  // repeated, the next node is at the same point and the orientation would be zero both ways.
  return orientOf(a, pointOf(nextDistinctOf(first)), pointOf(nextDistinctOf(second))) > 0;
}

fn sectorContainsSector(m: u32, p: u32) -> bool {
  let pm = pointOf(m);
  return areaSign(pointOf(prevOf(m)), pm, pointOf(prevOf(p))) < 0 &&
    areaSign(pointOf(nextOf(p)), pm, pointOf(nextOf(m))) < 0;
}

// Whether edge start -> end meets the row y = rowY strictly right of where bestStart -> bestEnd
// meets it. Both edges run downward across the row. Two edges of a simple polygon do not cross,
// so one of them lies on one closed side of the other's line, and the exact orientation of its
// ends gives the order of the two crossings; a positive orientation against a downward edge is
// the +x side. An end that lies on the other line at the row itself is the same crossing.
// Edges that do cross (the input is not a simple polygon) take crossingIsRight, the f32 order.
fn crossesRowRightOf(
  start: vec2f, end: vec2f, bestStart: vec2f, bestEnd: vec2f, rowY: f32, crossingIsRight: bool
) -> bool {
  let sideStart = orientOf(bestStart, bestEnd, start);
  let sideEnd = orientOf(bestStart, bestEnd, end);
  if (sideStart >= 0 && sideEnd >= 0) {
    return (sideStart > 0 && sideEnd > 0) || (sideStart > 0 && end.y != rowY) ||
      (sideEnd > 0 && start.y != rowY);
  }
  if (sideStart <= 0 && sideEnd <= 0) { return false; }
  let bestSideStart = orientOf(start, end, bestStart);
  let bestSideEnd = orientOf(start, end, bestEnd);
  if (bestSideStart <= 0 && bestSideEnd <= 0) {
    return (bestSideStart < 0 && bestSideEnd < 0) || (bestSideStart < 0 && bestEnd.y != rowY) ||
      (bestSideEnd < 0 && bestStart.y != rowY);
  }
  if (bestSideStart >= 0 && bestSideEnd >= 0) { return false; }
  return crossingIsRight;
}

// The end of the edge from 'node' that lies on the row y = rowY, or NONE when the row meets the
// edge between its ends. For an edge that is not horizontal.
fn hitEndOnRow(node: u32, rowY: f32) -> u32 {
  if (pointOf(node).y == rowY) { return node; }
  if (pointOf(nextOf(node)).y == rowY) { return nextOf(node); }
  return NONE;
}

// David Eberly's bridge between a hole's leftmost vertex and the outer ring, or NONE. Every
// decision is an exact orientation or a coordinate comparison, so the bridge does not depend on
// f32 rounding of the ray crossing or of the tangents:
// - a hole vertex that lies inside an edge of the outer ring (any direction, horizontal too)
//   becomes a vertex of that edge: a node with the hole vertex's row is inserted between the
//   edge's ends and returned, so the bridge has zero length, like the bridge to a coincident
//   vertex. The edge is the same set of points with or without the node. Earcut bridges such a
//   vertex to an end of the edge, along the edge, which is right only when the collinear filter
//   that follows removes the right node (frc-geometry-01),
// - an edge is hit by the ray toward -x when the hole vertex is on its +x side,
// - of two hit edges the nearer is found by crossesRowRightOf; of two that meet the row at one
//   point, an edge that ends there at a node whose sector does not hold the hole gives way to
//   one that passes through the point or whose node there holds the hole. Two nodes can share
//   the point (an earlier bridge ends at that vertex), and a node can lie inside an edge (the
//   collinear filter removed the other node of an earlier bridge); the walk order chose between
//   them before, and a hole joined to the wrong sector cannot be clipped (frc-geometry-04),
// - a vertex is inside the triangle (hole vertex, crossing, first candidate) by its side of the
//   ray's row, of the hit edge's line (the crossing lies on it) and of the line to the candidate,
// - of two candidates the one with the smaller angle to the ray is on the ray's side of the line
//   from the hole vertex to the other; collinear candidates keep the nearer one, as Earcut does.
// The f32 crossing x is kept only as the order of two hit edges that cross each other.
// As in Earcut, the chosen bridge is not checked afterwards: eliminateHoles splits on it
// directly, and isValidDiagonal guards only the later splits of findSplit.
fn findHoleBridge(hole: u32, outerNode: u32) -> u32 {
  let hp = pointOf(hole);
  var p = outerNode;
  var qx = -3.0e38;
  var m = NONE;
  var hitNode = NONE;
  var hitStart = hp;
  var hitEnd = hp;
  if (equalNodes(hole, p)) { return p; }
  loop {
    spend(1u);
    if (failed) { return NONE; }
    let following = nextOf(p);
    let edgeStart = pointOf(p);
    let edgeEnd = pointOf(following);
    if (equalNodes(hole, following)) { return following; }
    // Inside this edge (its ends were compared above): the box test, then the exact line test.
    if (onSegment(edgeStart, hp, edgeEnd) && orientOf(edgeStart, edgeEnd, hp) == 0) {
      return insertNode(vertexOf(hole), p);
    }
    if (hp.y <= edgeStart.y && hp.y >= edgeEnd.y && edgeEnd.y != edgeStart.y) {
      let side = orientOf(edgeStart, edgeEnd, hp);
      if (side > 0) {
        let x = edgeStart.x + (hp.y - edgeStart.y) * (edgeEnd.x - edgeStart.x) / (edgeEnd.y - edgeStart.y);
        var isNearer = m == NONE;
        if (!isNearer) {
          isNearer = crossesRowRightOf(edgeStart, edgeEnd, hitStart, hitEnd, hp.y, x > qx);
        }
        if (!isNearer) {
          // The same crossing as the hit edge so far, which reaches the row at one of its ends,
          // and the sector of that node does not hold the hole (a sliver between a bridge and an
          // edge, say): this edge is the one the hole faces when the row meets it between its
          // ends, or at a node whose sector holds the hole.
          let hitRowEnd = hitEndOnRow(hitNode, hp.y);
          if (hitRowEnd != NONE) {
            if (!locallyInside(hitRowEnd, hole) && orientOf(edgeStart, edgeEnd, pointOf(hitRowEnd)) == 0) {
              let rowEnd = hitEndOnRow(p, hp.y);
              isNearer = rowEnd == NONE;
              if (!isNearer) { isNearer = locallyInside(rowEnd, hole); }
            }
          }
        }
        if (isNearer) {
          qx = x;
          hitStart = edgeStart;
          hitEnd = edgeEnd;
          hitNode = p;
          m = select(following, p, edgeStart.x < edgeEnd.x);
        }
      }
    }
    p = following;
    if (p == outerNode) { break; }
  }
  if (m == NONE) { return NONE; }
  let pm = pointOf(m);
  let stop = m;
  let isAbove = hp.y < pm.y;
  // Whether m is a candidate that passed the visibility test (Earcut's tanMin < Infinity).
  var hasCandidate = false;
  p = m;
  loop {
    spend(1u);
    if (failed) { return NONE; }
    let pp = pointOf(p);
    if (hp.x >= pp.x && pp.x >= pm.x && hp.x != pp.x) {
      let onTriangleSideOfRay = select(pp.y <= hp.y, pp.y >= hp.y, isAbove);
      let sideOfCandidateLine = select(orientOf(pm, hp, pp), orientOf(hp, pm, pp), isAbove);
      if (onTriangleSideOfRay && sideOfCandidateLine >= 0 && orientOf(hitStart, hitEnd, pp) >= 0) {
        if (locallyInside(p, hole)) {
          var isBetter = !hasCandidate;
          if (hasCandidate) {
            let best = pointOf(m);
            // Positive when p makes the smaller angle with the ray than the current best.
            let turn = select(orientOf(hp, pp, best), orientOf(hp, best, pp), isAbove);
            isBetter = turn > 0 ||
              (turn == 0 && (pp.x > best.x || (pp.x == best.x && sectorContainsSector(m, p))));
          }
          if (isBetter) {
            m = p;
            hasCandidate = true;
          }
        }
      }
    }
    p = nextOf(p);
    if (p == stop) { break; }
  }
  return m;
}

fn getLeftmost(start: u32) -> u32 {
  var leftmost = start;
  var p = start;
  loop {
    spend(1u);
    if (failed) { return leftmost; }
    let a = pointOf(p);
    let b = pointOf(leftmost);
    if (a.x < b.x || (a.x == b.x && a.y < b.y)) { leftmost = p; }
    p = nextOf(p);
    if (p == start) { break; }
  }
  return leftmost;
}

// Links every hole ring (rings ringFirst + 1 ..< ringLast) into the outer ring.
fn eliminateHoles(ringFirst: u32, ringLast: u32, outerIn: u32) -> u32 {
  var outerNode = outerIn;
  var queued = 0u;
  for (var ring = ringFirst + 1u; ring < ringLast; ring++) {
    let start = ringOffsets[ringOffsetsOffset + ring];
    let end = min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT);
    if (ringOffsets[ringOffsetsOffset + ${options.ringCount + 1}u + ring] == 0u) { continue; }
    let list = linkedList(start, end - start, false);
    if (list == NONE || failed) { continue; }
    scratch[scratchOffset + 4u * (nodeBase + queued) + 3u] = getLeftmost(list);
    queued += 1u;
  }
  for (var round = 0u; round < queued; round++) {
    // Selection sort by Earcut's compareXYSlope: leftmost, then lowest, then smallest slope.
    var best = NONE;
    var bestSlot = 0u;
    for (var slot = 0u; slot < queued; slot++) {
      spend(1u);
      let candidate = scratch[scratchOffset + 4u * (nodeBase + slot) + 3u];
      if (candidate == NONE) { continue; }
      if (best == NONE || isLeftOf(candidate, best)) {
        best = candidate;
        bestSlot = slot;
      }
    }
    if (best == NONE || failed) { break; }
    scratch[scratchOffset + 4u * (nodeBase + bestSlot) + 3u] = NONE;
    let bridge = findHoleBridge(best, outerNode);
    // Earcut drops a hole it cannot bridge and triangulates the rest, which covers the hole.
    if (bridge == NONE) {
      failed = true;
      break;
    }
    let bridgeReverse = splitPolygon(bridge, best);
    filterPoints(bridgeReverse, nextOf(bridgeReverse));
    outerNode = filterPoints(bridge, nextOf(bridge));
  }
  return filterPoints(outerNode, outerNode);
}

// Scratch nodes before polygon 'polygon': getPolygonTriangulationNodeCount of the layout prefix.
fn baseNodeOf(polygon: u32) -> i32 {
  let ringPrefix = i32(polygonOffsets[polygonOffsetsOffset + polygon]);
  let vertexPrefix = i32(ringOffsets[ringOffsetsOffset + u32(ringPrefix)]);
  let holePrefix = ringPrefix - i32(polygon);
  return 2 * (vertexPrefix + 2 * holePrefix) + 8 * i32(polygon) + holePrefix;
}
fn baseSlotOf(polygon: u32) -> i32 {
  return 3 * i32(polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT + 1u + polygon]);
}

fn triangulatePolygon(polygon: u32) {
  ${options.routingPass === 'first' ? 'routing[routingOffset + polygon] = sizeRouteOf(polygon);\n  if (routing[routingOffset + polygon] == 1u) { return; }' : ''}
  ${options.routingPass === 'fallback' ? 'if (routing[routingOffset + polygon] != 4u) { return; }' : ''}
  failed = false;
  incomplete = false;
  filteredOut = false;
  workDone = 0u;
  trianglesWritten = 0u;
  let slotStart = baseSlotOf(polygon);
  let slotEnd = min(baseSlotOf(polygon + 1u), i32(INDEX_LENGTH));
  let slotCount = max(slotEnd - slotStart, 0);
  triangleBase = u32(max(slotStart, 0));
  triangleSlots = u32(slotCount) / 3u;
  let nodeStart = baseNodeOf(polygon);
  let nodeEnd = min(baseNodeOf(polygon + 1u), i32(SCRATCH_NODE_COUNT));
  nodeBase = u32(max(nodeStart, 0));
  nodeCursor = nodeBase;
  nodeLimit = u32(max(nodeEnd, nodeStart));
  let ringFirst = polygonOffsets[polygonOffsetsOffset + polygon];
  let ringLast = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
  let shellStart = ringOffsets[ringOffsetsOffset + ringFirst];
  var shellEnd = shellStart;
  if (ringLast > ringFirst) {
    shellEnd = min(ringOffsets[ringOffsetsOffset + ringFirst + 1u], VERTEX_COUNT);
  }
  let padVertex = shellStart;
  let liveVertices = polygonOffsets[polygonOffsetsOffset + 2u * (POLYGON_COUNT + 1u) + polygon];
  let liveRings = polygonOffsets[polygonOffsetsOffset + 3u * POLYGON_COUNT + 2u + polygon];
  hashed = USE_Z_HASH && liveVertices > Z_HASH_MINIMUM_VERTICES;
  if (liveRings == 0u) {
    valid[validOffset + polygon] = 1u;
    ${options.writeTriangleCount ? 'triangleCount[triangleCountOffset + polygon] = 0u;' : ''}
    return;
  }
  if (baseSlotOf(polygon + 1u) > i32(INDEX_LENGTH) || triangleSlots == 0u ||
      nodeLimit < nodeBase + ringLast - ringFirst) {
    failed = true;
  } else {
    var outerNode = linkedList(shellStart, shellEnd - shellStart, true);
    if (outerNode == NONE || nextOf(outerNode) == prevOf(outerNode)) {
      failed = true;
    } else {
      if (hashed) {
        var low = vertexAt(shellStart);
        var high = low;
        for (var row = shellStart + 1u; row < shellEnd; row++) {
          low = min(low, vertexAt(row));
          high = max(high, vertexAt(row));
        }
        let extent = max(high.x - low.x, high.y - low.y);
        hashMinimum = low;
        hashScale = select(0.0, 32767.0 / extent, extent > 0.0);
      }
      if (liveRings > 1u) { outerNode = eliminateHoles(ringFirst, ringLast, outerNode); }
      clipEars(outerNode);
    }
  }
  let ok = !failed && !incomplete;
  ${options.routingPass === 'first' ? 'if (!ok && ringLast > ringFirst && shellEnd >= shellStart + 3u) { routing[routingOffset + polygon] = 2u; }' : ''}
  let written = select(0u, trianglesWritten, ok);
  // Failed polygons overwrite everything with degenerate triangles; partial output is unusable.
  for (var slot = written; slot < triangleSlots; slot++) {
    let base = indicesOffset + triangleBase + 3u * slot;
    indices[base] = padVertex;
    indices[base + 1u] = padVertex;
    indices[base + 2u] = padVertex;
  }
  valid[validOffset + polygon] = select(0u, 1u, ok);
  ${options.writeTriangleCount ? 'triangleCount[triangleCountOffset + polygon] = written;' : ''}
}
`;
}
