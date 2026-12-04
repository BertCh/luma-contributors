// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../../../analysis-core/kernels/exact-orientation-wgsl';
import {getWGSLFloatLiteral} from '../../../../analysis-core/kernels/wgsl-kernel-nodes';
import {STREET_PARCEL_COORDINATE_WGSL, STREET_PARCEL_NONE_WGSL} from '../street-parcel-kernels';
import {
  STREET_PARCEL_SUBDIVISION_CODES,
  STREET_PARCEL_SUBDIVISION_EDGE_AREA_FRACTION,
  STREET_PARCEL_SUBDIVISION_LINE_RESIDUAL_FACTOR
} from './street-parcel-subdivision-parameters';

/** One transient plan holds code, shell start/length, then two four-word hits. */
export const SUBDIVISION_PLAN_WORDS = 11;
export const SUBDIVISION_CODE_WGSL = Object.entries(STREET_PARCEL_SUBDIVISION_CODES)
  .map(([name, value]) => `const code${name[0].toUpperCase()}${name.slice(1)}: u32 = ${value}u;`)
  .join('\n');

const SUBDIVISION_CHAIN_WGSL = /* wgsl */ `
const PLAN_WORDS: u32 = ${SUBDIVISION_PLAN_WORDS}u;

struct CutHit {
  vertex: u32,
  interior: u32,
  position: vec2f,
}

fn chainSteps(start: u32, stop: u32, shellLength: u32) -> u32 {
  return (stop + shellLength - start) % shellLength;
}

fn childLength(first: CutHit, last: CutHit, shellLength: u32) -> u32 {
  return 1u + chainSteps(first.vertex, last.vertex, shellLength) + last.interior;
}
`;

export const SUBDIVISION_READ_PLAN_WGSL =
  SUBDIVISION_CHAIN_WGSL +
  /* wgsl */ `
fn readHit(address: u32) -> CutHit {
  return CutHit(plan[address], plan[address + 1u], vec2f(
    bitcast<f32>(plan[address + 2u]), bitcast<f32>(plan[address + 3u])));
}
`;

const SUBDIVISION_READ_POSITION_WGSL = /* wgsl */ `
fn blockPosition(row: u32) -> vec2f {
  let address = positionsOffset + 2u * row;
  return vec2f(positions[address], positions[address + 1u]);
}
`;

export const SUBDIVISION_CLASSIFY_WGSL =
  SUBDIVISION_CODE_WGSL +
  SUBDIVISION_CHAIN_WGSL +
  SUBDIVISION_READ_POSITION_WGSL +
  STREET_PARCEL_COORDINATE_WGSL +
  EXACT_ORIENTATION_WGSL +
  EXACT_ORIENTATION_MAGNITUDE_WGSL +
  /* wgsl */ `
const EDGE_AREA_FRACTION: f32 = ${getWGSLFloatLiteral(STREET_PARCEL_SUBDIVISION_EDGE_AREA_FRACTION)};
const LINE_RESIDUAL_FACTOR: f32 = ${getWGSLFloatLiteral(STREET_PARCEL_SUBDIVISION_LINE_RESIDUAL_FACTOR)};

struct CutPlan {
  code: u32,
  shellStart: u32,
  shellLength: u32,
  leftHit: CutHit,
  rightHit: CutHit,
}

fn onlyCode(code: u32) -> CutPlan {
  let empty = CutHit(0u, 0u, vec2f(0.0));
  return CutPlan(code, 0u, 0u, empty, empty);
}

fn writeHit(address: u32, hit: CutHit) {
  plan[address] = hit.vertex;
  plan[address + 1u] = hit.interior;
  plan[address + 2u] = bitcast<u32>(hit.position.x);
  plan[address + 3u] = bitcast<u32>(hit.position.y);
}

struct RoundedCrossing {
  position: vec2f,
  usable: bool,
}

fn roundedCrossing(edgeStart: vec2f, edgeEnd: vec2f, lineFirst: vec2f, lineSecond: vec2f) -> RoundedCrossing {
  // Sort both traversals of the same street edge identically, including when distances tie.
  let reversed = edgeStart.x > edgeEnd.x || (edgeStart.x == edgeEnd.x && edgeStart.y > edgeEnd.y);
  let first = select(edgeStart, edgeEnd, reversed);
  let second = select(edgeEnd, edgeStart, reversed);
  let firstMagnitude = abs(orientExactDeterminant(lineFirst, lineSecond, first));
  let secondMagnitude = abs(orientExactDeterminant(lineFirst, lineSecond, second));
  let magnitudeSum = firstMagnitude + secondMagnitude;
  if (!isFiniteBits(magnitudeSum) || !(min(firstMagnitude, secondMagnitude) > 0.0)) {
    return RoundedCrossing(first, false);
  }

  let useSecond = secondMagnitude < firstMagnitude;
  let nearer = select(first, second, useSecond);
  let farther = select(second, first, useSecond);
  // Signed determinants vary affinely along the edge. Start at the nearer endpoint.
  var point = nearer + (min(firstMagnitude, secondMagnitude) / magnitudeSum) * (farther - nearer);
  if (lineFirst.x == lineSecond.x) { point.x = lineFirst.x; }
  if (lineFirst.y == lineSecond.y) { point.y = lineFirst.y; }
  let inBounds = all(point >= min(first, second)) && all(point <= max(first, second));
  return RoundedCrossing(point, inBounds && any(point != first) && any(point != second));
}

fn isSmallDeterminant(value: f32, limit: f32) -> bool {
  // The shared predicate truncates to float32 magnitude. A strict comparison to a
  // representable limit leaves room for the discarded bits. Exact zero always passes.
  return isFiniteBits(value) && (value == 0.0 || abs(value) < limit);
}

fn maxComponentMagnitude(delta: vec2f) -> f32 {
  return max(abs(delta.x), abs(delta.y));
}

fn hitFitsBounds(
  shellStart: u32, shellLength: u32, hit: CutHit, lineFirst: vec2f, lineSecond: vec2f, edgeAreaLimit: f32
) -> bool {
  if (hit.interior == 0u) { return true; }
  let edgeStart = blockPosition(shellStart + hit.vertex);
  let edgeEnd = blockPosition(shellStart + (hit.vertex + 1u) % shellLength);
  // Replacing edgeStart -> edgeEnd with two segments changes signed area by half this determinant.
  if (!isSmallDeterminant(orientExactDeterminant(edgeStart, edgeEnd, hit.position), edgeAreaLimit)) {
    return false;
  }
  if (lineFirst.x == lineSecond.x || lineFirst.y == lineSecond.y) { return true; }
  let lineSpan = maxComponentMagnitude(lineSecond - lineFirst);
  let edgeSpan = maxComponentMagnitude(edgeEnd - edgeStart);
  let residualLimit = (lineSpan * LINE_RESIDUAL_FACTOR) * edgeSpan;
  return isSmallDeterminant(orientExactDeterminant(lineFirst, lineSecond, hit.position), residualLimit);
}

fn separatesChain(shellStart: u32, shellLength: u32, first: CutHit, last: CutHit) -> bool {
  // Exclude the original cut vertices. All other vertices must stay on the interior side
  // of the shared closing edge after intersection rounding.
  let stop = chainSteps(first.vertex, last.vertex, shellLength) + last.interior;
  for (var step = 1u; step < stop; step++) {
    let point = blockPosition(shellStart + (first.vertex + step) % shellLength);
    if (orientSign(last.position, first.position, point) != 1) { return false; }
  }
  return true;
}

fn planBlock(parent: u32, lineFirst: vec2f, lineSecond: vec2f) -> CutPlan {
  let shellRing = polygonOffsets[polygonOffsetsOffset + parent];
  let ringEnd = polygonOffsets[polygonOffsetsOffset + parent + 1u];
  if (ringEnd <= shellRing || ringEnd > INPUT_RING_CAPACITY ||
      (parent == 0u && shellRing != 0u)) {
    return onlyCode(codeInvalid);
  }
  if (ringEnd - shellRing > 1u) { return onlyCode(codeUnsupportedHole); }
  let shellStart = ringOffsets[ringOffsetsOffset + shellRing];
  let shellEnd = ringOffsets[ringOffsetsOffset + ringEnd];
  if (shellEnd <= shellStart || shellEnd > INPUT_POSITION_CAPACITY ||
      shellEnd - shellStart < 3u || (parent == 0u && shellStart != 0u)) {
    return onlyCode(codeInvalid);
  }
  let shellLength = shellEnd - shellStart;
  let first = blockPosition(shellStart);
  var previous = blockPosition(shellEnd - 1u);
  var current = first;
  if (!supportedPoint(first) || !supportedPoint(previous)) { return onlyCode(codeInvalid); }
  let firstSide = orientSign(lineFirst, lineSecond, first);
  var currentSide = firstSide;
  var positive = false;
  var negative = false;
  var touches = false;
  var lineEdge = false;
  var hasPositiveTurn = false;
  var hasNegativeTurn = false;
  var largestTurnEstimate = -1.0;
  var areaFirst = first;
  var areaSecond = first;
  var areaThird = first;
  var unusableHit = false;
  var leftCount = 0u;
  var rightCount = 0u;
  var leftHit = CutHit(0u, 0u, vec2f(0.0));
  var rightHit = leftHit;
  // One stored shell is a bounded neighbourhood. Its previous/current/next cursor wraps once.
  for (var vertex = 0u; vertex < shellLength; vertex++) {
    var next = first;
    var nextSide = firstSide;
    if (vertex + 1u < shellLength) {
      next = blockPosition(shellStart + vertex + 1u);
      if (!supportedPoint(next)) { return onlyCode(codeInvalid); }
      nextSide = orientSign(lineFirst, lineSecond, next);
    }
    if (all(current == next)) { return onlyCode(codeInvalid); }
    let turn = orientSign(previous, current, next);
    if (turn == 2 || currentSide == 2 || nextSide == 2) { return onlyCode(codeUnresolved); }
    hasPositiveTurn = hasPositiveTurn || turn > 0;
    hasNegativeTurn = hasNegativeTurn || turn < 0;
    if (turn > 0) {
      // A larger witness permits more of the area budget. The approximate estimate only
      // selects a triangle, whose true area is bounded above by the convex shell's area.
      let incoming = current - previous;
      let outgoing = next - current;
      let areaEstimate = abs(incoming.x * outgoing.y - incoming.y * outgoing.x);
      if (areaEstimate > largestTurnEstimate) {
        largestTurnEstimate = areaEstimate;
        areaFirst = previous;
        areaSecond = current;
        areaThird = next;
      }
    }
    positive = positive || currentSide > 0;
    negative = negative || currentSide < 0;
    touches = touches || currentSide == 0;
    lineEdge = lineEdge || (currentSide == 0 && nextSide == 0);

    if (nextSide != 0 && currentSide != nextSide) {
      var hit = CutHit(vertex, 0u, current);
      if (currentSide != 0) {
        let crossing = roundedCrossing(current, next, lineFirst, lineSecond);
        unusableHit = unusableHit || !crossing.usable;
        hit = CutHit(vertex, 1u, crossing.position);
      }
      if (nextSide > 0) {
        leftHit = hit;
        leftCount += 1u;
      } else {
        rightHit = hit;
        rightCount += 1u;
      }
    }
    previous = current;
    current = next;
    currentSide = nextSide;
  }

  if (!hasPositiveTurn || hasNegativeTurn) { return onlyCode(codeUnsupportedShell); }
  if (!positive || !negative) { return onlyCode(select(codeDisjoint, codeTangent, touches)); }
  if (unusableHit || lineEdge || leftCount != 1u || rightCount != 1u ||
      leftHit.vertex == rightHit.vertex || all(leftHit.position == rightHit.position) ||
      childLength(leftHit, rightHit, shellLength) < 3u || childLength(rightHit, leftHit, shellLength) < 3u) {
    return onlyCode(codeUnresolved);
  }
  // The two edge replacements together can change the area by at most 2^-20 of the parent.
  let areaWitness = orientExactDeterminant(areaFirst, areaSecond, areaThird);
  let edgeAreaLimit = areaWitness * EDGE_AREA_FRACTION;
  if (!hitFitsBounds(shellStart, shellLength, leftHit, lineFirst, lineSecond, edgeAreaLimit) ||
      !hitFitsBounds(shellStart, shellLength, rightHit, lineFirst, lineSecond, edgeAreaLimit)) {
    return onlyCode(codeUnresolved);
  }
  if (!separatesChain(shellStart, shellLength, leftHit, rightHit) ||
      !separatesChain(shellStart, shellLength, rightHit, leftHit)) {
    return onlyCode(codeUnresolved);
  }
  return CutPlan(codeSplit, shellStart, shellLength, leftHit, rightHit);
}
`;

export const SUBDIVISION_WRITE_BOUNDARY_WGSL =
  SUBDIVISION_READ_PLAN_WGSL +
  SUBDIVISION_READ_POSITION_WGSL +
  STREET_PARCEL_NONE_WGSL +
  /* wgsl */ `
fn writeBoundary(row: u32, point: vec2f, halfEdge: u32) {
  let address = outputPositionsOffset + 2u * row;
  outputPositions[address] = point.x;
  outputPositions[address + 1u] = point.y;
  outputHalfEdges[outputHalfEdgesOffset + row] = halfEdge;
}

fn writeChild(
  destination: u32, shellStart: u32, shellLength: u32, first: CutHit, last: CutHit
) {
  writeBoundary(destination, first.position, halfEdges[halfEdgesOffset + shellStart + first.vertex]);
  let steps = chainSteps(first.vertex, last.vertex, shellLength);
  for (var step = 1u; step <= steps; step++) {
    let source = shellStart + (first.vertex + step) % shellLength;
    var halfEdge = halfEdges[halfEdgesOffset + source];
    if (step == steps && last.interior == 0u) { halfEdge = NONE; }
    writeBoundary(destination + step, blockPosition(source), halfEdge);
  }
  if (last.interior != 0u) { writeBoundary(destination + steps + 1u, last.position, NONE); }
}
`;
