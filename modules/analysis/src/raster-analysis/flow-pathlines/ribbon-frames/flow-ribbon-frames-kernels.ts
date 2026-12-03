// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  FLOW_RIBBON_EDGE_VECTOR_COUNT,
  FLOW_RIBBON_FRAME_VECTOR_COUNT,
  FLOW_RIBBON_INITIAL_NORMAL_WORD,
  FLOW_RIBBON_MINIMUM_NORMAL,
  FLOW_RIBBON_TANGENT_WORD_COUNT,
  FLOW_RIBBON_TRANSPORT_WORD_COUNT,
  FLOW_RIBBON_WIDTH_WORD,
  GPU_FLOW_RIBBON_FRAMES_MINIMUM_WIDTH,
  GPU_FLOW_RIBBON_FRAMES_REVERSAL_TOLERANCE
} from './flow-ribbon-frames-parameters';

export function getFlowRibbonLayoutWGSL(
  samplesPerTrajectory: number,
  trajectoryCount: number,
  sampleMajor: boolean
): string {
  return /* wgsl */ `
const SAMPLES_PER_TRAJECTORY: u32 = ${samplesPerTrajectory}u;

fn getRibbonInputRow(row: u32) -> u32 {
  return ${sampleMajor ? `row % SAMPLES_PER_TRAJECTORY * ${trajectoryCount}u + row / SAMPLES_PER_TRAJECTORY` : 'row'};
}
`;
}

export function getFlowRibbonPositionsWGSL(componentCount: number): string {
  return /* wgsl */ `
fn readRibbonPosition(row: u32) -> vec3<f32> {
  let word = positionsOffset + ${componentCount}u * getRibbonInputRow(row);
  return vec3<f32>(positions[word], positions[word + 1u], ${componentCount === 2 ? '0.0' : 'positions[word + 2u]'});
}
`;
}

export function getFlowRibbonMaskWGSL(hasMask: boolean): string {
  return /* wgsl */ `
fn isRibbonRequested(row: u32) -> bool {
  return ${hasMask ? 'mask[maskOffset + getRibbonInputRow(row)] != 0u' : 'true'};
}

fn isRibbonPositionUsable(row: u32, position: vec3<f32>) -> bool {
  return isRibbonRequested(row) && isFiniteRibbonVector(position);
}
`;
}

export const FLOW_RIBBON_VECTOR_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MINIMUM_RIBBON_NORMAL: f32 = ${getWGSLFloatLiteral(FLOW_RIBBON_MINIMUM_NORMAL)};
const RIBBON_HALF_FLOAT32_MAXIMUM: f32 = ${getWGSLFloatLiteral((2 - 2 ** -23) * 2 ** 126)};
const RIBBON_REVERSAL_TOLERANCE: f32 = ${getWGSLFloatLiteral(GPU_FLOW_RIBBON_FRAMES_REVERSAL_TOLERANCE)};
const RIBBON_UNREQUESTED: u32 = 0xffffffffu;

fn isFiniteRibbonVector(value: vec3<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getRibbonMaximumMagnitude(vector: vec3<f32>) -> f32 {
  let magnitude = abs(vector);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn getRibbonDirection(vector: vec3<f32>) -> vec3<f32> {
  let scale = getRibbonMaximumMagnitude(vector);
  if (!isFiniteRibbonVector(vector) || scale < MINIMUM_RIBBON_NORMAL) { return vec3<f32>(0.0); }
  // Rescale by a power of two first so division stays safe even on devices that lower it
  // to multiplication by a reciprocal and flush subnormal intermediates.
  var shifted = vector;
  var shiftedScale = scale;
  if (scale > ${getWGSLFloatLiteral(2 ** 63)}) {
    shifted *= ${getWGSLFloatLiteral(2 ** -64)};
    shiftedScale *= ${getWGSLFloatLiteral(2 ** -64)};
  } else if (scale < ${getWGSLFloatLiteral(2 ** -63)}) {
    shifted *= ${getWGSLFloatLiteral(2 ** 64)};
    shiftedScale *= ${getWGSLFloatLiteral(2 ** 64)};
  }
  return normalize(shifted / shiftedScale);
}

fn ribbonDifferenceMayOverflow(first: f32, second: f32) -> bool {
  return ((first < 0.0) != (second < 0.0)) &&
    abs(first) * 0.5 + abs(second) * 0.5 >= RIBBON_HALF_FLOAT32_MAXIMUM;
}

fn getRibbonChordScale(first: vec3<f32>, second: vec3<f32>) -> f32 {
  // Only opposite signs can overflow subtraction. If any component might, use the same
  // half scale on all three axes. Large same-sign coordinates otherwise subtract directly.
  if (ribbonDifferenceMayOverflow(first.x, second.x) ||
      ribbonDifferenceMayOverflow(first.y, second.y) || ribbonDifferenceMayOverflow(first.z, second.z)) {
    return 0.5;
  }
  return 1.0;
}
`;

export const FLOW_RIBBON_SPAN_WRITE_WGSL = /* wgsl */ `
fn writeRibbonSpan(row: u32, span: vec2<u32>) {
  let word = destinationSpansOffset + 2u * row;
  destinationSpans[word] = span.x;
  destinationSpans[word + 1u] = span.y;
}
`;

export const FLOW_RIBBON_SPAN_READ_WGSL = /* wgsl */ `
fn readRibbonSpan(row: u32) -> vec2<u32> {
  let word = sourceSpansOffset + 2u * row;
  return vec2<u32>(sourceSpans[word], sourceSpans[word + 1u]);
}
`;

export const FLOW_RIBBON_INITIAL_SPANS_BODY = /* wgsl */ `
  var span = vec2<u32>(index);
  let position = readRibbonPosition(index);
  if (isRibbonPositionUsable(index, position)) {
    let sampleIndex = index % SAMPLES_PER_TRAJECTORY;
    if (sampleIndex > 0u) {
      let previous = readRibbonPosition(index - 1u);
      if (isRibbonPositionUsable(index - 1u, previous) && all(position == previous)) {
        span.x = index - 1u;
      }
    }
    if (sampleIndex + 1u < SAMPLES_PER_TRAJECTORY) {
      let following = readRibbonPosition(index + 1u);
      if (isRibbonPositionUsable(index + 1u, following) && all(position == following)) {
        span.y = index + 1u;
      }
    }
  }
  writeRibbonSpan(index, span);
`;

export const FLOW_RIBBON_EXTEND_SPANS_BODY = /* wgsl */ `
  let span = readRibbonSpan(index);
  writeRibbonSpan(index, vec2<u32>(readRibbonSpan(span.x).x, readRibbonSpan(span.y).y));
`;

const FLOW_RIBBON_TANGENT_LAYOUT_WGSL = /* wgsl */ `
const RIBBON_TANGENT_WORDS: u32 = ${FLOW_RIBBON_TANGENT_WORD_COUNT}u;
const RIBBON_TANGENT_GROUP_WORD: u32 = 3u;
const RIBBON_TANGENT_ENDPOINT_WORD: u32 = 4u;
const RIBBON_TANGENT_AXIS_WORD: u32 = 5u;
`;

export const FLOW_RIBBON_TANGENTS_WGSL = /* wgsl */ `
${FLOW_RIBBON_TANGENT_LAYOUT_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}

struct RibbonChord {
  direction: vec3<f32>,
  defaultAxis: u32,
}

fn getRibbonMagnitudeResidual(first: f32, second: f32, difference: f32) -> f32 {
  let residual = getAdditionRoundingError(second, -first, difference);
  return select(residual, -residual, difference < 0.0);
}

fn getRibbonChord(first: vec3<f32>, second: vec3<f32>) -> RibbonChord {
  let scale = getRibbonChordScale(first, second);
  let scaledFirst = first * scale;
  let scaledSecond = second * scale;
  let difference = scaledSecond - scaledFirst;
  let magnitude = abs(difference);
  let least = min(magnitude.x, min(magnitude.y, magnitude.z));
  var axis = 0u;
  if (magnitude.x != least) { axis = select(2u, 1u, magnitude.y == least); }
  // Rounding is monotone. Recovered residuals affect order only in a rounded tie.
  if (!((axis == 0u && magnitude.y == least) || (axis < 2u && magnitude.z == least))) {
    return RibbonChord(getRibbonDirection(difference), axis);
  }
  var residual = getRibbonMagnitudeResidual(scaledFirst[axis], scaledSecond[axis], difference[axis]);
  if (axis == 0u && magnitude.y == least) {
    let candidate = getRibbonMagnitudeResidual(scaledFirst.y, scaledSecond.y, difference.y);
    if (candidate < residual) { axis = 1u; residual = candidate; }
  }
  if (axis < 2u && magnitude.z == least) {
    let candidate = getRibbonMagnitudeResidual(scaledFirst.z, scaledSecond.z, difference.z);
    if (candidate < residual) { axis = 2u; }
  }
  return RibbonChord(getRibbonDirection(difference), axis);
}
`;

export const FLOW_RIBBON_TANGENTS_BODY = /* wgsl */ `
  let span = readRibbonSpan(index);
  let position = readRibbonPosition(span.x);
  let requested = isRibbonRequested(index);
  var chord = RibbonChord(vec3<f32>(0.0), 0u);
  var endpoint = span.x;
  if (requested && isFiniteRibbonVector(position)) {
    if (span.y % SAMPLES_PER_TRAJECTORY + 1u < SAMPLES_PER_TRAJECTORY) {
      let following = readRibbonPosition(span.y + 1u);
      if (isRibbonPositionUsable(span.y + 1u, following)) {
        chord = getRibbonChord(position, following);
        endpoint = span.y + 1u;
      }
    }
    if (all(chord.direction == vec3<f32>(0.0)) && span.x % SAMPLES_PER_TRAJECTORY > 0u) {
      let previous = readRibbonPosition(span.x - 1u);
      if (isRibbonPositionUsable(span.x - 1u, previous)) {
        chord = getRibbonChord(previous, position);
        endpoint = span.x - 1u;
      }
    }
  }
  let word = tangentsOffset + RIBBON_TANGENT_WORDS * index;
  let directionWords = bitcast<vec3<u32>>(chord.direction);
  tangents[word] = directionWords.x;
  tangents[word + 1u] = directionWords.y;
  tangents[word + 2u] = directionWords.z;
  tangents[word + RIBBON_TANGENT_GROUP_WORD] = select(RIBBON_UNREQUESTED, span.x, requested);
  tangents[word + RIBBON_TANGENT_ENDPOINT_WORD] = endpoint;
  tangents[word + RIBBON_TANGENT_AXIS_WORD] = chord.defaultAxis;
`;

export const FLOW_RIBBON_READ_TANGENT_WGSL = /* wgsl */ `
${FLOW_RIBBON_TANGENT_LAYOUT_WGSL}

fn readRibbonTangent(row: u32) -> vec3<f32> {
  let word = tangentsOffset + RIBBON_TANGENT_WORDS * row;
  return bitcast<vec3<f32>>(vec3<u32>(tangents[word], tangents[word + 1u], tangents[word + 2u]));
}

fn readRibbonTangentWord(row: u32, word: u32) -> u32 {
  return tangents[tangentsOffset + RIBBON_TANGENT_WORDS * row + word];
}
`;

export const FLOW_RIBBON_READ_PARAMETERS_WGSL = /* wgsl */ `
fn readRibbonWidth() -> f32 {
  return parameters[parametersOffset + ${FLOW_RIBBON_WIDTH_WORD}u];
}

fn readRibbonInitialNormal() -> vec3<f32> {
  let word = parametersOffset + ${FLOW_RIBBON_INITIAL_NORMAL_WORD}u;
  return vec3<f32>(parameters[word], parameters[word + 1u], parameters[word + 2u]);
}

fn isRibbonParameterRecordValid(width: f32, initialNormal: vec3<f32>) -> bool {
  let magnitude = bitcast<vec3<u32>>(initialNormal) & vec3<u32>(0x7fffffffu);
  let largest = max(magnitude.x, max(magnitude.y, magnitude.z));
  return isFiniteValue(width) && width >= ${getWGSLFloatLiteral(GPU_FLOW_RIBBON_FRAMES_MINIMUM_WIDTH)} &&
    isFiniteRibbonVector(initialNormal) && (largest == 0u || largest >= 0x00800000u);
}
`;

export const FLOW_RIBBON_TRANSPORT_LAYOUT_WGSL = /* wgsl */ `
const RIBBON_NO_ANCHOR: u32 = 0x7fffffffu;
const RIBBON_INVERTED_BIT: u32 = 0x80000000u;
const RIBBON_TRANSPORT_WORDS: u32 = ${FLOW_RIBBON_TRANSPORT_WORD_COUNT}u;
const RIBBON_IDENTITY: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);

struct RibbonTransport {
  rotation: vec4<f32>,
  anchorAndInversion: u32,
}

fn multiplyRibbonRotations(later: vec4<f32>, earlier: vec4<f32>) -> vec4<f32> {
  return normalize(vec4<f32>(
    later.w * earlier.xyz + earlier.w * later.xyz + cross(later.xyz, earlier.xyz),
    later.w * earlier.w - dot(later.xyz, earlier.xyz)
  ));
}
`;

export const FLOW_RIBBON_TRANSPORT_WRITE_WGSL = /* wgsl */ `
fn writeRibbonTransport(row: u32, transport: RibbonTransport) {
  let words = bitcast<vec4<u32>>(transport.rotation);
  let word = destinationTransportOffset + RIBBON_TRANSPORT_WORDS * row;
  destinationTransport[word] = words.x;
  destinationTransport[word + 1u] = words.y;
  destinationTransport[word + 2u] = words.z;
  destinationTransport[word + 3u] = words.w;
  destinationTransport[word + 4u] = transport.anchorAndInversion;
}
`;

export const FLOW_RIBBON_TRANSPORT_READ_WGSL = /* wgsl */ `
fn readRibbonTransport(row: u32) -> RibbonTransport {
  let word = sourceTransportOffset + RIBBON_TRANSPORT_WORDS * row;
  let words = vec4<u32>(sourceTransport[word], sourceTransport[word + 1u],
    sourceTransport[word + 2u], sourceTransport[word + 3u]);
  return RibbonTransport(bitcast<vec4<f32>>(words), sourceTransport[word + 4u]);
}
`;

export const FLOW_RIBBON_INITIAL_TRANSPORT_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}

fn getRibbonCornerCoordinate(first: f32, middle: f32, last: f32, scale: f32, power: i32) -> vec3<f32> {
  // A constant axis contributes nothing and should not set the exponent range of the predicate.
  if (first == middle && middle == last) { return vec3<f32>(0.0); }
  return ldexp(vec3<f32>(first, middle, last) * scale, vec3<i32>(power));
}

fn getRibbonCornerAxisSine(
  first: vec3<f32>, middle: vec3<f32>, last: vec3<f32>, estimate: vec3<f32>
) -> vec3<f32> {
  if (all(first == last)) { return vec3<f32>(0.0); }
  let scale = min(getRibbonChordScale(first, middle), getRibbonChordScale(middle, last));
  let largest = max(getRibbonMaximumMagnitude(middle * scale - first * scale),
    getRibbonMaximumMagnitude(last * scale - middle * scale));
  if (largest < MINIMUM_RIBBON_NORMAL || !isFiniteValue(largest)) { return estimate; }
  let power = max(-126, -frexp(largest).exp);
  let coordinateX = getRibbonCornerCoordinate(first.x, middle.x, last.x, scale, power);
  let coordinateY = getRibbonCornerCoordinate(first.y, middle.y, last.y, scale, power);
  let coordinateZ = getRibbonCornerCoordinate(first.z, middle.z, last.z, scale, power);
  let start = vec3<f32>(coordinateX.x, coordinateY.x, coordinateZ.x);
  let corner = vec3<f32>(coordinateX.y, coordinateY.y, coordinateZ.y);
  let end = vec3<f32>(coordinateX.z, coordinateY.z, coordinateZ.z);
  // (B - A) × (C - B) = (B - A) × (C - A). Evaluate the three triangular
  // determinants from the coordinates, before the chord rounding can erase C - A.
  let determinant = vec3<f32>(
    orientExactDeterminant(start.yz, corner.yz, end.yz),
    orientExactDeterminant(start.zx, corner.zx, end.zx),
    orientExactDeterminant(start.xy, corner.xy, end.xy)
  );
  let incoming = corner - start;
  let outgoing = end - corner;
  let incomingScale = getRibbonMaximumMagnitude(incoming);
  let outgoingScale = getRibbonMaximumMagnitude(outgoing);
  if (!isFiniteRibbonVector(determinant) || min(incomingScale, outgoingScale) < ${getWGSLFloatLiteral(2 ** -63)}) {
    return estimate;
  }
  let relativeLength = length(incoming / incomingScale) * length(outgoing / outgoingScale);
  return ((determinant / incomingScale) / outgoingScale) / relativeLength;
}

fn refineRibbonAxisSine(row: u32, estimate: vec3<f32>) -> vec3<f32> {
  let corner = readRibbonTangentWord(row, RIBBON_TANGENT_GROUP_WORD);
  let incomingEnd = readRibbonTangentWord(row - 1u, RIBBON_TANGENT_ENDPOINT_WORD);
  let outgoingEnd = readRibbonTangentWord(row, RIBBON_TANGENT_ENDPOINT_WORD);
  if (incomingEnd != corner || outgoingEnd <= corner) { return estimate; }
  let start = readRibbonTangentWord(row - 1u, RIBBON_TANGENT_GROUP_WORD);
  return getRibbonCornerAxisSine(
    readRibbonPosition(start), readRibbonPosition(corner), readRibbonPosition(outgoingEnd), estimate
  );
}

fn getLocalRibbonTransport(row: u32, previous: vec3<f32>, current: vec3<f32>) -> RibbonTransport {
  if (all(previous == current)) { return RibbonTransport(RIBBON_IDENTITY, RIBBON_NO_ANCHOR); }
  let cosine = clamp(dot(previous, current), -1.0, 1.0);
  if (cosine >= 0.0) {
    let axisSine = cross(previous, current - previous);
    return RibbonTransport(normalize(vec4<f32>(axisSine, 1.0 + cosine)), RIBBON_NO_ANCHOR);
  }
  // Cross with the small residual to avoid subtracting two large products near a reversal.
  var axisSine = cross(previous, current + previous);
  if (length(axisSine) <= 4.0 * RIBBON_REVERSAL_TOLERANCE) {
    axisSine = refineRibbonAxisSine(row, axisSine);
  }
  let sine = length(axisSine);
  if (sine > RIBBON_REVERSAL_TOLERANCE) {
    // Near pi, 1 + cos(theta) rounds to zero before sin(theta) does. Recover the
    // half-angle cosine from sin(theta) = 2 sin(theta/2) cos(theta/2).
    let halfSine = sqrt((1.0 - cosine) * 0.5);
    return RibbonTransport(normalize(vec4<f32>(
      axisSine * (halfSine / sine), sine / (2.0 * halfSine)
    )), RIBBON_NO_ANCHOR);
  }
  // At a cusp, preserve the side vector through the tangent flip. Reflection across the
  // old tangent plane is a half-turn about the old tangent followed by central inversion.
  // A short correction then rotates the flipped tangent onto the actual outgoing tangent.
  let correction = normalize(vec4<f32>(-axisSine, 1.0 - cosine));
  return RibbonTransport(multiplyRibbonRotations(correction, vec4<f32>(previous, 0.0)),
    RIBBON_NO_ANCHOR | RIBBON_INVERTED_BIT);
}
`;

export const FLOW_RIBBON_INITIAL_TRANSPORT_BODY = /* wgsl */ `
  var transport = RibbonTransport(RIBBON_IDENTITY, index);
  let tangent = readRibbonTangent(index);
  if (index % SAMPLES_PER_TRAJECTORY > 0u && any(tangent != vec3<f32>(0.0))) {
    let previous = readRibbonTangent(index - 1u);
    if (any(previous != vec3<f32>(0.0))) {
      transport = getLocalRibbonTransport(index, previous, tangent);
    }
  }
  writeRibbonTransport(index, transport);
  let usedFallback = (transport.anchorAndInversion & RIBBON_INVERTED_BIT) != 0u;
  fallbackFlags[fallbackFlagsOffset + index] = select(0u, 1u,
    usedFallback && isRibbonParameterRecordValid(readRibbonWidth(), readRibbonInitialNormal()));
`;

export function getFlowRibbonTransportPrefixBody(distance: number): string {
  return /* wgsl */ `
  var later = readRibbonTransport(index);
  // A reset already in the right interval cuts off the entire left interval.
  if ((later.anchorAndInversion & RIBBON_NO_ANCHOR) == RIBBON_NO_ANCHOR &&
      index % SAMPLES_PER_TRAJECTORY >= ${distance}u) {
    let earlier = readRibbonTransport(index - ${distance}u);
    let inversion = (later.anchorAndInversion ^ earlier.anchorAndInversion) & RIBBON_INVERTED_BIT;
    later = RibbonTransport(multiplyRibbonRotations(later.rotation, earlier.rotation),
      (earlier.anchorAndInversion & RIBBON_NO_ANCHOR) | inversion);
  }
  writeRibbonTransport(index, later);
`;
}

export const FLOW_RIBBON_PUBLICATION_WGSL = /* wgsl */ `
${GET_NAN_WGSL}

fn getInitialRibbonNormal(tangent: vec3<f32>, directionHint: vec3<f32>, defaultAxis: u32) -> vec3<f32> {
  let hintCross = cross(tangent, getRibbonDirection(directionHint));
  if (length(hintCross) > RIBBON_REVERSAL_TOLERANCE) {
    return normalize(cross(hintCross, tangent));
  }
  var axis = vec3<f32>(0.0, 0.0, 1.0);
  if (defaultAxis == 0u) {
    axis = vec3<f32>(1.0, 0.0, 0.0);
  } else if (defaultAxis == 1u) {
    axis = vec3<f32>(0.0, 1.0, 0.0);
  }
  return normalize(cross(cross(tangent, axis), tangent));
}

fn rotateRibbonNormal(rotation: vec4<f32>, normal: vec3<f32>) -> vec3<f32> {
  let twiceCross = 2.0 * cross(rotation.xyz, normal);
  return normal + rotation.w * twiceCross + cross(rotation.xyz, twiceCross);
}

fn writeRibbonFrame(word: u32, direction: vec3<f32>) {
  frames[word] = direction.x;
  frames[word + 1u] = direction.y;
  frames[word + 2u] = direction.z;
}

fn writeRibbonEdge(word: u32, position: vec3<f32>) {
  ribbonEdges[word] = position.x;
  ribbonEdges[word + 1u] = position.y;
  ribbonEdges[word + 2u] = position.z;
}

fn areRibbonEdgesInRange(center: vec3<f32>, offset: vec3<f32>) -> bool {
  // For one of the two edges, each component adds the magnitudes of its operands. Check
  // that sum at half scale before forming either edge, so neither addition can overflow.
  return all(abs(center) * 0.5 + abs(offset) * 0.5 <= vec3<f32>(RIBBON_HALF_FLOAT32_MAXIMUM));
}

fn supportsRibbonOffset(normal: vec3<f32>, halfWidth: f32) -> bool {
  // Reject nonzero subnormal displacements before multiplication so validity cannot depend on
  // whether this device flushes them. The half width is at least the smallest normal float32.
  let magnitude = abs(normal);
  let minimumComponent = MINIMUM_RIBBON_NORMAL / halfWidth;
  return (magnitude.x == 0.0 || magnitude.x >= minimumComponent) &&
    (magnitude.y == 0.0 || magnitude.y >= minimumComponent) &&
    (magnitude.z == 0.0 || magnitude.z >= minimumComponent);
}
`;

export const FLOW_RIBBON_PUBLICATION_BODY = /* wgsl */ `
  let missing = vec3<f32>(getNaN());
  var tangent = missing;
  var normal = missing;
  var binormal = missing;
  var minusEdge = missing;
  var plusEdge = missing;
  var valid = false;
  let width = readRibbonWidth();
  let initialNormal = readRibbonInitialNormal();
  let currentTangent = readRibbonTangent(index);
  let groupStart = readRibbonTangentWord(index, RIBBON_TANGENT_GROUP_WORD);
  if (isRibbonParameterRecordValid(width, initialNormal) && any(currentTangent != vec3<f32>(0.0))) {
    // Identical samples use the same stored prefix, independent of scan tree grouping.
    let transport = readRibbonTransport(groupStart);
    let anchor = transport.anchorAndInversion & RIBBON_NO_ANCHOR;
    if (anchor != RIBBON_NO_ANCHOR) {
      let initial = getInitialRibbonNormal(readRibbonTangent(anchor), initialNormal,
        readRibbonTangentWord(anchor, RIBBON_TANGENT_AXIS_WORD));
      let signValue = select(1.0, -1.0, (transport.anchorAndInversion & RIBBON_INVERTED_BIT) != 0u);
      let rotated = signValue * rotateRibbonNormal(transport.rotation, initial);
      let currentBinormal = getRibbonDirection(cross(currentTangent, rotated));
      let currentNormal = getRibbonDirection(cross(currentBinormal, currentTangent));
      let center = readRibbonPosition(index);
      let halfWidth = 0.5 * width;
      if (supportsRibbonOffset(currentNormal, halfWidth)) {
        let offset = halfWidth * currentNormal;
        if (areRibbonEdgesInRange(center, offset)) {
          let minusPosition = center - offset;
          let plusPosition = center + offset;
          if (isFiniteRibbonVector(minusPosition) && isFiniteRibbonVector(plusPosition) &&
              any(minusPosition != plusPosition)) {
            valid = true;
            tangent = currentTangent;
            normal = currentNormal;
            binormal = currentBinormal;
            minusEdge = minusPosition;
            plusEdge = plusPosition;
          }
        }
      }
    }
  }
  let frameWord = framesOffset + ${3 * FLOW_RIBBON_FRAME_VECTOR_COUNT}u * index;
  writeRibbonFrame(frameWord, tangent);
  writeRibbonFrame(frameWord + 3u, normal);
  writeRibbonFrame(frameWord + 6u, binormal);
  let edgeWord = ribbonEdgesOffset + ${3 * FLOW_RIBBON_EDGE_VECTOR_COUNT}u * index;
  writeRibbonEdge(edgeWord, minusEdge);
  writeRibbonEdge(edgeWord + 3u, plusEdge);
  validity[validityOffset + index] = select(0u, 1u, valid);
  unresolvedFlags[unresolvedFlagsOffset + index] = select(0u, 1u, groupStart != RIBBON_UNREQUESTED && !valid);
`;

export const FLOW_RIBBON_APPROXIMATION_BODY = /* wgsl */ `
  approximation[approximationOffset] = select(0u, 1u, uncertainCount[uncertainCountOffset] != 0u);
`;
