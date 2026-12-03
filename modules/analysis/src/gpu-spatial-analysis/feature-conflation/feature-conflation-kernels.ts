// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {GUARDED_ATAN2_WGSL, IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {POLYGON_OVERLAP_METRIC_WGSL} from '../point-process/polygon-overlap-metric';
import {MAXIMUM_COORDINATE_MAGNITUDE} from './feature-conflation-parameters';

export const FEATURE_HEADER_WORDS = 12;
// Two original endpoints, the ring's fan origin and the signed twice-area of its fan triangle.
export const EDGE_WORDS = 7;

const CONFLATION_DETERMINANT_WGSL = `
${EXACT_ORIENTATION_WGSL}
${POLYGON_OVERLAP_METRIC_WGSL}
${IS_FINITE_FLOAT_WGSL}
`;

const CONFLATION_CENTROID_WGSL = /* wgsl */ `
${COMPENSATED_SUM_WGSL}
struct CentroidPosition {
  high: vec2f,
  low: vec2f,
}

fn addCentroidOffset(position: CentroidPosition, delta: vec2f) -> CentroidPosition {
  let horizontal = addCompensatedValue(vec2f(position.high.x, position.low.x), delta.x);
  let vertical = addCompensatedValue(vec2f(position.high.y, position.low.y), delta.y);
  return CentroidPosition(vec2f(horizontal.x, vertical.x), vec2f(horizontal.y, vertical.y));
}
`;

export const CONFLATION_PREPARE_WGSL = /* wgsl */ `
${CONFLATION_DETERMINANT_WGSL}
${CONFLATION_CENTROID_WGSL}
${GUARDED_ATAN2_WGSL}

const MINIMUM_NORMAL_AREA: f32 = 1.175494351e-38;
// A smaller maximum extent cannot enclose a normal f32 area.
const MINIMUM_RING_SPAN: f32 = 1.0842021724855044e-19;
const MINIMUM_RELATIVE_EIGENVALUE_GAP: f32 = 0.00001;

struct RingMeasure {
  origin: vec2f,
  centroid: vec2f,
  axialCovariance: vec3f,
  signedArea: f32,
  scaleExponent: i32,
}

fn readPosition(vertex: u32) -> vec2f {
  let address = positionsOffset + vertex * 2u;
  return vec2f(positions[address], positions[address + 1u]);
}

fn supportsCoordinate(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u &&
    magnitude <= bitcast<u32>(f32(${MAXIMUM_COORDINATE_MAGNITUDE}.0)));
}

fn writeRingEdge(address: u32, first: vec2f, second: vec2f, origin: vec2f, wedge: f32) {
  prepared[address] = first.x;
  prepared[address + 1u] = first.y;
  prepared[address + 2u] = second.x;
  prepared[address + 3u] = second.y;
  prepared[address + 4u] = origin.x;
  prepared[address + 5u] = origin.y;
  prepared[address + 6u] = wedge;
}

// The trace and the two components of the eigenvalue-gap vector. Integrating the
// diagonal difference directly avoids subtracting two rounded, nearly equal moments.
fn axialMomentTerms(point: vec2f) -> vec3f {
  return vec3f(dot(point, point), (point.x - point.y) * (point.x + point.y), 2.0 * point.x * point.y);
}

fn makeRingMeasure(record: u32, edgeStart: u32, start: u32, finish: u32,
    originVertex: u32, minimum: vec2f, span: vec2f, exponent: i32, shell: bool) -> RingMeasure {
  let origin = readPosition(originVertex);
  let halfSpan = ldexp(span, vec2i(-exponent - 1i));
  var previous = readPosition(select(originVertex - 1u, finish - 1u, originVertex == start));
  var vertex = originVertex;
  var areaSum = vec2f(0.0);
  var firstMoments: array<vec2f, 2>;
  var secondMoments: array<vec2f, 3>;
  for (var edge = 0u; edge < finish - start; edge++) {
    let current = readPosition(vertex);
    let wedge = overlapDeterminant(origin, previous, current);
    if (!isFiniteFloat(wedge)) { return RingMeasure(origin, vec2f(0.0), vec3f(0.0), 0.0, 0i); }
    let address = record + FEATURE_HEADER + (edgeStart + edge) * EDGE_WORDS;
    writeRingEdge(address, previous, current, origin, wedge);

    // Use the determinant on the stored coordinates, then scale its magnitude and both
    // endpoints before multiplying. The first moment must not carry a cubed length unit.
    let first = ldexp(previous - origin, vec2i(-exponent));
    let second = ldexp(current - origin, vec2i(-exponent));
    let parts = frexp(wedge);
    let normalizedWedge = ldexp(parts.fract, parts.exp - 2i * exponent);
    areaSum = addCompensatedValue(areaSum, normalizedWedge);
    let firstTerm = normalizedWedge * (first + second);
    firstMoments[0] = addCompensatedValue(firstMoments[0], firstTerm.x);
    firstMoments[1] = addCompensatedValue(firstMoments[1], firstTerm.y);
    // Integrate the quadratic moments around the bounds midpoint. For an axis-aligned
    // rectangle, every edge has a zero factor in each mixed product. The subsequent
    // centroid correction is quadratic in the displacement from the midpoint.
    let centeredFirst = ldexp(previous - minimum, vec2i(-exponent)) - halfSpan;
    let centeredSecond = ldexp(current - minimum, vec2i(-exponent)) - halfSpan;
    let centeredWedge = overlapDeterminant(vec2f(0.0), centeredFirst, centeredSecond);
    let edgeMidpoint = (centeredFirst + centeredSecond) * 0.5;
    let halfEdge = (centeredSecond - centeredFirst) * 0.5;
    let secondTerm = centeredWedge *
      (0.5 * axialMomentTerms(edgeMidpoint) + axialMomentTerms(halfEdge) / 6.0);
    secondMoments[0] = addCompensatedValue(secondMoments[0], secondTerm.x);
    secondMoments[1] = addCompensatedValue(secondMoments[1], secondTerm.y);
    secondMoments[2] = addCompensatedValue(secondMoments[2], secondTerm.z);
    previous = current;
    vertex = select(vertex + 1u, start, vertex + 1u == finish);
  }
  let areaTwice = getCompensated(areaSum);
  let areaParts = frexp(abs(areaTwice));
  let area = ldexp(areaParts.fract, areaParts.exp + 2i * exponent - 1i);
  if (!isFiniteFloat(area) || area < MINIMUM_NORMAL_AREA) {
    return RingMeasure(origin, vec2f(0.0), vec3f(0.0), 0.0, 0i);
  }
  let firstMoment = vec2f(getCompensated(firstMoments[0]), getCompensated(firstMoments[1]));
  let secondMoment = vec3f(getCompensated(secondMoments[0]), getCompensated(secondMoments[1]),
    getCompensated(secondMoments[2]));
  let centroid = (firstMoment / areaTwice) / 3.0;
  let centeredCentroid = (ldexp(origin - minimum, vec2i(-exponent)) - halfSpan) + centroid;
  let axialCovariance = secondMoment / areaTwice - axialMomentTerms(centeredCentroid);
  let reverse = (areaTwice > 0.0) != shell;
  if (reverse) {
    for (var edge = edgeStart; edge < edgeStart + finish - start; edge++) {
      let address = record + FEATURE_HEADER + edge * EDGE_WORDS;
      let first = vec2f(prepared[address], prepared[address + 1u]);
      let second = vec2f(prepared[address + 2u], prepared[address + 3u]);
      writeRingEdge(address, second, first, origin, -prepared[address + 6u]);
    }
  }
  return RingMeasure(origin, centroid, axialCovariance, select(-area, area, shell), exponent);
}

fn prepareFeature(row: u32) -> bool {
  let record = preparedOffset + row * FEATURE_STRIDE;
  prepared[record] = 0.0;
  let boundsAddress = row * 2u;
  minima[minimaOffset + boundsAddress] = 1.0;
  minima[minimaOffset + boundsAddress + 1u] = 1.0;
  maxima[maximaOffset + boundsAddress] = -1.0;
  maxima[maximaOffset + boundsAddress + 1u] = -1.0;

  let firstPolygon = featureOffsets[featureOffsetsOffset + row];
  let endPolygon = featureOffsets[featureOffsetsOffset + row + 1u];
  if (firstPolygon >= endPolygon || endPolygon >= POLYGON_OFFSET_COUNT ||
      endPolygon - firstPolygon > MAXIMUM_VERTICES / 3u) { return false; }
  var minimum = vec2f(1e20);
  var maximum = vec2f(-1e20);
  var rings: array<RingMeasure, MAXIMUM_RINGS>;
  var ringCount = 0u;
  var edgeCount = 0u;
  var areaSum = vec2f(0.0);

  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygon];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    if (ringStart >= ringEnd || ringEnd >= RING_OFFSET_COUNT ||
        ringEnd - ringStart > (MAXIMUM_VERTICES - edgeCount) / 3u) { return false; }
    for (var ring = ringStart; ring < ringEnd; ring++) {
      let start = ringOffsets[ringOffsetsOffset + ring];
      let finish = ringOffsets[ringOffsetsOffset + ring + 1u];
      if (start > finish || finish > POSITION_COUNT || finish - start < 3u ||
          finish - start > MAXIMUM_VERTICES - edgeCount) { return false; }
      var ringMinimum = vec2f(1e20);
      var ringMaximum = vec2f(-1e20);
      // A cyclic reindexing must use the same fan and summation order. Choose the
      // lexicographically smallest stored vertex, which can also reduce fan cancellation.
      var originVertex = start;
      var origin = readPosition(start);
      for (var vertex = start; vertex < finish; vertex++) {
        let point = readPosition(vertex);
        if (!supportsCoordinate(point.x) || !supportsCoordinate(point.y)) { return false; }
        if (point.x < origin.x || (point.x == origin.x && point.y < origin.y)) {
          originVertex = vertex;
          origin = point;
        }
        ringMinimum = min(ringMinimum, point);
        ringMaximum = max(ringMaximum, point);
      }
      let span = ringMaximum - ringMinimum;
      let maximumSpan = max(span.x, span.y);
      if (any(span <= vec2f(0.0)) || maximumSpan < MINIMUM_RING_SPAN) { return false; }
      let measure = makeRingMeasure(record, edgeCount, start, finish, originVertex,
        ringMinimum, span, frexp(maximumSpan).exp, ring == ringStart);
      if (measure.signedArea == 0.0) { return false; }
      minimum = min(minimum, ringMinimum);
      maximum = max(maximum, ringMaximum);
      rings[ringCount] = measure;
      ringCount++;
      edgeCount += finish - start;
      areaSum = addCompensatedValue(areaSum, measure.signedArea);
    }
  }
  let area = getCompensated(areaSum);
  if (!isFiniteFloat(area) || area < MINIMUM_NORMAL_AREA) { return false; }

  // Combine signed ring moments in a common, normalized feature frame. Retain the area-centered
  // covariance of each ring and add the parallel-axis term for that ring's centroid.
  let span = maximum - minimum;
  let exponent = frexp(max(span.x, span.y)).exp;
  var centroidSum = CentroidPosition(vec2f(0.0), vec2f(0.0));
  var centers: array<vec2f, MAXIMUM_RINGS>;
  for (var ring = 0u; ring < ringCount; ring++) {
    let measure = rings[ring];
    let relativeExponent = measure.scaleExponent - exponent;
    let base = addCentroidOffset(CentroidPosition(measure.origin, vec2f(0.0)), -minimum);
    let center = addCentroidOffset(
      CentroidPosition(ldexp(base.high, vec2i(-exponent)), ldexp(base.low, vec2i(-exponent))),
      ldexp(measure.centroid, vec2i(relativeExponent)));
    centers[ring] = center.high + center.low;
    let weight = measure.signedArea / area;
    centroidSum = addCentroidOffset(centroidSum, weight * center.high);
    centroidSum = addCentroidOffset(centroidSum, weight * center.low);
  }
  let centroid = centroidSum.high + centroidSum.low;
  var moments = vec3f(0.0);
  for (var ring = 0u; ring < ringCount; ring++) {
    let measure = rings[ring];
    let relativeExponent = measure.scaleExponent - exponent;
    let offset = centers[ring] - centroid;
    let axialCovariance = ldexp(measure.axialCovariance, vec3i(2i * relativeExponent));
    moments += (measure.signedArea / area) * (axialCovariance + axialMomentTerms(offset));
  }
  // Store a two-term absolute centroid so a local offset can survive adding the world origin.
  let world = addCentroidOffset(
    CentroidPosition(minimum, ldexp(centroidSum.low, vec2i(exponent))),
    ldexp(centroidSum.high, vec2i(exponent)));
  let worldCentroid = addCentroidOffset(CentroidPosition(world.high, vec2f(0.0)), world.low);
  if (!isFiniteFloat(moments.x) || !isFiniteFloat(moments.y) || !isFiniteFloat(moments.z) ||
      !isFiniteFloat(worldCentroid.high.x) || !isFiniteFloat(worldCentroid.high.y) ||
      !isFiniteFloat(worldCentroid.low.x) || !isFiniteFloat(worldCentroid.low.y)) { return false; }
  let difference = moments.yz;
  let trace = moments.x;
  var axial = false;
  if (trace > 0.0) { axial = length(difference / trace) > MINIMUM_RELATIVE_EIGENVALUE_GAP; }
  prepared[record] = f32(edgeCount);
  prepared[record + 1u] = area;
  prepared[record + 2u] = worldCentroid.high.x;
  prepared[record + 3u] = worldCentroid.high.y;
  prepared[record + 4u] = worldCentroid.low.x;
  prepared[record + 5u] = worldCentroid.low.y;
  prepared[record + 6u] = guardedAtan2(difference.y, difference.x);
  prepared[record + 7u] = select(0.0, 1.0, axial);
  prepared[record + 8u] = minimum.x;
  prepared[record + 9u] = minimum.y;
  prepared[record + 10u] = maximum.x;
  prepared[record + 11u] = maximum.y;
  minima[minimaOffset + boundsAddress] = minimum.x;
  minima[minimaOffset + boundsAddress + 1u] = minimum.y;
  maxima[maximaOffset + boundsAddress] = maximum.x;
  maxima[maximaOffset + boundsAddress + 1u] = maximum.y;
  return true;
}
`;

export const CONFLATION_SCORE_WGSL = /* wgsl */ `
${CONFLATION_DETERMINANT_WGSL}
${CONFLATION_CENTROID_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}

const MAXIMUM_RELATIVE_FAN_AREA_CHANGE: f32 = 0.0001;

struct FanEdge {
  first: vec2f,
  second: vec2f,
  origin: vec2f,
  wedge: f32,
}

fn leftEdge(record: u32, edge: u32) -> FanEdge {
  let address = record + FEATURE_HEADER + EDGE_WORDS * edge;
  return FanEdge(
    vec2f(leftPrepared[address], leftPrepared[address + 1u]),
    vec2f(leftPrepared[address + 2u], leftPrepared[address + 3u]),
    vec2f(leftPrepared[address + 4u], leftPrepared[address + 5u]),
    leftPrepared[address + 6u]);
}
fn rightEdge(record: u32, edge: u32) -> FanEdge {
  let address = record + FEATURE_HEADER + EDGE_WORDS * edge;
  return FanEdge(
    vec2f(rightPrepared[address], rightPrepared[address + 1u]),
    vec2f(rightPrepared[address + 2u], rightPrepared[address + 3u]),
    vec2f(rightPrepared[address + 4u], rightPrepared[address + 5u]),
    rightPrepared[address + 6u]);
}

fn localTriangle(fan: FanEdge, origin: vec2f) -> array<vec2f, 3> {
  let reversed = fan.wedge < 0.0;
  return array<vec2f, 3>(fan.origin - origin,
    select(fan.first, fan.second, reversed) - origin,
    select(fan.second, fan.first, reversed) - origin);
}

// Clip one CCW fan triangle by the three sides of another. Disjoint fans never share a
// coordinate frame. An input determinant that changes materially when translated is unresolved.
fn triangleIntersection(first: FanEdge, second: FanEdge) -> f32 {
  let commonMinimum = max(min(first.origin, min(first.first, first.second)),
    min(second.origin, min(second.first, second.second)));
  let commonMaximum = min(max(first.origin, max(first.first, first.second)),
    max(second.origin, max(second.first, second.second)));
  if (any(commonMinimum >= commonMaximum)) { return 0.0; }
  let subject = localTriangle(first, commonMinimum);
  let clip = localTriangle(second, commonMinimum);
  let subjectWedge = overlapDeterminant(subject[0], subject[1], subject[2]);
  let clipWedge = overlapDeterminant(clip[0], clip[1], clip[2]);
  if (!isFiniteFloat(subjectWedge) || !isFiniteFloat(clipWedge) ||
      subjectWedge <= 0.0 || clipWedge <= 0.0 ||
      abs(subjectWedge - abs(first.wedge)) > MAXIMUM_RELATIVE_FAN_AREA_CHANGE * abs(first.wedge) ||
      abs(clipWedge - abs(second.wedge)) > MAXIMUM_RELATIVE_FAN_AREA_CHANGE * abs(second.wedge)) { return -1.0; }

  var polygon: array<vec2f, 6>;
  var clipped: array<vec2f, 6>;
  polygon[0] = subject[0];
  polygon[1] = subject[1];
  polygon[2] = subject[2];
  var count = 3u;
  for (var side = 0u; side < 3u; side++) {
    let start = clip[side];
    let finish = clip[(side + 1u) % 3u];
    var nextCount = 0u;
    var previous = polygon[count - 1u];
    var previousSign = orientSign(start, finish, previous);
    for (var vertex = 0u; vertex < count; vertex++) {
      let current = polygon[vertex];
      let currentSign = orientSign(start, finish, current);
      if (previousSign == 2i || currentSign == 2i) { return -1.0; }
      if (previousSign * currentSign < 0i) {
        let previousDistance = abs(overlapDeterminant(start, finish, previous));
        let currentDistance = abs(overlapDeterminant(start, finish, current));
        let denominator = previousDistance + currentDistance;
        if (!isFiniteFloat(denominator) || denominator == 0.0 || nextCount >= 6u) { return -1.0; }
        clipped[nextCount] = mix(previous, current, previousDistance / denominator);
        nextCount++;
      }
      if (currentSign >= 0i) {
        if (nextCount >= 6u) { return -1.0; }
        clipped[nextCount] = current;
        nextCount++;
      }
      previous = current;
      previousSign = currentSign;
    }
    count = nextCount;
    if (count < 3u) { return 0.0; }
    for (var vertex = 0u; vertex < count; vertex++) { polygon[vertex] = clipped[vertex]; }
  }
  var twiceArea = 0.0;
  for (var vertex = 1u; vertex + 1u < count; vertex++) {
    let wedge = overlapDeterminant(polygon[0], polygon[vertex], polygon[vertex + 1u]);
    if (!isFiniteFloat(wedge)) { return -1.0; }
    twiceArea += wedge;
  }
  return abs(twiceArea) * 0.5;
}

// Signed fans integrate valid concave shells, holes and disjoint polygon parts in fixed order.
fn intersectionArea(leftRecord: u32, rightRecord: u32) -> f32 {
  let overlapMinimum = max(
    vec2f(leftPrepared[leftRecord + 8u], leftPrepared[leftRecord + 9u]),
    vec2f(rightPrepared[rightRecord + 8u], rightPrepared[rightRecord + 9u]));
  let overlapMaximum = min(
    vec2f(leftPrepared[leftRecord + 10u], leftPrepared[leftRecord + 11u]),
    vec2f(rightPrepared[rightRecord + 10u], rightPrepared[rightRecord + 11u]));
  if (any(overlapMinimum >= overlapMaximum)) { return 0.0; }
  let leftCount = u32(leftPrepared[leftRecord]);
  let rightCount = u32(rightPrepared[rightRecord]);
  var total = 0.0;
  for (var leftIndex = 0u; leftIndex < leftCount; leftIndex++) {
    let first = leftEdge(leftRecord, leftIndex);
    if (first.wedge == 0.0) { continue; }
    var subtotal = 0.0;
    for (var rightIndex = 0u; rightIndex < rightCount; rightIndex++) {
      let second = rightEdge(rightRecord, rightIndex);
      if (second.wedge == 0.0) { continue; }
      let area = triangleIntersection(first, second);
      if (area < 0.0 || !isFiniteFloat(area)) { return -1.0; }
      subtotal += select(-area, area, (first.wedge < 0.0) == (second.wedge < 0.0));
    }
    total += subtotal;
  }
  if (!isFiniteFloat(total)) { return -1.0; }
  let smallerArea = min(leftPrepared[leftRecord + 1u], rightPrepared[rightRecord + 1u]);
  return clamp(total, 0.0, smallerArea);
}

fn leftCentroid(record: u32) -> CentroidPosition {
  return CentroidPosition(vec2f(leftPrepared[record + 2u], leftPrepared[record + 3u]),
    vec2f(leftPrepared[record + 4u], leftPrepared[record + 5u]));
}

fn rightCentroid(record: u32) -> CentroidPosition {
  return CentroidPosition(vec2f(rightPrepared[record + 2u], rightPrepared[record + 3u]),
    vec2f(rightPrepared[record + 4u], rightPrepared[record + 5u]));
}

fn centroidDifference(first: CentroidPosition, second: CentroidPosition) -> vec2f {
  let difference = addCentroidOffset(first, -second.high);
  let delta = addCentroidOffset(difference, -second.low);
  return delta.high + delta.low;
}

fn centerPoint(point: vec2f, center: CentroidPosition) -> vec2f {
  let separation = addCentroidOffset(CentroidPosition(point, -center.low), -center.high);
  return separation.high + separation.low;
}

fn conflationPointSegmentDistance(point: vec2f, start: vec2f, end: vec2f) -> f32 {
  let direction = getPlanarDistanceVector(end, start);
  let fromStart = getPlanarDistanceVector(point, start);
  let directionLength = getPlanarDistanceVectorLength(direction);
  if (directionLength.significand == 0.0 ||
      dotPlanarDistanceVectors(fromStart, direction).significand <= 0.0) {
    return convertPlanarDistanceValue(getPlanarDistanceVectorLength(fromStart));
  }
  let fromEnd = getPlanarDistanceVector(point, end);
  if (dotPlanarDistanceVectors(fromEnd, direction).significand >= 0.0) {
    return convertPlanarDistanceValue(getPlanarDistanceVectorLength(fromEnd));
  }
  let firstProduct = multiplyPlanarDistanceValues(direction.x, fromStart.y);
  let secondProduct = multiplyPlanarDistanceValues(direction.y, fromStart.x);
  var cross = addPlanarDistanceValues(firstProduct, negatePlanarDistanceValue(secondProduct));
  // Refine a nearly cancelled cross product using the stored endpoints, including any
  // low terms lost when subtracting them. Keep the scaled path outside the metric's range.
  if (firstProduct.significand != 0.0 && secondProduct.significand != 0.0 &&
      (cross.significand == 0.0 || cross.exponent <= max(firstProduct.exponent, secondProduct.exponent) - 20i)) {
    let determinant = overlapExactDeterminant(start, end, point);
    if (isFiniteFloat(determinant)) { cross = getPlanarDistanceValue(determinant, 0i); }
  }
  let distance = getPlanarDistanceValue(abs(cross.significand) / directionLength.significand,
    cross.exponent - directionLength.exponent);
  return convertPlanarDistanceValue(distance);
}

fn edgeDistances(point: vec2f, centeredPoint: vec2f, edge: FanEdge, center: CentroidPosition) -> vec2f {
  return vec2f(
    conflationPointSegmentDistance(point, edge.first, edge.second),
    conflationPointSegmentDistance(centeredPoint, centerPoint(edge.first, center), centerPoint(edge.second, center)));
}

fn boundaryDistance(leftRecord: u32, rightRecord: u32, leftCenter: CentroidPosition,
    rightCenter: CentroidPosition) -> vec2f {
  let leftCount = u32(leftPrepared[leftRecord]);
  let rightCount = u32(rightPrepared[rightRecord]);
  var worst = vec2f(0.0);
  for (var leftIndex = 0u; leftIndex < leftCount; leftIndex++) {
    let point = leftEdge(leftRecord, leftIndex).first;
    let centeredPoint = centerPoint(point, leftCenter);
    var nearest = vec2f(1e20);
    for (var rightIndex = 0u; rightIndex < rightCount; rightIndex++) {
      nearest = min(nearest, edgeDistances(point, centeredPoint, rightEdge(rightRecord, rightIndex), rightCenter));
    }
    worst = max(worst, nearest);
  }
  for (var rightIndex = 0u; rightIndex < rightCount; rightIndex++) {
    let point = rightEdge(rightRecord, rightIndex).first;
    let centeredPoint = centerPoint(point, rightCenter);
    var nearest = vec2f(1e20);
    for (var leftIndex = 0u; leftIndex < leftCount; leftIndex++) {
      nearest = min(nearest, edgeDistances(point, centeredPoint, leftEdge(leftRecord, leftIndex), leftCenter));
    }
    worst = max(worst, nearest);
  }
  return worst;
}
`;
