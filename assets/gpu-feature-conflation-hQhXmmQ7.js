import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n,y as r}from"./spatial-context-DmS4L1rK.js";import{d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as c,N as l,O as u,_ as d,d as f,j as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./spatial-join-binding-preflight-8KO5o4BF.js";import{s as _}from"./spatial-join-geometry-C5G58gRF.js";import{a as v,c as y,i as b,n as x,o as S,r as ee,s as C,t as w}from"./feature-conflation-types-zt-FtY8P.js";import{t as T}from"./compensated-sum-wgsl-BN0GHFR_.js";import{n as E}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as D}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{d as O,l as k,u as A}from"./wgsl-common-BKrfDSni.js";import{t as j}from"./polygon-overlap-metric-Bydqa0Sq.js";import{s as M}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as N}from"./scan-total-B7xJNn_n.js";import{p as P}from"./spatial-join-passes-vQPcJvPO.js";import{t as F}from"./trajectory-location-membership-BkLK-j6u.js";var I=`
${E}
${j}
${O}
`,L=`
${T}
struct CentroidPosition {
  high: vec2f,
  low: vec2f,
}

fn addCentroidOffset(position: CentroidPosition, delta: vec2f) -> CentroidPosition {
  let horizontal = addCompensatedValue(vec2f(position.high.x, position.low.x), delta.x);
  let vertical = addCompensatedValue(vec2f(position.high.y, position.low.y), delta.y);
  return CentroidPosition(vec2f(horizontal.x, vertical.x), vec2f(horizontal.y, vertical.y));
}
`,R=`
${I}
${L}
${k}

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
    magnitude <= bitcast<u32>(f32(${y}.0)));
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
`,te=`
${I}
${L}
${D}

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
`;function ne(e,t){let{id:n,left:r,right:a,leafCapacity:o,searchDistance:s,candidatePairs:c,requiredCount:l,leftOffsets:u}=t,d=r.minima.length,f=i(e,`${n}-left-pair-counts`,`uint32`,d),{bvh:p,nodes:m}=P(e,n,a.minima,a.maxima,o),h=[{name:`leftMinima`,view:r.minima,type:`f32`,access:`read`},{name:`leftMaxima`,view:r.maxima,type:`f32`,access:`read`},{name:`nodeMinima`,view:p.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:p.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:p.leafIds,type:`u32`,access:`read`},{name:`marginView`,view:s,type:`f32`,access:`read`}],g=`
${F}
const INTERNAL_NODES: u32 = ${p.internalNodeCount}u;
const RIGHT_COUNT: u32 = ${a.minima.length}u;
const PAIR_CAPACITY: u32 = ${c.length}u;

// Expanding a box is equivalent to comparing its axis gaps with the margin. Probe original
// tree bounds in both passes so rounded expansion cannot admit a leaf or consume a pair slot.
fn axisGapWithin(high: f32, low: f32, margin: f32) -> bool {
  if (high <= low) { return true; }
  if (bitcast<u32>(margin) == 0u) { return false; }
  let roundedGap = high - low;
  if (roundedGap != margin && max(roundedGap, margin) >= 1.175494351e-38) {
    return roundedGap < margin;
  }
  // Restrict the shared exact stored-coordinate distance predicate to a single axis.
  return withinRadius(vec2f(high, 0.0), vec2f(low, 0.0), margin);
}

fn intersectsSearchBox(node: u32, minimum: vec2f, maximum: vec2f, margin: f32) -> bool {
  let address = 2u * node;
  let nodeLow = vec2f(nodeMinima[nodeMinimaOffset + address], nodeMinima[nodeMinimaOffset + address + 1u]);
  let nodeHigh = vec2f(nodeMaxima[nodeMaximaOffset + address], nodeMaxima[nodeMaximaOffset + address + 1u]);
  return all(nodeLow <= nodeHigh) &&
    axisGapWithin(nodeLow.x, maximum.x, margin) && axisGapWithin(minimum.x, nodeHigh.x, margin) &&
    axisGapWithin(nodeLow.y, maximum.y, margin) && axisGapWithin(minimum.y, nodeHigh.y, margin);
}
`,_=e=>`
  let address = index * 2u;
  let minimum = vec2f(leftMinima[leftMinimaOffset + address], leftMinima[leftMinimaOffset + address + 1u]);
  let maximum = vec2f(leftMaxima[leftMaximaOffset + address], leftMaxima[leftMaximaOffset + address + 1u]);
  var found = 0u;
  if (all(minimum <= maximum)) {
    let supplied = marginView[marginViewOffset];
    let margin = select(0.0, abs(supplied), (bitcast<u32>(supplied) & 0x7f800000u) != 0x7f800000u && supplied >= 0.0);
    var node = 0u;
    loop {
      if (intersectsSearchBox(node, minimum, maximum, margin)) {
        if (node < INTERNAL_NODES) {
          node = node * 2u + 1u;
          continue;
        }
        let rightRow = leafIds[leafIdsOffset + node - INTERNAL_NODES];
        if (rightRow < RIGHT_COUNT) {
          ${e}
          found++;
        }
      }
      // Finish at the root or advance to the next right sibling in leaf order.
      while (node != 0u && (node & 1u) == 0u) { node = (node - 1u) / 2u; }
      if (node == 0u) { break; }
      node++;
    }
  }`;return[...m,M(e,{id:`${n}-count-candidates`,operation:S,variant:`count-candidates`,invocationCount:d,bindings:[...h,{name:`leftCounts`,view:f,type:`u32`,access:`read_write`}],declarations:g,body:`${_(``)}\n  leftCounts[leftCountsOffset + index] = found;`}),...N(e,{id:`${n}-scan-candidates`,operation:S,rowCount:d,counts:f,offsets:u,total:l}),M(e,{id:`${n}-write-candidates`,operation:S,variant:`write-candidates`,invocationCount:d,bindings:[...h,{name:`leftOffsets`,view:u,type:`u32`,access:`read`},{name:`candidatePairs`,view:c,type:`u32`,access:`read_write`}],declarations:g,body:`let start = leftOffsets[leftOffsetsOffset + index];
  var finish = PAIR_CAPACITY;
  if (index + 1u < ${d}u) { finish = min(finish, leftOffsets[leftOffsetsOffset + index + 1u]); }
  if (start >= finish) { return; }
  ${_(`let slot = start + found;
          candidatePairs[candidatePairsOffset + slot * 2u] = index;
          candidatePairs[candidatePairsOffset + slot * 2u + 1u] = rightRow;
          if (slot + 1u == finish) { break; }`)}`})]}var z=`
const PARAMETERS_VALID: u32 = 0u;
const INVALID_COUNT: u32 = 1u;
const UNRESOLVED_COUNT: u32 = 2u;
const LABELS_UNRESOLVED: u32 = 3u;
`,re=4,B=Object.entries(w).map(([e,t])=>`const ${e.toUpperCase()}: u32 = ${t}u;`).join(`
`);function V(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function H(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}function U(e,t,n,r,a){let{id:o,props:s,leftCount:c,rightCount:l,maximumVerticesPerFeature:u,maximumIterations:d,candidateCapacity:f}=t,{output:p}=s,m=c+l,h=Math.max(1,m),g=[],_=(t,n)=>i(e,`${o}-${t}`,`uint32`,n),y=(t,n)=>g.push(M(e,{id:`${o}-${t}`,operation:S,variant:t,...n})),C=_(`work-state`,re),w=_(`required-count`,1),T=i(e,`${o}-pairs`,`uint32x2`,f),E=V(`parameters`,s.parameters,`f32`),D=c>0&&l>0,O=_(`left-pair-offsets`,Math.max(c,1)),k=_(`iteration-count`,1);y(`initialize`,{bindings:[E,H(`workState`,C),H(`requiredCount`,w),H(`iterationCount`,k)],invocationCount:1,declarations:b+`
`+z+A,body:`let valid = ${v};
  workState[workStateOffset + PARAMETERS_VALID] = u32(valid);
  workState[workStateOffset + INVALID_COUNT] = 0u;
  workState[workStateOffset + UNRESOLVED_COUNT] = 0u;
  workState[workStateOffset + LABELS_UNRESOLVED] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  iterationCount[iterationCountOffset] = 0u;`});let j=`const FEATURE_HEADER: u32 = 12u;
const FEATURE_STRIDE: u32 = ${r}u;
const EDGE_WORDS: u32 = 7u;`,N=(t,n)=>{let{positions:a,featureOffsets:c,polygonOffsets:l,ringOffsets:d}=s[t],f=i(e,`${o}-${t}-prepared`,`float32`,Math.max(1,n)*r),p=i(e,`${o}-${t}-minima`,`float32x2`,Math.max(1,n)),m=i(e,`${o}-${t}-maxima`,`float32x2`,Math.max(1,n));return n>0&&y(`prepare-${t}`,{invocationCount:n,bindings:[V(`positions`,a,`f32`),V(`featureOffsets`,c),V(`polygonOffsets`,l),V(`ringOffsets`,d),H(`prepared`,f,`f32`),H(`minima`,p,`f32`),H(`maxima`,m,`f32`),H(`workState`,C,`atomic<u32>`)],declarations:`${j}
const POSITION_COUNT: u32 = ${a.length}u;
const POLYGON_OFFSET_COUNT: u32 = ${l.length}u;
const RING_OFFSET_COUNT: u32 = ${d.length}u;
const MAXIMUM_VERTICES: u32 = ${u}u;
const MAXIMUM_RINGS: u32 = ${Math.floor(u/3)}u;
${z}
${R}`,body:`if (!prepareFeature(index)) { atomicAdd(&workState[workStateOffset + INVALID_COUNT], 1u); }`}),{prepared:f,minima:p,maxima:m}},P=N(`left`,c),F=N(`right`,l);D&&g.push(...ne(e,{id:o,left:P,right:F,leafCapacity:n,searchDistance:e.createDataView(s.parameters.buffer,{format:`float32`,byteOffset:s.parameters.byteOffset,length:1}),leftOffsets:O,candidatePairs:T,requiredCount:w}));let I=[V(`candidatePairs`,T),V(`requiredCount`,w)],L=`const LEFT_COUNT: u32 = ${c}u;
const PAIR_CAPACITY: u32 = ${f}u;
const NO_ROW: u32 = 0xffffffffu;`,U=`if (index >= requiredCount[requiredCountOffset]) { return; }`,W=`let leftRow = candidatePairs[candidatePairsOffset + index * 2u];
  let rightRow = candidatePairs[candidatePairsOffset + index * 2u + 1u];`,G=`${U}
  ${W}
  let rightNode = LEFT_COUNT + rightRow;`;y(`pair-rows`,{bindings:[...I,H(`leftRows`,p.leftRows),H(`rightRows`,p.rightRows)],invocationCount:f,body:`${U}
  ${W}
  leftRows[leftRowsOffset + index] = leftRow;
  rightRows[rightRowsOffset + index] = rightRow;`}),y(`score`,{bindings:[...I,V(`leftPrepared`,P.prepared,`f32`),V(`rightPrepared`,F.prepared,`f32`),E,H(`scores`,p.scores,`f32`),H(`distances`,p.distances,`f32`),H(`workState`,C,`atomic<u32>`)],invocationCount:f,declarations:`${j}
${z}
${b}
${te}
fn publishPair(row: u32, similarity: vec3f, separation: vec4f) {
  let scoreAddress = scoresOffset + row * 3u;
  let distanceAddress = distancesOffset + row * 4u;
  scores[scoreAddress] = similarity.x;
  scores[scoreAddress + 1u] = similarity.y;
  scores[scoreAddress + 2u] = similarity.z;
  distances[distanceAddress] = separation.x;
  distances[distanceAddress + 1u] = separation.y;
  distances[distanceAddress + 2u] = separation.z;
  distances[distanceAddress + 3u] = separation.w;
}
fn publishUnresolved(row: u32) {
  let nan = bitcast<f32>(0x7fc00000u | (row & 0u));
  publishPair(row, vec3f(nan), vec4f(nan));
  atomicAdd(&workState[workStateOffset + UNRESOLVED_COUNT], 1u);
}`,body:`${U}
  ${W}
  if (atomicLoad(&workState[workStateOffset + PARAMETERS_VALID]) == 0u) {
    publishUnresolved(index);
    return;
  }
  let leftRecord = leftPreparedOffset + leftRow * FEATURE_STRIDE;
  let rightRecord = rightPreparedOffset + rightRow * FEATURE_STRIDE;
  let leftCenter = leftCentroid(leftRecord);
  let rightCenter = rightCentroid(rightRecord);
  let commonArea = intersectionArea(leftRecord, rightRecord);
  if (commonArea < 0.0) { publishUnresolved(index); return; }
  let leftArea = leftPrepared[leftRecord + 1u];
  let rightArea = rightPrepared[rightRecord + 1u];
  let intersectionOverUnion = commonArea / (max(leftArea, rightArea) + (min(leftArea, rightArea) - commonArea));
  let areaRatio = min(leftArea, rightArea) / max(leftArea, rightArea);
  let centroidDelta = centroidDifference(rightCenter, leftCenter);
  let centroidDistance = convertPlanarDistanceValue(getPlanarDistanceVectorLength(
    getPlanarDistanceVector(centroidDelta, vec2f(0.0))));
  let boundary = boundaryDistance(leftRecord, rightRecord, leftCenter, rightCenter);
  let angleDelta = abs(leftPrepared[leftRecord + 6u] - rightPrepared[rightRecord + 6u]);
  let angle = select(0.0, 0.5 * clamp(min(angleDelta, 6.283185307179586 - angleDelta), 0.0, 3.141592653589793),
    leftPrepared[leftRecord + 7u] > 0.0 && rightPrepared[rightRecord + 7u] > 0.0);
  if (!isFiniteFloat(intersectionOverUnion) || !isFiniteFloat(areaRatio) || !isFiniteFloat(boundary.x) ||
      !isFiniteFloat(boundary.y) || !isFiniteFloat(centroidDistance) || !isFiniteFloat(angle)) {
    publishUnresolved(index);
    return;
  }
  let scale = distanceScale();
  let score = clamp(0.35 * intersectionOverUnion + 0.20 * (1.0 - min(boundary.x, scale) / scale) +
    0.20 * (1.0 - min(centroidDistance, scale) / scale) +
    0.10 * (1.0 - angle / 1.5707963267948966) + 0.15 * areaRatio, 0.0, 1.0);
  publishPair(index, vec3f(intersectionOverUnion, areaRatio, score), vec4f(boundary.x, centroidDistance, angle, boundary.y));`});let K=_(`best-score`,h),q=_(`best-pair`,h),J=_(`labels`,h),Y=_(`component-sizes`,h*2),X=_(`matches`,h*2);y(`initialize-features`,{bindings:[H(`bestScore`,K),H(`bestPair`,q),H(`labels`,J),H(`sizes`,Y),H(`matches`,X)],invocationCount:h,declarations:L,body:`bestScore[bestScoreOffset + index] = 0u;
  bestPair[bestPairOffset + index] = NO_ROW;
  labels[labelsOffset + index] = index;
  sizes[sizesOffset + index * 2u] = 0u;
  sizes[sizesOffset + index * 2u + 1u] = 0u;
  matches[matchesOffset + index * 2u] = NO_ROW;
  matches[matchesOffset + index * 2u + 1u] = NO_ROW;`});let Z=V(`scores`,p.scores,`f32`),Q=L+`
`+b+A,$=`let score = scores[scoresOffset + index * 3u + 2u];
  let scoreKey = bitcast<u32>(score);
  if (!isFiniteBits(score) || score < minimumMatchScore()) { return; }`;y(`maximum-score`,{bindings:[...I,E,Z,H(`bestScore`,K,`atomic<u32>`)],invocationCount:f,declarations:Q,body:`${G}
  ${$}
  atomicMax(&bestScore[bestScoreOffset + leftRow], scoreKey);
  atomicMax(&bestScore[bestScoreOffset + rightNode], scoreKey);`}),y(`best-pair`,{bindings:[...I,E,Z,V(`bestScore`,K),H(`bestPair`,q,`atomic<u32>`)],invocationCount:f,declarations:Q,body:`${G}
  ${$}
  // A lower pair index implies a lower opposite row at either endpoint.
  if (scoreKey == bestScore[bestScoreOffset + leftRow]) {
    atomicMin(&bestPair[bestPairOffset + leftRow], index);
  }
  if (scoreKey == bestScore[bestScoreOffset + rightNode]) {
    atomicMin(&bestPair[bestPairOffset + rightNode], index);
  }`}),y(`mutual-best`,{bindings:[...I,E,Z,V(`distances`,p.distances,`f32`),V(`bestPair`,q),H(`matches`,X)],invocationCount:f,declarations:Q+`
`+B,body:`${G}
  if (bestPair[bestPairOffset + leftRow] != index || bestPair[bestPairOffset + rightNode] != index) { return; }
  let scoreAddress = scoresOffset + index * 3u;
  let distanceAddress = distancesOffset + index * 4u;
  var changeClass = RESHAPED;
  if (scores[scoreAddress] >= minimumUnchangedIoU() && distances[distanceAddress] <= unchangedDistance()) {
    changeClass = UNCHANGED;
  } else if (distances[distanceAddress + 1u] > unchangedDistance() &&
      distances[distanceAddress + 3u] <= maximumMovedShapeDistance() &&
      scores[scoreAddress + 1u] >= minimumMovedAreaRatio() &&
      distances[distanceAddress + 2u] <= maximumMovedOrientationDifference()) {
    changeClass = MOVED;
  }
  matches[matchesOffset + leftRow * 2u] = rightRow;
  matches[matchesOffset + leftRow * 2u + 1u] = changeClass;
  matches[matchesOffset + rightNode * 2u] = leftRow;
  matches[matchesOffset + rightNode * 2u + 1u] = changeClass;`}),D&&d>0&&g.push(...ee(e,{id:o,leftOffsets:O,candidatePairs:T,requiredCount:w,parameters:s.parameters,scores:p.scores,labels:J,iterationCount:k,maximumIterations:d,componentActivity:a})),y(`check-components`,{bindings:[...I,E,Z,V(`labels`,J),H(`workState`,C,`atomic<u32>`)],invocationCount:f,declarations:L+`
`+x+z,body:`${G}
  let intersectionOverUnion = scores[scoresOffset + index * 3u];
  if (isConflationGroupEdge(intersectionOverUnion) && labels[labelsOffset + leftRow] != labels[labelsOffset + rightNode]) {
    atomicOr(&workState[workStateOffset + LABELS_UNRESOLVED], 1u);
  }`}),m>0&&y(`component-sizes`,{bindings:[V(`labels`,J),H(`sizes`,Y,`atomic<u32>`)],invocationCount:m,declarations:L,body:`let label = labels[labelsOffset + index];
  let side = u32(index >= LEFT_COUNT);
  atomicAdd(&sizes[sizesOffset + label * 2u + side], 1u);`});for(let e of[`left`,`right`]){let t=e===`left`?c:l;if(t===0)continue;let n=e===`left`?0:c,r=p[e],i=_(`${e}-feature-results`,t*4);y(`classify-${e}`,{bindings:[V(`workState`,C),V(`requiredCount`,w),V(`prepared`,(e===`left`?P:F).prepared,`f32`),V(`labels`,J),V(`sizes`,Y),V(`matches`,X),H(`rows`,i)],invocationCount:t,declarations:`${L}
${j}
${z}
${B}`,body:`let row = ${n}u + index;
  let rowAddress = rowsOffset + index * 4u;
  let usable = requiredCount[requiredCountOffset] <= PAIR_CAPACITY &&
    workState[workStateOffset + PARAMETERS_VALID] == 1u &&
    workState[workStateOffset + UNRESOLVED_COUNT] == 0u &&
    prepared[preparedOffset + index * FEATURE_STRIDE] > 0.0;
  var matchRow = NO_ROW;
  var component = NO_ROW;
  var changeClass = NO_ROW;
  if (usable) {
    matchRow = matches[matchesOffset + row * 2u];
    let label = labels[labelsOffset + row];
    let leftMembers = sizes[sizesOffset + label * 2u];
    let rightMembers = sizes[sizesOffset + label * 2u + 1u];
    changeClass = select(${e===`left`?`REMOVED`:`ADDED`}, matches[matchesOffset + row * 2u + 1u], matchRow != NO_ROW);
    if (leftMembers > 0u && rightMembers > 0u) {
      component = label;
      if (leftMembers == 1u && rightMembers > 1u) { changeClass = SPLIT; }
      if (leftMembers > 1u && rightMembers == 1u) { changeClass = MERGED; }
      if (leftMembers > 1u && rightMembers > 1u) { changeClass = RESHAPED; }
    }
  }
  rows[rowAddress] = matchRow;
  rows[rowAddress + 1u] = component;
  rows[rowAddress + 2u] = changeClass;
  rows[rowAddress + 3u] = u32(usable);`}),y(`publish-${e}`,{bindings:[V(`rows`,i),H(`matchRows`,r.matchRows),H(`componentRows`,r.componentRows),H(`changeClasses`,r.changeClasses),H(`validity`,r.validity)],invocationCount:t,body:`let rowAddress = rowsOffset + index * 4u;
  matchRows[matchRowsOffset + index] = rows[rowAddress];
  componentRows[componentRowsOffset + index] = rows[rowAddress + 1u];
  changeClasses[changeClassesOffset + index] = rows[rowAddress + 2u];
  validity[validityOffset + index] = rows[rowAddress + 3u];`})}for(let[e,t]of[{count:`min(required, PAIR_CAPACITY)`,requiredCount:`required`,overflow:`u32(required > PAIR_CAPACITY)`,invalidCount:`workState[workStateOffset + INVALID_COUNT]`,unresolvedCount:`workState[workStateOffset + UNRESOLVED_COUNT]`},{complete:`u32(required <= PAIR_CAPACITY && convergedValue &&
        workState[workStateOffset + PARAMETERS_VALID] == 1u &&
        workState[workStateOffset + INVALID_COUNT] == 0u &&
        workState[workStateOffset + UNRESOLVED_COUNT] == 0u)`,approximation:`1u`,iterationCount:`iterationCount[iterationCountOffset]`,converged:`u32(convergedValue)`,iterationLimitReached:`u32(!convergedValue)`}].entries()){let n=Object.entries(t);y(`status-${e}`,{bindings:[V(`requiredIn`,w),V(`workState`,C),V(`iterationCount`,k),...n.map(([e])=>H(`out_${e}`,p.status[e]))],invocationCount:1,declarations:L+`
`+z,body:`let required = requiredIn[requiredInOffset];
  let convergedValue = workState[workStateOffset + LABELS_UNRESOLVED] == 0u;
  ${n.map(([e,t])=>`out_${e}[out_${e}Offset] = ${t};`).join(`
  `)}`})}return g}var W=64,G=262144,K=256,q=[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`],J=[`matchRows`,`componentRows`,`changeClasses`,`validity`],Y=[`leftRows`,`rightRows`,`distances`,`scores`,`left`,`right`,`status`],X=[`count`,`requiredCount`,`overflow`,`invalidCount`,`unresolvedCount`,`complete`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`];function Z(e){return{parameters:e.parameters,...Object.fromEntries([`left`,`right`].flatMap(t=>q.filter(e=>e!==`kind`).map(n=>[`${t}.${n}`,e[t][n]])))}}function Q(e){return{"output.leftRows":e.leftRows,"output.rightRows":e.rightRows,"output.distances":e.distances,"output.scores":e.scores,...Object.fromEntries(X.map(t=>[`output.status.${t}`,e.status[t]])),...Object.fromEntries([`left`,`right`].flatMap(t=>J.map(n=>[`output.${t}.${n}`,e[t][n]])))}}var $=class{id;props;spatialContext;leftCount;rightCount;candidateCapacity;maximumVerticesPerFeature;maximumIterations;estimatedCommandNodeCount;constructor(i){let c=a(i,[`id`,`spatialContext`,`rightSpatialContext`,`left`,`right`,`parameters`,`maximumVerticesPerFeature`,`maximumIterations`,`output`]),f=c.id??`GPUFeatureConflation`;this.id=f;let g=a(c.output,Y),v=o(f,g.status,X),y={...n,measure:`distance`};this.spatialContext=t(f,c.spatialContext,y);let b=r(f,`right`,c.rightSpatialContext,this.spatialContext);this.props=Object.freeze({...c,spatialContext:this.spatialContext,rightSpatialContext:b,left:a(c.left,q),right:a(c.right,q),output:Object.freeze({...g,left:a(g.left,J),right:a(g.right,J),status:v})});for(let t of[`left`,`right`]){let n=this.props[t];e(f,n.kind===`polygons`,`${t}.kind must be polygons`),_(f,t,n,{allowEmpty:!0}),u(f,`${t}.featureOffsets.length`,n.featureOffsets.length,16385)}this.leftCount=this.props.left.featureOffsets.length-1,this.rightCount=this.props.right.featureOffsets.length-1,this.maximumVerticesPerFeature=c.maximumVerticesPerFeature??W,d(f,`maximumVerticesPerFeature`,this.maximumVerticesPerFeature,3,W),this.maximumIterations=c.maximumIterations??32,d(f,`maximumIterations`,this.maximumIterations,0,K),this.estimatedCommandNodeCount=136+4*this.maximumIterations,m(f,this.estimatedCommandNodeCount),p(c.parameters,[`float32`],`${f} parameters`),l(f,`parameters`,c.parameters,C),p(g.leftRows,[`uint32`],`${f} output.leftRows`),this.candidateCapacity=g.leftRows.length,d(f,`output.leftRows.length`,this.candidateCapacity,1,G),p(g.rightRows,[`uint32`],`${f} output.rightRows`),p(g.distances,[`float32x4`],`${f} output.distances`),p(g.scores,[`float32x3`],`${f} output.scores`);for(let e of[`rightRows`,`distances`,`scores`])l(f,`output.${e}`,g[e],this.candidateCapacity);for(let e of[`left`,`right`]){let t=e===`left`?this.leftCount:this.rightCount;for(let n of J){let r=this.props.output[e][n];p(r,[`uint32`],`${f} output.${e}.${n}`),l(f,`output.${e}.${n}`,r,t)}}for(let e of X)p(v[e],[`uint32`],`${f} output.status.${e}`),l(f,`output.status.${e}`,v[e],1);let x=Z(this.props),S=Q(this.props.output);h(f,S,x),s(f,S,{strictAlignedBindings:!0})}getCommandNodes(e){return ie(e,this)}};function ie(e,t,n){let{id:r,props:i,leftCount:a,rightCount:o,maximumVerticesPerFeature:s,candidateCapacity:l}=t,d={...Z(i),...Q(i.output),componentActivity:n};c(r,e,Object.values(d)),u(r,`storage bindings per pass`,8,e.device.limits.maxStorageBuffersPerShaderStage),a>0&&o>0&&t.maximumIterations>0&&u(r,`component workgroup size`,256,Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup));let p=f(Math.max(o,1)),m=12+7*s;return g(e,r,d,{"left feature scratch":Math.max(a,1)*m*4,"right feature scratch":Math.max(o,1)*m*4,"per-feature state":Math.max(a+o,1)*8,"candidate pairs":l*8,"component offsets":(a+o+1)*4,"BVH node bounds/children":(2*p-1)*8,"dispatch gate":24}),U(e,t,p,m,n)}export{R as i,$ as n,ie as r,X as t};