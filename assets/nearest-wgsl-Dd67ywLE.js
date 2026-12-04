import{n as e}from"./storage-backed-top-k-hHxZD2FB.js";import{l as t,n,r}from"./spatial-predicate-wgsl-RSZ9wQS2.js";import{p as i}from"./wgsl-common-BKrfDSni.js";import{n as a}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as o}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{n as s,t as c}from"./spatial-distance-compare-wgsl-Dg_8yqKc.js";var l=2147483646,u=`
const NEAREST_NO_DISTANCE: f32 = -3.402823466e+38;
const NEAREST_INVALID_DISTANCE: f32 = bitcast<f32>(0xff7ffffeu);
const NEAREST_OVERFLOW_DISTANCE: u32 = 0xff7ffffdu;
const NEAREST_MAXIMUM_FINITE_RANK: u32 = 0xff7ffffcu;
fn nearestDistanceLess(first: f32, second: f32) -> bool { return bitcast<u32>(first) < bitcast<u32>(second); }
fn nearestDistanceAtMost(first: f32, second: f32) -> bool { return bitcast<u32>(first) <= bitcast<u32>(second); }
fn minimumNearestDistance(first: f32, second: f32) -> f32 { return select(second, first, nearestDistanceLess(first, second)); }
// Undo the reserved float-encoding gap before counting adjacent squared-rank bins.
fn nearestRankOrdinal(rank: f32) -> u32 {
  let word = bitcast<u32>(rank);
  return select(word, word - 0x01000000u, word >= 0x80800000u);
}
fn nearestRadiusNeedsCertification(rank: f32, radius: f32) -> bool {
  let first = nearestRankOrdinal(rank); let second = nearestRankOrdinal(radius);
  return max(first, second) - min(first, second) <= 16u;
}
fn encodeNearestSquaredRank(significand: f32, exponent: i32) -> f32 {
  if (significand == 0.0) { return 0.0; }
  let parts = frexp(significand);
  let power = exponent + parts.exp;
  if (power > 256 || (power == 256 && parts.fract > 0.9999998807907104)) {
    return bitcast<f32>(NEAREST_OVERFLOW_DISTANCE);
  }
  if (power < -251) { return bitcast<f32>(0x00800000u); }
  var word = (u32(power + 252) << 23u) | (bitcast<u32>(parts.fract) & 0x7fffffu);
  if (word >= 0x7f800000u) { word += 0x01000000u; }
  return bitcast<f32>(min(word, NEAREST_MAXIMUM_FINITE_RANK));
}
fn encodeNearestDistance(distance: f32) -> f32 {
  let parts = frexp(abs(distance));
  return encodeNearestSquaredRank(parts.fract * parts.fract, parts.exp * 2);
}
fn decodeNearestDistance(rank: f32) -> f32 {
  let bits = bitcast<u32>(rank);
  if (bits == 0u) { return 0.0; }
  if (bits == NEAREST_OVERFLOW_DISTANCE) { return bitcast<f32>(0x7f800000u | (bits & 0u)); }
  if (bits == NEAREST_MAXIMUM_FINITE_RANK) { return 3.402823466e+38; }
  var word = bits;
  if (word >= 0x80800000u) { word -= 0x01000000u; }
  var exponent = i32(word >> 23u) - 252;
  var significand = bitcast<f32>(0x3f000000u | (word & 0x7fffffu));
  if ((exponent & 1) != 0) { significand *= 2.0; exponent -= 1; }
  let firstExponent = min(exponent / 2, 126);
  return ldexp(ldexp(sqrt(significand), firstExponent), exponent / 2 - firstExponent);
}
fn widenNearestDistanceBound(rank: f32) -> f32 {
  let bits = bitcast<u32>(rank);
  if (bits == 0u || bits >= NEAREST_OVERFLOW_DISTANCE) { return rank; }
  var word = min(bits, NEAREST_OVERFLOW_DISTANCE - 16u) + 16u;
  if (word >= 0x7f800000u && word < 0x80800000u) { word += 0x01000000u; }
  return bitcast<f32>(word);
}
`,d=`${`
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
const NO_FEATURE: u32 = 0xffffffffu;
const NO_SEGMENT: u32 = 0xffffffffu;
${i}
${u}
`}
${a}
// Exact sign (-1, 0, 1) of cross(b - a, c - a).
fn orientSide(a: vec2f, b: vec2f, c: vec2f) -> i32 {
  if (a.x == b.x && a.y == b.y) { return 0; }
  let sign = orientSign(a, b, c);
  if (sign != 2) { return sign; }
  let determinant = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  return select(select(0, -1, determinant < 0.0), 1, determinant > 0.0);
}
fn inSegmentBox(a: vec2f, b: vec2f, q: vec2f) -> bool {
  return q.x >= min(a.x, b.x) && q.x <= max(a.x, b.x) &&
    q.y >= min(a.y, b.y) && q.y <= max(a.y, b.y);
}
// Each orientation is evaluated once; a zero sign plus the range test is the on-segment test.
fn segmentsIntersect(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> bool {
  let o1 = orientSide(a, b, c);
  let o2 = orientSide(a, b, d);
  let o3 = orientSide(c, d, a);
  let o4 = orientSide(c, d, b);
  if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
      ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
    return true;
  }
  return (o1 == 0 && inSegmentBox(a, b, c)) || (o2 == 0 && inSegmentBox(a, b, d)) ||
    (o3 == 0 && inSegmentBox(c, d, a)) || (o4 == 0 && inSegmentBox(c, d, b));
}
fn crossProduct(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
`,f=`${d}
${s}
${c}
${o}
fn rankPlanarSquaredDistance(value: PlanarDistanceValue) -> f32 {
  return encodeNearestSquaredRank(value.significand, value.exponent);
}
fn nearestCrossProduct(first: PlanarDistanceVector, second: PlanarDistanceVector) -> PlanarDistanceValue {
  let left = multiplyPlanarDistanceValues(first.x, second.y);
  let right = multiplyPlanarDistanceValues(first.y, second.x);
  let leftExponent = first.x.exponent + second.y.exponent;
  let rightExponent = first.y.exponent + second.x.exponent;
  if (left.significand != 0.0 && right.significand != 0.0 &&
      (left.significand < 0.0) == (right.significand < 0.0) && abs(leftExponent - rightExponent) <= 2) {
    // Exact 48-bit products and integer subtraction survive shader reassociation. Floating
    // error-free transforms (including fma residuals) can be optimized away on Metal.
    let exponent = min(leftExponent, rightExponent);
    var leftWords = multiply24((bitcast<u32>(first.x.significand) & 0x7fffffu) | 0x800000u,
      (bitcast<u32>(second.y.significand) & 0x7fffffu) | 0x800000u);
    var rightWords = multiply24((bitcast<u32>(first.y.significand) & 0x7fffffu) | 0x800000u,
      (bitcast<u32>(second.x.significand) & 0x7fffffu) | 0x800000u);
    let leftShift = u32(leftExponent - exponent);
    let rightShift = u32(rightExponent - exponent);
    if (leftShift != 0u) { leftWords = vec2u(leftWords.x << leftShift, (leftWords.y << leftShift) | (leftWords.x >> (32u - leftShift))); }
    if (rightShift != 0u) { rightWords = vec2u(rightWords.x << rightShift, (rightWords.y << rightShift) | (rightWords.x >> (32u - rightShift))); }
    let reverse = leftWords.y < rightWords.y || (leftWords.y == rightWords.y && leftWords.x < rightWords.x);
    let larger = select(leftWords, rightWords, reverse);
    let smaller = select(rightWords, leftWords, reverse);
    let low = larger.x - smaller.x;
    let high = larger.y - smaller.y - select(0u, 1u, larger.x < smaller.x);
    let magnitude = f32(high) * 4294967296.0 + f32(low);
    return getPlanarDistanceValue(select(magnitude, -magnitude, reverse != (left.significand < 0.0)), exponent - 48);
  }
  return addPlanarDistanceValues(left, negatePlanarDistanceValue(right));
}
// When coordinate subtraction loses a determinant or projection residual, evaluate the
// six cross-product or eight dot-product ORIGINAL coordinate products with the shared exact integer product/accumulator primitives. This
// preserves magnitude as well as sign; an exact orientation sign alone cannot rank distances.
fn nearestOriginalSegmentProduct(point: vec2f, start: vec2f, end: vec2f,
    approximate: PlanarDistanceValue, projection: bool, origin: bool) -> PlanarDistanceValue {
  var firstWords = array<u32, 8>(bitcast<u32>(start.x), bitcast<u32>(start.y),
    bitcast<u32>(end.x), bitcast<u32>(end.y), bitcast<u32>(point.x), bitcast<u32>(point.y), 0u, 0u);
  var secondWords = array<u32, 8>(bitcast<u32>(end.y), bitcast<u32>(end.x),
    bitcast<u32>(point.y), bitcast<u32>(point.x), bitcast<u32>(start.y), bitcast<u32>(start.x), 0u, 0u);
  if (projection) {
    // dot(point-start, end-start) from eight ORIGINAL coordinate products. Subtracting
    // the coordinates first can erase the projection residual for far-away queries.
    firstWords = array<u32, 8>(bitcast<u32>(point.x), bitcast<u32>(point.x),
      bitcast<u32>(start.x), bitcast<u32>(start.x), bitcast<u32>(point.y), bitcast<u32>(point.y),
      bitcast<u32>(start.y), bitcast<u32>(start.y));
    secondWords = array<u32, 8>(bitcast<u32>(end.x), bitcast<u32>(start.x),
      bitcast<u32>(end.x), bitcast<u32>(start.x), bitcast<u32>(end.y), bitcast<u32>(start.y),
      bitcast<u32>(end.y), bitcast<u32>(start.y));
    if (origin) {
      // dot(point, end-start) keeps cancellation before any endpoint translation or division.
      firstWords[2] = 0u; firstWords[3] = 0u; firstWords[6] = 0u; firstWords[7] = 0u;
    }
  }
  var lows: array<u32, 8>;
  var highs: array<u32, 8>;
  var exponents: array<i32, 8>;
  var minimumExponent = 100000;
  var maximumExponent = -100000;
  for (var term = 0u; term < 8u; term++) {
    let firstBits = firstWords[term];
    let secondBits = secondWords[term];
    if ((firstBits & 0x7fffffffu) == 0u || (secondBits & 0x7fffffffu) == 0u) { continue; }
    let firstPower = (firstBits >> 23u) & 255u;
    let secondPower = (secondBits >> 23u) & 255u;
    let firstFraction = firstBits & 0x7fffffu;
    let secondFraction = secondBits & 0x7fffffu;
    let product = multiply24(select(firstFraction | 0x800000u, firstFraction, firstPower == 0u),
      select(secondFraction | 0x800000u, secondFraction, secondPower == 0u));
    lows[term] = product.x;
    highs[term] = product.y;
    exponents[term] = select(i32(firstPower) - 150, -149, firstPower == 0u) +
      select(i32(secondPower) - 150, -149, secondPower == 0u);
    minimumExponent = min(minimumExponent, exponents[term]);
    maximumExponent = max(maximumExponent, exponents[term]);
  }
  if (minimumExponent > maximumExponent) { return PlanarDistanceValue(0.0, 0); }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return approximate; }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var term = 0u; term < 8u; term++) {
    if (lows[term] == 0u && highs[term] == 0u) { continue; }
    let shift = u32(exponents[term] - minimumExponent);
    let subtract = select((term & 1u) != 0u, (term & 3u) == 1u || (term & 3u) == 2u, projection);
    if ((((firstWords[term] ^ secondWords[term]) >> 31u) != 0u) != subtract) { accumulateShifted(&negative, lows[term], highs[term], shift); }
    else { accumulateShifted(&positive, lows[term], highs[term], shift); }
  }
  var reverse = false;
  for (var slot = 8u; slot > 0u; slot--) {
    if (positive[slot - 1u] != negative[slot - 1u]) {
      reverse = positive[slot - 1u] < negative[slot - 1u]; break;
    }
  }
  var magnitude: array<u32, 8>;
  var borrow = 0u;
  for (var slot = 0u; slot < 8u; slot++) {
    let larger = select(positive[slot], negative[slot], reverse);
    let smaller = select(negative[slot], positive[slot], reverse);
    let difference = larger - smaller;
    magnitude[slot] = difference - borrow;
    borrow = select(0u, 1u, larger < smaller || difference < borrow);
  }
  var result = PlanarDistanceValue(0.0, 0);
  for (var slot = 8u; slot > 0u; slot--) {
    result = addPlanarDistanceValues(result,
      getPlanarDistanceValue(f32(magnitude[slot - 1u]), minimumExponent + i32(slot - 1u) * 32));
  }
  if (projection) {
    return PlanarDistanceValue(select(result.significand, -result.significand, reverse), result.exponent);
  }
  // Six products above give cross(end-start, point-start), the reverse of our convention.
  return PlanarDistanceValue(select(-result.significand, result.significand, reverse), result.exponent);
}
fn nearestPointSegmentCross(point: vec2f, start: vec2f, end: vec2f,
    fromStart: PlanarDistanceVector, direction: PlanarDistanceVector) -> PlanarDistanceValue {
  return nearestOriginalSegmentProduct(point, start, end, nearestCrossProduct(fromStart, direction), false, false);
}
fn nearestPointSegmentProjection(point: vec2f, start: vec2f, end: vec2f,
    direction: PlanarDistanceVector) -> PlanarDistanceValue {
  return nearestOriginalSegmentProduct(point, start, end,
    dotPlanarDistanceVectors(getPlanarDistanceVector(point, start), direction), true, false);
}
fn interpolateNearestSegment(start: vec2f, direction: PlanarDistanceVector, fraction: PlanarDistanceValue) -> vec2f {
  return vec2f(convertPlanarDistanceValue(addPlanarDistanceValues(getPlanarDistanceValue(start.x, 0), multiplyPlanarDistanceValues(direction.x, fraction))),
    convertPlanarDistanceValue(addPlanarDistanceValues(getPlanarDistanceValue(start.y, 0), multiplyPlanarDistanceValues(direction.y, fraction))));
}
// Choose the construction with the smallest coordinate magnitudes before addition. Near a
// distant road the perpendicular form is best; far from a nearby road an endpoint is best.
fn nearestProjectedCoordinate(query: f32, start: f32, end: f32,
    perpendicular: PlanarDistanceValue, fromStart: PlanarDistanceValue, fromEnd: PlanarDistanceValue,
    originFirst: PlanarDistanceValue, originSecond: PlanarDistanceValue, lengthSq: PlanarDistanceValue) -> f32 {
  if (start == end) { return start; }
  var result = addPlanarDistanceValues(getPlanarDistanceValue(query, 0), perpendicular);
  var cost = abs(query) + abs(convertPlanarDistanceValue(perpendicular));
  let startCost = abs(start) + abs(convertPlanarDistanceValue(fromStart));
  if (startCost < cost) {
    result = addPlanarDistanceValues(getPlanarDistanceValue(start, 0), fromStart); cost = startCost;
  }
  let endCost = abs(end) + abs(convertPlanarDistanceValue(fromEnd));
  if (endCost < cost) {
    result = addPlanarDistanceValues(getPlanarDistanceValue(end, 0), fromEnd); cost = endCost;
  }
  // Form the origin-based numerator BEFORE division. Dividing a projection into an endpoint
  // fraction and then subtracting the endpoint can erase a small or exactly-zero coordinate.
  let originNumerator = addPlanarDistanceValues(originFirst, originSecond);
  let originCostValue = addPlanarDistanceValues(
    PlanarDistanceValue(abs(originFirst.significand), originFirst.exponent),
    PlanarDistanceValue(abs(originSecond.significand), originSecond.exponent));
  let originCost = convertPlanarDistanceValue(getPlanarDistanceValue(
    originCostValue.significand / lengthSq.significand, originCostValue.exponent - lengthSq.exponent));
  if (originCost < cost) {
    result = getPlanarDistanceValue(originNumerator.significand / lengthSq.significand,
      originNumerator.exponent - lengthSq.exponent);
  }
  return convertPlanarDistanceValue(result);
}
fn closestPointOnSegment(p: vec2f, first: vec2f, second: vec2f) -> vec2f {
  let reverse = first.x > second.x || (first.x == second.x && first.y > second.y);
  let a = select(first, second, reverse); let b = select(second, first, reverse);
  let direction = getPlanarDistanceVector(b, a);
  let lengthSq = dotPlanarDistanceVectors(direction, direction);
  let projection = nearestPointSegmentProjection(p, a, b, direction);
  if (lengthSq.significand == 0.0 || projection.significand <= 0.0) { return a; }
  let endProjection = negatePlanarDistanceValue(nearestPointSegmentProjection(p, b, a, getPlanarDistanceVector(a, b)));
  if (endProjection.significand >= 0.0) { return b; }
  // Construct the perpendicular displacement near p, preserving the determinant residual
  // instead of cancelling an almost full segment displacement against a distant endpoint.
  let cross = nearestPointSegmentCross(p, a, b, getPlanarDistanceVector(p, a), direction);
  let fraction = getPlanarDistanceValue(cross.significand / lengthSq.significand, cross.exponent - lengthSq.exponent);
  let startFraction = getPlanarDistanceValue(projection.significand / lengthSq.significand, projection.exponent - lengthSq.exponent);
  let endFraction = getPlanarDistanceValue(endProjection.significand / lengthSq.significand, endProjection.exponent - lengthSq.exponent);
  let originProjection = nearestOriginalSegmentProduct(p, a, b,
    dotPlanarDistanceVectors(getPlanarDistanceVector(p, vec2f(0.0)), direction), true, true);
  let originCross = nearestPointSegmentCross(vec2f(0.0), a, b,
    getPlanarDistanceVector(vec2f(0.0), a), direction);
  return vec2f(
    nearestProjectedCoordinate(p.x, a.x, b.x, negatePlanarDistanceValue(multiplyPlanarDistanceValues(direction.y, fraction)),
      multiplyPlanarDistanceValues(direction.x, startFraction), multiplyPlanarDistanceValues(direction.x, endFraction),
      multiplyPlanarDistanceValues(direction.x, originProjection),
      negatePlanarDistanceValue(multiplyPlanarDistanceValues(direction.y, originCross)), lengthSq),
    nearestProjectedCoordinate(p.y, a.y, b.y, multiplyPlanarDistanceValues(direction.x, fraction),
      multiplyPlanarDistanceValues(direction.y, startFraction), multiplyPlanarDistanceValues(direction.y, endFraction),
      multiplyPlanarDistanceValues(direction.y, originProjection),
      multiplyPlanarDistanceValues(direction.x, originCross), lengthSq));
}
fn pointSegmentDistanceSq(p: vec2f, first: vec2f, second: vec2f) -> f32 {
  // Canonical endpoints give geometrically identical reversed edges identical ranks, including
  // the rounded direction length and projection classification for fractional coordinates.
  let reverse = first.x > second.x || (first.x == second.x && first.y > second.y);
  let a = select(first, second, reverse); let b = select(second, first, reverse);
  let direction = getPlanarDistanceVector(b, a);
  let fromStart = getPlanarDistanceVector(p, a);
  let lengthSq = dotPlanarDistanceVectors(direction, direction);
  if (lengthSq.significand == 0.0 || dotPlanarDistanceVectors(fromStart, direction).significand <= 0.0) {
    return rankPlanarSquaredDistance(dotPlanarDistanceVectors(fromStart, fromStart));
  }
  let fromEnd = getPlanarDistanceVector(p, b);
  if (dotPlanarDistanceVectors(fromEnd, direction).significand >= 0.0) { return rankPlanarSquaredDistance(dotPlanarDistanceVectors(fromEnd, fromEnd)); }
  let cross = nearestPointSegmentCross(p, a, b, fromStart, direction);
  return rankPlanarSquaredDistance(getPlanarDistanceValue(cross.significand * cross.significand / lengthSq.significand, 2 * cross.exponent - lengthSq.exponent));
}
fn segmentPairDistanceSq(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> f32 {
  if (a.x == b.x && a.y == b.y) { return pointSegmentDistanceSq(a, c, d); }
  if (c.x == d.x && c.y == d.y) { return pointSegmentDistanceSq(c, a, b); }
  if (segmentsIntersect(a, b, c, d)) { return 0.0; }
  return minimumNearestDistance(
    minimumNearestDistance(pointSegmentDistanceSq(a, c, d), pointSegmentDistanceSq(b, c, d)),
    minimumNearestDistance(pointSegmentDistanceSq(c, a, b), pointSegmentDistanceSq(d, a, b))
  );
}
// The point of segment c-d nearest to segment a-b (the crossing point when they cross).
fn segmentFoot(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> vec2f {
  if (c.x == d.x && c.y == d.y) { return c; }
  if (a.x == b.x && a.y == b.y) { return closestPointOnSegment(a, c, d); }
  let ab = getPlanarDistanceVector(b, a);
  let cd = getPlanarDistanceVector(d, c);
  let denominator = nearestCrossProduct(cd, ab);
  if (denominator.significand != 0.0 && segmentsIntersect(a, b, c, d)) {
    let numerator = nearestCrossProduct(getPlanarDistanceVector(a, c), ab);
    return interpolateNearestSegment(c, cd, getPlanarDistanceValue(numerator.significand / denominator.significand, numerator.exponent - denominator.exponent));
  }
  var best = closestPointOnSegment(a, c, d);
  var bestSq = pointSegmentDistanceSq(a, c, d);
  let second = closestPointOnSegment(b, c, d);
  let secondSq = pointSegmentDistanceSq(b, c, d);
  if (nearestDistanceLess(secondSq, bestSq)) { best = second; bestSq = secondSq; }
  let thirdSq = pointSegmentDistanceSq(c, a, b);
  if (nearestDistanceLess(thirdSq, bestSq)) { best = c; bestSq = thirdSq; }
  if (nearestDistanceLess(pointSegmentDistanceSq(d, a, b), bestSq)) { best = d; }
  return best;
}
`,p=`${d}
${t}
fn unwrapLongitude(x: f32, reference: f32) -> f32 {
  return x + 360.0 * round((reference - x) / 360.0);
}
fn wrapLongitude(x: f32) -> f32 {
  return x - 360.0 * round(x / 360.0);
}
struct AlignedEdges { b: vec2f, c: vec2f, d: vec2f, overlaps: bool }
// Edges a-b and c-d with b, c and d shifted by multiples of 360 degrees so that b is within 180 of
// a, c within 180 of a and d within 180 of c, and c-d on the copy that overlaps a-b in longitude.
// Coordinates that need no shift are returned unchanged.
fn alignEdges(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> AlignedEdges {
  let alignedB = vec2f(unwrapLongitude(b.x, a.x), b.y);
  var alignedC = vec2f(unwrapLongitude(c.x, a.x), c.y);
  var alignedD = vec2f(unwrapLongitude(d.x, alignedC.x), d.y);
  let low = min(a.x, alignedB.x);
  let high = max(a.x, alignedB.x);
  var overlaps = max(alignedC.x, alignedD.x) >= low && min(alignedC.x, alignedD.x) <= high;
  if (!overlaps) {
    let shift = select(360.0, -360.0, alignedC.x > a.x);
    alignedC.x = alignedC.x + shift;
    alignedD.x = alignedD.x + shift;
    overlaps = max(alignedC.x, alignedD.x) >= low && min(alignedC.x, alignedD.x) <= high;
  }
  return AlignedEdges(alignedB, alignedC, alignedD, overlaps);
}
fn edgesIntersect(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> bool {
  let edges = alignEdges(a, b, c, d);
  return edges.overlaps && segmentsIntersect(a, edges.b, edges.c, edges.d);
}
fn closestPointOnSegment(p: vec2f, a: vec2f, b: vec2f) -> vec2f {
  let fraction = geodesicSegmentFraction(p, a, b);
  if (fraction <= 0.0) { return a; }
  if (fraction >= 1.0) { return b; }
  let foot = a + vec2f(geodesicWrapLongitudeDelta(b.x - a.x), b.y - a.y) * fraction;
  return vec2f(wrapLongitude(foot.x), foot.y);
}
// Central angle from p to the segment a-b.
fn pointSegmentDistanceSq(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  return geodesicSegmentDistance(p, a, b, geodesicSegmentFraction(p, a, b), 1.0);
}
fn segmentPairDistanceSq(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> f32 {
  if (a.x == b.x && a.y == b.y) { return pointSegmentDistanceSq(a, c, d); }
  if (c.x == d.x && c.y == d.y) { return pointSegmentDistanceSq(c, a, b); }
  if (edgesIntersect(a, b, c, d)) { return 0.0; }
  return min(
    min(pointSegmentDistanceSq(a, c, d), pointSegmentDistanceSq(b, c, d)),
    min(pointSegmentDistanceSq(c, a, b), pointSegmentDistanceSq(d, a, b))
  );
}
// The point of segment c-d nearest to segment a-b (the crossing point when they cross).
fn segmentFoot(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> vec2f {
  if (c.x == d.x && c.y == d.y) { return c; }
  if (a.x == b.x && a.y == b.y) { return closestPointOnSegment(a, c, d); }
  let edges = alignEdges(a, b, c, d);
  if (edges.overlaps) {
    let ab = edges.b - a;
    let cd = edges.d - edges.c;
    let denominator = crossProduct(cd, ab);
    if (denominator != 0.0 && segmentsIntersect(a, edges.b, edges.c, edges.d)) {
      let crossing = edges.c + cd * clamp(crossProduct(a - edges.c, ab) / denominator, 0.0, 1.0);
      return vec2f(wrapLongitude(crossing.x), crossing.y);
    }
  }
  var best = closestPointOnSegment(a, c, d);
  var bestAngle = geodesicCentralAngle(a, best);
  let second = closestPointOnSegment(b, c, d);
  let secondAngle = geodesicCentralAngle(b, second);
  if (secondAngle < bestAngle) { best = second; bestAngle = secondAngle; }
  let thirdAngle = pointSegmentDistanceSq(c, a, b);
  if (thirdAngle < bestAngle) { best = c; bestAngle = thirdAngle; }
  if (pointSegmentDistanceSq(d, a, b) < bestAngle) { best = d; }
  return best;
}
`;function m(e){let t=e.prefix,i=t.toUpperCase(),{kind:a}=e,o=`f`,s=`f + 1u`,c=`r`,l=`r + 1u`,u=`vec2f(${t}Positions[${t}PositionsOffset + i * 2u], ${t}Positions[${t}PositionsOffset + i * 2u + 1u])`;if(a===`segments`)c=`2u * r`,l=`2u * r + 2u`,u=`select(
    vec2f(${t}Ends[${t}EndsOffset + (i >> 1u) * 2u], ${t}Ends[${t}EndsOffset + (i >> 1u) * 2u + 1u]),
    vec2f(${t}Starts[${t}StartsOffset + (i >> 1u) * 2u], ${t}Starts[${t}StartsOffset + (i >> 1u) * 2u + 1u]),
    (i & 1u) == 0u)`;else if(a===`lines`){let n=e.packedRingOffsetsBase===void 0?`${t}LineOffsets[${t}LineOffsetsOffset`:`${t}FeatureOffsets[${t}FeatureOffsetsOffset + ${e.packedRingOffsetsBase}u`;c=`${n} + r]`,l=`min(${n} + r + 1u], ${i}_VERTEX_COUNT)`}else if(a===`polygons`){o=`${t}FeatureRings[${t}FeatureRingsOffset + f * 2u]`,s=`${t}FeatureRings[${t}FeatureRingsOffset + f * 2u + 1u]`;let n=e.packedRingOffsetsBase===void 0?`${t}RingOffsets[${t}RingOffsetsOffset`:`${t}FeatureRings[${t}FeatureRingsOffset + ${e.packedRingOffsetsBase}u`;c=`${n} + r]`,l=`min(${n} + r + 1u], ${i}_VERTEX_COUNT)`}let d=a===`polygons`?`
fn ${t}Contains(q: vec2f, f: u32) -> bool {
  var inside = false;
  ${n(e,`f`,`a`,`b`,`if ((a.y > q.y) != (b.y > q.y)) {
      let side = orientSide(a, b, q);
      if ((b.y > a.y && side > 0) || (b.y < a.y && side < 0)) { inside = !inside; }
    }`)}
  return inside;
}`:``;return e.partCount!==void 0&&(o=`${t}FeatureOffsets[${t}FeatureOffsetsOffset + f]`,s=`${t}FeatureOffsets[${t}FeatureOffsetsOffset + f + 1u]`),`
${a===`points`?``:`const ${i}_VERTEX_COUNT: u32 = ${e.vertexCount}u;`}
fn ${t}RingStart(f: u32) -> u32 { ${e.partCount===void 0?``:`if (${o} > ${s} || ${s} > ${e.partCount}u) { return 0u; }`} return ${o}; }
fn ${t}RingEnd(f: u32) -> u32 { ${e.partCount===void 0?``:`if (${o} > ${s} || ${s} > ${e.partCount}u) { return 0u; }`} return ${s}; }
fn ${t}RingVertexStart(r: u32) -> u32 { return ${c}; }
fn ${t}RingVertexEnd(r: u32) -> u32 { return ${l}; }
fn ${t}Vertex(i: u32) -> vec2f { return ${u}; }
// (x, y, valid): first finite vertex of the first usable ring; valid is 0 for an empty feature.
fn ${t}First(f: u32) -> vec3f {
  for (var r = ${t}RingStart(f); r < ${t}RingEnd(f); r++) {
    let vs = ${t}RingVertexStart(r);
    let ve = ${t}RingVertexEnd(r);
    if (ve > vs && ve - vs >= ${r(a)}u) {
      let v = ${t}Vertex(vs);
      return vec3f(v, select(0.0, 1.0, isFiniteValue(v.x) && isFiniteValue(v.y)));
    }
  }
  return vec3f(0.0);
}${d}
`}function h(e,t,r=!1){let i=t.kind===`points`?`NO_SEGMENT`:t.kind===`segments`?`0u`:`rvs + rk`,a=n(t,`rowF`,`ra`,`rb`,`let distanceSq = segmentPairDistanceSq(qa, qb, ra, rb);
      if (nearestDistanceLess(distanceSq, result.distanceSq)) {
        result.distanceSq = distanceSq;
        let points = nearestSegmentPoints(qa, qb, ra, rb, distanceSq);
        result.foot = points.featurePoint;
        result.queryFoot = points.queryPoint;
        result.segment = ${i};
        if (distanceSq == 0.0) { return result; }
      }`),o=n(e,`rowQ`,`qa`,`qb`,a),s=e.kind===`polygons`?`
  if (bitcast<u32>(result.distanceSq) != 0u) {
    ${n(t,`rowF`,`containedStart`,`containedEnd`,`if (qContains(containedStart, rowQ)) { return PairResult(0.0, containedStart, NO_SEGMENT, containedStart); }`)}
  }`:``;return`
struct NearestSegmentPoints { queryPoint: vec2f, featurePoint: vec2f }
// Select ONE endpoint/projection candidate, including its mate. Two independent calls
// to segmentFoot can choose opposite ends of parallel/overlapping edges on a tie.
fn nearestSegmentPoints(a: vec2f, b: vec2f, c: vec2f, d: vec2f, distance: f32) -> NearestSegmentPoints {
  if (distance == 0.0) {
    // A point query/feature already supplies an exactly shared coordinate. Projecting it
    // from a distant segment endpoint can move it through float32 cancellation.
    if (a.x == b.x && a.y == b.y) { return NearestSegmentPoints(a, a); }
    if (c.x == d.x && c.y == d.y) { return NearestSegmentPoints(c, c); }
    // Preserve an existing shared endpoint for touching/overlapping edges too. These
    // metric-aware tests work for both planar ranks and wrapped great-circle angles.
    if (pointSegmentDistanceSq(a, c, d) == 0.0) { return NearestSegmentPoints(a, a); }
    if (pointSegmentDistanceSq(b, c, d) == 0.0) { return NearestSegmentPoints(b, b); }
    if (pointSegmentDistanceSq(c, a, b) == 0.0) { return NearestSegmentPoints(c, c); }
    if (pointSegmentDistanceSq(d, a, b) == 0.0) { return NearestSegmentPoints(d, d); }
    let crossing = segmentFoot(a, b, c, d);
    return NearestSegmentPoints(crossing, crossing);
  }
  var result = NearestSegmentPoints(a, closestPointOnSegment(a, c, d));
  var best = pointSegmentDistanceSq(a, c, d);
  let second = pointSegmentDistanceSq(b, c, d);
  if (nearestDistanceLess(second, best)) {
    result = NearestSegmentPoints(b, closestPointOnSegment(b, c, d)); best = second;
  }
  let third = pointSegmentDistanceSq(c, a, b);
  if (nearestDistanceLess(third, best)) {
    result = NearestSegmentPoints(closestPointOnSegment(c, a, b), c); best = third;
  }
  if (nearestDistanceLess(pointSegmentDistanceSq(d, a, b), best)) {
    result = NearestSegmentPoints(closestPointOnSegment(d, a, b), d);
  }
  return result;
}
struct PairResult { distanceSq: f32, foot: vec2f, segment: u32, queryFoot: vec2f }
fn pairResult(rowQ: u32, rowF: u32) -> PairResult {
  var result = PairResult(NEAREST_NO_DISTANCE, vec2f(0.0), NO_SEGMENT, vec2f(0.0));
  ${o}${t.kind===`polygons`?`
  if (bitcast<u32>(result.distanceSq) != 0u) {
    ${n(e,`rowQ`,`containedStart`,`containedEnd`,`if (rContains(containedStart, rowF)) { return PairResult(0.0, containedStart, NO_SEGMENT, containedStart); }`)}
  }`:``}${s}
  return result;
}
${r?``:`
fn pairWithinRadius(rowQ: u32, rowF: u32, radius: f32) -> bool {
  ${n(e,`rowQ`,`qa`,`qb`,n(t,`rowF`,`ra`,`rb`,`if (segmentWithinDistance(qa, qb, ra, rb, radius)) { return true; }`))}
  ${e.kind===`polygons`?n(t,`rowF`,`a`,`b`,`if (qContains(a, rowQ)) { return true; }`):``}
  ${t.kind===`polygons`?n(e,`rowQ`,`a`,`b`,`if (rContains(a, rowF)) { return true; }`):``}
  return false;
}`}
`}var g=`
fn boxLowerAngle(
  nodeMinimum: vec2f, nodeMaximum: vec2f, queryMinimum: vec2f, queryMaximum: vec2f
) -> f32 {
  let latitudeGap = max(max(nodeMinimum.y - queryMaximum.y, queryMinimum.y - nodeMaximum.y), 0.0);
  var longitudeGap = 0.0;
  if (nodeMaximum.x - nodeMinimum.x < 180.0 && queryMaximum.x - queryMinimum.x < 180.0) {
    let direct = max(nodeMinimum.x - queryMaximum.x, queryMinimum.x - nodeMaximum.x);
    let around = 360.0 - (max(nodeMaximum.x, queryMaximum.x) - min(nodeMinimum.x, queryMinimum.x));
    longitudeGap = max(min(direct, around), 0.0);
  }
  let farLatitude = max(
    max(abs(nodeMinimum.y), abs(nodeMaximum.y)),
    max(abs(queryMinimum.y), abs(queryMaximum.y))
  );
  let cosine = geodesicCosLatitude(farLatitude);
  let sinHalfLatitude = sin(0.5 * latitudeGap * GEODESIC_DEGREES_TO_RADIANS);
  let sinHalfLongitude = sin(0.5 * longitudeGap * GEODESIC_DEGREES_TO_RADIANS);
  let term = sinHalfLatitude * sinHalfLatitude + cosine * cosine * sinHalfLongitude * sinHalfLongitude;
  return 2.0 * asin(sqrt(clamp(term, 0.0, 1.0)));
}`;function _(t){let{neighborCount:n,capacity:i}=t,a=i>64,o=e(`topk`,`header + 3u`),s=e=>a?o.readRow(e):`listRow[${e}]`,c=e=>a?o.readDistance(e):`listDistance[${e}]`,l=(e,t)=>a?o.writeRow(e,t):`listRow[${e}] = ${t};`,u=(e,t)=>a?o.writeDistance(e,t):`listDistance[${e}] = ${t};`,d=3+2*i;return{declarations:`
const DISPATCH_WORD: u32 = ${t.dispatchWord}u;
const K: u32 = ${n}u;
const CAPACITY: u32 = ${i}u;
const STRIDE: u32 = ${d}u;
const FEATURE_COUNT: u32 = ${t.featureCount}u;
const INTERNAL_NODE_COUNT: u32 = ${t.internalNodeCount}u;
const STACK_SIZE: u32 = ${t.stackSize}u;
${t.scratchChunk?`const CURSOR_WORD: u32 = ${t.scratchChunk.cursorWord}u;`:``}
const BOUND_SLACK: f32 = 1.000001;
${t.greatCircle?g:``}
// ${t.greatCircle?`Central-angle lower bound`:`Squared-distance rank`} from the query box to a node box, or NEAREST_NO_DISTANCE for an empty node.
fn boxLower(node: u32, queryMinimum: vec2f, queryMaximum: vec2f) -> f32 {
  let base = nodeDataOffset + node * 5u;
  let nodeMinimum = vec2f(bitcast<f32>(nodeData[base]), bitcast<f32>(nodeData[base + 1u]));
  let nodeMaximum = vec2f(bitcast<f32>(nodeData[base + 2u]), bitcast<f32>(nodeData[base + 3u]));
  if (nodeMinimum.x > nodeMaximum.x || nodeMinimum.y > nodeMaximum.y) { return NEAREST_NO_DISTANCE; }
  ${t.greatCircle?`return boxLowerAngle(nodeMinimum, nodeMaximum, queryMinimum, queryMaximum);`:`var gap = PlanarDistanceVector(PlanarDistanceValue(0.0, 0), PlanarDistanceValue(0.0, 0));
  if (nodeMinimum.x > queryMaximum.x) { gap.x = getPlanarDistanceDifference(nodeMinimum.x, queryMaximum.x); }
  else if (queryMinimum.x > nodeMaximum.x) { gap.x = getPlanarDistanceDifference(queryMinimum.x, nodeMaximum.x); }
  if (nodeMinimum.y > queryMaximum.y) { gap.y = getPlanarDistanceDifference(nodeMinimum.y, queryMaximum.y); }
  else if (queryMinimum.y > nodeMaximum.y) { gap.y = getPlanarDistanceDifference(queryMinimum.y, nodeMaximum.y); }
  return rankPlanarSquaredDistance(dotPlanarDistanceVectors(gap, gap));`}
}`,body:`let CHUNK_FIRST_ROW = topk[topkOffset + DISPATCH_WORD];
  let CHUNK_QUERY_COUNT = topk[topkOffset + DISPATCH_WORD + 1u];
  ${t.scratchChunk?t.queryOrder?`let position = topk[topkOffset + CURSOR_WORD] + index;
  if (position >= CHUNK_QUERY_COUNT) { return; }
  let localQuery = queryOrder[queryOrderOffset + position] - CHUNK_FIRST_ROW;
  let row = CHUNK_FIRST_ROW + localQuery;
  let header = topkOffset + index * STRIDE;`:`let localQuery = topk[topkOffset + CURSOR_WORD] + index;
  if (localQuery >= CHUNK_QUERY_COUNT) { return; }
  let row = CHUNK_FIRST_ROW + localQuery;
  let header = topkOffset + index * STRIDE;`:t.queryOrder?`if (index >= CHUNK_QUERY_COUNT) { return; }
  let localQuery = queryOrder[queryOrderOffset + index] - CHUNK_FIRST_ROW;
  let row = CHUNK_FIRST_ROW + localQuery;
  let header = topkOffset + row * STRIDE;`:`if (index >= CHUNK_QUERY_COUNT) { return; }
  let localQuery = index;
  let row = CHUNK_FIRST_ROW + index;
  let header = topkOffset + row * STRIDE;`}
  var bound = bitcast<f32>(topk[header + 2u]);
  ${t.greatCircle?``:`let radius = bound;
  if (radius >= 0.0) { bound = encodeNearestDistance(radius); }
  let radiusRank = bound;`}
  topk[header] = 0u;
  topk[header + 1u] = 0u;
  if (bitcast<u32>(bound) == bitcast<u32>(NEAREST_INVALID_DISTANCE) ||
      bitcast<u32>(bound) > bitcast<u32>(NEAREST_NO_DISTANCE)) { return; }
  var queryMinimum = vec2f(FLOAT32_MAXIMUM);
  var queryMaximum = vec2f(-FLOAT32_MAXIMUM);
  for (var qRing = qRingStart(localQuery); qRing < qRingEnd(localQuery); qRing++) {
    let vertexStart = qRingVertexStart(qRing);
    let vertexEnd = qRingVertexEnd(qRing);
    if (vertexEnd <= vertexStart || vertexEnd - vertexStart < ${r(t.queryKind)}u) { continue; }
    for (var vertex = vertexStart; vertex < vertexEnd; vertex++) {
      let position = qVertex(vertex);
      if (isFiniteValue(position.x) && isFiniteValue(position.y)) {
        queryMinimum = min(queryMinimum, position);
        queryMaximum = max(queryMaximum, position);
      }
    }
  }
  if (queryMinimum.x > queryMaximum.x) { return; }

  ${a?``:`var listDistance: array<f32, ${i}>;\n  var listRow: array<u32, ${i}>;`}
  var count = 0u;
  var droppedMinimum = NEAREST_NO_DISTANCE;
  var stackNode: array<u32, ${t.stackSize}>;
  var stackLower: array<f32, ${t.stackSize}>;
  var top = 0u;
  let rootLower = boxLower(0u, queryMinimum, queryMaximum);
  if (nearestDistanceLess(rootLower, NEAREST_NO_DISTANCE)) {
    stackNode[0] = 0u;
    stackLower[0] = rootLower;
    top = 1u;
  }
  loop {
    if (top == 0u) { break; }
    top = top - 1u;
    let node = stackNode[top];
    let limit = widenNearestDistanceBound(bound);
    if (!nearestDistanceAtMost(stackLower[top], limit)) { continue; }
    if (node < INTERNAL_NODE_COUNT) {
      let first = node * 2u + 1u;
      let second = first + 1u;
      let firstLower = boxLower(first, queryMinimum, queryMaximum);
      let secondLower = boxLower(second, queryMinimum, queryMaximum);
      let firstUsable = nearestDistanceLess(firstLower, NEAREST_NO_DISTANCE) && nearestDistanceAtMost(firstLower, limit);
      let secondUsable = nearestDistanceLess(secondLower, NEAREST_NO_DISTANCE) && nearestDistanceAtMost(secondLower, limit);
      // Push the farther child first so the nearer one is popped first.
      if (firstUsable && secondUsable && top + 2u <= STACK_SIZE) {
        if (nearestDistanceAtMost(firstLower, secondLower)) {
          stackNode[top] = second; stackLower[top] = secondLower;
          stackNode[top + 1u] = first; stackLower[top + 1u] = firstLower;
        } else {
          stackNode[top] = first; stackLower[top] = firstLower;
          stackNode[top + 1u] = second; stackLower[top + 1u] = secondLower;
        }
        top = top + 2u;
      } else if (firstUsable && top + 1u <= STACK_SIZE) {
        stackNode[top] = first; stackLower[top] = firstLower;
        top = top + 1u;
      } else if (secondUsable && top + 1u <= STACK_SIZE) {
        stackNode[top] = second; stackLower[top] = secondLower;
        top = top + 1u;
      }
      continue;
    }
    let featureRow = nodeData[nodeDataOffset + node * 5u + 4u];
    if (featureRow >= FEATURE_COUNT) { continue; }
    ${t.filter?`let queryFilter = nodeDataOffset + ${t.filter.queryBase}u + row * 2u;
    let featureFilter = nodeDataOffset + ${t.filter.featureBase}u + featureRow * 2u;
    ${t.filter.exclusive?`if (nodeData[queryFilter] == nodeData[featureFilter]) { continue; }`:``}
    ${t.filter.onAttribute?`if (nodeData[queryFilter + 1u] != nodeData[featureFilter + 1u]) { continue; }`:``}`:``}
    var candidate = pairResult(localQuery, featureRow).distanceSq;
    ${t.greatCircle?``:`
    let radiusWord = bitcast<u32>(radiusRank);
    if (radiusWord < bitcast<u32>(NEAREST_NO_DISTANCE) &&
        nearestRadiusNeedsCertification(candidate, radiusRank)) {
      if (!pairWithinRadius(localQuery, featureRow, radius)) { continue; }
      candidate = minimumNearestDistance(candidate, radiusRank);
    }`}
    if (!nearestDistanceLess(candidate, NEAREST_NO_DISTANCE) || !nearestDistanceAtMost(candidate, bound)) { continue; }
    // Find the slot of (candidate, featureRow) in the ordered list.
    var position = count;
    loop {
      if (position == 0u) { break; }
      let previousDistance = ${c(`position - 1u`)};
      if (nearestDistanceLess(previousDistance, candidate) || (previousDistance == candidate && ${s(`position - 1u`)} < featureRow)) { break; }
      position = position - 1u;
    }
    if (position >= CAPACITY) {
      droppedMinimum = minimumNearestDistance(droppedMinimum, candidate);
      continue;
    }
    var last = count;
    if (count == CAPACITY) {
      droppedMinimum = minimumNearestDistance(droppedMinimum, ${c(`CAPACITY - 1u`)});
      last = CAPACITY - 1u;
    }
    var slot = last;
    loop {
      if (slot <= position) { break; }
      ${u(`slot`,c(`slot - 1u`))}
      ${l(`slot`,s(`slot - 1u`))}
      slot = slot - 1u;
    }
    ${u(`position`,`candidate`)}
    ${l(`position`,`featureRow`)}
    count = min(count + 1u, CAPACITY);
    // Beyond k, keep only rows tied with the k-th distance.
    loop {
      if (count > K && nearestDistanceLess(${c(`K - 1u`)}, ${c(`count - 1u`)})) { count = count - 1u; } else { break; }
    }
    if (count >= K) { bound = minimumNearestDistance(bound, ${c(`K - 1u`)}); }
  }
  var overflowFlag = 0u;
  if (${t.ties===`all`?`true`:`CAPACITY > K`} && count >= K && nearestDistanceAtMost(droppedMinimum, ${c(`K - 1u`)})) { overflowFlag = 1u; }
  ${a?``:`for (var slot = 0u; slot < count; slot++) {
    topk[header + 3u + slot * 2u] = listRow[slot];
    topk[header + 4u + slot * 2u] = bitcast<u32>(listDistance[slot]);
  }`}
  topk[header] = count;
  topk[header + 1u] = overflowFlag;`}}export{h as a,l as c,p as i,f as n,m as o,u as r,_ as s,g as t};