import{t as e}from"./scaled-planar-distance-wgsl-BTfGg91B.js";var t=`
${`
${e}
const INTERVAL_DIGITS: u32 = 32u;
const INTERVAL_SCRATCH_DIGITS: u32 = 64u;
alias IntervalDigits = array<u32, INTERVAL_DIGITS>;
alias IntervalScratchDigits = array<u32, INTERVAL_SCRATCH_DIGITS>;
struct IntervalNumber {
  digits: IntervalDigits,
  first: i32,
  count: u32,
  negative: u32,
}
struct IntervalPoint {
  x: IntervalNumber,
  y: IntervalNumber,
}

fn getIntervalDigit(value: IntervalNumber, place: i32) -> u32 {
  let offset = place - value.first;
  if (offset < 0 || offset >= i32(value.count)) { return 0u; }
  var digits = value.digits;
  return digits[u32(offset)];
}

fn packIntervalNumber(
  digits: ptr<function, IntervalScratchDigits>, first: i32, count: u32, negative: u32
) -> IntervalNumber {
  var end = count;
  loop {
    if (end == 0u) { return IntervalNumber(); }
    if ((*digits)[end - 1u] != 0u) { break; }
    end -= 1u;
  }
  var start = end - min(end, INTERVAL_DIGITS);
  while ((*digits)[start] == 0u) { start += 1u; }
  let digitCount = end - start;
  var packed: IntervalDigits;
  for (var index = 0u; index < digitCount; index++) {
    packed[index] = (*digits)[start + index];
  }
  return IntervalNumber(packed, first + i32(start), digitCount, negative);
}

// Convert integer significand * 2^exponent, including subnormal float encodings.
fn getIntervalInteger(significand: u32, exponent: i32, negative: u32) -> IntervalNumber {
  let shift = u32(exponent & 15);
  var digits: IntervalScratchDigits;
  let lower = (significand & 0xffffu) << shift;
  let upper = ((significand >> 16u) << shift) | (lower >> 16u);
  digits[0] = lower & 0xffffu;
  digits[1] = upper & 0xffffu;
  digits[2] = upper >> 16u;
  return packIntervalNumber(&digits, (exponent - i32(shift)) / 16, 3u, negative);
}
fn getIntervalNumber(value: f32, exponent: i32) -> IntervalNumber {
  let bits = bitcast<u32>(value);
  let biased = (bits >> 23u) & 255u;
  if (biased == 255u) { return IntervalNumber(); }
  let significand = (bits & 0x7fffffu) | select(0x800000u, 0u, biased == 0u);
  return getIntervalInteger(significand, exponent + i32(max(1u, biased)) - 150, bits >> 31u);
}
fn negateIntervalNumber(value: IntervalNumber) -> IntervalNumber {
  var result = value;
  if (result.count != 0u) { result.negative ^= 1u; }
  return result;
}
fn compareIntervalMagnitudes(first: IntervalNumber, second: IntervalNumber) -> i32 {
  if (first.count == 0u) { return select(-1, 0, second.count == 0u); }
  if (second.count == 0u) { return 1; }
  let firstEnd = first.first + i32(first.count);
  let secondEnd = second.first + i32(second.count);
  if (firstEnd != secondEnd) { return select(-1, 1, firstEnd > secondEnd); }
  let start = min(first.first, second.first);
  for (var place = firstEnd - 1; place >= start; place--) {
    let left = getIntervalDigit(first, place);
    let right = getIntervalDigit(second, place);
    if (left != right) { return select(-1, 1, left > right); }
  }
  return 0;
}
fn addIntervalNumbers(first: IntervalNumber, second: IntervalNumber) -> IntervalNumber {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let subtract = first.negative != second.negative;
  var larger = first;
  var smaller = second;
  if (subtract && compareIntervalMagnitudes(first, second) < 0) {
    larger = second;
    smaller = first;
  }
  let end = max(first.first + i32(first.count), second.first + i32(second.count));
  // Leave one extra digit for the final carry. The scratch also holds full-width products.
  let start = max(min(first.first, second.first), end - i32(INTERVAL_SCRATCH_DIGITS - 1u));
  var digits: IntervalScratchDigits;
  var carry = 0u;
  let count = u32(end - start);
  for (var index = 0u; index < count; index++) {
    let place = start + i32(index);
    let left = getIntervalDigit(larger, place);
    let right = getIntervalDigit(smaller, place);
    if (subtract) {
      let subtrahend = right + carry;
      digits[index] = (left - subtrahend) & 0xffffu;
      carry = select(0u, 1u, left < subtrahend);
    } else {
      let sum = left + right + carry;
      digits[index] = sum & 0xffffu;
      carry = sum >> 16u;
    }
  }
  digits[count] = carry;
  return packIntervalNumber(&digits, start, count + 1u, larger.negative);
}
fn subtractIntervalNumbers(first: IntervalNumber, second: IntervalNumber) -> IntervalNumber {
  return addIntervalNumbers(first, negateIntervalNumber(second));
}
fn multiplyIntervalNumbers(first: IntervalNumber, second: IntervalNumber) -> IntervalNumber {
  if (first.count == 0u || second.count == 0u) { return IntervalNumber(); }
  var left = first.digits;
  var right = second.digits;
  var digits: IntervalScratchDigits;
  for (var firstIndex = 0u; firstIndex < first.count; firstIndex++) {
    let multiplier = left[firstIndex];
    if (multiplier == 0u) { continue; }
    var carry = 0u;
    for (var secondIndex = 0u; secondIndex < second.count; secondIndex++) {
      let place = firstIndex + secondIndex;
      // 65535^2 + 65535 + 65535 == 0xffffffff: every partial fits u32.
      let total = multiplier * right[secondIndex] + digits[place] + carry;
      digits[place] = total & 0xffffu;
      carry = total >> 16u;
    }
    digits[firstIndex + second.count] = carry;
  }
  return packIntervalNumber(&digits, first.first + second.first, first.count + second.count,
    first.negative ^ second.negative);
}
fn getIntervalPoint(point: vec2<f32>) -> IntervalPoint {
  return IntervalPoint(getIntervalNumber(point.x, 0), getIntervalNumber(point.y, 0));
}
fn addIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalPoint {
  return IntervalPoint(addIntervalNumbers(first.x, second.x), addIntervalNumbers(first.y, second.y));
}
fn subtractIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalPoint {
  return IntervalPoint(subtractIntervalNumbers(first.x, second.x), subtractIntervalNumbers(first.y, second.y));
}
fn scaleIntervalPoint(point: IntervalPoint, factor: IntervalNumber) -> IntervalPoint {
  return IntervalPoint(multiplyIntervalNumbers(point.x, factor), multiplyIntervalNumbers(point.y, factor));
}
fn dotIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalNumber {
  return addIntervalNumbers(multiplyIntervalNumbers(first.x, second.x), multiplyIntervalNumbers(first.y, second.y));
}
fn crossIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalNumber {
  return subtractIntervalNumbers(multiplyIntervalNumbers(first.x, second.y), multiplyIntervalNumbers(first.y, second.x));
}
fn squareIntervalNumber(value: IntervalNumber) -> IntervalNumber {
  return multiplyIntervalNumbers(value, value);
}

// Round to the nearest 24-bit significand (ties to even), without materializing its exponent.
fn scaleIntervalNumber(value: IntervalNumber) -> PlanarDistanceValue {
  if (value.count == 0u) { return PlanarDistanceValue(0.0, 0); }
  let top = value.first + i32(value.count) - 1;
  let upper = getIntervalDigit(value, top);
  let middle = getIntervalDigit(value, top - 1);
  let lower = getIntervalDigit(value, top - 2);
  let shift = countLeadingZeros(upper) - 16u;
  let leading = (upper << (shift + 16u)) | (middle << shift) | (lower >> (16u - shift));
  var significand = leading >> 8u;
  if ((leading & 255u) == 128u) {
    var sticky = (lower & ((1u << (16u - shift)) - 1u)) != 0u;
    for (var place = top - 3; place >= value.first && !sticky; place--) {
      sticky = getIntervalDigit(value, place) != 0u;
    }
    if (sticky || (significand & 1u) != 0u) { significand += 1u; }
  } else if ((leading & 255u) > 128u) {
    significand += 1u;
  }
  let magnitude = f32(significand) * 5.960464477539063e-8;
  return getPlanarDistanceValue(select(magnitude, -magnitude, value.negative != 0u),
    top * 16 + i32(16u - shift));
}
fn sqrtIntervalNumber(value: IntervalNumber) -> PlanarDistanceValue {
  let scaled = scaleIntervalNumber(value);
  let odd = scaled.exponent & 1;
  return getPlanarDistanceValue(sqrt(scaled.significand * select(1.0, 2.0, odd != 0)),
    (scaled.exponent - odd) / 2);
}
fn divideIntervalScales(numerator: PlanarDistanceValue, denominator: PlanarDistanceValue) -> PlanarDistanceValue {
  return getPlanarDistanceValue(numerator.significand / denominator.significand,
    numerator.exponent - denominator.exponent);
}
fn addIntervalClock(base: IntervalNumber, local: PlanarDistanceValue) -> f32 {
  let sum = addIntervalNumbers(base, getIntervalNumber(local.significand, local.exponent));
  if (sum.negative != 0u) {
    return -convertPlanarDistanceValue(scaleIntervalNumber(negateIntervalNumber(sum)));
  }
  return convertPlanarDistanceValue(scaleIntervalNumber(sum));
}
`}
struct TrajectoryCircleInterval {
  hit: u32,
  startOutside: u32,
  endOutside: u32,
  closestAtEnd: u32,
  enter: PlanarDistanceValue,
  exit: PlanarDistanceValue,
  closest: PlanarDistanceValue,
  duration: PlanarDistanceValue,
  minimum: PlanarDistanceValue,
}
// Fourth powers enter the recursion quadratic. Keep them away from the f32 exponent limits.
const CIRCLE_LARGE_EXTENT: f32 = 1073741824.0; // 2^30
const CIRCLE_SMALL_EXTENT: f32 = 9.313225746154785e-10; // 2^-30
// A ratio of 2^12 makes the squared radius no larger than a float32 ULP at the squared extent.
const CIRCLE_CANCELLATION_RATIO: f32 = 4096.0;
fn getTrajectoryIntervalExtent(value: vec2<f32>) -> f32 {
  return max(abs(value.x), abs(value.y));
}
fn isTrajectoryIntervalFinite(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
fn isTrajectoryRadiusAmbiguous(radiusResidual: f32, radiusSquared: f32) -> bool {
  // Subtracting the rounded squared radius from the rounded norm can erase a nonzero residual.
  return abs(radiusResidual) <= 4.76837158203125e-7 * radiusSquared;
}
fn isTrajectoryDiscriminantAmbiguous(discriminant: f32, squaredLinear: f32, scaledOffset: f32) -> bool {
  // Use the size of the cancelling terms rather than the size of their rounded difference.
  // This includes a rounded zero, where a miss or a narrow chord could look like tangency.
  let magnitude = max(abs(squaredLinear), abs(scaledOffset));
  return !isTrajectoryIntervalFinite(discriminant) ||
    abs(discriminant) <= 4.76837158203125e-7 * magnitude;
}
fn needsTrajectoryCircleRecovery(extent: f32, motion: f32, radius: f32) -> bool {
  // A long chord loses the transverse term in the quadratic discriminant. Very large/small
  // exponents can lose even its individual squares. Tiny motion can disappear in endpoint sums.
  return extent > CIRCLE_LARGE_EXTENT ||
    (extent > 0.0 && extent < CIRCLE_SMALL_EXTENT) ||
    radius > 1.152921504606847e+18 ||
    (radius > 0.0 && (radius < 8.673617379884035e-19 || extent >= CIRCLE_CANCELLATION_RATIO * radius)) ||
    (radius == 0.0 && extent >= CIRCLE_CANCELLATION_RATIO) ||
    (motion > 0.0 && motion < 9.5367431640625e-7 * extent);
}

// sqrt(square) - |along| or its negation, from the exact signed difference of squares.
// The caller tells us which of these two nonnegative differences it needs.
fn getTrajectoryChordDifference(
  differenceOfSquares: IntervalNumber, along: PlanarDistanceValue, halfChord: PlanarDistanceValue
) -> PlanarDistanceValue {
  if (differenceOfSquares.count == 0u) { return PlanarDistanceValue(0.0, 0); }
  var magnitude = scaleIntervalNumber(differenceOfSquares);
  magnitude.significand = abs(magnitude.significand);
  return divideIntervalScales(magnitude, addPlanarDistanceValues(along, halfChord));
}

// Geometry is expressed in numerator coordinates (actual position * denominator). On the line
// through start and end, use q = dot(position, end-start) as the along-track coordinate. The
// closed chord is [-h,h], where h^2 = r^2*denominator^2*|end-start|^2 - cross^2. The sign of h^2
// and the endpoint tests are decided before rounding either the projection or the square root.
// The time scale is span / |end-start|^2. Keep its exponent until multiplying by a chord length.
fn recoverTrajectoryCircle(
  start: IntervalPoint, end: IntervalPoint, denominator: IntervalNumber,
  radius: f32, span: IntervalNumber
) -> TrajectoryCircleInterval {
  var result: TrajectoryCircleInterval;
  let step = subtractIntervalPoints(end, start);
  let stepSquared = dotIntervalPoints(step, step);
  let radiusSquared = squareIntervalNumber(multiplyIntervalNumbers(getIntervalNumber(radius, 0), denominator));
  let startSquared = dotIntervalPoints(start, start);
  let endSquared = dotIntervalPoints(end, end);
  result.startOutside = select(0u, 1u, compareIntervalMagnitudes(startSquared, radiusSquared) > 0);
  result.endOutside = select(0u, 1u, compareIntervalMagnitudes(endSquared, radiusSquared) > 0);
  let timeSpan = scaleIntervalNumber(span);
  let positionScale = scaleIntervalNumber(denominator);
  if (stepSquared.count == 0u) {
    if (result.startOutside == 0u) {
      result.hit = 1u;
      result.exit = timeSpan;
      result.duration = timeSpan;
      result.minimum = divideIntervalScales(sqrtIntervalNumber(startSquared), positionScale);
    }
    return result;
  }
  let alongStart = dotIntervalPoints(start, step);
  let alongEnd = dotIntervalPoints(end, step);
  if ((result.startOutside != 0u && alongStart.negative == 0u) ||
      (result.endOutside != 0u && alongEnd.negative != 0u)) {
    return result;
  }
  let cross = crossIntervalPoints(start, step);
  let halfChordSquared = subtractIntervalNumbers(multiplyIntervalNumbers(radiusSquared, stepSquared),
    squareIntervalNumber(cross));
  if (halfChordSquared.negative != 0u) { return result; }
  result.hit = 1u;
  let timeScale = divideIntervalScales(timeSpan, scaleIntervalNumber(stepSquared));
  if (alongStart.negative == 0u) {
    result.minimum = divideIntervalScales(sqrtIntervalNumber(startSquared), positionScale);
  } else if (alongEnd.negative != 0u || alongEnd.count == 0u) {
    result.closestAtEnd = 1u;
    result.closest = timeSpan;
    result.minimum = divideIntervalScales(sqrtIntervalNumber(endSquared), positionScale);
  } else {
    var perpendicular = scaleIntervalNumber(cross);
    perpendicular.significand = abs(perpendicular.significand);
    result.minimum = divideIntervalScales(perpendicular,
      multiplyPlanarDistanceValues(sqrtIntervalNumber(stepSquared), positionScale));
    result.closest = multiplyPlanarDistanceValues(timeScale, scaleIntervalNumber(negateIntervalNumber(alongStart)));
  }
  if (result.startOutside == 0u && result.endOutside == 0u) {
    result.duration = timeSpan;
    result.exit = timeSpan;
    return result;
  }

  let halfChord = sqrtIntervalNumber(halfChordSquared);
  var startMagnitude = scaleIntervalNumber(alongStart);
  startMagnitude.significand = abs(startMagnitude.significand);
  // h^2 - q^2 = (r^2*denominator^2 - |position|^2) * |step|^2. This avoids
  // subtracting rounded projections when a root and an endpoint nearly coincide.
  let startDifference = multiplyIntervalNumbers(subtractIntervalNumbers(radiusSquared, startSquared), stepSquared);
  if (result.startOutside != 0u) {
    result.enter = multiplyPlanarDistanceValues(timeScale,
      getTrajectoryChordDifference(startDifference, startMagnitude, halfChord));
  }
  var exitFromStart = addPlanarDistanceValues(halfChord, startMagnitude);
  if (alongStart.negative == 0u) {
    exitFromStart = getTrajectoryChordDifference(startDifference, startMagnitude, halfChord);
  }
  result.exit = timeSpan;
  if (result.endOutside != 0u) {
    result.exit = multiplyPlanarDistanceValues(timeScale, exitFromStart);
  }
  if (result.startOutside == 0u) {
    result.duration = result.exit;
  } else if (result.endOutside != 0u) {
    result.duration = multiplyPlanarDistanceValues(timeScale,
      getPlanarDistanceValue(halfChord.significand, halfChord.exponent + 1));
  } else {
    var endMagnitude = scaleIntervalNumber(alongEnd);
    endMagnitude.significand = abs(endMagnitude.significand);
    var width = addPlanarDistanceValues(halfChord, endMagnitude);
    if (alongEnd.negative != 0u) {
      let endDifference = multiplyIntervalNumbers(subtractIntervalNumbers(radiusSquared, endSquared), stepSquared);
      width = getTrajectoryChordDifference(endDifference, endMagnitude, halfChord);
    }
    result.duration = multiplyPlanarDistanceValues(timeScale, width);
  }
  return result;
}
`;function n(e){return e?`
fn getIntervalTimestampWords(row: u32) -> vec2<u32> {
  return vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
}
fn intervalTimestampPrecedes(first: u32, second: u32) -> bool {
  return timeWordsCompare(getIntervalTimestampWords(first), getIntervalTimestampWords(second)) < 0;
}
fn isIntervalTimestampFinite(row: u32) -> bool { return true; }
`:`
fn getIntervalTimestampKey(row: u32) -> u32 {
  let bits = bitcast<u32>(timestamps[timestampsOffset + row]);
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn intervalTimestampPrecedes(first: u32, second: u32) -> bool {
  return getIntervalTimestampKey(first) < getIntervalTimestampKey(second);
}
fn isIntervalTimestampFinite(row: u32) -> bool {
  return (bitcast<u32>(timestamps[timestampsOffset + row]) & 0x7f800000u) != 0x7f800000u;
}
`}function r(e,t=`getTimeWords`){return e===`words`?`
fn isWideTrajectoryTimeFinite(row: u32) -> bool { return true; }
fn getWideTrajectoryTimeDifference(first: u32, second: u32) -> IntervalNumber {
  let left = ${t}(first);
  let right = ${t}(second);
  let forward = timeWordsCompare(left, right) >= 0;
  let words = select(timeWordsSubtract(right, left), timeWordsSubtract(left, right), forward);
  let negative = select(1u, 0u, forward);
  return addIntervalNumbers(getIntervalInteger(words.x, 0, negative), getIntervalInteger(words.y, 32, negative));
}
`:`
fn isWideTrajectoryTimeFinite(row: u32) -> bool {
  return isTrajectoryIntervalFinite(timestamps[timestampsOffset + row])${e===`double-single`?` && isTrajectoryIntervalFinite(timestampsLow[timestampsLowOffset + row])`:``};
}
fn getWideTrajectoryTimeDifference(first: u32, second: u32) -> IntervalNumber {
  let high = subtractIntervalNumbers(getIntervalNumber(timestamps[timestampsOffset + first], 0),
    getIntervalNumber(timestamps[timestampsOffset + second], 0));
  ${e===`double-single`?`let low = subtractIntervalNumbers(getIntervalNumber(timestampsLow[timestampsLowOffset + first], 0),
    getIntervalNumber(timestampsLow[timestampsLowOffset + second], 0));
  return addIntervalNumbers(high, low);`:`return high;`}
}
`}var i=`
fn getOverlapPositionNumerator(row: u32, boundary: u32) -> IntervalPoint {
  // End weights are measured directly between timestamp rows. Do not form 1 - fraction
  // or subtract two rebased offsets to obtain the shorter remaining time.
  let remaining = getWideTrajectoryTimeDifference(row + 1u, boundary);
  let elapsed = getWideTrajectoryTimeDifference(boundary, row);
  return addIntervalPoints(scaleIntervalPoint(getIntervalPoint(getPosition(row)), remaining),
    scaleIntervalPoint(getIntervalPoint(getPosition(row + 1u)), elapsed));
}
fn getOverlapSeparation(
  low: u32, high: u32, boundary: u32, lowSpan: IntervalNumber, highSpan: IntervalNumber
) -> IntervalPoint {
  return subtractIntervalPoints(scaleIntervalPoint(getOverlapPositionNumerator(high, boundary), lowSpan),
    scaleIntervalPoint(getOverlapPositionNumerator(low, boundary), highSpan));
}
`;export{t as i,n,r,i as t};