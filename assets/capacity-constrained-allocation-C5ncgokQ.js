import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,I as n,M as r,N as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as m}from"./wgsl-common-BKrfDSni.js";import{d as h,o as g,s as _,u as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as y}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{n as b}from"./define-run-CmSjKmXo.js";import{M as x,N as S}from"./pointer-overlay-BrluZLp7.js";import{s as C}from"./access-D1nF2LEq.js";import{vd as w}from"./entry-preview-BpX85BBF.js";var T=`capacity-constrained-allocation`,E=262144,D=2**-126,O=2**50,k=2**100,A=2**100;function j(e,t=.001,n=new Float32Array(2)){return l(T,`stepSize`,e,D,k),l(T,`relativeTolerance`,t,0,1),i(T,`target`,n,2),n[0]=e,n[1]=t,n}var M=`
${y}
const MASS_DIGIT_COUNT: u32 = 34u;
const MASS_SHARD_COUNT: u32 = 16u;
const MASS_DIGITS_PER_GROUP: u32 = 544u;
const MASS_DIGIT_MASK: u32 = 0xffu;
const FLOAT_FRACTION_MASK: u32 = 0x7fffffu;
const FLOAT_IMPLICIT_BIT: u32 = 0x800000u;
const FLOAT_EXPONENT_MASK: u32 = 0xffu;
const MASS_BALANCE_DENOMINATOR: u32 = 50000u;
alias AllocationMass = array<u32, MASS_DIGIT_COUNT>;

fn getAllocationMassShift(bits: u32) -> u32 {
  return max((bits >> 23u) & FLOAT_EXPONENT_MASK, 1u) - 1u;
}

fn getAllocationSignificand(bits: u32) -> u32 {
  let implicitBit = select(0u, FLOAT_IMPLICIT_BIT, (bits & 0x7f800000u) != 0u);
  return (bits & FLOAT_FRACTION_MASK) | implicitBit;
}

fn getAllocationMass(bits: u32) -> AllocationMass {
  var mass: AllocationMass;
  let shift = getAllocationMassShift(bits);
  let firstDigit = shift / 8u;
  let packedDigits = getAllocationSignificand(bits) << (shift % 8u);
  for (var digit = 0u; digit < 4u; digit++) {
    mass[firstDigit + digit] = (packedDigits >> (digit * 8u)) & MASS_DIGIT_MASK;
  }
  return mass;
}

fn addAllocationMass(first: AllocationMass, second: AllocationMass) -> AllocationMass {
  var result: AllocationMass;
  var carry = 0u;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let sum = first[digit] + second[digit] + carry;
    result[digit] = sum & MASS_DIGIT_MASK;
    carry = sum >> 8u;
  }
  return result;
}

fn compareAllocationMass(first: AllocationMass, second: AllocationMass) -> i32 {
  for (var remaining = MASS_DIGIT_COUNT; remaining > 0u; remaining--) {
    let digit = remaining - 1u;
    if (first[digit] != second[digit]) {
      return select(-1, 1, first[digit] > second[digit]);
    }
  }
  return 0;
}

// first must be at least second.
fn subtractAllocationMass(first: AllocationMass, second: AllocationMass) -> AllocationMass {
  var result: AllocationMass;
  var borrow = 0u;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let difference = first[digit] - second[digit] - borrow;
    result[digit] = difference & MASS_DIGIT_MASK;
    borrow = difference >> 31u;
  }
  return result;
}

// floor(mass / 50000) implements the decimal 2e-5 total-balance tolerance exactly.
fn getAllocationBalanceThreshold(mass: AllocationMass) -> AllocationMass {
  var result: AllocationMass;
  var remainder = 0u;
  for (var remaining = MASS_DIGIT_COUNT; remaining > 0u; remaining--) {
    let digit = remaining - 1u;
    let dividend = (remainder << 8u) | mass[digit];
    result[digit] = dividend / MASS_BALANCE_DENOMINATOR;
    remainder = dividend % MASS_BALANCE_DENOMINATOR;
  }
  return result;
}

// floor(mass * tolerance) in mass units. The tolerance is a binary32 value in [0, 1].
// Three extra digits cover its up-to-24-bit integer significand before the right shift.
fn getAllocationErrorThreshold(mass: AllocationMass, toleranceBits: u32) -> AllocationMass {
  var result: AllocationMass;
  let significand = getAllocationSignificand(toleranceBits);
  if (significand == 0u) { return result; }
  const PRODUCT_DIGIT_COUNT: u32 = 37u;
  var product: array<u32, PRODUCT_DIGIT_COUNT>;
  var carry = 0u;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let value = mass[digit] * significand + carry;
    product[digit] = value & MASS_DIGIT_MASK;
    carry = value >> 8u;
  }
  for (var digit = 0u; digit < 3u; digit++) {
    product[MASS_DIGIT_COUNT + digit] = (carry >> (digit * 8u)) & MASS_DIGIT_MASK;
  }
  let shift = 149u - getAllocationMassShift(toleranceBits);
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let source = digit + shift / 8u;
    if (source >= PRODUCT_DIGIT_COUNT) { break; }
    var pair = product[source];
    if (source + 1u < PRODUCT_DIGIT_COUNT) { pair |= product[source + 1u] << 8u; }
    result[digit] = (pair >> (shift % 8u)) & MASS_DIGIT_MASK;
  }
  return result;
}

fn getAllocationMassDigit(mass: AllocationMass, digit: u32) -> u32 {
  if (digit >= MASS_DIGIT_COUNT) { return 0u; }
  return mass[digit];
}

// Round the exact integer to a 24-bit significand, retaining a separate exponent.
fn scaleAllocationMass(mass: AllocationMass) -> PlanarDistanceValue {
  var remaining = MASS_DIGIT_COUNT;
  while (remaining > 0u) {
    if (mass[remaining - 1u] != 0u) { break; }
    remaining--;
  }
  if (remaining == 0u) { return PlanarDistanceValue(0.0, 0); }
  let highestDigit = remaining - 1u;
  var highestBit = highestDigit * 8u + firstLeadingBit(mass[highestDigit]);
  let shift = max(highestBit, 23u) - 23u;
  let firstDigit = shift / 8u;
  let offset = shift % 8u;
  let window = getAllocationMassDigit(mass, firstDigit) |
    (getAllocationMassDigit(mass, firstDigit + 1u) << 8u) |
    (getAllocationMassDigit(mass, firstDigit + 2u) << 16u) |
    (getAllocationMassDigit(mass, firstDigit + 3u) << 24u);
  var significand = ((window >> offset) & 0xffffffu) << (23u - min(highestBit, 23u));
  if (shift > 0u) {
    let guardBit = shift - 1u;
    let guardDigit = guardBit / 8u;
    let guardMask = 1u << (guardBit % 8u);
    let guard = (mass[guardDigit] & guardMask) != 0u;
    var sticky = (mass[guardDigit] & (guardMask - 1u)) != 0u;
    for (var digit = 0u; digit < guardDigit; digit++) {
      sticky = sticky || mass[digit] != 0u;
    }
    significand += u32(guard && (sticky || (significand & 1u) != 0u));
    if (significand == 0x1000000u) {
      significand >>= 1u;
      highestBit++;
    }
  }
  return PlanarDistanceValue(
    bitcast<f32>(0x3f000000u | (significand & FLOAT_FRACTION_MASK)),
    i32(highestBit) - 148
  );
}

// Encode the result directly to keep subnormals and to saturate overflow to IEEE infinity.
fn encodeAllocationValue(value: PlanarDistanceValue) -> u32 {
  if (value.significand == 0.0) { return 0u; }
  let bits = bitcast<u32>(value.significand);
  let sign = bits & 0x80000000u;
  let biasedExponent = value.exponent + 126;
  if (biasedExponent > 254) { return sign | 0x7f800000u; }
  let fraction = bits & FLOAT_FRACTION_MASK;
  if (biasedExponent > 0) { return sign | (u32(biasedExponent) << 23u) | fraction; }
  let shift = 1 - biasedExponent;
  if (shift > 24) { return sign; }
  let significand = fraction | FLOAT_IMPLICIT_BIT;
  let halfway = 1u << u32(shift - 1);
  let rounded = (significand >> u32(shift)) +
    u32((significand & halfway) != 0u &&
      ((significand & (halfway - 1u)) != 0u || ((significand >> u32(shift)) & 1u) != 0u));
  return sign | rounded;
}

fn decodeAllocationValue(bits: u32) -> PlanarDistanceValue {
  let significand = getAllocationSignificand(bits);
  if (significand == 0u) { return PlanarDistanceValue(0.0, 0); }
  let highestBit = firstLeadingBit(significand);
  let fraction = (significand << (23u - highestBit)) & FLOAT_FRACTION_MASK;
  let signedFraction = bitcast<f32>((bits & 0x80000000u) | 0x3f000000u | fraction);
  return PlanarDistanceValue(signedFraction, i32(getAllocationMassShift(bits) + highestBit) - 148);
}

fn getAllocationErrorBits(error: AllocationMass, capacityBits: u32) -> u32 {
  // Divide by the 24-bit capacity significand with 48 extra fractional bits. Stream only
  // the retained bits, guard and sticky bit instead of rereading a local quotient table.
  const FRACTION_DIGITS: u32 = 6u;
  const QUOTIENT_DIGITS: u32 = MASS_DIGIT_COUNT + FRACTION_DIGITS;
  let denominator = getAllocationSignificand(capacityBits);
  let quotientScale = getAllocationMassShift(capacityBits) + FRACTION_DIGITS * 8u;
  var remainder = 0u;
  var exponentField = 0u;
  var discardedBits = 0u;
  var significand = 0u;
  var guard = false;
  var sticky = false;
  for (var remaining = QUOTIENT_DIGITS; remaining > 0u; remaining--) {
    let digit = remaining - 1u;
    var source = 0u;
    if (digit >= FRACTION_DIGITS) { source = error[digit - FRACTION_DIGITS]; }
    let dividend = (remainder << 8u) | source;
    let divided = dividend / denominator;
    remainder = dividend % denominator;
    let digitBit = digit * 8u;
    if (discardedBits == 0u) {
      if (divided == 0u) { continue; }
      let highestBit = digitBit + firstLeadingBit(divided);
      if (highestBit > quotientScale + 127u) { return 0x7f800000u; }
      // Every nonzero integer quotient has at least 25 bits, so the discard count is positive.
      if (highestBit + 126u >= quotientScale) {
        exponentField = highestBit + 127u - quotientScale;
        discardedBits = highestBit - 23u;
      } else {
        // Subnormals round directly on the 2^-149 grid.
        discardedBits = quotientScale - 149u;
        if (discardedBits > highestBit + 1u) { return 0u; }
      }
    }
    if (digitBit >= discardedBits) {
      significand |= divided << (digitBit - discardedBits);
    } else {
      let lowBitCount = discardedBits - digitBit;
      if (lowBitCount <= 8u) {
        significand |= divided >> lowBitCount;
        let guardMask = 1u << (lowBitCount - 1u);
        guard = (divided & guardMask) != 0u;
        sticky = (divided & (guardMask - 1u)) != 0u;
      } else {
        sticky = sticky || divided != 0u;
      }
    }
  }
  sticky = sticky || remainder != 0u;
  let rounded = significand + u32(guard && (sticky || (significand & 1u) != 0u));
  if (exponentField == 0u) { return rounded; }
  // A rounding carry can advance the exponent, including into infinity.
  return (exponentField << 23u) + rounded - FLOAT_IMPLICIT_BIT;
}
`,N=`
fn accumulateAllocationMass(group: u32, point: u32, bits: u32) {
  let shift = getAllocationMassShift(bits);
  let packedDigits = getAllocationSignificand(bits) << (shift % 8u);
  let shard = point % MASS_SHARD_COUNT;
  let first = massBinsOffset + group * MASS_DIGITS_PER_GROUP + shard * MASS_DIGIT_COUNT + shift / 8u;
  for (var digit = 0u; digit < 4u; digit++) {
    let contribution = (packedDigits >> (digit * 8u)) & MASS_DIGIT_MASK;
    if (contribution != 0u) { atomicAdd(&massBins[first + digit], contribution); }
  }
}

fn foldAllocationMass(group: u32) -> AllocationMass {
  var mass: AllocationMass;
  var carry = 0u;
  let first = massBinsOffset + group * MASS_DIGITS_PER_GROUP;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    var sum = carry;
    for (var shard = 0u; shard < MASS_SHARD_COUNT; shard++) {
      sum += atomicLoad(&massBins[first + shard * MASS_DIGIT_COUNT + digit]);
    }
    mass[digit] = sum & MASS_DIGIT_MASK;
    carry = sum >> 8u;
  }
  return mass;
}
`,P=`
// Each signed base-2^16 digit accumulates at most ten terms before carries. 432 bits in
// units of 2^-298 cover the admitted coordinates (|coordinate| <= 2^50) and any finite weight.
const POWER_DIGIT_COUNT: u32 = 27u;
alias AllocationPower = array<i32, POWER_DIGIT_COUNT>;

fn addAllocationPowerProduct(
  digits: ptr<function, AllocationPower>, first: u32, second: u32, doubleShift: u32, sign: i32
) {
  let firstSignificand = getAllocationSignificand(first);
  let secondSignificand = getAllocationSignificand(second);
  if (firstSignificand == 0u || secondSignificand == 0u) { return; }
  // Multiply two 24-bit significands exactly using 12-bit halves.
  let firstLow = firstSignificand & 0xfffu;
  let firstHigh = firstSignificand >> 12u;
  let secondLow = secondSignificand & 0xfffu;
  let secondHigh = secondSignificand >> 12u;
  let middle = firstHigh * secondLow + firstLow * secondHigh;
  let lower = firstLow * secondLow + ((middle & 0xfffu) << 12u);
  let upper = firstHigh * secondHigh + (middle >> 12u) + (lower >> 24u);
  let lowWord = (lower & 0xffffffu) | (upper << 24u);
  let pieces = vec3u(lowWord & 0xffffu, lowWord >> 16u, upper >> 8u);
  let shift = getAllocationMassShift(first) + getAllocationMassShift(second) + doubleShift;
  let firstDigit = shift / 16u;
  let offset = shift % 16u;
  let signedTerm = select(sign, -sign, ((first ^ second) >> 31u) != 0u);
  for (var piece = 0u; piece < 3u; piece++) {
    let packed = pieces[piece] << offset;
    (*digits)[firstDigit + piece] += signedTerm * i32(packed & 0xffffu);
    (*digits)[firstDigit + piece + 1u] += signedTerm * i32(packed >> 16u);
  }
}

fn isExactAllocationPowerLower(
  position: vec2u, site: vec2u, bestSite: vec2u, weight: u32, bestWeight: u32
) -> bool {
  var digits: AllocationPower;
  // Candidate minus incumbent after expanding the squares and canceling the point squares.
  for (var axis = 0u; axis < 2u; axis++) {
    if (site[axis] == bestSite[axis]) { continue; }
    addAllocationPowerProduct(&digits, site[axis], site[axis], 0u, 1);
    addAllocationPowerProduct(&digits, bestSite[axis], bestSite[axis], 0u, -1);
    addAllocationPowerProduct(&digits, position[axis], site[axis], 1u, -1);
    addAllocationPowerProduct(&digits, position[axis], bestSite[axis], 1u, 1);
  }
  addAllocationPowerProduct(&digits, bestWeight, 0x3f800000u, 0u, 1);
  addAllocationPowerProduct(&digits, weight, 0x3f800000u, 0u, -1);
  var carry = 0;
  for (var digit = 0u; digit < POWER_DIGIT_COUNT; digit++) {
    carry = (digits[digit] + carry) >> 16u;
  }
  // Arithmetic shifts propagate the sign through the top digit. A tie keeps the earlier site.
  return carry < 0;
}

fn getAllocationPowerDifference(first: vec2u, second: vec2u) -> PlanarDistanceVector {
  return PlanarDistanceVector(
    addPlanarDistanceValues(decodeAllocationValue(first.x), negatePlanarDistanceValue(decodeAllocationValue(second.x))),
    addPlanarDistanceValues(decodeAllocationValue(first.y), negatePlanarDistanceValue(decodeAllocationValue(second.y)))
  );
}

fn getAllocationNonzeroExponent(value: PlanarDistanceValue) -> i32 {
  return select(-1024, value.exponent, value.significand != 0.0);
}

fn getAllocationPowerAxisExponent(
  siteDifference: PlanarDistanceValue, fromSite: PlanarDistanceValue, fromBest: PlanarDistanceValue
) -> i32 {
  return getAllocationNonzeroExponent(siteDifference) +
    max(getAllocationNonzeroExponent(fromSite), getAllocationNonzeroExponent(fromBest));
}

fn isAllocationPowerLower(
  position: vec2u, site: vec2u, bestSite: vec2u, weight: u32, bestWeight: u32
) -> bool {
  if (all(site == bestSite) && weight == bestWeight) { return false; }
  let siteDifference = getAllocationPowerDifference(bestSite, site);
  let fromSite = getAllocationPowerDifference(position, site);
  let fromBest = getAllocationPowerDifference(position, bestSite);
  let pointSum = PlanarDistanceVector(
    addPlanarDistanceValues(fromSite.x, fromBest.x), addPlanarDistanceValues(fromSite.y, fromBest.y)
  );
  let weightDifference = addPlanarDistanceValues(
    decodeAllocationValue(bestWeight), negatePlanarDistanceValue(decodeAllocationValue(weight))
  );
  let costDifference = addPlanarDistanceValues(
    dotPlanarDistanceVectors(siteDifference, pointSum), weightDifference
  );
  let scaleExponent = max(getAllocationNonzeroExponent(weightDifference), max(
    getAllocationPowerAxisExponent(siteDifference.x, fromSite.x, fromBest.x),
    getAllocationPowerAxisExponent(siteDifference.y, fromSite.y, fromBest.y)
  ));
  // Each scaled difference has relative error at most one binary32 ulp. Bounding each
  // product by the sum of its two absolute terms also covers cancellation in pointSum.
  // The two products, weight difference and final additions together cost less than
  // 2^(scaleExponent - 16) in absolute error, including alignment and exponent rounding.
  if (costDifference.significand != 0.0 && costDifference.exponent > scaleExponent - 16) {
    return costDifference.significand < 0.0;
  }
  return isExactAllocationPowerLower(position, site, bestSite, weight, bestWeight);
}
`,F=`GPUCapacityConstrainedAllocation`,I=64,L=39,R=`
const VALID: u32 = 0u;
const CONVERGED: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const MAXIMUM_RELATIVE_ERROR: u32 = 3u;
const ANCHOR_FACILITY: u32 = 4u;
const TOTAL_CAPACITY: u32 = 5u;

// Store non-finite float32 sentinels as words; WGSL constant evaluation rejects them as floats.
const POSITIVE_INFINITY_BITS: u32 = 0x7f800000u;
const NEGATIVE_INFINITY_BITS: u32 = 0xff800000u;
const QUIET_NAN_BITS: u32 = 0x7fc00000u;
const MISSING_FACILITY: u32 = 0xffffffffu;
`,z=`
fn readGroupedAllocationMass(facility: u32) -> AllocationMass {
  var mass: AllocationMass;
  let first = groupedMassOffset + facility * MASS_DIGIT_COUNT;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    mass[digit] = groupedMass[first + digit];
  }
  return mass;
}
`,B=`
fn readTotalAllocationCapacity() -> AllocationMass {
  var mass: AllocationMass;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    mass[digit] = state[stateOffset + TOTAL_CAPACITY + digit];
  }
  return mass;
}
`,V=`
${m}
fn validPosition(position: vec2f) -> bool {
  let limit = ${v(O)};
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2f(limit));
}
fn validMass(mass: f32) -> bool {
  let magnitudeBits = bitcast<u32>(mass) & 0x7fffffffu;
  return magnitudeBits == 0u || (
    isFiniteValue(mass) && mass >= ${v(D)} &&
    mass <= ${v(A)}
  );
}
`,H=`
let stepSize = bitcast<f32>(parameterBits[parameterBitsOffset]);
let tolerance = parameterBits[parameterBitsOffset + 1u];
let validTolerance = tolerance <= 0x3f800000u || tolerance == 0x80000000u;
let validParameters = isFiniteValue(stepSize) && validTolerance &&
  stepSize >= ${v(D)} &&
  stepSize <= ${v(k)};
var valid = validParameters;
var totalCapacity: AllocationMass;
var anchor = MISSING_FACILITY;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let coordinateOffset = facilityPositionsOffset + facility * 2u;
  let position = vec2f(facilityPositions[coordinateOffset], facilityPositions[coordinateOffset + 1u]);
  let capacity = capacities[capacitiesOffset + facility];
  let usableCapacity = validMass(capacity);
  valid = valid && validPosition(position) && usableCapacity;
  let enabled = usableCapacity && capacity > 0.0;
  if (enabled) {
    if (anchor == MISSING_FACILITY) { anchor = facility; }
    totalCapacity = addAllocationMass(totalCapacity, getAllocationMass(bitcast<u32>(capacity)));
  }
  weightBits[weightBitsOffset + facility] = select(NEGATIVE_INFINITY_BITS, 0u, enabled);
}
state[stateOffset + VALID] = u32(valid && anchor != MISSING_FACILITY);
state[stateOffset + CONVERGED] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + MAXIMUM_RELATIVE_ERROR] = POSITIVE_INFINITY_BITS;
state[stateOffset + ANCHOR_FACILITY] = anchor;
for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
  state[stateOffset + TOTAL_CAPACITY + digit] = totalCapacity[digit];
}
`,U=`
let positionOffset = demandPositionsOffset + 2u * index;
let position = vec2f(demandPositions[positionOffset], demandPositions[positionOffset + 1u]);
let mass = demandMass[demandMassOffset + index];
if (!validPosition(position) || !validMass(mass)) {
  atomicOr(&massBins[massBinsOffset + MASS_DIGITS_PER_GROUP], 1u);
  return;
}
accumulateAllocationMass(0u, index, bitcast<u32>(mass));
`,W=`
let positionOffset = demandPositionsOffset + 2u * index;
let position = vec2u(demandPositions[positionOffset], demandPositions[positionOffset + 1u]);
var bestFacility = MISSING_FACILITY;
var bestPosition = vec2u(0u);
var bestWeight = 0u;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let encodedWeight = weightBits[weightBitsOffset + facility];
  if (encodedWeight == NEGATIVE_INFINITY_BITS) { continue; }
  let coordinateOffset = facilityPositionsOffset + facility * 2u;
  let site = vec2u(facilityPositions[coordinateOffset], facilityPositions[coordinateOffset + 1u]);
  if (bestFacility != MISSING_FACILITY &&
      !isAllocationPowerLower(position, site, bestPosition, encodedWeight, bestWeight)) {
    continue;
  }
  bestPosition = site;
  bestFacility = facility;
  bestWeight = encodedWeight;
}
labels[labelsOffset + index] = bestFacility;
accumulateAllocationMass(bestFacility, index, bitcast<u32>(demandMass[demandMassOffset + index]));
`,G=`
let capacityBits = bitcast<u32>(capacities[capacitiesOffset + index]);
let anchor = state[stateOffset + ANCHOR_FACILITY];
if ((capacityBits & 0x7fffffffu) == 0u || index == anchor) { return; }
// Difference of the two capacity deficits, still in exact mass units.
let first = addAllocationMass(getAllocationMass(capacityBits), readGroupedAllocationMass(anchor));
let second = addAllocationMass(
  getAllocationMass(bitcast<u32>(capacities[capacitiesOffset + anchor])),
  readGroupedAllocationMass(index)
);
let sign = compareAllocationMass(first, second);
var magnitude: AllocationMass;
if (sign < 0) {
  magnitude = subtractAllocationMass(second, first);
} else {
  magnitude = subtractAllocationMass(first, second);
}
let deficit = scaleAllocationMass(magnitude);
let totalCapacity = scaleAllocationMass(readTotalAllocationCapacity());
let stepSize = decodeAllocationValue(parameterBits[parameterBitsOffset]);
let damping = sqrt(f32(state[stateOffset + ITERATION_COUNT] + 1u));
// The intermediate significands stay normal even if the normalized deficit alone underflows.
let change = getPlanarDistanceValue(
  f32(sign) * (deficit.significand * stepSize.significand) / (totalCapacity.significand * damping),
  deficit.exponent + stepSize.exponent - totalCapacity.exponent
);
let weight = decodeAllocationValue(weightBits[weightBitsOffset + index]);
weightBits[weightBitsOffset + index] = encodeAllocationValue(addPlanarDistanceValues(weight, change));
`,K=`
let tolerance = parameterBits[parameterBitsOffset + 1u];
var maximumErrorBits = 0u;
var converged = true;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let capacityBits = bitcast<u32>(capacities[capacitiesOffset + facility]);
  if ((capacityBits & 0x7fffffffu) == 0u) { continue; }
  let capacity = getAllocationMass(capacityBits);
  let achieved = readGroupedAllocationMass(facility);
  var error: AllocationMass;
  if (compareAllocationMass(achieved, capacity) < 0) {
    error = subtractAllocationMass(capacity, achieved);
  } else {
    error = subtractAllocationMass(achieved, capacity);
  }
  let threshold = getAllocationErrorThreshold(capacity, tolerance);
  converged = converged && compareAllocationMass(error, threshold) <= 0;
  maximumErrorBits = max(maximumErrorBits, getAllocationErrorBits(error, capacityBits));
}
state[stateOffset + ITERATION_COUNT] += COUNT_UPDATE;
state[stateOffset + MAXIMUM_RELATIVE_ERROR] = maximumErrorBits;
state[stateOffset + CONVERGED] = u32(converged);
if (converged) {
  DISARM
} else {
  let iteration = state[stateOffset + ITERATION_COUNT];
  if (iteration < MAXIMUM_ITERATIONS) {
    let nextCommand = nextMeasureDispatchOffset + ((iteration + 1u) / 2u) * 3u;
    nextMeasureDispatch[nextCommand] = 1u;
    nextMeasureDispatch[nextCommand + 1u] = 1u;
    nextMeasureDispatch[nextCommand + 2u] = 1u;
  }
}
`;function q(n,r,i,a){let{demandPositions:o,demandMass:s,facilityPositions:c,capacities:l,parameters:u,output:f}=i,p=o.length,m=c.length,v=m*544;t(n.device,r,`demandPositions assignment scratch`,p*Uint32Array.BYTES_PER_ELEMENT,`reduce demandPositions.length`),t(n.device,r,`facilityPositions exact mass bins`,v*Uint32Array.BYTES_PER_ELEMENT,`reduce facilityPositions.length`);let y=n.device.limits;e(r,y.maxComputeWorkgroupSizeX>=I&&y.maxComputeInvocationsPerWorkgroup>=I&&y.maxStorageBuffersPerShaderStage>=8,`demandPositions and facilityPositions require 64 workgroup invocations and eight storage bindings`);let b=d(n,`${r}-weight-bits`,`uint32`,m),x=d(n,`${r}-labels`,`uint32`,p),S=d(n,`${r}-facility-bins`,`uint32`,v),C=d(n,`${r}-demand-bins`,`uint32`,545),w=d(n,`${r}-grouped-mass`,`uint32`,m*34),T=d(n,`${r}-state`,`uint32`,L),E=g(n,{id:`${r}-dispatch`,operation:F,shapes:[[p,I],[m,I],[v,I]]}),D=[0,1].map(e=>g(n,{id:`${r}-measure-dispatch-${e}`,operation:F,shapes:Array.from({length:Math.max(1,Math.floor((a+2-e)/2))},()=>[1,2])})),[O,k]=D,A=h,j=`override FACILITY_COUNT: u32;`,q={FACILITY_COUNT:m},J=[_(n,{id:`${r}-initialize`,operation:F,invocationCount:C.length,workgroupSize:I,constants:{...q,EVEN_DISPATCH_WORDS:O.view.length,ODD_DISPATCH_WORDS:k.view.length},declarations:`${j}\noverride EVEN_DISPATCH_WORDS: u32;\noverride ODD_DISPATCH_WORDS: u32;\n${R}\n${V}\n${M}`,bindings:[A(`facilityPositions`,c),A(`capacities`,l),{name:`parameterBits`,view:u,type:`u32`,access:`read`},A(`weightBits`,b,`read_write`),A(`state`,T,`read_write`),A(`evenMeasureDispatch`,O.view,`read_write`),A(`oddMeasureDispatch`,k.view,`read_write`),A(`massBins`,C,`read_write`)],body:`
massBins[massBinsOffset + index] = 0u;
if (index < EVEN_DISPATCH_WORDS) {
  evenMeasureDispatch[evenMeasureDispatchOffset + index] = 0u;
}
if (index < ODD_DISPATCH_WORDS) {
  oddMeasureDispatch[oddMeasureDispatchOffset + index] = 0u;
}
if (index != 0u) { return; }
${H}
`}),_(n,{id:`${r}-validate-demand`,operation:F,invocationCount:p,workgroupSize:I,declarations:`${V}\n${M}\n${N}`,bindings:[A(`demandPositions`,o),A(`demandMass`,s),A(`massBins`,C,`atomic`)],body:U}),_(n,{id:`${r}-validate-balance`,operation:F,invocationCount:1,declarations:`${R}\n${M}\n${N}\n${B}`,bindings:[A(`state`,T,`read_write`),A(`massBins`,C,`atomic`),E.binding,A(`evenMeasureDispatch`,O.view,`read_write`)],body:`
var valid = state[stateOffset + VALID] != 0u &&
  atomicLoad(&massBins[massBinsOffset + MASS_DIGITS_PER_GROUP]) == 0u;
if (valid) {
  let demand = foldAllocationMass(0u);
  let capacity = readTotalAllocationCapacity();
  var larger = demand;
  var smaller = capacity;
  if (compareAllocationMass(demand, capacity) < 0) {
    larger = capacity;
    smaller = demand;
  }
  let imbalance = subtractAllocationMass(larger, smaller);
  valid = compareAllocationMass(imbalance, getAllocationBalanceThreshold(larger)) <= 0;
}
state[stateOffset + VALID] = u32(valid);
if (valid) {
  ${E.armWGSL}
  evenMeasureDispatch[evenMeasureDispatchOffset] = 1u;
  evenMeasureDispatch[evenMeasureDispatchOffset + 1u] = 1u;
  evenMeasureDispatch[evenMeasureDispatchOffset + 2u] = 1u;
} else {
  ${E.disarmWGSL}
}
`})];for(let e=0;e<=a;e++){let t=`${r}-round-${e}`;e>0&&J.push(_(n,{id:`${t}-update`,operation:F,invocationCount:m,workgroupSize:I,declarations:`${R}\n${M}\n${z}\n${B}`,bindings:[A(`capacities`,l),A(`groupedMass`,w),{name:`parameterBits`,view:u,type:`u32`,access:`read`},A(`state`,T),A(`weightBits`,b,`read_write`)],body:G,...E.getGate(1)})),J.push(_(n,{id:`${t}-clear-mass`,operation:F,invocationCount:v,workgroupSize:I,bindings:[A(`massBins`,S,`read_write`)],body:`massBins[massBinsOffset + index] = 0u;`,...E.getGate(2)}),_(n,{id:`${t}-assign`,operation:F,invocationCount:p,workgroupSize:I,constants:q,declarations:`${j}\n${R}\n${M}\n${N}\n${P}`,bindings:[{name:`demandPositions`,view:o,type:`u32`,access:`read`},A(`demandMass`,s),{name:`facilityPositions`,view:c,type:`u32`,access:`read`},A(`weightBits`,b),A(`labels`,x,`read_write`),A(`massBins`,S,`atomic`)],body:W,...E.getGate(0)}),_(n,{id:`${t}-fold-mass`,operation:F,invocationCount:m,workgroupSize:I,declarations:`${M}\n${N}`,bindings:[A(`massBins`,S,`atomic`),A(`groupedMass`,w,`read_write`)],body:`
let mass = foldAllocationMass(index);
for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
  groupedMass[groupedMassOffset + index * MASS_DIGIT_COUNT + digit] = mass[digit];
}
`,...E.getGate(1)}));let i=D[e%2],d=D[(e+1)%2];J.push(_(n,{id:`${t}-measure`,operation:F,invocationCount:1,workgroupSize:2,declarations:`${j}
override COUNT_UPDATE: u32;
override MAXIMUM_ITERATIONS: u32;
${R}
${M}
${z}`,constants:{...q,COUNT_UPDATE:Number(e>0),MAXIMUM_ITERATIONS:a},bindings:[A(`capacities`,l),A(`groupedMass`,w),{name:`parameterBits`,view:u,type:`u32`,access:`read`},A(`state`,T,`read_write`),E.binding,A(`nextMeasureDispatch`,d.view,`read_write`)],body:K.replaceAll(`DISARM`,E.disarmWGSL),...i.getGate(Math.floor(e/2))}))}return J.push(_(n,{id:`${r}-publish-result`,operation:F,invocationCount:Math.max(p,m),workgroupSize:I,declarations:`${j}\noverride POINT_COUNT: u32;\n${R}\n${M}\n${z}`,constants:{...q,POINT_COUNT:p},bindings:[A(`state`,T),A(`labels`,x),A(`weightBits`,b),A(`groupedMass`,w),A(`facilityIdsOut`,f.facilityIds,`read_write`),{name:`weightsOut`,view:f.weights,type:`u32`,access:`read_write`},{name:`massOut`,view:f.achievedMass,type:`u32`,access:`read_write`}],body:`
let valid = state[stateOffset + VALID] != 0u;
if (index < POINT_COUNT) {
  facilityIdsOut[facilityIdsOutOffset + index] =
    select(MISSING_FACILITY, labels[labelsOffset + index], valid);
}
if (index < FACILITY_COUNT) {
  weightsOut[weightsOutOffset + index] =
    select(QUIET_NAN_BITS, weightBits[weightBitsOffset + index], valid);
  var mass = 0u;
  if (valid) { mass = encodeAllocationValue(scaleAllocationMass(readGroupedAllocationMass(index))); }
  massOut[massOutOffset + index] = mass;
}
`}),_(n,{id:`${r}-publish-status`,operation:F,invocationCount:1,declarations:R,bindings:[A(`state`,T),A(`iterationsOut`,f.status.iterationCount,`read_write`),A(`convergedOut`,f.status.converged,`read_write`),A(`limitOut`,f.status.iterationLimitReached,`read_write`),A(`approximationOut`,f.status.approximation,`read_write`),A(`validityOut`,f.status.validity,`read_write`),{name:`errorOut`,view:f.maximumRelativeCapacityError,type:`u32`,access:`read_write`}],body:`
let valid = state[stateOffset + VALID];
let converged = state[stateOffset + CONVERGED];
iterationsOut[iterationsOutOffset] = state[stateOffset + ITERATION_COUNT];
convergedOut[convergedOutOffset] = converged;
limitOut[limitOutOffset] = u32(valid != 0u && converged == 0u);
approximationOut[approximationOutOffset] = valid;
validityOut[validityOutOffset] = valid;
errorOut[errorOutOffset] =
  select(POSITIVE_INFINITY_BITS, state[stateOffset + MAXIMUM_RELATIVE_ERROR], valid != 0u);
`})),J}var J=[`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`validity`],Y=class{id;spatialContext;maximumIterations;estimatedCommandNodeCount;props;views;constructor(t){let l=f(t,[`id`,`demandPositions`,`demandMass`,`facilityPositions`,`capacities`,`parameters`,`spatialContext`,`maximumIterations`,`output`]);this.id=l.id??`capacity-constrained-allocation`;let d=this.id,p={id:d,contributor:`GPUCapacityConstrainedAllocation`};e(d,l.output!==null&&typeof l.output==`object`,`output must supply caller-owned views`);let m=f(l.output,[`facilityIds`,`achievedMass`,`weights`,`maximumRelativeCapacityError`,`status`]);e(d,m.status!==null&&typeof m.status==`object`,`output.status must supply five uint32 scalar views`),r(d,m.status,J,e=>`output.status.${String(e)} has no writer; supported fields are ${J.join(`, `)}`);let h=f(m.status,J);this.props=Object.freeze({...l,output:Object.freeze({...m,status:h})}),this.spatialContext=u(`${d} spatialContext`,l.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),this.maximumIterations=l.maximumIterations??64,a(d,`maximumIterations`,this.maximumIterations,0,128),this.estimatedCommandNodeCount=9+5*this.maximumIterations,s(d,this.estimatedCommandNodeCount);let g={demandPositions:l.demandPositions,demandMass:l.demandMass,facilityPositions:l.facilityPositions,capacities:l.capacities,parameters:l.parameters},_={"output.facilityIds":m.facilityIds,"output.achievedMass":m.achievedMass,"output.weights":m.weights,"output.status.iterationCount":h.iterationCount,"output.status.converged":h.converged,"output.status.iterationLimitReached":h.iterationLimitReached,"output.status.approximation":h.approximation,"output.status.validity":h.validity,"output.maximumRelativeCapacityError":m.maximumRelativeCapacityError};o(l.demandPositions,[`float32x2`],p,`demandPositions`),o(l.facilityPositions,[`float32x2`],p,`facilityPositions`);let v=l.demandPositions.length,y=l.facilityPositions.length;a(d,`demandPositions.length`,v,1,E),a(d,`facilityPositions.length`,y,1,64);for(let[e,t,n,r]of[[`demandMass`,l.demandMass,`float32`,v],[`capacities`,l.capacities,`float32`,y],[`parameters`,l.parameters,`float32`,2],[`output.facilityIds`,m.facilityIds,`uint32`,v],[`output.achievedMass`,m.achievedMass,`float32`,y],[`output.weights`,m.weights,`float32`,y],[`output.status.iterationCount`,h.iterationCount,`uint32`,1],[`output.status.converged`,h.converged,`uint32`,1],[`output.status.iterationLimitReached`,h.iterationLimitReached,`uint32`,1],[`output.status.approximation`,h.approximation,`uint32`,1],[`output.status.validity`,h.validity,`uint32`,1],[`output.maximumRelativeCapacityError`,m.maximumRelativeCapacityError,`float32`,1]])o(t,[n],p,e),i(d,e,t,r);c(d,_,g);let b=new Map;for(let[t,r]of Object.entries(_)){let i=n(r),a=b.get(i);e(d,a===void 0,`${t} must use a buffer distinct from ${a}`),b.set(i,t)}this.views=Object.freeze({...g,..._})}getCommandNodes(e){return p(e,this.id,this.views),q(e,this.id,this.props,this.maximumIterations)}},X=48,Z=16,Q=768,$=2,ee=b({parameters:w,caption:`Demand is colored by its assigned facility. Hover a point to see the load.`,createInputs({world:e}){let t=Math.min(.84*e.width,1.25),n=(e.width-t)/2,r=new Float32Array(2*Q);for(let e=0;e<Z;e++)for(let i=0;i<X;i++){let a=e*X+i;r[2*a]=n+t*i/47,r[2*a+1]=.2+.6*e/15}return{demandPositions:r,demandIndex:S(r),hoveredPoint:-1,facilityPositions:Float32Array.of(n,.5,n+t,.5),capacities:Float32Array.of(Q/4,3*Q/4)}},build(e,t){let n=e.upload(`demand-positions`,`float32x2`,t.demandPositions),r=e.upload(`facility-positions`,`float32x2`,t.facilityPositions),i=e.upload(`site-colors`,`uint32`,Uint32Array.of(0,1)),a=e.allocate(`parameters`,`float32`,2),o=e.allocate(`facility-ids`,`uint32`,Q),s=e.allocate(`achieved-mass`,`float32`,$),c=e.allocate(`validity`,`uint32`,1);return e.graph.add(new Y({demandPositions:n.view,demandMass:e.upload(`demand-mass`,`float32`,new Float32Array(Q).fill(1)).view,facilityPositions:r.view,capacities:e.upload(`capacities`,`float32`,t.capacities).view,parameters:a.view,maximumIterations:12,output:{facilityIds:o.view,achievedMass:s.view,weights:e.allocate(`weights`,`float32`,$).view,maximumRelativeCapacityError:e.allocate(`maximum-relative-error`,`float32`,1).view,status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view,validity:c.view}}})),{outputs:{demand:n,facilities:r,siteIds:i,facilityIds:o,achievedMass:s,validity:c},update:({stepSize:e,relativeTolerance:t})=>a.write(j(e,t))}},interaction:{kind:`probe`,hint:`trace assigned demand`,rest:[.67,.44],resolve(e,{inputs:t,outputs:n,peek:r}){let i=r(n.facilityIds),a=r(n.achievedMass),o=r(n.validity);if(!i||!a||!o)return{};if(o[0]===0)return{readout:`Invalid allocation`};let s=x(t.demandIndex,e.x,e.y,t.hoveredPoint);t.hoveredPoint=s;let c=i[s];if(!(c<$))return{};let l=[t.demandPositions[2*s],t.demandPositions[2*s+1]],u=[t.facilityPositions[2*c],t.facilityPositions[2*c+1]];return{glyphs:[{shape:`line`,from:l,to:u},{shape:`ring`,at:u,radius:.033}],spotlight:{at:l,radius:.12},readout:`site ${c+1} · mass ${a[c]}/${t.capacities[c]}`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.demand,radius:2.5},{layer:`dots`,positions:e.demand,values:e.facilityIds,radius:3.5},...C(e.facilities,t,{ids:e.siteIds,radius:7}).map(e=>({...e,context:!0}))]});export{ee as default};