var e=2**24,t=2**31-1,n=`
fn isOrderStatisticProbability(p: f32) -> bool {
  // Bit tests reject negative subnormals even when a floating-point comparison flushes them.
  let bits = bitcast<u32>(p);
  return bits <= 0x3f800000u || bits == 0x80000000u;
}

fn getOrderStatisticKey(value: f32) -> u32 {
  var bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) {
    bits = 0u;
  }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

// Identity the compiler cannot fold: the bit operation on a runtime zero stops multiply-add
// fusion, so every f32 step rounds exactly like a Math.fround mirror.
fn roundOrderStatisticStep(value: f32, zero: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) | zero);
}

fn interpolateOrderStatistic(low: f32, high: f32, fraction: f32, zero: u32) -> f32 {
  if (fraction == 0.0 || low == high) {
    return low;
  }
  let difference = roundOrderStatisticStep(high - low, zero);
  if ((bitcast<u32>(difference) & 0x7f800000u) != 0x7f800000u) {
    return low + roundOrderStatisticStep(difference * fraction, zero);
  }
  // high - low overflowed; a convex combination of two finite values cannot.
  return roundOrderStatisticStep(low * (1.0 - fraction), zero) +
    roundOrderStatisticStep(high * fraction, zero);
}

fn getOrderStatisticMidpoint(low: f32, high: f32, zero: u32) -> f32 {
  if (low == high) {
    return low;
  }
  let sum = roundOrderStatisticStep(low + high, zero);
  if ((bitcast<u32>(sum) & 0x7f800000u) != 0x7f800000u) {
    return sum * 0.5;
  }
  return roundOrderStatisticStep(low * 0.5, zero) + roundOrderStatisticStep(high * 0.5, zero);
}
`,r=`
struct RationalOrderStatisticRank {
  lower: u32,
  remainder: u32,
}

fn isRationalOrderStatisticProbability(numerator: u32, denominator: u32) -> bool {
  return denominator != 0u && numerator <= denominator;
}

fn getRationalOrderStatisticRank(count: u32, numerator: u32, denominator: u32) -> RationalOrderStatisticRank {
  // numerator <= denominator, so the quotient is at most count - 1 and fits the low word.
  let division = divideUint64ByUint32(multiplyUint32Wide(count - 1u, numerator), denominator);
  return RationalOrderStatisticRank(division.quotient.y, division.remainder);
}

fn getRationalOrderStatisticUpperRank(rank: RationalOrderStatisticRank) -> u32 {
  // A nonzero remainder means (count - 1) p is below count - 1, so lower + 1 is a valid rank.
  return rank.lower + select(0u, 1u, rank.remainder != 0u);
}

fn getRationalOrderStatisticNearestRank(rank: RationalOrderStatisticRank, denominator: u32) -> u32 {
  // remainder / denominator against 1 / 2 without doubling, which could overflow.
  let complement = denominator - rank.remainder;
  if (rank.remainder < complement) {
    return rank.lower;
  }
  if (rank.remainder > complement) {
    return rank.lower + 1u;
  }
  return rank.lower + (rank.lower & 1u);
}

fn getRationalOrderStatisticFraction(remainder: u32, denominator: u32) -> f32 {
  if (remainder == 0u || remainder >= denominator) {
    return 0.0;
  }
  // Scale so the integer quotient has 25 or 26 bits: 24 for the significand, then a guard bit.
  // remainder * 2^shift is below 2^58, so it fits 64 bits.
  var shift = 25u + firstLeadingBit(denominator) - firstLeadingBit(remainder);
  let division = divideUint64ByUint32(shiftLeftUint64(vec2<u32>(0u, remainder), shift), denominator);
  var quotient = division.quotient.y;
  var sticky = division.remainder != 0u;
  if (quotient >= 0x2000000u) {
    sticky = sticky || (quotient & 1u) != 0u;
    quotient = quotient >> 1u;
    shift = shift - 1u;
  }
  // quotient is in [2^24, 2^25): 24 significand bits and one guard bit. Round to nearest even.
  var significand = quotient >> 1u;
  if ((quotient & 1u) != 0u && (sticky || (significand & 1u) != 0u)) {
    significand = significand + 1u;
  }
  // The value is significand * 2^(1 - shift), with significand in [2^23, 2^24].
  var exponent = 151u - shift;
  if (significand == 0x1000000u) {
    significand = 0x800000u;
    exponent = exponent + 1u;
  }
  return bitcast<f32>((exponent << 23u) | (significand & 0x7fffffu));
}
`,i=`
struct DyadicOrderStatisticProduct {
  whole: u32,
  remainder: vec2<u32>,
  divisorShift: u32,
}

fn getDyadicOrderStatisticProduct(count: u32, probability: f32) -> DyadicOrderStatisticProduct {
  let bits = bitcast<u32>(probability) & 0x7fffffffu;
  let exponent = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let divisorShift = 150u - max(exponent, 1u);
  let product = multiplyUint32Wide(count, significand);
  let quotient = shiftRightUint64(product, divisorShift);
  let remainder = subtractUint64(product, shiftLeftUint64(quotient, divisorShift));
  return DyadicOrderStatisticProduct(quotient.y, remainder, divisorShift);
}

fn getDyadicOrderStatisticFraction(rank: DyadicOrderStatisticProduct) -> f32 {
  let remainder = rank.remainder;
  if (all(remainder == vec2<u32>(0u))) { return 0.0; }
  var highest = firstLeadingBit(remainder.y);
  if (remainder.x != 0u) { highest = 32u + firstLeadingBit(remainder.x); }
  if (highest + 126u < rank.divisorShift) {
    // A subnormal fraction already lies on the 2^-149 lattice: no rounding is needed.
    return bitcast<f32>(remainder.y << (149u - rank.divisorShift));
  }
  let discarded = max(highest, 23u) - 23u;
  let truncated = shiftRightUint64(remainder, discarded);
  var significand = truncated.y << (23u - min(highest, 23u));
  if (discarded != 0u) {
    let tail = subtractUint64(remainder, shiftLeftUint64(truncated, discarded));
    let halfway = shiftLeftUint64(vec2<u32>(0u, 1u), discarded - 1u);
    let comparison = compareUint64(tail, halfway);
    if (comparison > 0i || (comparison == 0i && (significand & 1u) != 0u)) {
      significand += 1u;
    }
  }
  // The leading significand bit supplies the last exponent increment; rounding can carry again.
  return bitcast<f32>(((highest + 126u - rank.divisorShift) << 23u) + significand);
}

fn getExactPercentileFilterRank(count: u32, probability: f32, upper: bool) -> u32 {
  let rank = getDyadicOrderStatisticProduct(count, probability);
  // ceil(count * p) - 1 equals floor(count * p) except at a positive integer.
  let subtractOne = upper && rank.whole > 0u && all(rank.remainder == vec2<u32>(0u));
  return min(rank.whole - select(0u, 1u, subtractOne), count - 1u);
}
`,a=`
struct ClassBreaksIntegerRank {
  lower: u32,
  fraction: f32,
}

fn getClassBreaksIntegerQuantileRank(count: u32, numerator: u32, classCount: u32, probability: f32) -> ClassBreaksIntegerRank {
  if (numerator < classCount && probability == getRationalOrderStatisticFraction(numerator, classCount)) {
    let rank = getRationalOrderStatisticRank(count, numerator, classCount);
    return ClassBreaksIntegerRank(rank.lower, getRationalOrderStatisticFraction(rank.remainder, classCount));
  }
  let rank = getDyadicOrderStatisticProduct(count - 1u, probability);
  return ClassBreaksIntegerRank(rank.whole, getDyadicOrderStatisticFraction(rank));
}
`;export{n as a,i,t as n,r as o,a as r,e as t};