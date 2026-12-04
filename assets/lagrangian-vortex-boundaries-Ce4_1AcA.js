import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,M as r,N as i,_ as a,j as o,t as s,v as c,w as l,x as u,y as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,i as p,o as m,r as h,t as g}from"./lagrangian-vortex-parameters-CYDVuVfn.js";import{b as _}from"./spatial-context-DmS4L1rK.js";import{d as v,n as y}from"./construction-snapshot-DoJVhTks.js";import{a as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{f as x,i as S}from"./raster-band-utils-CSuUYOxG.js";import{t as C}from"./gpu-reduction-3lRYdrui.js";import{t as w}from"./gpu-scan-DYqXBYCv.js";import{d as T,s as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as D,r as O}from"./wgsl-common-BKrfDSni.js";import{n as ee}from"./uint64-wgsl-j3I60ZlC.js";import{t as te}from"./vector-field-sampling-KzXxZj8z.js";import{n as ne}from"./define-run-CmSjKmXo.js";import{M as re,N as ie,V as ae,a as oe}from"./pointer-overlay-BrluZLp7.js";import{n as k}from"./readback-cfnHpL6G.js";import{us as A}from"./entry-preview-BpX85BBF.js";var j=O+D;function M(e,t){return`
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const CELL_COUNT: u32 = ${e*t}u;

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn readInverseAxes() -> vec4<f32> {
  return vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
}

fn isFiniteVelocity(velocity: vec2<f32>) -> bool {
  return isFiniteValue(velocity.x) && isFiniteValue(velocity.y);
}
`}var se=`
${j}
override SLICE_INDEX: u32;

fn readVelocity(column: u32, row: u32) -> vec2<f32> {
  let cell = row * WIDTH + column;
  let velocity = vec2<f32>(velocityU[velocityUOffset + cell], velocityV[velocityVOffset + cell]);
  if (validityU[validityUOffset + cell] == 0u || validityV[validityVOffset + cell] == 0u ||
      !isFiniteVelocity(velocity)) {
    return vec2<f32>(getNaN());
  }
  return velocity;
}

fn getVelocityDerivative(next: f32, previous: f32, spacing: u32) -> f32 {
  if (spacing == 1u) { return next - previous; }
  let nextBits = bitcast<u32>(next);
  let previousBits = bitcast<u32>(previous);
  let nextMagnitude = nextBits & 0x7fffffffu;
  let previousMagnitude = previousBits & 0x7fffffffu;
  // Preserve small differences by halving after subtraction unless opposite signs can overflow.
  if (((nextBits ^ previousBits) >> 31u) != 0u &&
      max(nextMagnitude, previousMagnitude) >= 0x7f000000u) {
    // Halve the larger normal operand in its encoding so the backend cannot factor out 0.5
    // and reintroduce an overflowing subtraction.
    let nextIsLarger = nextMagnitude >= previousMagnitude;
    let largerBits = select(previousBits, nextBits, nextIsLarger);
    let halfLarger = bitcast<f32>(largerBits - 0x00800000u);
    let halfSmaller = select(next, previous, nextIsLarger) * 0.5;
    let halfDifference = halfLarger - halfSmaller;
    return select(-halfDifference, halfDifference, nextIsLarger);
  }
  return (next - previous) * 0.5;
}

fn getVorticity(column: u32, row: u32, velocity: vec2<f32>) -> f32 {
  let left = max(column, 1u) - 1u;
  let right = min(column + 1u, WIDTH - 1u);
  let previous = max(row, 1u) - 1u;
  let next = min(row + 1u, HEIGHT - 1u);
  let velocityLeft = readVelocity(left, row);
  let velocityRight = readVelocity(right, row);
  let velocityPrevious = readVelocity(column, previous);
  let velocityNext = readVelocity(column, next);
  if (!isFiniteVelocity(velocity) || !isFiniteVelocity(velocityLeft) ||
      !isFiniteVelocity(velocityRight) || !isFiniteVelocity(velocityPrevious) ||
      !isFiniteVelocity(velocityNext)) {
    return getNaN();
  }
  let columnDerivative = vec2<f32>(
    getVelocityDerivative(velocityRight.x, velocityLeft.x, right - left),
    getVelocityDerivative(velocityRight.y, velocityLeft.y, right - left)
  );
  let rowDerivative = vec2<f32>(
    getVelocityDerivative(velocityNext.x, velocityPrevious.x, next - previous),
    getVelocityDerivative(velocityNext.y, velocityPrevious.y, next - previous)
  );
  let inverse = readInverseAxes();
  let derivativeVByX = columnDerivative.y * inverse.x + rowDerivative.y * inverse.z;
  let derivativeUByY = columnDerivative.x * inverse.y + rowDerivative.x * inverse.w;
  return derivativeVByX - derivativeUByY;
}
`,N=`
  let column = index % WIDTH;
  let row = index / WIDTH;
  let velocity = readVelocity(column, row);
  var vorticity = getNaN();
  if (planValidity[planValidityOffset] != 0u) {
    vorticity = getVorticity(column, row, velocity);
  }
  let velocityBase = fieldOffset + 2u * (2u * SLICE_INDEX * CELL_COUNT + index);
  let vorticityBase = velocityBase + 2u * CELL_COUNT;
  field[velocityBase] = velocity.x;
  field[velocityBase + 1u] = velocity.y;
  field[vorticityBase] = select(getNaN(), vorticity, isFiniteValue(vorticity));
  field[vorticityBase + 1u] = 0.0;
`;function P(e,t){return`
const LAST_SNAPSHOT: u32 = ${e-1}u;
const MAXIMUM_ITERATIONS: u32 = ${t}u;
const OVER_BUDGET: f32 = ${g+1}.0;
const FIRST_SPAN_WORD: u32 = 8u;
const SPAN_WORDS: u32 = 5u;

struct IntegrationPlan {
  firstSnapshot: u32,
  lastSpan: u32,
  intervalCount: u32,
  usable: bool,
}

fn readPlan() -> IntegrationPlan {
  let first = readParameter(4u);
  let last = readParameter(5u);
  let length = readParameter(6u);
  let fraction = readParameter(FIRST_SPAN_WORD);
  let usable = isFiniteValue(first) && isFiniteValue(last) && isFiniteValue(length) &&
    isFiniteValue(fraction) && first >= 0.0 && first <= last && last <= f32(LAST_SNAPSHOT) &&
    length >= 0.0 && length <= OVER_BUDGET && fraction >= 0.0 && fraction <= 1.0 &&
    trunc(first) == first && trunc(last) == last && trunc(length) == length &&
    ((length == 0.0 && first == last) || (length > 0.0 && last < f32(LAST_SNAPSHOT)));
  if (!usable) { return IntegrationPlan(0u, 0u, 0u, false); }
  return IntegrationPlan(u32(first), u32(last), u32(length), true);
}
`}var ce=`
${ee}

fn getAffineProduct(left: u32, right: u32) -> vec4<u32> {
  if ((left & 0x7fffffffu) == 0u || (right & 0x7fffffffu) == 0u) {
    return vec4<u32>(0u);
  }
  let leftExponent = (left >> 23u) & 255u;
  let rightExponent = (right >> 23u) & 255u;
  let product = multiplyUint32Wide(
    (left & 0x7fffffu) | select(0u, 0x800000u, leftExponent != 0u),
    (right & 0x7fffffu) | select(0u, 0x800000u, rightExponent != 0u)
  );
  // Canonicalize the exact product so equal values compare equal across exponent boundaries.
  let shift = select(firstTrailingBit(product.x) + 32u, firstTrailingBit(product.y), product.y != 0u);
  let exponent = max(leftExponent, 1u) + max(rightExponent, 1u) - 2u + shift;
  return vec4<u32>(shiftRightUint64(product, shift), exponent, (left ^ right) >> 31u);
}

fn hasInvertibleAxes() -> bool {
  let axes = bitcast<vec4<u32>>(readInverseAxes());
  if (any((axes & vec4<u32>(0x7fffffffu)) >= vec4<u32>(0x7f800000u))) { return false; }
  // A float32 determinant can round to zero or overflow for packed axes that are invertible.
  return any(getAffineProduct(axes.x, axes.w) != getAffineProduct(axes.y, axes.z));
}

fn getValidSpanCount(record: u32, startsAtKnot: bool, endsAtKnot: bool) -> u32 {
  let lower = readParameter(record);
  let upper = readParameter(record + 1u);
  let fractionStep = readParameter(record + 2u);
  let duration = readParameter(record + 3u);
  let count = readParameter(record + 4u);
  if (!(isFiniteValue(lower) && isFiniteValue(upper) && isFiniteValue(fractionStep) &&
      isFiniteValue(duration) && isFiniteValue(count) &&
      lower >= 0.0 && lower < upper && upper <= 1.0 &&
      (!startsAtKnot || lower == 0.0) && (!endsAtKnot || upper == 1.0) &&
      fractionStep > 0.0 && fractionStep <= 1.0 && duration > 0.0 &&
      count >= 1.0 && count <= OVER_BUDGET && trunc(count) == count)) { return 0u; }
  return u32(count);
}

fn isUsableVortexPlan(plan: IntegrationPlan) -> bool {
  if (!plan.usable || !hasInvertibleAxes()) { return false; }
  if (plan.intervalCount == 0u) {
    return plan.firstSnapshot < LAST_SNAPSHOT || readParameter(FIRST_SPAN_WORD) == 0.0;
  }
  let laterSpans = plan.lastSpan - plan.firstSnapshot;
  let firstCount = getValidSpanCount(FIRST_SPAN_WORD, false, laterSpans > 0u);
  if (firstCount == 0u) { return false; }
  var totalCount = firstCount;
  if (laterSpans > 0u) {
    let lastCount = getValidSpanCount(FIRST_SPAN_WORD + 2u * SPAN_WORDS, true, false);
    if (lastCount == 0u) { return false; }
    totalCount += lastCount;
    if (laterSpans > 1u) {
      let interiorCount = getValidSpanCount(FIRST_SPAN_WORD + SPAN_WORDS, true, true);
      if (interiorCount == 0u) { return false; }
      totalCount += (laterSpans - 1u) * interiorCount;
    }
  }
  return min(totalCount, u32(OVER_BUDGET)) == plan.intervalCount;
}
`,F=`
  planValidity[planValidityOffset] = u32(isUsableVortexPlan(readPlan()));
`,I=`
  let plan = readPlan();
  let usable = planValidity[planValidityOffset] != 0u;
  let evidence = seedEvidenceMaximum[seedEvidenceMaximumOffset];
  let completed = evidence / 2u;
  let usableSeed = (evidence & 1u) == 1u;
  iterationCount[iterationCountOffset] = completed;
  converged[convergedOffset] = u32(usable && usableSeed && completed == plan.intervalCount);
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(usable && usableSeed && completed < plan.intervalCount);
  approximation[approximationOffset] = u32(usable);
`;function L(e,t,n,r){let i=te(`field`,2,2).replace(`fieldOffset`,`(fieldOffset + sampleOffset)`).replace(`row * FIELD_WIDTH + column`,`min(tileOrigin.y + row, HEIGHT - 1u) * WIDTH + min(tileOrigin.x + column, WIDTH - 1u)`);return`
${j}
${M(e,t)}
${P(n,r)}
var<private> sampleOffset: u32;
var<private> tileOrigin: vec2<u32>;
${i}
const PIXEL_EXTENT: vec4<f32> = vec4<f32>(0.0, 0.0, 1.0, 1.0);

struct GridPosition {
  centre: vec2<i32>,
  fraction: vec2<f32>,
}

struct Span {
  lower: f32,
  upper: f32,
  fractionStep: f32,
  stepDuration: f32,
  intervalCount: u32,
}

fn readSpan(plan: IntegrationPlan, snapshot: u32) -> Span {
  var record = FIRST_SPAN_WORD;
  if (snapshot != plan.firstSnapshot) {
    record += select(SPAN_WORDS, 2u * SPAN_WORDS, snapshot == plan.lastSpan);
  }
  return Span(
    readParameter(record), readParameter(record + 1u), readParameter(record + 2u),
    readParameter(record + 3u), u32(readParameter(record + 4u))
  );
}

fn advancePosition(position: GridPosition, displacement: vec2<f32>) -> GridPosition {
  if (!isFiniteVelocity(displacement) ||
      any(abs(displacement) >= vec2<f32>(f32(WIDTH + 1u), f32(HEIGHT + 1u)))) {
    return GridPosition(vec2<i32>(-1), vec2<f32>(0.0));
  }
  let whole = trunc(displacement);
  let local = position.fraction + (displacement - whole);
  let localWhole = trunc(local);
  let remainder = local - localWhole;
  let carry = select(vec2<i32>(0), vec2<i32>(1), remainder >= vec2<f32>(0.5)) -
    select(vec2<i32>(0), vec2<i32>(1), remainder < vec2<f32>(-0.5));
  return GridPosition(
    position.centre + vec2<i32>(whole + localWhole) + carry,
    remainder - vec2<f32>(carry)
  );
}

fn sampleSnapshot(position: GridPosition, snapshot: u32, plane: u32) -> vec3<f32> {
  if (any(position.centre < vec2<i32>(0)) ||
      any(position.centre >= vec2<i32>(i32(WIDTH), i32(HEIGHT)))) {
    return vec3<f32>(0.0);
  }
  let limit = vec2<i32>(i32(WIDTH - 1u), i32(HEIGHT - 1u));
  let lower = select(vec2<f32>(0.0), vec2<f32>(-0.5), position.centre > vec2<i32>(0));
  let upper = select(vec2<f32>(0.0), vec2<f32>(0.5), position.centre < limit);
  let fraction = clamp(position.fraction, lower, upper);
  let previous = select(vec2<i32>(0), vec2<i32>(1), fraction < vec2<f32>(0.0));
  tileOrigin = vec2<u32>(position.centre - previous);
  let weight = fraction + vec2<f32>(previous);
  sampleOffset = 2u * (2u * snapshot + plane) * CELL_COUNT;
  return sampleField(vec2<f32>(0.5) + weight, PIXEL_EXTENT);
}

fn sampleInterval(position: GridPosition, snapshot: u32, weight: f32, plane: u32) -> vec2<f32> {
  let first = sampleSnapshot(position, snapshot, plane);
  let second = sampleSnapshot(position, snapshot + 1u, plane);
  if (first.z == 0.0 || second.z == 0.0) { return vec2<f32>(getNaN()); }
  return mix(first.xy, second.xy, weight);
}

fn sampleVelocity(position: GridPosition, snapshot: u32, weight: f32) -> vec2<f32> {
  if (weight > 0.0 && weight < 1.0) {
    return sampleInterval(position, snapshot, weight, 0u);
  }
  let selected = min(snapshot + u32(weight >= 1.0), LAST_SNAPSHOT);
  let value = sampleSnapshot(position, selected, 0u);
  return select(vec2<f32>(getNaN()), value.xy, value.z != 0.0);
}

fn interpolateVorticity(first: f32, second: f32, weight: f32) -> f32 {
  if (!isFiniteValue(first) || !isFiniteValue(second)) { return getNaN(); }
  return mix(first, second, weight);
}

fn readMean(snapshot: u32) -> f32 {
  return meanVorticity[meanVorticityOffset + snapshot];
}

fn readSeedCurl(cell: u32, snapshot: u32) -> f32 {
  return field[fieldOffset + 2u * ((2u * snapshot + 1u) * CELL_COUNT + cell)];
}

fn getVorticityDeviation(vorticity: f32, mean: f32) -> f32 {
  if (!isFiniteValue(vorticity) || !isFiniteValue(mean)) { return getNaN(); }
  return abs(vorticity - mean);
}

fn getSeedDeviation(cell: u32, snapshot: u32, weight: f32) -> f32 {
  if (weight <= 0.0 || weight >= 1.0) {
    let selected = min(snapshot + u32(weight >= 1.0), LAST_SNAPSHOT);
    return getVorticityDeviation(readSeedCurl(cell, selected), readMean(selected));
  }
  let vorticity = interpolateVorticity(readSeedCurl(cell, snapshot), readSeedCurl(cell, snapshot + 1u), weight);
  let mean = interpolateVorticity(readMean(snapshot), readMean(snapshot + 1u), weight);
  return getVorticityDeviation(vorticity, mean);
}

fn toGridVelocity(velocity: vec2<f32>, inverse: vec4<f32>) -> vec2<f32> {
  return vec2<f32>(dot(inverse.xy, velocity), dot(inverse.zw, velocity));
}
`}var R=`
  let plan = readPlan();
  var snapshot = plan.firstSnapshot;
  var span = readSpan(plan, snapshot);
  var instantaneous = getNaN();
  if (plan.usable) {
    instantaneous = getSeedDeviation(index, snapshot, span.lower);
  }
  let ivdIsValid = isFiniteValue(instantaneous);
  ivd[ivdOffset + index] = select(getNaN(), instantaneous, ivdIsValid);
  ivdValidity[ivdValidityOffset + index] = u32(ivdIsValid);

  var trajectoryIsValid = ivdIsValid;
  var integral = 0.0;
  var position = GridPosition(vec2<i32>(i32(index % WIDTH), i32(index / WIDTH)), vec2<f32>(0.0));
  let inverse = readInverseAxes();
  var spanIteration = 0u;
  var completed = 0u;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    if (!trajectoryIsValid || iteration >= plan.intervalCount) { break; }
    if (snapshot > plan.lastSpan || spanIteration >= span.intervalCount || !(span.stepDuration > 0.0)) {
      trajectoryIsValid = false;
      break;
    }
    let weight = min(span.upper, span.lower + f32(spanIteration) * span.fractionStep);
    let middleWeight = min(span.upper, span.lower + (f32(spanIteration) + 0.5) * span.fractionStep);
    let lastInSpan = spanIteration + 1u == span.intervalCount;
    let endWeight = select(
      min(span.upper, span.lower + f32(spanIteration + 1u) * span.fractionStep),
      span.upper,
      lastInSpan
    );
    // Both sides of the snapshot span must be defined, even if the midpoint weight rounds
    // onto a knot. Adjacent spans never get skipped by a large requested step.
    let mean = interpolateVorticity(readMean(snapshot), readMean(snapshot + 1u), middleWeight);
    let firstVelocity = sampleVelocity(position, snapshot, weight);
    if (!isFiniteVelocity(firstVelocity) || !isFiniteValue(mean)) {
      trajectoryIsValid = false;
      break;
    }
    let midpoint = advancePosition(position, (0.5 * span.stepDuration) * toGridVelocity(firstVelocity, inverse));
    let middleVelocity = sampleInterval(midpoint, snapshot, middleWeight, 0u);
    let vorticity = sampleInterval(midpoint, snapshot, middleWeight, 1u).x;
    let deviation = getVorticityDeviation(vorticity, mean);
    if (!isFiniteVelocity(middleVelocity) || !isFiniteValue(deviation)) {
      trajectoryIsValid = false;
      break;
    }
    position = advancePosition(position, span.stepDuration * toGridVelocity(middleVelocity, inverse));
    if (!isFiniteVelocity(sampleVelocity(position, snapshot, endWeight))) {
      trajectoryIsValid = false;
      break;
    }
    integral += span.stepDuration * deviation;
    if (!isFiniteValue(integral)) {
      trajectoryIsValid = false;
      break;
    }
    completed++;
    spanIteration++;
    if (lastInSpan && snapshot < plan.lastSpan) {
      snapshot++;
      span = readSpan(plan, snapshot);
      spanIteration = 0u;
    }
  }
  lavd[lavdOffset + index] = select(getNaN(), integral, trajectoryIsValid);
  validity[validityOffset + index] = u32(trajectoryIsValid);
  // A usable seed completed every available interval. On a tie, its low bit wins the maximum.
  seedEvidence[seedEvidenceOffset + index] = 2u * completed + u32(trajectoryIsValid);
`,z=`
  flags[flagsOffset + index] = 0u;
  let column = index % WIDTH;
  let row = index / WIDTH;
  if (converged[convergedOffset] == 0u || column == 0u || column + 1u == WIDTH ||
      row == 0u || row + 1u == HEIGHT || validity[validityOffset + index] == 0u) { return; }
  let threshold = readParameter(7u);
  let value = lavd[lavdOffset + index];
  if (!isFiniteValue(threshold) || threshold < 0.0 || value <= threshold) { return; }
  for (var neighbourRow = 0u; neighbourRow < 3u; neighbourRow++) {
    for (var neighbourColumn = 0u; neighbourColumn < 3u; neighbourColumn++) {
      let neighbour = (row - 1u + neighbourRow) * WIDTH + column - 1u + neighbourColumn;
      if (neighbour == index) { continue; }
      if (validity[validityOffset + neighbour] == 0u ||
          lavd[lavdOffset + neighbour] >= value) { return; }
    }
  }
  flags[flagsOffset + index] = 1u;
`,B=38;function V(e){return`
const CELL_COUNT: u32 = ${e}u;
override SLICE_INDEX: u32;
var<workgroup> groupStatistics: array<atomic<i32>, 39>;
`}var H=`
  if (index < INVOCATION_COUNT) {
    let word = bitcast<u32>(field[fieldOffset + 2u * ((2u * SLICE_INDEX + 1u) * CELL_COUNT + index)]);
    let exponent = (word >> 23u) & 255u;
    if (exponent != 255u) {
      let shift = max(exponent, 1u) - 1u;
      let firstBin = shift / 8u;
      let significand = ((word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u)) << (shift % 8u);
      let sign = select(1i, -1i, (word >> 31u) != 0u);
      for (var digit = 0u; digit < 4u; digit++) {
        let contribution = (significand >> (8u * digit)) & 255u;
        if (contribution != 0u) {
          atomicAdd(&groupStatistics[firstBin + digit], sign * i32(contribution));
        }
      }
      atomicAdd(&groupStatistics[${B}u], 1i);
    }
  }
  workgroupBarrier();
  // Merge at most one update per bin per workgroup into the shared slice statistics.
  if (localInvocationIndex < 39u) {
    let total = atomicLoad(&groupStatistics[localInvocationIndex]);
    if (total != 0i) { atomicAdd(&vorticityStatistics[vorticityStatisticsOffset + localInvocationIndex], total); }
  }
`,U=`
${O}
override SLICE_INDEX: u32;
const BIN_COUNT: u32 = ${B}u;

fn getCarry(value: i32) -> i32 {
  // Strip the nonnegative low byte so signed division rounds towards negative infinity.
  return (value - i32(bitcast<u32>(value) & 255u)) / 256i;
}

fn getVorticityMean() -> f32 {
  let validCount = u32(vorticityStatistics[vorticityStatisticsOffset + BIN_COUNT]);
  if (validCount == 0u) { return getNaN(); }

  var carry = 0i;
  for (var bin = 0u; bin < BIN_COUNT; bin++) {
    carry = getCarry(vorticityStatistics[vorticityStatisticsOffset + bin] + carry);
  }
  let negative = carry < 0i;
  let sign = select(1i, -1i, negative);
  let signWord = select(0u, 0x80000000u, negative);
  var magnitude: array<u32, ${B}>;
  carry = 0i;
  for (var bin = 0u; bin < BIN_COUNT; bin++) {
    let value = sign * vorticityStatistics[vorticityStatisticsOffset + bin] + carry;
    magnitude[bin] = bitcast<u32>(value) & 255u;
    carry = getCarry(value);
  }

  // Divide in integer arithmetic before rounding. Keep the four leading quotient bytes and
  // remember whether later bytes or the remainder make a halfway case strictly larger.
  var remainder = 0u;
  var window = 0u;
  var highestBin = 0u;
  var byteCount = 0u;
  var sticky = false;
  for (var left = BIN_COUNT; left > 0u; left--) {
    let dividend = (remainder << 8u) | magnitude[left - 1u];
    let quotient = dividend / validCount;
    remainder = dividend % validCount;
    if (byteCount == 0u) {
      if (quotient == 0u) { continue; }
      highestBin = left - 1u;
    }
    if (byteCount < 4u) {
      window = (window << 8u) | quotient;
      byteCount++;
    } else {
      sticky = sticky || quotient != 0u;
    }
  }

  if (byteCount < 4u) {
    // Below 2^24 units of 2^-149, the encoded magnitude equals the count of units.
    let doubledRemainder = 2u * remainder;
    let roundUp = doubledRemainder > validCount ||
      (doubledRemainder == validCount && (window & 1u) != 0u);
    return bitcast<f32>(signWord | (window + u32(roundUp)));
  }
  let leadingBit = firstLeadingBit(window);
  let shift = leadingBit - 23u;
  let significand = window >> shift;
  let halfway = 1u << (shift - 1u);
  let discarded = window & ((1u << shift) - 1u);
  let roundUp = discarded > halfway ||
    (discarded == halfway && (sticky || remainder != 0u || (significand & 1u) != 0u));
  let exponent = 8u * (highestBin - 3u) + leadingBit - 22u;
  let word = (exponent << 23u) | (significand & 0x7fffffu);
  return bitcast<f32>(signWord | (word + u32(roundUp)));
}
`,W=`
  meanVorticity[meanVorticityOffset + SLICE_INDEX] = getVorticityMean();
`,G=`GPULagrangianVortexBoundaries`;function le(e,t,n,r,i,a,o){let{width:s,height:c}=n,l=s*c,u=v(e,`${t}-velocity-and-vorticity`,`float32x2`,2*l*r.length),d=v(e,`${t}-vorticity-statistics`,`sint32`,39),f=v(e,`${t}-plan-validity`,`uint32`,1),p=v(e,`${t}-seed-evidence`,`uint32`,l),m=v(e,`${t}-seed-evidence-maximum`,`uint32`,1),h=T(`parameters`,a),g=M(s,c),_=D+g+P(r.length,i),{status:y}=o,b=[E(e,{id:`${t}-validate-plan`,operation:G,variant:`validate-plan`,invocationCount:1,bindings:[h,T(`planValidity`,f,`read_write`)],declarations:_+ce,body:F})];return b.push(...r.flatMap(({u:r,v:i},a)=>{let s=`${t}-slice-${a}`,c=S(e,`${s}-u`,r,n,`reuse-canonical`),p=S(e,`${s}-v`,i,n,`reuse-canonical`);return[...c.nodes,...p.nodes,E(e,{id:`${s}-curl`,operation:G,variant:`curl`,invocationCount:l,bindings:[h,T(`planValidity`,f),T(`velocityU`,c.band.storage.values),T(`velocityV`,p.band.storage.values),T(`validityU`,c.band.validity),T(`validityV`,p.band.validity),T(`field`,u,`read_write`)],constants:{SLICE_INDEX:a},declarations:g+se,body:N}),E(e,{id:`${s}-clear-statistics`,operation:G,variant:`clear-statistics`,invocationCount:39,bindings:[T(`vorticityStatistics`,d,`read_write`)],body:`vorticityStatistics[vorticityStatisticsOffset + index] = 0i;`}),E(e,{id:`${s}-accumulate`,operation:G,variant:`accumulate`,invocationCount:l,workgroupSize:256,guardIndex:!1,bindings:[T(`field`,u),T(`vorticityStatistics`,d,`atomic`)],constants:{SLICE_INDEX:a},declarations:V(l),body:H}),E(e,{id:`${s}-mean`,operation:G,variant:`mean`,invocationCount:1,bindings:[T(`vorticityStatistics`,d),T(`meanVorticity`,o.meanVorticity,`read_write`)],constants:{SLICE_INDEX:a},declarations:U,body:W})]})),b.push(E(e,{id:`${t}-integrate`,operation:G,variant:`integrate`,invocationCount:l,bindings:[h,T(`field`,u),T(`meanVorticity`,o.meanVorticity),T(`ivd`,o.ivd,`read_write`),T(`ivdValidity`,o.ivdValidity,`read_write`),T(`lavd`,o.lavd,`read_write`),T(`validity`,o.validity,`read_write`),T(`seedEvidence`,p,`read_write`)],declarations:L(s,c,r.length,i),body:R}),...new C({id:`${t}-completed-intervals`,input:p,output:m,operation:`max`}).getCommandNodes(e),E(e,{id:`${t}-status`,operation:G,variant:`status`,invocationCount:1,bindings:[h,T(`planValidity`,f),T(`seedEvidenceMaximum`,m),T(`iterationCount`,y.iterationCount,`read_write`),T(`converged`,y.converged,`read_write`),T(`iterationLimitReached`,y.iterationLimitReached,`read_write`),T(`approximation`,y.approximation,`read_write`)],declarations:_,body:I})),o.centres&&b.push(...ue(e,t,l,g,a,o,o.centres)),b}function ue(e,t,n,r,i,a,o){let{ids:s,status:c}=o,l=v(e,`${t}-centre-flags`,`uint32`,n),u=v(e,`${t}-centre-offsets`,`uint32`,n);return[E(e,{id:`${t}-centre-flags`,operation:G,variant:`centre-flags`,invocationCount:n,bindings:[T(`parameters`,i),T(`converged`,a.status.converged),T(`lavd`,a.lavd),T(`validity`,a.validity),T(`flags`,l,`read_write`)],declarations:D+r,body:z}),...new w({id:`${t}-centre-scan`,input:l,output:u}).getCommandNodes(e),E(e,{id:`${t}-centre-count`,operation:G,variant:`centre-count`,invocationCount:1,bindings:[T(`flags`,l),T(`offsets`,u),T(`count`,c.count,`read_write`),T(`requiredCount`,c.requiredCount,`read_write`),T(`overflow`,c.overflow,`read_write`)],declarations:`override CAPACITY: u32; override LAST_CELL: u32;`,constants:{CAPACITY:s.length,LAST_CELL:n-1},body:`
  let required = offsets[offsetsOffset + LAST_CELL] + flags[flagsOffset + LAST_CELL];
  count[countOffset] = min(required, CAPACITY);
  requiredCount[requiredCountOffset] = required;
  overflow[overflowOffset] = u32(required > CAPACITY);
`}),...s.length===0?[]:[E(e,{id:`${t}-centre-scatter`,operation:G,variant:`centre-scatter`,invocationCount:n,bindings:[T(`flags`,l),T(`offsets`,u),T(`ids`,s,`read_write`)],declarations:`override CAPACITY: u32;`,constants:{CAPACITY:s.length},body:`
  let destination = offsets[offsetsOffset + index];
  if (flags[flagsOffset + index] != 0u && destination < CAPACITY) {
    ids[idsOffset + destination] = index;
  }
`})]]}var K=[`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],q=[`count`,`requiredCount`,`overflow`],de=6,fe=7,pe=10,me=class{id;estimatedCommandNodeCount;grid;slices;maximumIterations;parameters;output;bindingViews;constructor(t){let n=y(t,[`id`,`grid`,`slices`,`spatialContext`,`cellSizeMode`,`temporalContext`,`maximumIterations`,`parameters`,`output`]),s=n.id??`lagrangian-vortex-boundaries`;e(s,Array.isArray(n.slices),`slices must be an array of velocity snapshots`);let u=[...n.slices],{cellCount:d,grid:h}=m(s,n.grid,u.length),{frame:v}=_(`${s} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],metricsByCoordinateSpace:{planar:[`none`,`native`]}});e(s,v?.unit?.degreesPerUnit===void 0&&(v?.crs===void 0||!f(v.crs)),`spatialContext.frame must identify planar linear coordinates`),e(s,n.cellSizeMode===void 0||n.cellSizeMode===`uniform`,`cellSizeMode must be uniform for planar vorticity and advection`),p(s,n.temporalContext),a(s,`maximumIterations`,n.maximumIterations,0,g);let b=u.map((t,n)=>{let r=`slices[${n}]`;e(s,t&&typeof t==`object`,`${r} must contain u and v bands`);let i=y(t,[`u`,`v`]);return{u:J(s,`${r}.u`,i.u,d),v:J(s,`${r}.v`,i.v,d)}});o(n.parameters,[`float32`],`${s} parameters`,s),i(s,`parameters`,n.parameters,23),e(s,n.output&&typeof n.output==`object`,`output must contain raster and status views`);let S=y(n.output,[`lavd`,`ivd`,`validity`,`ivdValidity`,`meanVorticity`,`status`,`centres`]);e(s,S.status&&typeof S.status==`object`,`output.status must contain one uint32 view per status field`),r(s,S.status,K,e=>`output.status.${String(e)} must be one of ${K.join(`, `)}`);let C=y(S.status,K),w=he(s,S.centres,d);for(let[e,t,n,r]of[[`output.lavd`,S.lavd,`float32`,d],[`output.ivd`,S.ivd,`float32`,d],[`output.validity`,S.validity,`uint32`,d],[`output.ivdValidity`,S.ivdValidity,`uint32`,d],[`output.meanVorticity`,S.meanVorticity,`float32`,u.length],...K.map(e=>[`output.status.${e}`,C[e],`uint32`,1])])o(t,[n],`${s} ${e}`,s),i(s,e,t,r);let T={parameters:n.parameters,...Object.fromEntries(b.flatMap(({u:e,v:t},n)=>[[`u`,e],[`v`,t]].flatMap(([e,t])=>[[`slices[${n}].${e}.storage.values`,t.storage.values],[`slices[${n}].${e}.validity`,t.validity]])))},E={"output.lavd":S.lavd,"output.ivd":S.ivd,"output.validity":S.validity,"output.ivdValidity":S.ivdValidity,"output.meanVorticity":S.meanVorticity,...Object.fromEntries(K.map(e=>[`output.status.${e}`,C[e]])),...w&&{"output.centres.ids":w.ids,...Object.fromEntries(q.map(e=>[`output.centres.status.${e}`,w.status[e]]))}};l(s,E,T),x(s,Object.values(E),[]),this.estimatedCommandNodeCount=de*u.length+fe+(w?pe:0),c(s,this.estimatedCommandNodeCount),this.id=s,this.grid=h,this.slices=b,this.maximumIterations=n.maximumIterations,this.parameters=n.parameters,this.output={...S,status:C,centres:w},this.bindingViews={...T,...E}}getCommandNodes(e){return n(this.id,e,Object.values(this.bindingViews)),b(e,this.id,Object.fromEntries(Object.entries(this.bindingViews).filter(([,e])=>e&&e.length>0))),t(e.device,this.id,`velocity and vorticity scratch`,this.grid.width*this.grid.height*this.slices.length*16,`use fewer slices or a smaller grid`),le(e,this.id,this.grid,this.slices,this.maximumIterations,this.parameters,this.output)}};function J(t,n,r,a){e(t,r&&typeof r==`object`,`${n} must be a raster band`);let{storage:s,...c}=y(r,[`storage`,`format`,`id`,`validity`,`scale`,`offset`,`noDataValue`]),l=s?.kind;e(t,l===`buffer`&&c.format===`float32`,`${n} must be a buffer-backed float32 raster band`);let{values:d}=y(s,[`values`]);e(t,typeof c.id==`string`&&c.id.length>0,`${n}.id must be a nonempty raster band identifier`);for(let e of[`scale`,`offset`,`noDataValue`]){let r=c[e];r!==void 0&&!(e===`noDataValue`&&Number.isNaN(r))&&u(t,`${n}.${e}`,r)}return o(d,[`float32`],`${t} ${n}.storage.values`,t),i(t,`${n}.storage.values`,d,a),c.validity!==void 0&&(o(c.validity,[`uint32`],`${t} ${n}.validity`,t),i(t,`${n}.validity`,c.validity,a)),{...c,storage:{kind:l,values:d}}}function he(t,n,o){if(n===void 0)return;let s=`output.centres`;e(t,n&&typeof n==`object`,`${s} must contain a compact ID view and status`);let{ids:c,status:l}=y(n,[`ids`,`status`]);e(t,l&&typeof l==`object`,`${s}.status must contain count, requiredCount and overflow`),r(t,l,q,e=>`${s}.status.${String(e)} must be one of ${q.join(`, `)}`);let u=y(l,q);d(t,{ids:c,status:u},s),a(t,`${s}.ids capacity`,c.length,0,o);for(let e of q)i(t,`${s}.status.${e}`,u[e],1);return{ids:c,status:u}}var Y=41,X=21,Z=861,Q={width:Y,height:X,pixelInterpretation:`point`,affine:[.05,0,0,0,-.05,1]},$={unit:`second`,epoch:0n,encoding:`float32-relative`,axis:{kind:`regular`,step:1}},ge=ne({parameters:A,caption:`Color shows integrated vorticity deviation. Dots mark strict local peaks.`,createInputs({world:e}){let t=[0,1,2].map(e=>{let t=new Float32Array(Z),n=new Float32Array(Z),r=.15*Math.sin(2*Math.PI*e/10);for(let e=0;e<Z;e++){let i=Q.affine[0]*(e%Y),a=Q.affine[4]*Math.floor(e/Y)+Q.affine[5],o=i+r*i*(i-2),s=1+2*r*(i-1);t[e]=-.1*Math.PI*Math.sin(Math.PI*o)*Math.cos(Math.PI*a),n[e]=.1*Math.PI*Math.cos(Math.PI*o)*Math.sin(Math.PI*a)*s}return{u:t,v:n}}),n=[0,0,e.width,e.height],r=new Float32Array(2*Z);for(let e=0;e<Z;e++){let t=e%Y,i=Math.floor(e/Y);r.set(ae(Y,X,n,t,i),2*e)}return{snapshots:t,cellPositions:r,cellIndex:ie(r),focus:{cell:-1}}},build(e,{snapshots:t}){let n=t.map(({u:t,v:n},r)=>{let i=(t,n)=>{let i=`velocity-${t}-${r}`;return{id:i,format:`float32`,storage:{kind:`buffer`,values:e.upload(i,`float32`,n).view}}};return{u:i(`u`,t),v:i(`v`,n)}}),r=e.own(new s(e.device,{id:`vortex-timing`,format:`float32`,length:23})),i=e.allocate(`lavd`,`float32`,Z),a=e.allocate(`ivd`,`float32`,Z),o=e.allocate(`centre-ids`,`uint32`,Z),c=e.allocate(`centre-count`,`uint32`,1),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new me({grid:Q,slices:n,temporalContext:$,maximumIterations:32,parameters:r.importToGraph(e.graph),output:{lavd:i.view,ivd:a.view,validity:e.allocate(`validity`,`uint32`,Z).view,ivdValidity:e.allocate(`ivd-validity`,`uint32`,Z).view,meanVorticity:e.allocate(`mean-vorticity`,`float32`,n.length).view,status:{approximation:l(`approximation`),converged:l(`converged`),iterationCount:l(`iteration-count`),iterationLimitReached:l(`iteration-limit`)},centres:{ids:o.view,status:{count:c.view,requiredCount:l(`centre-required-count`),overflow:l(`centre-overflow`)}}}})),{outputs:{lavd:i,ivd:a,centreIds:o,centreCount:c},update:({duration:e,minimumLagrangianDeviation:t})=>r.write(h({startTime:0,duration:e,timeStep:.125,minimumLagrangianDeviation:t},Q,$,n.length))}},async afterRun({inputs:{cellPositions:e},outputs:t,upload:n}){let[[r],i]=await Promise.all([k(t.centreCount),k(t.centreIds)]);if(r===0)return null;let a=new Float32Array(2*r);for(let t=0;t<r;t++){let n=2*i[t];a.set(e.subarray(n,n+2),2*t)}return n(`centre-positions`,`float32x2`,a)},draw:({outputs:e,extra:t})=>[{layer:`raster`,values:e.lavd,columns:Y,rows:X,range:[0,4.5],ramp:`sequential`,smoothing:!0},...t?[{layer:`dots`,positions:t,radius:4}]:[]],interaction:oe(A,{kind:`pad`,hint:`set duration and threshold`,x:`duration`,y:`minimumLagrangianDeviation`,decorate(e,t,{inputs:{cellPositions:n,cellIndex:r,focus:i},outputs:a,peek:o}){let s=re(r,t.x,t.y,i.cell);i.cell=s;let c=[{shape:`crosshair`,at:[n[2*s],n[2*s+1]]}],l=o(a.lavd)?.[s],u=o(a.ivd)?.[s],d=e=>Number.isFinite(e)?e?.toFixed(2):`—`;return{glyphs:c,readout:`${e.duration}s · cutoff ${e.minimumLagrangianDeviation.toFixed(1)} · LAVD ${d(l)} · IVD ${d(u)}`}}})});export{ge as default};