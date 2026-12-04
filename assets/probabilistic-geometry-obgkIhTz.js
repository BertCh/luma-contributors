import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{b as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./validate-writable-import-handles-G4nkyxoD.js";import{a as s,i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,D as u,N as d,O as f,_ as p,i as m,j as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as v,t as y}from"./gpu-pairwise-point-in-polygon-Dzj8IsJ_.js";import{_ as b,a as x,c as S,d as C,f as w,g as T,h as E,i as D,l as O,n as k,o as A,p as j,r as M}from"./geospatial-utils-BHOd-mMG.js";import{t as N}from"./gpu-reduction-3lRYdrui.js";import{t as P}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as F}from"./counter-random-stream-kernels-8i3rYjhA.js";import{b as ee,s as I}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as te}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as ne}from"./uint64-wgsl-j3I60ZlC.js";import{n as re,t as ie}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as ae}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{r as oe,u as se}from"./wgsl-common-BKrfDSni.js";import{t as ce}from"./density-normal-interval-wgsl-CBqqoHq3.js";import{n as le}from"./define-run-CmSjKmXo.js";import{V as ue}from"./pointer-overlay-BrluZLp7.js";import{Id as de}from"./entry-preview-BpX85BBF.js";var fe=class{id;left;right;output;constructor(e){this.id=e.id??`gpu-pairwise-point-distance`,this.left=e.left,this.right=e.right,this.output=e.output,T(this.left,k,`${this.id} left`),T(this.right,k,`${this.id} right`);let t=this.left.format===`uint32x4`?`float32x2`:`float32`;if(T(this.output,[t],`${this.id} output`),this.left.format!==this.right.format)throw Error(`${this.id} position formats must match`);E(this.left,this.right,`${this.id} position inputs`),E(this.left,this.output,`${this.id} input and output`),b(this.output,[this.left,this.right],this.id)}addToGraph(e){A(e,[this.left,this.right,this.output],this.id);let t=w(this.left),n=w(this.right),r=w(this.output);for(let i=0;i<t.length;i++){let a=t[i],o=n[i],s=r[i];if(a.length===0)continue;let c=C(`leftPositions`,a),l=C(`rightPositions`,o),u=c.precise,d=S(a.length,e.device.limits.maxComputeWorkgroupsPerDimension),f=s.byteOffset%256/4/(u?2:1),p=u?`let leftPoint = ${c.read(`index`)};
  let rightPoint = ${l.read(`index`)};
  let deltaX = sub_fp64u32_to_fp64(leftPoint.x, rightPoint.x);
  let deltaY = sub_fp64u32_to_fp64(leftPoint.y, rightPoint.y);
  outputDistances[OUTPUT_OFFSET + index] = geospatial_hypot_fp64(deltaX, deltaY);`:`let delta = ${c.read(`index`)} - ${l.read(`index`)};
  outputDistances[OUTPUT_OFFSET + index] = length(delta);`,m=`
${u?`${D}\n${M}`:``}
const ELEMENT_COUNT: u32 = ${a.length}u;
const OUTPUT_OFFSET: u32 = ${f}u;
${c.declaration}
${l.declaration}
@group(0) @binding(auto) var<storage, read_write> outputDistances: array<${u?`vec2f`:`f32`}>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_id) localId: vec3<u32>
) {
  ${O(d)}
  if (index >= ELEMENT_COUNT) { return; }
  ${p}
}`;x(e,{id:j(this.left)?`${this.id}-chunk-${i}`:this.id,source:m,resources:[{buffer:a,usage:`storage-read`},{buffer:o,usage:`storage-read`},{buffer:s,usage:`storage-write`}],bindings:{leftPositions:a,rightPositions:o,outputDistances:s},dispatchLayout:d,precise:u,fp64Arithmetic:`platform`})}}},L=14,pe=`
${ne}
${te(L)}

const AREA_SIGNED_SUM_WORD_COUNT: u32 = ${L}u;
alias AreaSignedSum = array<u32, ${L}>;

fn addAreaEdge(sum: ptr<function, AreaSignedSum>, current: vec2f, following: vec2f) {
  let currentBits = bitcast<vec2u>(current);
  let followingBits = bitcast<vec2u>(following);
  for (var axis = 0u; axis < 2u; axis++) {
    addExactFloat32Product(sum, currentBits[axis], followingBits[1u - axis], 1u, axis == 1u);
  }
}

fn addAreaProjectionVertex(
  sum: ptr<function, AreaSignedSum>,
  previous: vec2f,
  following: vec2f,
  loading: vec2f
) {
  let previousBits = bitcast<vec2u>(previous);
  let followingBits = bitcast<vec2u>(following);
  let loadingBits = bitcast<vec2u>(loading);
  // Expand the gradient before multiplying. Each term enters the same exact
  // signed sum, including cancellation within an axis difference or across vertices.
  let coordinates = vec4u(followingBits.y, previousBits.y, previousBits.x, followingBits.x);
  let loadings = loadingBits.xxyy;
  for (var term = 0u; term < 4u; term++) {
    addExactFloat32Product(sum, coordinates[term], loadings[term], 1u, (term & 1u) != 0u);
  }
}

fn mergeAreaSignedSum(sum: ptr<function, AreaSignedSum>, partial: AreaSignedSum) {
  var partialWords = partial;
  var carry = 0u;
  for (var word = 0u; word < AREA_SIGNED_SUM_WORD_COUNT; word++) {
    let previous = (*sum)[word];
    let added = previous + partialWords[word];
    let total = added + carry;
    (*sum)[word] = total;
    carry = u32(added < previous || total < added);
  }
}

fn roundAreaSignedSum(sum: ptr<function, AreaSignedSum>, flushUnderflow: bool) -> f32 {
  let signBit = (*sum)[AREA_SIGNED_SUM_WORD_COUNT - 1u] & 0x80000000u;
  let negative = signBit != 0u;
  let signMask = select(0u, 0xffffffffu, negative);
  var carry = u32(negative);
  var leadingWord = 0u;
  var leadingIndex = 0u;
  var lowerWord = 0u;
  var lowerSticky = 0u;
  var earlierWords = 0u;
  var previous = 0u;
  for (var word = 0u; word < AREA_SIGNED_SUM_WORD_COUNT; word++) {
    let inverted = (*sum)[word] ^ signMask;
    let magnitude = inverted + carry;
    carry = u32(magnitude < inverted);
    if (magnitude != 0u) {
      leadingWord = magnitude;
      leadingIndex = word;
      lowerWord = previous;
      lowerSticky = earlierWords;
    }
    earlierWords |= previous;
    previous = magnitude;
  }
  if (leadingWord == 0u) { return 0.0; }

  let shift = countLeadingZeros(leadingWord);
  // Halve the doubled sum by interpreting the same word array in units of 2^-299.
  let exponent = i32(32u * leadingIndex + 31u - shift) - 299;
  // A subnormal projection squares to zero. Withhold nonzero subnormal signed areas.
  if (exponent < -126) { return select(getNaN(), 0.0, flushUnderflow); }
  if (exponent > 127) { return getNaN(); }
  var aligned = leadingWord << shift;
  if (shift != 0u) { aligned |= lowerWord >> (32u - shift); }
  let leading = aligned >> 8u;
  let remainder = aligned & 255u;
  let sticky = (lowerWord << shift) | lowerSticky;
  let roundUp = remainder > 128u ||
    (remainder == 128u && (sticky != 0u || (leading & 1u) != 0u));
  // Addition carries into the exponent when rounding a full significand up.
  let bits = (u32(exponent + 127) << 23u) + (leading & 0x7fffffu) + u32(roundUp);
  return bitcast<f32>(signBit | bits);
}
`,R=`
${oe}

// Keep projected lengths, normalized differences and sampled positions finite in f32.
const MAXIMUM_MAGNITUDE: f32 = 1152921504606846976.0; // 2^60
const MINIMUM_POSITIVE_SCALE: f32 = 8.673617379884035e-19; // 2^-60

fn validProbabilityPoint(point: vec2f) -> bool {
  return isFiniteBits(point.x) && isFiniteBits(point.y) &&
    all(abs(point) <= vec2f(MAXIMUM_MAGNITUDE));
}

fn validProbabilityScale(value: f32) -> bool {
  let magnitudeBits = bitcast<u32>(value) & 0x7fffffffu;
  return magnitudeBits == 0u || (isFiniteBits(value) &&
    value >= MINIMUM_POSITIVE_SCALE && value <= MAXIMUM_MAGNITUDE);
}

fn probabilityPointsCoincide(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first);
  let secondBits = bitcast<vec2u>(second);
  let magnitudes = (firstBits | secondBits) & vec2u(0x7fffffffu);
  return (firstBits.x == secondBits.x || magnitudes.x == 0u) &&
    (firstBits.y == secondBits.y || magnitudes.y == 0u);
}
`,z=`
${se}
${R}
`,me=160,he=4,ge=`
// Resolve near-boundary cancellation in the original coordinates. Expanding the
// squared distance gives six products; subtracting the radius squared gives seven.
// Each product uses the shared exact 24-by-24-bit multiply and 256-bit accumulator.
fn probabilityRadiusGap(first: vec2f, second: vec2f, separation: f32, radius: f32) -> f32 {
  if (radius == 0.0) {
    // Compare the original bits, including distinct points whose distance rounds to zero.
    return select(-1.0, 0.0, probabilityPointsCoincide(first, second));
  }
  let gap = radius - separation;
  if (abs(gap) > 2.0e-6 * max(radius, separation)) { return gap; }

  var left = array<f32, 7>(first.x, second.x, first.x, first.y, second.y, first.y, radius);
  var right = array<f32, 7>(first.x, second.x, second.x, first.y, second.y, second.y, radius);
  var products: array<vec2u, 7>;
  var exponents: array<i32, 7>;
  var negatives: array<bool, 7>;
  var minimumExponent = 100000;
  var maximumExponent = -100000;
  for (var term = 0u; term < 7u; term++) {
    let leftBits = bitcast<u32>(left[term]);
    let rightBits = bitcast<u32>(right[term]);
    let leftMagnitude = leftBits & 0x7fffffffu;
    let rightMagnitude = rightBits & 0x7fffffffu;
    if (leftMagnitude == 0u || rightMagnitude == 0u) { continue; }
    let leftExponent = leftMagnitude >> 23u;
    let rightExponent = rightMagnitude >> 23u;
    let leftMantissa = (leftMagnitude & 0x7fffffu) | select(0u, 0x800000u, leftExponent != 0u);
    let rightMantissa = (rightMagnitude & 0x7fffffu) | select(0u, 0x800000u, rightExponent != 0u);
    let doubled = term == 2u || term == 5u;
    let exponent = i32(max(1u, leftExponent)) + i32(max(1u, rightExponent)) - 300 +
      select(0, 1, doubled);
    products[term] = multiply24(leftMantissa, rightMantissa);
    exponents[term] = exponent;
    negatives[term] = (((leftBits ^ rightBits) >> 31u) != 0u) != (doubled || term == 6u);
    minimumExponent = min(minimumExponent, exponent);
    maximumExponent = max(maximumExponent, exponent);
  }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return getNaN(); }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var term = 0u; term < 7u; term++) {
    let product = products[term];
    if (all(product == vec2u(0u))) { continue; }
    let shift = u32(exponents[term] - minimumExponent);
    if (negatives[term]) {
      accumulateShifted(&negative, product.x, product.y, shift);
    } else {
      accumulateShifted(&positive, product.x, product.y, shift);
    }
  }

  // Subtract smaller from larger with exact integer borrow, then convert the leading words.
  var distanceExceedsRadius = false;
  for (var count = 8u; count > 0u; count--) {
    let slot = count - 1u;
    if (positive[slot] != negative[slot]) {
      distanceExceedsRadius = positive[slot] > negative[slot];
      break;
    }
    if (slot == 0u) { return 0.0; }
  }
  var difference: array<u32, 8>;
  var borrow = 0u;
  var leading = 0u;
  for (var slot = 0u; slot < 8u; slot++) {
    let larger = select(negative[slot], positive[slot], distanceExceedsRadius);
    let smaller = select(positive[slot], negative[slot], distanceExceedsRadius);
    let unborrowed = larger - smaller;
    let word = unborrowed - borrow;
    borrow = select(0u, 1u, larger < smaller || unborrowed < borrow);
    difference[slot] = word;
    if (word != 0u) { leading = slot; }
  }
  var significand = f32(difference[leading]);
  if (leading > 0u) { significand += f32(difference[leading - 1u]) * 2.3283064365386963e-10; }
  let divisor = frexp(separation + radius);
  let quotient = frexp(significand / divisor.fract);
  let exponent = minimumExponent + 32 * i32(leading) + quotient.exp - divisor.exp;
  // At a subnormal gap preserve the certified sign for the deterministic comparison.
  var magnitude = 1.17549435e-38;
  if (exponent >= -125) { magnitude = ldexp(quotient.fract, exponent); }
  return select(magnitude, -magnitude, distanceExceedsRadius);
}
`,_e=`
${re}
${R}
${ae}
${ge}
`,ve=`
${ce}
// Beyond 15 sigma even the entire one-sided tail rounds to zero in binary32.
const MAXIMUM_NORMAL_ARGUMENT: f32 = 15.0;
fn probabilityNormalMass(lower: f32, upper: f32, width: f32) -> f32 {
  if (upper <= -MAXIMUM_NORMAL_ARGUMENT || lower >= MAXIMUM_NORMAL_ARGUMENT || width <= 0.0) {
    return 0.0;
  }
  let clippedLower = max(-MAXIMUM_NORMAL_ARGUMENT, lower);
  let clippedUpper = min(MAXIMUM_NORMAL_ARGUMENT, upper);
  let clippedWidth = select(clippedUpper - clippedLower, width,
    lower >= -MAXIMUM_NORMAL_ARGUMENT && upper <= MAXIMUM_NORMAL_ARGUMENT);
  return clamp(getDensityNormalIntervalMassWithWidth(clippedLower, clippedUpper, clippedWidth), 0.0, 1.0);
}
`,ye=`
// Positive 8-point Gauss-Legendre nodes and weights on [-1, 1].
const RICE_NODES = array<f32, 4>(0.1834346425, 0.5255324099, 0.7966664774, 0.9602898565);
const RICE_WEIGHTS = array<f32, 4>(0.3626837834, 0.3137066459, 0.2223810345, 0.1012285363);

fn riceSlice(
  angle: f32, span: f32, radius: f32, separation: f32, gap: f32
) -> f32 {
  let ordinate = span * sin(angle);
  let relativeOrdinate = ordinate / radius;
  let boundaryCosine = select(
    sqrt(max(0.0, 1.0 - relativeOrdinate * relativeOrdinate)), cos(angle), radius == span);
  let halfChord = radius * boundaryCosine;
  // sqrt(radius^2 - ordinate^2) - separation = gap - ordinate^2 / (radius + halfChord).
  let upper = gap - (relativeOrdinate * ordinate) / (1.0 + boundaryCosine);
  let lower = -halfChord - separation;
  let conditional = probabilityNormalMass(lower, upper, 2.0 * halfChord);
  return cos(angle) * exp(-0.5 * ordinate * ordinate) * conditional;
}

fn riceCDF(meanDistance: f32, radius: f32, signedGap: f32, deviation: f32) -> f32 {
  if (deviation == 0.0) { return select(0.0, 1.0, signedGap >= 0.0); }
  if (radius == 0.0) { return 0.0; }
  let gap = signedGap / deviation;
  // By the reverse triangle inequality, saturation errors are at most exp(-gap^2 / 2).
  if (gap >= 9.0) { return 1.0; }
  if (gap <= -MAXIMUM_NORMAL_ARGUMENT) { return 0.0; }
  let separation = meanDistance / deviation;
  let scaledRadius = radius / deviation;

  if (separation <= 8.0 && scaledRadius <= 11.75) {
    let meanNoncentral = 0.5 * separation * separation;
    let meanRadius = 0.5 * scaledRadius * scaledRadius;
    // The noncentral chi-square with 2 df mixes central chi-squares with 2+2N df
    // for N ~ Poisson(meanNoncentral). Their lower tails are P(K > N) for
    // K ~ Poisson(meanRadius). Sum positive terms with a single forward recurrence.
    var noncentralMass = exp(-meanNoncentral);
    var radiusMass = exp(-meanRadius);
    var noncentralPrefix = 0.0;
    var probability = 0.0;
    for (var count = 1u; count <= ${me}u; count++) {
      noncentralPrefix += noncentralMass;
      radiusMass *= meanRadius / f32(count);
      probability += radiusMass * noncentralPrefix;
      noncentralMass *= meanNoncentral / f32(count);
    }
    return clamp(probability, 0.0, 1.0);
  }

  // Equivalent conditional-normal integral over the disk. Symmetry halves the ordinate domain.
  // y = span*sin(angle) removes the endpoint square root when span is the disk radius.
  let span = min(8.0, scaledRadius);
  let panelHalfWidth = 0.7853981633974483 / f32(${he}u);
  var integral = 0.0;
  for (var panel = 0u; panel < ${he}u; panel++) {
    let midpoint = f32(2u * panel + 1u) * panelHalfWidth;
    for (var node = 0u; node < 4u; node++) {
      let offset = panelHalfWidth * RICE_NODES[node];
      integral += RICE_WEIGHTS[node] * (
        riceSlice(midpoint - offset, span, scaledRadius, separation, gap) +
        riceSlice(midpoint + offset, span, scaledRadius, separation, gap));
    }
  }
  return clamp(0.7978845608028654 * span * panelHalfWidth * integral, 0.0, 1.0);
}
`,be=`
${z}
${ve}
${ye}
`,xe=`
${re}
${ie}
${R}
${ve}

fn loadProbabilityAxis(direction: vec2f) -> vec2f {
  let scale = max(abs(direction.x), abs(direction.y));
  if (scale < 1.17549435e-38) { return vec2f(getNaN()); }
  let scaled = direction / scale;
  return scaled / length(scaled);
}

fn leftNormalProjection(point: vec2f, lineStart: vec2f, lineEnd: vec2f, lineLength: f32) -> f32 {
  if (!(lineLength > 0.0)) { return getNaN(); }
  let direction = lineEnd - lineStart;
  let delta = point - lineStart;
  let first = direction.x * delta.y;
  let second = direction.y * delta.x;
  let determinant = first - second;
  if (abs(determinant) > max(1.17549435e-38, 3.0e-7 * (abs(first) + abs(second)))) {
    return determinant / lineLength;
  }
  return orientExactDeterminant(lineStart, lineEnd, point) / lineLength;
}

fn normalCDF(value: f32) -> f32 {
  if (value <= -MAXIMUM_NORMAL_ARGUMENT) { return 0.0; }
  if (value >= MAXIMUM_NORMAL_ARGUMENT) { return 1.0; }
  if (value < 0.0) { return getDensityNormalSurvival(-value); }
  return 1.0 - getDensityNormalSurvival(value);
}

`,Se=`
${xe}
${ae}
${ge}
${ye}

fn segmentBufferProbabilityBounds(
  point: vec2f, segmentStart: vec2f, segmentEnd: vec2f, radius: f32, deviation: f32
) -> vec2f {
  let direction = segmentEnd - segmentStart;
  if (probabilityPointsCoincide(segmentStart, segmentEnd)) {
    let separation = getPlanarPointSegmentDistance(point, segmentStart, segmentEnd);
    let gap = probabilityRadiusGap(point, segmentStart, separation, radius);
    if (!isFiniteBits(gap)) { return vec2f(getNaN()); }
    return vec2f(riceCDF(separation, radius, gap, deviation));
  }
  if (deviation == 0.0) {
    let separation = getPlanarPointSegmentDistance(point, segmentStart, segmentEnd);
    return vec2f(riceCDF(separation, radius, radius - separation, deviation));
  }
  if (radius == 0.0) { return vec2f(0.0); }

  let axis = loadProbabilityAxis(direction);
  if (!isFiniteBits(axis.x) || !isFiniteBits(axis.y)) { return vec2f(getNaN()); }
  let fromStart = point - segmentStart;
  let fromEnd = point - segmentEnd;
  let lineLength = dot(direction, axis);
  let normalProjection = leftNormalProjection(point, segmentStart, segmentEnd, lineLength);
  if (!isFiniteBits(normalProjection)) { return vec2f(getNaN()); }
  let across = normalProjection / deviation;
  let startCut = -dot(fromStart, axis) / deviation;
  let endCut = -dot(fromEnd, axis) / deviation;
  let span = lineLength / deviation;
  let height = radius / deviation;
  let inset = height * 0.7071067811865476;
  let strip = probabilityNormalMass(-height - across, height - across, 2.0 * height);
  let insetStrip = probabilityNormalMass(-inset - across, inset - across, 2.0 * inset);

  // The capsule contains its central rectangle and an inscribed rectangle in each half-disk.
  // Its outer bounding rectangle contains the whole capsule.
  let central = probabilityNormalMass(startCut, endCut, span) * strip;
  let startCap = probabilityNormalMass(startCut - inset, startCut, inset);
  let endCap = probabilityNormalMass(endCut, endCut + inset, inset);
  let lower = clamp(central + insetStrip * (startCap + endCap), 0.0, 1.0);
  let upper = probabilityNormalMass(startCut - height, endCut + height,
    span + 2.0 * height) * strip;
  return vec2f(lower, clamp(upper, lower, 1.0));
}
`,Ce=1048576,we=1048576,Te=1048576,Ee=4096;function De(e){let t=Math.max(1,e),n=`
var<workgroup> projectionPartials: array<AreaSignedSum, 32>;
var<workgroup> projectionVaries: array<u32, 32>;
var<workgroup> factorVariances: array<f32, ${t}>;

fn collectAreaProjection(
  sum: ptr<function, AreaSignedSum>,
  ringStart: u32,
  ringEnd: u32,
  firstVertex: u32,
  lane: u32
) -> vec2u {
  let factorIndex = lane % ${t}u;
  let factorLane = lane / ${t}u;
  let factorLaneCount = 1u + (31u - factorIndex) / ${t}u;
  let firstLoading = getAreaUncertainty(firstVertex, factorIndex);
  var varies = 0u;
  var valid = validAreaUncertainty(firstLoading);
  for (var ringRow = ringStart; ringRow < ringEnd; ringRow++) {
    let vertexStart = ringOffsets[ringOffsetsOffset + ringRow];
    let vertexEnd = ringOffsets[ringOffsetsOffset + ringRow + 1u];
    if (vertexEnd - vertexStart < 3u) { valid = false; continue; }
    for (var vertexRow = vertexStart + factorLane; vertexRow < vertexEnd; vertexRow += factorLaneCount) {
      let previousRow = select(vertexRow - 1u, vertexEnd - 1u, vertexRow == vertexStart);
      let nextRow = select(vertexRow + 1u, vertexStart, vertexRow + 1u == vertexEnd);
      let previous = getAreaPosition(previousRow);
      let following = getAreaPosition(nextRow);
      let loading = getAreaUncertainty(vertexRow, factorIndex);
      if (!validAreaUncertainty(loading) || !validProbabilityPoint(previous) ||
          !validProbabilityPoint(following)) { valid = false; continue; }
      varies |= u32(!probabilityPointsCoincide(loading, firstLoading));
      addAreaProjectionVertex(sum, previous, following, loading);
    }
  }
  return vec2u(varies, u32(valid));
}`,r=`
${z}
${pe}
${e?n:`var<workgroup> variancePartials: array<f32, 32>;`}

const MAXIMUM_FLOAT: f32 = bitcast<f32>(0x7f7fffffu);
const SQUARE_MAGNITUDE_LIMIT: f32 = 18446744073709551616.0; // 2^64, exclusive
var<workgroup> areaPartials: array<AreaSignedSum, 32>;
var<workgroup> validPartials: array<u32, 32>;

fn getAreaPosition(vertexRow: u32) -> vec2f {
  let word = positionsOffset + 2u * vertexRow;
  return vec2f(positions[word], positions[word + 1u]);
}

fn getAreaUncertainty(vertexRow: u32, factorIndex: u32) -> vec2f {
  let word = uncertaintyValuesOffset + 2u * (vertexRow * ${t}u + factorIndex);
  return vec2f(uncertaintyValues[word], uncertaintyValues[word + 1u]);
}

fn validAreaUncertainty(value: vec2f) -> bool {
  let scale = ${e?`abs(value)`:`value`};
  return validProbabilityScale(scale.x) && validProbabilityScale(scale.y);
}

fn addAreaVariance(first: f32, second: f32) -> f32 {
  if (!isFiniteBits(first) || !isFiniteBits(second) || first > MAXIMUM_FLOAT - second) {
    return getNaN();
  }
  return first + second;
}

fn squareAreaProjection(value: f32) -> f32 {
  if (!isFiniteBits(value) || abs(value) >= SQUARE_MAGNITUDE_LIMIT) { return getNaN(); }
  return value * value;
}

`,i=`if (lane < ${t}u) {
    var factorVariance = 0.0;
    if (validPartials[0] != 0u) {
      var varies = 0u;
      for (var peer = lane; peer < 32u; peer += ${t}u) {
        varies |= projectionVaries[peer];
      }
      // A column that never differs from its first loading is a rigid translation.
      if (varies != 0u) {
        var sum: AreaSignedSum;
        for (var peer = lane; peer < 32u; peer += ${t}u) {
          mergeAreaSignedSum(&sum, projectionPartials[peer]);
        }
        factorVariance = squareAreaProjection(roundAreaSignedSum(&sum, true));
      }
    }
    factorVariances[lane] = factorVariance;
  }
  workgroupBarrier();`;return{declarations:r,body:`let pair = workgroupIndex;
  if (pair >= INVOCATION_COUNT / 32u) { return; }
  let lane = localInvocationIndex;
  var valid = hierarchyValid[hierarchyValidOffset] != 0u;
  var area: AreaSignedSum;
  ${e?`var factorPartial: AreaSignedSum;
  var factorVaries = 0u;`:`var independentVariance = 0.0;`}

  if (valid) {
    let polygonStart = geometryOffsets[geometryOffsetsOffset + pair];
    let polygonEnd = geometryOffsets[geometryOffsetsOffset + pair + 1u];
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    let firstVertex = ringOffsets[ringOffsetsOffset + ringStart];
    let lastVertex = ringOffsets[ringOffsetsOffset + ringEnd];
    valid = polygonEnd - polygonStart <= 8u &&
      ringEnd - ringStart <= 16u &&
      lastVertex - firstVertex <= 256u;

    if (valid) {
      ${e?`if (firstVertex < lastVertex) {
        let diagnostics = collectAreaProjection(&factorPartial, ringStart, ringEnd, firstVertex, lane);
        factorVaries = diagnostics.x;
        valid = diagnostics.y != 0u;
      }`:``}
      for (var polygonRow = polygonStart; polygonRow < polygonEnd; polygonRow++) {
        if (polygonOffsets[polygonOffsetsOffset + polygonRow] ==
            polygonOffsets[polygonOffsetsOffset + polygonRow + 1u]) { valid = false; }
      }

      for (var ringRow = ringStart; ringRow < ringEnd; ringRow++) {
        let vertexStart = ringOffsets[ringOffsetsOffset + ringRow];
        let vertexEnd = ringOffsets[ringOffsetsOffset + ringRow + 1u];
        if (vertexEnd - vertexStart < 3u) { valid = false; continue; }
        for (var vertexRow = vertexStart + lane; vertexRow < vertexEnd; vertexRow += 32u) {
          let nextRow = select(vertexRow + 1u, vertexStart, vertexRow + 1u == vertexEnd);
          let current = getAreaPosition(vertexRow);
          let following = getAreaPosition(nextRow);
          if (!validProbabilityPoint(current) || !validProbabilityPoint(following)) {
            valid = false;
            continue;
          }
          addAreaEdge(&area, current, following);
          ${e?``:`let previousRow = select(vertexRow - 1u, vertexEnd - 1u, vertexRow == vertexStart);
        let previous = getAreaPosition(previousRow);
        if (!validProbabilityPoint(previous)) { valid = false; continue; }
        let chord = following - previous;
        let gradient = 0.5 * vec2f(chord.y, -chord.x);
        let deviation = getAreaUncertainty(vertexRow, 0u);
        if (!validAreaUncertainty(deviation)) {
          valid = false;
        } else {
          let projection = gradient * deviation;
          independentVariance = addAreaVariance(independentVariance, squareAreaProjection(projection.x));
          independentVariance = addAreaVariance(independentVariance, squareAreaProjection(projection.y));
        }`}
        }
      }
    }
  }

  areaPartials[lane] = area;
  validPartials[lane] = select(0u, 1u, valid);
  ${e?`projectionPartials[lane] = factorPartial;
  projectionVaries[lane] = factorVaries;`:`variancePartials[lane] = independentVariance;`}
  workgroupBarrier();
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      mergeAreaSignedSum(&area, areaPartials[lane + stride]);
      areaPartials[lane] = area;
      validPartials[lane] &= validPartials[lane + stride];
      ${e?``:`variancePartials[lane] = addAreaVariance(
        variancePartials[lane], variancePartials[lane + stride]);`}
    }
    workgroupBarrier();
  }
  ${e?i:``}

  if (lane == 0u) {
    var signedArea = getNaN();
    var variance = getNaN();
    if (validPartials[0] != 0u) {
      signedArea = roundAreaSignedSum(&area, false);
      ${e?`variance = 0.0;
      for (var factorIndex = 0u; factorIndex < ${e}u; factorIndex++) {
        variance = addAreaVariance(variance, factorVariances[factorIndex]);
      }`:`variance = variancePartials[0];`}
    }
    areaResults[areaResultsOffset + 2u * pair] = signedArea;
    areaResults[areaResultsOffset + 2u * pair + 1u] = variance;
  }`}}var B=`GPUProbabilisticGeometry`;function Oe(e){return[{name:`areaApproximation`,view:e.status.approximation,type:`u32`,access:`read_write`},{name:`areaUnresolvedCount`,view:e.status.unresolvedCount,type:`u32`,access:`read_write`}]}function ke(e,t,n,r,i,a,o,s){let c=ee(e,`${n}-internal-area-results`,`float32`,2*r),l=[{name:`hierarchyValid`,view:o,type:`u32`,access:`read`},{name:`geometryOffsets`,view:i.geometryOffsets,type:`u32`,access:`read`}],u={name:`areaResults`,view:c,type:`f32`};if(i.positions.length===0)t.push(I(e,{id:`${n}-area-variance-no-vertices`,operation:B,variant:`area-variance-no-vertices`,invocationCount:r,bindings:[...l,{...u,access:`read_write`}],declarations:z,body:`let valid = hierarchyValid[hierarchyValidOffset] != 0u &&
    geometryOffsets[geometryOffsetsOffset + index] ==
      geometryOffsets[geometryOffsetsOffset + index + 1u];
  let value = select(getNaN(), 0.0, valid);
  areaResults[areaResultsOffset + 2u * index] = value;
  areaResults[areaResultsOffset + 2u * index + 1u] = value;`}));else{let o=a.kind===`covariance-factor`;t.push(I(e,{id:`${n}-area-variance`,operation:B,variant:o?`area-variance-covariance-factor`:`area-variance-independent`,invocationCount:r*32,workgroupSize:32,guardIndex:!1,bindings:[...l,{name:`polygonOffsets`,view:i.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`uncertaintyValues`,view:o?a.covarianceFactor:a.standardDeviation,type:`f32`,access:`read`},{...u,access:`read_write`}],...De(o?a.factorCount:0)}))}t.push(I(e,{id:`${n}-publish-area-variance`,operation:B,variant:`area-variance-publication`,invocationCount:r,bindings:[{...u,access:`read`},{name:`signedAreas`,view:s.signedArea,type:`f32`,access:`read_write`},{name:`variances`,view:s.variance,type:`f32`,access:`read_write`},{name:`areaValidity`,view:s.validity,type:`u32`,access:`read_write`}],declarations:z,body:`let signedArea = areaResults[areaResultsOffset + 2u * index];
  let variance = areaResults[areaResultsOffset + 2u * index + 1u];
  let valid = isFiniteBits(signedArea) && isFiniteBits(variance);
  signedAreas[signedAreasOffset + index] = select(getNaN(), signedArea, valid);
  variances[variancesOffset + index] = select(getNaN(), variance, valid);
  areaValidity[areaValidityOffset + index] = select(0u, 1u, valid);`}));let d=ee(e,`${n}-internal-area-valid-count`,`uint32`,1),f=e.createDataView(s.validity.buffer,{format:`uint32`,length:r,byteOffset:s.validity.byteOffset});t.push(...new N({id:`${n}-internal-count-valid-area`,input:f,output:d,operation:`sum`}).getCommandNodes(e),I(e,{id:`${n}-area-variance-status`,operation:B,variant:`area-variance-status`,invocationCount:1,bindings:[...Oe(s),{name:`validCount`,view:d,type:`u32`,access:`read`}],body:`areaApproximation[areaApproximationOffset] = 1u;
  areaUnresolvedCount[areaUnresolvedCountOffset] = ${r}u - validCount[validCountOffset];`}))}var V=`
// Ordered so a max reduction over the operands gives the draw state.
const DRAW_FIXED: u32 = 0u;
const DRAW_RANDOM: u32 = 1u;
const DRAW_UNRESOLVED: u32 = 2u;
const DRAW_INVALID: u32 = 3u;
`,Ae=`
${z}
${V}

fn polygonDrawState(mean: vec2f, deviation: vec2f) -> u32 {
  let moving = deviation > vec2f(0.0);
  // A fixed coordinate needs no spacing guard. For a moving coordinate, require at least
  // 64 conservative f32 spacings per marginal standard deviation, just as for point draws.
  let tooCoarse = abs(mean) * 1.1920928955078125e-7 > deviation / 64.0;
  if ((moving.x && tooCoarse.x) || (moving.y && tooCoarse.y)) { return DRAW_UNRESOLVED; }
  return select(DRAW_FIXED, DRAW_RANDOM, any(moving));
}
`,je=`
fn drawCoordinatesEqual(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}

fn drawOrderIsCertain(upper: f32, lower: f32, errorBound: f32) -> bool {
  if (errorBound == 0.0) { return upper > lower || drawCoordinatesEqual(upper, lower); }
  return upper - lower > 2.0 * errorBound;
}

fn drawEdgeBrackets(coordinate: f32, first: f32, second: f32, firstError: f32, secondError: f32) -> bool {
  return (drawOrderIsCertain(coordinate, first, firstError) &&
      drawOrderIsCertain(second, coordinate, secondError)) ||
    (drawOrderIsCertain(coordinate, second, secondError) &&
      drawOrderIsCertain(first, coordinate, firstError));
}

fn drawEdgeCertifiesContact(query: vec2f, first: vec2f, second: vec2f,
    firstError: vec2f, secondError: vec2f) -> bool {
  let firstMatchesX = firstError.x == 0.0 && drawCoordinatesEqual(first.x, query.x);
  let firstMatchesY = firstError.y == 0.0 && drawCoordinatesEqual(first.y, query.y);
  let secondMatchesX = secondError.x == 0.0 && drawCoordinatesEqual(second.x, query.x);
  let secondMatchesY = secondError.y == 0.0 && drawCoordinatesEqual(second.y, query.y);
  if ((firstMatchesX && firstMatchesY) || (secondMatchesX && secondMatchesY)) { return true; }
  // Exact agreement on the stationary axis and a bracket on the other axis certify contact.
  if (firstMatchesX && secondMatchesX) {
    return drawEdgeBrackets(query.y, first.y, second.y, firstError.y, secondError.y);
  }
  if (firstMatchesY && secondMatchesY) {
    return drawEdgeBrackets(query.x, first.x, second.x, firstError.x, secondError.x);
  }
  return false;
}
`,H=`GPUProbabilisticGeometry`,U=64,Me=2,Ne=3,Pe=4,W=13,G=8191,Fe=1<<26;function Ie(e,t,n,i,a,o,s,c,l,u){let d=i.length,f=u.kind===`covariance-factor`?u.factorCount:0,p={name:`parameters`,view:c,type:`u32`,access:`read`},m=f?r(e,`${n}-covariance-normals`,`float32`,l*f):void 0;m&&t.push(I(e,{id:`${n}-sample-covariance-normals`,operation:H,variant:`vertex-covariance-normals`,invocationCount:m.length,workgroupSize:U,bindings:[p,{name:`modeNormals`,view:m,type:`f32`,access:`read_write`}],declarations:F,body:`let drawIndex = index / ${f}u;
  let factorIndex = index % ${f}u;
  let seed = parameters[parametersOffset];
  let scenario = parameters[parametersOffset + 1u];
  modeNormals[modeNormalsOffset + index] = counterRandomNormal(
    CounterRandomKey(seed, scenario, 0u, drawIndex, ${Pe}u + factorIndex));`})),t.push(I(e,{id:`${n}-sample-polygon-vertices`,operation:H,variant:u.kind,invocationCount:a.length,workgroupSize:U,bindings:[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`uncertaintyValues`,view:u.kind===`independent`?u.standardDeviation:u.covarianceFactor,type:`f32`,access:`read`},m?{name:`modeNormals`,view:m,type:`f32`,access:`read`}:p,{name:`sampledPositions`,view:a,type:`f32`,access:`read_write`},{name:`vertexStates`,view:o,type:`u32`,access:`read_write`},{name:`vertexErrorBounds`,view:s,type:`f32`,access:`read_write`}],declarations:`${Ae}
${m?``:F}`,body:`let vertexRow = index % ${d}u;
  let drawIndex = index / ${d}u;
  let coordinateOffset = positionsOffset + 2u * vertexRow;
  let mean = vec2f(positions[coordinateOffset], positions[coordinateOffset + 1u]);
  var state = DRAW_INVALID;
  var position = vec2f(getNaN());
  var errorBound = vec2f(0.0);
  if (validProbabilityPoint(mean)) {
    var deviation = vec2f(0.0);
    var displacement = vec2f(0.0);
    var roundingMagnitude = abs(mean);
    var validUncertainty = true;
    ${m?`var variance = vec2f(0.0);
    for (var factorIndex = 0u; factorIndex < ${f}u; factorIndex++) {
      let loadingOffset = uncertaintyValuesOffset + 2u * (vertexRow * ${f}u + factorIndex);
      let loading = vec2f(uncertaintyValues[loadingOffset], uncertaintyValues[loadingOffset + 1u]);
      let magnitude = bitcast<vec2f>(bitcast<vec2u>(loading) & vec2u(0x7fffffffu));
      if (!validProbabilityScale(magnitude.x) || !validProbabilityScale(magnitude.y)) {
        validUncertainty = false;
        break;
      }
      let normal = modeNormals[modeNormalsOffset + drawIndex * ${f}u + factorIndex];
      let contribution = loading * normal;
      displacement += contribution;
      roundingMagnitude += abs(contribution);
      variance += loading * loading;
    }
    deviation = sqrt(variance);`:`let deviationOffset = uncertaintyValuesOffset + 2u * vertexRow;
    deviation = vec2f(uncertaintyValues[deviationOffset], uncertaintyValues[deviationOffset + 1u]);
    validUncertainty = validProbabilityScale(deviation.x) && validProbabilityScale(deviation.y);
    if (validUncertainty && any(deviation > vec2f(0.0))) {
      let seed = parameters[parametersOffset];
      let scenario = parameters[parametersOffset + 1u];
      let normalX = counterRandomNormal(
        CounterRandomKey(seed, scenario, vertexRow, drawIndex, ${Me}u));
      let normalY = counterRandomNormal(
        CounterRandomKey(seed, scenario, vertexRow, drawIndex, ${Ne}u));
      displacement = deviation * vec2f(normalX, normalY);
      roundingMagnitude += abs(displacement);
    }`}
    if (validUncertainty) {
      state = polygonDrawState(mean, deviation);
      if (state <= DRAW_RANDOM) {
        let moving = deviation > vec2f(0.0);
        position = select(mean, mean + displacement, moving);
        // The mean and at most 16 products are combined with at most 16 additions.
        // 2^-17 times the sum of magnitudes covers their f32 rounding and rounding
        // in the magnitude sum itself. The normal floor covers underflow.
        errorBound = select(vec2f(0.0),
          max(roundingMagnitude * 0.00000762939453125, vec2f(1.17549435e-38)), moving);
        if (!isFiniteBits(position.x) || !isFiniteBits(position.y)) { state = DRAW_INVALID; }
      }
    }
  }
  sampledPositions[sampledPositionsOffset + 2u * index] = position.x;
  sampledPositions[sampledPositionsOffset + 2u * index + 1u] = position.y;
  vertexErrorBounds[vertexErrorBoundsOffset + 2u * index] = errorBound.x;
  vertexErrorBounds[vertexErrorBoundsOffset + 2u * index + 1u] = errorBound.y;
  vertexStates[vertexStatesOffset + index] = state;`}))}function Le(e,t,n,{polygon:i,points:a,standardDeviation:o,sampleCount:s,vertexStates:c,vertexErrorBounds:l,sampledPositions:u,classification:d,hierarchyValid:f,output:p}){let m=a.length,h=i.positions.length,g=m*s,_=r(e,`${n}-pair-metadata`,`uint32x3`,m),y=r(e,`${n}-draw-outcomes`,`uint32`,g),b=r(e,`${n}-draw-diagnostics`,`uint32`,g),x=r(e,`${n}-outcome-totals`,`uint32`,m),S=r(e,`${n}-diagnostic-totals`,`uint32`,m),C=r(e,`${n}-draw-segments`,`uint32`,m+1),{inside:w,boundary:T,uncertain:E}=v;t.push(I(e,{id:`${n}-vertex-draw-pair-metadata`,operation:H,variant:`vertex-draw-pair-metadata`,invocationCount:m,workgroupSize:U,bindings:[{name:`geometryOffsets`,view:i.geometryOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:i.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},{name:`hierarchyValid`,view:f,type:`u32`,access:`read`},{name:`points`,view:a,type:`f32`,access:`read`},{name:`deviations`,view:o,type:`f32`,access:`read`},{name:`pairMetadata`,view:_,type:`u32`,access:`read_write`}],declarations:Ae,body:`var firstRing = 0u;
  var lastRing = 0u;
  var state = DRAW_INVALID;
  if (hierarchyValid[hierarchyValidOffset] != 0u) {
    let polygonStart = geometryOffsets[geometryOffsetsOffset + index];
    let polygonEnd = geometryOffsets[geometryOffsetsOffset + index + 1u];
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    let firstVertex = ringOffsets[ringOffsetsOffset + ringStart];
    let lastVertex = ringOffsets[ringOffsetsOffset + ringEnd];
    if (polygonEnd - polygonStart <= 8u &&
        ringEnd - ringStart <= 16u &&
        lastVertex - firstVertex <= 256u) {
      var validStructure = true;
      for (var polygonRow = polygonStart; polygonRow < polygonEnd; polygonRow++) {
        if (polygonOffsets[polygonOffsetsOffset + polygonRow + 1u] ==
            polygonOffsets[polygonOffsetsOffset + polygonRow]) { validStructure = false; }
      }
      for (var ringRow = ringStart; ringRow < ringEnd; ringRow++) {
        if (ringOffsets[ringOffsetsOffset + ringRow + 1u] -
            ringOffsets[ringOffsetsOffset + ringRow] < 3u) { validStructure = false; }
      }
      let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
      let deviation = deviations[deviationsOffset + index];
      if (validStructure && validProbabilityPoint(point) && validProbabilityScale(deviation)) {
        firstRing = ringStart;
        lastRing = ringEnd;
        state = polygonDrawState(point, vec2f(deviation));
      }
    }
  }
  pairMetadata[pairMetadataOffset + 3u * index] = firstRing;
  pairMetadata[pairMetadataOffset + 3u * index + 1u] = lastRing;
  pairMetadata[pairMetadataOffset + 3u * index + 2u] = state;`})),l&&t.push(I(e,{id:`${n}-certify-component-contacts`,operation:H,variant:`vertex-draw-contact-certification`,invocationCount:g,workgroupSize:U,bindings:[{name:`classification`,view:d,type:`u32`,access:`read_write`},{name:`pairMetadata`,view:_,type:`u32`,access:`read`},{name:`ringOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},{name:`points`,view:a,type:`f32`,access:`read`},{name:`sampledPositions`,view:u,type:`f32`,access:`read`},{name:`vertexErrorBounds`,view:l,type:`f32`,access:`read`}],declarations:`
${V}
${je}
fn loadDrawVertex(drawVertex: u32) -> vec4f {
  let positionWord = sampledPositionsOffset + 2u * drawVertex;
  let errorWord = vertexErrorBoundsOffset + 2u * drawVertex;
  return vec4f(sampledPositions[positionWord], sampledPositions[positionWord + 1u],
    vertexErrorBounds[errorWord], vertexErrorBounds[errorWord + 1u]);
}`,body:`let classifiedWord = classificationOffset + index;
  if (classification[classifiedWord] != ${T}u) { return; }
  let pair = index % ${m}u;
  let drawVertexBase = (index / ${m}u) * ${h}u;
  let metadataWord = pairMetadataOffset + 3u * pair;
  // The original point draw has two moving axes when sigma is positive.
  // Only a fixed query can provide an exact coordinate for this contact check.
  if (pairMetadata[metadataWord + 2u] == DRAW_FIXED) {
    let query = vec2f(points[pointsOffset + 2u * pair], points[pointsOffset + 2u * pair + 1u]);
    for (var ringRow = pairMetadata[metadataWord]; ringRow < pairMetadata[metadataWord + 1u]; ringRow++) {
      let vertexStart = drawVertexBase + ringOffsets[ringOffsetsOffset + ringRow];
      let vertexEnd = drawVertexBase + ringOffsets[ringOffsetsOffset + ringRow + 1u];
      var previous = loadDrawVertex(vertexEnd - 1u);
      for (var vertexRow = vertexStart; vertexRow < vertexEnd; vertexRow++) {
        let current = loadDrawVertex(vertexRow);
        if (drawEdgeCertifiesContact(query, previous.xy, current.xy, previous.zw, current.zw)) {
          return;
        }
        previous = current;
      }
    }
  }
  classification[classifiedWord] = ${E}u;`})),t.push(I(e,{id:`${n}-encode-vertex-draw-outcomes`,operation:H,variant:`vertex-draw-outcomes`,invocationCount:g,workgroupSize:U,bindings:[{name:`pairMetadata`,view:_,type:`u32`,access:`read`},{name:`ringOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},{name:`classification`,view:d,type:`u32`,access:`read`},{name:`vertexStates`,view:c,type:`u32`,access:`read`},{name:`outcomes`,view:y,type:`u32`,access:`read_write`},{name:`diagnostics`,view:b,type:`u32`,access:`read_write`},{name:`segments`,view:C,type:`u32`,access:`read_write`}],declarations:V,body:`let pair = index / ${s}u;
  let drawIndex = index % ${s}u;
  let classifiedRow = drawIndex * ${m}u + pair;
  let firstRing = pairMetadata[pairMetadataOffset + 3u * pair];
  let lastRing = pairMetadata[pairMetadataOffset + 3u * pair + 1u];
  let vertexStart = ringOffsets[ringOffsetsOffset + firstRing];
  let vertexEnd = ringOffsets[ringOffsetsOffset + lastRing];
  var state = pairMetadata[pairMetadataOffset + 3u * pair + 2u];
  for (var vertexRow = vertexStart; vertexRow < vertexEnd; vertexRow++) {
    let drawVertex = drawIndex * ${h}u + vertexRow;
    state = max(state, vertexStates[vertexStatesOffset + drawVertex]);
  }
  let classified = classification[classificationOffset + classifiedRow];
  let usable = state <= DRAW_RANDOM && classified != ${E}u;
  let hit = usable && (classified == ${w}u || classified == ${T}u);
  let boundaryHit = usable && classified == ${T}u;
  let invalidDraw = state == DRAW_INVALID;
  let unresolvedDraw = !usable && !invalidDraw;
  outcomes[outcomesOffset + index] = u32(hit) | (u32(boundaryHit) << ${W}u);
  diagnostics[diagnosticsOffset + index] = u32(invalidDraw) | (u32(unresolvedDraw) << ${W}u) |
    select(0u, ${Fe}u, drawIndex == 0u && state == DRAW_RANDOM);
  if (drawIndex == 0u) { segments[segmentsOffset + pair] = index; }
  if (index == 0u) { segments[segmentsOffset + ${m}u] = ${g}u; }`}),...new P({id:`${n}-sum-vertex-draw-outcomes`,input:y,segmentOffsets:C,output:x,operation:`sum`}).getCommandNodes(e),...new P({id:`${n}-sum-vertex-draw-diagnostics`,input:b,segmentOffsets:C,output:S,operation:`sum`}).getCommandNodes(e),I(e,{id:`${n}-publish-vertex-draws`,operation:H,variant:`vertex-draw-probability`,invocationCount:m,workgroupSize:U,bindings:[{name:`outcomeTotals`,view:x,type:`u32`,access:`read`},{name:`diagnosticTotals`,view:S,type:`u32`,access:`read`},{name:`probability`,view:p.probability,type:`f32`,access:`read_write`},{name:`probabilityInterval`,view:p.probabilityInterval,type:`f32`,access:`read_write`},{name:`validity`,view:p.validity,type:`u32`,access:`read_write`},{name:`drawCounts`,view:p.drawCounts,type:`u32`,access:`read_write`}],declarations:oe,body:`let outcome = outcomeTotals[outcomeTotalsOffset + index];
  let diagnosticTotal = diagnosticTotals[diagnosticTotalsOffset + index];
  let invalidCount = diagnosticTotal & ${G}u;
  let unresolvedCount = (diagnosticTotal >> ${W}u) & ${G}u;
  let boundaryCount = outcome >> ${W}u;
  let valid = invalidCount == 0u && unresolvedCount == 0u;
  let estimate = f32(outcome & ${G}u) / f32(${s}u);
  // For Bernoulli trials, 2 exp(-2 n r²) = 0.05 gives this Hoeffding radius r.
  let halfWidth = select(0.0, sqrt(log(40.0) / (2.0 * f32(${s}u))),
    (diagnosticTotal & ${Fe}u) != 0u);
  probability[probabilityOffset + index] = select(getNaN(), estimate, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index] =
    select(getNaN(), max(0.0, estimate - halfWidth), valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index + 1u] =
    select(getNaN(), min(1.0, estimate + halfWidth), valid);
  validity[validityOffset + index] = u32(valid);
  drawCounts[drawCountsOffset + 3u * index] = invalidCount;
  drawCounts[drawCountsOffset + 3u * index + 1u] = unresolvedCount;
  drawCounts[drawCountsOffset + 3u * index + 2u] = boundaryCount;`}))}var K=`GPUProbabilisticGeometry`,q=64,Re=`
fn publishProbability(row: u32, interval: vec2f, valid: bool) {
  let estimate = interval.x + 0.5 * (interval.y - interval.x);
  probability[probabilityOffset + row] = select(getNaN(), estimate, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * row] = select(getNaN(), interval.x, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * row + 1u] = select(getNaN(), interval.y, valid);
  validity[validityOffset + row] = select(0u, 1u, valid);
}
`;function ze(e,t,n){let{points:i,predicate:a,output:o}=n,s=i.length,c=a.kind===`segment-buffer`||a.kind===`polygon`,l=[{name:`approximation`,view:o.status.approximation,type:`u32`,access:`read_write`},{name:`unresolvedCount`,view:o.status.unresolvedCount,type:`u32`,access:`read_write`}];if(s===0)return[I(e,{id:`${t}-empty`,operation:K,variant:`empty`,invocationCount:1,workgroupSize:q,bindings:o.areaVariance?[...l,...Oe(o.areaVariance)]:l,body:`approximation[approximationOffset] = 0u;
  unresolvedCount[unresolvedCountOffset] = 0u;${o.areaVariance?`
  areaApproximation[areaApproximationOffset] = 0u;
  areaUnresolvedCount[areaUnresolvedCountOffset] = 0u;`:``}`})];let u=a.kind===`polygon`?He(e,t,n,a):Ve(e,t,n,a),d=r(e,`${t}-valid-count`,`uint32`,1),f=e.createDataView(o.validity.buffer,{format:`uint32`,length:s,byteOffset:o.validity.byteOffset});return u.push(...new N({id:`${t}-count-valid`,input:f,output:d,operation:`sum`}).getCommandNodes(e)),u.push(I(e,{id:`${t}-status`,operation:K,variant:`batch-status`,invocationCount:1,workgroupSize:q,bindings:[...l,{name:`validCount`,view:d,type:`u32`,access:`read`}],body:`approximation[approximationOffset] = ${Number(c)}u;
  unresolvedCount[unresolvedCountOffset] = ${s}u - validCount[validCountOffset];`})),u}function Be(e){return[{name:`probability`,view:e.probability,type:`f32`,access:`read_write`},{name:`probabilityInterval`,view:e.probabilityInterval,type:`f32`,access:`read_write`},{name:`validity`,view:e.validity,type:`u32`,access:`read_write`}]}function Ve(e,t,{points:n,standardDeviation:i,output:a},o){let s=n.length,c={name:`deviations`,view:i,type:`f32`,access:`read`},l={name:`points`,view:n,type:`f32`,access:`read`},u=Be(a);if(o.kind===`distance`){let i=r(e,`${t}-mean-separations`,`float32`,s),a=r(e,`${t}-distance-metrics`,`float32x2`,s),d=m(e,()=>new fe({id:`${t}-mean-distance`,left:n,right:o.otherPoints,output:i}).addToGraph(e));return d.push(I(e,{id:`${t}-check-separations`,operation:K,variant:`distance-coordinate-check`,invocationCount:s,workgroupSize:q,bindings:[l,{name:`otherPoints`,view:o.otherPoints,type:`f32`,access:`read`},{name:`separations`,view:i,type:`f32`,access:`read`},{name:`radii`,view:o.radii,type:`f32`,access:`read`},{name:`distanceMetrics`,view:a,type:`f32`,access:`read_write`}],declarations:_e,body:`let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
  let other = vec2f(otherPoints[otherPointsOffset + 2u * index], otherPoints[otherPointsOffset + 2u * index + 1u]);
  let radius = radii[radiiOffset + index];
  var separation = getNaN();
  var signedGap = getNaN();
  if (validProbabilityPoint(point) && validProbabilityPoint(other) && validProbabilityScale(radius)) {
    separation = separations[separationsOffset + index];
    if (separation < MINIMUM_POSITIVE_SCALE) {
      // The upstream f32 length squares its inputs. Recover separations near that underflow.
      separation = getPlanarPointSegmentDistance(point, other, other);
    }
    signedGap = probabilityRadiusGap(point, other, separation, radius);
  }
  distanceMetrics[distanceMetricsOffset + 2u * index] = separation;
  distanceMetrics[distanceMetricsOffset + 2u * index + 1u] = signedGap;`})),d.push(I(e,{id:`${t}-distance-probability`,operation:K,variant:`rice-distance`,invocationCount:s,workgroupSize:q,bindings:[c,{name:`otherDeviations`,view:o.otherStandardDeviation,type:`f32`,access:`read`},{name:`radii`,view:o.radii,type:`f32`,access:`read`},{name:`distanceMetrics`,view:a,type:`f32`,access:`read`},...u],declarations:`${be}\n${Re}`,body:`let separation = distanceMetrics[distanceMetricsOffset + 2u * index];
  let signedGap = distanceMetrics[distanceMetricsOffset + 2u * index + 1u];
  let radius = radii[radiiOffset + index];
  let deviation = deviations[deviationsOffset + index];
  let otherDeviation = otherDeviations[otherDeviationsOffset + index];
  if (!isFiniteBits(separation) || !isFiniteBits(signedGap) ||
      !validProbabilityScale(deviation) || !validProbabilityScale(otherDeviation)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  let estimate = riceCDF(separation, radius, signedGap, length(vec2f(deviation, otherDeviation)));
  publishProbability(index, vec2f(estimate), isFiniteBits(estimate));`})),d}let d=o.kind===`segment-buffer`;return[I(e,{id:`${t}-${o.kind}`,operation:K,variant:o.kind,invocationCount:s,workgroupSize:q,bindings:[l,c,{name:`lineStarts`,view:o.lineStarts,type:`f32`,access:`read`},{name:`lineEnds`,view:o.lineEnds,type:`f32`,access:`read`},...d?[{name:`radii`,view:o.radii,type:`f32`,access:`read`}]:[],...u],declarations:`${d?Se:xe}\n${Re}`,body:`let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
  let lineStart = vec2f(lineStarts[lineStartsOffset + 2u * index], lineStarts[lineStartsOffset + 2u * index + 1u]);
  let lineEnd = vec2f(lineEnds[lineEndsOffset + 2u * index], lineEnds[lineEndsOffset + 2u * index + 1u]);
  let deviation = deviations[deviationsOffset + index];
  if (!validProbabilityPoint(point) || !validProbabilityPoint(lineStart) ||
      !validProbabilityPoint(lineEnd) || !validProbabilityScale(deviation)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  ${d?`let radius = radii[radiiOffset + index];
  if (!validProbabilityScale(radius)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  let bounds = segmentBufferProbabilityBounds(point, lineStart, lineEnd, radius, deviation);
  publishProbability(index, bounds, isFiniteBits(bounds.x) && isFiniteBits(bounds.y));`:`if (probabilityPointsCoincide(lineStart, lineEnd)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  let direction = lineEnd - lineStart;
  let axis = loadProbabilityAxis(direction);
  let normalProjection = leftNormalProjection(point, lineStart, lineEnd, dot(direction, axis));
  if (!isFiniteBits(normalProjection)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  var estimate = select(0.0, 1.0, normalProjection >= 0.0);
  if (deviation > 0.0) { estimate = normalCDF(normalProjection / deviation); }
  publishProbability(index, vec2f(estimate), isFiniteBits(estimate));`}`})]}function He(e,t,{points:n,standardDeviation:i,output:a},o){let s=n.length,c=o.sampleCount??1024,l=s*c,u=r(e,`${t}-sampled-points`,`float32x2`,l),d={name:`deviations`,view:i,type:`f32`,access:`read`},f=[I(e,{id:`${t}-sample-points`,operation:K,variant:`point-draws`,invocationCount:l,workgroupSize:q,bindings:[{name:`points`,view:n,type:`f32`,access:`read`},d,{name:`parameters`,view:o.parameters,type:`u32`,access:`read`},{name:`drawPoints`,view:u,type:`f32`,access:`read_write`}],declarations:`${z}\n${F}`,body:`let pair = index % ${s}u;
  let drawInPair = index / ${s}u;
  let point = vec2f(points[pointsOffset + 2u * pair], points[pointsOffset + 2u * pair + 1u]);
  let deviation = deviations[deviationsOffset + pair];
  var drawPoint = vec2f(getNaN());
  if (validProbabilityPoint(point) && validProbabilityScale(deviation)) {
    if (deviation == 0.0) {
      drawPoint = point;
    } else if (max(abs(point.x), abs(point.y)) * 1.1920928955078125e-7 <= deviation / 64.0) {
      // If mean-coordinate spacing is too coarse, do not collapse draws onto a boundary.
      let seed = parameters[parametersOffset];
      let scenario = parameters[parametersOffset + 1u];
      let normalX = counterRandomNormal(CounterRandomKey(seed, scenario, pair, drawInPair, 0u));
      let normalY = counterRandomNormal(CounterRandomKey(seed, scenario, pair, drawInPair, 1u));
      drawPoint = point + deviation * vec2f(normalX, normalY);
    }
  }
  drawPoints[drawPointsOffset + 2u * index] = drawPoint.x;
  drawPoints[drawPointsOffset + 2u * index + 1u] = drawPoint.y;`})];if(o.vertexUncertainty&&a.drawCounts){let{polygon:l,parameters:d,vertexUncertainty:p}=o,m=r(e,`${t}-vertex-draw-states`,`uint32`,l.positions.length*c),h=m.length>0?r(e,`${t}-vertex-draw-error-bounds`,`float32x2`,m.length):void 0,{classification:g,hierarchyValid:_,sampledPositions:v}=Ue(e,f,`${t}-polygon`,l,u,s,c,h?n=>Ie(e,f,t,l.positions,n,m,h,d,c,p):void 0);return Le(e,f,t,{polygon:l,points:n,standardDeviation:i,sampleCount:c,vertexStates:m,vertexErrorBounds:h,sampledPositions:v,classification:g,hierarchyValid:_,output:{...a,drawCounts:a.drawCounts}}),a.areaVariance&&ke(e,f,t,s,l,p,_,a.areaVariance),f}let p=(n,r)=>Ue(e,f,`${t}-${n}`,r,u,s,c),m=p(`polygon`,o.polygon),h=o.intersection?p(`intersection`,o.intersection):void 0,g=r(e,`${t}-votes`,`uint32`,l),_=r(e,`${t}-vote-totals`,`uint32`,s),y=r(e,`${t}-segments`,`uint32`,s+1),{inside:b,boundary:x,uncertain:S}=v;return f.push(I(e,{id:`${t}-encode-votes`,operation:K,variant:h?`intersection-votes`:`containment-votes`,invocationCount:l,workgroupSize:q,bindings:[{name:`firstClassification`,view:m.classification,type:`u32`,access:`read`},{name:`firstHierarchy`,view:m.hierarchyValid,type:`u32`,access:`read`},...h?[{name:`secondClassification`,view:h.classification,type:`u32`,access:`read`},{name:`secondHierarchy`,view:h.hierarchyValid,type:`u32`,access:`read`}]:[],{name:`votes`,view:g,type:`u32`,access:`read_write`},{name:`segments`,view:y,type:`u32`,access:`read_write`}],body:`let row = (index % ${c}u) * ${s}u + index / ${c}u;
  let first = firstClassification[firstClassificationOffset + row];
  ${h?`let second = secondClassification[secondClassificationOffset + row];`:`let second = ${b}u;`}
  let hit = (first == ${b}u || first == ${x}u) &&
    (second == ${b}u || second == ${x}u);
  let unresolved = first == ${S}u || second == ${S}u ||
    firstHierarchy[firstHierarchyOffset] == 0u${h?` || secondHierarchy[secondHierarchyOffset] == 0u`:``};
  votes[votesOffset + index] = select(select(0u, 1u, hit), ${c+1}u, unresolved);
  if (index % ${c}u == 0u) {
    segments[segmentsOffset + index / ${c}u] = index;
  }
  if (index == 0u) { segments[segmentsOffset + ${s}u] = ${l}u; }`})),f.push(...new P({id:`${t}-sum-votes`,input:g,segmentOffsets:y,output:_,operation:`sum`}).getCommandNodes(e)),f.push(I(e,{id:`${t}-polygon-probability`,operation:K,variant:`sampled-probability`,invocationCount:s,workgroupSize:q,bindings:[{name:`totals`,view:_,type:`u32`,access:`read`},d,...Be(a)],declarations:z,body:`let total = totals[totalsOffset + index];
  let valid = total <= ${c}u;
  let estimate = f32(total) / f32(${c}u);
  let halfWidth = select(0.0, sqrt(log(40.0) / (2.0 * f32(${c}u))),
    deviations[deviationsOffset + index] > 0.0);
  probability[probabilityOffset + index] = select(getNaN(), estimate, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index] =
    select(getNaN(), max(0.0, estimate - halfWidth), valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index + 1u] =
    select(getNaN(), min(1.0, estimate + halfWidth), valid);
  validity[validityOffset + index] = select(0u, 1u, valid);`})),f}function Ue(e,t,n,i,a,o,s,c){let l=i.polygonOffsets.length-1,u=i.ringOffsets.length-1,d=i.positions.length,f=i.storage===`resident-capacity`,p=Number(f),h=o+p,g=h*s,_=i.status?.complete,v=[{name:`geometryOffsets`,view:i.geometryOffsets,count:o,childCount:l,liveCount:`${o}u`,liveChildCount:`liveCounts.x`,copyName:`geometryCopy`},{name:`polygonOffsets`,view:i.polygonOffsets,count:l,childCount:u,liveCount:`liveCounts.x`,liveChildCount:`liveCounts.y`,copyName:`polygonCopy`},{name:`ringOffsets`,view:i.ringOffsets,count:u,childCount:d,liveCount:`liveCounts.y`,liveChildCount:`liveCounts.z`,copyName:`ringCopy`}],b=`
fn getResidentCounts() -> vec4u {
  let polygonCount = geometryOffsets[geometryOffsetsOffset + ${o}u];
  if (polygonCount > ${l}u) { return vec4u(0u); }
  let ringCount = polygonOffsets[polygonOffsetsOffset + polygonCount];
  if (ringCount > ${u}u) { return vec4u(0u); }
  let vertexCount = ringOffsets[ringOffsetsOffset + ringCount];
  if (vertexCount > ${d}u) { return vec4u(0u); }
  return vec4u(polygonCount, ringCount, vertexCount, 1u);
}`,x=v.map(({name:e,count:t,childCount:n,liveCount:r,liveChildCount:i})=>{let a=f?r:`${t}u`,o=f?i:`${n}u`;return`if (index <= ${a}) {
    let offset = ${e}[${e}Offset + index];
    if (index == 0u && offset != 0u) { valid = false; }
    ${f?`if (offset > ${o}) { valid = false; }`:`if (index == ${a} && offset != ${o}) { valid = false; }`}
    if (index < ${a} && offset > ${e}[${e}Offset + index + 1u]) { valid = false; }
  }`}),S=v.map(({name:e,view:t})=>({name:e,view:t,type:`u32`,access:`read`})),C=1+Math.max(o,l,u),w=r(e,`${n}-offset-checks`,`uint32`,C),T=r(e,`${n}-hierarchy-valid`,`uint32`,1);t.push(I(e,{id:`${n}-check-offsets`,operation:K,variant:f?`resident-polygon-hierarchy-check`:`polygon-hierarchy-check`,invocationCount:C,workgroupSize:q,bindings:[...S,..._?[{name:`inputComplete`,view:_,type:`u32`,access:`read`}]:[],{name:`offsetChecks`,view:w,type:`u32`,access:`read_write`}],declarations:f?b:void 0,body:`${f?`let liveCounts = getResidentCounts();`:``}
  var valid = ${f?`liveCounts.w != 0u`:`true`};
  ${_?`valid = valid && inputComplete[inputCompleteOffset] == 1u;`:``}
  ${x.join(`
  `)}
  offsetChecks[offsetChecksOffset + index] = select(0u, 1u, valid);`})),t.push(...new N({id:`${n}-reduce-offset-checks`,input:w,output:T,operation:`min`}).getCommandNodes(e));let E={name:`hierarchyValid`,view:T,type:`u32`,access:`read`},D=r(e,`${n}-masked-points`,`float32x2`,g);t.push(I(e,{id:`${n}-bounded-ranges`,operation:K,variant:`bounded-polygon-ranges`,invocationCount:g,workgroupSize:q,bindings:[...S,E,{name:`drawPoints`,view:a,type:`f32`,access:`read`},{name:`maskedPoints`,view:D,type:`f32`,access:`read_write`}],declarations:z,body:`var point = vec2f(getNaN());
  let pair = index % ${h}u;
  if (hierarchyValid[hierarchyValidOffset] != 0u${f?` && pair < ${o}u`:``}) {
    let polygonStart = geometryOffsets[geometryOffsetsOffset + pair];
    let polygonEnd = geometryOffsets[geometryOffsetsOffset + pair + 1u];
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    let vertexStart = ringOffsets[ringOffsetsOffset + ringStart];
    let vertexEnd = ringOffsets[ringOffsetsOffset + ringEnd];
    if (polygonEnd - polygonStart <= 8u &&
        ringEnd - ringStart <= 16u &&
        vertexEnd - vertexStart <= 256u) {
      ${f?`let drawRow = (index / ${h}u) * ${o}u + pair;`:``}
      point = vec2f(drawPoints[drawPointsOffset + 2u * ${f?`drawRow`:`index`}],
        drawPoints[drawPointsOffset + 2u * ${f?`drawRow`:`index`} + 1u]);
    }
  }
  maskedPoints[maskedPointsOffset + 2u * index] = point.x;
  maskedPoints[maskedPointsOffset + 2u * index + 1u] = point.y;`}));let O=v.map((e,t)=>({...e,parentStride:e.count+p,childStride:e.childCount+(t<v.length-1?p:0)})),[k,A,j]=O.map(({name:t,parentStride:i})=>r(e,`${n}-draw-${t}`,`uint32`,i*s+1));t.push(I(e,{id:`${n}-replicate-offsets`,operation:K,variant:`monotone-sample-hierarchy`,invocationCount:(C-1+p)*s+1,workgroupSize:q,bindings:[...S,E,{name:`geometryCopy`,view:k,type:`u32`,access:`read_write`},{name:`polygonCopy`,view:A,type:`u32`,access:`read_write`},{name:`ringCopy`,view:j,type:`u32`,access:`read_write`}],declarations:f?b:void 0,body:`let valid = hierarchyValid[hierarchyValidOffset] != 0u;
  ${f?`let liveCounts = getResidentCounts();`:``}
  ${O.map(({name:e,copyName:t,parentStride:n,childStride:r,liveCount:i})=>`if (index == ${n*s}u) {
    ${t}[${t}Offset + index] = ${r*s}u;
  } else if (index < ${n*s}u) {
    var offset = 0u;
    if (valid) {
      let copy = index / ${Math.max(1,n)}u;
      let sourceRow = index % ${Math.max(1,n)}u;
      ${f?`var localOffset = ${r}u;
      if (sourceRow <= ${i}) {
        localOffset = ${e}[${e}Offset + sourceRow];
      }
      offset = copy * ${r}u + localOffset;`:`offset = copy * ${r}u + ${e}[${e}Offset + sourceRow];`}
    }
    ${t}[${t}Offset + index] = offset;
  }`).join(`
  `)}`}));let M=r(e,`${n}-draw-vertices`,`float32x2`,d*s);d>0&&c?c(M):d>0&&t.push(I(e,{id:`${n}-replicate-vertices`,operation:K,variant:`polygon-vertex-copies`,invocationCount:M.length,workgroupSize:q,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`copies`,view:M,type:`f32`,access:`read_write`}],body:`let sourceRow = 2u * (index % ${d}u);
  copies[copiesOffset + 2u * index] = positions[positionsOffset + sourceRow];
  copies[copiesOffset + 2u * index + 1u] = positions[positionsOffset + sourceRow + 1u];`}));let P=r(e,`${n}-classifications`,`uint32`,g);if(t.push(...m(e,()=>new y({id:`${n}-classify`,points:D,polygonPositions:M,geometryOffsets:k,polygonOffsets:A,ringOffsets:j,output:P}).addToGraph(e))),!f)return{classification:P,hierarchyValid:T,sampledPositions:M};let F=r(e,`${n}-internal-live-classifications`,`uint32`,a.length);return t.push(I(e,{id:`${n}-restore-classification-order`,operation:K,variant:`resident-polygon-classification-order`,invocationCount:a.length,workgroupSize:q,bindings:[{name:`classifierOutput`,view:P,type:`u32`,access:`read`},{name:`classification`,view:F,type:`u32`,access:`read_write`}],body:`let sourceRow = (index / ${o}u) * ${h}u + index % ${o}u;
  classification[classificationOffset + index] = classifierOutput[classifierOutputOffset + sourceRow];`})),{classification:F,hierarchyValid:T,sampledPositions:M}}var We=`GPUProbabilisticGeometry`,Ge=[`geometryOffsets`,`polygonOffsets`,`ringOffsets`,`positions`],J=[`approximation`,`unresolvedCount`],Ke=2*Float32Array.BYTES_PER_ELEMENT,qe=4,Je=9,Ye=4,Xe=7,Ze=class{id;spatialContext;pairCount;estimatedCommandNodeCount;props;inputs;outputs;constructor(r){let s=i(r,[`id`,`spatialContext`,`points`,`standardDeviation`,`predicate`,`output`]),l=s.id??`probabilistic-geometry`,u={id:l,contributor:We},m=$e(l,s.predicate);t(l,s.output!=null,`output must provide probability, probabilityInterval, validity and status`);let v=i(s.output,[`probability`,`probabilityInterval`,`validity`,`drawCounts`,`areaVariance`,`status`]);t(l,v.status!=null&&typeof v.status==`object`,`output.status must provide approximation and unresolvedCount views`);let y=a(u,v.status,J),b=v.areaVariance,x;if(b!==void 0){t(l,m.kind===`polygon`&&m.vertexUncertainty!==void 0,`output.areaVariance requires predicate.vertexUncertainty on a single polygon operand`),t(l,typeof b==`object`&&!!b,`output.areaVariance must provide signedArea, variance, validity and status views`);let e=i(b,[`signedArea`,`variance`,`validity`,`status`]);t(l,e.status!=null&&typeof e.status==`object`,`output.areaVariance.status must provide approximation and unresolvedCount views`),x=Object.freeze({...e,status:a(u,e.status,J,`output.areaVariance.status`)})}let S=Object.freeze({...v,areaVariance:x,status:y}),C=n(l,s.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:S.areaVariance?`area`:`distance`});h(s.points,[`float32x2`],u,`points`);let w=s.points.length;p(l,`points.length`,w,0,Ce);let T={points:s.points,standardDeviation:s.standardDeviation};h(s.standardDeviation,[`float32`],u,`standardDeviation`),d(l,`standardDeviation`,s.standardDeviation,w);let E=(e,t,n)=>{let r=`predicate.${e}`;h(t,[n],u,r),d(l,r,t,w),T[r]=t},D=(e,t,n)=>{let r=+(t.storage===`resident-capacity`);for(let n of Ge){let r=t[n],i=`predicate.${e}.${n}`;h(r,[n===`positions`?`float32x2`:`uint32`],u,i),T[i]=r}let i=t.status?.complete;if(i!==void 0){let t=`predicate.${e}.status.complete`;h(i,[`uint32`],u,t),d(l,t,i,1),T[t]=i}d(l,`predicate.${e}.geometryOffsets`,t.geometryOffsets,w+1),Y(l,`predicate.${e}.positions`,t.positions);for(let n of[`polygonOffsets`,`ringOffsets`])p(l,`predicate.${e}.${n}.length`,t[n].length,1);for(let[i,a]of[[`positions`,t.positions.length],[`polygonOffsets`,t.polygonOffsets.length-1+r],[`ringOffsets`,t.ringOffsets.length-1+r]])f(l,`predicate.${e}.${i} replicated rows`,a*n,Te)};switch(m.kind){case`distance`:E(`otherPoints`,m.otherPoints,`float32x2`),E(`otherStandardDeviation`,m.otherStandardDeviation,`float32`),E(`radii`,m.radii,`float32`),Y(l,`points`,s.points),Y(l,`predicate.otherPoints`,m.otherPoints);break;case`segment-buffer`:E(`radii`,m.radii,`float32`),E(`lineStarts`,m.lineStarts,`float32x2`),E(`lineEnds`,m.lineEnds,`float32x2`);break;case`half-plane`:E(`lineStarts`,m.lineStarts,`float32x2`),E(`lineEnds`,m.lineEnds,`float32x2`);break;case`polygon`:{let e=m.sampleCount??1024;if(p(l,`predicate.sampleCount`,e,1,Ee),f(l,`points.length × predicate.sampleCount`,w*e,we),h(m.parameters,[`uint32`],u,`predicate.parameters`),d(l,`predicate.parameters`,m.parameters,2),T[`predicate.parameters`]=m.parameters,D(`polygon`,m.polygon,e),m.intersection&&D(`intersection`,m.intersection,e),m.vertexUncertainty?.kind===`independent`){let e=`predicate.vertexUncertainty.standardDeviation`,t=m.vertexUncertainty.standardDeviation;h(t,[`float32x2`],u,e),d(l,e,t,m.polygon.positions.length),T[e]=t}else if(m.vertexUncertainty?.kind===`covariance-factor`){let e=`predicate.vertexUncertainty.covarianceFactor`,{covarianceFactor:t,factorCount:n}=m.vertexUncertainty;h(t,[`float32x2`],u,e),d(l,e,t,m.polygon.positions.length*n),T[e]=t}break}}let O={};for(let[e,n,r]of[[`output.probability`,S.probability,`float32`],[`output.probabilityInterval`,S.probabilityInterval,`float32x2`],[`output.validity`,S.validity,`uint32`]])h(n,[r],u,e),t(l,n.length>=w,`${e} must have at least ${w} rows`),O[e]=n;if(m.kind===`polygon`&&m.vertexUncertainty){let e=`output.drawCounts`;t(l,S.drawCounts!=null,`${e} is required with predicate.vertexUncertainty`),h(S.drawCounts,[`uint32x3`],u,e),t(l,S.drawCounts.length>=w,`${e} must have at least ${w} rows`),O[e]=S.drawCounts}else t(l,S.drawCounts===void 0,`output.drawCounts requires predicate.vertexUncertainty`);for(let e of J){let t=`output.status.${e}`,n=y[e];h(n,[`uint32`],u,t),d(l,t,n,1),O[t]=n}if(S.areaVariance){for(let[e,n]of[[`signedArea`,`float32`],[`variance`,`float32`],[`validity`,`uint32`]]){let r=`output.areaVariance.${e}`,i=S.areaVariance[e];h(i,[n],u,r),t(l,i.length>=w,`${r} must have at least ${w} rows`),O[r]=i}for(let e of J){let t=`output.areaVariance.status.${e}`,n=S.areaVariance.status[e];h(n,[`uint32`],u,t),d(l,t,n,1),O[t]=n}}_(l,O,T),c(l,O,{strictAlignedBindings:!0}),o(l,O,T);for(let[n,r]of Object.entries({...T,...O}))t(l,(r.buffer.usage&e.STORAGE)!==0,`${n} buffer usage must include Buffer.STORAGE`);let k=m.kind===`polygon`?4+Je*(m.intersection?2:1)+Number(m.polygon.storage===`resident-capacity`)+Number(m.intersection?.storage===`resident-capacity`)+(m.vertexUncertainty?Ye:0):m.kind===`distance`?3:1,A=S.areaVariance?Xe:0,j=w===0?1:k+qe+1+A;g(l,j),this.id=l,this.spatialContext=C,this.pairCount=w,this.estimatedCommandNodeCount=j,this.props=Object.freeze({...s,id:l,spatialContext:C,predicate:m,output:S}),this.inputs=Object.freeze(T),this.outputs=Object.freeze(O)}getCommandNodes(e){let{id:t,pairCount:n,props:r}=this,i={"output.status.approximation":r.output.status.approximation,"output.status.unresolvedCount":r.output.status.unresolvedCount};if(r.output.areaVariance&&n===0)for(let e of J)i[`output.areaVariance.status.${e}`]=r.output.areaVariance.status[e];u(t,e,[...Object.values(this.inputs),...Object.values(this.outputs)]);let a=n===0?i:{...this.inputs,...this.outputs};if(n>0&&r.predicate.kind===`polygon`&&r.predicate.vertexUncertainty&&r.predicate.polygon.positions.length===0){delete a[`predicate.polygon.positions`];let e=r.predicate.vertexUncertainty.kind===`independent`?`standardDeviation`:`covarianceFactor`;delete a[`predicate.vertexUncertainty.${e}`]}if(s(e,t,a),n>0&&r.predicate.kind===`polygon`){let i=r.predicate.sampleCount??1024,a=n*i,{polygon:o,intersection:s}=r.predicate,c=e=>{let t=+(e.storage===`resident-capacity`);return Math.max(Math.max(1,e.positions.length*i)*8,((n+t)*i+1)*4,(n+t)*i*8,((e.polygonOffsets.length-1+t)*i+1)*4,((e.ringOffsets.length-1+t)*i+1)*4)},u=Math.max(a*8,(a+1)*4,c(o),s?c(s):0,r.predicate.vertexUncertainty?n*12:0,o.positions.length>0&&r.predicate.vertexUncertainty?.kind===`covariance-factor`?i*r.predicate.vertexUncertainty.factorCount*4:0);l(e.device,t,`polygon draw scratch`,u,`reduce points.length, predicate.sampleCount or polygon hierarchy sizes`),f(t,`polygon draw scratch byte length`,u,e.device.limits.maxBufferSize)}return ze(e,t,r)}};function Y(e,n,r){t(e,r.byteOffset%Ke===0,`${n}.byteOffset must be a multiple of ${Ke} bytes`)}function Qe(e,n,r){t(e,typeof r==`object`&&!!r,`predicate.${n} must provide geometryOffsets, polygonOffsets, ringOffsets and positions`);let a=i(r,[...Ge,`storage`,`status`]);return t(e,a.storage===void 0||a.storage===`compact`||a.storage===`resident-capacity`,`predicate.${n}.storage must be compact or resident-capacity`),a.status===void 0?a:(t(e,a.status!==null&&typeof a.status==`object`,`predicate.${n}.status must be an object with an optional complete view`),Object.freeze({...a,status:i(a.status,[`complete`])}))}function $e(e,n){t(e,typeof n==`object`&&!!n,`predicate must be a distance, half-plane, segment-buffer or polygon object`);let r=n.kind;switch(t(e,r===`distance`||r===`half-plane`||r===`segment-buffer`||r===`polygon`,`predicate.kind must be distance, half-plane, segment-buffer or polygon`),r){case`distance`:return Object.freeze({...i(n,[`otherPoints`,`otherStandardDeviation`,`radii`]),kind:r});case`half-plane`:return Object.freeze({...i(n,[`lineStarts`,`lineEnds`]),kind:r});case`segment-buffer`:return Object.freeze({...i(n,[`lineStarts`,`lineEnds`,`radii`]),kind:r});case`polygon`:{let a=i(n,[`polygon`,`intersection`,`vertexUncertainty`,`sampleCount`,`parameters`]),o=a.vertexUncertainty===void 0?void 0:et(e,a.vertexUncertainty);return t(e,!o||a.intersection===void 0,`predicate.intersection must be omitted with predicate.vertexUncertainty`),Object.freeze({...a,kind:r,vertexUncertainty:o,polygon:Qe(e,`polygon`,a.polygon),intersection:a.intersection===void 0?void 0:Qe(e,`intersection`,a.intersection)})}}}function et(e,n){t(e,typeof n==`object`&&!!n,`predicate.vertexUncertainty must be an independent or covariance-factor object`);let r=n.kind;if(t(e,r===`independent`||r===`covariance-factor`,`predicate.vertexUncertainty.kind must be independent or covariance-factor`),r===`independent`)return Object.freeze({...i(n,[`standardDeviation`]),kind:r});let a=i(n,[`factorCount`,`covarianceFactor`]);return p(e,`predicate.vertexUncertainty.factorCount`,a.factorCount,1,16),Object.freeze({...a,kind:r})}var X=56,Z=36,Q=2016,tt=.05,$=[.5,.5],nt=le({parameters:de,caption:`Synthetic planar pairs. Color shows the probability of lying within the radius.`,createInputs({world:e}){let t=[0,0,e.width,e.height],n=new Float32Array(Q*2);for(let e=0;e<Z;e++)for(let r=0;r<X;r++)n.set(ue(X,Z,t,r,e),(e*X+r)*2);return{points:n,reference:[e.width*$[0],e.height*(1-$[1])]}},build(e,t){let n=e.allocate(`other-points`,`float32x2`,Q),r=e.allocate(`standard-deviation`,`float32`,Q),i=e.allocate(`radii`,`float32`,Q),a=e.allocate(`probability`,`float32`,Q);e.graph.add(new Ze({points:e.upload(`points`,`float32x2`,t.points).view,standardDeviation:r.view,spatialContext:{coordinateSpace:`planar`,metric:`native`},predicate:{kind:`distance`,otherPoints:n.view,otherStandardDeviation:e.upload(`other-standard-deviation`,`float32`,new Float32Array(Q).fill(tt)).view,radii:i.view},output:{probability:a.view,probabilityInterval:e.allocate(`probability-interval`,`float32x2`,Q).view,validity:e.allocate(`validity`,`uint32`,Q).view,status:{approximation:e.allocate(`approximation`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view}}}));let o=new Float32Array(Q*2),s=new Float32Array(Q),c=new Float32Array(Q);return{outputs:{otherPoints:n,probability:a},update(e){for(let e=0;e<Q;e++)o.set(t.reference,e*2);n.write(o),r.write(s.fill(e.standardDeviation)),i.write(c.fill(e.radii))}}},interaction:{kind:`drag`,hint:`move reference point`,rest:$,resolve(e,{inputs:t,values:n}){let r=[e.x,e.y],i=r[0]!==t.reference[0]||r[1]!==t.reference[1];return t.reference=r,{rerun:i,glyphs:[{shape:`ring`,at:r,radius:n.radii,dashed:!0},{shape:`crosshair`,at:r}],readout:`Radius ${n.radii.toFixed(2)} · σ ${n.standardDeviation.toFixed(2)}`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.otherPoints,count:1,radius:4},{layer:`raster`,values:e.probability,columns:X,rows:Z,range:[0,1],smoothing:!0}]});export{nt as default};