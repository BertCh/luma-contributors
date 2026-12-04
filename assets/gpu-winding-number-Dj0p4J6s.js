import{t as e}from"./spatial-frame-crs-B4qvVcj_.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{C as n,D as r,F as i,M as a,N as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as m,r as h}from"./analysis-validation-error-CvcPbFHS.js";import{d as g,n as _}from"./construction-snapshot-DoJVhTks.js";import{s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as b}from"./binary-search-wgsl-KqEjkes6.js";import{l as x,p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./exact-orientation-wgsl-Dp1z44NC.js";var T=`
${w}

// A float32 coordinate is a significand of up to 24 bits times a power of two in [-149, 104].
// The homogeneous determinant has at most 24 triple products. Its smallest possible bit is
// 2^-447 and each sign's sum is below 2^389. Twenty-seven words cover the entire finite range.
const WINDING_DETERMINANT_BASE_EXPONENT: i32 = -447;

fn windingSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

fn windingUnbiasedExponent(bits: u32) -> i32 {
  return i32((bits >> 23u) & 0xffu) - 127;
}

fn windingCoordinateExponent(bits: u32) -> i32 {
  return max(-126, windingUnbiasedExponent(bits)) - 23;
}

fn windingTripleProduct(first: u32, second: u32, third: u32) -> vec3u {
  let firstProduct = multiply24(first, second);
  // Two 24-bit digits, multiplied by the third significand using the shared exact product.
  let lower = multiply24(firstProduct.x & 0xffffffu, third);
  let upper = multiply24(((firstProduct.x >> 24u) & 0xffu) | (firstProduct.y << 8u), third);
  let middleDigit = (((lower.x >> 24u) & 0xffu) | (lower.y << 8u)) + (upper.x & 0xffffffu);
  let highDigit = (((upper.x >> 24u) & 0xffu) | (upper.y << 8u)) + (middleDigit >> 24u);
  return vec3u((lower.x & 0xffffffu) | (middleDigit << 24u),
    ((middleDigit & 0xffffffu) >> 8u) | (highDigit << 16u), highDigit >> 16u);
}

fn windingAddProduct(words: ptr<function, array<u32, 27>>, product: vec3u, shift: u32) {
  let firstWord = shift / 32u;
  let offset = shift % 32u;
  let low = product.x << offset;
  var middle = product.y << offset;
  var high = product.z << offset;
  var spill = 0u;
  if (offset != 0u) {
    let remaining = 32u - offset;
    let spillMask = (1u << offset) - 1u;
    middle |= (product.x >> remaining) & spillMask;
    high |= (product.y >> remaining) & spillMask;
    spill = (product.z >> remaining) & spillMask;
  }
  var carry = 0u;
  for (var slot = firstWord; slot < 27u; slot++) {
    let relative = slot - firstWord;
    var addend = 0u;
    if (relative == 0u) { addend = low; }
    else if (relative == 1u) { addend = middle; }
    else if (relative == 2u) { addend = high; }
    else if (relative == 3u) { addend = spill; }
    else if (carry == 0u) { break; }
    let previous = (*words)[slot];
    let partial = previous + addend;
    let total = partial + carry;
    carry = select(0u, 1u, partial < previous || total < partial);
    (*words)[slot] = total;
  }
}

// Return a signed significand in [1, 2) in magnitude as bits and the leading bit index.
// A zero significand means exact coplanarity. Expand on the homogeneous column before any
// coordinate differences are rounded: det(a-q,b-q,c-q) = det(a,b,c) - det(q,b,c) -
// det(q,c,a) - det(q,a,b).
fn windingExactDeterminant(first: vec3f, second: vec3f, third: vec3f, queryPoint: vec3f) -> vec2u {
  var points = array<vec3u, 4>(bitcast<vec3u>(first), bitcast<vec3u>(second),
    bitcast<vec3u>(third), bitcast<vec3u>(queryPoint));
  var positive: array<u32, 27>;
  var negative: array<u32, 27>;
  for (var omitted = 0u; omitted < 4u; omitted++) {
    let left = points[select(0u, 1u, omitted == 0u)];
    let middle = points[select(1u, 2u, omitted <= 1u)];
    let right = points[select(2u, 3u, omitted <= 2u)];
    for (var term = 0u; term < 6u; term++) {
      let axis = term % 3u;
      let nextAxis = (axis + 1u) % 3u;
      let lastAxis = (axis + 2u) % 3u;
      let oddPermutation = term >= 3u;
      let leftBits = left[axis];
      let middleBits = middle[select(nextAxis, lastAxis, oddPermutation)];
      let rightBits = right[select(lastAxis, nextAxis, oddPermutation)];
      let leftSignificand = windingSignificand(leftBits);
      let middleSignificand = windingSignificand(middleBits);
      let rightSignificand = windingSignificand(rightBits);
      if (leftSignificand == 0u || middleSignificand == 0u || rightSignificand == 0u) { continue; }
      let exponent = windingCoordinateExponent(leftBits) + windingCoordinateExponent(middleBits) +
        windingCoordinateExponent(rightBits);
      let shift = u32(exponent - WINDING_DETERMINANT_BASE_EXPONENT);
      let product = windingTripleProduct(leftSignificand, middleSignificand, rightSignificand);
      let invertTerm = oddPermutation != ((omitted & 1u) == 0u);
      let negativeCoordinates = ((leftBits ^ middleBits ^ rightBits) >> 31u) != 0u;
      if (negativeCoordinates != invertTerm) {
        windingAddProduct(&negative, product, shift);
      } else {
        windingAddProduct(&positive, product, shift);
      }
    }
  }

  var signBit = 0u;
  for (var slot = 27u; slot > 0u; slot--) {
    let larger = positive[slot - 1u];
    let smaller = negative[slot - 1u];
    if (larger != smaller) {
      signBit = select(0u, 0x80000000u, larger < smaller);
      break;
    }
  }

  var borrow = 0u;
  var highestWord = 0u;
  var highestSlot = 0u;
  var precedingWord = 0u;
  var lowerWord = 0u;
  for (var slot = 0u; slot < 27u; slot++) {
    let larger = select(positive[slot], negative[slot], signBit != 0u);
    let smaller = select(negative[slot], positive[slot], signBit != 0u);
    let difference = larger - smaller - borrow;
    borrow = select(0u, 1u, larger < smaller || (larger == smaller && borrow != 0u));
    if (difference != 0u) {
      highestWord = difference;
      highestSlot = slot;
      lowerWord = precedingWord;
    }
    precedingWord = difference;
  }
  if (highestWord == 0u) { return vec2u(0u); }

  let highestBit = 31u - countLeadingZeros(highestWord);
  var leadingBits = 0u;
  if (highestBit >= 23u) {
    leadingBits = highestWord >> (highestBit - 23u);
  } else {
    let fractionalBits = 23u - highestBit;
    let lowerMask = (1u << fractionalBits) - 1u;
    leadingBits = (highestWord << fractionalBits) | ((lowerWord >> (32u - fractionalBits)) & lowerMask);
  }
  let leadingBit = highestSlot * 32u + highestBit;
  return vec2u(signBit | 0x3f800000u | (leadingBits & 0x7fffffu), leadingBit);
}

fn windingOrientation2D(first: vec2f, second: vec2f, third: vec2f) -> i32 {
  // The homogeneous form also covers coordinates beyond the shared 2D predicate's
  // product-exponent span. Its significand products use the shared exact multiply24.
  let exact = windingExactDeterminant(vec3f(first, 1.0), vec3f(second, 1.0),
    vec3f(third, 1.0), vec3f(0.0));
  return i32(sign(bitcast<f32>(exact.x)));
}
`,E=.5,D=16384,O=65536,k=1048576;function A(e=E,t=`winding-number`){return d(t,`threshold`,e),new Float32Array([e])}var j=`GPUWindingNumber`,M=`
const INVALID_WINDING_BITS: u32 = 0xffffffffu;
`,N=`
${S}

fn windingFinite(point: vec3f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z);
}

fn windingMaximumMagnitude(value: vec3f) -> f32 {
  return max(abs(value.x), max(abs(value.y), abs(value.z)));
}

const WINDING_DIRECTION_SCALE: f32 = 1.8446744073709552e19; // 2^64
const WINDING_DIRECTION_INVERSE_SCALE: f32 = 5.421010862427522e-20; // 2^-64
// Rays are bounded by one per component. This margin covers rounding in the subtractions,
// divisions and up to six determinant products. In the ambiguous band use original coordinates.
const WINDING_DETERMINANT_FILTER: f32 = 1.0e-5;
const WINDING_PI: f32 = 3.141592653589793;

fn windingDownscaleCoordinate(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 0xffu;
  if (exponent > 64u) {
    // Scale the operands before subtracting. An integer exponent change prevents a shader
    // compiler from factoring the scale out of the subtraction and overflowing it.
    return bitcast<f32>(bits - (64u << 23u));
  }
  return value * WINDING_DIRECTION_INVERSE_SCALE;
}

fn windingDownscalePoint(point: vec3f) -> vec3f {
  return vec3f(windingDownscaleCoordinate(point.x),
    windingDownscaleCoordinate(point.y), windingDownscaleCoordinate(point.z));
}

// The angle identities are homogeneous in each ray. Ignore identical coordinates when
// choosing whether to scale, so a large shared origin preserves small orthogonal differences.
fn windingDifference(endpoint: vec3f, origin: vec3f) -> vec4f {
  let operandMagnitude = max(abs(endpoint), abs(origin));
  let needsRebase = (endpoint.x != origin.x && operandMagnitude.x > WINDING_DIRECTION_SCALE) ||
    (endpoint.y != origin.y && operandMagnitude.y > WINDING_DIRECTION_SCALE) ||
    (endpoint.z != origin.z && operandMagnitude.z > WINDING_DIRECTION_SCALE);
  var direction: vec3f;
  var exponent = 0.0;
  if (needsRebase) {
    direction = windingDownscalePoint(endpoint) - windingDownscalePoint(origin);
    exponent = 64.0;
  } else {
    direction = endpoint - origin;
  }
  let magnitude = windingMaximumMagnitude(direction);
  // Keep the reciprocal used by division in the normal float32 range.
  if (magnitude < WINDING_DIRECTION_INVERSE_SCALE) {
    direction *= WINDING_DIRECTION_SCALE;
    exponent -= 64.0;
  }
  return vec4f(direction, exponent);
}

fn windingDirection(difference: vec3f) -> vec3f {
  let conditionedMagnitude = windingMaximumMagnitude(difference);
  if (conditionedMagnitude == 0.0) { return vec3f(0.0); }
  return difference / conditionedMagnitude;
}

`,P=`
override POSITION_COUNT: u32;
const WINDING_DENOMINATOR_FILTER: f32 = 1.0e-4;

fn windingProject(point: vec3f, axis: u32) -> vec2f {
  if (axis == 0u) { return point.yz; }
  if (axis == 1u) { return point.zx; }
  return point.xy;
}

fn windingCoplanarAngle(first: vec3f, second: vec3f, third: vec3f, queryPoint: vec3f) -> u32 {
  for (var axis = 0u; axis < 3u; axis++) {
    let firstProjection = windingProject(first, axis);
    let secondProjection = windingProject(second, axis);
    let thirdProjection = windingProject(third, axis);
    let orientation = windingOrientation2D(firstProjection, secondProjection, thirdProjection);
    if (orientation == 0) { continue; }
    let queryProjection = windingProject(queryPoint, axis);
    let onTriangle =
      windingOrientation2D(firstProjection, secondProjection, queryProjection) * orientation >= 0 &&
      windingOrientation2D(secondProjection, thirdProjection, queryProjection) * orientation >= 0 &&
      windingOrientation2D(thirdProjection, firstProjection, queryProjection) * orientation >= 0;
    return select(0u, INVALID_WINDING_BITS, onTriangle);
  }
  // A triangle is degenerate only if all three coordinate projections have zero area.
  return 0u;
}

fn windingNormalizeDeterminant(exact: vec2u, first: vec4f, second: vec4f, third: vec4f) -> f32 {
  let firstBits = bitcast<u32>(windingMaximumMagnitude(first.xyz));
  let secondBits = bitcast<u32>(windingMaximumMagnitude(second.xyz));
  let thirdBits = bitcast<u32>(windingMaximumMagnitude(third.xyz));
  let firstSignificand = bitcast<f32>((firstBits & 0x7fffffu) | 0x3f800000u);
  let secondSignificand = bitcast<f32>((secondBits & 0x7fffffu) | 0x3f800000u);
  let thirdSignificand = bitcast<f32>((thirdBits & 0x7fffffu) | 0x3f800000u);
  let quotient = bitcast<f32>(exact.x) / (firstSignificand * secondSignificand * thirdSignificand);
  let quotientBits = bitcast<u32>(quotient);
  let exponent = i32(exact.y) + WINDING_DETERMINANT_BASE_EXPONENT + windingUnbiasedExponent(quotientBits) -
    (windingUnbiasedExponent(firstBits) + windingUnbiasedExponent(secondBits) +
     windingUnbiasedExponent(thirdBits)) - i32(first.w + second.w + third.w);
  if (exponent < -126) { return 0.0; }
  return bitcast<f32>((quotientBits & 0x807fffffu) | (u32(exponent + 127) << 23u));
}

fn windingOpposedPairDenominator(
  first: vec3f, second: vec3f, third: vec3f,
  firstLength: f32, secondLength: f32, thirdLength: f32
) -> f32 {
  // Group the four terms around the most opposed pair. Rationalize |a||b| + a·b
  // using |a×b|² and |b| - |a| using (b-a)·(a+b), so both retain their small residuals.
  let sum = first + second;
  let product = cross(first, sum);
  let complement = dot(product, product) / (firstLength * secondLength - dot(first, second));
  let lengthDifference = dot(second - first, sum) / (firstLength + secondLength);
  let weightedSum = secondLength * sum - lengthDifference * second;
  return thirdLength * complement + dot(third, weightedSum);
}

fn windingAngleBits(queryPoint: vec3f, triangle: u32) -> u32 {
  let address = trianglesOffset + triangle * 3u;
  let firstRow = triangles[address];
  let secondRow = triangles[address + 1u];
  let thirdRow = triangles[address + 2u];
  if (max(firstRow, max(secondRow, thirdRow)) >= POSITION_COUNT) {
    return INVALID_WINDING_BITS;
  }
  let first = windingPosition(firstRow);
  let second = windingPosition(secondRow);
  let third = windingPosition(thirdRow);
  if (!windingFinite(first) || !windingFinite(second) || !windingFinite(third)) {
    return INVALID_WINDING_BITS;
  }

  if (all(first == second) || all(second == third) || all(third == first)) { return 0u; }

  let firstDifference = windingDifference(first, queryPoint);
  let secondDifference = windingDifference(second, queryPoint);
  let thirdDifference = windingDifference(third, queryPoint);
  let firstRay = windingDirection(firstDifference.xyz);
  let secondRay = windingDirection(secondDifference.xyz);
  let thirdRay = windingDirection(thirdDifference.xyz);
  var determinant = dot(firstRay, cross(secondRay, thirdRay));
  var orientation = sign(determinant);
  if (abs(determinant) <= WINDING_DETERMINANT_FILTER) {
    let exact = windingExactDeterminant(first, second, third, queryPoint);
    if (exact.x == 0u) { return windingCoplanarAngle(first, second, third, queryPoint); }
    if (all(firstRay == vec3f(0.0)) || all(secondRay == vec3f(0.0)) ||
        all(thirdRay == vec3f(0.0))) { return INVALID_WINDING_BITS; }
    orientation = sign(bitcast<f32>(exact.x));
    determinant = windingNormalizeDeterminant(exact, firstDifference, secondDifference, thirdDifference);
  }

  // Van Oosterom and Strackee: atan2 of the signed triple product and the norm/dot sum.
  // This returns the half solid angle, so it uses the same 2*pi normalizer as the ring angle.
  let firstLength = length(firstRay);
  let secondLength = length(secondRay);
  let thirdLength = length(thirdRay);
  let lengthProduct = firstLength * secondLength * thirdLength;
  let firstSecond = dot(firstRay, secondRay) * thirdLength;
  let secondThird = dot(secondRay, thirdRay) * firstLength;
  let thirdFirst = dot(thirdRay, firstRay) * secondLength;
  var denominator = lengthProduct + firstSecond + secondThird + thirdFirst;
  if (abs(denominator) <= WINDING_DENOMINATOR_FILTER * lengthProduct) {
    // Each weighted dot is its pair's cosine multiplied by the same product of lengths.
    if (firstSecond <= min(secondThird, thirdFirst)) {
      denominator = windingOpposedPairDenominator(
        firstRay, secondRay, thirdRay, firstLength, secondLength, thirdLength);
    } else if (secondThird <= thirdFirst) {
      denominator = windingOpposedPairDenominator(
        secondRay, thirdRay, firstRay, secondLength, thirdLength, firstLength);
    } else {
      denominator = windingOpposedPairDenominator(
        thirdRay, firstRay, secondRay, thirdLength, firstLength, secondLength);
    }
  }
  // Preserve the exact side of the plane if the normalized determinant underflows.
  if (determinant == 0.0 && denominator < 0.0) {
    return bitcast<u32>(orientation * WINDING_PI);
  }
  return bitcast<u32>(guardedAtan2(determinant, denominator));
}
`,F=`
fn windingAngleBits(queryPoint: vec3f, edge: u32) -> u32 {
  let first = windingPosition(edge);
  let second = windingPosition(successors[successorsOffset + edge]);
  if (!windingFinite(first) || !windingFinite(second)) {
    return INVALID_WINDING_BITS;
  }
  if (all(first == second)) { return 0u; }
  let firstRay = windingDirection(windingDifference(first, queryPoint).xyz).xy;
  let secondRay = windingDirection(windingDifference(second, queryPoint).xyz).xy;
  var determinant = firstRay.x * secondRay.y - firstRay.y * secondRay.x;
  let alignment = dot(firstRay, secondRay);
  if (abs(determinant) <= WINDING_DETERMINANT_FILTER) {
    let orientation = windingOrientation2D(first.xy, second.xy, queryPoint.xy);
    if (orientation == 0) {
      let onSegment = all(queryPoint.xy >= min(first.xy, second.xy)) &&
        all(queryPoint.xy <= max(first.xy, second.xy));
      return select(0u, INVALID_WINDING_BITS, onSegment);
    }
    if (determinant == 0.0 && alignment < 0.0) {
      return bitcast<u32>(f32(orientation) * WINDING_PI);
    }
    determinant = f32(orientation) * abs(determinant);
  }
  return bitcast<u32>(guardedAtan2(determinant, alignment));
}
`;function I(e,t){return`
fn ${e===`positions`?`windingPosition`:`windingQuery`}(row: u32) -> vec3f {
  let address = ${e}Offset + row * ${t}u;
  return vec3f(${e}[address], ${e}[address + 1u], ${t===3?`${e}[address + 2u]`:`0.0`});
}
`}function L(e,t,n,r){let i=g(e,`${t}-ring-topology-invalid`,`uint32`,1),a={name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},o=[y(e,{id:`${t}-reset-ring-topology`,operation:j,view:i,type:`u32`,value:`0u`}),v(e,{id:`${t}-validate-ring-offsets`,operation:j,variant:`validate-ring-offsets`,invocationCount:n.ringOffsets.length,bindings:[a,{name:`topologyInvalid`,view:i,type:`atomic<u32>`,access:`read_write`}],declarations:`override POSITION_COUNT: u32;
override OFFSET_COUNT: u32;`,constants:{POSITION_COUNT:n.positions.length,OFFSET_COUNT:n.ringOffsets.length},body:`
let start = ringOffsets[ringOffsetsOffset + index];
var valid = start <= POSITION_COUNT;
if (index == 0u) { valid = valid && start == 0u; }
if (index + 1u == OFFSET_COUNT) {
  valid = valid && start == POSITION_COUNT;
} else {
  let end = ringOffsets[ringOffsetsOffset + index + 1u];
  valid = valid && end >= start && end - start >= 3u;
}
if (!valid) { atomicOr(&topologyInvalid[topologyInvalidOffset], 1u); }
`})];if(r===0)return{nodes:o,topologyInvalid:i,successors:void 0};let s=g(e,`${t}-ring-successors`,`uint32`,r);return o.push(v(e,{id:`${t}-find-ring-successors`,operation:j,variant:`find-ring-successors`,invocationCount:r,bindings:[a,{name:`topologyInvalid`,view:i,type:`u32`,access:`read`},{name:`successors`,view:s,type:`u32`,access:`read_write`}],declarations:`override OFFSET_COUNT: u32;
${b(`ringOffsets`)}`,constants:{OFFSET_COUNT:n.ringOffsets.length},body:`
if (topologyInvalid[topologyInvalidOffset] != 0u) { return; }
let endOffset = upperBoundRingOffsets(1u, OFFSET_COUNT, index);
let end = ringOffsets[ringOffsetsOffset + endOffset];
let start = ringOffsets[ringOffsetsOffset + endOffset - 1u];
successors[successorsOffset + index] = select(index + 1u, start, index + 1u == end);
`})),{nodes:o,topologyInvalid:i,successors:s}}function R(e,t){let{id:n,props:r,primitiveCount:i,processedTileCount:a}=t,o=r.queries.length,s=o===0||a===Math.ceil(i/64),c=v(e,{id:`${n}-publish-status`,operation:j,variant:`publish-status`,invocationCount:1,bindings:[{name:`iterationCount`,view:r.output.status.iterationCount,type:`u32`,access:`read_write`},{name:`converged`,view:r.output.status.converged,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:r.output.status.iterationLimitReached,type:`u32`,access:`read_write`}],declarations:`override PROCESSED_TILE_COUNT: u32;
override COMPLETE_TRAVERSAL: u32;`,constants:{PROCESSED_TILE_COUNT:a,COMPLETE_TRAVERSAL:Number(s)},body:`
iterationCount[iterationCountOffset] = PROCESSED_TILE_COUNT;
converged[convergedOffset] = COMPLETE_TRAVERSAL;
iterationLimitReached[iterationLimitReachedOffset] = 1u - COMPLETE_TRAVERSAL;
`});if(o===0)return[c];let l=Math.min(i,a*64),u=r.kind===`polygon-rings`?L(e,n,r,l):void 0,d=g(e,`${n}-accumulator`,`uint32`,o),f=r.kind===`triangle-mesh`?3:2,p={name:`queries`,view:r.queries,type:`f32`,access:`read`},m={name:`accumulator`,view:d,type:`u32`},h=[p,{...m,access:`read_write`}];u&&h.push({name:`topologyInvalid`,view:u.topologyInvalid,type:`u32`,access:`read`});let _=v(e,{id:`${n}-initialize`,operation:j,variant:`initialize`,invocationCount:o,bindings:h,declarations:`${M}${N}${I(`queries`,f)}`,body:`
let valid = windingFinite(windingQuery(index))${u?` && topologyInvalid[topologyInvalidOffset] == 0u`:``};
accumulator[accumulatorOffset + index] = select(INVALID_WINDING_BITS, 0u, valid);
`}),y=[],b=r.kind===`triangle-mesh`?{name:`triangles`,view:r.triangles,type:`u32`,access:`read`}:u?.successors&&{name:`successors`,view:u.successors,type:`u32`,access:`read`};if(b)for(let t=0;t<a;t++){let a=t*64;y.push(v(e,{id:`${n}-tile-${t}`,operation:j,variant:r.kind,bindings:[p,{name:`positions`,view:r.positions,type:`f32`,access:`read`},b,{...m,access:`read_write`}],invocationCount:o,declarations:`${M}
${N}
${T}
${x}
${I(`queries`,f)}
${I(`positions`,f)}
${r.kind===`triangle-mesh`?P:F}
override FIRST_PRIMITIVE: u32;
override TILE_PRIMITIVE_COUNT: u32;`,constants:{FIRST_PRIMITIVE:a,TILE_PRIMITIVE_COUNT:Math.min(64,i-a),...r.kind===`triangle-mesh`?{POSITION_COUNT:r.positions.length}:{}},body:`
let address = accumulatorOffset + index;
let previous = accumulator[address];
if (previous == INVALID_WINDING_BITS) { return; }
let queryPoint = windingQuery(index);
var tileAngleSum = 0.0;
for (var tilePrimitive = 0u; tilePrimitive < 64u; tilePrimitive++) {
  if (tilePrimitive >= TILE_PRIMITIVE_COUNT) { break; }
  let angle = bitcast<f32>(windingAngleBits(queryPoint, FIRST_PRIMITIVE + tilePrimitive));
  if (!isFiniteValue(angle)) {
    accumulator[address] = INVALID_WINDING_BITS;
    return;
  }
  tileAngleSum += angle;
}
accumulator[address] = bitcast<u32>(bitcast<f32>(previous) + tileAngleSum);
`}))}let w=[{...m,access:`read`},{name:`winding`,view:r.output.windingNumber,type:`f32`,access:`read_write`},{name:`inside`,view:r.output.inside,type:`u32`,access:`read_write`},{name:`validity`,view:r.output.validity,type:`u32`,access:`read_write`}];r.parameters&&w.push({name:`settings`,view:r.parameters,type:`f32`,access:`read`});let D=v(e,{id:`${n}-publish-queries`,operation:j,variant:`publish-queries`,invocationCount:o,bindings:w,declarations:`${C}${S}`,body:`
let angleSum = bitcast<f32>(accumulator[accumulatorOffset + index]);
let threshold = ${r.parameters?`settings[settingsOffset]`:E};
let valid = isFiniteValue(angleSum) && isFiniteValue(threshold);
var result = getNaN();
var insideFlag = 0u;
if (valid) {
  result = angleSum * 0.15915494309189535;
  insideFlag = u32(result >= threshold);
}
winding[windingOffset + index] = result;
inside[insideOffset + index] = insideFlag;
validity[validityOffset + index] = u32(valid);
`});return[...u?.nodes??[],_,...y,D,c]}var z=[`iterationCount`,`converged`,`iterationLimitReached`],B=class{id;estimatedCommandNodeCount;spatialContext;props;primitiveCount;processedTileCount;constructor(n){let r=_(n,[`id`,`kind`,`spatialContext`,`maximumIterations`,`parameters`,`output`]),i=r.id??`winding-number`;this.id=i,m(i,`kind`,r.kind,[`triangle-mesh`,`polygon-rings`]),h(i,!!r.output,`output must supply the caller-owned views`);let d=_(r.output,[`windingNumber`,`inside`,`validity`,`status`]);h(i,!!d.status,`output.status must supply the three status views`),a(i,d.status,z,e=>`output.status.${String(e)} is unsupported; use iterationCount, converged or iterationLimitReached`);let f=_(d.status,z);this.spatialContext=t(`${i} spatialContext`,r.spatialContext);let{frame:g}=this.spatialContext,v=g?.crs?e(g.crs):void 0;h(i,g?.unit?.degreesPerUnit===void 0&&v?.unit?.degreesPerUnit===void 0&&![`EPSG:4258`,`EPSG:4269`,`EPSG:4979`].includes(v?.id??``),`spatialContext.frame must identify Cartesian coordinates`);let y={...r,spatialContext:this.spatialContext,output:Object.freeze({...d,status:f})},b=r.kind===`triangle-mesh`?Object.freeze({...y,kind:r.kind,..._(n,[`positions`,`triangles`,`queries`])}):Object.freeze({...y,kind:r.kind,..._(n,[`positions`,`ringOffsets`,`queries`])});this.props=b;let x=b.kind===`triangle-mesh`?`float32x3`:`float32x2`;c(b.positions,[x],`${i} positions`),c(b.queries,[x],`${i} queries`),s(i,`queries.length`,b.queries.length,0,O),b.kind===`triangle-mesh`?(c(b.triangles,[`uint32x3`],`${i} triangles`),s(i,`triangles.length`,b.triangles.length,0,D),s(i,`positions.length`,b.positions.length,+(b.triangles.length>0),k),this.primitiveCount=b.triangles.length):(c(b.ringOffsets,[`uint32`],`${i} ringOffsets`),s(i,`positions.length`,b.positions.length,b.positions.length===0?0:3,D),s(i,`ringOffsets.length`,b.ringOffsets.length,b.positions.length===0?1:2,Math.floor(b.positions.length/3)+1),this.primitiveCount=b.positions.length),b.parameters!==void 0&&(c(b.parameters,[`float32`],`${i} parameters`),o(i,`parameters`,b.parameters,1));let S=this.getOutputViews();for(let[e,t]of Object.entries(S))c(t,[e===`output.windingNumber`?`float32`:`uint32`],`${i} ${e}`),e.startsWith(`output.status.`)?o(i,e,t,1):h(i,t.length>=b.queries.length,`${e}.length must be at least queries.length (${b.queries.length})`);let C=r.maximumIterations===void 0?64:r.maximumIterations;s(i,`maximumIterations`,C,0,256),this.processedTileCount=b.queries.length===0?0:Math.min(C,Math.ceil(this.primitiveCount/64));let w=this.getOutputViews(!0);u(i,S,this.getInputViews()),p(i,w,{strictAlignedBindings:!0}),V(i,w,this.getInputViews(!0));let T=b.kind===`polygon-rings`?2+Number(this.processedTileCount>0):0;this.estimatedCommandNodeCount=b.queries.length===0?1:3+T+this.processedTileCount,l(i,this.estimatedCommandNodeCount)}getCommandNodes(e){return r(this.id,e,[...Object.values(this.getInputViews()),...Object.values(this.getOutputViews())]),f(e,this.id,{...this.getInputViews(!0),...this.getOutputViews(!0)}),n(e.device,this.id,`query accumulation`,this.props.queries.length*4,`reduce queries.length`),this.props.kind===`polygon-rings`&&this.processedTileCount>0&&n(e.device,this.id,`ring edge successors`,Math.min(this.primitiveCount,this.processedTileCount*64)*4,`reduce maximumIterations or positions.length`),R(e,{id:this.id,props:this.props,primitiveCount:this.primitiveCount,processedTileCount:this.processedTileCount})}getInputViews(e=!1){let{props:t}=this;if(e&&t.queries.length===0)return{};let n=!e||this.processedTileCount>0;return{positions:n?t.positions:void 0,queries:t.queries,parameters:t.parameters,...t.kind===`triangle-mesh`?{triangles:n?t.triangles:void 0}:{ringOffsets:t.ringOffsets}}}getOutputViews(e=!1){let{output:t}=this.props;return{...!e||this.props.queries.length>0?{"output.windingNumber":t.windingNumber,"output.inside":t.inside,"output.validity":t.validity}:{},"output.status.iterationCount":t.status.iterationCount,"output.status.converged":t.status.converged,"output.status.iterationLimitReached":t.status.iterationLimitReached}}};function V(e,t,n){let r=new Map;for(let[a,o]of Object.entries({...t,...n})){if(!o?.buffer.defaultBuffer)continue;let n=i(o.buffer.defaultBuffer),{handle:s}=n,c=typeof s==`object`&&s||typeof s==`function`?s:n,l=r.get(c);h(e,!l||l.handle===o.buffer,`${a} and ${l?.name} must use one graph handle for the same writable physical buffer`),!l&&Object.hasOwn(t,a)&&r.set(c,{name:a,handle:o.buffer})}}export{O as a,D as i,E as n,A as o,k as r,T as s,B as t};