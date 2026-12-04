import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{N as n,j as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as i}from"./uint64-wgsl-j3I60ZlC.js";var a=`
${i}

struct FrameFloatParts {
  mantissa: u32,
  exponent: i32,
  negative: u32,
}
fn getFrameFloatParts(value: f32) -> FrameFloatParts {
  let word = bitcast<u32>(value);
  let exponent = (word >> 23u) & 255u;
  return FrameFloatParts((word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u),
    i32(max(1u, exponent)) - 150, word >> 31u);
}

// Most-significant word first, with 7 high bits reserved for sign and sums of up to five terms.
// Products of up to four f32 inputs have at most 96 significant bits. Alignment discards bits
// only when they are more than 120 places below the largest term, relative to the sum's scale.
struct FrameDyadic {
  words: vec4u,
  exponent: i32,
  negative: u32,
}
const FRAME_DYADIC_ZERO = FrameDyadic(vec4u(0u), -2048, 0u);
fn shiftFrameWordsLeft(words: vec4u, bits: u32) -> vec4u {
  if (bits >= 128u) { return vec4u(0u); }
  if (bits >= 64u) { return vec4u(shiftLeftUint64(words.zw, bits - 64u), vec2u(0u)); }
  return vec4u(shiftLeftUint64(words.xy, bits) | shiftRightUint64(words.zw, 64u - bits),
    shiftLeftUint64(words.zw, bits));
}
fn shiftFrameWordsRight(words: vec4u, bits: u32) -> vec4u {
  if (bits >= 128u) { return vec4u(0u); }
  if (bits >= 64u) { return vec4u(vec2u(0u), shiftRightUint64(words.xy, bits - 64u)); }
  return vec4u(shiftRightUint64(words.xy, bits),
    shiftRightUint64(words.zw, bits) | shiftLeftUint64(words.xy, 64u - bits));
}
fn addFrameWords(left: vec4u, right: vec4u) -> vec4u {
  let low = addUint64(left.zw, right.zw);
  let carry = select(0u, 1u, isLessUint64(low, left.zw));
  return vec4u(addUint64(addUint64(left.xy, right.xy), vec2u(0u, carry)), low);
}
fn negateFrameWords(words: vec4u) -> vec4u {
  return addFrameWords(~words, vec4u(0u, 0u, 0u, 1u));
}
fn getFrameLeadingBit(words: vec4u) -> i32 {
  if (words.x != 0u) { return 96 + i32(firstLeadingBit(words.x)); }
  if (words.y != 0u) { return 64 + i32(firstLeadingBit(words.y)); }
  if (words.z != 0u) { return 32 + i32(firstLeadingBit(words.z)); }
  if (words.w != 0u) { return i32(firstLeadingBit(words.w)); }
  return -1;
}
fn normalizeFrameWords(words: vec4u, exponent: i32, negative: u32) -> FrameDyadic {
  let leading = getFrameLeadingBit(words);
  if (leading < 0) { return FRAME_DYADIC_ZERO; }
  let shift = 120 - leading;
  if (shift < 0) {
    return FrameDyadic(shiftFrameWordsRight(words, u32(-shift)), exponent - shift, negative);
  }
  return FrameDyadic(shiftFrameWordsLeft(words, u32(shift)), exponent - shift, negative);
}
fn getFrameProduct(first: f32, second: f32) -> FrameDyadic {
  let left = getFrameFloatParts(first);
  let right = getFrameFloatParts(second);
  let words = vec4u(vec2u(0u), multiplyUint32Wide(left.mantissa, right.mantissa));
  return normalizeFrameWords(words, left.exponent + right.exponent, left.negative ^ right.negative);
}
fn multiplyFrameWordPairs(left: vec2u, right: vec2u) -> vec4u {
  let low = multiplyUint32Wide(left.y, right.y);
  let middleLeft = multiplyUint32Wide(left.x, right.y);
  let middleRight = multiplyUint32Wide(left.y, right.x);
  let high = multiplyUint32Wide(left.x, right.x);
  return addFrameWords(vec4u(high, low),
    addFrameWords(vec4u(0u, middleLeft, 0u), vec4u(0u, middleRight, 0u)));
}
fn getFrameScaledProduct(first: f32, second: f32, scaleSquared: vec2u, exponent: i32) -> FrameDyadic {
  let left = getFrameFloatParts(first);
  let right = getFrameFloatParts(second);
  let product = multiplyUint32Wide(left.mantissa, right.mantissa);
  return normalizeFrameWords(multiplyFrameWordPairs(product, scaleSquared),
    left.exponent + right.exponent + exponent, left.negative ^ right.negative);
}

fn isLessFrameWords(left: vec4u, right: vec4u) -> bool {
  let order = compareUint64(left.xy, right.xy);
  if (order != 0) { return order < 0; }
  return isLessUint64(left.zw, right.zw);
}
struct FrameWideProduct {
  high: vec4u,
  low: vec4u,
}
fn addFrameMiddleTerm(product: FrameWideProduct, middle: vec4u) -> FrameWideProduct {
  let low = addFrameWords(product.low, vec4u(middle.zw, vec2u(0u)));
  let carry = select(0u, 1u, isLessFrameWords(low, product.low));
  let high = addFrameWords(product.high, vec4u(0u, 0u, middle.xy));
  return FrameWideProduct(addFrameWords(high, vec4u(0u, 0u, 0u, carry)), low);
}
fn getFrameWideProduct(left: vec4u, right: vec4u) -> FrameWideProduct {
  let outer = FrameWideProduct(multiplyFrameWordPairs(left.xy, right.xy), multiplyFrameWordPairs(left.zw, right.zw));
  let partial = addFrameMiddleTerm(outer, multiplyFrameWordPairs(left.xy, right.zw));
  return addFrameMiddleTerm(partial, multiplyFrameWordPairs(left.zw, right.xy));
}
fn shiftFrameWideProductOnce(product: FrameWideProduct) -> FrameWideProduct {
  let carry = vec4u(0u, 0u, 0u, product.low.x >> 31u);
  return FrameWideProduct(shiftFrameWordsLeft(product.high, 1u) | carry, shiftFrameWordsLeft(product.low, 1u));
}
// Both products are nonzero and their factors begin at bit 120. Product leading
// bits are therefore 240 or 241, so equal-magnitude exponents need at most one shift.
fn frameSquareExceedsProduct(square: FrameDyadic, first: FrameDyadic, second: FrameDyadic) -> bool {
  var left = getFrameWideProduct(square.words, square.words);
  var right = getFrameWideProduct(first.words, second.words);
  let leftLeading = getFrameLeadingBit(left.high);
  let rightLeading = getFrameLeadingBit(right.high);
  let leftExponent = 2 * square.exponent + leftLeading;
  let rightExponent = first.exponent + second.exponent + rightLeading;
  if (leftExponent != rightExponent) { return leftExponent > rightExponent; }
  if (leftLeading < rightLeading) { left = shiftFrameWideProductOnce(left); }
  if (rightLeading < leftLeading) { right = shiftFrameWideProductOnce(right); }
  if (any(left.high != right.high)) { return isLessFrameWords(right.high, left.high); }
  return isLessFrameWords(right.low, left.low);
}

fn alignFrameTerm(term: FrameDyadic, exponent: i32) -> vec4u {
  let words = shiftFrameWordsRight(term.words, u32(exponent - term.exponent));
  if (term.negative != 0u) { return negateFrameWords(words); }
  return words;
}
fn sumFrameTerms(first: FrameDyadic, second: FrameDyadic, third: FrameDyadic,
    fourth: FrameDyadic, fifth: FrameDyadic) -> FrameDyadic {
  let exponent = max(max(first.exponent, second.exponent), max(max(third.exponent, fourth.exponent), fifth.exponent));
  let words = addFrameWords(
    addFrameWords(alignFrameTerm(first, exponent), alignFrameTerm(second, exponent)),
    addFrameWords(addFrameWords(alignFrameTerm(third, exponent), alignFrameTerm(fourth, exponent)), alignFrameTerm(fifth, exponent))
  );
  if ((words.x & 0x80000000u) != 0u) { return normalizeFrameWords(negateFrameWords(words), exponent, 1u); }
  return normalizeFrameWords(words, exponent, 0u);
}

// Convert only after cancellation. Round the leading 24 bits to nearest even.
fn getFrameDyadicFraction(value: FrameDyadic) -> f32 {
  let leading = value.words.x >> 1u;
  let increment = (value.words.x & 1u) != 0u && ((leading & 1u) != 0u || any(value.words.yzw != vec3u(0u)));
  let mantissa = ldexp(f32(leading + select(0u, 1u, increment)), -24);
  return select(mantissa, -mantissa, value.negative != 0u);
}
fn getFrameDyadicValue(value: FrameDyadic) -> f32 {
  if (value.words.x == 0u) { return 0.0; }
  return ldexp(getFrameDyadicFraction(value), value.exponent + 121);
}
fn getFrameAlignedFraction(value: FrameDyadic, exponent: i32) -> f32 {
  let shift = value.exponent - exponent;
  if (value.words.x == 0u || shift < -126) { return 0.0; }
  return ldexp(getFrameDyadicFraction(value), shift);
}
`,o=Array.from(a.matchAll(/^(?:fn|struct|const) (\w+)/gm),e=>e[1]),s=`
${a.replace(RegExp(`\\b(?:${o.join(`|`)})\\b`,`g`),e=>`splatRotation_${e}`)}

fn isSplatFinite(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
fn getSplatUnitQuaternion(rotation: vec4f) -> vec4f {
  let words = bitcast<vec4u>(rotation);
  let magnitudes = words & vec4u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  if (largest == 0u || largest >= 0x7f800000u) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  // Preserve the original normalization when all nonzero inputs and the reciprocal are normal.
  let normalFloor = vec4u(0x00800000u);
  if (largest <= 0x7e800000u &&
      all(select(magnitudes, normalFloor, magnitudes == vec4u(0u)) >= normalFloor)) {
    let scaled = rotation * (1.0 / bitcast<f32>(largest));
    return scaled * inverseSqrt(dot(scaled, scaled));
  }
  return getSplatExponentNormalizedVector(rotation);
}
fn getSplatUnitVector(vector: vec3f) -> vec3f {
  // Directions and normals retain the original power-of-two scaling before normalization.
  return getSplatExponentNormalizedVector(vec4f(vector, 0.0)).xyz;
}
fn getSplatExponentNormalizedVector(vector: vec4f) -> vec4f {
  let words = bitcast<vec4u>(vector);
  let magnitudes = words & vec4u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  if (largest == 0u || largest >= 0x7f800000u) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  // Decode the significands before floating-point arithmetic so subnormal inputs survive FTZ.
  // Shift by a shared exponent to keep even an all-subnormal squared norm positive and normal.
  let exponents = magnitudes >> vec4u(23u);
  let significands = (magnitudes & vec4u(0x007fffffu)) |
    select(vec4u(0u), vec4u(0x00800000u), exponents != vec4u(0u));
  let sharedExponent = i32(max(largest >> 23u, 1u));
  let shifts = vec4i(max(exponents, vec4u(1u))) - vec4i(sharedExponent + 23);
  let shifted = ldexp(vec4f(significands), shifts);
  let scaled = select(shifted, -shifted, (words & vec4u(0x80000000u)) != vec4u(0u));
  return scaled * inverseSqrt(dot(scaled, scaled));
}
fn negateSplatRotationTerm(term: splatRotation_FrameDyadic) -> splatRotation_FrameDyadic {
  return splatRotation_FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}
fn getSplatOriginalWordDiagonals(rotation: vec4f) -> vec3f {
  let scalar = splatRotation_getFrameProduct(rotation.x, rotation.x);
  let first = splatRotation_getFrameProduct(rotation.y, rotation.y);
  let second = splatRotation_getFrameProduct(rotation.z, rotation.z);
  let third = splatRotation_getFrameProduct(rotation.w, rotation.w);
  let zero = splatRotation_FRAME_DYADIC_ZERO;
  let norm = splatRotation_sumFrameTerms(scalar, first, second, third, zero);
  let numeratorX = splatRotation_sumFrameTerms(scalar, first, negateSplatRotationTerm(second), negateSplatRotationTerm(third), zero);
  let numeratorY = splatRotation_sumFrameTerms(scalar, second, negateSplatRotationTerm(first), negateSplatRotationTerm(third), zero);
  let numeratorZ = splatRotation_sumFrameTerms(scalar, third, negateSplatRotationTerm(first), negateSplatRotationTerm(second), zero);
  // A finite nonzero rotation always has a positive normalized squared norm here.
  let denominator = splatRotation_getFrameDyadicFraction(norm);
  return vec3f(splatRotation_getFrameAlignedFraction(numeratorX, norm.exponent),
    splatRotation_getFrameAlignedFraction(numeratorY, norm.exponent),
    splatRotation_getFrameAlignedFraction(numeratorZ, norm.exponent)) / denominator;
}
fn getSplatRotationFromUnitQuaternion(unit: vec4f) -> mat3x3f {
  let w = unit.x;
  let x = unit.y;
  let y = unit.z;
  let z = unit.w;
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
    vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
    vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
  );
}
fn correctSplatRotationDiagonal(rotation: vec4f, original: mat3x3f) -> mat3x3f {
  // Recover small diagonal numerators from the input words before normalization can
  // destroy cancellation between unequal pairs of squares. Invalid rotations have the
  // identity diagonal and stay on the fast path.
  let diagonal = vec3f(original[0].x, original[1].y, original[2].z);
  let cancellation: vec3<bool> = abs(diagonal) <= vec3f(0x1p-12f);
  if (!any(cancellation)) { return original; }
  let corrected = select(diagonal, getSplatOriginalWordDiagonals(rotation), cancellation);
  return mat3x3f(
    vec3f(corrected.x, original[0].yz),
    vec3f(original[1].x, corrected.y, original[1].z),
    vec3f(original[2].xy, corrected.z)
  );
}
fn getSplatRotationMatrix(rotation: vec4f) -> mat3x3f {
  let original = getSplatRotationFromUnitQuaternion(getSplatUnitQuaternion(rotation));
  return correctSplatRotationDiagonal(rotation, original);
}
fn getSplatNonfiniteMatrix() -> mat3x3f {
  // WGSL rejects NaN constants. Construct a quiet NaN from a runtime bit pattern.
  var missingWord = 0x7fc00000u;
  let missing = vec3f(bitcast<f32>(missingWord));
  return mat3x3f(missing, missing, missing);
}
fn getSplatScaledCovariance(diagonal: vec3f, rotation: vec4f) -> mat3x3f {
  if (!isSplatFinite(diagonal.x) || !isSplatFinite(diagonal.y) || !isSplatFinite(diagonal.z)) {
    return getSplatNonfiniteMatrix();
  }
  let axes = getSplatRotationMatrix(rotation);
  let scaled = mat3x3f(axes[0] * diagonal.x, axes[1] * diagonal.y, axes[2] * diagonal.z);
  return scaled * transpose(axes);
}
fn getSplatCovariance(scale: vec3f, rotation: vec4f) -> mat3x3f {
  // Absolute float32 encodings at or above 2^64 would overflow upon squaring.
  let magnitudes = bitcast<vec3u>(scale) & vec3u(0x7fffffffu);
  if (any(magnitudes >= vec3u(0x5f800000u))) { return getSplatNonfiniteMatrix(); }
  return getSplatScaledCovariance(scale * scale, rotation);
}
fn getSplatInverseCovariance(scale: vec3f, rotation: vec4f) -> mat3x3f {
  // At scale <= 2^-64 the reciprocal variance cannot fit in float32.
  if (!all(scale > vec3f(0x1p-64f)) ||
      !isSplatFinite(scale.x) || !isSplatFinite(scale.y) || !isSplatFinite(scale.z)) {
    return getSplatNonfiniteMatrix();
  }
  // Invert first: squaring a large scale can overflow even if its reciprocal variance fits.
  let inverseScale = vec3f(1.0) / scale;
  return getSplatScaledCovariance(inverseScale * inverseScale, rotation);
}
fn getSplatShortestAxis(scale: vec3f, rotation: vec4f) -> vec3f {
  let axes = getSplatRotationMatrix(rotation);
  // Positive float encodings sort as unsigned integers, including distinct subnormals.
  let words = bitcast<vec3u>(scale);
  if (words.x <= words.y && words.x <= words.z) { return axes[0]; }
  if (words.y <= words.z) { return axes[1]; }
  return axes[2];
}
fn isSplatRowValid(position: vec3f, scale: vec3f, rotation: vec4f, opacity: f32) -> bool {
  let scaleWords = bitcast<vec3u>(scale);
  let rotationMagnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  let opacityWord = bitcast<u32>(opacity);
  return isSplatFinite(position.x) && isSplatFinite(position.y) && isSplatFinite(position.z)
    && all(scaleWords > vec3u(0u)) && all(scaleWords < vec3u(0x7f800000u))
    && all(rotationMagnitudes < vec4u(0x7f800000u)) && any(rotationMagnitudes != vec4u(0u))
    && (opacityWord <= 0x3f800000u || opacityWord == 0x80000000u);
}
`;function c(e){let t=new DataView(new ArrayBuffer(8)),n=e.map(e=>{t.setFloat64(0,Math.abs(e));let n=t.getBigUint64(0),r=Number(n>>52n),i=n&4503599627370495n|(r?1n<<52n:0n);return{square:i*i,exponent:2*Math.max(1,r)}}),r=Math.min(...n.map(e=>e.exponent)),[i,a,o,s]=n.map(e=>e.square<<BigInt(e.exponent-r)),c=i+a+o+s,l=BigInt(Math.max(0,c.toString(2).length-1023)),u=Number(c>>l);return[i+a-o-s,i+o-a-s,i+s-a-o].map(e=>{let t=e<0n?-e:e,n=Number(t>>l)/u;return e<0n?-n:n})}function l(e){let t=Math.max(...e.map(e=>Math.abs(e))),[n,r,i,a]=[1,0,0,0];if(t>0&&Number.isFinite(t)){let o=e.map(e=>e/t),s=Math.hypot(...o);[n,r,i,a]=o.map(e=>e/s)}let o=[1-2*(i*i+a*a),1-2*(r*r+a*a),1-2*(r*r+i*i)],s=o.map(e=>Math.abs(e)<=2**-12);if(s.some(Boolean)){let t=c(e);for(let e=0;e<3;e++)s[e]&&(o[e]=t[e])}let[l,u,d]=o;return[l,2*(r*i-n*a),2*(r*a+n*i),2*(r*i+n*a),u,2*(i*a-n*r),2*(r*a-n*i),2*(i*a+n*r),d]}var u=Object.keys({approximation:!0,candidateOverflow:!0,complete:!0,converged:!0,count:!0,invalidCount:!0,iterationCount:!0,iterationLimitReached:!0,overflow:!0,precisionCullCount:!0,requiredCount:!0,uncertainCount:!0,unresolvedCount:!0});function d(t,n,r){e(t,typeof n==`object`&&!!n,`output.status must be given as an object`);let i=new Set([...Object.getOwnPropertyNames(n),...u.filter(e=>e in n)]);for(let n of i)e(t,r.includes(n),`output.status.${n} is unsupported; accepted fields are ${r.join(`, `)}`)}var f=[`positions`,`scales`,`rotations`,`opacities`,`colors`,`semanticIds`,`mask`];function p(e){let n=t(e,f);return Object.freeze(n)}function m(t,i,a={}){e(t,i!=null,`scene must be given`),e(t,i.positions!==void 0&&i.positions!==null,`scene.positions must be given`),r(i.positions,[`float32x3`],`${t} scene.positions`);let o=i.positions.length;return r(i.scales,[`float32x3`],`${t} scene.scales`),r(i.rotations,[`float32x4`],`${t} scene.rotations`),r(i.opacities,[`float32`],`${t} scene.opacities`),n(t,`scene.scales`,i.scales,o),n(t,`scene.rotations`,i.rotations,o),n(t,`scene.opacities`,i.opacities,o),a.colors&&e(t,i.colors!==void 0,`scene.colors must be given`),i.colors!==void 0&&(r(i.colors,[`float32x4`,`unorm8x4`],`${t} scene.colors`),n(t,`scene.colors`,i.colors,o)),a.semanticIds&&e(t,i.semanticIds!==void 0,`scene.semanticIds must be given`),i.semanticIds!==void 0&&(r(i.semanticIds,[`uint32`],`${t} scene.semanticIds`),n(t,`scene.semanticIds`,i.semanticIds,o)),i.mask!==void 0&&(r(i.mask,[`uint32`],`${t} scene.mask`),n(t,`scene.mask`,i.mask,o)),o}export{l as a,s as i,m as n,a as o,d as r,p as t};