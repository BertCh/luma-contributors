import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,j as n,u as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";var a=4294967295;function o(e){return c(`fixed-point`,`maximumTermCount`,e),Math.max(1,e.toString(2).length)}function s(t,n){e(`fixed-point`,Number.isFinite(t)&&t>=0,`maximumMagnitude must be finite and nonnegative; received ${t}`);let r=new DataView(new ArrayBuffer(8));r.setFloat64(0,t);let i=r.getUint32(0)>>>20&2047;return Math.max(i-1023,-126)+1+o(n)-95}function c(e,n,r){t(e,n,r,0,a)}var l=`
fn getFixedPointExponentBits(value: f32) -> u32 {
  let magnitudeBits = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitudeBits == 0u || magnitudeBits >= 0x7f800000u) { return 0u; }
  return max(magnitudeBits >> 23u, 1u);
}
fn getFixedPointUnitExponent(maximumExponentBits: u32, headroomBits: u32) -> i32 {
  // A term with biased exponent E is below 2^(E - 126) = 2^(E - 127 + 1); 95 - h bits remain.
  return i32(max(maximumExponentBits, 1u)) - 127 + 1 + i32(headroomBits) - 95;
}
fn addFixedPoint(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
  let low = a.x + b.x;
  let lowCarry = select(0u, 1u, low < a.x);
  let middlePartial = a.y + b.y;
  let middleCarry = select(0u, 1u, middlePartial < a.y);
  let middle = middlePartial + lowCarry;
  let middleRoundCarry = select(0u, 1u, middle < middlePartial);
  return vec3<u32>(low, middle, a.z + b.z + middleCarry + middleRoundCarry);
}
fn negateFixedPoint(value: vec3<u32>) -> vec3<u32> {
  return addFixedPoint(~value, vec3<u32>(1u, 0u, 0u));
}
fn shiftFixedPointLeft(value: u32, shift: u32) -> vec3<u32> {
  var words = array<u32, 4>(0u, 0u, 0u, 0u);
  let word = shift / 32u;
  let bit = shift % 32u;
  words[word] = value << bit;
  // (value >> 1) >> (31 - bit) is value >> (32 - bit) without a shift by 32 when bit is 0.
  words[word + 1u] = (value >> 1u) >> (31u - bit);
  return vec3<u32>(words[0], words[1], words[2]);
}
fn shiftFixedPointRight(value: vec3<u32>, shift: u32) -> u32 {
  var words = array<u32, 4>(value.x, value.y, value.z, 0u);
  let word = shift / 32u;
  let bit = shift % 32u;
  return (words[word] >> bit) | ((words[word + 1u] << 1u) << (31u - bit));
}
fn getFixedPointBit(value: vec3<u32>, position: u32) -> u32 {
  var words = array<u32, 3>(value.x, value.y, value.z);
  return (words[position / 32u] >> (position % 32u)) & 1u;
}
fn hasFixedPointBitsBelow(value: vec3<u32>, count: u32) -> bool {
  var words = array<u32, 3>(value.x, value.y, value.z);
  let word = count / 32u;
  var found = (words[word] & ((1u << (count % 32u)) - 1u)) != 0u;
  if (word > 0u) { found = found || words[0] != 0u; }
  if (word > 1u) { found = found || words[1] != 0u; }
  return found;
}
fn quantizeFixedPoint(value: f32, unitExponent: i32) -> vec3<u32> {
  let bits = bitcast<u32>(value);
  let exponentBits = (bits >> 23u) & 0xffu;
  if (exponentBits == 0xffu) { return vec3<u32>(0u); }
  var significand = bits & 0x7fffffu;
  var exponent = -149;
  if (exponentBits != 0u) {
    significand = significand | 0x800000u;
    exponent = i32(exponentBits) - 150;
  }
  // value = significand * 2^exponent; the term in units is significand * 2^shift.
  let shift = exponent - unitExponent;
  var magnitude = vec3<u32>(0u);
  if (shift >= 0) {
    // The scale bounds shift by 71 - h; the clamp only keeps a misused scale memory-safe.
    magnitude = shiftFixedPointLeft(significand, u32(min(shift, 71)));
  } else if (shift >= -24) {
    let right = u32(-shift);
    var quotient = significand >> right;
    let remainder = significand & ((1u << right) - 1u);
    let half = 1u << (right - 1u);
    if (remainder > half || (remainder == half && (quotient & 1u) != 0u)) {
      quotient = quotient + 1u;
    }
    magnitude = vec3<u32>(quotient, 0u, 0u);
  }
  return select(magnitude, negateFixedPoint(magnitude), (bits >> 31u) != 0u);
}
fn getFixedPointFloat(value: vec3<u32>, unitExponent: i32) -> f32 {
  let negative = (value.z >> 31u) != 0u;
  let magnitude = select(value, negateFixedPoint(value), negative);
  var leading = 0u;
  if (magnitude.z != 0u) {
    leading = 64u + firstLeadingBit(magnitude.z);
  } else if (magnitude.y != 0u) {
    leading = 32u + firstLeadingBit(magnitude.y);
  } else if (magnitude.x != 0u) {
    leading = firstLeadingBit(magnitude.x);
  } else {
    return 0.0;
  }
  var significand = magnitude.x;
  var exponent = unitExponent;
  if (leading >= 24u) {
    let shift = leading - 23u;
    significand = shiftFixedPointRight(magnitude, shift);
    let roundBit = getFixedPointBit(magnitude, shift - 1u);
    if (roundBit != 0u && (hasFixedPointBitsBelow(magnitude, shift - 1u) || (significand & 1u) != 0u)) {
      significand = significand + 1u;
    }
    exponent = unitExponent + i32(shift);
  }
  // significand <= 2^24, so f32(significand) is exact and the value is significand * 2^exponent.
  var infinityBits = 0x7f800000u;
  var result = bitcast<f32>(infinityBits);
  if (exponent < 104 || (exponent == 104 && significand < 0x1000000u)) {
    // Two steps keep the ldexp exponent in range for normal results below 2^-103.
    let leadingExponent = i32(firstLeadingBit(significand));
    result = ldexp(ldexp(f32(significand), -leadingExponent), exponent + leadingExponent);
  }
  return select(result, -result, negative);
}`,u=`
fn getFixedPointMomentIncrement(
  priorSum: vec3<u32>, priorCount: u32, value: f32,
  sumUnitExponent: i32, momentUnitExponent: i32
) -> vec3<u32> {
  if (priorCount == 0u) { return vec3<u32>(0u); }
  let observation = quantizeFixedPoint(value, sumUnitExponent);
  let observationNegative = (observation.z >> 31u) != 0u;
  let sumNegative = (priorSum.z >> 31u) != 0u;
  var addend = select(observation, negateFixedPoint(observation), observationNegative);
  var multipliedObservation = vec3<u32>(0u);
  var remainingCount = priorCount;
  // Exactly multiply by the integer count, including counts not representable as f32.
  // A uint32 count has at most 32 bits; all partial sums stay within its final magnitude.
  for (var bit = 0u; bit < 32u; bit++) {
    if ((remainingCount & 1u) != 0u) {
      multipliedObservation = addFixedPoint(multipliedObservation, addend);
    }
    remainingCount = remainingCount >> 1u;
    if (remainingCount == 0u) { break; }
    addend = vec3<u32>(addend.x << 1u, (addend.y << 1u) | (addend.x >> 31u),
      (addend.z << 1u) | (addend.y >> 31u));
  }
  let sumMagnitude = select(priorSum, negateFixedPoint(priorSum), sumNegative);
  var residual = addFixedPoint(multipliedObservation, sumMagnitude);
  if (observationNegative == sumNegative) {
    residual = addFixedPoint(multipliedObservation, negateFixedPoint(sumMagnitude));
    residual = select(residual, negateFixedPoint(residual), (residual.z >> 31u) != 0u);
  }
  var leading = 0u;
  if (residual.z != 0u) { leading = 64u + firstLeadingBit(residual.z); }
  else if (residual.y != 0u) { leading = 32u + firstLeadingBit(residual.y); }
  else if (residual.x != 0u) { leading = firstLeadingBit(residual.x); }
  else { return vec3<u32>(0u); }

  let residualExponent = sumUnitExponent + i32(leading);
  var normalized = 0.0;
  if (leading == 95u) {
    // The unsigned residual can exceed signed-96 range. Shift it one bit with a sticky low
    // bit, preserving round-to-nearest-even when getFixedPointFloat retains its top 24 bits.
    let halfResidual = vec3<u32>((residual.x >> 1u) | (residual.y << 31u) | (residual.x & 1u),
      (residual.y >> 1u) | (residual.z << 31u), residual.z >> 1u);
    normalized = getFixedPointFloat(halfResidual, 1 - i32(leading));
  } else {
    normalized = getFixedPointFloat(residual, -i32(leading));
  }
  let scaledIncrement = (normalized / f32(priorCount)) * (normalized / f32(priorCount + 1u));
  return quantizeFixedPoint(scaledIncrement, momentUnitExponent - 2 * residualExponent);
}`;function d(e){return`
fn ${`addFixedPointTo${e[0].toUpperCase()}${e.slice(1)}`}(cell: u32, value: vec3<u32>) {
  let base = ${e}Offset + cell * 3u;
  var lowCarry = 0u;
  if (value.x != 0u) {
    let oldLow = atomicAdd(&${e}[base], value.x);
    lowCarry = select(0u, 1u, oldLow + value.x < oldLow);
  }
  let middleAddend = value.y + lowCarry;
  var middleCarry = select(0u, 1u, middleAddend < value.y);
  if (middleAddend != 0u) {
    let oldMiddle = atomicAdd(&${e}[base + 1u], middleAddend);
    middleCarry = middleCarry + select(0u, 1u, oldMiddle + middleAddend < oldMiddle);
  }
  let highAddend = value.z + middleCarry;
  if (highAddend != 0u) {
    atomicAdd(&${e}[base + 2u], highAddend);
  }
}`}function f(e,t){n(t.scale,[`uint32`],`${t.id} scale`);for(let e of r(t.values))n(e,[`float32`],`${t.id} values chunk`);let a=[i(e,{id:`${t.id}-clear`,operation:t.operation,variant:`fixed-point-scale-clear`,bindings:[{name:`fixedPointScale`,view:t.scale,type:`u32`,access:`read_write`}],invocationCount:1,body:`fixedPointScale[fixedPointScaleOffset] = 0u;`})],o=r(t.values);for(let[n,r]of o.entries())r.length!==0&&a.push(i(e,{id:`${t.id}-${n}`,operation:t.operation,variant:`fixed-point-scale`,bindings:[{name:`fixedPointValues`,view:r,type:`f32`,access:`read`},{name:`fixedPointScale`,view:t.scale,type:`atomic<u32>`,access:`read_write`}],invocationCount:r.length,guardIndex:!1,declarations:`${l}
var<workgroup> workgroupExponentBits: atomic<u32>;`,body:`if (localInvocationIndex == 0u) {
    atomicStore(&workgroupExponentBits, 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let exponentBits = getFixedPointExponentBits(fixedPointValues[fixedPointValuesOffset + index]);
    if (exponentBits != 0u) {
      atomicMax(&workgroupExponentBits, exponentBits);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let workgroupMaximum = atomicLoad(&workgroupExponentBits);
    if (workgroupMaximum != 0u) {
      atomicMax(&fixedPointScale[fixedPointScaleOffset], workgroupMaximum);
    }
  }`}));return a}function p(e,t){return n(t.words,[`uint32`],`${t.id} words`),i(e,{id:t.id,operation:t.operation,variant:`fixed-point-clear`,bindings:[{name:`fixedPointWords`,view:t.words,type:`u32`,access:`read_write`}],invocationCount:t.words.length,workgroupSize:64,body:`fixedPointWords[fixedPointWordsOffset + index] = 0u;`})}function m(t,r){if(n(r.scale,[`uint32`],`${r.id} scale`),n(r.words,[`uint32`],`${r.id} words`),n(r.output,[`float32`],`${r.id} output`),e(r.id,r.scaleMode===void 0||r.scaleMode===`shared`||r.scaleMode===`per-cell`,`scaleMode must be shared or per-cell; received ${r.scaleMode}`),e(r.id,r.scale.length>=(r.scaleMode===`per-cell`?r.output.length:1),`scale must hold one word per selected scale`),r.words.length<r.output.length*3)throw Error(`${r.operation}: fixed-point words must hold three words per output`);return i(t,{id:r.id,operation:r.operation,variant:`fixed-point-decode`,bindings:[{name:`fixedPointWords`,view:r.words,type:`u32`,access:`read`},{name:`fixedPointScale`,view:r.scale,type:`u32`,access:`read`},{name:`fixedPointOutput`,view:r.output,type:`f32`,access:`read_write`}],invocationCount:r.output.length,workgroupSize:64,declarations:`override FIXED_POINT_HEADROOM_BITS: u32;
${l}`,constants:{FIXED_POINT_HEADROOM_BITS:o(r.maximumTermCount)},body:`let base = fixedPointWordsOffset + index * 3u;
  let unitExponent = getFixedPointUnitExponent(
    fixedPointScale[fixedPointScaleOffset${r.scaleMode===`per-cell`?` + index`:``}],
    FIXED_POINT_HEADROOM_BITS
  );
  fixedPointOutput[fixedPointOutputOffset + index] = getFixedPointFloat(
    vec3<u32>(fixedPointWords[base], fixedPointWords[base + 1u], fixedPointWords[base + 2u]),
    unitExponent
  );`})}export{m as a,o as c,p as i,s as l,u as n,f as o,l as r,d as s,a as t,c as u};