import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{M as t,N as n,O as r,_ as i,j as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as c,i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";var d=`raster-block-codec`,f=2143289344,p=1073741823;function m(e){return h(d,e.width,e.height)}function h(e,t,n){i(e,`grid.width`,t),i(e,`grid.height`,n);let a=t*n;r(e,`grid cell count`,a,p);let o=Math.ceil(t/4),s=Math.ceil(n/4),c=o*s;return{cellCount:a,blockColumns:o,blockRows:s,blockCount:c,compressedWordCount:c*4}}function g(e={}){let{noDataValue:t}=e;if(t===void 0||Number.isNaN(t))return Uint32Array.of(f);s(d,`noDataValue`,t);let n=Math.fround(t);return new Uint32Array(Float32Array.of(n===0?0:n).buffer)}function _(e,t){return e??`raster-block-codec-${t}`}var v=`
const RASTER_BLOCK_CODEC_SIGN_BIT: u32 = 0x80000000u;
const RASTER_BLOCK_CODEC_MAGNITUDE_MASK: u32 = 0x7fffffffu;
const RASTER_BLOCK_CODEC_FINITE_LIMIT: u32 = 0x7f800000u;
const RASTER_BLOCK_CODEC_MAXIMUM_FINITE: u32 = 0x7f7fffffu;
const RASTER_BLOCK_CODEC_NODATA_BITS: u32 = 0x7fc00000u;
const RASTER_BLOCK_CODEC_SIX_LEVEL_FLAG: u32 = 0x10000u;
const RASTER_BLOCK_CODEC_REFINEMENT_SHIFT: u32 = 17u;

struct RasterBlockCodecSample {
  valueBits: u32,
  validity: u32,
}

fn rasterBlockCodecExponent(bits: u32) -> u32 {
  return (bits >> 23u) & 255u;
}

fn rasterBlockCodecSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, rasterBlockCodecExponent(bits) != 0u);
}

// Returns the truncated value and a sticky flag for any discarded fractional tail.
fn rasterBlockCodecAlign(value: u32, distance: u32) -> vec2<u32> {
  if (distance == 0u) { return vec2<u32>(value, 0u); }
  if (distance >= 32u) { return vec2<u32>(0u, u32(value != 0u)); }
  return vec2<u32>(value >> distance, u32((value << (32u - distance)) != 0u));
}

// One binary32 rounding of a weighted sum. The codec uses weights <= 7 with sum <= 8,
// or (1, 1) with divisor 1 for a difference. The 24-bit significands and five low
// guard bits fit in one u32 after weighting. Alignment is exact for exponent gaps <= 5.
// Beyond that, the smaller term is < 7 * 2 / 64 of the larger-exponent term. There is
// still at least one normalization bit on the right, so the rounding divisor is even.
// The discarded fraction is smaller than one unit of magnitude. Its direction matters
// at exact rounding thresholds, where it breaks ties or changes an upward rounding.
fn rasterBlockCodecBlend(
  first: u32, second: u32, firstWeight: u32, secondWeight: u32,
  divisor: u32, roundOutward: bool
) -> u32 {
  let firstExponent = max(rasterBlockCodecExponent(first), 1u);
  let secondExponent = max(rasterBlockCodecExponent(second), 1u);
  let commonExponent = max(firstExponent, secondExponent);
  let firstAlignment = rasterBlockCodecAlign(
    (rasterBlockCodecSignificand(first) * firstWeight) << 5u, commonExponent - firstExponent
  );
  let secondAlignment = rasterBlockCodecAlign(
    (rasterBlockCodecSignificand(second) * secondWeight) << 5u, commonExponent - secondExponent
  );
  let firstAligned = firstAlignment.x;
  let secondAligned = secondAlignment.x;
  let firstSign = first & RASTER_BLOCK_CODEC_SIGN_BIT;
  let secondSign = second & RASTER_BLOCK_CODEC_SIGN_BIT;
  var magnitude = firstAligned + secondAligned;
  var sign = firstSign;
  if (firstSign != secondSign) {
    if (firstAligned < secondAligned) {
      magnitude = secondAligned - firstAligned;
      sign = secondSign;
    } else {
      magnitude = firstAligned - secondAligned;
    }
  }
  if (magnitude == 0u) { return 0u; }

  // Find the leading bit of magnitude / divisor, even when that quotient is below one.
  var leading = i32(firstLeadingBit(magnitude)) - i32(firstLeadingBit(divisor));
  if (leading < 0i) {
    if ((magnitude << u32(-leading)) < divisor) { leading -= 1i; }
  } else if (magnitude < (divisor << u32(leading))) {
    leading -= 1i;
  }
  var exponent = max(1i, i32(commonExponent) + leading - 28i);
  let shift = exponent - i32(commonExponent) + 5i;
  let numerator = magnitude << u32(max(-shift, 0i));
  let denominator = divisor << u32(max(shift, 0i));
  var significand = numerator / denominator;
  let remainder = numerator % denominator;
  let twiceRemainder = remainder * 2u;
  let hasTail = (firstAlignment.y | secondAlignment.y) != 0u;
  let tailSign = select(secondSign, firstSign, firstAlignment.y != 0u);
  let tailIncreasesMagnitude = tailSign == sign;
  let roundTie = select((significand & 1u) != 0u, tailIncreasesMagnitude, hasTail);
  let roundNearest = twiceRemainder > denominator || (twiceRemainder == denominator && roundTie);
  let roundUp = remainder != 0u || (hasTail && tailIncreasesMagnitude);
  if (select(roundNearest, roundUp, roundOutward)) {
    significand += 1u;
  }
  if (significand >= 0x1000000u) {
    significand >>= 1u;
    exponent += 1i;
  }
  if (exponent > 254i) { return sign | RASTER_BLOCK_CODEC_MAXIMUM_FINITE; }
  if (significand == 0u) { return 0u; }
  if (significand < 0x800000u) { return sign | significand; }
  return sign | (u32(exponent) << 23u) | (significand & 0x7fffffu);
}

fn rasterBlockCodecEndpoints(minimum: u32, maximum: u32, refinement: u32) -> vec2<u32> {
  if (refinement == 1u) {
    let eighth = rasterBlockCodecBlend(minimum, maximum, 7u, 1u, 8u, false);
    return vec2<u32>(rasterBlockCodecBlend(minimum, eighth, 3u, 1u, 4u, false), maximum);
  }
  if (refinement == 2u) {
    let eighth = rasterBlockCodecBlend(minimum, maximum, 1u, 7u, 8u, false);
    return vec2<u32>(minimum, rasterBlockCodecBlend(eighth, maximum, 1u, 3u, 4u, false));
  }
  return vec2<u32>(minimum, maximum);
}

fn rasterBlockCodecLevel(endpoints: vec2<u32>, stepCount: u32, step: u32) -> u32 {
  return rasterBlockCodecBlend(endpoints.x, endpoints.y, stepCount - step, step, stepCount, false);
}

fn getRasterBlockCodecAddress(column: u32, row: u32, blockColumns: u32) -> vec2<u32> {
  return vec2<u32>((row / 4u) * blockColumns + column / 4u, (row % 4u) * 4u + column % 4u);
}

fn sampleRasterBlockCodec(blockWords: vec4<u32>, slot: u32) -> RasterBlockCodecSample {
  let bit = slot * 3u;
  var code: u32;
  if (bit < 32u) {
    code = blockWords.z >> bit;
    if (bit == 30u) { code = code | (blockWords.w << 2u); }
  } else {
    code = blockWords.w >> (bit - 32u);
  }
  code = code & 7u;
  let sixLevels = (blockWords.w & RASTER_BLOCK_CODEC_SIX_LEVEL_FLAG) != 0u;
  let refinement = (blockWords.w >> RASTER_BLOCK_CODEC_REFINEMENT_SHIFT) & 3u;
  if (sixLevels && code == 7u) {
    return RasterBlockCodecSample(RASTER_BLOCK_CODEC_NODATA_BITS, 0u);
  }
  if (sixLevels && code == 6u) {
    return RasterBlockCodecSample(select(blockWords.x, blockWords.y, refinement == 2u), 1u);
  }

  let endpoints = rasterBlockCodecEndpoints(blockWords.x, blockWords.y, refinement);
  if (code == 0u) { return RasterBlockCodecSample(endpoints.x, 1u); }
  if (code == 1u) { return RasterBlockCodecSample(endpoints.y, 1u); }
  let stepCount = select(7u, 5u, sixLevels);
  return RasterBlockCodecSample(rasterBlockCodecLevel(endpoints, stepCount, code - 1u), 1u);
}
`,y=`
struct RasterBlockCodecDistance {
  lower: u32,
  upper: u32,
  ceiling: u32,
}

struct RasterBlockCodecCandidate {
  packed: vec2<u32>,
  maximumDistance: RasterBlockCodecDistance,
}

fn rasterBlockCodecOrder(bits: u32) -> u32 {
  return select(bits ^ RASTER_BLOCK_CODEC_SIGN_BIT, ~bits, (bits & RASTER_BLOCK_CODEC_SIGN_BIT) != 0u);
}

fn getRasterBlockCodecDistance(value: u32, level: u32) -> RasterBlockCodecDistance {
  if (value == level) { return RasterBlockCodecDistance(0u, 0u, 0u); }
  let ascending = rasterBlockCodecOrder(value) < rasterBlockCodecOrder(level);
  let lower = select(level, value, ascending);
  let upper = select(value, level, ascending);
  let ceiling = rasterBlockCodecBlend(upper, lower ^ RASTER_BLOCK_CODEC_SIGN_BIT, 1u, 1u, 1u, true);
  return RasterBlockCodecDistance(lower, upper, ceiling);
}

// Signed digit of an exact binary32 value in units of 2^-149. Each 24-bit significand
// occupies at most two base-2^28 digits. Four signed digits and a carry fit in i32.
fn rasterBlockCodecDistanceDigit(bits: u32, digitOffset: i32) -> i32 {
  let shift = i32(max(1u, rasterBlockCodecExponent(bits))) - 1i - digitOffset;
  if (shift <= -24i || shift >= 28i) { return 0i; }
  let significand = rasterBlockCodecSignificand(bits);
  let digit = i32(((significand << u32(max(shift, 0i))) >> u32(max(-shift, 0i))) & 0xfffffffu);
  return select(digit, -digit, (bits & RASTER_BLOCK_CODEC_SIGN_BIT) != 0u);
}

fn rasterBlockCodecDistanceLess(first: RasterBlockCodecDistance, second: RasterBlockCodecDistance) -> bool {
  if (first.ceiling != second.ceiling) { return first.ceiling < second.ceiling; }
  if (first.lower == second.lower) {
    return rasterBlockCodecOrder(first.upper) < rasterBlockCodecOrder(second.upper);
  }
  if (first.upper == second.upper) {
    return rasterBlockCodecOrder(second.lower) < rasterBlockCodecOrder(first.lower);
  }

  // On a rounded tie, the final carry is the exact sign of
  // (first.upper - first.lower) - (second.upper - second.lower).
  // Ten base-2^28 digits cover all 277 magnitude bits of a finite binary32 value
  // and the extra carry bits for the four terms.
  var carry = 0i;
  for (var digitOffset = 0i; digitOffset < 280i; digitOffset += 28i) {
    let digit = carry +
      rasterBlockCodecDistanceDigit(first.upper, digitOffset) -
      rasterBlockCodecDistanceDigit(first.lower, digitOffset) -
      rasterBlockCodecDistanceDigit(second.upper, digitOffset) +
      rasterBlockCodecDistanceDigit(second.lower, digitOffset);
    carry = digit >> 28u;
  }
  return carry < 0i;
}

fn fitRasterBlockCodecCandidate(
  tile: array<u32, 16>, minimum: u32, maximum: u32, sixLevels: bool, refinement: u32
) -> RasterBlockCodecCandidate {
  let endpoints = rasterBlockCodecEndpoints(minimum, maximum, refinement);
  let stepCount = select(7u, 5u, sixLevels);
  let palette = array<u32, 8>(
    endpoints.x, endpoints.y,
    rasterBlockCodecLevel(endpoints, stepCount, 1u),
    rasterBlockCodecLevel(endpoints, stepCount, 2u),
    rasterBlockCodecLevel(endpoints, stepCount, 3u),
    rasterBlockCodecLevel(endpoints, stepCount, 4u),
    select(
      rasterBlockCodecLevel(endpoints, 7u, 5u), select(minimum, maximum, refinement == 2u),
      sixLevels
    ),
    rasterBlockCodecLevel(endpoints, 7u, 6u)
  );
  var packed = vec2<u32>(0u);
  var maximumDistance = RasterBlockCodecDistance(0u, 0u, 0u);
  for (var slot = 0u; slot < 16u; slot++) {
    let value = tile[slot];
    var code = 7u;
    if (value != RASTER_BLOCK_CODEC_NODATA_BITS) {
      code = 0u;
      var distance = getRasterBlockCodecDistance(value, palette[0u]);
      let levelCount = select(8u, 7u, sixLevels);
      for (var levelIndex = 1u; levelIndex < levelCount; levelIndex++) {
        let candidateDistance = getRasterBlockCodecDistance(value, palette[levelIndex]);
        if (rasterBlockCodecDistanceLess(candidateDistance, distance)) {
          code = levelIndex;
          distance = candidateDistance;
        }
      }
      if (rasterBlockCodecDistanceLess(maximumDistance, distance)) { maximumDistance = distance; }
    } else if (!sixLevels) {
      // Padding on an otherwise valid edge block has canonical code zero.
      code = 0u;
    }
    let bit = slot * 3u;
    if (bit < 32u) {
      packed.x = packed.x | (code << bit);
      if (bit == 30u) { packed.y = packed.y | (code >> 2u); }
    } else {
      packed.y = packed.y | (code << (bit - 32u));
    }
  }
  return RasterBlockCodecCandidate(packed, maximumDistance);
}
`;function b(e,t,n){return{declarations:`
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override BLOCK_COLUMNS: u32;
${v}
${y}`,body:`
let nodataBits = ${n?`parameters[parametersOffset]`:`RASTER_BLOCK_CODEC_NODATA_BITS`};
let blockColumn = index % BLOCK_COLUMNS;
let blockRow = index / BLOCK_COLUMNS;
var minimum = 0u;
var maximum = 0u;
var hasValue = false;
var sixLevels = false;
var tile: array<u32, 16>;
for (var slot = 0u; slot < 16u; slot++) {
  let column = 4u * blockColumn + slot % 4u;
  let row = 4u * blockRow + slot / 4u;
  var value = RASTER_BLOCK_CODEC_NODATA_BITS;
  if (column < RASTER_WIDTH && row < RASTER_HEIGHT) {
    let cell = row * RASTER_WIDTH + column;
    let raw = inputValues[inputValuesOffset + cell];
    let bits = select(raw, 0u, (raw & RASTER_BLOCK_CODEC_MAGNITUDE_MASK) == 0u);
    let valid = bits != nodataBits &&
      (bits & RASTER_BLOCK_CODEC_MAGNITUDE_MASK) < RASTER_BLOCK_CODEC_FINITE_LIMIT
      ${e?`&& inputValidity[inputValidityOffset + cell] != 0u`:``};
    if (valid) {
      value = bits;
      if (!hasValue || rasterBlockCodecOrder(value) < rasterBlockCodecOrder(minimum)) {
        minimum = value;
      }
      if (!hasValue || rasterBlockCodecOrder(value) > rasterBlockCodecOrder(maximum)) {
        maximum = value;
      }
      hasValue = true;
    } else {
      sixLevels = true;
    }
  }
  tile[slot] = value;
}

var best = fitRasterBlockCodecCandidate(tile, minimum, maximum, sixLevels, 0u);
var bestRefinement = 0u;
if (minimum != maximum && best.maximumDistance.ceiling != 0u) {
  for (var refinement = 1u; refinement <= 2u; refinement++) {
    let candidate = fitRasterBlockCodecCandidate(tile, minimum, maximum, sixLevels, refinement);
    if (rasterBlockCodecDistanceLess(candidate.maximumDistance, best.maximumDistance)) {
      best = candidate;
      bestRefinement = refinement;
    }
  }
}
let base = compressedOffset + index * 4u;
compressed[base] = minimum;
compressed[base + 1u] = maximum;
compressed[base + 2u] = best.packed.x;
compressed[base + 3u] = best.packed.y |
  select(0u, RASTER_BLOCK_CODEC_SIX_LEVEL_FLAG, sixLevels) |
  (bestRefinement << RASTER_BLOCK_CODEC_REFINEMENT_SHIFT);
maximumError[maximumErrorOffset + index] = best.maximumDistance.ceiling;
${t?`if (index == 0u) { approximation[approximationOffset] = 1u; }`:``}
`}}var x={declarations:`
override RASTER_WIDTH: u32;
override BLOCK_COLUMNS: u32;
${v}`,body:`
let address = getRasterBlockCodecAddress(index % RASTER_WIDTH, index / RASTER_WIDTH, BLOCK_COLUMNS);
let base = compressedOffset + 4u * address.x;
let blockWords = vec4<u32>(
  compressed[base], compressed[base + 1u], compressed[base + 2u], compressed[base + 3u]
);
let sample = sampleRasterBlockCodec(blockWords, address.y);
outputValues[outputValuesOffset + index] = sample.valueBits;
outputValidity[outputValidityOffset + index] = sample.validity;`},S=class{id;plan;constructor(t){let{id:n,grid:r,mode:i}=t;e(n??`raster-block-codec`,i===`encode`||i===`decode`,`mode must be encode or decode`),this.id=_(n,i);let{width:a,height:c}=r,u=h(this.id,a,c),d={RASTER_WIDTH:a,BLOCK_COLUMNS:u.blockColumns};if(i===`encode`){let{band:n,output:r,parameters:a}=t,{storage:o,validity:l,scale:f,offset:p,noDataValue:m}=n,{compressed:h,maximumError:g,status:_}=r,v=w(this.id,_);e(this.id,n.format===`float32`,`band.format must be float32`),e(this.id,o.kind===`buffer`,`band.storage.kind must be buffer`),e(this.id,f===void 0||f===1,`band.scale must be 1 when supplied`),e(this.id,p===void 0||p===0,`band.offset must be 0 when supplied`),m!==void 0&&!Number.isNaN(m)&&(s(this.id,`band.noDataValue`,m),e(this.id,a!==void 0,`parameters must supply one uint32 sentinel word for a finite band.noDataValue`)),a!==void 0&&E(this.id,`parameters`,a,1);let{values:y}=o;C(this.id,`band.storage.values`,y,`float32`,u.cellCount),l!==void 0&&C(this.id,`band.validity`,l,`uint32`,u.cellCount),C(this.id,`output.compressed`,h,`uint32`,u.compressedWordCount),C(this.id,`output.maximumError`,g,`float32`,u.blockCount),v!==void 0&&E(this.id,`output.status.approximation`,v,1),this.plan={variant:i,invocationCount:u.blockCount,constants:{...d,RASTER_HEIGHT:c},inputs:{"band.storage.values":y,"band.validity":l,parameters:a},outputs:{"output.compressed":h,"output.maximumError":g,"output.status.approximation":v},bindings:[{name:`inputValues`,view:y,type:`u32`,access:`read`},...l?[{name:`inputValidity`,view:l,type:`u32`,access:`read`}]:[],...a?[{name:`parameters`,view:a,type:`u32`,access:`read`}]:[],{name:`compressed`,view:h,type:`u32`,access:`read_write`},{name:`maximumError`,view:g,type:`u32`,access:`read_write`},...v?[{name:`approximation`,view:v,type:`u32`,access:`read_write`}]:[]],...b(!!l,!!v,!!a)}}else{let{compressed:e,output:n}=t;T(this.id,n);let{values:r,validity:a}=n;C(this.id,`compressed`,e,`uint32`,u.compressedWordCount),C(this.id,`output.values`,r,`float32`,u.cellCount),C(this.id,`output.validity`,a,`uint32`,u.cellCount),this.plan={variant:i,invocationCount:u.cellCount,constants:d,inputs:{compressed:e},outputs:{"output.values":r,"output.validity":a},bindings:[{name:`compressed`,view:e,type:`u32`,access:`read`},{name:`outputValues`,view:r,type:`u32`,access:`read_write`},{name:`outputValidity`,view:a,type:`u32`,access:`read_write`}],...x}}o(this.id,this.plan.outputs,this.plan.inputs),l(this.id,this.plan.outputs,{strictAlignedBindings:!0})}getCommandNodes(e){let{inputs:t,outputs:n,...r}=this.plan;return c(e,this.id,{...t,...n}),[u(e,{...r,id:this.id,operation:`GPURasterBlockCodec`})]}};function C(e,t,n,r,o){a(n,[r],{id:e,contributor:`GPURasterBlockCodec`},t),i(e,`${t} length`,n.length,o)}function w(n,r){if(r!==void 0)return e(n,typeof r==`object`&&!!r,`output.status must be an approximation status map`),t(n,r,[`approximation`],e=>`output.status.${String(e)} is unsupported; only approximation is writable`),r.approximation}function T(t,n){e(t,!(`status`in n),`output.status is unsupported in decode mode`)}function E(e,t,r,i){a(r,[`uint32`],{id:e,contributor:`GPURasterBlockCodec`},t),n(e,t,r,i)}export{h as a,g as i,v as n,m as r,S as t};