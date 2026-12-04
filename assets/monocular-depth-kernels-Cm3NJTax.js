import{u as e}from"./tessera-nano-kernels-P-XF5z1k.js";import{t}from"./monocular-depth-parameters-2w3NUyEB.js";var n=16;function r(e){let r=e=>Math.ceil(e*t/n)*n;return r(e)+2*r(64)}var i=`
fn cubicWeight(distance: f32) -> f32 {
  let magnitude = abs(distance);
  // PyTorch and OpenCV bicubic use a = -0.75 and replicated edge samples.
  if (magnitude <= 1.0) {
    return ((1.25 * magnitude - 2.25) * magnitude) * magnitude + 1.0;
  }
  if (magnitude < 2.0) {
    return ((-0.75 * magnitude + 3.75) * magnitude - 6.0) * magnitude + 3.0;
  }
  return 0.0;
}
fn sampleBicubic(coordinate: vec2f, size: vec2u, channels: u32, channel: u32, start: u32) -> f32 {
  let base = vec2i(floor(coordinate));
  let fraction = coordinate - vec2f(base);
  var value = 0.0;
  for (var row = -1; row <= 2; row++) {
    var horizontal = 0.0;
    let sourceY = u32(clamp(base.y + row, 0, i32(size.y) - 1));
    for (var column = -1; column <= 2; column++) {
      let sourceX = u32(clamp(base.x + column, 0, i32(size.x) - 1));
      horizontal += cubicWeight(f32(column) - fraction.x) *
        source[start + (sourceY * size.x + sourceX) * channels + channel];
    }
    value += cubicWeight(f32(row) - fraction.y) * horizontal;
  }
  return value;
}
`,a=`
fn sampleAlignCorners(position: vec2u, size: vec2u, destinationSize: vec2u, channels: u32, channel: u32) -> f32 {
  let coordinate = min(vec2f(size - vec2u(1)), vec2f(position) *
    vec2f(size - vec2u(1)) / vec2f(max(destinationSize - vec2u(1), vec2u(1))));
  let first = vec2u(floor(coordinate));
  let second = min(first + vec2u(1), size - vec2u(1));
  let fraction = coordinate - vec2f(first);
  let top = mix(source[sourceOffset + (first.y * size.x + first.x) * channels + channel],
    source[sourceOffset + (first.y * size.x + second.x) * channels + channel], fraction.x);
  let bottom = mix(source[sourceOffset + (second.y * size.x + first.x) * channels + channel],
    source[sourceOffset + (second.y * size.x + second.x) * channels + channel], fraction.x);
  return mix(top, bottom, fraction.y);
}
`,o=`
fn gelu(value: f32) -> f32 {
  // Evaluate the complementary erf polynomial on the negative side to avoid cancellation.
  let magnitude = abs(value) * 0.7071067811865476;
  let reciprocal = 1.0 / (1.0 + 0.3275911 * magnitude);
  let complement = (((((1.061405429 * reciprocal - 1.453152027) * reciprocal +
    1.421413741) * reciprocal - 0.284496736) * reciprocal + 0.254829592) * reciprocal) *
    exp(-magnitude * magnitude);
  return 0.5 * value * select(complement, 2.0 - complement, value >= 0.0);
}
`;function s(e,t){let n=(e,t)=>`
let ${e}Unscaled = source[base + ${t}];
let ${e}Bits = bitcast<u32>(${e}Unscaled);
let ${e}Exponent = (${e}Bits >> 23u) & 255u;
let ${e} = select(${e}Unscaled * rowScale, bitcast<f32>(${e}Bits - exponentShiftBits),
  ${e}Exponent > exponentShift && ${e}Exponent < 255u);
`;return`
let base = sourceOffset + (index + ${t}u) * ${e}u;
var maximumExponent = 127u;
for (var channel = 0u; channel < ${e}u; channel++) {
  maximumExponent = max(maximumExponent, (bitcast<u32>(source[base + channel]) >> 23u) & 255u);
}
// Give normal scaled operands their new exponent as bits. Fast math can otherwise move
// a common float scale after subtraction and overflow for opposite-sign extremes.
// The fallback multiplier is normal even at the largest supported shift.
let exponentShift = min(maximumExponent - 127u, 126u);
let exponentShiftBits = exponentShift << 23u;
let rowScale = bitcast<f32>((127u - exponentShift) << 23u);
${n(`anchor`,`0u`)}
var total = 0.0;
for (var channel = 0u; channel < ${e}u; channel++) {
  ${n(`value`,`channel`)}
  total += value - anchor;
}
let mean = total / ${e}.0;
var squared = 0.0;
for (var channel = 0u; channel < ${e}u; channel++) {
  ${n(`value`,`channel`)}
  let centered = (value - anchor) - mean;
  squared += centered * centered;
}
let scaledEpsilon = sqrt(1e-6) * rowScale;
let variance = squared / ${e}.0 + scaledEpsilon * scaledEpsilon;
// Epsilon can underflow in scaled units for a large constant row, whose centered values are zero.
let inverseDeviation = inverseSqrt(select(variance, 1.0, variance == 0.0));
for (var channel = 0u; channel < ${e}u; channel++) {
  ${n(`value`,`channel`)}
  let centered = (value - anchor) - mean;
  destination[destinationOffset + index * ${e}u + channel] =
    centered * inverseDeviation * gain[gainOffset + channel] + shift[shiftOffset + channel];
}
`}function c(t,n,r){let i=n/r;return{declarations:`
${e(t)}
const VALUE_CHANNEL_LANES = 4u;
const VALUE_KEY_LANES = ATTENTION_LANES / VALUE_CHANNEL_LANES;
`,body:`
if (workgroupIndex >= INVOCATION_COUNT / ATTENTION_LANES) { return; }
let lane = localInvocationIndex;
let head = workgroupIndex % ${r}u;
let query = workgroupIndex / ${r}u;
let headStart = head * ${i}u;
let queryStart = projectionsOffset + query * ${3*n}u + headStart;
let queryScale = inverseSqrt(${i}.0);
var maximum = NEGATIVE_FLOAT_LIMIT;
for (var key = lane; key < TOKEN_CAPACITY; key += ATTENTION_LANES) {
  let keyStart = projectionsOffset + key * ${3*n}u + ${n}u + headStart;
  var score = 0.0;
  for (var channel = 0u; channel < ${i}u; channel++) {
    let scaledQuery = projections[queryStart + channel] * queryScale;
    score += scaledQuery * projections[keyStart + channel];
  }
  scores[key] = score;
  maximum = max(maximum, score);
}
let total = softmax(lane, TOKEN_CAPACITY, maximum);
// All lanes must read the softmax denominator before reusing its reduction array.
workgroupBarrier();
let channelLane = lane % VALUE_CHANNEL_LANES;
let keyLane = lane / VALUE_CHANNEL_LANES;
for (var tileStart = 0u; tileStart < ${i}u; tileStart += VALUE_CHANNEL_LANES) {
  let channel = tileStart + channelLane;
  var partial = 0.0;
  if (channel < ${i}u) {
    for (var key = keyLane; key < TOKEN_CAPACITY; key += VALUE_KEY_LANES) {
      let valueStart = projectionsOffset + key * ${3*n}u + ${2*n}u + headStart;
      partial += (scores[key] / total) * projections[valueStart + channel];
    }
  }
  totals[lane] = partial;
  workgroupBarrier();
  for (var stride = VALUE_KEY_LANES / 2u; stride > 0u; stride /= 2u) {
    if (keyLane < stride) { totals[lane] += totals[lane + stride * VALUE_CHANNEL_LANES]; }
    workgroupBarrier();
  }
  if (keyLane == 0u && channel < ${i}u) {
    destination[destinationOffset + query * ${n}u + headStart + channel] = totals[lane];
  }
  // Hold the completed partials until every writer has consumed its sum.
  workgroupBarrier();
}
`}}function l(e,t,n,r){return`
let channel = index % ${t}u;
let pixel = index / ${t}u;
let x = pixel % ${e*n}u;
let y = pixel / ${e*n}u;
let sourceBase = sourceOffset + ((y / ${n}u) * ${e}u + x / ${n}u) * ${t}u;
let kernelCell = (y % ${n}u) * ${n}u + x % ${n}u;
var value = 0.0;
for (var inputChannel = 0u; inputChannel < ${t}u; inputChannel++) {
  let weightIndex = ((inputChannel * ${t}u + channel) * ${n**2}u) + kernelCell;
  value += source[sourceBase + inputChannel] * weights[weightsOffset + weightIndex];
}
destination[destinationOffset + index] = value + weights[weightsOffset + ${r}u + channel];
`}export{r as a,c as i,a as n,s as o,o as r,l as s,i as t};