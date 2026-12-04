import{t as e}from"./raster-kernel-utils-DFXVd3el.js";var t=`
fn viewPlane(pixel: u32, size: vec2u, span: vec2f) -> vec2f {
  let coordinate = vec2f(f32(pixel % size.x), f32(pixel / size.x));
  return ((coordinate + vec2f(0.5)) * 2.0 / vec2f(size) - vec2f(1.0)) * span;
}
`,n=`
fn sampleLinear(coordinate: vec2f, size: vec2u, channels: u32, channel: u32) -> f32 {
  let location = clamp(coordinate, vec2f(0.0), vec2f(size - vec2u(1u)));
  let lower = vec2u(location);
  let upper = min(lower + vec2u(1u), size - vec2u(1u));
  let fraction = location - vec2f(lower);
  let upperLeft = source[sourceOffset + (lower.y * size.x + lower.x) * channels + channel];
  let upperRight = source[sourceOffset + (lower.y * size.x + upper.x) * channels + channel];
  let lowerLeft = source[sourceOffset + (upper.y * size.x + lower.x) * channels + channel];
  let lowerRight = source[sourceOffset + (upper.y * size.x + upper.x) * channels + channel];
  return mix(mix(upperLeft, upperRight, fraction.x), mix(lowerLeft, lowerRight, fraction.x), fraction.y);
}
`,r=`
fn sourceCenter(index: u32, inputSize: u32, outputSize: u32) -> f32 {
  return (f32(index) + 0.5) * f32(inputSize) / f32(outputSize) - 0.5;
}
fn triangleRadius(inputSize: u32, outputSize: u32) -> f32 {
  return max(1.0, f32(inputSize) / f32(outputSize));
}
fn triangleRange(center: f32, radius: f32, size: u32) -> vec2i {
  return vec2i(max(0, i32(ceil(center - radius))), min(i32(size) - 1, i32(floor(center + radius))));
}
fn triangleWeight(index: i32, center: f32, radius: f32) -> f32 {
  return max(0.0, 1.0 - abs(f32(index) - center) / radius);
}
`;function i(e,t,r,i,a){let o=t.width*t.height,s=Math.ceil(t.channels/8),c=Math.ceil(o/8)*s,l=e.channels*r**2;return{invocationCount:c*64,cooperative:!0,declarations:`
${i?n:``}
var<workgroup> samples: array<f32, 64>;
var<workgroup> filters: array<f32, 64>;
`,body:`
if (workgroupIndex >= ${c}u) { return; }
let lane = localInvocationIndex;
let tileRow = lane / 8u;
let tileColumn = lane % 8u;
let pixel = (workgroupIndex / ${s}u) * 8u + tileRow;
let outputBase = (workgroupIndex % ${s}u) * 8u;
let outputChannel = outputBase + tileColumn;
let origin = vec2i(i32(pixel % ${t.width}u), i32(pixel / ${t.width}u));
var result = 0.0;
for (var start = 0u; start < ${l}u; start += 8u) {
  let sampleIndex = start + tileColumn;
  var sample = 0.0;
  if (pixel < ${o}u && sampleIndex < ${l}u) {
    let cell = sampleIndex / ${e.channels}u;
    let inputChannel = sampleIndex % ${e.channels}u;
    let offset = vec2i(i32(cell % ${r}u), i32(cell / ${r}u)) - vec2i(${Math.floor(r/2)});
    let coordinate = clamp(origin + offset, vec2i(0), vec2i(${t.width-1}, ${t.height-1}));
    ${i?`sample = sampleLinear((vec2f(coordinate) + vec2f(0.5)) * 0.5 - vec2f(0.5),
          vec2u(${e.width}u, ${e.height}u), ${e.channels}u, inputChannel);`:`sample = source[sourceOffset + (u32(coordinate.y) * ${e.width}u + u32(coordinate.x)) *
          ${e.channels}u + inputChannel];`}
    ${a?`sample = select(sample, 0.0, sample < 0.0);`:``}
  }
  samples[lane] = sample;
  let filterIndex = start + tileRow;
  var filterValue = 0.0;
  if (outputChannel < ${t.channels}u && filterIndex < ${l}u) {
    let inputChannel = filterIndex % ${e.channels}u;
    let cell = filterIndex / ${e.channels}u;
    filterValue = weights[weightsOffset + (outputChannel * ${e.channels}u + inputChannel) * ${r**2}u + cell];
  }
  filters[lane] = filterValue;
  workgroupBarrier();
  for (var component = 0u; component < 8u; component++) {
    result += samples[tileRow * 8u + component] * filters[component * 8u + tileColumn];
  }
  workgroupBarrier();
}
if (pixel < ${o}u && outputChannel < ${t.channels}u) {
  destination[destinationOffset + pixel * ${t.channels}u + outputChannel] =
    result + bias[biasOffset + outputChannel];
}
`}}function a(e,t){return`
let pixel = index / ${t}u;
let channel = index % ${t}u;
let x = pixel % ${e.width*2}u;
let y = pixel / ${e.width*2}u;
let sourceBase = sourceOffset + ((y / 2u) * ${e.width}u + x / 2u) * ${e.channels}u;
let cell = 2u * (y % 2u) + x % 2u;
var result = bias[biasOffset + channel];
for (var inputChannel = 0u; inputChannel < ${e.channels}u; inputChannel++) {
  let filterIndex = (inputChannel * ${t}u + channel) * 4u + cell;
  result += source[sourceBase + inputChannel] * weights[weightsOffset + filterIndex];
}
destination[destinationOffset + index] = result;
`}function o(){return`
let base = index * 3u;
let depth = exp(source[sourceOffset + base + 2u]);
let resultBase = index * 4u;
destination[destinationOffset + resultBase] = source[sourceOffset + base] * depth;
destination[destinationOffset + resultBase + 1u] = source[sourceOffset + base + 1u] * depth;
destination[destinationOffset + resultBase + 2u] = depth;
destination[destinationOffset + resultBase + 3u] = maskLogits[maskLogitsOffset + index];
`}var s=`
${e}
fn finiteVector(value: vec3f) -> bool {
  return finite(value.x) && finite(value.y) && finite(value.z);
}
`,c=`
fn keepImageGeometryMask(logit: f32) -> bool {
  return finite(logit) && logit >= bitcast<f32>(0x33c00001u);
}
`,l=`
fn multiplyImageGeometryRatio(first: f32, second: f32, divisor: f32) -> f32 {
  if (first == 0.0) { return 0.0; }
  let left = frexp(first);
  let right = frexp(second);
  let denominator = frexp(divisor);
  let significand = frexp(left.fract * right.fract / denominator.fract);
  let exponent = left.exp + right.exp - denominator.exp + significand.exp;
  if (exponent > 128) { return missing(); }
  return ldexp(significand.fract, exponent);
}
`,u=`
fn getMetricDepth(shiftedDepth: f32, logScale: f32) -> f32 {
  if (!finite(shiftedDepth) || !finite(logScale)) { return missing(); }
  // Even the full f32 depth range cannot offset exp outside these bounds.
  if (shiftedDepth <= 0.0 || logScale < -256.0) { return 0.0; }
  if (logScale > 256.0) { return missing(); }
  // Split logScale into an integer power of two and a small residual. The high
  // part of ln(2) multiplies exactly over the bounded exponent range.
  let scaleExponent = round(logScale * 1.4426950408889634);
  let residual = (logScale - scaleExponent * 0.693115234375) -
    scaleExponent * 0.00003194618494530942;
  let depthParts = frexp(shiftedDepth);
  let significand = frexp(depthParts.fract * exp(residual));
  let exponent = depthParts.exp + i32(scaleExponent) + significand.exp;
  if (exponent > 128) { return missing(); }
  if (exponent < -149) { return 0.0; }
  return ldexp(significand.fract, exponent);
}
`,d=1e-12;function f(e,n){let r=`vec2f(${e}.0, ${n}.0) / length(vec2f(${e}.0, ${n}.0))`;return{invocationCount:e*n,declarations:`
${s}
${t}
${c}
${l}
${u}`,body:`
let indexBase = 3u * index;
let rawBase = pointsOffset + 4u * index;
let point = vec3f(points[rawBase], points[rawBase + 1u], points[rawBase + 2u]);
let maskLogit = points[rawBase + 3u];
let normalBase = normalLogitsOffset + indexBase;
let normal = vec3f(normalLogits[normalBase], normalLogits[normalBase + 1u], normalLogits[normalBase + 2u]);
let hasCamera = imageFlags[imageFlagsOffset] == 0u && camera[cameraOffset + 2u] == 1.0;
let focal = select(1.0, camera[cameraOffset], hasCamera);
let shiftedDepth = (point.z - camera[cameraOffset + 1u]) + camera[cameraOffset + 6u];
let metricDepth = getMetricDepth(shiftedDepth, scale[scaleOffset]);
let uv = viewPlane(index, vec2u(${e}u, ${n}u), ${r});
var lateral = vec2f(0.0);
if (finite(metricDepth) && metricDepth > 0.0) {
  lateral = vec2f(multiplyImageGeometryRatio(uv.x, metricDepth, focal),
    multiplyImageGeometryRatio(uv.y, metricDepth, focal));
}
let projected = vec3f(lateral, metricDepth);
let keepMask = keepImageGeometryMask(maskLogit);
let normalMagnitude = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
let minimumNormalLength = ${d};
let normalHasDirection = normalMagnitude >= minimumNormalLength ||
  length(normal / minimumNormalLength) >= 1.0;
let usableResult = finiteVector(point) && finiteVector(projected) && finite(maskLogit) &&
  finiteVector(normal) && (!keepMask || normalHasDirection);
let valid = hasCamera && usableResult && keepMask && metricDepth > 0.0;
let result = select(vec3f(missing()), projected, vec3<bool>(valid));
pointMap[pointMapOffset + indexBase] = result.x;
pointMap[pointMapOffset + indexBase + 1u] = result.y;
pointMap[pointMapOffset + indexBase + 2u] = result.z;
depth[depthOffset + index] = result.z;
availability[availabilityOffset + index] = select(select(0u, 2u, !usableResult), 1u, valid);`}}function p(e){return{invocationCount:e,body:`
let base = index * 3u;
let normal = vec3f(source[sourceOffset + base], source[sourceOffset + base + 1u], source[sourceOffset + base + 2u]);
let state = availability[availabilityOffset + index];
let valid = state == 1u;
var value = vec3f(0.0);
if (valid) {
  let magnitude = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
  // Cap the divisor at 2^125 so its reciprocal stays in the normal f32 range.
  let scaled = normal / min(magnitude, 4.253529586511731e37);
  value = scaled / length(scaled);
}
normals[normalsOffset + base] = value.x;
normals[normalsOffset + base + 1u] = value.y;
normals[normalsOffset + base + 2u] = value.z;
validity[validityOffset + index] = u32(valid);
if (valid) { atomicOr(&flags[flagsOffset], 1u); }
if (state == 2u) { atomicOr(&flags[flagsOffset], 2u); }`}}export{r as a,p as c,a as d,l as i,f as l,s as n,t as o,c as r,i as s,n as t,o as u};