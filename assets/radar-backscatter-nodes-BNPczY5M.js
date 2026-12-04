import{a as e}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as r,r as i}from"./wgsl-common-BKrfDSni.js";import{n as a}from"./radar-backscatter-parameters-_dj2haSo.js";function o(e){return`
${i}
${r}
${e.hasNoDataValue?`override NO_DATA_VALUE: f32;`:``}
fn getInputValue(pixel: u32) -> f32 {
  ${e.hasValidity?`if (sourceValidity[sourceValidityOffset + pixel] == 0u) { return getNaN(); }`:``}
  let value = sourceValues[sourceValuesOffset + pixel];
  ${e.hasNoDataValue?`if (value == NO_DATA_VALUE) { return getNaN(); }`:``}
  return value;
}
fn isPower(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return isFiniteValueBits(bits) && (bits <= 0x7fffffffu || bits == 0x80000000u);
}
fn writeValue(pixel: u32, value: f32) {
  let usable = ${e.allowSignedOutput?`isFiniteValue(value)`:`isPower(value)`};
  resultValues[resultValuesOffset + pixel] = select(getNaN(), value, usable);
  resultValidity[resultValidityOffset + pixel] = u32(usable);
}
`}function s(e){return e===`intensity`?`writeValue(index, getInputValue(index));`:`
let decibels = getInputValue(index);
if (!isFiniteValue(decibels) || decibels > ${a}) {
  writeValue(index, getNaN());
  return;
}
// 10^(dB/10) = 2^(dB * log2(10) / 10).
writeValue(index, exp2(decibels * 0.3321928094887362));
`}var c=`
let power = getInputValue(index);
if (!isPower(power) || power <= 0.0) {
  writeValue(index, getNaN());
  return;
}
let decibels = log2(power) * 3.010299956639812;
writeValue(index, (decibels - GALILEO_MEAN_DB) / GALILEO_FOUR_DEVIATIONS_DB + 0.5);
`;function l(e){return`
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override WINDOW_RADIUS: i32;

fn getWindowPower(column: i32, row: i32) -> f32 {
  let lastColumn = i32(GRID_WIDTH) - 1;
  let lastRow = i32(GRID_HEIGHT) - 1;
  ${e===`nodata`?`
  if (column < 0 || column > lastColumn || row < 0 || row > lastRow) {
    return getNaN();
  }
  let windowColumn = column;
  let windowRow = row;`:`
  let windowColumn = clamp(column, 0, lastColumn);
  let windowRow = clamp(row, 0, lastRow);`}
  return getInputValue(u32(windowRow) * GRID_WIDTH + u32(windowColumn));
}
`}var u=`
let center = getInputValue(index);
if (!isPower(center) || noiseVariance == 0.0 || WINDOW_RADIUS == 0) {
  writeValue(index, center);
  return;
}
let column = i32(index % GRID_WIDTH);
let row = i32(index / GRID_WIDTH);

// Set a common power-of-two scale before forming moments. Construct both directions directly
// so the compiler need not form an approximate reciprocal near float32 extremes.
var maximum = center;
for (var rowOffset = -WINDOW_RADIUS; rowOffset <= WINDOW_RADIUS; rowOffset++) {
  for (var columnOffset = -WINDOW_RADIUS; columnOffset <= WINDOW_RADIUS; columnOffset++) {
    let power = getWindowPower(column + columnOffset, row + rowOffset);
    if (isPower(power)) { maximum = max(maximum, power); }
  }
}
if (maximum == 0.0) {
  writeValue(index, center);
  return;
}
let scaleExponent = clamp(frexp(maximum).exp - 1, -126, 126);
let normalization = ldexp(1.0, scaleExponent);
let inverseNormalization = ldexp(1.0, -scaleExponent);

// Welford's centered update avoids E[X²] - E[X]² cancellation.
var count = 0u;
var mean = 0.0;
var centeredSquares = 0.0;
for (var rowOffset = -WINDOW_RADIUS; rowOffset <= WINDOW_RADIUS; rowOffset++) {
  for (var columnOffset = -WINDOW_RADIUS; columnOffset <= WINDOW_RADIUS; columnOffset++) {
    let power = getWindowPower(column + columnOffset, row + rowOffset);
    if (isPower(power)) {
      let normalizedPower = power * inverseNormalization;
      count++;
      let difference = normalizedPower - mean;
      mean += difference / f32(count);
      centeredSquares += difference * (normalizedPower - mean);
    }
  }
}
if (count <= 1u) {
  writeValue(index, center);
  return;
}
let variance = max(0.0, centeredSquares / f32(count - 1u));
// Divide the bounded moments, then compare before dividing by relativeVariance.
// Multiplying a large noise variance by the squared mean could overflow instead.
var filtered = mean;
if (variance > 0.0 && mean > 0.0) {
  let relativeVariance = variance / (mean * mean);
  if (noiseVariance < relativeVariance) {
    let meanWeight = noiseVariance / relativeVariance;
    filtered = (center * inverseNormalization) * (1.0 - meanWeight) + mean * meanWeight;
  }
}
// The estimator is a convex combination. Bound roundoff before scaling back.
writeValue(index, min(filtered, maximum * inverseNormalization) * normalization);
`;function d(r,i,a){let{id:d,grid:f,input:p,inputComplete:m,output:h,pixelCount:g,views:_}=i;e(r,d,_);let v=`parameters`in a?a:void 0,y=`galileo`in a?a.galileo:void 0,b=p.noDataValue!==void 0,x=o({hasValidity:!!p.validity,hasNoDataValue:b,allowSignedOutput:!!y}),S=`encoding`in a?s(a.encoding):y?c:u;return n(r,{id:`${d}-compute`,operation:v?`GPURasterLeeSpeckleFilter`:y?`GPUGalileoRadarNormalize`:`GPURasterBackscatter`,invocationCount:g,constants:{...p.noDataValue===void 0?{}:{NO_DATA_VALUE:p.noDataValue},...v?{GRID_WIDTH:f.width,GRID_HEIGHT:f.height,WINDOW_RADIUS:v.radius}:{},...y?{GALILEO_MEAN_DB:y.mean,GALILEO_FOUR_DEVIATIONS_DB:y.fourDeviations}:{}},bindings:[t(`sourceValues`,p.values),...p.validity?[t(`sourceValidity`,p.validity)]:[],...m?[t(`sourceComplete`,m)]:[],...v?[t(`parameters`,v.parameters)]:[],t(`resultValues`,h.values,`read_write`),t(`resultValidity`,h.validity,`read_write`),t(`isComplete`,h.complete,`read_write`)],declarations:x+(v?l(v.borderMode):``)+(y?`override GALILEO_MEAN_DB: f32; override GALILEO_FOUR_DEVIATIONS_DB: f32;`:``),body:`
${v?`let noiseVariance = parameters[parametersOffset];`:``}
let usableInput = ${m?`sourceComplete[sourceCompleteOffset] == 1u`:`true`};
let usableParameters = ${v?`isPower(noiseVariance)`:`true`};
let complete = usableInput && usableParameters;
if (index == 0u) { isComplete[isCompleteOffset] = u32(complete); }
if (!complete) {
  writeValue(index, getNaN());
  return;
}
${S}
`})}export{d as t};