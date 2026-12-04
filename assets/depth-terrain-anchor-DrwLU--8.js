import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{n,t as r}from"./gpu-convolution-BXEv7yJW.js";import{c as i,d as a,g as o,n as s}from"./construction-snapshot-DoJVhTks.js";import{b as c}from"./spatial-context-DmS4L1rK.js";import{a as l,i as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as d,N as f,O as p,_ as m,j as h,v as ee,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as v,r as te}from"./splat-scene-BBLMb_cA.js";import{t as y}from"./gpu-histogram-DnBGJTMB.js";import{t as b}from"./gpu-reduction-3lRYdrui.js";import{t as ne}from"./gpu-sort-DJW-ayr2.js";import{d as x,s as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as w,p as T,r as re,t as E}from"./wgsl-common-BKrfDSni.js";import{t as D}from"./binary-search-wgsl-KqEjkes6.js";import{n as O}from"./uint64-wgsl-j3I60ZlC.js";import{n as k}from"./define-run-CmSjKmXo.js";import{c as A}from"./display-DupAEhRQ.js";import{vr as j,yr as M}from"./entry-preview-BpX85BBF.js";var N=`gpu-depth-terrain-anchor`,P=65536,F=4294967295,I=2**-126,L=1e-5,R={focalX:0,skew:1,principalX:2,focalY:3,principalY:4,cameraToEnu:5,eye:14,minimumPredictedRange:17,maximumPredictedRange:18,minimumTerrainRange:19,maximumTerrainRange:20,nearRadius:21,objectMargin:22,minimumObjectGap:23,correctionSigma:24,maximumCorrectionLogResidual:25,minimumCorrectionWeight:26,edgeRatio:27,sigmaFraction:28,flatFraction:29,maximumStretch:30,opacity:31,minimumBinSamplesLow:32,minimumBinSamplesHigh:33};function ie(e,n=new Float32Array(34)){let r=N;t(r,n instanceof Float32Array&&n.length===34,`target must contain 34 float32 rows`);let{intrinsics:i,cameraToEnu:a,eye:o}=e;t(r,i?.length===9&&Array.from(i).every(e=>Number.isFinite(Math.fround(e)))&&i[3]===0&&i[6]===0&&i[7]===0&&i[8]===1,`intrinsics must be finite float32 row-major [focalX, skew, principalX, 0, focalY, principalY, 0, 0, 1]`),_(r,`intrinsics.focalX`,i[0],I),_(r,`intrinsics.focalY`,i[4],I),t(r,a?.length===9&&Array.from(a).every(Number.isFinite),`cameraToEnu must contain nine finite rotation values`);let[s,c,l,u,d,f,p,h,ee]=Array.from(a,Math.fround);t(r,Math.abs(Math.hypot(s,u,p)-1)<=1e-5&&Math.abs(Math.hypot(c,d,h)-1)<=1e-5&&Math.abs(s*c+u*d+p*h)<=1e-5&&Math.hypot(u*h-p*d-l,p*c-s*h-f,s*d-u*c-ee)<=1e-5,`cameraToEnu must be a proper orthonormal rotation within 1e-5 in float32`),t(r,o?.length===3&&Array.from(o).every(e=>Number.isFinite(Math.fround(e))),`eye must contain three finite float32 ENU coordinates`);let g={minimumPredictedRange:e.minimumPredictedRange??.25,maximumPredictedRange:e.maximumPredictedRange??3e3,minimumTerrainRange:e.minimumTerrainRange??15,maximumTerrainRange:e.maximumTerrainRange??3e3,nearRadius:e.nearRadius??150,objectMargin:e.objectMargin??.5,minimumObjectGap:e.minimumObjectGap??3,correctionSigma:e.correctionSigma??4,maximumCorrectionLogResidual:e.maximumCorrectionLogResidual??-1,minimumCorrectionWeight:e.minimumCorrectionWeight??.001,edgeRatio:e.edgeRatio??1.5,sigmaFraction:e.sigmaFraction??.6,flatFraction:e.flatFraction??.15,maximumStretch:e.maximumStretch??4,opacity:e.opacity??1};for(let[e,n,i]of[[`Predicted`,g.minimumPredictedRange,g.maximumPredictedRange],[`Terrain`,g.minimumTerrainRange,g.maximumTerrainRange]])_(r,`minimum${e}Range`,n,I),_(r,`maximum${e}Range`,i,I),t(r,Math.fround(Math.log(Math.fround(i)))>Math.fround(Math.log(Math.fround(n))),`maximum${e}Range must exceed minimum${e}Range in float32 log space`);_(r,`nearRadius`,g.nearRadius,I),_(r,`objectMargin`,g.objectMargin,0,1),_(r,`minimumObjectGap`,g.minimumObjectGap,0),_(r,`correctionSigma`,g.correctionSigma,.25),e.maximumCorrectionLogResidual!==void 0&&_(r,`maximumCorrectionLogResidual`,g.maximumCorrectionLogResidual,0);let v=e.minimumBinSamples??4;m(r,`minimumBinSamples`,v,1,F),_(r,`minimumCorrectionWeight`,g.minimumCorrectionWeight,0,1),_(r,`edgeRatio`,g.edgeRatio,g.edgeRatio===0?0:1),_(r,`sigmaFraction`,g.sigmaFraction,I),_(r,`flatFraction`,g.flatFraction,I,1),_(r,`maximumStretch`,g.maximumStretch,1),_(r,`opacity`,g.opacity,0,1),n.set([i[0],i[1],i[2],i[4],i[5]]),n.set(a,R.cameraToEnu),n.set(o,R.eye);for(let[e,t]of Object.entries(g))n[R[e]]=t;return n[R.minimumBinSamplesLow]=v&65535,n[R.minimumBinSamplesHigh]=v>>>16,n}var z={Sky:0,Terrain:1,Object:2,Far:3,Unknown:4},B=`
struct ScaledPinholeRay {
  components: vec3f,
  exponent: i32,
}

fn alignPinholeComponent(value: f32, exponent: i32) -> f32 {
  return select(0.0, ldexp(value, clamp(exponent, -126, 0)), exponent >= -126);
}

// Keep the homogeneous products in mantissa/exponent form: (x*fy - skew*y, y*fx, fx*fy).
// Only divide by the focal mantissas. The common ray exponent may exceed the float32 range.
fn getScaledPinholeRay(pixel: vec2f, principal: vec2f, focal: vec2f, skew: f32) -> ScaledPinholeRay {
  let offset = frexp(pixel - principal);
  let focalParts = frexp(focal);
  let skewParts = frexp(skew);
  let first = offset.fract.x * focalParts.fract.y;
  let second = skewParts.fract * offset.fract.y;
  let firstExponent = offset.exp.x + focalParts.exp.y;
  let secondExponent = skewParts.exp + offset.exp.y;
  let rightScale = max(select(-1024, firstExponent, first != 0.0),
                       select(-1024, secondExponent, second != 0.0));
  // Keep the cancellation accurate when the skew product nearly equals the first product.
  let scaledOffset = alignPinholeComponent(offset.fract.x, firstExponent - rightScale);
  let scaledSkew = alignPinholeComponent(skewParts.fract, secondExponent - rightScale);
  let roundedSecond = scaledSkew * offset.fract.y;
  let rightParts = frexp(fma(scaledOffset, focalParts.fract.y, -roundedSecond) -
                        fma(scaledSkew, offset.fract.y, -roundedSecond));
  let rightExponent = rightScale + rightParts.exp - focalParts.exp.x - focalParts.exp.y;
  let downExponent = offset.exp.y - focalParts.exp.y;
  let exponent = max(max(0, select(0, rightExponent, rightParts.fract != 0.0)),
                     select(0, downExponent, offset.fract.y != 0.0));
  let right = rightParts.fract / (focalParts.fract.x * focalParts.fract.y);
  let down = offset.fract.y / focalParts.fract.y;
  return ScaledPinholeRay(vec3f(alignPinholeComponent(right, rightExponent - exponent),
                               alignPinholeComponent(down, downExponent - exponent),
                               alignPinholeComponent(1.0, -exponent)), exponent);
}
`,V=`
fn parameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }

fn getParameterVector(slot: u32) -> vec3f {
  return vec3f(parameter(slot), parameter(slot + 1u), parameter(slot + 2u));
}
`,H=`
${re}
${T}
const MINIMUM_NORMAL = ${C(I)};
const MISSING = 0xffffffffu;

fn positiveNormal(value: f32) -> bool {
  return value >= MINIMUM_NORMAL && isFiniteValue(value);
}

fn isNonnegativeRange(value: f32) -> bool {
  return value >= 0.0 && isFiniteValue(value);
}

fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`,U=`
fn predictedLogBounds() -> vec2f {
  return log(vec2f(parameter(${R.minimumPredictedRange}u),
                   parameter(${R.maximumPredictedRange}u)));
}
fn terrainLogBounds() -> vec2f {
  return log(terrainMetricBounds());
}
fn terrainMetricBounds() -> vec2f {
  return vec2f(parameter(${R.minimumTerrainRange}u),
               parameter(${R.maximumTerrainRange}u));
}
`,W=`
${H}
${V}
${B}
fn getCameraRay(pixel: vec2u) -> ScaledPinholeRay {
  let image = vec2f(pixel) + vec2f(0.5);
  let principal = vec2f(parameter(${R.principalX}u), parameter(${R.principalY}u));
  let focal = vec2f(parameter(${R.focalX}u), parameter(${R.focalY}u));
  return getScaledPinholeRay(image, principal, focal, parameter(${R.skew}u));
}

fn toEnu(direction: vec3f) -> vec3f {
  return vec3f(
    dot(getParameterVector(${R.cameraToEnu}u), direction),
    dot(getParameterVector(${R.cameraToEnu+3}u), direction),
    dot(getParameterVector(${R.cameraToEnu+6}u), direction)
  );
}
`,G=`
${W}
${U}
override HAS_MODEL_COMPLETE: bool;
override HAS_TERRAIN_COMPLETE: bool;
`,ae=`
frame[frameOffset] = 0u;
if ((HAS_MODEL_COMPLETE && modelComplete[modelCompleteOffset] == 0u) ||
    (HAS_TERRAIN_COMPLETE && terrainComplete[terrainCompleteOffset] == 0u)) { return; }
for (var slot = 0u; slot < 34u; slot++) {
  if (!isFiniteValue(parameter(slot))) { return; }
}
let tolerance = ${C(L)};
let right = toEnu(vec3f(1.0, 0.0, 0.0));
let down = toEnu(vec3f(0.0, 1.0, 0.0));
let forward = toEnu(vec3f(0.0, 0.0, 1.0));
if (!(abs(length(right) - 1.0) <= tolerance && abs(length(down) - 1.0) <= tolerance &&
      abs(dot(right, down)) <= tolerance && length(cross(right, down) - forward) <= tolerance)) {
  return;
}
let edgeRatio = parameter(${R.edgeRatio}u);
let cutoff = parameter(${R.maximumCorrectionLogResidual}u);
let sampleHalves = vec2f(parameter(${R.minimumBinSamplesLow}u),
                        parameter(${R.minimumBinSamplesHigh}u));
if (any(sampleHalves < vec2f(0.0)) || any(sampleHalves > vec2f(65535.0)) ||
    any(floor(sampleHalves) != sampleHalves) || all(sampleHalves == vec2f(0.0))) { return; }
if (!positiveNormal(parameter(${R.focalX}u)) ||
    !positiveNormal(parameter(${R.focalY}u)) ||
    !positiveNormal(parameter(${R.minimumPredictedRange}u)) ||
    !positiveNormal(parameter(${R.minimumTerrainRange}u)) ||
    parameter(${R.maximumPredictedRange}u) <= parameter(${R.minimumPredictedRange}u) ||
    parameter(${R.maximumTerrainRange}u) <= parameter(${R.minimumTerrainRange}u) ||
    !positiveNormal(parameter(${R.nearRadius}u)) ||
    !positiveNormal(parameter(${R.sigmaFraction}u)) ||
    !positiveNormal(parameter(${R.flatFraction}u)) ||
    parameter(${R.flatFraction}u) > 1.0 ||
    parameter(${R.maximumStretch}u) < 1.0 ||
    parameter(${R.opacity}u) < 0.0 || parameter(${R.opacity}u) > 1.0 ||
    parameter(${R.objectMargin}u) < 0.0 || parameter(${R.objectMargin}u) > 1.0 ||
    parameter(${R.minimumObjectGap}u) < 0.0 ||
    parameter(${R.correctionSigma}u) < 0.25 ||
    (cutoff < 0.0 && cutoff != -1.0) ||
    parameter(${R.minimumCorrectionWeight}u) < 0.0 ||
    parameter(${R.minimumCorrectionWeight}u) > 1.0 ||
    (edgeRatio != 0.0 && edgeRatio < 1.0)) { return; }
let predicted = predictedLogBounds();
let terrain = terrainLogBounds();
frame[frameOffset] = u32(predicted.x < predicted.y && terrain.x < terrain.y);
`,oe=`
const SKY_FLAG = 1u;
const OBJECT_FLAG = 2u;
const INACTIVE_FLAG = 4u;
`,se=`
maskedTerrain[maskedTerrainOffset + index] = select(
  getNaN(), terrainRange[terrainRangeOffset + index], terrainValidity[terrainValidityOffset + index] != 0u
);
`,ce=`
${W}
${U}
${oe}
override IMAGE_WIDTH: u32;
override HAS_SKY: bool;
override HAS_OBJECTS: bool;
`,le=`
let base = preparedOffset + 4u * index;
prepared[base] = getNaN();
prepared[base + 1u] = getNaN();
prepared[base + 2u] = f32(INACTIVE_FLAG);
prepared[base + 3u] = getNaN();
if (frame[frameOffset] == 0u) { return; }
prepared[base + 2u] = 0.0;
if (HAS_SKY && sky[skyOffset + index] != 0u) {
  prepared[base + 2u] = f32(SKY_FLAG);
  return;
}
let terrainValue = terrainRange[terrainRangeOffset + index];
if (isNonnegativeRange(terrainValue)) {
  prepared[base + 3u] = terrainValue;
  let bounds = terrainMetricBounds();
  if (terrainValue >= bounds.x && terrainValue <= bounds.y) {
    prepared[base + 1u] = log(terrainValue);
  }
}
if (HAS_OBJECTS && objects[objectsOffset + index] != 0u) {
  prepared[base + 2u] = f32(OBJECT_FLAG);
}
let depth = predictedDepth[predictedDepthOffset + index];
if (modelValidity[modelValidityOffset + index] == 0u || !positiveNormal(depth)) { return; }
let ray = getCameraRay(vec2u(index % IMAGE_WIDTH, index / IMAGE_WIDTH));
let rayLength = length(ray.components);
if (ray.exponent == 0) {
  prepared[base] = log(depth) + log(rayLength);
} else {
  let depthParts = frexp(depth);
  prepared[base] = log(depthParts.fract * rayLength) +
    f32(depthParts.exp + ray.exponent) * 0.6931471805599453;
}
`,ue=`
${V}
override RADIUS: u32;
`,de=`
if (frame[frameOffset] == 0u) {
  taps[tapsOffset + index] = f32(index == RADIUS);
  return;
}
let sigma = parameter(${R.correctionSigma}u);
let distance = f32(i32(index) - i32(RADIUS)) / sigma;
taps[tapsOffset + index] = exp(-0.5 * distance * distance);
`,fe=`
normalizedTaps[normalizedTapsOffset + index] = taps[tapsOffset + index] / weightSum[weightSumOffset];
`,pe=`
${V}
override AXIS_LENGTH: u32;
override AXIS_STRIDE: u32;
override SHIFT: u32;
`,me=`
if (parameter(${R.minimumCorrectionWeight}u) != 1.0) { return; }
let coordinate = (index / AXIS_STRIDE) % AXIS_LENGTH;
var covered = false;
if (coordinate + SHIFT < AXIS_LENGTH) {
  covered = spans[spansOffset + index] != 0.0 &&
    spans[spansOffset + index + SHIFT * AXIS_STRIDE] != 0.0;
}
coverage[coverageOffset + index] = f32(covered);
`,{Sky:he,Terrain:K,Object:ge,Far:_e,Unknown:ve}=z,ye=`
${H}
const SKY = ${he}u;
const TERRAIN = ${K}u;
const OBJECT = ${ge}u;
const FAR = ${_e}u;
const UNKNOWN = ${ve}u;
`,be=`
${ye}
${V}
${oe}
override HAS_SKY: bool;
override CORRECTION_RADIUS: u32;
override IMAGE_WIDTH: u32;
override FULL_FOOTPRINT_FITS: bool;

fn hasFullCorrectionSupport(index: u32) -> bool {
  if (CORRECTION_RADIUS == 0u) { return true; }
  let column = index % IMAGE_WIDTH;
  let row = index / IMAGE_WIDTH;
  if (!FULL_FOOTPRINT_FITS || column < CORRECTION_RADIUS || row < CORRECTION_RADIUS) {
    return false;
  }
  let start = (row - CORRECTION_RADIUS) * IMAGE_WIDTH + column - CORRECTION_RADIUS;
  return fullSupport[fullSupportOffset + start] != 0.0;
}
`,xe=`
let base = preparedOffset + 4u * index;
let destination = pixelsOffset + 4u * index;
var classification = UNKNOWN;
var range = getNaN();
var correction = 1.0;
var hasAnchoredRange = false;
let flags = u32(prepared[base + 2u]);
let modelValid = isFiniteValue(prepared[base]);
let terrain = prepared[base + 3u];
let terrainValid = isNonnegativeRange(terrain);
let nearRadius = parameter(${R.nearRadius}u);
if ((flags & INACTIVE_FLAG) == 0u) {
  let hasFit = complete[completeOffset] != 0u;
  var logCorrection = 0.0;
  var useCorrection = false;
  if (hasFit) {
    let support = denominator[denominatorOffset + index];
    let minimumWeight = parameter(${R.minimumCorrectionWeight}u);
    if (support > 0.0 && ((minimumWeight < 1.0 && support >= minimumWeight) ||
        (minimumWeight == 1.0 && hasFullCorrectionSupport(index)))) {
      useCorrection = true;
      logCorrection = numerator[numeratorOffset + index] / support;
    }
    let candidateCorrection = exp(logCorrection);
    correction = select(getNaN(), candidateCorrection, positiveNormal(candidateCorrection));
  }
  if ((flags & SKY_FLAG) != 0u) {
    classification = SKY;
  } else if (!modelValid) {
    if (terrainValid) {
      classification = FAR;
      range = terrain;
    } else if (!HAS_SKY) {
      classification = SKY;
    }
  } else if (!hasFit) {
    if (terrainValid) {
      classification = select(FAR, TERRAIN, terrain <= nearRadius);
      range = terrain;
    }
  } else {
    var candidateRange = terrain;
    if (CORRECTION_RADIUS != 0u || !useCorrection) {
      candidateRange = exp(curveByPixel[curveByPixelOffset + index] + logCorrection);
    }
    if (positiveNormal(candidateRange)) {
      range = candidateRange;
      hasAnchoredRange = true;
      if ((flags & OBJECT_FLAG) != 0u) {
        classification = OBJECT;
      } else if (range > nearRadius) {
        classification = FAR;
      } else if (!terrainValid ||
          (range < terrain * (1.0 - parameter(${R.objectMargin}u)) &&
           terrain - range >= parameter(${R.minimumObjectGap}u))) {
        classification = OBJECT;
      } else {
        classification = TERRAIN;
      }
    }
  }
}
pixels[destination] = range;
pixels[destination + 1u] = correction;
pixels[destination + 2u] = f32(classification);
pixels[destination + 3u] = f32(hasAnchoredRange);
`,Se=`
let base = pixelsOffset + 4u * index;
range[rangeOffset + index] = pixels[base];
correction[correctionOffset + index] = pixels[base + 1u];
pixelClasses[pixelClassesOffset + index] = u32(pixels[base + 2u]);
validity[validityOffset + index] = u32(isNonnegativeRange(pixels[base]));
`,q=`
override BIN_COUNT: u32;
const SUBBINS = 256u;
`,J=`
${H}
${V}
${U}

fn fitCoordinate(predicted: f32) -> f32 {
  let rounded = floor(predicted * ${P}.0 + 0.5) / ${P}.0;
  return select(rounded, 0.0, rounded == 0.0);
}

fn inFit(value: f32, bounds: vec2f) -> bool {
  return isFiniteValue(value) && value >= bounds.x && value <= bounds.y;
}

fn isFitSample(predicted: f32, terrain: f32, flags: u32) -> bool {
  // PREPARE_PIXELS only records a DEM logarithm for a hit inside the metric fit bounds.
  return flags == 0u && inFit(predicted, predictedLogBounds()) && isFiniteValue(terrain);
}
`,Ce=J+w,we=`
let base = preparedOffset + 4u * index;
let predicted = prepared[base];
eligibleKeys[eligibleKeysOffset + index] = MISSING;
if (isFitSample(predicted, prepared[base + 1u], u32(prepared[base + 2u]))) {
  eligibleKeys[eligibleKeysOffset + index] = getOrderedKey(fitCoordinate(predicted));
}
`,Te=D(`sortedKeys`),Y=D(`edges`,`f32`),Ee=H+Te+`override PIXEL_COUNT: u32;`,De=`
eligibleCount[eligibleCountOffset] = lowerBoundSortedKeys(0u, PIXEL_COUNT, MISSING);
`,Oe=H+E+O+q,ke=`
let count = eligibleCount[eligibleCountOffset];
if (count == 0u) {
  edges[edgesOffset + index] = getNaN();
  return;
}
let rankProduct = multiplyUint32Wide(index, count - 1u);
var lower = rankProduct.y / BIN_COUNT;
var remainder = rankProduct.y % BIN_COUNT;
if (rankProduct.x != 0u) {
  let rank = divideUint64ByUint32(rankProduct, BIN_COUNT);
  lower = rank.quotient.y;
  remainder = rank.remainder;
}
let left = decodeOrderedKey(sortedKeys[sortedKeysOffset + lower]);
let right = decodeOrderedKey(sortedKeys[sortedKeysOffset + min(lower + 1u, count - 1u)]);
edges[edgesOffset + index] = left + (right - left) * (f32(remainder) / f32(BIN_COUNT));
`,X=`
${J}
${q}
${Y}

fn quantileBin(coordinate: f32) -> u32 {
  // Internal boundaries belong to the bin on the right. Identical cuts create empty bins.
  return upperBoundEdges(1u, BIN_COUNT, coordinate) - 1u;
}
`,Ae=X,je=`
let base = preparedOffset + 4u * index;
let predicted = prepared[base];
let terrain = prepared[base + 1u];
terrainKeys[terrainKeysOffset + index] = MISSING;
if (!isFitSample(predicted, terrain, u32(prepared[base + 2u]))) { return; }
let bounds = terrainLogBounds();
let position = clamp((terrain - bounds.x) / (bounds.y - bounds.x), 0.0, 1.0);
let subbin = min(u32(position * f32(SUBBINS)), SUBBINS - 1u);
terrainKeys[terrainKeysOffset + index] = quantileBin(fitCoordinate(predicted)) * SUBBINS + subbin;
`,Me=`
${J}
${q}
${Te}
${w}
${E}
`,Ne=`
let rawBase = rawKnotsOffset + 2u * index;
rawKnots[rawBase] = getNaN();
rawKnots[rawBase + 1u] = getNaN();
let count = eligibleCount[eligibleCountOffset];
if (count == 0u) { return; }
var begin = 0u;
var end = count;
if (index > 0u) {
  begin = lowerBoundSortedKeys(0u, count, getOrderedKey(edges[edgesOffset + index]));
}
if (index + 1u < BIN_COUNT) {
  end = lowerBoundSortedKeys(begin, count, getOrderedKey(edges[edgesOffset + index + 1u]));
}
let population = end - begin;
let minimum = u32(parameter(${R.minimumBinSamplesLow}u)) |
  (u32(parameter(${R.minimumBinSamplesHigh}u)) << 16u);
if (population < minimum) { return; }
let lower = (population - 1u) / 2u;
let upper = population / 2u;
let left = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + lower]);
let right = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + upper]);
var cumulative = 0u;
var terrainMedian = 0.0;
for (var subbin = 0u; subbin < SUBBINS; subbin++) {
  let next = cumulative + terrainHistogram[terrainHistogramOffset + index * SUBBINS + subbin];
  terrainMedian += f32(subbin) * (f32(cumulative <= lower && lower < next) +
                                  f32(cumulative <= upper && upper < next));
  cumulative = next;
}
let terrainBounds = terrainLogBounds();
rawKnots[rawBase] = left + 0.5 * (right - left);
rawKnots[rawBase + 1u] = terrainBounds.x + (terrainBounds.y - terrainBounds.x) *
  ((0.5 * terrainMedian + 0.5) / f32(SUBBINS));
`,Pe=H+w,Fe=`
let knot = rawKnotsOffset + 2u * index;
let valid = isFiniteValue(rawKnots[knot]);
let destination = scanOutputOffset + 3u * index;
scanOutput[destination] = select(0u, index + 1u, valid);
scanOutput[destination + 1u] = select(MISSING, index, valid);
scanOutput[destination + 2u] = select(0u, getOrderedKey(rawKnots[knot + 1u]), valid);
`,Ie=q+`override DISTANCE: u32;`,Le=`
let source = scanInputOffset + 3u * index;
var previous = scanInput[source];
var next = scanInput[source + 1u];
var maximum = scanInput[source + 2u];
if (index >= DISTANCE) {
  let left = source - 3u * DISTANCE;
  previous = max(previous, scanInput[left]);
  maximum = max(maximum, scanInput[left + 2u]);
}
if (DISTANCE < BIN_COUNT - index) {
  let right = source + 3u * DISTANCE;
  next = min(next, scanInput[right + 1u]);
}
let destination = scanOutputOffset + 3u * index;
scanOutput[destination] = previous;
scanOutput[destination + 1u] = next;
scanOutput[destination + 2u] = maximum;
`,Re=H+E,ze=`
let predicted = rawKnots[rawKnotsOffset + 2u * index];
curve[curveOffset + 2u * index] = predicted;
curve[curveOffset + 2u * index + 1u] = select(
  getNaN(), decodeOrderedKey(scanInput[scanInputOffset + 3u * index + 2u]), isFiniteValue(predicted)
);
`,Be=q,Ve=`
let usable = u32(scanInput[scanInputOffset + 3u * (BIN_COUNT - 1u)] != 0u);
complete[completeOffset] = usable;
approximation[approximationOffset] = usable;
`,He=`
${X}

fn getKnot(bin: u32) -> vec2f {
  let base = curveOffset + 2u * bin;
  return vec2f(curve[base], curve[base + 1u]);
}

fn evaluateLogCurve(predicted: f32) -> f32 {
  if (!isFiniteValue(predicted)) { return getNaN(); }
  let bin = quantileBin(predicted);
  let knot = getKnot(bin);
  var previousWord = scanInput[scanInputOffset + 3u * bin];
  var next = scanInput[scanInputOffset + 3u * bin + 1u];
  if (isFiniteValue(knot.x)) {
    if (predicted == knot.x) { return knot.y; }
    if (predicted >= knot.x) {
      next = MISSING;
      if (bin + 1u < BIN_COUNT) { next = scanInput[scanInputOffset + 3u * (bin + 1u) + 1u]; }
    } else {
      previousWord = 0u;
      if (bin > 0u) { previousWord = scanInput[scanInputOffset + 3u * (bin - 1u)]; }
    }
  }
  if (previousWord == 0u && next == MISSING) { return getNaN(); }
  if (previousWord == 0u) {
    let first = getKnot(next);
    let endRatio = first.y - first.x;
    let metricNear = ${C(Math.log(15))};
    if (first.x > metricNear && endRatio > 0.0) {
      let weight = clamp((predicted - metricNear) / (first.x - metricNear), 0.0, 1.0);
      return predicted + weight * endRatio;
    }
    return predicted + endRatio;
  }
  let left = getKnot(previousWord - 1u);
  if (next == MISSING) { return predicted + (left.y - left.x); }
  let right = getKnot(next);
  return left.y + (right.y - left.y) * clamp((predicted - left.x) / (right.x - left.x), 0.0, 1.0);
}
`,Ue=`
let base = preparedOffset + 4u * index;
let predicted = prepared[base];
let terrain = prepared[base + 1u];
let correctedFromCurve = evaluateLogCurve(predicted);
let residual = terrain - correctedFromCurve;
let cutoff = parameter(${R.maximumCorrectionLogResidual}u);
let seed = isFitSample(predicted, terrain, u32(prepared[base + 2u])) &&
  isFiniteValue(residual) && (cutoff < 0.0 || abs(residual) <= cutoff);
curveByPixel[curveByPixelOffset + index] = correctedFromCurve;
numerator[numeratorOffset + index] = select(0.0, residual, seed);
denominator[denominatorOffset + index] = f32(seed);
`,We=`
override IMAGE_WIDTH: u32;
override LIFT_WIDTH: u32;
override STRIDE: u32;

fn blockOrigin(cell: vec2u) -> vec2u { return cell * STRIDE; }
fn centerPixel(cell: vec2u) -> vec2u { return blockOrigin(cell) + vec2u(STRIDE / 2u); }
fn pixelIndex(pixel: vec2u) -> u32 { return pixel.y * IMAGE_WIDTH + pixel.x; }
`,Ge=`
${W}
${We}
${v}
const OBJECT = ${z.Object}.0;
override LIFT_HEIGHT: u32;
override HAS_NORMALS: bool;

fn cameraDepth(range: f32, ray: ScaledPinholeRay) -> f32 {
  if (!positiveNormal(range)) { return 0.0; }
  let parts = frexp(range);
  let exponent = parts.exp - ray.exponent;
  if (exponent < -126) { return 0.0; }
  return ldexp(parts.fract / length(ray.components), exponent);
}

fn objectRange(pixel: vec2u) -> f32 {
  let base = pixelsOffset + 4u * pixelIndex(pixel);
  return select(0.0, pixels[base], pixels[base + 2u] == OBJECT);
}

fn isFlyingPixel(cell: vec2u, edgeRatio: f32) -> bool {
  if (edgeRatio == 0.0) { return false; }
  var minimumDepth = bitcast<f32>(0x7f7fffffu);
  var maximumDepth = 0.0;
  for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
    for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
      let neighbor = clamp(vec2i(cell) + vec2i(columnOffset, rowOffset),
        vec2i(0), vec2i(i32(LIFT_WIDTH) - 1, i32(LIFT_HEIGHT) - 1));
      let pixel = centerPixel(vec2u(neighbor));
      let base = pixelsOffset + 4u * pixelIndex(pixel);
      if (pixels[base + 3u] != 0.0) {
        let depth = cameraDepth(pixels[base], getCameraRay(pixel));
        if (positiveNormal(depth)) {
          minimumDepth = min(minimumDepth, depth);
          maximumDepth = max(maximumDepth, depth);
        }
      }
    }
  }
  return maximumDepth / minimumDepth > edgeRatio;
}

// Scale the full product before rounding back to a single float32. Separately rounding
// sigmaFraction * stride or depth / focal can lose an otherwise representable axis.
fn getLiftSigma(range: f32, rayExponent: i32, scaledLength: f32, focal: f32, fraction: f32) -> f32 {
  let rayLengthParts = frexp(scaledLength);
  let rangeParts = frexp(range);
  let focalParts = frexp(focal);
  let fractionParts = frexp(fraction);
  let strideParts = frexp(f32(STRIDE));
  let parts = frexp((rangeParts.fract * fractionParts.fract * strideParts.fract) /
                    (focalParts.fract * rayLengthParts.fract));
  let exponent = rangeParts.exp + fractionParts.exp + strideParts.exp -
    focalParts.exp - rayExponent - rayLengthParts.exp + parts.exp;
  if (exponent < -125 || exponent > 128) { return 0.0; }
  return ldexp(parts.fract, exponent);
}

// Rigi's camera-frame tangent basis is rotated first so the wxyz quaternion is already in ENU.
fn quaternionFromBasis(first: vec3f, second: vec3f, third: vec3f) -> vec4f {
  let trace = first.x + second.y + third.z;
  var quaternion: vec4f;
  if (trace > 0.0) {
    let factor = 2.0 * sqrt(1.0 + trace);
    quaternion = vec4f(0.25 * factor, (second.z - third.y) / factor,
      (third.x - first.z) / factor, (first.y - second.x) / factor);
  } else if (first.x > second.y && first.x > third.z) {
    let factor = 2.0 * sqrt(1.0 + first.x - second.y - third.z);
    quaternion = vec4f((second.z - third.y) / factor, 0.25 * factor,
      (second.x + first.y) / factor, (third.x + first.z) / factor);
  } else if (second.y > third.z) {
    let factor = 2.0 * sqrt(1.0 + second.y - first.x - third.z);
    quaternion = vec4f((third.x - first.z) / factor, (second.x + first.y) / factor,
      0.25 * factor, (third.y + second.z) / factor);
  } else {
    let factor = 2.0 * sqrt(1.0 + third.z - first.x - second.y);
    quaternion = vec4f((first.y - second.x) / factor, (third.x + first.z) / factor,
      (third.y + second.z) / factor, 0.25 * factor);
  }
  return normalize(quaternion);
}
`,Ke=`
let positionBase = positionsOffset + 3u * index;
let scaleBase = scalesOffset + 3u * index;
let rotationBase = rotationsOffset + 4u * index;
positions[positionBase] = 0.0;
positions[positionBase + 1u] = 0.0;
positions[positionBase + 2u] = 0.0;
scales[scaleBase] = 0.0;
scales[scaleBase + 1u] = 0.0;
scales[scaleBase + 2u] = 0.0;
rotations[rotationBase] = 1.0;
rotations[rotationBase + 1u] = 0.0;
rotations[rotationBase + 2u] = 0.0;
rotations[rotationBase + 3u] = 0.0;
opacities[opacitiesOffset + index] = 0.0;
lifted[liftedOffset + index] = 0u;

let cell = vec2u(index % LIFT_WIDTH, index / LIFT_WIDTH);
let pixel = centerPixel(cell);
let range = objectRange(pixel);
if (range <= 0.0 || isFlyingPixel(cell, parameter(${R.edgeRatio}u))) { return; }
let ray = getCameraRay(pixel);
let scaledLength = length(ray.components);
let direction = ray.components / scaledLength;
// Recover the metric forward component before it can underflow in the unit direction.
let cameraPosition = vec3f(range * direction.xy, cameraDepth(range, ray));
let position = getParameterVector(${R.eye}u) + toEnu(cameraPosition);
let focalX = parameter(${R.focalX}u);
let focalY = parameter(${R.focalY}u);
let largestFocal = max(focalX, focalY);
let focal = largestFocal - 0.5 * (largestFocal - min(focalX, focalY));
let sigma = getLiftSigma(range, ray.exponent, scaledLength, focal, parameter(${R.sigmaFraction}u));
var scale = vec3f(sigma);
var rotation = vec4f(1.0, 0.0, 0.0, 0.0);
if (HAS_NORMALS) {
  let normalBase = normalsOffset + 3u * pixelIndex(pixel);
  var normal = vec3f(normals[normalBase], normals[normalBase + 1u], normals[normalBase + 2u]);
  let largest = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
  // Below 0.25 in every component the length cannot exceed the 0.5 acceptance threshold.
  if (finiteVector(normal) && largest >= 0.25 &&
      (largest > 0.5 || length(normal / largest) * largest > 0.5)) {
    normal = getSplatUnitVector(normal);
    var cosine = dot(normal, direction);
    if (cosine > 0.0) {
      normal = -normal;
      cosine = -cosine;
    }
    var tangent = direction - cosine * normal;
    if (length(tangent) <= 1e-4) {
      tangent = cross(normal, vec3f(1.0, 0.0, 0.0));
      if (length(tangent) < 1e-3) { tangent = cross(normal, vec3f(0.0, 1.0, 0.0)); }
    }
    tangent = normalize(tangent);
    rotation = quaternionFromBasis(toEnu(tangent), toEnu(cross(normal, tangent)), toEnu(normal));
    let stretch = min(1.0 / max(abs(cosine), 1e-3), parameter(${R.maximumStretch}u));
    scale = vec3f(sigma * stretch, sigma, sigma * parameter(${R.flatFraction}u));
  }
}
if (!finiteVector(position) || !positiveNormal(scale.x) || !positiveNormal(scale.y) ||
    !positiveNormal(scale.z) || !isFiniteValue(rotation.x) || !finiteVector(rotation.yzw)) { return; }

positions[positionBase] = position.x;
positions[positionBase + 1u] = position.y;
positions[positionBase + 2u] = position.z;
scales[scaleBase] = scale.x;
scales[scaleBase + 1u] = scale.y;
scales[scaleBase + 2u] = scale.z;
rotations[rotationBase] = rotation.x;
rotations[rotationBase + 1u] = rotation.y;
rotations[rotationBase + 2u] = rotation.z;
rotations[rotationBase + 3u] = rotation.w;
opacities[opacitiesOffset + index] = parameter(${R.opacity}u);
lifted[liftedOffset + index] = 1u;
`,qe=`
${We}
override TILE_COUNT_AXIS: u32;
const TILE_AXIS = 8u;
`,Je=`
let tilesPerBlock = TILE_COUNT_AXIS * TILE_COUNT_AXIS;
let blockIndex = index / tilesPerBlock;
let tile = index % tilesPerBlock;
let tileOrigin = vec2u(tile % TILE_COUNT_AXIS, tile / TILE_COUNT_AXIS) * TILE_AXIS;
let imageOrigin = blockOrigin(vec2u(blockIndex % LIFT_WIDTH, blockIndex / LIFT_WIDTH));
var sum = vec3u(0u);
for (var row = 0u; row < TILE_AXIS; row++) {
  for (var column = 0u; column < TILE_AXIS; column++) {
    let pixel = tileOrigin + vec2u(column, row);
    if (pixel.x < STRIDE && pixel.y < STRIDE) {
      let packed = imageColors[imageColorsOffset + pixelIndex(imageOrigin + pixel)];
      sum += vec3u(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
    }
  }
}
let destination = colorSumsOffset + 4u * index;
colorSums[destination] = sum.x;
colorSums[destination + 1u] = sum.y;
colorSums[destination + 2u] = sum.z;
colorSums[destination + 3u] = 0u;
`,Ye=`
override SOURCE_AXIS: u32;
override DESTINATION_AXIS: u32;
`,Xe=`
let tilesPerBlock = DESTINATION_AXIS * DESTINATION_AXIS;
let blockIndex = index / tilesPerBlock;
let tile = index % tilesPerBlock;
let sourceOrigin = 2u * vec2u(tile % DESTINATION_AXIS, tile / DESTINATION_AXIS);
var low = vec3u(0u);
var high = vec3u(0u);
for (var row = 0u; row < 2u; row++) {
  for (var column = 0u; column < 2u; column++) {
    let child = sourceOrigin + vec2u(column, row);
    if (child.x < SOURCE_AXIS && child.y < SOURCE_AXIS) {
      let source = childrenOffset + 4u * (blockIndex * SOURCE_AXIS * SOURCE_AXIS + child.y * SOURCE_AXIS + child.x);
      let digits = vec3u(children[source], children[source + 1u], children[source + 2u]);
      let next = low + digits;
      let upper = children[source + 3u];
      high += vec3u(upper & 255u, (upper >> 8u) & 255u, (upper >> 16u) & 255u) +
        select(vec3u(0u), vec3u(1u), next < low);
      low = next;
    }
  }
}
let destination = colorSumsOffset + 4u * index;
colorSums[destination] = low.x;
colorSums[destination + 1u] = low.y;
colorSums[destination + 2u] = low.z;
colorSums[destination + 3u] = high.x | (high.y << 8u) | (high.z << 16u);
`,Ze=`
${ye}
${O}
override HAS_COLORS: bool;
override STRIDE: u32;

fn roundMean(sum: vec2u, count: u32) -> f32 {
  let rounded = addUint64(sum, vec2u(0u, count / 2u));
  if (rounded.x == 0u) { return f32(rounded.y / count) / 255.0; }
  return f32(divideUint64ByUint32(rounded, count).quotient.y) / 255.0;
}
`,Qe=`
let retained = lifted[liftedOffset + index] != 0u;
mask[maskOffset + index] = u32(retained);
semanticIds[semanticIdsOffset + index] = select(MISSING, OBJECT, retained);
let colorBase = colorsOffset + 4u * index;
var color = vec3f(f32(retained));
if (retained && HAS_COLORS) {
  let source = colorSumsOffset + 4u * index;
  let high = colorSums[source + 3u];
  let count = STRIDE * STRIDE;
  color = vec3f(
    roundMean(vec2u(high & 255u, colorSums[source]), count),
    roundMean(vec2u((high >> 8u) & 255u, colorSums[source + 1u]), count),
    roundMean(vec2u((high >> 16u) & 255u, colorSums[source + 2u]), count)
  );
}
colors[colorBase] = color.x;
colors[colorBase + 1u] = color.y;
colors[colorBase + 2u] = color.z;
colors[colorBase + 3u] = f32(retained);
`;function $e(e,t){let{id:n,width:i,pixelCount:o,stride:s,liftWidth:c,liftHeight:l,binCount:u,correctionRadius:d,fullFootprintFits:f,convolutions:p,inputs:m,output:h}=t,{parameters:ee,predictedDepth:g,modelValidity:_,terrainRange:v,terrainValidity:te,skyMask:C,objectMask:w,modelComplete:T,terrainComplete:re,normals:E,colors:D}=m,O=[],k=(t,r)=>{O.push(S(e,{id:`${n}-${t}`,operation:n,workgroupSize:64,...r}))},A=(t,r)=>a(e,`${n}-${t}`,`float32`,r),j=x,M=(e,t)=>x(e,t,`read_write`),N=j(`parameters`,ee),P=a(e,`${n}-frame`,`uint32`,1);k(`validate-frame`,{invocationCount:1,declarations:G,constants:{HAS_MODEL_COMPLETE:Number(T!==void 0),HAS_TERRAIN_COMPLETE:Number(re!==void 0)},bindings:[N,j(`modelComplete`,T??_),j(`terrainComplete`,re??_),M(`frame`,P)],body:ae});let F=v;te&&(F=A(`masked-terrain`,o),k(`mask-terrain`,{invocationCount:o,declarations:H,bindings:[j(`terrainRange`,v),j(`terrainValidity`,te),M(`maskedTerrain`,F)],body:se}));let I=a(e,`${n}-prepared`,`float32x4`,o);k(`prepare-pixels`,{invocationCount:o,declarations:ce,constants:{IMAGE_WIDTH:i,HAS_SKY:Number(C!==void 0),HAS_OBJECTS:Number(w!==void 0)},bindings:[N,j(`frame`,P),j(`predictedDepth`,g),j(`modelValidity`,_),j(`terrainRange`,F),j(`sky`,C??_),j(`objects`,w??_),M(`prepared`,I)],body:le});let L=a(e,`${n}-eligible-keys`,`uint32`,o);k(`predicted-keys`,{invocationCount:o,declarations:Ce,bindings:[N,j(`prepared`,I),M(`eligibleKeys`,L)],body:we});let R=a(e,`${n}-sorted-keys`,`uint32`,o),ie=a(e,`${n}-sorted-payload`,`uint32`,o);O.push(...new ne({id:`${n}-fit-sort`,keys:L,values:L,outputKeys:R,outputValues:ie}).getCommandNodes(e));let z=a(e,`${n}-eligible-count`,`uint32`,1);k(`fit-population`,{invocationCount:1,declarations:Ee,constants:{PIXEL_COUNT:o},bindings:[j(`sortedKeys`,R),M(`eligibleCount`,z)],body:De});let B={BIN_COUNT:u},V=A(`quantile-edges`,u+1);k(`quantile-edges`,{invocationCount:V.length,declarations:Oe,constants:B,bindings:[j(`sortedKeys`,R),j(`eligibleCount`,z),M(`edges`,V)],body:ke});let U=a(e,`${n}-terrain-keys`,`uint32`,o);k(`terrain-histogram-keys`,{invocationCount:o,declarations:Ae,constants:B,bindings:[N,j(`prepared`,I),j(`edges`,V),M(`terrainKeys`,U)],body:je});let W=u*256,oe=a(e,`${n}-terrain-counts`,`uint32`,W);O.push(...new y({id:`${n}-terrain-histogram`,input:U,output:oe,domain:[0,W]}).getCommandNodes(e));let he=a(e,`${n}-raw-knots`,`float32x2`,u);k(`bin-medians`,{invocationCount:u,declarations:Me,constants:B,bindings:[N,j(`sortedKeys`,R),j(`eligibleCount`,z),j(`edges`,V),j(`terrainHistogram`,oe),M(`rawKnots`,he)],body:Ne});let K=a(e,`${n}-knot-state-first`,`uint32x3`,u);if(k(`initialize-knot-state`,{invocationCount:u,declarations:Pe,bindings:[j(`rawKnots`,he),M(`scanOutput`,K)],body:Fe}),u>1){let t=a(e,`${n}-knot-state-second`,`uint32x3`,u);for(let e=1;e<u;e*=2)k(`scan-knots-${e}`,{invocationCount:u,declarations:Ie,constants:{...B,DISTANCE:e},bindings:[j(`scanInput`,K),M(`scanOutput`,t)],body:Le}),[K,t]=[t,K]}k(`monotone-curve`,{invocationCount:u,declarations:Re,bindings:[j(`rawKnots`,he),j(`scanInput`,K),M(`curve`,h.curve)],body:ze}),k(`fit-status`,{invocationCount:1,declarations:Be,constants:B,bindings:[j(`scanInput`,K),M(`complete`,h.status.complete),M(`approximation`,h.status.approximation)],body:Ve});let ge=A(`curve-by-pixel`,o),_e=A(`residuals`,o),ve=A(`support`,o);k(`seed-correction`,{invocationCount:o,declarations:He,constants:B,bindings:[N,j(`prepared`,I),j(`curve`,h.curve),j(`edges`,V),j(`scanInput`,K),M(`curveByPixel`,ge),M(`numerator`,_e),M(`denominator`,ve)],body:Ue});let ye=_e,q=ve,J=ve;if(p){let t=2*d+1,a=A(`gaussian-taps`,t),s=A(`gaussian-weight-sum`,1),c=A(`gaussian-normalized`,t);k(`gaussian-taps`,{invocationCount:t,declarations:ue,constants:{RADIUS:d},bindings:[N,j(`frame`,P),M(`taps`,a)],body:de}),O.push(...new b({id:`${n}-gaussian-weight-sum`,input:a,output:s,operation:`sum`}).getCommandNodes(e)),k(`normalize-gaussian`,{invocationCount:t,bindings:[j(`taps`,a),j(`weightSum`,s),M(`normalizedTaps`,c)],body:fe}),ye=A(`smoothed-residuals`,o),q=A(`smoothed-support`,o);let l=A(`horizontal`,o),u=t=>e.createDataView(c.buffer,{format:`float32`,length:2*t+1,byteOffset:4*(d-t)}),m=u(p.horizontal.radius),h=u(p.vertical.radius);for(let[t,a,s]of[[`residuals`,_e,ye],[`support`,ve,q]]){let c={width:i,height:o/i,boundary:`zero`};O.push(...new r({...c,id:`${n}-${t}-horizontal`,input:a,output:l,kernel:m,kernelWidth:m.length,kernelHeight:1,strategy:p.horizontal.strategy}).getCommandNodes(e),...new r({...c,id:`${n}-${t}-vertical`,input:l,output:s,kernel:h,kernelWidth:1,kernelHeight:h.length,strategy:p.vertical.strategy}).getCommandNodes(e))}if(f){let e=A(`correction-full-support`,o),n=l;for(let[r,a,s]of[[`horizontal`,i,1],[`vertical`,o/i,i]])for(let i=1;i<t;){let c=Math.min(2*i,t);k(`full-support-${r}-${c}`,{invocationCount:o,declarations:pe,constants:{AXIS_LENGTH:a,AXIS_STRIDE:s,SHIFT:c-i},bindings:[N,j(`spans`,J),M(`coverage`,n)],body:me}),J=n,n=n===l?e:l,i=c}}}let Te=a(e,`${n}-pixel-results`,`float32x4`,o);k(`classify`,{invocationCount:o,declarations:be,constants:{HAS_SKY:Number(C!==void 0),CORRECTION_RADIUS:d,IMAGE_WIDTH:i,FULL_FOOTPRINT_FITS:Number(f)},bindings:[N,j(`fullSupport`,J),j(`prepared`,I),j(`curveByPixel`,ge),j(`complete`,h.status.complete),j(`numerator`,ye),j(`denominator`,q),M(`pixels`,Te)],body:xe}),k(`publish-pixels`,{invocationCount:o,declarations:H,bindings:[j(`pixels`,Te),M(`range`,h.range),M(`correction`,h.correction),M(`pixelClasses`,h.pixelClasses),M(`validity`,h.validity)],body:Se});let Y=c*l,X=h.splats,We=a(e,`${n}-lifted`,`uint32`,Y),$e={IMAGE_WIDTH:i,LIFT_WIDTH:c,STRIDE:s};k(`lift-geometry`,{invocationCount:Y,declarations:Ge,constants:{...$e,LIFT_HEIGHT:l,HAS_NORMALS:Number(E!==void 0)},bindings:[N,j(`pixels`,Te),j(`normals`,E??ee),M(`positions`,X.positions),M(`scales`,X.scales),M(`rotations`,X.rotations),M(`opacities`,X.opacities),M(`lifted`,We)],body:Ke});let et=_;if(D){let t=Math.ceil(s/8),r=a(e,`${n}-color-tiles`,`uint32x4`,Y*t**2);for(k(`read-color-tiles`,{invocationCount:r.length,declarations:qe,constants:{...$e,TILE_COUNT_AXIS:t},bindings:[j(`imageColors`,D),M(`colorSums`,r)],body:Je});t>1;){let i=Math.ceil(t/2),o=a(e,`${n}-color-axis-${i}`,`uint32x4`,Y*i**2);k(`merge-color-axis-${i}`,{invocationCount:o.length,declarations:Ye,constants:{SOURCE_AXIS:t,DESTINATION_AXIS:i},bindings:[j(`children`,r),M(`colorSums`,o)],body:Xe}),r=o,t=i}et=r}return k(`lift-attributes`,{invocationCount:Y,declarations:Ze,constants:{STRIDE:s,HAS_COLORS:Number(D!==void 0)},bindings:[j(`lifted`,We),j(`colorSums`,et),M(`mask`,X.mask),M(`semanticIds`,X.semanticIds),M(`colors`,X.colors)],body:Qe}),O}var et=[`complete`,`approximation`],tt=[`positions`,`scales`,`rotations`,`opacities`,`colors`,`semanticIds`,`mask`],nt=[`curve`,`range`,`correction`,`validity`,`pixelClasses`,`splats`,`status`],rt=[`parameters`,`predictedDepth`,`modelValidity`,`terrainRange`,`terrainValidity`,`skyMask`,`objectMask`,`normals`,`colors`,`modelComplete`,`terrainComplete`],it=8,at=256,ot=16777215,st=1073741823,ct=2**30,lt=2**23,ut=1073741823;function Z(e,t,n,r,i){h(n,[r],`${e} ${t}`),f(e,t,n,i)}var dt=class{id;estimatedCommandNodeCount;device;plan;commandNodes=new WeakMap;boundViews;constructor(r){let{id:a=N,device:l,spatialContext:f,width:h,height:_,stride:v=1,binCount:y=32,correctionRadius:b=12,output:ne}=s(r,[`id`,`device`,`spatialContext`,`width`,`height`,`stride`,`binCount`,`correctionRadius`,`output`]),x=s(r,rt),S=f?i(f):{coordinateSpace:`planar`,metric:`native`,units:`meters`};c(`${a} spatialContext`,{...S,units:S.units??`meters`},{coordinateSpaces:[`planar`],units:[`meters`],measure:`distance`}),t(a,S.frame?.axisOrder===void 0||S.frame.axisOrder===`enu`,`spatialContext.frame.axisOrder must be enu when supplied`),t(a,S.frame?.unit?.metersPerUnit===void 0||S.frame.unit.metersPerUnit===1,`spatialContext.frame.unit must be one meter per coordinate unit`),m(a,`width`,h,1,lt,`float32 pixel centers`),m(a,`height`,_,1,lt,`float32 pixel centers`);let C=h*_;p(a,`width * height`,C,ut,`uint32 pixel indexing`),m(a,`stride`,v,1,Math.min(h,_)),m(a,`binCount`,y,1,ot),m(a,`correctionRadius`,b,0,st);let w=2*b+1,T=w<=Math.min(h,_),re=Math.floor(h/v),E=Math.floor(_/v),D=re*E;t(a,ne!=null,`output must be given`);let O=s(ne,nt);t(a,O.splats!=null,`output.splats must be given`),te(a,O.status,et);let k={...O,splats:s(O.splats,tt),status:s(O.status,et)};Z(a,`parameters`,x.parameters,`float32`,34),Z(a,`predictedDepth`,x.predictedDepth,`float32`,C),Z(a,`modelValidity`,x.modelValidity,`uint32`,C),Z(a,`terrainRange`,x.terrainRange,`float32`,C);for(let e of[`terrainValidity`,`skyMask`,`objectMask`,`colors`])x[e]!==void 0&&Z(a,e,x[e],`uint32`,C);x.normals!==void 0&&Z(a,`normals`,x.normals,`float32x3`,C);for(let e of[`modelComplete`,`terrainComplete`])x[e]!==void 0&&Z(a,e,x[e],`uint32`,1);let{curve:A,range:j,correction:M,validity:P,pixelClasses:F,splats:I,status:L}=k;Z(a,`output.curve`,A,`float32x2`,y),Z(a,`output.range`,j,`float32`,C),Z(a,`output.correction`,M,`float32`,C),Z(a,`output.validity`,P,`uint32`,C),Z(a,`output.pixelClasses`,F,`uint32`,C),Z(a,`output.splats.positions`,I.positions,`float32x3`,D),Z(a,`output.splats.scales`,I.scales,`float32x3`,D),Z(a,`output.splats.rotations`,I.rotations,`float32x4`,D),Z(a,`output.splats.opacities`,I.opacities,`float32`,D),Z(a,`output.splats.colors`,I.colors,`float32x4`,D),Z(a,`output.splats.semanticIds`,I.semanticIds,`uint32`,D),Z(a,`output.splats.mask`,I.mask,`uint32`,D);for(let e of et)Z(a,`output.status.${e}`,L[e],`uint32`,1);let R={"output.range":j,"output.correction":M,"output.validity":P,"output.pixelClasses":F},ie={"output.splats.positions":I.positions,"output.splats.scales":I.scales,"output.splats.rotations":I.rotations,"output.splats.opacities":I.opacities},z={"output.splats.colors":I.colors,"output.splats.semanticIds":I.semanticIds,"output.splats.mask":I.mask},B={"output.status.complete":L.complete,"output.status.approximation":L.approximation},V={"output.curve":A,...R,...ie,...z,...B};u(a,V,{separateDispatches:!0});for(let e of[R,ie,z,B])u(a,e);g(a,V,x),t(a,l?.type===`webgpu`,`device must support WebGPU compute`),t(a,l.limits.maxStorageBuffersPerShaderStage>=it,`device.limits.maxStorageBuffersPerShaderStage must be at least ${it}`),this.boundViews={...x,...V};for(let[n,r]of Object.entries(this.boundViews)){if(!r)continue;t(a,(r.buffer.usage&e.STORAGE)!==0,`${n} must have STORAGE buffer usage`),t(a,r.buffer.byteLength<=l.limits.maxBufferSize,`${n} buffer byteLength must be at most device.limits.maxBufferSize (${l.limits.maxBufferSize})`);let i=o(r)*Uint32Array.BYTES_PER_ELEMENT+r.length*r.rowByteLength;d(l,a,n,i,`use a smaller camera image`),p(a,`${n} storage word count`,i/Uint32Array.BYTES_PER_ELEMENT,4294967295,`uint32 storage indexing`)}for(let[e,n]of[[`image scratch`,16*C],[`histogram scratch`,4*y*256],[`Gaussian coefficients`,4*w]])d(l,a,e,n,`reduce camera image size or fit shape`),t(a,n<=l.limits.maxBufferSize,`${e} byteLength must be at most device.limits.maxBufferSize (${l.limits.maxBufferSize})`);let{maxComputeWorkgroupsPerDimension:H}=l.limits;m(a,`device.limits.maxComputeWorkgroupsPerDimension`,H);let U=H**3;p(a,`width, height and correctionRadius dispatch workgroups`,Math.ceil(Math.max(C,y+1,w)/64),U,`device.limits.maxComputeWorkgroupsPerDimension cubed`),t(a,l.limits.maxComputeInvocationsPerWorkgroup>=at&&l.limits.maxComputeWorkgroupSizeX>=at,`device must support at least ${at} compute invocations and workgroup X size for histogram, sort and reduction`),p(a,`width, height, binCount and correctionRadius primitive workgroups`,Math.ceil(Math.max(C,y*256,w)/at),U,`device.limits.maxComputeWorkgroupsPerDimension cubed`);let W=e=>{let r=Math.min(b,(e===`horizontal`?h:_)-1),i=2*r+1,o=n(l,{width:h,height:_,kernelWidth:e===`horizontal`?i:1,kernelHeight:e===`vertical`?i:1,boundary:`zero`,strategy:`auto`});return t(a,o.supported&&o.strategy!==void 0&&o.stats!==void 0,`correctionRadius must fit ${e} GPUConvolution limits: ${o.reason}`),{radius:r,strategy:o.strategy,maximumNodeCount:o.strategy===`direct`?1:o.stats.fftDispatchCount}},G=b>0?{horizontal:W(`horizontal`),vertical:W(`vertical`)}:void 0;if(G){let e=[G.horizontal,G.vertical].filter(e=>e.strategy===`direct`).reduce((e,t)=>e+2*t.radius+1,0);p(a,`correctionRadius direct convolution tap visits`,2*C*e,ct,`reduce correctionRadius or image size`)}this.id=a,this.device=l,this.plan={id:a,width:h,pixelCount:C,stride:v,liftWidth:re,liftHeight:E,binCount:y,correctionRadius:b,fullFootprintFits:T,convolutions:G,inputs:x,output:k};let ae=x.colors?1+Math.ceil(Math.log2(Math.ceil(v/8))):0,oe=G?8+2*(G.horizontal.maximumNodeCount+G.vertical.maximumNodeCount)+(T?2*Math.ceil(Math.log2(w)):0):0;this.estimatedCommandNodeCount=89+Math.ceil(Math.log2(y))+Number(x.terrainValidity!==void 0)+ae+oe,ee(a,this.estimatedCommandNodeCount)}getCommandNodes(e){t(this.id,e.device===this.device,`device must match the target graph device`);let n=this.commandNodes.get(e);if(n)return n;l(e,this.id,this.boundViews);let r=Object.freeze($e(e,this.plan));return this.commandNodes.set(e,r),r}},Q=96,$=54,ft=12,pt=2,mt=Object.keys(z),ht=[18,155],gt={intrinsics:[84,0,Q/2,0,84,$/2,0,0,1],cameraToEnu:[1,0,0,0,0,1,0,-1,0],eye:[0,0,20],minimumTerrainRange:15,maximumTerrainRange:180,correctionSigma:2,maximumCorrectionLogResidual:.14,edgeRatio:0},_t=k({parameters:M,caption:`Synthetic ridge. Corrected range on the left, classified pixels on the right.`,createInputs(){let e=new Float32Array(5184),t=new Float32Array(5184).fill(NaN),n=new Uint32Array(5184),r=new Uint32Array(5184);for(let i=0;i<e.length;i++){let a=i%Q+.5,o=Math.floor(i/Q)+.5,s=a/Q,c=o/$,l=.33-.17*Math.exp(-((s-.63)**2)/.036)+.04*Math.sin(21*s);if(c<l){r[i]=1;continue}let u=24+118*(1-(c-l)/(1-l))**1.35+8*Math.sin(17*s+6*c),d=1+.08*Math.sin(9*s)*Math.cos(12*c),f=.38*Math.exp(-(((s-.72)/.09)**2+((c-.62)/.15)**2))+.29*Math.exp(-(((s-.34)/.08)**2+((c-.74)/.1)**2)),p=(u/(2*d))**(2/3)*(1-f),m=Math.hypot((a-Q/2)/84,(o-$/2)/84,1);e[i]=p/m,t[i]=u,n[i]=1}return{predictedDepth:e,terrainRange:t,modelValidity:n,skyMask:r}},build(e,t){let n=5184,r=Math.floor(Q/pt)*Math.floor($/pt),i=e.upload(`terrain-range`,`float32`,t.terrainRange),a=e.allocate(`settings`,`float32`,34),o=e.allocate(`corrected-range`,`float32`,n),s=e.allocate(`pixel-classes`,`uint32`,n);return e.graph.add(new dt({device:e.device,width:Q,height:$,binCount:ft,correctionRadius:6,stride:pt,predictedDepth:e.upload(`camera-depth`,`float32`,t.predictedDepth).view,modelValidity:e.upload(`model-validity`,`uint32`,t.modelValidity).view,terrainRange:i.view,skyMask:e.upload(`sky-mask`,`uint32`,t.skyMask).view,parameters:a.view,output:{curve:e.allocate(`curve`,`float32x2`,ft).view,range:o.view,correction:e.allocate(`correction`,`float32`,n).view,validity:e.allocate(`range-validity`,`uint32`,n).view,pixelClasses:s.view,splats:{positions:e.allocate(`positions`,`float32x3`,r).view,scales:e.allocate(`scales`,`float32x3`,r).view,rotations:e.allocate(`rotations`,`float32x4`,r).view,opacities:e.allocate(`opacities`,`float32`,r).view,colors:e.allocate(`colors`,`float32x4`,r).view,semanticIds:e.allocate(`semantic-ids`,`uint32`,r).view,mask:e.allocate(`splat-mask`,`uint32`,r).view},status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{terrainRange:i,range:o,pixelClasses:s},update:({nearRadius:e,objectMargin:t})=>a.write(ie({...gt,nearRadius:e,objectMargin:t}))}},interaction:{kind:`swipe`,hint:`compare range and class`,rest:[.5,.5],resolve(e,{outputs:t,world:n,peek:r}){let{index:i}=A({width:Q,height:$},n,e.x,e.y),a=r(t.range)?.[i],o=r(t.pixelClasses)?.[i],s=a!==void 0&&Number.isFinite(a)?`${a.toFixed(1)} m`:`—`;return{curtain:e.x,glyphs:[{shape:`curtain`,x:e.x},{shape:`dot`,at:[e.x,e.y]}],readout:`${o===void 0?`…`:mt[o]} · ${s}`}}},draw:({outputs:e,interaction:t,world:n})=>{let r=t.curtain??n.width/2,i={layer:`raster`,columns:Q,rows:$};return[{...i,values:e.terrainRange,context:!0,range:ht},{...i,values:e.range,range:ht,smoothing:!0,clip:{side:`left`,x:r}},{...i,values:e.pixelClasses,categories:j,clip:{side:`right`,x:r}}]}});export{_t as default};