import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,M as n,N as r,O as i,_ as a,j as o,v as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as l,c as u,d,f,i as p,l as m,r as h}from"./raster-band-utils-CSuUYOxG.js";import{a as g,c as _,o as v,r as y,s as b}from"./camera-range-image-parameters-DB_Ah6LQ.js";import{t as x}from"./gpu-raster-DyQ7IG51.js";import{b as S}from"./spatial-context-DmS4L1rK.js";import{d as C,n as w}from"./construction-snapshot-DoJVhTks.js";import{d as T,m as E,o as D,s as O,t as k,u as A}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as j}from"./raster-grid-metadata-DO6MhI3g.js";import{r as M}from"./terrain-binding-preflight-BtK0W7sy.js";import{a as ee,p as te,r as N,t as ne}from"./wgsl-common-BKrfDSni.js";import{t as re}from"./gpu-reduction-3lRYdrui.js";import{t as P}from"./gpu-sort-DJW-ayr2.js";import{t as F}from"./binary-search-wgsl-KqEjkes6.js";import{n as I}from"./earth-DODowzP2.js";import{t as L}from"./raster-band-CkYV6eRc.js";import{t as R}from"./gpu-raster-grid-Czdi1kaA.js";import{n as z}from"./define-run-CmSjKmXo.js";import{a as B}from"./pointer-overlay-BrluZLp7.js";import{X as V}from"./entry-preview-BpX85BBF.js";var H=`GPUPhotoTerrainDrape`,U=.001,W=2**-126;function ie(t,n){_(t,n);let[r,i,,a,o]=n.affine.map(Math.fround),s=Math.fround(Math.fround(r*o)-Math.fround(i*a));e(t,Number.isFinite(s)&&Math.abs(s)>=W,`grid.affine must have a finite, nonzero float32 horizontal determinant`)}function ae(e,t,n=new Float32Array(11)){let r=H;ie(r,t),m(r,n,11);let{depthBias:i=.05,relativeDepthBias:a=.001,slopeBiasScale:o=0,minimumVisibility:s=.5,gainRegularization:l=.1,minimumGainColor:u=.02,maximumGainColor:d=.95}=e;c(r,`depthBias`,i,0),c(r,`relativeDepthBias`,a,0,1),c(r,`slopeBiasScale`,o,0,1),c(r,`minimumVisibility`,s,W,1),c(r,`gainRegularization`,l,0,1),c(r,`minimumGainColor`,u,W,1),c(r,`maximumGainColor`,d,Math.fround(u),1);let[f,p,,h,g]=t.affine;return n.set([f,p,h,g,i,a,o,s,l,u,d]),n}var G=`
${te}
fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`,K=`
${G}
fn option(slot: u32) -> f32 { return settings[settingsOffset + slot]; }
fn gridColumn() -> vec2f { return vec2f(option(0u), option(2u)); }
fn gridRow() -> vec2f { return vec2f(option(1u), option(3u)); }
fn validAffine() -> bool {
  let column = gridColumn();
  let row = gridRow();
  let determinant = column.x * row.y - column.y * row.x;
  return isFiniteValue(determinant) && abs(determinant) >= MINIMUM_POSITIVE;
}
fn finiteInRange(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}
const MINIMUM_POSITIVE = ${A(W)};
const MINIMUM_REGULARIZATION = ${A(U)};
fn validGainSettings() -> bool {
  return finiteInRange(option(8u), 0.0, 1.0) &&
    finiteInRange(option(9u), MINIMUM_POSITIVE, 1.0) &&
    finiteInRange(option(10u), option(9u), 1.0);
}
`,oe=`
${K}${N}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
fn heightAt(cell: vec2u) -> f32 {
  let row = cell.y * GRID_WIDTH + cell.x;
  if (terrainValidity[terrainValidityOffset + row] == 0u) { return getNaN(); }
  return elevations[elevationsOffset + row];
}
fn heightDerivative(center: f32, before: f32, after: f32) -> f32 {
  if (isFiniteValue(before) && isFiniteValue(after)) { return (after - before) * 0.5; }
  if (isFiniteValue(after)) { return after - center; }
  if (isFiniteValue(before)) { return center - before; }
  return 0.0;
}
fn scaleTangent(tangent: vec3f) -> vec3f {
  let magnitude = max(abs(tangent.x), max(abs(tangent.y), abs(tangent.z)));
  return tangent / magnitude;
}
`,se=`
  let cell = vec2u(index % GRID_WIDTH, index / GRID_WIDTH);
  let center = heightAt(cell);
  let missing = getNaN();
  var left = missing;
  var right = missing;
  var previous = missing;
  var next = missing;
  if (cell.x > 0u) { left = heightAt(cell - vec2u(1u, 0u)); }
  if (cell.x + 1u < GRID_WIDTH) { right = heightAt(cell + vec2u(1u, 0u)); }
  if (cell.y > 0u) { previous = heightAt(cell - vec2u(0u, 1u)); }
  if (cell.y + 1u < GRID_HEIGHT) { next = heightAt(cell + vec2u(0u, 1u)); }
  let columnTangent = vec3f(gridColumn(), heightDerivative(center, left, right));
  let rowTangent = vec3f(gridRow(), heightDerivative(center, previous, next));
  let crossProduct = cross(scaleTangent(columnTangent), scaleTangent(rowTangent));
  var normal = vec3f(0.0);
  if (finiteVector(crossProduct) && abs(crossProduct.z) > 0.0) {
    let scaled = crossProduct / max(max(abs(crossProduct.x), abs(crossProduct.y)), abs(crossProduct.z));
    normal = normalize(scaled) * sign(scaled.z);
  }
  let destination = surfaceOffset + 4u * index;
  surface[destination] = normal.x;
  surface[destination + 1u] = normal.y;
  surface[destination + 2u] = normal.z;
  surface[destination + 3u] = center;
`,ce=`
${K}
override GRID_WIDTH: u32;
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
override RANGE_WIDTH: u32;
override RANGE_HEIGHT: u32;
override RANGE_STRIDE: u32;
override FILTER_VISIBILITY: u32;
const EARTH_RADIUS = ${A(I)};
const MINIMUM_SINE_INCIDENCE = 0.012;
fn camera(slot: u32) -> f32 { return cameraParameters[cameraParametersOffset + slot]; }
fn cameraRow(slot: u32) -> vec3f {
  return vec3f(camera(slot), camera(slot + 1u), camera(slot + 2u));
}
fn eyeInteger() -> vec2f {
  return vec2f(camera(${y.eyeColumnInteger}u), camera(${y.eyeRowInteger}u));
}
fn eyeFraction() -> vec2f {
  return vec2f(camera(${y.eyeColumnFraction}u), camera(${y.eyeRowFraction}u));
}
fn validCamera() -> bool {
  let east = cameraRow(${y.rotation}u);
  let north = cameraRow(${y.rotation+3}u);
  let up = cameraRow(${y.rotation+6}u);
  let curved = camera(${y.curved}u);
  let curvature = camera(${y.curvatureCoefficient}u);
  let integer = eyeInteger();
  let fraction = eyeFraction();
  return finiteVector(east) && finiteVector(north) && finiteVector(up) &&
    abs(dot(east, east) - 1.0) <= 0.0001 && abs(dot(north, north) - 1.0) <= 0.0001 &&
    length(cross(east, north) - up) <= 0.0001 && abs(dot(east, north)) <= 0.0001 &&
    isFiniteValue(integer.x) && isFiniteValue(integer.y) && all(trunc(integer) == integer) &&
    isFiniteValue(fraction.x) && isFiniteValue(fraction.y) &&
    isFiniteValue(camera(${y.eyeUp}u)) &&
    isFiniteValue(camera(${y.eyeUpRemainder}u)) &&
    finiteVector(cameraRow(${y.skew}u)) &&
    finiteInRange(camera(${y.focalX}u), MINIMUM_POSITIVE, 3.402823466e38) &&
    finiteInRange(camera(${y.focalY}u), MINIMUM_POSITIVE, 3.402823466e38) &&
    finiteInRange(camera(${y.maximumDistance}u), MINIMUM_POSITIVE, ${A(g)}) &&
    (curved == 0.0 || curved == 1.0) && finiteInRange(curvature, 0.0, 0.500001 / EARTH_RADIUS) &&
    (curved != 0.0 || curvature == 0.0);
}
fn actualRange(horizontal: vec2f, height: f32, heightDifference: f32) -> f32 {
  if (camera(${y.curved}u) == 0.0) { return length(vec3f(horizontal, heightDifference)); }
  let angle = length(horizontal) / EARTH_RADIUS;
  let halfSine = sin(0.5 * angle);
  let oneMinusCosine = 2.0 * halfSine * halfSine;
  let eyeRadius = EARTH_RADIUS + camera(${y.eyeUp}u) + camera(${y.eyeUpRemainder}u);
  var sineOverAngle = 1.0;
  if (angle > 0.0) { sineOverAngle = sin(angle) / angle; }
  let tangent = horizontal * ((EARTH_RADIUS + height) / EARTH_RADIUS) * sineOverAngle;
  return length(vec3f(tangent, heightDifference * (1.0 - oneMinusCosine) - eyeRadius * oneMinusCosine));
}
fn rangeVote(cell: vec2i, actual: f32, slack: f32) -> f32 {
  let coordinate = vec2u(clamp(cell, vec2i(0), vec2i(i32(RANGE_WIDTH), i32(RANGE_HEIGHT)) - vec2i(1)));
  let seen = ranges[rangesOffset + coordinate.y * RANGE_WIDTH + coordinate.x];
  return select(0.0, 1.0, isFiniteValue(seen) && seen > 0.0 &&
    actual - seen <= option(4u) + option(5u) * seen + slack);
}
fn rangeVisibility(pixel: vec2f, actual: f32, slack: f32) -> f32 {
  let blockCenter = f32(RANGE_STRIDE / 2u) + 0.5;
  let sample = (pixel - vec2f(blockCenter)) / f32(RANGE_STRIDE);
  if (FILTER_VISIBILITY == 0u) {
    return rangeVote(vec2i(floor(sample + vec2f(0.5))), actual, slack);
  }
  let base = vec2i(floor(sample));
  let fraction = fract(sample);
  let top = mix(rangeVote(base, actual, slack), rangeVote(base + vec2i(1, 0), actual, slack), fraction.x);
  let bottom = mix(rangeVote(base + vec2i(0, 1), actual, slack), rangeVote(base + vec2i(1), actual, slack), fraction.x);
  return mix(top, bottom, fraction.y);
}
fn colorAt(cell: vec2i) -> vec4f {
  let coordinate = vec2u(clamp(cell, vec2i(0), vec2i(i32(IMAGE_WIDTH), i32(IMAGE_HEIGHT)) - vec2i(1)));
  let offset = pixelsOffset + 4u * (coordinate.y * IMAGE_WIDTH + coordinate.x);
  let color = vec4f(pixels[offset], pixels[offset + 1u], pixels[offset + 2u], pixels[offset + 3u]);
  if (!(finiteVector(color.rgb) && isFiniteValue(color.a) &&
      all(color >= vec4f(0.0)) && all(color <= vec4f(1.0)))) { return vec4f(0.0); }
  return vec4f(color.rgb * color.a, color.a);
}
fn sampleColor(pixel: vec2f) -> vec4f {
  let sample = pixel - vec2f(0.5);
  let base = vec2i(floor(sample));
  let fraction = fract(sample);
  let top = mix(colorAt(base), colorAt(base + vec2i(1, 0)), fraction.x);
  let bottom = mix(colorAt(base + vec2i(0, 1)), colorAt(base + vec2i(1)), fraction.x);
  let premultiplied = mix(top, bottom, fraction.y);
  if (!(premultiplied.a > 0.0)) { return vec4f(0.0); }
  return vec4f(premultiplied.rgb / premultiplied.a, premultiplied.a);
}
`;function le(e){return`
  let destination = samplesOffset + 8u * index;
  samples[destination + 3u] = 0.0;
  ${e?`if (rangeComplete[rangeCompleteOffset] != 1u) {
    if (index == 0u) { atomicOr(&summary[summaryOffset], 1u); }
    return;
  }`:``}
  if (!validCamera() || !validGainSettings() || !validAffine() ||
      !isFiniteValue(option(4u)) || option(4u) < 0.0 ||
      !finiteInRange(option(5u), 0.0, 1.0) || !finiteInRange(option(6u), 0.0, 1.0) ||
      !finiteInRange(option(7u), MINIMUM_POSITIVE, 1.0)) {
    if (index == 0u) { atomicOr(&summary[summaryOffset], 1u); }
    return;
  }
  let source = surfaceOffset + 4u * index;
  let normal = vec3f(surface[source], surface[source + 1u], surface[source + 2u]);
  let height = surface[source + 3u];
  if (!isFiniteValue(height) || !(normal.z > 0.0)) { return; }
  let cell = vec2f(f32(index % GRID_WIDTH), f32(index / GRID_WIDTH));
  let delta = (cell - eyeInteger()) - eyeFraction();
  let horizontal = gridColumn() * delta.x + gridRow() * delta.y;
  let groundRange = length(horizontal);
  if (!isFiniteValue(groundRange) || groundRange > camera(${y.maximumDistance}u)) { return; }
  let heightDifference = (height - camera(${y.eyeUp}u)) - camera(${y.eyeUpRemainder}u);
  let curvatureDrop = camera(${y.curvatureCoefficient}u) * dot(horizontal, horizontal);
  let apparent = vec3f(horizontal, heightDifference - curvatureDrop);
  // Differentiate the apparent-to-terrain height transform along the ray. The same dot
  // product is its projected-area Jacobian for a unit patch on the DEM tangent plane.
  let terrainRay = vec3f(horizontal, heightDifference + curvatureDrop);
  let projectedArea = -dot(terrainRay, normal);
  let incidence = clamp(projectedArea / length(terrainRay), 0.0, 1.0);
  if (!(incidence > 0.0)) { return; }
  let east = cameraRow(${y.rotation}u);
  let north = cameraRow(${y.rotation+3}u);
  let up = cameraRow(${y.rotation+6}u);
  let cameraPoint = apparent.x * east + apparent.y * north + apparent.z * up;
  let depth = cameraPoint.z;
  if (!(depth > 0.0)) { return; }
  let focal = vec2f(camera(${y.focalX}u), camera(${y.focalY}u));
  let skew = camera(${y.skew}u);
  // Apply the intrinsic scale before perspective division. Normalizing first can round an
  // exact pixel center onto the adjacent bilinear footprint when scale and depth cancel.
  let imageNumerator = vec2f(fma(focal.x, cameraPoint.x, skew * cameraPoint.y), focal.y * cameraPoint.y);
  var imageOffset = imageNumerator / depth;
  if (!isFiniteValue(imageNumerator.x) || !isFiniteValue(imageNumerator.y)) {
    // Extreme finite focal lengths can overflow the numerator even for an in-frame point.
    let normalized = cameraPoint.xy / depth;
    imageOffset = vec2f(fma(focal.x, normalized.x, skew * normalized.y), focal.y * normalized.y);
  }
  let pixel = imageOffset + vec2f(camera(${y.principalX}u), camera(${y.principalY}u));
  if (!(isFiniteValue(pixel.x) && isFiniteValue(pixel.y) && all(pixel >= vec2f(0.0)) &&
      all(pixel < vec2f(f32(RANGE_WIDTH * RANGE_STRIDE), f32(RANGE_HEIGHT * RANGE_STRIDE))))) { return; }
  let range = actualRange(horizontal, height, heightDifference);
  if (!isFiniteValue(range)) { return; }
  let anglePerRangePixel = 2.0 * atan(0.5 * f32(IMAGE_HEIGHT) / focal.y) / f32(RANGE_HEIGHT);
  let slack = 1.5 * option(6u) * range * anglePerRangePixel / max(incidence, MINIMUM_SINE_INCIDENCE);
  let visibility = rangeVisibility(pixel, range, slack);
  if (!(visibility >= option(7u))) { return; }
  let color = sampleColor(pixel);
  let groundSamplingDistance = sqrt(depth / focal.x) * sqrt(depth / focal.y) *
    sqrt(depth / projectedArea);
  if (!(color.a > 0.0 && isFiniteValue(groundSamplingDistance) && groundSamplingDistance > 0.0)) { return; }
  // Compare in log space to avoid overflow or underflow in the quality ratio.
  let quality = log(visibility) + log(color.a) - log(groundSamplingDistance);
  if (!isFiniteValue(quality)) { return; }
  samples[destination] = color.r;
  samples[destination + 1u] = color.g;
  samples[destination + 2u] = color.b;
  samples[destination + 3u] = 1.0;
  samples[destination + 4u] = quality;
  samples[destination + 5u] = acos(incidence);
  samples[destination + 6u] = groundSamplingDistance;
`}var ue=`
  let source = samplesOffset + 8u * index;
  if (samples[source + 3u] == 0.0) { return; }
  let destination = winnerOffset + 4u * index;
  let quality = samples[source + 4u];
  if (photoIndex[photoIndexOffset + index] != 0xffffffffu && quality <= winner[destination + 3u]) { return; }
  winner[destination] = samples[source];
  winner[destination + 1u] = samples[source + 1u];
  winner[destination + 2u] = samples[source + 2u];
  winner[destination + 3u] = quality;
  photoIndex[photoIndexOffset + index] = PHOTO_INDEX;
  viewAngle[viewAngleOffset + index] = samples[source + 5u];
  groundSamplingDistance[groundSamplingDistanceOffset + index] = samples[source + 6u];
`,de=`
  let photo = photoIndex[photoIndexOffset + index];
  let destination = colorOutputOffset + 4u * index;
  var result = vec3f(0.0);
  var valid = 0u;
  if (photo != 0xffffffffu) {
    let source = winnerOffset + 4u * index;
    let balance = whiteBalanceGainOffset + 3u * photo;
    let gain = exposureGain[exposureGainOffset + photo] * vec3f(
      whiteBalanceGain[balance], whiteBalanceGain[balance + 1u], whiteBalanceGain[balance + 2u]);
    result = gain * vec3f(winner[source], winner[source + 1u], winner[source + 2u]);
    valid = 1u;
  }
  colorOutput[destination] = result.r;
  colorOutput[destination + 1u] = result.g;
  colorOutput[destination + 2u] = result.b;
  colorOutput[destination + 3u] = f32(valid);
  validity[validityOffset + index] = valid;
`,fe=`
${K}${ee}
override PAIR_INDEX: u32;
`,pe=`
  let first = firstSamplesOffset + 8u * index;
  let second = secondSamplesOffset + 8u * index;
  var keys = vec3u(0xffffffffu);
  if (firstSamples[first + 3u] == 1.0 && secondSamples[second + 3u] == 1.0) {
    let firstColor = vec3f(firstSamples[first], firstSamples[first + 1u], firstSamples[first + 2u]);
    let secondColor = vec3f(secondSamples[second], secondSamples[second + 1u], secondSamples[second + 2u]);
    let lower = vec3f(option(9u));
    let upper = vec3f(option(10u));
    if (all(firstColor >= lower) && all(firstColor <= upper) &&
        all(secondColor >= lower) && all(secondColor <= upper)) {
      let difference = log(firstColor) - log(secondColor);
      keys = vec3u(getOrderedKey(difference.r), getOrderedKey(difference.g), getOrderedKey(difference.b));
    }
  }
  let row = PAIR_INDEX * INVOCATION_COUNT + index;
  redKeys[redKeysOffset + row] = keys.r;
  greenKeys[greenKeysOffset + row] = keys.g;
  blueKeys[blueKeysOffset + row] = keys.b;
  pairKeys[pairKeysOffset + row] = PAIR_INDEX;
`,me=`
${ne}${F(`sortedKeys`)}
override CELL_COUNT: u32;
override CHANNEL: u32;
`,he=`
  let first = index * CELL_COUNT;
  let end = lowerBoundSortedKeys(first, first + CELL_COUNT, 0xffffffffu);
  let count = end - first;
  var center = 0.0;
  var weight = 0.0;
  if (count >= 24u) {
    let lower = decodeOrderedKey(sortedKeys[sortedKeysOffset + first + (count - 1u) / 2u]);
    let upper = decodeOrderedKey(sortedKeys[sortedKeysOffset + first + count / 2u]);
    center = 0.5 * (lower + upper);
    weight = min(1.0, f32(count) / f32(150u));
  }
  edgeCenters[edgeCentersOffset + 4u * index + CHANNEL] = center;
  if (CHANNEL == 0u) { edgeWeights[edgeWeightsOffset + index] = weight; }
`,q=`
override MATRIX_WIDTH: u32;
fn readMatrix(entry: u32) -> vec3f {
  let base = matrixOffset + 4u * entry;
  return vec3f(matrix[base], matrix[base + 1u], matrix[base + 2u]);
}
`,ge=`
fn writeMatrix(entry: u32, value: vec3f) {
  let base = matrixOffset + 4u * entry;
  matrix[base] = value.r;
  matrix[base + 1u] = value.g;
  matrix[base + 2u] = value.b;
}
`,_e=`
${q}${ge}
override PAIR_INDEX: u32;
override FIRST_FIT_ROW: u32;
override SECOND_FIT_ROW: u32;
override REWEIGHT: u32;
const HUBER_KNEE = 0.1;
fn readSolution(entry: u32) -> vec3f {
  let base = solutionOffset + 4u * entry;
  return vec3f(solution[base], solution[base + 1u], solution[base + 2u]);
}
`,ve=`
  let baseWeight = edgeWeights[edgeWeightsOffset + PAIR_INDEX];
  if (!(baseWeight > 0.0)) { return; }
  let edge = edgeCentersOffset + 4u * PAIR_INDEX;
  let center = vec3f(edgeCenters[edge], edgeCenters[edge + 1u], edgeCenters[edge + 2u]);
  var weight = vec3f(baseWeight);
  if (REWEIGHT != 0u) {
    let residual = abs(readSolution(FIRST_FIT_ROW) - readSolution(SECOND_FIT_ROW) + center);
    weight *= vec3f(HUBER_KNEE) / max(vec3f(HUBER_KNEE), residual);
  }
  let left = FIRST_FIT_ROW * MATRIX_WIDTH;
  let right = SECOND_FIT_ROW * MATRIX_WIDTH;
  let response = MATRIX_WIDTH - 1u;
  writeMatrix(left + FIRST_FIT_ROW, readMatrix(left + FIRST_FIT_ROW) + weight);
  writeMatrix(right + SECOND_FIT_ROW, readMatrix(right + SECOND_FIT_ROW) + weight);
  writeMatrix(left + SECOND_FIT_ROW, -weight);
  writeMatrix(right + FIRST_FIT_ROW, -weight);
  writeMatrix(left + response, readMatrix(left + response) - weight * center);
  writeMatrix(right + response, readMatrix(right + response) + weight * center);
`,ye=`
  let row = index / MATRIX_WIDTH;
  let column = index % MATRIX_WIDTH;
  let pivotBase = PIVOT * MATRIX_WIDTH;
  let diagonal = readMatrix(pivotBase + PIVOT);
  let destination = nextMatrixOffset + 4u * index;
  if (!(all(diagonal > vec3f(0.0))) || !finiteVector(diagonal)) {
    if (index == 0u) { atomicOr(&summary[summaryOffset], 2u); }
    return;
  }
  let pivotEntry = readMatrix(pivotBase + column) / diagonal;
  var result = pivotEntry;
  if (row != PIVOT) {
    let rowEntry = readMatrix(row * MATRIX_WIDTH + PIVOT);
    result = fma(-rowEntry, pivotEntry, readMatrix(index));
  }
  if (column == PIVOT) { result = vec3f(select(0.0, 1.0, row == PIVOT)); }
  nextMatrix[destination] = result.r;
  nextMatrix[destination + 1u] = result.g;
  nextMatrix[destination + 2u] = result.b;
`,be=`
  if ((summary[summaryOffset] & 2u) != 0u || !(weightSum[weightSumOffset] > 0.0)) { return; }
  let base = solutionOffset + 4u * FIT_ROW;
  let result = vec3f(solution[base], solution[base + 1u], solution[base + 2u]);
  // Clamp each combined correction as in Rigi, before splitting brightness and chromaticity.
  let corrections = clamp(result, vec3f(-0.69314718056), vec3f(0.69314718056));
  let exposure = (corrections.r + corrections.g + corrections.b) / 3.0;
  exposureGain[exposureGainOffset + OUTPUT_PHOTO] = exp(exposure);
  let chromaticity = exp(corrections - vec3f(exposure));
  let destination = whiteBalanceGainOffset + 3u * OUTPUT_PHOTO;
  whiteBalanceGain[destination] = chromaticity.r;
  whiteBalanceGain[destination + 1u] = chromaticity.g;
  whiteBalanceGain[destination + 2u] = chromaticity.b;
`,xe=[`red`,`green`,`blue`];function Se(e,t,n,r,i,a,o){let{id:s,pairs:c,cellCount:l,parameters:u,overlapRows:d,pairKeyBits:f}=t,p=xe.map(t=>C(e,`${s}-${t}-ratio-keys`,`uint32`,d)),m=C(e,`${s}-pair-keys`,`uint32`,d),h=C(e,`${s}-ratio-sorted`,`uint32`,d),g=C(e,`${s}-ratio-sorted-pairs`,`uint32`,d),_=C(e,`${s}-grouped-pairs`,`uint32`,d),v=C(e,`${s}-grouped-ratios`,`uint32`,d),y=c.map(([e,t],r)=>o({id:`${s}-overlap-${e}-${t}-differences`,variant:`overlap-log-differences`,invocationCount:l,bindings:[T(`settings`,u),T(`firstSamples`,n[e]),T(`secondSamples`,n[t]),...xe.map((e,t)=>T(`${e}Keys`,p[t],`read_write`)),T(`pairKeys`,m,`read_write`)],declarations:fe,constants:{PAIR_INDEX:r},body:pe}));for(let[t,n]of xe.entries())y.push(...new P({id:`${s}-${n}-sort-ratios`,algorithm:`radix`,keys:p[t],values:m,outputKeys:h,outputValues:g}).getCommandNodes(e),...new P({id:`${s}-${n}-group-pairs`,algorithm:`radix`,keyBits:f,keys:g,values:h,outputKeys:_,outputValues:v}).getCommandNodes(e),o({id:`${s}-${n}-medians`,variant:`overlap-medians`,invocationCount:c.length,bindings:[T(`sortedKeys`,v),T(`edgeCenters`,r,`read_write`),T(`edgeWeights`,i,`read_write`)],declarations:me,constants:{CELL_COUNT:l,CHANNEL:t},body:he}));return y.push(...new re({id:`${s}-overlap-weight-sum`,input:i,output:a,operation:`sum`}).getCommandNodes(e)),y}function Ce(e,t,n,r,i){let{id:a,pairs:o,photos:s,fitPhotos:c,matrixLength:l,parameters:u,output:d}=t,f=s.length,p=T(`exposureGain`,d.exposureGain,`read_write`),m=T(`whiteBalanceGain`,d.whiteBalanceGain,`read_write`),h=[i({id:`${a}-unit-gains`,variant:`unit-gains`,invocationCount:f,bindings:[p,m],body:`
      exposureGain[exposureGainOffset + index] = 1.0;
      let destination = whiteBalanceGainOffset + 3u * index;
      whiteBalanceGain[destination] = 1.0;
      whiteBalanceGain[destination + 1u] = 1.0;
      whiteBalanceGain[destination + 2u] = 1.0;`})];if(o.length===0)return h;let g=new Map(c.map((e,t)=>[e,t])),_=c.length,v={MATRIX_WIDTH:_+1},y=C(e,`${a}-edge-centers`,`float32x4`,o.length),b=C(e,`${a}-edge-weights`,`float32`,o.length),x=C(e,`${a}-edge-weight-sum`,`float32`,1);h.push(...Se(e,t,n,y,b,x,i));let S=C(e,`${a}-first-matrix`,`float32x4`,l),w=C(e,`${a}-second-matrix`,`float32x4`,l),E=C(e,`${a}-log-gain-solution`,`float32x4`,_),O=T(`weightSum`,x),k=T(`summary`,r),A=T(`summary`,r,`atomic`),j=D(e,{id:`${a}-gain-dispatch`,operation:H,shapes:[l,1,_].map(e=>[e,64])}),M=(e,t)=>{let{condition:n,extraResources:r}=j.getGate(e);return{condition:{...n,id:`${t}-gate`},extraResources:r}};for(let e=0;e<5;e++){let t=`${a}-gain-round-${e}`,n=`${t}-initialize`;h.push(i({id:`${t}-gate`,variant:`gain-round-gate`,invocationCount:1,bindings:[k,O,j.binding],body:`
          if ((summary[summaryOffset] & 2u) == 0u && weightSum[weightSumOffset] > 0.0) {
            ${j.armWGSL}
          } else {
            ${j.disarmWGSL}
          }`}),i({id:n,variant:`initialize-overlaps`,invocationCount:l,...M(0,n),bindings:[T(`settings`,u),O,T(`matrix`,S,`read_write`)],declarations:`${K}${q}${ge}
          override TOTAL_PHOTOS: u32;`,constants:{...v,TOTAL_PHOTOS:f},body:`
          let row = index / MATRIX_WIDTH;
          let column = index % MATRIX_WIDTH;
          let meanDegree = 2.0 * weightSum[weightSumOffset] / f32(TOTAL_PHOTOS);
          let penalty = max(MINIMUM_REGULARIZATION, option(8u) * meanDegree);
          writeMatrix(index, vec3f(select(0.0, penalty, row == column)));`}));for(let[n,[r,a]]of o.entries()){let o=`${t}-overlap-${r}-${a}`;h.push(i({id:o,variant:`insert-overlap`,invocationCount:1,...M(1,o),bindings:[T(`matrix`,S,`read_write`),T(`edgeCenters`,y),T(`edgeWeights`,b),T(`solution`,E)],declarations:_e,constants:{...v,PAIR_INDEX:n,FIRST_FIT_ROW:g.get(r),SECOND_FIT_ROW:g.get(a),REWEIGHT:Number(e>0)},body:ve}))}let r=S,s=w;for(let e=0;e<_;e++){let n=`${t}-eliminate-${e}`;h.push(i({id:n,variant:`eliminate-overlap-pivot`,invocationCount:l,...M(0,n),bindings:[T(`matrix`,r),T(`nextMatrix`,s,`read_write`),A],declarations:`${G}${q}override PIVOT: u32;`,constants:{...v,PIVOT:e},body:ye})),[r,s]=[s,r]}let c=`${t}-solution`;h.push(i({id:c,variant:`store-overlap-solution`,invocationCount:_,...M(2,c),bindings:[T(`matrix`,r),T(`solution`,E,`read_write`),A],declarations:`${G}${q}`,constants:v,body:`
        let value = readMatrix(index * MATRIX_WIDTH + MATRIX_WIDTH - 1u);
        if (!finiteVector(value)) {
          atomicOr(&summary[summaryOffset], 2u);
          return;
        }
        let base = solutionOffset + 4u * index;
        solution[base] = value.r;
        solution[base + 1u] = value.g;
        solution[base + 2u] = value.b;`}))}for(let[e,t]of c.entries())h.push(i({id:`${a}-scatter-gain-${t}`,variant:`scatter-gain`,invocationCount:1,bindings:[T(`solution`,E),p,m,k,O],declarations:`override FIT_ROW: u32; override OUTPUT_PHOTO: u32;`,constants:{FIT_ROW:e,OUTPUT_PHOTO:t},body:be}));return h}function we(e,t){let{id:n,grid:r,elevation:i,photos:a,pairs:o,filterVisibility:s,parameters:c,output:l,cellCount:u}=t,d=H,f=t=>O(e,{...t,operation:d,workgroupSize:64}),m=p(e,n,i,r,!0),h=C(e,`${n}-surface`,`float32x4`,u),g=C(e,`${n}-summary`,`uint32`,1),_=C(e,`${n}-winner`,`float32x4`,u),v=new Set(o.flat()),y=v.size<a.length?C(e,`${n}-samples-reusable`,`float32x4`,2*u):void 0,b=T(`settings`,c),x={photoIndex:l.photoIndex,viewAngle:l.viewAngle,groundSamplingDistance:l.groundSamplingDistance},S=Object.entries(x).map(([e,t])=>T(e,t,`read_write`)),w=[...m.nodes,k(e,{id:`${n}-reset-summary`,operation:d,view:g,type:`u32`,value:`0u`}),f({id:`${n}-reset-selection`,variant:`reset-selection`,invocationCount:u,bindings:S,declarations:N,body:`
        photoIndex[photoIndexOffset + index] = 0xffffffffu;
        let missing = getNaN();
        viewAngle[viewAngleOffset + index] = missing;
        groundSamplingDistance[groundSamplingDistanceOffset + index] = missing;`}),f({id:`${n}-surface`,variant:`surface-normal`,invocationCount:u,bindings:[b,T(`elevations`,m.band.storage.values),T(`terrainValidity`,m.band.validity),T(`surface`,h,`read_write`)],declarations:oe,constants:{GRID_WIDTH:r.width,GRID_HEIGHT:r.height},body:se})],E=a.map((t,i)=>{let a=y&&!v.has(i)?y:C(e,`${n}-samples-${i}`,`float32x4`,2*u),o=`${n}-photo-${i}`,c=t.rangeComplete?[T(`rangeComplete`,t.rangeComplete)]:[];return w.push(f({id:`${o}-project`,variant:`project-and-test-visibility`,invocationCount:u,bindings:[b,T(`cameraParameters`,t.cameraParameters),T(`pixels`,t.pixels),T(`ranges`,t.range),T(`surface`,h),...c,T(`samples`,a,`read_write`),T(`summary`,g,`atomic`)],declarations:ce,constants:{GRID_WIDTH:r.width,IMAGE_WIDTH:t.imageWidth,IMAGE_HEIGHT:t.imageHeight,RANGE_WIDTH:t.rangeWidth,RANGE_HEIGHT:t.rangeHeight,RANGE_STRIDE:t.rangeStride,FILTER_VISIBILITY:Number(s)},body:le(!!t.rangeComplete)}),f({id:`${o}-pick`,variant:`pick-photo`,invocationCount:u,bindings:[T(`samples`,a),T(`winner`,_,`read_write`),...S],declarations:`override PHOTO_INDEX: u32;`,constants:{PHOTO_INDEX:i},body:ue})),a});return[...w,...Ce(e,t,E,g,f),f({id:`${n}-publish-color`,variant:`publish-color`,invocationCount:u,bindings:[T(`winner`,_),T(`photoIndex`,l.photoIndex),T(`exposureGain`,l.exposureGain),T(`whiteBalanceGain`,l.whiteBalanceGain),T(`colorOutput`,l.color,`read_write`),T(`validity`,l.validity,`read_write`)],body:de}),f({id:`${n}-publish-status`,variant:`publish-status`,invocationCount:1,bindings:[T(`summary`,g),T(`complete`,l.status.complete,`read_write`),T(`approximation`,l.status.approximation,`read_write`)],body:`
        complete[completeOffset] = u32(summary[summaryOffset] == 0u);
        approximation[approximationOffset] = 1u;`})]}var J=256,Te=4294967295,Ee=8,De=7,Oe=2**31,ke=16,Ae=3*J*Uint32Array.BYTES_PER_ELEMENT,je=2*Ee**2*Uint32Array.BYTES_PER_ELEMENT;function Me(e){let t=1;for(let n=Math.ceil(e/J);n>1;n=Math.ceil(n/J))t++;return t}var Ne=[`complete`,`approximation`],Pe=[`color`,`photoIndex`,`viewAngle`,`groundSamplingDistance`,`validity`,`exposureGain`,`whiteBalanceGain`,`status`],Fe=[`imageWidth`,`imageHeight`,`rangeStride`,`pixels`,`range`,`cameraParameters`,`rangeComplete`],Ie={coordinateSpace:`planar`,metric:`native`,units:`meters`};function Le(e,t){let{id:n,elevation:r,photos:i,parameters:a,output:o,cellCount:s,matrixLength:c,pairs:l,overlapRows:u}=t;M(e,n,{elevation:r,photos:i,parameters:a,output:o},{"canonical elevation":4*s,"terrain surface":16*s,"projected samples":32*s,"winner RGB and quality":16*s,"overlap sort plane":4*u,"overlap sort histogram":u?64*Math.ceil(u/J):0,"overlap edge summaries":16*l.length,"augmented overlap matrix":16*c,"gain iteration gate":l.length?36:0,"status summary":4})}function Y(e,t,n,i,a){o(n,[i],`${e} ${t}`,e),r(e,t,n,a)}function Re(t,n,r){if(n===`all`){let e=[];for(let t=0;t<r;t++)for(let n=t+1;n<r;n++)e.push([t,n]);return e}let i=new Set;return Array.from(n,(n,o)=>{let s=`overlapPairs[${o}]`;e(t,Array.isArray(n)&&n.length===2,`${s} must contain two photo indices`);let[c,l]=n;a(t,`${s}[0]`,c,0,r-1),a(t,`${s}[1]`,l,c+1,r-1);let u=`${c}:${l}`;return e(t,!i.has(u),`${s} must be a unique photo pair`),i.add(u),[c,l]})}var ze=class{id;estimatedCommandNodeCount;graph;props;constructor(r,o){let p=w(o,[`id`,`grid`,`spatialContext`,`cellSizeMode`,`elevation`,`photos`,`overlapPairs`,`visibility`,`parameters`,`output`]),m=p.id??`GPUPhotoTerrainDrape`;e(m,p.grid&&Array.isArray(p.grid.affine),`grid must contain a raster affine`);let g=j(p.grid);ie(m,g);let _=g.width*g.height;i(m,`grid projected sample word count`,8*_,Te);let y=S(`${m} spatialContext`,p.spatialContext??Ie);e(m,y.coordinateSpace===`planar`&&y.metric===`native`&&(y.units===void 0||y.units===`meters`),`spatialContext must be planar with the native metric in local ENU meters`),e(m,p.cellSizeMode===void 0||p.cellSizeMode===`uniform`,`cellSizeMode must be uniform for a local ENU grid`);let b=p.visibility===`percentage-closer`;e(m,p.visibility===void 0||p.visibility===`nearest`||b,`visibility must be nearest or percentage-closer`),e(m,Array.isArray(p.photos)&&p.photos.length>0,`photos must contain at least one photo`);let C=p.photos.length;e(m,p.overlapPairs===`all`||Array.isArray(p.overlapPairs),`overlapPairs must be all or an array of candidate photo pairs`);let T=p.overlapPairs===`all`?C*(C-1)/2:p.overlapPairs.length,D=De+2*C;s(m,D+T*6);let O=Re(m,p.overlapPairs,C),k=[...new Set(O.flat())].sort((e,t)=>e-t),A=k.length,M=T*_;i(m,`overlap sort rows`,M,Oe);let ee=Math.max(1,Math.ceil(Math.log2(Math.max(1,T)))),te=ke*Math.ceil(M/J),N=2+2*Me(te),ne=(8+Math.ceil(ee/4))*N,re=Me(T)+1,P=D+(T?T+3*(ne+1)+re+A+5*(3+T+A):0);s(m,P);let F=Array.from(p.photos,(t,n)=>{let r=`photos[${n}]`;e(m,t&&typeof t==`object`,`${r} must be a photo descriptor`);let a=w(t,Fe),{imageWidth:o,imageHeight:s,cameraParameters:c,pixels:l,range:u,rangeComplete:d}=a,f=a.rangeStride??1,{width:p,height:h,pixelCount:g}=v(`${m} ${r}`,o,s,f);return i(m,`${r}.pixels word count`,4*o*s,Te),Y(m,`${r}.pixels`,l,`float32x4`,o*s),Y(m,`${r}.range`,u,`float32`,g),Y(m,`${r}.cameraParameters`,c,`float32`,28),d!==void 0&&Y(m,`${r}.rangeComplete`,d,`uint32`,1),{...a,rangeStride:f,rangeWidth:p,rangeHeight:h}});e(m,p.elevation&&typeof p.elevation==`object`&&!!p.elevation.storage,`elevation must be a raster band with storage`);let I=u(p.elevation);I.scale!==void 0&&c(m,`elevation.scale`,I.scale),I.offset!==void 0&&c(m,`elevation.offset`,I.offset),I.storage.kind===`texture`?l(`${m} elevation`,I,g):new x({id:`${m} elevation`,metadata:g,bands:[I]}),d(m,r,I,[]);let L=p.parameters;Y(m,`parameters`,L,`float32`,11),e(m,p.output&&typeof p.output==`object`,`output must contain caller-owned cell, gain and status views`);let R=w(p.output,Pe);e(m,R.status&&typeof R.status==`object`,`output.status must contain the complete and approximation scalar views`),n(m,R.status,Ne,e=>`output.status.${String(e)} is unsupported; use complete or approximation`);let z=w(R.status,Ne),B={...R,status:z};Y(m,`output.color`,B.color,`float32x4`,_),Y(m,`output.photoIndex`,B.photoIndex,`uint32`,_),Y(m,`output.viewAngle`,B.viewAngle,`float32`,_),Y(m,`output.groundSamplingDistance`,B.groundSamplingDistance,`float32`,_),Y(m,`output.validity`,B.validity,`uint32`,_),Y(m,`output.exposureGain`,B.exposureGain,`float32`,C),Y(m,`output.whiteBalanceGain`,B.whiteBalanceGain,`float32x3`,C);for(let e of Ne)Y(m,`output.status.${e}`,z[e],`uint32`,1);let V=[B.color,B.photoIndex,B.viewAngle,B.groundSamplingDistance,B.validity,B.exposureGain,B.whiteBalanceGain,...Object.values(z)],H=[L,...F.flatMap(e=>[e.pixels,e.range,e.cameraParameters,e.rangeComplete])];t(m,r,[...H,...V]),f(m,V,[...H,...h(I)]);let U=r.device.limits,W=F.some(e=>e.rangeComplete)?8:7;a(m,`device.limits.maxStorageBuffersPerShaderStage`,U.maxStorageBuffersPerShaderStage,W);let ae=T?J:64;for(let e of[`maxComputeInvocationsPerWorkgroup`,`maxComputeWorkgroupSizeX`])a(m,`device.limits.${e}`,U[e],ae);a(m,`device.limits.maxComputeWorkgroupSizeY`,U.maxComputeWorkgroupSizeY,Ee);for(let e of[`width`,`height`])i(m,`grid.${e} canonicalization workgroups`,Math.ceil(g[e]/Ee),U.maxComputeWorkgroupsPerDimension);let G=A*(A+1);i(m,`overlap matrix word count`,4*G,Te);for(let[e,t,n]of[[`grid cells`,_,64],[`photos`,C,64],[`overlap matrix words`,G,64],[`overlap reduction rows`,T,J],[`overlap sort rows`,M,J],[`overlap sort histogram rows`,te,J]])if(t){let i=`${m} ${e}`;E(r,{id:i,operation:i,invocationCount:t,workgroupSize:n,bindings:[]})}let K=Math.max(I.storage.kind===`buffer`?je:0,T?Ae:0);a(m,`device.limits.maxComputeWorkgroupStorageSize`,U.maxComputeWorkgroupStorageSize,K);let oe={id:m,grid:g,elevation:I,photos:F,pairs:O,filterVisibility:b,parameters:L,output:B,cellCount:_,matrixLength:G,fitPhotos:k,overlapRows:M,pairKeyBits:ee};Le(r,oe),this.id=m,this.graph=r,this.estimatedCommandNodeCount=P,this.props=oe}getCommandNodes(t){return e(this.id,t===this.graph,`graph must match the graph supplied at construction`),Le(t,this.props),we(t,this.props)}},X=60,Z=48,Q=2,$=35,Be=.025,Ve=.04;function He(e,t){return Be*e+Ve*t}function Ue(e,t){let n=Math.abs(e-31-7*Math.sin(t*.16));if(n<2.6)return[.035,.22,.29];if(n<3.4)return[.42,.33,.16];let r=Math.sin(e*.32+t*.12)*Math.cos(t*.35),i=.02*Math.sin(e*3-t*.7);return r>.05?[.35+i,.32+i,.1]:[.11,.25+i,.14]}function We(e,t,n){let r={eye:[e,18,26+He(e,18)],cameraToEnu:[1,0,0,0,-1,0,0,0,-1],intrinsics:[$,0,X/2,0,$,Z/2,0,0,1],earthCurvature:!1},i=new Float32Array(11520),a=X/Q,o=new Float32Array(Z/Q*a),s=Math.floor(Q/2);for(let r=0;r<Z;r++)for(let c=0;c<X;c++){let l=(c+.5-X/2)/$,u=(Z/2-r-.5)/$,d=26/(1+Be*l+Ve*u),f=e+l*d,p=18+u*d,[m,h,g]=Ue(f,p);if(i.set([m*t[0],h*t[1],g*t[2],1],4*(r*X+c)),r%Q===s&&c%Q===s){let e=((f-17)/8)**2+((p-22)/6)**2,t=n?2.2*Math.max(0,1-e):0,i=Math.floor(r/Q),s=Math.floor(c/Q);o[i*a+s]=d*Math.hypot(l,u,1)-t}}return{camera:r,pixels:i,range:o}}var Ge=z({parameters:V,createInputs(){return{grid:R({width:64,height:36,cellSize:1,origin:[0,36]}),elevation:Float32Array.from({length:2304},(e,t)=>He(t%64+.5,36-Math.floor(t/64)-.5)),photos:[We(20,[1.42,1.02,.72],!0),We(44,[.69,.86,1.35],!1)]}},build(e,{grid:t,elevation:n,photos:r}){let i=e.upload(`terrain`,`float32`,n),a=e.allocate(`color`,`float32x4`,n.length),o=e.allocate(`settings`,`float32`,11);return e.graph.add(new ze(e.graph,{grid:t,elevation:L(i.view,t),photos:r.map(({camera:n,pixels:r,range:i},a)=>({imageWidth:X,imageHeight:Z,rangeStride:Q,cameraParameters:e.upload(`camera-${a}`,`float32`,b(n,t)).view,pixels:e.upload(`pixels-${a}`,`float32x4`,r).view,range:e.upload(`range-${a}`,`float32`,i).view})),overlapPairs:[[0,1]],visibility:`percentage-closer`,parameters:o.view,output:{color:a.view,photoIndex:e.allocate(`photo-index`,`uint32`,n.length).view,viewAngle:e.allocate(`view-angle`,`float32`,n.length).view,groundSamplingDistance:e.allocate(`pixel-size`,`float32`,n.length).view,validity:e.allocate(`validity`,`uint32`,n.length).view,exposureGain:e.allocate(`exposure`,`float32`,r.length).view,whiteBalanceGain:e.allocate(`white-balance`,`float32x3`,r.length).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{terrain:i,color:a},update({depthBias:e,minimumVisibility:n,gainRegularization:r}){o.write(ae({depthBias:e,minimumVisibility:n,gainRegularization:r},t))}}},interaction:B(V,{kind:`pad`,hint:`tune photo drape`,x:`depthBias`,y:`gainRegularization`,decorate:({depthBias:e,gainRegularization:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Depth bias ${e.toFixed(2)} m · gain penalty ${t.toFixed(2)}`})}),draw:({inputs:{grid:e},outputs:t})=>[{layer:`raster`,values:t.terrain,columns:e.width,rows:e.height,context:!0,range:[0,3]},{layer:`image`,colors:t.color,columns:e.width,rows:e.height,smoothing:!0}]});export{Ge as default};