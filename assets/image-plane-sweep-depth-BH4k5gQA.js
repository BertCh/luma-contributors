import{C as e,D as t,N as n,O as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as l}from"./analysis-validation-error-CvcPbFHS.js";import{rt as u}from"./dist-DkmyNt-b.js";import{g as d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{b as g,d as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as y,r as b}from"./wgsl-common-BKrfDSni.js";import{n as x}from"./define-run-CmSjKmXo.js";import{a as S}from"./pointer-overlay-BrluZLp7.js";import{ys as C}from"./entry-preview-BpX85BBF.js";var w=`image-plane-sweep-depth`,T=2097152,E=2048,D=4294967295,O=2**-20,k=2**24,A=2**-126;function j(e){let{minimumDepth:t,maximumDepth:n,maximumPhotometricError:r=.15}=e;return c(w,`minimumDepth`,t,A),c(w,`maximumDepth`,n,A),l(w,Math.fround(n)>Math.fround(t),`maximumDepth must be greater than minimumDepth in float32`),c(w,`maximumPhotometricError`,r,0,1),new Float32Array([t,n,r])}var M=`${y}
fn isFiniteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}`,N=2**-23,P=`
override PLANE_COUNT: u32;`,F=`${P}
fn getPlaneDepth(planeIndex: u32) -> f32 {
  return sweepGeometry[sweepGeometryOffset + planeIndex];
}`,I=`struct CameraPose {
  rotation: mat3x3f,
  translation: vec3f,
}

fn readPose(viewIndex: u32) -> CameraPose {
  let base = extrinsicsOffset + viewIndex * 12u;
  // Buffers store rows. WGSL matrix constructors take columns.
  let rotation = mat3x3f(
    vec3f(extrinsics[base], extrinsics[base + 4u], extrinsics[base + 8u]),
    vec3f(extrinsics[base + 1u], extrinsics[base + 5u], extrinsics[base + 9u]),
    vec3f(extrinsics[base + 2u], extrinsics[base + 6u], extrinsics[base + 10u])
  );
  return CameraPose(rotation,
    vec3f(extrinsics[base + 3u], extrinsics[base + 7u], extrinsics[base + 11u]));
}

fn readCalibration(viewIndex: u32) -> mat3x3f {
  let base = intrinsicsOffset + viewIndex * 9u;
  return mat3x3f(
    vec3f(intrinsics[base], intrinsics[base + 3u], intrinsics[base + 6u]),
    vec3f(intrinsics[base + 1u], intrinsics[base + 4u], intrinsics[base + 7u]),
    vec3f(intrinsics[base + 2u], intrinsics[base + 5u], intrinsics[base + 8u])
  );
}`,L=`fn invertPoseRotation(rotation: mat3x3f) -> mat3x3f {
  // Calibration admits small departures from orthonormality. Construct the inverse
  // columns as the reciprocal basis of the rows of the supplied rotation.
  let rows = transpose(rotation);
  let firstColumn = cross(rows[1], rows[2]);
  let secondColumn = cross(rows[2], rows[0]);
  let thirdColumn = cross(rows[0], rows[1]);
  let determinant = dot(rows[0], firstColumn);
  return mat3x3f(firstColumn / determinant, secondColumn / determinant, thirdColumn / determinant);
}`,ee=`${M}
${P}
override VIEW_COUNT: u32;
override MINIMUM_SUPPORT: u32;

const IDENTITY_MATRIX = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));

${I}

fn isValidCamera(pose: CameraPose, calibration: mat3x3f) -> bool {
  let first = pose.rotation[0];
  let second = pose.rotation[1];
  let third = pose.rotation[2];
  let tolerance = 0.001;
  return isFiniteVector(first) && isFiniteVector(second) && isFiniteVector(third) &&
    isFiniteVector(pose.translation) &&
    abs(dot(first, first) - 1.0) <= tolerance && abs(dot(second, second) - 1.0) <= tolerance &&
    abs(dot(third, third) - 1.0) <= tolerance && abs(dot(first, second)) <= tolerance &&
    abs(dot(first, third)) <= tolerance && abs(dot(second, third)) <= tolerance &&
    dot(cross(first, second), third) > 0.0 &&
    isFiniteVector(calibration[0]) && isFiniteVector(calibration[1]) &&
    isFiniteVector(calibration[2]) && calibration[0].x > 0.0 && calibration[1].y > 0.0 &&
    calibration[0].y == 0.0 && calibration[0].z == 0.0 && calibration[1].z == 0.0 &&
    calibration[2].z == 1.0;
}

fn invertCalibration(calibration: mat3x3f) -> mat3x3f {
  let inverseFocalX = 1.0 / calibration[0].x;
  let inverseFocalY = 1.0 / calibration[1].y;
  let inverseSkew = -calibration[1].x * inverseFocalX * inverseFocalY;
  let center = calibration[2].xy;
  return mat3x3f(
    vec3f(inverseFocalX, 0.0, 0.0),
    vec3f(inverseSkew, inverseFocalY, 0.0),
    vec3f(-center.x * inverseFocalX - center.y * inverseSkew, -center.y * inverseFocalY, 1.0)
  );
}

${L}

fn maximumMagnitude(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(max(magnitude.x, magnitude.y), magnitude.z);
}

fn sameMatrix(first: mat3x3f, second: mat3x3f) -> bool {
  return all(first[0] == second[0]) && all(first[1] == second[1]) && all(first[2] == second[2]);
}

fn writeWarpRow(base: u32, row: vec3f, translation: f32) {
  sweepGeometry[base] = row.x;
  sweepGeometry[base + 1u] = row.y;
  sweepGeometry[base + 2u] = row.z;
  sweepGeometry[base + 3u] = translation;
}`;function te(e){return`
complete[completeOffset] = 0u;
approximation[approximationOffset] = 0u;
${e?`if (inputComplete[inputCompleteOffset] != 1u) { return; }`:``}
let minimumDepth = parameters[parametersOffset];
let maximumDepth = parameters[parametersOffset + 1u];
let maximumError = parameters[parametersOffset + 2u];
if (!isFiniteValue(minimumDepth) || minimumDepth < ${A} ||
    !isFiniteValue(maximumDepth) || maximumDepth <= minimumDepth ||
    !isFiniteValue(maximumError) || maximumError < 0.0 || maximumError > 1.0) {
  return;
}
// Generate and certify the actual float32 hypotheses once. Scoring and publication use these
// same words, including when the requested range spans only a few representable depths.
sweepGeometry[sweepGeometryOffset] = minimumDepth;
var previousDepth = minimumDepth;
for (var planeIndex = 1u; planeIndex < PLANE_COUNT; planeIndex++) {
  let fraction = f32(planeIndex) / f32(PLANE_COUNT - 1u);
  let depth = select(min(maximumDepth, minimumDepth + (maximumDepth - minimumDepth) * fraction),
    maximumDepth, planeIndex == PLANE_COUNT - 1u);
  if (!(depth > previousDepth)) { return; }
  sweepGeometry[sweepGeometryOffset + planeIndex] = depth;
  previousDepth = depth;
}
let referencePose = readPose(0u);
let referenceCalibration = readCalibration(0u);
if (!isValidCamera(referencePose, referenceCalibration)) { return; }
let inverseReferenceRotation = invertPoseRotation(referencePose.rotation);
let referenceCenter = inverseReferenceRotation * -referencePose.translation;
if (!isFiniteVector(referenceCenter)) { return; }
let inverseCalibration = invertCalibration(referenceCalibration);
var baselineCount = 0u;
for (var viewIndex = 1u; viewIndex < VIEW_COUNT; viewIndex++) {
  let sourcePose = readPose(viewIndex);
  let sourceCalibration = readCalibration(viewIndex);
  if (!isValidCamera(sourcePose, sourceCalibration)) { return; }
  let sameRotation = sameMatrix(sourcePose.rotation, referencePose.rotation);
  var inverseSourceRotation = inverseReferenceRotation;
  if (!sameRotation) { inverseSourceRotation = invertPoseRotation(sourcePose.rotation); }
  let sourceCenter = inverseSourceRotation * -sourcePose.translation;
  let centerDifference = referenceCenter - sourceCenter;
  if (!isFiniteVector(centerDifference)) { return; }
  // The translation magnitude sets the scale of both three-term center dot products.
  // Allow 16 float32 epsilons at that scale for the two dot products and their difference.
  let translationScale = max(maximumMagnitude(referencePose.translation), maximumMagnitude(sourcePose.translation));
  let coincidenceBound = ${16*N} * translationScale;
  var projectedTranslation = vec3f(0.0);
  if (maximumMagnitude(centerDifference) > coincidenceBound) {
    projectedTranslation = sourceCalibration * (sourcePose.rotation * centerDifference);
  }

  // Identical orientation and calibration produce an exact identity ray map.
  var warpRows = IDENTITY_MATRIX;
  if (!sameRotation || !sameMatrix(sourceCalibration, referenceCalibration)) {
    var relativeRotation = IDENTITY_MATRIX;
    if (!sameRotation) { relativeRotation = sourcePose.rotation * inverseReferenceRotation; }
    warpRows = transpose(sourceCalibration * relativeRotation * inverseCalibration);
  }
  if (!isFiniteVector(projectedTranslation) || !isFiniteVector(warpRows[0]) ||
      !isFiniteVector(warpRows[1]) || !isFiniteVector(warpRows[2])) { return; }
  // The smallest depth bounds the translation division for every swept plane.
  if (!isFiniteVector(projectedTranslation / minimumDepth)) { return; }
  let base = sweepGeometryOffset + PLANE_COUNT + viewIndex * 12u;
  writeWarpRow(base, warpRows[0], projectedTranslation.x);
  writeWarpRow(base + 4u, warpRows[1], projectedTranslation.y);
  writeWarpRow(base + 8u, warpRows[2], projectedTranslation.z);
  if (any(projectedTranslation != vec3f(0.0))) { baselineCount++; }
}
if (baselineCount < MINIMUM_SUPPORT) { return; }
complete[completeOffset] = 1u;
approximation[approximationOffset] = 1u;`}function ne(e){return`${M}${F}
override WIDTH: u32;
override HEIGHT: u32;
override VIEW_COUNT: u32;
override MINIMUM_SUPPORT: u32;

struct PlaneWarp {
  horizontal: vec4f,
  vertical: vec4f,
  forward: vec4f,
}

fn readWarpRow(base: u32) -> vec4f {
  return vec4f(sweepGeometry[base], sweepGeometry[base + 1u], sweepGeometry[base + 2u], sweepGeometry[base + 3u]);
}

fn snapPixelCenter(coordinate: f32) -> f32 {
  // Snap before bounds and mask checks, including just outside the outermost pixel centers.
  let nearest = round(coordinate);
  let tolerance = ${4*N} * max(1.0, abs(nearest));
  return select(coordinate, nearest, abs(coordinate - nearest) <= tolerance);
}

fn readImageValue(viewIndex: u32, pixel: vec2u) -> f32 {
  let word = (viewIndex * HEIGHT + pixel.y) * WIDTH + pixel.x;
  ${e?`if (imageMask[imageMaskOffset + word] == 0u) { return -1.0; }`:``}
  let value = imageValues[imageValuesOffset + word];
  if (!isFiniteValue(value) || value < 0.0 || value > 1.0) { return -1.0; }
  return value;
}

fn readImageLine(viewIndex: u32, pixel: vec2u, fraction: f32) -> f32 {
  let left = readImageValue(viewIndex, pixel);
  if (left < 0.0 || fraction == 0.0) { return left; }
  let right = readImageValue(viewIndex, pixel + vec2u(1u, 0u));
  if (right < 0.0) { return -1.0; }
  return left + (right - left) * fraction;
}

fn readWarpedImage(viewIndex: u32, warp: PlaneWarp, pixel: vec2i, depth: f32) -> f32 {
  // Divide by reference depth before projection: h = (K_s R K_r^-1)p + (K_s t)/z.
  let ray = vec3f(vec2f(pixel), 1.0);
  let projected = vec3f(dot(warp.horizontal.xyz, ray), dot(warp.vertical.xyz, ray),
    dot(warp.forward.xyz, ray)) + vec3f(warp.horizontal.w, warp.vertical.w, warp.forward.w) / depth;
  if (!isFiniteVector(projected) || projected.z <= 0.0) { return -1.0; }
  let dividedPoint = projected.xy / projected.z;
  if (!isFiniteValue(dividedPoint.x) || !isFiniteValue(dividedPoint.y)) { return -1.0; }
  let point = vec2f(snapPixelCenter(dividedPoint.x), snapPixelCenter(dividedPoint.y));
  if (any(point < vec2f(0.0)) ||
      any(point > vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)))) { return -1.0; }
  let lower = floor(point);
  let fraction = point - lower;
  let corner = vec2u(lower);
  let top = readImageLine(viewIndex, corner, fraction.x);
  if (top < 0.0 || fraction.y == 0.0) { return top; }
  let bottom = readImageLine(viewIndex, corner + vec2u(0u, 1u), fraction.x);
  if (bottom < 0.0) { return -1.0; }
  return top + (bottom - top) * fraction.y;
}

fn getViewCost(viewIndex: u32, warp: PlaneWarp, center: vec2i, depth: f32) -> f32 {
  var difference = 0.0;
  var tapCount = 0u;
  for (var rowDelta = -1; rowDelta <= 1; rowDelta++) {
    for (var columnDelta = -1; columnDelta <= 1; columnDelta++) {
      let pixel = center + vec2i(columnDelta, rowDelta);
      if (any(pixel < vec2i(0)) || any(pixel >= vec2i(i32(WIDTH), i32(HEIGHT)))) { continue; }
      let referenceValue = readImageValue(0u, vec2u(pixel));
      if (referenceValue < 0.0) { continue; }
      let sourceValue = readWarpedImage(viewIndex, warp, pixel, depth);
      if (sourceValue < 0.0) { return -1.0; }
      difference += abs(referenceValue - sourceValue);
      tapCount++;
    }
  }
  // The caller has already checked the reference center, so at least one tap is usable.
  return difference / f32(tapCount);
}`}var re=`
let destination = scoresOffset + index * 2u;
scores[destination] = 0.0;
scores[destination + 1u] = 0.0;
if (complete[completeOffset] != 1u) { return; }
let pixelIndex = index / PLANE_COUNT;
let center = vec2u(pixelIndex % WIDTH, pixelIndex / WIDTH);
if (readImageValue(0u, center) < 0.0) { return; }
let depth = getPlaneDepth(index % PLANE_COUNT);
let maximumError = parameters[parametersOffset + 2u];
var bestCosts: array<f32, 7>;
var supportCount = 0u;
for (var viewIndex = 1u; viewIndex < VIEW_COUNT; viewIndex++) {
  let base = sweepGeometryOffset + PLANE_COUNT + viewIndex * 12u;
  let warp = PlaneWarp(readWarpRow(base), readWarpRow(base + 4u), readWarpRow(base + 8u));
  if (all(vec3f(warp.horizontal.w, warp.vertical.w, warp.forward.w) == vec3f(0.0))) { continue; }
  let cost = getViewCost(viewIndex, warp, vec2i(center), depth);
  if (cost < 0.0 || cost > maximumError) { continue; }
  // Insert into the sorted prefix containing only the lowest MINIMUM_SUPPORT costs.
  var position = min(supportCount, MINIMUM_SUPPORT);
  while (position > 0u) {
    let previous = bestCosts[position - 1u];
    if (cost >= previous) { break; }
    if (position < MINIMUM_SUPPORT) { bestCosts[position] = previous; }
    position--;
  }
  if (position < MINIMUM_SUPPORT) { bestCosts[position] = cost; }
  supportCount++;
}
if (supportCount < MINIMUM_SUPPORT) { return; }
var total = 0.0;
for (var rank = 0u; rank < MINIMUM_SUPPORT; rank++) { total += bestCosts[rank]; }
scores[destination] = total / f32(MINIMUM_SUPPORT);
scores[destination + 1u] = f32(supportCount);`,ie=`${y}${F}`;function ae(e,t){return`
${e?`
let priorDepth = priorValues[priorValuesOffset + index];
let hasPriorValue = isFiniteValue(priorDepth)${t?` && priorMask[priorMaskOffset + index] != 0u`:``};
var hasUsablePrior = false;`:``}
var selected = 0xffffffffu;
var bestCost = 2.0;
var bestSupport = 0u;
${e?`var bestPriorDistance = 0.0;`:``}
for (var planeIndex = 0u; planeIndex < PLANE_COUNT; planeIndex++) {
  let word = scoresOffset + (index * PLANE_COUNT + planeIndex) * 2u;
  let supportCount = u32(scores[word + 1u]);
  if (supportCount == 0u) { continue; }
  let cost = scores[word];
  ${e?`if (bestSupport == 0u && hasPriorValue) {
    hasUsablePrior = priorDepth >= getPlaneDepth(0u) && priorDepth <= getPlaneDepth(PLANE_COUNT - 1u);
  }
  var priorDistance = 0.0;
  if (hasUsablePrior) { priorDistance = abs(getPlaneDepth(planeIndex) - priorDepth); }`:``}
  if (cost < bestCost || (cost == bestCost && (supportCount > bestSupport
      ${e?`|| (supportCount == bestSupport && priorDistance < bestPriorDistance)`:``}
    ))) {
    bestCost = cost;
    bestSupport = supportCount;
    ${e?`bestPriorDistance = priorDistance;`:``}
    selected = planeIndex;
  }
}
let destination = resultsOffset + index * 4u;
results[destination] = selected;
results[destination + 1u] = bestSupport;
results[destination + 2u] = 0x7fc00000u;
results[destination + 3u] = 0x7fc00000u;
if (bestSupport > 0u) {
  // Compare separate hypotheses rather than neighbouring samples of the same minimum.
  var secondCost = 2.0;
  for (var planeIndex = 0u; planeIndex < PLANE_COUNT; planeIndex++) {
    if (planeIndex + 1u >= selected && planeIndex <= selected + 1u) { continue; }
    let word = scoresOffset + (index * PLANE_COUNT + planeIndex) * 2u;
    if (scores[word + 1u] > 0.0) { secondCost = min(secondCost, scores[word]); }
  }
  results[destination + 2u] = bitcast<u32>(getPlaneDepth(selected));
  let ambiguityValue = select(0.0, 1.0 - clamp(secondCost - bestCost, 0.0, 1.0), secondCost <= 1.0);
  results[destination + 3u] = bitcast<u32>(ambiguityValue);
}`}var oe=`
let source = resultsOffset + index * 4u;
let selected = results[source];
selectedPlane[selectedPlaneOffset + index] = selected;
support[supportOffset + index] = results[source + 1u];
validity[validityOffset + index] = select(0u, 1u, selected != 0xffffffffu);
depth[depthOffset + index] = bitcast<f32>(results[source + 2u]);
ambiguity[ambiguityOffset + index] = bitcast<f32>(results[source + 3u]);`;function se(e){return`${b}
${I}
${L}
override WIDTH: u32;
${e?`override HEIGHT: u32;
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;`:``}

fn canUnproject(depth: f32, calibration: mat3x3f, pose: CameraPose) -> bool {
  let limit = ${k}.0;
  let focals = vec2f(calibration[0].x, calibration[1].y);
  let skewAndCenter = vec3f(calibration[1].x, calibration[2].xy);
  // With the largest local pixel below 2^11, the bounded focal, skew and center keep
  // the ray below 2^93 and the centered point below 2^119. Calibration certifies the
  // near-rigid inverse. The rotation bound keeps the inverse's inputs in range too.
  return depth <= limit && all(focals >= vec2f(${O})) &&
    all(focals <= vec2f(limit)) && all(abs(skewAndCenter) <= vec3f(limit)) &&
    all(abs(pose.translation) <= vec3f(limit)) && all(abs(pose.rotation[0]) <= vec3f(2.0)) &&
    all(abs(pose.rotation[1]) <= vec3f(2.0)) && all(abs(pose.rotation[2]) <= vec3f(2.0));
}`}function ce(e){return`
let column = index % WIDTH;
let row = index / WIDTH;
${e?`let sourceColumn = sourcePixelOrigin[sourcePixelOriginOffset];
let sourceRow = sourcePixelOrigin[sourcePixelOriginOffset + 1u];
var sourcePixel = 0xffffffffu;
// Validate the whole crop before any additions or products in the original image.
if (sourceColumn <= SOURCE_WIDTH - WIDTH && sourceRow <= SOURCE_HEIGHT - HEIGHT) {
  sourcePixel = (row + sourceRow) * SOURCE_WIDTH + column + sourceColumn;
}`:`let sourcePixel = index;`}
pixelRows[pixelRowsOffset + index] = sourcePixel;
var scenePoint = vec3f(getNaN());
var pointIsValid = 0u;
let resultWord = resultsOffset + index * 4u;
if (sourcePixel != 0xffffffffu && results[resultWord] != 0xffffffffu) {
  let depth = bitcast<f32>(results[resultWord + 2u]);
  let calibration = readCalibration(0u);
  let pose = readPose(0u);
  if (canUnproject(depth, calibration, pose)) {
    // Grid-local centers and crop-adjusted principal points give the original ray with Z = 1.
    let rayY = (f32(row) - calibration[2].y) / calibration[1].y;
    let rayX = ((f32(column) - calibration[2].x) - calibration[1].x * rayY) / calibration[0].x;
    let centeredPoint = vec3f(rayX, rayY, 1.0) * depth - pose.translation;
    scenePoint = invertPoseRotation(pose.rotation) * centeredPoint;
    pointIsValid = 1u;
  }
}
// The binding is an array of words. A packed float32x3 row takes 12 bytes.
let positionWord = positionsOffset + index * 3u;
positions[positionWord] = scenePoint.x;
positions[positionWord + 1u] = scenePoint.y;
positions[positionWord + 2u] = scenePoint.z;
pointValidity[pointValidityOffset + index] = pointIsValid;`}var R=`GPUImagePlaneSweepDepth`,le=256;function z(n,i){let{id:a,device:o,pixelCount:s,viewCount:c,planeCount:u,hypothesisCount:d,inputs:f,outputs:p,points:m,referenceImageWindow:h}=i;l(a,n.device===o,`device must match the graph device`),t(a,n,[...Object.values(f),...Object.values(p),...Object.values(m??{})]);let g=u+c*12,_=d*2,v=s*4;for(let{name:t,words:n}of[{name:`sweepGeometry`,words:g},{name:`scores`,words:_},{name:`results`,words:v}]){let i=n*4;e(o,a,t,i,`reduce the grid or planeCount`),r(a,`${t} byteLength`,i,o.limits.maxBufferSize,`maxBufferSize`)}r(a,`kernel storage bindings`,f.inputComplete||m&&h?7:6,o.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let y=Math.max(le,o.limits.minStorageBufferOffsetAlignment),b=e=>Math.ceil(e/y)*y,x=b(g*4),S=b(x+_*4),C=S+v*4;return r(a,`scratch byteLength`,C,o.limits.maxBufferSize,`maxBufferSize`),{geometryWords:g,scoreWords:_,resultWords:v,scoresOffset:x,resultsOffset:S,scratchBytes:C}}function B(e,t,n){let{id:r,width:i,height:a,pixelCount:o,viewCount:s,planeCount:c,minimumSupport:l,hypothesisCount:u,inputs:d,outputs:f,points:p,referenceImageWindow:m}=t,{geometryWords:h,scoreWords:y,resultWords:b,scoresOffset:x,resultsOffset:S,scratchBytes:C}=n,w=g(e,`${r}-internal-scratch`,`uint32`,C/4),T=e.createDataView(w.buffer,{format:`float32`,length:h}),E=e.createDataView(w.buffer,{format:`float32`,length:y,byteOffset:x}),D=e.createDataView(w.buffer,{format:`uint32`,length:b,byteOffset:S}),O=_(`parameters`,d.parameters),k=_(`sweepGeometry`,T,`read_write`),A=_(`scores`,E,`read_write`),j={VIEW_COUNT:s,MINIMUM_SUPPORT:l,PLANE_COUNT:c};return[v(e,{id:`${r}-calibrate`,operation:R,invocationCount:1,bindings:[O,_(`intrinsics`,d.intrinsics),_(`extrinsics`,d.extrinsics),k,_(`complete`,f.complete,`read_write`),_(`approximation`,f.approximation,`read_write`),...d.inputComplete?[_(`inputComplete`,d.inputComplete)]:[]],constants:j,declarations:ee,body:te(!!d.inputComplete)}),v(e,{id:`${r}-score`,operation:R,invocationCount:u,bindings:[O,_(`complete`,f.complete),k,_(`imageValues`,d.imageValues),...d.imageMask?[_(`imageMask`,d.imageMask)]:[],A],constants:{...j,WIDTH:i,HEIGHT:a},declarations:ne(!!d.imageMask),body:re}),v(e,{id:`${r}-select`,operation:R,invocationCount:o,bindings:[k,A,...d.priorValues?[_(`priorValues`,d.priorValues)]:[],...d.priorMask?[_(`priorMask`,d.priorMask)]:[],_(`results`,D,`read_write`)],constants:{PLANE_COUNT:c},declarations:ie,body:ae(!!d.priorValues,!!d.priorMask)}),v(e,{id:`${r}-publish`,operation:R,invocationCount:o,bindings:[_(`results`,D),_(`depth`,f.depth,`read_write`),_(`selectedPlane`,f.selectedPlane,`read_write`),_(`support`,f.support,`read_write`),_(`ambiguity`,f.ambiguity,`read_write`),_(`validity`,f.validity,`read_write`)],body:oe}),...p?[v(e,{id:`${r}-unproject`,operation:R,invocationCount:o,bindings:[_(`results`,D),_(`intrinsics`,d.intrinsics),_(`extrinsics`,d.extrinsics),...d.sourcePixelOrigin?[_(`sourcePixelOrigin`,d.sourcePixelOrigin)]:[],_(`positions`,p.positions,`read_write`),_(`pixelRows`,p.pixelRows,`read_write`),_(`pointValidity`,p.validity,`read_write`)],constants:{WIDTH:i,...m?{HEIGHT:a,SOURCE_WIDTH:m.sourceWidth,SOURCE_HEIGHT:m.sourceHeight}:{}},declarations:se(!!m),body:ce(!!m)})]:[]]}var V=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=de(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.points?5:4,o(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=z(e,this.plan);return B(e,this.plan,t)}};function H(e){let{id:t=w,device:n,grid:a,referenceImageWindow:o,viewCount:s,planeCount:c,spatialContext:u,minimumSupport:d=Math.min(2,s-1)}=f(e,[`id`,`device`,`grid`,`referenceImageWindow`,`viewCount`,`planeCount`,`minimumSupport`,`spatialContext`]);l(t,n?.type===`webgpu`,`device must support WebGPU compute`),l(t,!!a,`grid must supply width and height`);let{width:p,height:h}=f(a,[`width`,`height`]);i(t,`grid.width`,p,1,E),i(t,`grid.height`,h,1,E),i(t,`viewCount`,s,2,8),i(t,`planeCount`,c,2,64),i(t,`minimumSupport`,d,1,s-1);let g=p*h,_=g*c;return r(t,`grid.width × grid.height × planeCount`,_,T),{id:t,device:n,width:p,height:h,viewCount:s,planeCount:c,minimumSupport:d,pixelCount:g,hypothesisCount:_,referenceImageWindow:U(t,p,h,o),spatialContext:m(`${t} spatialContext`,u,{coordinateSpaces:[`planar`],metrics:[`native`]})}}function U(e,t,n,a){if(a===void 0)return;l(e,typeof a==`object`&&!!a,`referenceImageWindow must be an object with sourceWidth, sourceHeight and sourcePixelOrigin`);let{sourceWidth:o,sourceHeight:s,sourcePixelOrigin:c}=f(a,[`sourceWidth`,`sourceHeight`,`sourcePixelOrigin`]);return i(e,`referenceImageWindow.sourceWidth`,o,t),i(e,`referenceImageWindow.sourceHeight`,s,n),r(e,`referenceImageWindow.sourceWidth × sourceHeight`,o*s,D),{sourceWidth:o,sourceHeight:s,sourcePixelOrigin:c}}function ue(e,t,n=`views`){return l(e,!!t,`output.status must supply complete and approximation`),p(e,t,[`complete`,`approximation`],`output.status`,n)}function de(e){let t=H(e),{id:n,device:r,pixelCount:i,viewCount:a,referenceImageWindow:o}=t,{image:c,intrinsics:u,extrinsics:d,parameters:p,prior:m,inputStatus:g,output:_}=f(e,[`image`,`intrinsics`,`extrinsics`,`parameters`,`prior`,`inputStatus`,`output`]),v=W(n,r,`image`,c,i*a),y=m===void 0?void 0:W(n,r,`prior`,m,i),b=g&&f(g,[`complete`]).complete,x={imageValues:v.values,imageMask:v.validity,intrinsics:G(n,r,`intrinsics`,u,`float32`,a*9),extrinsics:G(n,r,`extrinsics`,d,`float32`,a*12),parameters:G(n,r,`parameters`,p,`float32`,3),sourcePixelOrigin:o&&G(n,r,`referenceImageWindow.sourcePixelOrigin`,o.sourcePixelOrigin,`uint32`,2),priorValues:y?.values,priorMask:y?.validity,inputComplete:b===void 0?void 0:G(n,r,`inputStatus.complete`,b,`uint32`,1)};l(n,!!_,`output must supply depth, selectedPlane, support, ambiguity, validity and status`);let{depth:S,selectedPlane:C,support:w,ambiguity:T,validity:E,points:D,status:O}=f(_,[`depth`,`selectedPlane`,`support`,`ambiguity`,`validity`,`points`,`status`]),{complete:k,approximation:A}=ue(n,O),j={depth:G(n,r,`output.depth`,S,`float32`,i),selectedPlane:G(n,r,`output.selectedPlane`,C,`uint32`,i),support:G(n,r,`output.support`,w,`uint32`,i),ambiguity:G(n,r,`output.ambiguity`,T,`float32`,i),validity:G(n,r,`output.validity`,E,`uint32`,i),complete:G(n,r,`output.status.complete`,k,`uint32`,1),approximation:G(n,r,`output.status.approximation`,A,`uint32`,1)},M=D===void 0?void 0:fe(n,r,D,i),N={"output.depth":j.depth,"output.selectedPlane":j.selectedPlane,"output.support":j.support,"output.ambiguity":j.ambiguity,"output.validity":j.validity,"output.points.positions":M?.positions,"output.points.pixelRows":M?.pixelRows,"output.points.validity":M?.validity,"output.status.complete":j.complete,"output.status.approximation":j.approximation};return h(n,N,{strictAlignedBindings:!0}),s(n,N,{"image.storage.values":x.imageValues,"image.validity":x.imageMask,intrinsics:x.intrinsics,extrinsics:x.extrinsics,parameters:x.parameters,"referenceImageWindow.sourcePixelOrigin":x.sourcePixelOrigin,"prior.storage.values":x.priorValues,"prior.validity":x.priorMask,"inputStatus.complete":x.inputComplete}),{...t,inputs:x,outputs:j,points:M}}function fe(e,t,n,r){l(e,typeof n==`object`&&!!n,`output.points must be an object with positions, pixelRows and validity`);let{positions:i,pixelRows:a,validity:o}=f(n,[`positions`,`pixelRows`,`validity`]);return{positions:G(e,t,`output.points.positions`,i,`float32x3`,r),pixelRows:G(e,t,`output.points.pixelRows`,a,`uint32`,r),validity:G(e,t,`output.points.validity`,o,`uint32`,r)}}function W(e,t,n,r,i){l(e,!!r,`${n} must be a float32 buffer band`);let{format:a,storage:o,scale:s,offset:c,noDataValue:u,validity:d}=f(r,[`format`,`storage`,`scale`,`offset`,`noDataValue`,`validity`]);return l(e,a===`float32`&&o?.kind===`buffer`,`${n} must be a float32 buffer band`),l(e,u===void 0,`${n}.noDataValue must be undefined; use validity`),l(e,(s===void 0||s===1)&&(c===void 0||c===0),`${n}.scale and offset must be identity (1 and 0)`),{values:G(e,t,`${n}.storage.values`,o.values,`float32`,i),validity:d===void 0?void 0:G(e,t,`${n}.validity`,d,`uint32`,i)}}function G(t,i,o,s,c,f){a(s,[c],`${t} ${o}`,t),n(t,o,s,f),l(t,(s.buffer.usage&u.STORAGE)!==0,`${o} buffer usage must include Buffer.STORAGE`);let p=f*(c===`float32x3`?3:1)*4,m=d(s)*4,h=i.limits.minStorageBufferOffsetAlignment;return l(t,(s.byteOffset-m)%h===0,`${o} binding offset must be a multiple of ${h}`),r(t,`${o} byte range end`,s.byteOffset+p,s.buffer.byteLength,`buffer byteLength`),r(t,`${o} buffer byteLength`,s.buffer.byteLength,i.limits.maxBufferSize,`maxBufferSize`),e(i,t,o,m+p,`reduce the grid or use a separate aligned buffer`),s}var K={width:40,height:24},q=K.width*K.height,J=17,Y=2,X=28,Z=(K.width-1)/2,Q=(K.height-1)/2,$=[[0,0],[-.9,.08],[.9,.04],[.45,-.38]];function pe(){let e=new Float32Array(q*$.length),t=new Uint32Array(e.length).fill(1),n=.6;return $.forEach(([r,i],a)=>{for(let o=0;o<K.height;o++)for(let s=0;s<K.width;s++){let c=(s-Z)/X,l=(o-Q)/X,u=(4-n*r)/(1+n*c),d=(r/u+c)*X,f=(i/u+l)*X,p=a*q+o*K.width+s;e[p]=a===3?1:.5+.24*Math.sin(d*.81+f*.19)+.14*Math.cos(f*.69-d*.11)+.08*Math.sin(d*.37-f*.57),a===0&&Math.hypot(s-23,o-10)<2.5&&(t[p]=0)}}),{luminance:e,mask:t}}var me=x({parameters:C,caption:`Sweep a tilted plane with one occluded source. Ambiguity compares the selected depth with nonadjacent planes.`,createInputs:pe,build(e,{luminance:t,mask:n}){let r=e.upload(`luminance`,`float32`,t),i=e.upload(`intrinsics`,`float32`,Float32Array.from($.flatMap(()=>[X,0,Z,0,X,Q,0,0,1]))),a=e.upload(`extrinsics`,`float32`,Float32Array.from($.flatMap(([e,t])=>[1,0,0,-e,0,1,0,-t,0,0,1,0]))),o=e.allocate(`parameters`,`float32`,3),s=e.allocate(`depth`,`float32`,q),c=e.allocate(`ambiguity`,`float32`,q);return e.graph.add(new V({device:e.device,grid:K,viewCount:$.length,planeCount:J,image:{id:`luminance`,format:`float32`,storage:{kind:`buffer`,values:r.view},validity:e.upload(`image-mask`,`uint32`,n).view},intrinsics:i.view,extrinsics:a.view,parameters:o.view,output:{depth:s.view,selectedPlane:e.allocate(`selected-plane`,`uint32`,q).view,support:e.allocate(`support`,`uint32`,q).view,ambiguity:c.view,validity:e.allocate(`validity`,`uint32`,q).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{depth:s,ambiguity:c,reference:e.upload(`reference`,`float32`,t.subarray(0,q))},update:({maximumDepth:e,maximumPhotometricError:t})=>o.write(j({minimumDepth:Y,maximumDepth:e,maximumPhotometricError:t}))}},interaction:S(C,{kind:`pad`,hint:`adjust depth sweep`,x:`maximumDepth`,y:`maximumPhotometricError`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e,values:t})=>[{layer:`raster`,columns:K.width,rows:K.height,values:e.reference,context:!0,ramp:`grey`,range:[0,1]},{layer:`raster`,columns:K.width,rows:K.height,values:t.display===0?e.depth:e.ambiguity,ramp:`sequential`,range:t.display===0?[Y,8.5]:[0,1]}]});export{me as default};