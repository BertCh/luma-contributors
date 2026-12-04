import{N as e,O as t,_ as n,j as r,v as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as o,n as s,t as c}from"./raster-grid-metadata-DO6MhI3g.js";import{b as l}from"./spatial-context-DmS4L1rK.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{f as p,i as m,r as h}from"./raster-band-utils-CSuUYOxG.js";import{t as g}from"./reaction-diffusion-grid-B32UFWv_.js";import{t as _}from"./gpu-raster-grid-Czdi1kaA.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{r as y}from"./analysis-validation-error-CvcPbFHS.js";import{d as b,s as x,t as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{r as T}from"./raster-storage-preflight-7PdhsIKy.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{Ss as O}from"./entry-preview-BpX85BBF.js";var k=`gpu-image-height-surface`;function A({scale:e=1,offset:t=0,noDataValue:n=NaN}={}){let r=k;return a(r,`calibration.scale`,e),a(r,`calibration.offset`,t),Number.isNaN(n)||a(r,`calibration.noDataValue`,n),Float32Array.of(e,t,n)}var j=2**23;function M(e,t){let r=o(e,t);n(e,`grid.width`,t.width,1,j,`MAXIMUM_PIXEL_AXIS`),n(e,`grid.height`,t.height,1,j,`MAXIMUM_PIXEL_AXIS`),y(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`);let[i,a,,s,c]=t.affine,l=i*c-a*s;y(e,Number.isFinite(l)&&l!==0,`grid.affine must have a finite nonzero determinant`);let u=[c/l,-a/l,-s/l,i/l],d=u.map(Math.fround);return y(e,d.every(Number.isFinite)&&d[0]*d[3]!==d[1]*d[2],`grid.affine inverse must be finite and nonsingular in float32`),{cellCount:r,inverse:u}}function N(e,t,r){n(e,t,r,1,j,`MAXIMUM_PIXEL_AXIS`)}var P=4096,F=Math.floor(2**32/3),I=512,ee=`
let minimumConfidence = controlParameters[controlParametersOffset];
let relativeDepthTolerance = controlParameters[controlParametersOffset + 1u];
if (!isFiniteValue(minimumConfidence) || minimumConfidence < 0.0 || minimumConfidence > 1.0 ||
    !isFiniteValue(relativeDepthTolerance) ||
    relativeDepthTolerance < ${2**-16} ||
    relativeDepthTolerance > 0.5) { return; }
`;function L(i,a,o,s){t(i,`groundControls imageGrid pixel count`,s,F),y(i,typeof a==`object`&&!!a,`groundControls must supply mask, confidence, parameters, tiles and output in an object`);let c=d(a,[`mask`,`confidence`,`parameters`,`tileColumns`,`tileRows`,`maximumSteps`,`output`]),{mask:l,confidence:u,parameters:p,tileColumns:m,tileRows:h}=c,g=c.maximumSteps===void 0?I:c.maximumSteps;n(i,`groundControls.tileColumns`,m,1,o.width,`grid.width`),n(i,`groundControls.tileRows`,h,1,o.height,`grid.height`);let _=m*h;n(i,`groundControls.tileColumns * tileRows`,_,3,32,`GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT`),n(i,`groundControls.maximumSteps`,g,1,P,`GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS`),r(l,[`uint32`],`${i} groundControls.mask`),e(i,`groundControls.mask`,l,s),r(u,[`float32`],`${i} groundControls.confidence`),e(i,`groundControls.confidence`,u,s),r(p,[`float32`],`${i} groundControls.parameters`),e(i,`groundControls.parameters`,p,2),y(i,typeof c.output==`object`&&c.output!==null,`groundControls.output must supply anchors and status in an object`);let{anchors:v,status:b}=d(c.output,[`anchors`,`status`]);r(v,[`uint32x2`],`${i} groundControls.output.anchors`),e(i,`groundControls.output.anchors`,v,_),y(i,typeof b==`object`&&!!b,`groundControls.output.status must supply unresolvedCount in an object`);let x=f(i,b,[`unresolvedCount`],`groundControls.output.status`),{unresolvedCount:S}=x;return r(S,[`uint32`],`${i} groundControls.output.status.unresolvedCount`),e(i,`groundControls.output.status.unresolvedCount`,S,1),{mask:l,confidence:u,parameters:p,tileColumns:m,tileRows:h,maximumSteps:g,output:{anchors:v,status:x}}}var R=`
const MISSING_CONTROL_INDEX = 0xffffffffu;
const PIXEL_CONTROL_WORDS = 3u;
`,te=`
const TILE_CONTROL_WORDS = 4u;
`;function ne(e,t,n,r){return`
${R}
const TILE_COUNT = ${n*r}u;
const CANDIDATES_PER_TILE = 2u;

fn getControlTile(cell: u32) -> u32 {
  let column = (cell % ${e}u) * ${n}u / ${e}u;
  let row = (cell / ${e}u) * ${r}u / ${t}u;
  return row * ${n}u + column;
}
`}var re=`
${R}
${C}
`,ie=`
let confidenceValue = confidence[confidenceOffset + index];
let minimumConfidence = controlParameters[controlParametersOffset];
let eligible = state[stateOffset] == 1.0 && mask[maskOffset + index] != 0u &&
  depthValidity[depthValidityOffset + index] != 0u && isFiniteValue(depth[depthOffset + index]) &&
  isFiniteValue(confidenceValue) && confidenceValue >= minimumConfidence && confidenceValue <= 1.0;
// Positive float bits sort by confidence. Canonicalize signed zero and reserve key zero for a miss.
let confidenceBits = select(0u, bitcast<u32>(confidenceValue), confidenceValue > 0.0);
pixelControls[pixelControlsOffset + PIXEL_CONTROL_WORDS * index] =
  select(0u, confidenceBits + 1u, eligible);
`;function ae(e){return`
const MAXIMUM_CONTROL_STEPS = ${e}u;
const CONTROL_MAXIMUM_FLOAT = 0x1.fffffep127f;
// Cover float32 rounding of the edge subtraction and division on each axis.
const CROSSING_RELATIVE_MARGIN = 0x1p-20f;

struct GroundHit {
  cell: u32,
  inverseDepth: f32,
  unresolved: bool,
}

fn clipControlAxis(origin: f32, direction: f32, upper: f32) -> vec2f {
  if (direction == 0.0) {
    if (origin < 0.0 || origin >= upper) { return vec2f(1.0, 0.0); }
    return vec2f(-CONTROL_MAXIMUM_FLOAT, CONTROL_MAXIMUM_FLOAT);
  }
  let first = -origin / direction;
  let last = (upper - origin) / direction;
  return vec2f(min(first, last), max(first, last));
}

fn nextControlBoundary(origin: f32, direction: f32, cell: i32, step: i32) -> f32 {
  if (step == 0) { return CONTROL_MAXIMUM_FLOAT; }
  let edge = cell + i32(step > 0);
  return (f32(edge) - origin) / direction;
}

fn getFarControlHit(ray: vec3f, eyeElevation: f32) -> GroundHit {
  let farDepth = getParameter(15u);
  let cell = getCell(ray, farDepth);
  if (cell != MISSING_CELL) {
    let ground = terrain[terrainOffset + cell];
    let difference = ground - eyeElevation;
    if (terrainValidity[terrainValidityOffset + cell] == 0u ||
        !isFiniteValue(ground) || !isFiniteValue(difference)) {
      return GroundHit(MISSING_CONTROL_INDEX, 0.0, true);
    }
    if (difference / ray.z == farDepth) { return GroundHit(cell, 1.0 / farDepth, false); }
  }
  return GroundHit(MISSING_CONTROL_INDEX, 0.0, false);
}

fn findVisibleGroundControl(imagePixel: u32) -> GroundHit {
  let missing = GroundHit(MISSING_CONTROL_INDEX, 0.0, false);
  let unresolved = GroundHit(MISSING_CONTROL_INDEX, 0.0, true);
  let ray = getRay(imagePixel);
  if (!isFiniteValue(ray.x) || !isFiniteValue(ray.y) || !isFiniteValue(ray.z)) {
    return unresolved;
  }
  // Only a descending ray can see the top of a piecewise-constant column from above.
  if (ray.z >= 0.0) { return missing; }
  let eye = getParameterVector(0u);
  let dimensions = vec2i(i32(CELL_WIDTH), i32(CELL_HEIGHT));
  let columns = clipControlAxis(eye.x, ray.x, f32(CELL_WIDTH));
  let rows = clipControlAxis(eye.y, ray.y, f32(CELL_HEIGHT));
  // Terrain in front of the camera's near clip can still occlude a potential control.
  var entry = max(0.0, max(columns.x, rows.x));
  let farDepth = getParameter(15u);
  let exit = min(farDepth, min(columns.y, rows.y));
  if (entry > exit) { return missing; }
  if (entry == exit) {
    if (exit == farDepth && (columns.x == farDepth || rows.x == farDepth) &&
        columns.y > farDepth && rows.y > farDepth) {
      return getFarControlHit(ray, eye.z);
    }
    // Rounded entry and exit can hide an entire sliver of the footprint.
    return unresolved;
  }
  let location = eye.xy + entry * ray.xy;
  if (!isFiniteValue(location.x) || !isFiniteValue(location.y)) { return unresolved; }
  if (entry > 0.0) {
    // The clipped entrance may round onto an interior grid line on the other axis.
    let nearestEdge = round(location);
    let entryMargin = (abs(eye.xy) + abs(entry * ray.xy)) * CROSSING_RELATIVE_MARGIN;
    let interiorColumn = nearestEdge.x > 0.0 && nearestEdge.x < f32(CELL_WIDTH);
    let interiorRow = nearestEdge.y > 0.0 && nearestEdge.y < f32(CELL_HEIGHT);
    if ((interiorColumn && ray.x != 0.0 && abs(location.x - nearestEdge.x) <= entryMargin.x) ||
        (interiorRow && ray.y != 0.0 && abs(location.y - nearestEdge.y) <= entryMargin.y)) {
      return unresolved;
    }
  }
  let initial = select(floor(location), ceil(location) - vec2f(1.0), ray.xy < vec2f(0.0));
  var cell = vec2i(clamp(initial, vec2f(0.0), vec2f(dimensions - vec2i(1))));
  let step = vec2i(sign(ray.xy));
  for (var stepIndex = 0u; stepIndex < MAXIMUM_CONTROL_STEPS; stepIndex++) {
    // Derive each edge depth from its integer lattice coordinate to avoid accumulating drift.
    let columnExit = nextControlBoundary(eye.x, ray.x, cell.x, step.x);
    let rowExit = nextControlBoundary(eye.y, ray.y, cell.y, step.y);
    let firstCrossing = min(columnExit, rowExit);
    let crossingMargin = max(0x1p-126f, max(abs(columnExit), abs(rowExit)) * CROSSING_RELATIVE_MARGIN);
    let ambiguousCrossing = step.x != 0 && step.y != 0 &&
      isFiniteValue(columnExit) && isFiniteValue(rowExit) && firstCrossing - exit <= crossingMargin &&
      abs(columnExit - rowExit) <= crossingMargin;
    let cellExit = min(exit, min(columnExit, rowExit));
    if (cellExit > entry) {
      let cellIndex = u32(cell.y) * CELL_WIDTH + u32(cell.x);
      let ground = terrain[terrainOffset + cellIndex];
      let elevationDifference = ground - eye.z;
      if (terrainValidity[terrainValidityOffset + cellIndex] == 0u ||
          !isFiniteValue(ground) || !isFiniteValue(elevationDifference)) { return unresolved; }
      let cameraDepth = elevationDifference / ray.z;
      // An entry below a higher neighbour is blocked by its side, which is not a top control.
      if (cameraDepth < entry) { return missing; }
      if (cameraDepth <= cellExit) {
        if (ambiguousCrossing && firstCrossing - cameraDepth <= crossingMargin) { return unresolved; }
        if (getCell(ray, cameraDepth) == cellIndex) {
          if (!depthInRange(cameraDepth)) { return missing; }
          return GroundHit(cellIndex, 1.0 / cameraDepth, false);
        }
        // At a shared edge, only the half-open containing cell owns the top intersection.
        if (cameraDepth < cellExit) { return unresolved; }
      }
    }
    // Rounded equal crossings can conceal a real interval in one of the two adjoining cells.
    if (ambiguousCrossing) { return unresolved; }
    if (cellExit >= exit) {
      if (exit == farDepth) { return getFarControlHit(ray, eye.z); }
      return missing;
    }
    cell += vec2i(select(0, step.x, columnExit < rowExit), select(0, step.y, rowExit < columnExit));
    if (any(cell < vec2i(0)) || any(cell >= dimensions)) { return missing; }
    entry = max(entry, cellExit);
  }
  return unresolved;
}
`}var oe=`
let word = pixelControlsOffset + PIXEL_CONTROL_WORDS * index;
let confidenceKey = pixelControls[word];
var hit = GroundHit(MISSING_CONTROL_INDEX, 0.0, false);
if (confidenceKey != 0u) { hit = findVisibleGroundControl(index); }
pixelControls[word + 1u] = hit.cell;
pixelControls[word + 2u] = bitcast<u32>(hit.inverseDepth);
unresolvedRays[unresolvedRaysOffset + index] = u32(hit.unresolved);
if (hit.inverseDepth > 0.0) {
  atomicMax(&tileSelection[tileSelectionOffset + getControlTile(hit.cell)], confidenceKey);
}
`;function se(e){return`
let word = pixelControlsOffset + PIXEL_CONTROL_WORDS * index;
let cell = pixelControls[word + 1u];
if (cell == MISSING_CONTROL_INDEX) { return; }
let tile = getControlTile(cell);
let rankBase = ${2*e}u * TILE_COUNT;
${e===1?`if (index == atomicLoad(&tileSelection[tileSelectionOffset + TILE_COUNT + tile])) { return; }`:``}
// Separate dispatches make every winning confidence visible before pixels race on the tie key.
if (pixelControls[word] == atomicLoad(&tileSelection[tileSelectionOffset + rankBase + tile])) {
  atomicMin(&tileSelection[tileSelectionOffset + rankBase + TILE_COUNT + tile], index);
}
`}var ce=`
let word = pixelControlsOffset + PIXEL_CONTROL_WORDS * index;
let cell = pixelControls[word + 1u];
if (cell == MISSING_CONTROL_INDEX) { return; }
let tile = getControlTile(cell);
if (index != atomicLoad(&tileSelection[tileSelectionOffset + TILE_COUNT + tile])) {
  atomicMax(&tileSelection[tileSelectionOffset + 2u * TILE_COUNT + tile], pixelControls[word]);
}
`,le=`
let rankBase = 2u * TILE_COUNT * (index / TILE_COUNT);
let pixel = tileSelection[tileSelectionOffset + rankBase + TILE_COUNT + index % TILE_COUNT];
let tileWord = tileControlsOffset + TILE_CONTROL_WORDS * index;
tileControls[tileWord] = pixel;
tileControls[tileWord + 1u] = MISSING_CONTROL_INDEX;
tileControls[tileWord + 2u] = 0u;
tileControls[tileWord + 3u] = 0u;
if (pixel == MISSING_CONTROL_INDEX) { return; }
let pixelWord = pixelControlsOffset + PIXEL_CONTROL_WORDS * pixel;
tileControls[tileWord + 1u] = pixelControls[pixelWord + 1u];
tileControls[tileWord + 2u] = bitcast<u32>(depth[depthOffset + pixel]);
tileControls[tileWord + 3u] = pixelControls[pixelWord + 2u];
`;function z(e,t,n){return`
${C}
const IMAGE_WIDTH = ${e}u;
const CELL_WIDTH = ${t}u;
const CELL_HEIGHT = ${n}u;
const MISSING_CELL = 0xffffffffu;

fn getParameter(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}

fn getParameterVector(word: u32) -> vec3f {
  return vec3f(getParameter(word), getParameter(word + 1u), getParameter(word + 2u));
}

fn getRay(imagePixel: u32) -> vec3f {
  let pixelColumn = f32(imagePixel % IMAGE_WIDTH) + 0.5;
  let pixelRow = f32(imagePixel / IMAGE_WIDTH) + 0.5;
  return getParameterVector(3u) +
    (pixelColumn - getParameter(12u)) * getParameterVector(6u) +
    (pixelRow - getParameter(13u)) * getParameterVector(9u);
}

fn depthInRange(cameraDepth: f32) -> bool {
  return isFiniteValue(cameraDepth) &&
    cameraDepth >= getParameter(14u) && cameraDepth <= getParameter(15u);
}

fn getCell(ray: vec3f, cameraDepth: f32) -> u32 {
  let location = getParameterVector(0u).xy + cameraDepth * ray.xy;
  if (!isFiniteValue(location.x) || !isFiniteValue(location.y) ||
      any(location < vec2f(0.0)) ||
      any(location >= vec2f(f32(CELL_WIDTH), f32(CELL_HEIGHT)))) {
    return MISSING_CELL;
  }
  let cell = vec2u(floor(location));
  return cell.y * CELL_WIDTH + cell.x;
}
`}function ue(e){return`
state[stateOffset] = 0.0;
${e?`if (inputComplete[inputCompleteOffset] != 1u) { return; }`:``}
for (var word = 0u; word < 16u; word++) {
  if (!isFiniteValue(getParameter(word))) { return; }
}
if (getParameter(14u) < 0x1p-126f || getParameter(15u) > 0x1p126f ||
    getParameter(14u) >= getParameter(15u)) { return; }
let forward = getParameterVector(3u);
let right = getParameterVector(6u);
let down = getParameterVector(9u);
let forwardMagnitude = max(max(abs(forward.x), abs(forward.y)), abs(forward.z));
let rightMagnitude = max(max(abs(right.x), abs(right.y)), abs(right.z));
let downMagnitude = max(max(abs(down.x), abs(down.y)), abs(down.z));
if (min(min(forwardMagnitude, rightMagnitude), downMagnitude) < 0x1p-126f) { return; }
// Scale each vector before the determinant so grid units and focal length cannot overflow it.
let basisVolume = dot(
  forward / forwardMagnitude, cross(right / rightMagnitude, down / downMagnitude)
);
if (!isFiniteValue(basisVolume) || abs(basisVolume) <= 0x1p-20f) { return; }
`}function B(e,t){return`
const ANCHOR_COUNT = ${e}u;
const MAXIMUM_ANCHORS = 32u;
const IMAGE_PIXEL_COUNT = ${t}u;
const TERRAIN_CELL_COUNT = CELL_WIDTH * CELL_HEIGHT;

fn getAnchor(anchorIndex: u32) -> vec2f {
  let anchorWord = anchorsOffset + 2u * anchorIndex;
  let imagePixel = anchors[anchorWord];
  let terrainCell = anchors[anchorWord + 1u];
  if (imagePixel >= IMAGE_PIXEL_COUNT || terrainCell >= TERRAIN_CELL_COUNT) {
    return vec2f(0.0);
  }
  if (depthValidity[depthValidityOffset + imagePixel] == 0u ||
      terrainValidity[terrainValidityOffset + terrainCell] == 0u) { return vec2f(0.0); }
  let prediction = depth[depthOffset + imagePixel];
  let ground = terrain[terrainOffset + terrainCell];
  if (!isFiniteValue(prediction) || !isFiniteValue(ground)) {
    return vec2f(0.0);
  }
  let ray = getRay(imagePixel);
  if (!isFiniteValue(ray.z) || ray.z == 0.0) { return vec2f(0.0); }
  // The camera-depth parameter is optical-axis z, so the ray is intentionally unnormalized.
  let cameraDepth = (ground - getParameter(2u)) / ray.z;
  if (!depthInRange(cameraDepth) || getCell(ray, cameraDepth) != terrainCell) {
    return vec2f(0.0);
  }
  return vec2f(prediction, 1.0 / cameraDepth);
}
`}var V=`
// Compact only this bounded control set into private storage before centering the fit.
var pairs: array<vec2f, MAXIMUM_ANCHORS>;
var count = 0u;
var minimumPrediction = 0.0;
var maximumPrediction = 0.0;
var maximumInverse = 0.0;
for (var anchorIndex = 0u; anchorIndex < ANCHOR_COUNT; anchorIndex++) {
  let pair = getAnchor(anchorIndex);
  if (pair.y > 0.0) {
    minimumPrediction = select(min(minimumPrediction, pair.x), pair.x, count == 0u);
    maximumPrediction = select(max(maximumPrediction, pair.x), pair.x, count == 0u);
    maximumInverse = max(maximumInverse, pair.y);
    pairs[count] = pair;
    count++;
  }
}
let predictionSpan = maximumPrediction - minimumPrediction;
if (count < 2u || !isFiniteValue(predictionSpan) || predictionSpan < 0x1p-126f) { return; }
let origin = vec2f(minimumPrediction, 0.0);
let magnitude = vec2f(predictionSpan, maximumInverse);
var mean = vec2f(0.0);
for (var acceptedIndex = 0u; acceptedIndex < count && acceptedIndex < MAXIMUM_ANCHORS; acceptedIndex++) {
  mean += (pairs[acceptedIndex] - origin) / magnitude;
}
mean /= f32(count);
var variance = 0.0;
var covariance = 0.0;
for (var acceptedIndex = 0u; acceptedIndex < count && acceptedIndex < MAXIMUM_ANCHORS; acceptedIndex++) {
  let centered = (pairs[acceptedIndex] - origin) / magnitude - mean;
  variance += centered.x * centered.x;
  covariance += centered.x * centered.y;
}
if (variance <= 0.0 || covariance <= 0.0) { return; }
state[stateOffset + 1u] = minimumPrediction;
state[stateOffset + 2u] = predictionSpan;
state[stateOffset + 3u] = mean.x;
state[stateOffset + 4u] = mean.y;
state[stateOffset + 5u] = covariance / variance;
state[stateOffset + 6u] = maximumInverse;
state[stateOffset] = 1.0;
`,H=`let normalized = (prediction - state[stateOffset + 1u]) / state[stateOffset + 2u];
let centered = normalized - state[stateOffset + 3u];
let scaledInverse = state[stateOffset + 4u] + centered * state[stateOffset + 5u];
let inverseDepth = scaledInverse * state[stateOffset + 6u];`;function de(e){return`
if (state[stateOffset] != 1.0 || depthValidity[depthValidityOffset + index] == 0u) { return; }
let prediction = depth[depthOffset + index];
if (!isFiniteValue(prediction)) { return; }
${e?`${H}
if (!isFiniteValue(inverseDepth) || inverseDepth < 0x1p-126f) { return; }
let cameraDepth = 1.0 / inverseDepth;`:`let cameraDepth = prediction;`}
if (!depthInRange(cameraDepth)) { return; }
let ray = getRay(index);
let cell = getCell(ray, cameraDepth);
if (cell == MISSING_CELL) { return; }
if (terrainValidity[terrainValidityOffset + cell] == 0u) { return; }
let ground = terrain[terrainOffset + cell];
if (!isFiniteValue(ground)) { return; }
// Compute the z offset from ground with the vertical datum already cancelled.
let heightAboveGround = (getParameter(2u) - ground) + cameraDepth * ray.z;
if (!isFiniteValue(heightAboveGround)) { return; }
// Nonnegative float bits have uint order. Bias by one to keep valid zero distinct from no hit.
var key = 1u;
if (heightAboveGround > 0.0) { key += bitcast<u32>(heightAboveGround); }
atomicMax(&maximumKey[maximumKeyOffset + cell], key);
`}var U=`
${C}
${w}
`;function fe(e){return`
let raw = sourceValues[sourceValuesOffset + index];
let scale = calibration[calibrationOffset];
let offset = calibration[calibrationOffset + 1u];
let sentinel = calibration[calibrationOffset + 2u];
let usable = isFiniteValue(raw) && isFiniteValue(scale) && isFiniteValue(offset) &&
  (!isFiniteValue(sentinel) || raw != sentinel)
  ${e?`&& sourceValidity[sourceValidityOffset + index] != 0u`:``};
var result = getNaN();
var valid = false;
if (usable) {
  let calibrated = raw * scale + offset;
  valid = isFiniteValue(calibrated);
  if (valid) { result = calibrated; }
}
normalizedValues[normalizedValuesOffset + index] = result;
normalizedValidity[normalizedValidityOffset + index] = u32(valid);
`}function pe(e){return`
let complete = ${e?`inputComplete[inputCompleteOffset] == 1u`:`true`};
let prediction = head[headOffset + index];
let usable = complete && headValidity[headValidityOffset + index] != 0u && isFiniteValue(prediction);
heights[heightsOffset + index] = select(getNaN(), select(0.0, prediction, prediction > 0.0), usable);
validity[validityOffset + index] = u32(usable);
if (index == 0u) {
  outputComplete[outputCompleteOffset] = u32(complete);
  approximation[approximationOffset] = 0u;
}
`}function me(e){return`
let key = maximumKey[maximumKeyOffset + index];
var result = getNaN();
if (key != 0u) { result = bitcast<f32>(key - 1u); }
heights[heightsOffset + index] = result;
validity[validityOffset + index] = u32(key != 0u);
if (index == 0u) {
  let complete = u32(state[stateOffset] == 1.0);
  outputComplete[outputCompleteOffset] = ${e?`complete * u32(unresolvedCount[unresolvedCountOffset] == 0u)`:`complete`};
  approximation[approximationOffset] = complete;
}
`}function W(e){let t=2*e;return 1+t*(t-1)/2}function he(e){return`
${C}
${te}
const ANCHOR_COUNT = ${e}u;
const MAXIMUM_ANCHORS = 32u;
const MINIMUM_CONTROLS = 3u;

fn getControlPair(candidate: u32) -> vec2f {
  let word = tileControlsOffset + TILE_CONTROL_WORDS * candidate;
  return vec2f(bitcast<f32>(tileControls[word + 2u]), bitcast<f32>(tileControls[word + 3u]));
}
`}function ge(e){return he(e)+`
fn getAnchor(anchorIndex: u32) -> vec2f {
  return getControlPair(anchorIndex);
}
`}var _e=`
state[stateOffset] = 0.0;
${V}
`;function ve(e){return he(e)+`
const CANDIDATE_COUNT = ${2*e}u;
// Up to 2016 pairs and one all-primary least-squares hypothesis fit in eleven bits.
const HYPOTHESIS_INDEX_MASK = 2047u;

struct ControlHypothesis {
  predictorOrigin: f32,
  predictorSpan: f32,
  predictorMean: f32,
  inverseMean: f32,
  slope: f32,
  inverseScale: f32,
}

fn getControlHypothesis(hypothesisIndex: u32) -> ControlHypothesis {
  let invalid = ControlHypothesis(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (hypothesisIndex == 0u) {
    if (seedFit[seedFitOffset] != 1.0) { return invalid; }
    return ControlHypothesis(
      seedFit[seedFitOffset + 1u], seedFit[seedFitOffset + 2u],
      seedFit[seedFitOffset + 3u], seedFit[seedFitOffset + 4u],
      seedFit[seedFitOffset + 5u], seedFit[seedFitOffset + 6u]
    );
  }
  // Pairs are ordered by increasing second index, then increasing first index.
  let pairIndex = hypothesisIndex - 1u;
  var lower = 1u;
  var upper = CANDIDATE_COUNT;
  while (upper - lower > 1u) {
    let middle = (lower + upper) / 2u;
    if (middle * (middle - 1u) / 2u <= pairIndex) { lower = middle; } else { upper = middle; }
  }
  let firstIndex = pairIndex - lower * (lower - 1u) / 2u;
  if (firstIndex % ANCHOR_COUNT == lower % ANCHOR_COUNT) { return invalid; }
  let first = getControlPair(firstIndex);
  let second = getControlPair(lower);
  if (first.y <= 0.0 || second.y <= 0.0) { return invalid; }
  let delta = second - first;
  if (!isFiniteValue(delta.x) || abs(delta.x) < 0x1p-126f || delta.y == 0.0 ||
      (delta.x > 0.0) != (delta.y > 0.0)) { return invalid; }
  return ControlHypothesis(first.x, delta.x, 0.0, first.y, delta.y, 1.0);
}

fn getHypothesisResidual(hypothesis: ControlHypothesis, pair: vec2f) -> f32 {
  let scaled = (pair.x - hypothesis.predictorOrigin) / hypothesis.predictorSpan;
  let inverseDepth = (hypothesis.inverseMean +
    (scaled - hypothesis.predictorMean) * hypothesis.slope) * hypothesis.inverseScale;
  return abs(inverseDepth / pair.y - 1.0);
}

// Pick the highest-confidence inlier from the two ranked rows for this tile.
fn getHypothesisInlier(hypothesis: ControlHypothesis, tile: u32, tolerance: f32) -> vec2f {
  for (var candidate = tile; candidate < CANDIDATE_COUNT; candidate += ANCHOR_COUNT) {
    let pair = getControlPair(candidate);
    if (pair.y <= 0.0) { continue; }
    let residual = getHypothesisResidual(hypothesis, pair);
    if (isFiniteValue(residual) && residual <= tolerance) { return vec2f(f32(candidate), residual); }
  }
  return vec2f(-1.0);
}
`}var ye=`
winningKeys[winningKeysOffset + index] = 0u;
let hypothesis = getControlHypothesis(index);
if (hypothesis.predictorSpan == 0.0) { return; }
let tolerance = controlParameters[controlParametersOffset + 1u];
var support = 0u;
var squaredResidualSum = 0.0;
for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
  let inlier = getHypothesisInlier(hypothesis, tile, tolerance);
  if (inlier.x >= 0.0) {
    support++;
    let scaledResidual = inlier.y / tolerance;
    squaredResidualSum += scaledResidual * scaledResidual;
  }
}
if (support < MINIMUM_CONTROLS) { return; }
// Valid supports 3–32 map to 1–30, leaving five bits for support and sixteen for quality.
let quality = u32(65535.0 * clamp(1.0 - squaredResidualSum / f32(support), 0.0, 1.0));
winningKeys[winningKeysOffset + index] =
  ((support - MINIMUM_CONTROLS + 1u) << 27u) | (quality << 11u) | (HYPOTHESIS_INDEX_MASK - index);
`,be=`
var<private> retainedTiles: u32;
var<private> backupTiles: u32;

fn getRetainedCandidate(tile: u32) -> u32 {
  return tile + select(0u, ANCHOR_COUNT, (backupTiles & (1u << tile)) != 0u);
}

fn getAnchor(anchorIndex: u32) -> vec2f {
  if ((retainedTiles & (1u << anchorIndex)) == 0u) { return vec2f(0.0); }
  return getControlPair(getRetainedCandidate(anchorIndex));
}

fn refitHeightControls() {
  state[stateOffset] = 0.0;
  ${V}
}
`,xe=`
state[stateOffset] = 0.0;
for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
  let word = anchorsOffset + 2u * tile;
  anchors[word] = 0xffffffffu;
  anchors[word + 1u] = 0xffffffffu;
}
let winningKey = bestHypothesis[bestHypothesisOffset];
if (winningKey == 0u) { return; }
let hypothesis = getControlHypothesis(HYPOTHESIS_INDEX_MASK - (winningKey & HYPOTHESIS_INDEX_MASK));
let tolerance = controlParameters[controlParametersOffset + 1u];
retainedTiles = 0u;
backupTiles = 0u;
var populatedTiles = 0u;
for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
  if (getControlPair(tile).y <= 0.0) { continue; }
  populatedTiles++;
  let inlier = getHypothesisInlier(hypothesis, tile, tolerance);
  if (inlier.x >= 0.0) {
    retainedTiles |= 1u << tile;
    if (u32(inlier.x) >= ANCHOR_COUNT) { backupTiles |= 1u << tile; }
  }
}
let requiredCount = max(MINIMUM_CONTROLS, populatedTiles / 2u + 1u);
// Each unsuccessful check removes at least one tile, so ANCHOR_COUNT refits suffice.
for (var refitIndex = 0u; refitIndex < ANCHOR_COUNT; refitIndex++) {
  state[stateOffset] = 0.0;
  if (countOneBits(retainedTiles) < requiredCount) { return; }
  refitHeightControls();
  if (state[stateOffset] != 1.0) { return; }
  var nextTiles = retainedTiles;
  for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
    if ((retainedTiles & (1u << tile)) == 0u) { continue; }
    let pair = getAnchor(tile);
    let prediction = pair.x;
    ${H}
    let residual = abs(inverseDepth / pair.y - 1.0);
    if (!isFiniteValue(residual) || residual > tolerance || inverseDepth < 0x1p-126f) {
      nextTiles &= ~(1u << tile);
    }
  }
  if (nextTiles == retainedTiles) {
    for (var tile = 0u; tile < ANCHOR_COUNT; tile++) {
      if ((retainedTiles & (1u << tile)) == 0u) { continue; }
      let inputWord = tileControlsOffset + TILE_CONTROL_WORDS * getRetainedCandidate(tile);
      let outputWord = anchorsOffset + 2u * tile;
      anchors[outputWord] = tileControls[inputWord];
      anchors[outputWord + 1u] = tileControls[inputWord + 1u];
    }
    return;
  }
  retainedTiles = nextTiles;
}
state[stateOffset] = 0.0;
`,G=`GPUImageHeightSurface`,K=256;function Se(e,t){let n=e.tileColumns*e.tileRows,r=e=>{let t=0;do e=Math.ceil(e/K),t++;while(e>1);return t+1};return 11+r(t)+r(W(n))}function Ce(e,t,n,r){let{limits:i}=e.device;y(t,i.maxComputeInvocationsPerWorkgroup>=K&&i.maxComputeWorkgroupSizeX>=K,`groundControls reductions require support for a 256-thread workgroup`);let a=n.tileColumns*n.tileRows,o=Uint32Array.BYTES_PER_ELEMENT;return{"ground control pixel records":r*3*o,"ground control unresolved rays":r*o,"ground control tile selection":a*2*2*o,"ground control tile records":a*2*4*o,"ground control hypotheses":W(a)*o,"ground control seed fit":7*o}}function we(e,{id:t,controls:n,width:r,height:i,pixelCount:a,projection:o,parameters:s,inputComplete:c,state:l,depth:d,depthValidity:f,terrain:p,terrainValidity:m}){let{tileColumns:h,tileRows:g,maximumSteps:_,output:y}=n,S=h*g,C=S*2,w=W(S),T=u(e,`${t}-pixel-records`,`uint32x3`,a),E=u(e,`${t}-unresolved-rays`,`uint32`,a),D=u(e,`${t}-tile-selection`,`uint32`,C*2),O=u(e,`${t}-tile-records`,`uint32x4`,C),k=u(e,`${t}-seed-fit`,`float32`,7),A=u(e,`${t}-hypothesis-keys`,`uint32`,w),j=u(e,`${t}-best-hypothesis`,`uint32`,1),M=ne(r,i,h,g),N=ve(S),P=b(`controlParameters`,n.parameters),F=b(`parameters`,s),I=b(`depth`,d),L=b(`pixelControls`,T),R=b(`pixelControls`,T,`read_write`),z=b(`tileSelection`,D,`atomic`),B=b(`tileControls`,O),V=b(`state`,l,`read_write`),H=b(`seedFit`,k);return[x(e,{id:`${t}-prepare`,operation:G,invocationCount:1,bindings:[F,V,P,...c?[b(`inputComplete`,c)]:[]],declarations:o,body:ue(c!==void 0)+ee+`state[stateOffset] = 1.0;`}),x(e,{id:`${t}-eligibility`,operation:G,invocationCount:a,bindings:[b(`state`,l),P,I,b(`depthValidity`,f),b(`mask`,n.mask),b(`confidence`,n.confidence),R],declarations:re,body:ie}),x(e,{id:`${t}-clear-tiles`,operation:G,invocationCount:S,bindings:[b(`tileSelection`,D,`read_write`)],declarations:M,body:`
for (var candidateRank = 0u; candidateRank < CANDIDATES_PER_TILE; candidateRank++) {
  let rankBase = 2u * TILE_COUNT * candidateRank;
  tileSelection[tileSelectionOffset + rankBase + index] = 0u;
  tileSelection[tileSelectionOffset + rankBase + TILE_COUNT + index] = MISSING_CONTROL_INDEX;
}
`}),x(e,{id:`${t}-trace`,operation:G,invocationCount:a,bindings:[F,b(`terrain`,p),b(`terrainValidity`,m),R,z,b(`unresolvedRays`,E,`read_write`)],declarations:o+M+ae(_),body:oe}),...new v({id:`${t}-sum-unresolved`,input:E,output:y.status.unresolvedCount,operation:`sum`}).getCommandNodes(e),x(e,{id:`${t}-select`,operation:G,invocationCount:a,bindings:[L,z],declarations:M,body:se(0)}),x(e,{id:`${t}-backup-score`,operation:G,invocationCount:a,bindings:[L,z],declarations:M,body:ce}),x(e,{id:`${t}-backup-select`,operation:G,invocationCount:a,bindings:[L,z],declarations:M,body:se(1)}),x(e,{id:`${t}-gather`,operation:G,invocationCount:C,bindings:[b(`tileSelection`,D),L,I,b(`tileControls`,O,`read_write`)],declarations:M+te,body:le}),x(e,{id:`${t}-fit-primary`,operation:G,invocationCount:1,bindings:[B,b(`state`,k,`read_write`)],declarations:ge(S),body:_e}),x(e,{id:`${t}-score`,operation:G,invocationCount:w,bindings:[B,H,P,b(`winningKeys`,A,`read_write`)],declarations:N,body:ye}),...new v({id:`${t}-max-hypothesis`,input:A,output:j,operation:`max`}).getCommandNodes(e),x(e,{id:`${t}-refit`,operation:G,invocationCount:1,bindings:[B,H,P,V,b(`bestHypothesis`,j),b(`anchors`,y.anchors,`read_write`)],declarations:N+be,body:xe})]}var q=`GPUImageHeightSurface`,J=8;function Te(e,n){let{id:r,cellCount:i,grid:a,inputComplete:o,output:s}=n,c=n.mode===`oblique`?7+Number(!!(n.anchors&&o)):6+Number(o!==void 0);t(r,`kernel storage binding count`,c,e.device.limits.maxStorageBuffersPerShaderStage);let l=o?[b(`inputComplete`,o)]:[],d=[b(`heights`,s.heights,`read_write`),b(`validity`,s.validity,`read_write`),b(`outputComplete`,s.status.complete,`read_write`),b(`approximation`,s.status.approximation,`read_write`)],f=[o,s.heights,s.validity,s.status.complete,s.status.approximation],p=i*Float32Array.BYTES_PER_ELEMENT;if(n.mode===`nadir`){Y(e,r,`prediction`,n.prediction,a),T(e,r,[...f,...h(n.prediction),n.prediction.calibration],{"head plane":p});let t=X(e,`${r}-head`,n.prediction,a);return[...t.nodes,x(e,{id:`${r}-nadir`,operation:q,invocationCount:i,bindings:[b(`head`,t.band.storage.values),b(`headValidity`,t.band.validity),...l,...d],declarations:U,body:pe(o!==void 0)})]}let{anchors:m,groundControls:g,parameters:_,imageGrid:v}=n,y=v.width*v.height;Y(e,r,`depth`,n.depth,v),Y(e,r,`terrain`,n.terrain,a),T(e,r,[...f,...h(n.depth),...h(n.terrain),n.depth.calibration,n.terrain.calibration,_,m,g?.mask,g?.confidence,g?.parameters,g?.output.anchors,g?.output.status.unresolvedCount],{"depth plane":y*Float32Array.BYTES_PER_ELEMENT,"terrain plane and height key plane":p,"calibration state":7*Float32Array.BYTES_PER_ELEMENT,...g?Ce(e,r,g,y):{}});let C=X(e,`${r}-depth`,n.depth,v),w=X(e,`${r}-terrain`,n.terrain,a),E=u(e,`${r}-calibration`,`float32`,7),D=u(e,`${r}-maximum-key`,`uint32`,i),O=z(v.width,a.width,a.height),k=[b(`depth`,C.band.storage.values),b(`depthValidity`,C.band.validity),b(`terrain`,w.band.storage.values),b(`terrainValidity`,w.band.validity)],A=b(`parameters`,_),j=b(`state`,E),M=g?we(e,{id:r,controls:g,width:a.width,height:a.height,pixelCount:y,projection:O,parameters:_,inputComplete:o,state:E,depth:C.band.storage.values,depthValidity:C.band.validity,terrain:w.band.storage.values,terrainValidity:w.band.validity}):[x(e,{id:`${r}-prepare`,operation:q,invocationCount:1,bindings:[A,b(`state`,E,`read_write`),...l,...m?[b(`anchors`,m),...k]:[]],declarations:O+(m?B(m.length,y):``),body:ue(o!==void 0)+(m?V:`state[stateOffset] = 1.0;`)})];return[...C.nodes,...w.nodes,...M,S(e,{id:`${r}-clear`,operation:q,view:D,type:`u32`,value:`0u`}),x(e,{id:`${r}-scatter`,operation:q,invocationCount:y,bindings:[...k,A,j,b(`maximumKey`,D,`atomic`)],declarations:O,body:de(m!==void 0||g!==void 0)}),x(e,{id:`${r}-publish`,operation:q,invocationCount:i,bindings:[b(`maximumKey`,D),j,...d,...g?[b(`unresolvedCount`,g.output.status.unresolvedCount)]:[]],declarations:U,body:me(g!==void 0)})]}function Y(e,n,r,i,a){if(i.validity||i.calibration)return;let{limits:o}=e.device;y(n,o.maxComputeInvocationsPerWorkgroup>=J**2&&o.maxComputeWorkgroupSizeX>=J&&o.maxComputeWorkgroupSizeY>=J,`${r} normalization requires support for an 8 by 8 workgroup`);let s=J*o.maxComputeWorkgroupsPerDimension;t(n,`${r} normalization grid width`,a.width,s),t(n,`${r} normalization grid height`,a.height,s)}function X(e,t,n,r){let{calibration:i}=n;if(!i)return m(e,t,n,r,`reuse-canonical`);let a=r.width*r.height,o=u(e,`${t}-calibrated-values`,`float32`,a),s=u(e,`${t}-calibrated-validity`,`uint32`,a);return{band:{storage:{values:o},validity:s},nodes:[x(e,{id:`${t}-calibrate`,operation:q,invocationCount:a,bindings:[b(`sourceValues`,n.storage.values),...n.validity?[b(`sourceValidity`,n.validity)]:[],b(`calibration`,i),b(`normalizedValues`,o,`read_write`),b(`normalizedValidity`,s,`read_write`)],declarations:U,body:fe(n.validity!==void 0)})]}}var Ee=class{id;estimatedCommandNodeCount;plan;commandNodes=new WeakMap;constructor(e){this.plan=De(e),this.id=this.plan.id;let t=this.plan,n=e=>Number(!(!e.calibration&&e.validity));this.estimatedCommandNodeCount=t.mode===`nadir`?1+n(t.prediction):3+n(t.depth)+n(t.terrain)+(t.groundControls?Se(t.groundControls,t.imageGrid.width*t.imageGrid.height):1),i(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let n=Te(e,this.plan);return this.commandNodes.set(e,n),n}};function De(i){let a=d(i,[`id`,`mode`,`grid`,`inputComplete`,`output`]),o=a.id??`gpu-image-height-surface`;y(o,a.mode===`nadir`||a.mode===`oblique`,`mode must be 'nadir' or 'oblique'`),y(o,a.grid!=null,`grid must supply dimensions and an affine`);let u=d(a.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);y(o,Array.isArray(u.affine),`grid.affine must contain six finite values`);let m=s(u),{cellCount:h}=M(o,m);y(o,a.output!=null,`output must supply heights, validity and status`);let v=d(a.output,[`heights`,`validity`,`status`]);y(o,v.status!=null,`output.status must supply complete and approximation`);let b=f(o,v.status,[`complete`,`approximation`]);r(v.heights,[`float32`],`${o} output.heights`),r(v.validity,[`uint32`],`${o} output.validity`),e(o,`output.heights`,v.heights,h),e(o,`output.validity`,v.validity,h),Z(o,`output.status.complete`,b.complete),Z(o,`output.status.approximation`,b.approximation),a.inputComplete!==void 0&&Z(o,`inputComplete`,a.inputComplete);let x={...v,status:b},S=[x.heights,x.validity,b.complete,b.approximation],C={id:o,grid:m,cellCount:h,output:x,inputComplete:a.inputComplete};if(a.mode===`nadir`){let{prediction:e,groundControls:t}=d(i,[`prediction`,`groundControls`]);y(o,t===void 0,`groundControls is supported only for mode 'oblique' and depthKind 'relative-inverse-z'`);let n=Oe(o,`prediction`,e,h);return p(o,S,[n.storage.values,n.validity,n.calibration,C.inputComplete]),{...C,mode:`nadir`,prediction:n}}let w=d(i,[`imageGrid`,`terrain`,`depth`,`parameters`,`spatialContext`,`depthKind`,`anchors`,`groundControls`]);y(o,w.depthKind===`relative-inverse-z`||w.depthKind===`metric-z`,`depthKind must be 'relative-inverse-z' or 'metric-z'`);let T=l(`${o} spatialContext`,w.spatialContext===void 0?{coordinateSpace:`planar`,metric:`native`,units:`meters`}:w.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`meters`],measure:`distance`});y(o,T.units===`meters`,`spatialContext.units must be 'meters'`),g(o,m.coordinateReferenceSystem,T),y(o,w.imageGrid!=null,`imageGrid must supply width and height`);let E=d(w.imageGrid,[`width`,`height`]);N(o,`imageGrid.width`,E.width),N(o,`imageGrid.height`,E.height);let D=E.width*E.height;t(o,`imageGrid pixel count`,D,c);let O=_(E),k=Oe(o,`terrain`,w.terrain,h),A=Oe(o,`depth`,w.depth,D),{parameters:j,anchors:P}=w;r(j,[`float32`],`${o} parameters`),e(o,`parameters`,j,16);let F;return w.depthKind===`relative-inverse-z`&&w.groundControls!==void 0?(y(o,P===void 0,`groundControls and anchors are mutually exclusive`),F=L(o,w.groundControls,m,D),S.push(F.output.anchors,F.output.status.unresolvedCount)):w.depthKind===`relative-inverse-z`?(y(o,P!=null,`anchors must supply 2 to 32 packed uint32x2 rows or groundControls must be provided`),r(P,[`uint32x2`],`${o} anchors`),n(o,`anchors.length`,P.length,2,32,`GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT`)):(y(o,P===void 0,`anchors are supported only for depthKind 'relative-inverse-z'`),y(o,w.groundControls===void 0,`groundControls is supported only for depthKind 'relative-inverse-z'`)),p(o,S,[k.storage.values,k.validity,k.calibration,A.storage.values,A.validity,A.calibration,j,P,F?.mask,F?.confidence,F?.parameters,C.inputComplete]),{...C,mode:`oblique`,imageGrid:O,terrain:k,depth:A,parameters:j,anchors:P,groundControls:F}}function Z(t,n,i){r(i,[`uint32`],`${t} ${n}`),e(t,n,i,1)}function Oe(t,n,i,a){y(t,i!=null,`${n} must be a packed float32 buffer raster band`);let o=d(i,[`id`,`format`,`storage`,`validity`,`calibration`,`scale`,`offset`,`noDataValue`]);y(t,o.format===`float32`&&o.storage?.kind===`buffer`,`${n} must be a packed float32 buffer raster band`),y(t,typeof o.id==`string`&&o.id.length>0,`${n}.id must be nonempty`);let{values:s}=d(o.storage,[`values`]);r(s,[`float32`],`${t} ${n}.storage.values`),e(t,`${n}.storage.values`,s,a),o.validity!==void 0&&(r(o.validity,[`uint32`],`${t} ${n}.validity`),e(t,`${n}.validity`,o.validity,a));for(let e of[`scale`,`offset`,`noDataValue`])y(t,o[e]===void 0,`${n}.${e} must be supplied through ${n}.calibration`);return o.calibration!==void 0&&(r(o.calibration,[`float32`],`${t} ${n}.calibration`),e(t,`${n}.calibration`,o.calibration,3)),{id:o.id,format:o.format,validity:o.validity,calibration:o.calibration,storage:{kind:`buffer`,values:s}}}var Q=96,$=56,ke=-9999,Ae=E({parameters:O,caption:`Nadir heights from a synthetic scene and illustrative regression weights.`,createInputs({random:e}){let t=Array.from({length:35},()=>({x:.23+.13*Math.sin(e()*Math.PI*2),y:.08+.84*e(),radius:.022+.028*e()})),n=Array.from({length:20},()=>6+15*e());return{prediction:Float32Array.from({length:5376},(e,r)=>{let i=(r%Q+.5)/Q,a=(Math.floor(r/Q)+.5)/$,o=Math.max(0,...t.map(({x:e,y:t,radius:n})=>1-Math.hypot((i-e)*1.45,a-t)/n)),s=(i-.45)*8,c=(a-.07)*5.5,l=Math.floor(s),u=Math.floor(c),d=l>=0&&l<4&&u>=0&&u<5&&Math.abs(s-l-.5)<.32&&Math.abs(c-u-.5)<.32;return i+.26*a>1.16?ke:16*o+(d?n[u*4+l]:0)-.6})}},build(e,{prediction:t}){let n=_({width:Q,height:$}),r=e.upload(`regression-head`,`float32`,t),i=e.allocate(`head-calibration`,`float32`,3),a=e.allocate(`heights`,`float32`,t.length),o=e.allocate(`validity`,`uint32`,t.length),s=e.allocate(`complete`,`uint32`,1),c=e.allocate(`approximation`,`uint32`,1);return e.graph.add(new Ee({mode:`nadir`,grid:n,prediction:{id:`regression-head`,format:`float32`,storage:{kind:`buffer`,values:r.view},calibration:i.view},output:{heights:a.view,validity:o.view,status:{complete:s.view,approximation:c.view}}})),{outputs:{source:r,heights:a},update:e=>i.write(A({scale:e[`calibration.scale`],offset:e[`calibration.offset`],noDataValue:ke}))}},interaction:D(O,{kind:`pad`,hint:`calibrate heights`,x:`calibration.scale`,y:`calibration.offset`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Scale ${e[`calibration.scale`]} · offset ${e[`calibration.offset`]} m`})}),draw:({outputs:e})=>[{layer:`raster`,values:e.source,columns:Q,rows:$,range:[0,28],context:!0},{layer:`raster`,values:e.heights,columns:Q,rows:$,range:[0,28]}]});export{Ae as default};