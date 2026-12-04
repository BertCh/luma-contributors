import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,g as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{b as o}from"./spatial-context-DmS4L1rK.js";import{a as s,i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,N as u,O as d,P as f,_ as p,j as m,v as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{t as y}from"./gpu-scan-DYqXBYCv.js";import{d as ee,s as te,t as ne,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./dense-solve-wgsl-TACaV1qx.js";import{n as S}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{l as C,p as w,r as T}from"./wgsl-common-BKrfDSni.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{t as O}from"./kernel-Cm8qeQQI.js";import{To as k}from"./entry-preview-BpX85BBF.js";var A=`two-view-triangulation`,j=2**20,M=2**16,N=2**16,P=Math.fround(Math.PI/2),F=1e-6,I=1e-7,L=1e-4,re=1e-5,ie=2**120,ae=2**24,oe=2**-16,se=.001;function ce(e={}){let{minimumParallax:t=Math.PI/180,maximumReprojectionResidual:n=2}=e;return _(A,`minimumParallax`,t,0,P),_(A,`maximumReprojectionResidual`,n,0),new Float32Array([t,n])}var le=`
${x}
${S(4)}
override MAXIMUM_ITERATIONS: u32;

struct NormalizedDltResult {
  point: vec3<f32>,
  iterationLimitReached: bool,
}

fn normalizedDltEquations(
  camera: TriangulationCamera, normalizedPixel: vec2<f32>, centerOffset: vec3<f32>
) -> mat2x4<f32> {
  let rows = transpose(camera.rotation);
  // In the normalized world frame, the translation is R times the offset from this camera
  // center to the rig midpoint. Form it directly to avoid subtracting large translations.
  let translation = camera.rotation * centerOffset;
  let depthRow = vec4<f32>(rows[2], translation.z);
  return mat2x4<f32>(
    normalizedPixel.x * depthRow - vec4<f32>(rows[0], translation.x),
    normalizedPixel.y * depthRow - vec4<f32>(rows[1], translation.y)
  );
}

fn solveNormalizedDlt(
  left: TriangulationCamera, right: TriangulationCamera,
  leftPixel: vec2<f32>, rightPixel: vec2<f32>, halfBaseline: vec3<f32>
) -> NormalizedDltResult {
  let missing = vec3<f32>(getNaN());
  let leftNormalized = normalizedTriangulationPixel(left, leftPixel);
  let rightNormalized = normalizedTriangulationPixel(right, rightPixel);
  let leftEquations = normalizedDltEquations(left, leftNormalized, halfBaseline);
  let rightEquations = normalizedDltEquations(right, rightNormalized, -halfBaseline);
  // One common positive scale keeps the Gram matrix finite without weighting the equations.
  let equationScale = max(
    maximumComponentMagnitude(vec3<f32>(leftNormalized, 1.0)),
    maximumComponentMagnitude(vec3<f32>(rightNormalized, 1.0))
  );
  // Matrix constructors take columns, so the four equation rows form A^T here.
  let transposedEquations = mat4x4<f32>(
    leftEquations[0] / equationScale, leftEquations[1] / equationScale,
    rightEquations[0] / equationScale, rightEquations[1] / equationScale
  );
  let normalMatrix = transposedEquations * transpose(transposedEquations);
  // The shared eigensolver takes a symmetric row-major array, using its lower triangle.
  var entries = array<f32, 16>(
    normalMatrix[0].x, normalMatrix[1].x, normalMatrix[2].x, normalMatrix[3].x,
    normalMatrix[0].y, normalMatrix[1].y, normalMatrix[2].y, normalMatrix[3].y,
    normalMatrix[0].z, normalMatrix[1].z, normalMatrix[2].z, normalMatrix[3].z,
    normalMatrix[0].w, normalMatrix[1].w, normalMatrix[2].w, normalMatrix[3].w
  );
  var vectors: array<f32, 16>;
  let decomposition = getSymmetricEigen_4(
    &entries, &vectors, 4u, MAXIMUM_ITERATIONS, ${b(I)}
  );
  let limitReached = decomposition.status == DENSE_SOLVE_NOT_CONVERGED;
  if (decomposition.status != DENSE_SOLVE_OK && !limitReached) {
    return NormalizedDltResult(missing, false);
  }
  let largest = decomposition.values[3];
  let gap = decomposition.values[1] - max(0.0, decomposition.values[0]);
  // At the budget limit the sorted diagonal is provisional. Keep a finite diagnostic
  // estimate when possible without certifying its spectrum or admitting it to the seed.
  if (!limitReached &&
      (!(largest > 0.0) || !(gap > ${b(L)} * largest))) {
    return NormalizedDltResult(missing, false);
  }
  // The first column belongs to the smallest eigenvalue. Its sign is immaterial.
  let homogeneous = vec4<f32>(vectors[0], vectors[4], vectors[8], vectors[12]);
  if (!(abs(homogeneous.w) > ${b(re)})) {
    return NormalizedDltResult(missing, limitReached);
  }
  return NormalizedDltResult(homogeneous.xyz / homogeneous.w, limitReached);
}
`,R=`
const MISSING_ROW = 0xffffffffu;
const MISSING_FLOAT_WORD = 0x7fc00000u;
const LEFT_CAMERA = 0u;
const RIGHT_CAMERA = 1u;
const FIRST_MATCH = 2u;
const MATCH_COUNT_IN_PAIR = 3u;
const PAIR_READY = 4u;
const BASELINE_X = 5u;
const BASELINE_Y = 6u;
const BASELINE_Z = 7u;
const INTRINSIC_WORDS = 9u;
const EXTRINSIC_WORDS = 12u;
`,z=`
${w}
const MAXIMUM_PIXEL_MAGNITUDE = ${b(ae)};
const MINIMUM_FOCAL_LENGTH = ${b(oe)};
struct TriangulationCamera {
  focalLength: vec2<f32>,
  opticalCenter: vec2<f32>,
  skew: f32,
  canonical: bool,
  rotation: mat3x3<f32>,
  translation: vec3<f32>,
}

fn loadTriangulationCamera(row: u32) -> TriangulationCamera {
  let intrinsicBase = intrinsicsOffset + row * INTRINSIC_WORDS;
  let extrinsicBase = extrinsicsOffset + row * EXTRINSIC_WORDS;
  // The constructor takes columns. Transpose the three supplied W2C rows.
  let rotation = transpose(mat3x3<f32>(
    vec3<f32>(extrinsics[extrinsicBase], extrinsics[extrinsicBase + 1u], extrinsics[extrinsicBase + 2u]),
    vec3<f32>(extrinsics[extrinsicBase + 4u], extrinsics[extrinsicBase + 5u], extrinsics[extrinsicBase + 6u]),
    vec3<f32>(extrinsics[extrinsicBase + 8u], extrinsics[extrinsicBase + 9u], extrinsics[extrinsicBase + 10u])
  ));
  let translation = vec3<f32>(
    extrinsics[extrinsicBase + 3u], extrinsics[extrinsicBase + 7u], extrinsics[extrinsicBase + 11u]
  );
  return TriangulationCamera(
    vec2<f32>(intrinsics[intrinsicBase], intrinsics[intrinsicBase + 4u]),
    vec2<f32>(intrinsics[intrinsicBase + 2u], intrinsics[intrinsicBase + 5u]),
    intrinsics[intrinsicBase + 1u],
    intrinsics[intrinsicBase + 3u] == 0.0 && intrinsics[intrinsicBase + 6u] == 0.0 &&
      intrinsics[intrinsicBase + 7u] == 0.0 && intrinsics[intrinsicBase + 8u] == 1.0,
    rotation,
    translation
  );
}

fn finiteTriangulationVector(vector: vec3<f32>) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y) && isFiniteValue(vector.z);
}

fn maximumComponentMagnitude(vector: vec3<f32>) -> f32 {
  return max(abs(vector.x), max(abs(vector.y), abs(vector.z)));
}

fn supportedPixel(pixel: vec2<f32>) -> bool {
  return isFiniteValue(pixel.x) && isFiniteValue(pixel.y) &&
    all(abs(pixel) <= vec2<f32>(MAXIMUM_PIXEL_MAGNITUDE));
}
`,B=`
// The accepted calibration tolerance permits a small departure from orthonormality.
// Use the inverse of the supplied matrix: the transpose alone can shift the ray origin.
fn inverseRotation(rotation: mat3x3<f32>) -> mat3x3<f32> {
  let firstCofactor = cross(rotation[1], rotation[2]);
  let secondCofactor = cross(rotation[2], rotation[0]);
  let thirdCofactor = cross(rotation[0], rotation[1]);
  let inverseDeterminant = 1.0 / dot(rotation[0], firstCofactor);
  return transpose(mat3x3<f32>(
    firstCofactor * inverseDeterminant,
    secondCofactor * inverseDeterminant,
    thirdCofactor * inverseDeterminant
  ));
}
`,V=`
${R}
${z}
${B}
override CAMERA_COUNT: u32;
override MATCH_COUNT: u32;
override USE_DLT: u32;

fn getCenterWords(center: vec3f) -> vec3u {
  let words = bitcast<vec3u>(center);
  // Either sign of zero encodes the same coordinate.
  return select(words, vec3u(0u), (words & vec3u(0x7fffffffu)) == vec3u(0u));
}

fn usableCamera(camera: TriangulationCamera) -> bool {
  let rows = transpose(camera.rotation);
  let first = rows[0];
  let second = rows[1];
  let third = rows[2];
  let tolerance = ${b(se)};
  return camera.canonical &&
    finiteTriangulationVector(vec3<f32>(camera.focalLength, camera.skew)) &&
    supportedPixel(camera.opticalCenter) &&
    all(camera.focalLength >= vec2<f32>(MINIMUM_FOCAL_LENGTH)) &&
    all(camera.focalLength <= vec2<f32>(MAXIMUM_PIXEL_MAGNITUDE)) &&
    abs(camera.skew) <= MAXIMUM_PIXEL_MAGNITUDE &&
    finiteTriangulationVector(camera.translation) &&
    (USE_DLT == 0u ||
      maximumComponentMagnitude(camera.translation) <= ${b(ie)}) &&
    finiteTriangulationVector(first) && finiteTriangulationVector(second) &&
    finiteTriangulationVector(third) &&
    abs(dot(first, first) - 1.0) <= tolerance &&
    abs(dot(second, second) - 1.0) <= tolerance &&
    abs(dot(third, third) - 1.0) <= tolerance &&
    abs(dot(first, second)) <= tolerance &&
    abs(dot(first, third)) <= tolerance &&
    abs(dot(second, third)) <= tolerance &&
    dot(cross(first, second), third) > 0.0;
}
`,H=`
let selected = winner[winnerOffset];
pairRow[pairRowOffset] = selected;
cameraRows[cameraRowsOffset] = MISSING_ROW;
cameraRows[cameraRowsOffset + 1u] = MISSING_ROW;
pairState[pairStateOffset + LEFT_CAMERA] = MISSING_ROW;
pairState[pairStateOffset + RIGHT_CAMERA] = MISSING_ROW;
pairState[pairStateOffset + FIRST_MATCH] = 0u;
pairState[pairStateOffset + MATCH_COUNT_IN_PAIR] = 0u;
pairState[pairStateOffset + PAIR_READY] = 0u;
if (selected == MISSING_ROW) { return; }

let descriptor = pairsOffset + 4u * selected;
let leftRow = pairs[descriptor];
let rightRow = pairs[descriptor + 1u];
let firstMatch = pairs[descriptor + 2u];
let matchCount = pairs[descriptor + 3u];
if (leftRow >= CAMERA_COUNT || rightRow >= CAMERA_COUNT || leftRow == rightRow ||
    firstMatch > MATCH_COUNT) {
  return;
}
if (matchCount > MATCH_COUNT - firstMatch) { return; }

cameraRows[cameraRowsOffset] = leftRow;
cameraRows[cameraRowsOffset + 1u] = rightRow;
pairState[pairStateOffset + LEFT_CAMERA] = leftRow;
pairState[pairStateOffset + RIGHT_CAMERA] = rightRow;
pairState[pairStateOffset + FIRST_MATCH] = firstMatch;
pairState[pairStateOffset + MATCH_COUNT_IN_PAIR] = matchCount;

let left = loadTriangulationCamera(leftRow);
let right = loadTriangulationCamera(rightRow);
let minimumParallax = parameters[parametersOffset];
let maximumResidual = parameters[parametersOffset + 1u];
if (!usableCamera(left) || !usableCamera(right) ||
    !isFiniteValue(minimumParallax) || minimumParallax < 0.0 ||
    minimumParallax > ${b(P)} ||
    !isFiniteValue(maximumResidual) || maximumResidual < 0.0) {
  return;
}
let leftInverse = inverseRotation(left.rotation);
let rightInverse = inverseRotation(right.rotation);
var baseline: vec3<f32>;
if (USE_DLT != 0u && all(left.rotation[0] == right.rotation[0]) &&
    all(left.rotation[1] == right.rotation[1]) && all(left.rotation[2] == right.rotation[2])) {
  // Equal rotations let DLT subtract the packed translations before absolute centers round.
  baseline = leftInverse * (left.translation - right.translation);
} else {
  // Compute the centers first when rotations differ. Subtracting translations in different
  // camera frames can round away a representable world-space displacement.
  let leftCenter = leftInverse * -left.translation;
  let rightCenter = rightInverse * -right.translation;
  // Midpoint eligibility depends on the rounded world centers. A floating-point
  // subtraction alone can be reassociated with the matrix products by the shader compiler.
  if (USE_DLT == 0u && all(getCenterWords(leftCenter) == getCenterWords(rightCenter))) { return; }
  baseline = rightCenter - leftCenter;
}
if (finiteTriangulationVector(baseline) && maximumComponentMagnitude(baseline) > 0.0) {
  if (USE_DLT != 0u) {
    pairState[pairStateOffset + BASELINE_X] = bitcast<u32>(baseline.x);
    pairState[pairStateOffset + BASELINE_Y] = bitcast<u32>(baseline.y);
    pairState[pairStateOffset + BASELINE_Z] = bitcast<u32>(baseline.z);
  }
  pairState[pairStateOffset + PAIR_READY] = 1u;
}
`,U=`
  let normalizedRow = (pixel.y - camera.opticalCenter.y) / camera.focalLength.y;
  let normalizedColumn =
    (pixel.x - camera.opticalCenter.x - camera.skew * normalizedRow) / camera.focalLength.x;`,W=`
${R}
${z}
${B}
${T}
${C}
const DIAGNOSTIC_WORDS = 9u;

fn worldBearing(
  camera: TriangulationCamera, cameraToWorld: mat3x3<f32>, pixel: vec2<f32>
) -> vec3<f32> {${U}
  let bearing = vec3<f32>(normalizedColumn, normalizedRow, 1.0);
  if (!finiteTriangulationVector(bearing)) { return vec3<f32>(0.0); }
  let direction = cameraToWorld * (bearing / maximumComponentMagnitude(bearing));
  return normalize(direction);
}
`,ue=`${W}
fn normalizedTriangulationPixel(camera: TriangulationCamera, pixel: vec2<f32>) -> vec2<f32> {${U}
  return vec2<f32>(normalizedColumn, normalizedRow);
}
`,G=`
let destination = diagnosticsOffset + DIAGNOSTIC_WORDS * index;
let missing = getNaN();
diagnostics[destination] = missing;
diagnostics[destination + 1u] = missing;
diagnostics[destination + 2u] = missing;
// The scratch word for the iteration flag maps to zero padding in the public XYZ output.
diagnostics[destination + 3u] = 0.0;
diagnostics[destination + 4u] = missing;
diagnostics[destination + 5u] = missing;
diagnostics[destination + 6u] = missing;
diagnostics[destination + 7u] = missing;
diagnostics[destination + 8u] = missing;

let firstMatch = pairState[pairStateOffset + FIRST_MATCH];
if (pairState[pairStateOffset + PAIR_READY] == 0u || index < firstMatch) { return; }
if (index - firstMatch >= pairState[pairStateOffset + MATCH_COUNT_IN_PAIR]) { return; }

let observation = observationsOffset + index * 4u;
let leftPixel = vec2<f32>(observations[observation], observations[observation + 1u]);
let rightPixel = vec2<f32>(observations[observation + 2u], observations[observation + 3u]);
if (!supportedPixel(leftPixel) || !supportedPixel(rightPixel)) { return; }

let left = loadTriangulationCamera(pairState[pairStateOffset + LEFT_CAMERA]);
let right = loadTriangulationCamera(pairState[pairStateOffset + RIGHT_CAMERA]);
let leftInverse = inverseRotation(left.rotation);
let rightInverse = inverseRotation(right.rotation);
let leftDirection = worldBearing(left, leftInverse, leftPixel);
let rightDirection = worldBearing(right, rightInverse, rightPixel);
if (!finiteTriangulationVector(leftDirection) || !finiteTriangulationVector(rightDirection) ||
    all(leftDirection == vec3<f32>(0.0)) || all(rightDirection == vec3<f32>(0.0))) {
  return;
}
let normal = cross(leftDirection, rightDirection);
let sineSquared = dot(normal, normal);
let sine = sqrt(sineSquared);
let angle = guardedAtan2(sine, abs(dot(leftDirection, rightDirection)));
diagnostics[destination + 6u] = angle;
if (sine <= ${b(F)}) { return; }

let leftCenter = leftInverse * -left.translation;`,de=`
let baseline = rightInverse * -right.translation - leftCenter;
let baselineScale = maximumComponentMagnitude(baseline);
let scaledBaseline = baseline / baselineScale;
// Cross the closest-line equation with each bearing to eliminate the other line parameter.
// A separation along the common normal vanishes after taking the dot product with normal.
let leftDistance = dot(cross(scaledBaseline, rightDirection), normal) / sineSquared;
let rightDistance = dot(cross(scaledBaseline, leftDirection), normal) / sineSquared;
let localPoint =
  (0.5 * (leftDistance * leftDirection + rightDistance * rightDirection + scaledBaseline)) *
  baselineScale;
let worldPoint = leftCenter + localPoint;
if (!finiteTriangulationVector(localPoint) || !finiteTriangulationVector(worldPoint)) { return; }`,K=`

diagnostics[destination] = worldPoint.x;
diagnostics[destination + 1u] = worldPoint.y;
diagnostics[destination + 2u] = worldPoint.z;
`,fe=G+de+K,pe=`${G}
let baseline = vec3<f32>(
  bitcast<f32>(pairState[pairStateOffset + BASELINE_X]),
  bitcast<f32>(pairState[pairStateOffset + BASELINE_Y]),
  bitcast<f32>(pairState[pairStateOffset + BASELINE_Z])
);
// Evaluate the Euclidean norm after scaling the baseline components into [-1, 1].
let baselineScale = maximumComponentMagnitude(baseline);
let scaledBaseline = baseline / baselineScale;
let scaledLength = length(scaledBaseline);
let baselineLength = baselineScale * scaledLength;
let halfBaseline = (0.5 * scaledBaseline) / scaledLength;
let result = solveNormalizedDlt(left, right, leftPixel, rightPixel, halfBaseline);
if (result.iterationLimitReached) {
  // Keep the approximate XYZ and camera diagnostics, but exclude this row from the seed.
  diagnostics[destination + 3u] = 1.0;
  atomicOr(&iterationLimit[iterationLimitOffset], 1u);
}
if (!finiteTriangulationVector(result.point)) { return; }
// Reconstruct world XYZ from a point centered between the cameras, in baseline units.
let worldPoint = leftCenter + (halfBaseline + result.point) * baselineLength;
if (!finiteTriangulationVector(worldPoint)) { return; }${K}`,me=`
${R}
${z}
${T}
const DIAGNOSTIC_WORDS = 9u;

fn pixelResidual(camera: TriangulationCamera, position: vec3<f32>, pixel: vec2<f32>) -> f32 {
  let missing = getNaN();
  if (!finiteTriangulationVector(position) || position.z == 0.0) { return missing; }
  let normalizedPixel = position.xy / position.z;
  let projected = camera.focalLength * normalizedPixel +
    vec2<f32>(camera.skew * normalizedPixel.y, 0.0) + camera.opticalCenter;
  let difference = projected - pixel;
  if (!isFiniteValue(difference.x) || !isFiniteValue(difference.y)) { return missing; }
  let scale = max(abs(difference.x), abs(difference.y));
  if (scale == 0.0) { return 0.0; }
  let residual = length(difference / scale) * scale;
  return select(missing, residual, isFiniteValue(residual));
}
`,he=`
validity[validityOffset + index] = 0u;
if (pairState[pairStateOffset + PAIR_READY] == 0u) { return; }
let destination = diagnosticsOffset + DIAGNOSTIC_WORDS * index;
// A separate dispatch reloads the same float32 coordinates the graph will publish. The
// camera-space tests include any precision loss from storing the reconstructed world coordinates.
let worldPoint = vec3<f32>(
  diagnostics[destination], diagnostics[destination + 1u], diagnostics[destination + 2u]
);
if (!finiteTriangulationVector(worldPoint)) { return; }

let observation = observationsOffset + index * 4u;
let leftPixel = vec2<f32>(observations[observation], observations[observation + 1u]);
let rightPixel = vec2<f32>(observations[observation + 2u], observations[observation + 3u]);
let left = loadTriangulationCamera(pairState[pairStateOffset + LEFT_CAMERA]);
let right = loadTriangulationCamera(pairState[pairStateOffset + RIGHT_CAMERA]);
let leftPosition = left.rotation * worldPoint + left.translation;
let rightPosition = right.rotation * worldPoint + right.translation;
let leftResidual = pixelResidual(left, leftPosition, leftPixel);
let rightResidual = pixelResidual(right, rightPosition, rightPixel);
let missing = getNaN();
diagnostics[destination + 4u] = select(missing, leftPosition.z, isFiniteValue(leftPosition.z));
diagnostics[destination + 5u] = select(missing, rightPosition.z, isFiniteValue(rightPosition.z));
diagnostics[destination + 7u] = leftResidual;
diagnostics[destination + 8u] = rightResidual;

let ids = featureIdsOffset + index * 2u;
let maximumResidual = parameters[parametersOffset + 1u];
let keep = diagnostics[destination + 3u] == 0.0 &&
  featureIds[ids] != MISSING_ROW && featureIds[ids + 1u] != MISSING_ROW &&
  leftPosition.z > 0.0 && rightPosition.z > 0.0 &&
  diagnostics[destination + 6u] >= parameters[parametersOffset] &&
  isFiniteValue(leftResidual) && isFiniteValue(rightResidual) &&
  leftResidual <= maximumResidual && rightResidual <= maximumResidual;
validity[validityOffset + index] = select(0u, 1u, keep);
`;function ge(e,t){let{id:r,cameraCount:i,pairCount:a,matchCount:o,capacity:s,method:c,maximumIterations:l,inputPorts:u,outputPorts:d}=t,f=c===`dlt`,{intrinsics:p,extrinsics:m,pairs:h,mask:g,observations:_,featureIds:b,parameters:x}=u,S=[],C=(t,n)=>{S.push(te(e,{...n,id:`${r}-${t}`,operation:`GPUTwoViewTriangulation`}))},w=ee,T=(e,t)=>({...w(e,t),type:`u32`}),E=(e,t)=>({...w(e,t,`read_write`),type:`u32`}),D=Math.max(1,a),O=n(e,`${r}-candidates`,`uint32`,D),k=n(e,`${r}-winner`,`uint32`,1);C(`mark-accepted-pairs`,{invocationCount:D,bindings:[w(`pairMask`,g),w(`candidates`,O,`read_write`)],declarations:`override PAIR_COUNT: u32;`,constants:{PAIR_COUNT:a},body:`
var candidate = 0xffffffffu;
if (index < PAIR_COUNT && pairMask[pairMaskOffset + index] != 0u) {
  candidate = index;
}
candidates[candidatesOffset + index] = candidate;`}),S.push(...new v({id:`${r}-first-accepted-pair`,input:O,output:k,operation:`min`}).getCommandNodes(e));let A=n(e,`${r}-pair-state`,`uint32`,8);C(`prepare-pair`,{invocationCount:1,bindings:[w(`winner`,k),w(`pairs`,h),w(`intrinsics`,p),w(`extrinsics`,m),w(`parameters`,x),w(`pairState`,A,`read_write`),w(`pairRow`,d[`output.cameraPair.pairRow`],`read_write`),w(`cameraRows`,d[`output.cameraPair.cameraRows`],`read_write`)],declarations:V,constants:{CAMERA_COUNT:i,MATCH_COUNT:o,USE_DLT:Number(f)},body:H}),C(`publish-camera-words`,{invocationCount:24,bindings:[w(`pairState`,A),T(`sourceIntrinsics`,p),T(`sourceExtrinsics`,m),E(`destinationIntrinsics`,d[`output.cameraPair.intrinsics`]),E(`destinationExtrinsics`,d[`output.cameraPair.extrinsics`])],declarations:R,body:`
let cameraSide = index / EXTRINSIC_WORDS;
let word = index % EXTRINSIC_WORDS;
let cameraRow = pairState[pairStateOffset + cameraSide];
var extrinsicWord = MISSING_FLOAT_WORD;
if (cameraRow != MISSING_ROW) {
  extrinsicWord = sourceExtrinsics[sourceExtrinsicsOffset + cameraRow * EXTRINSIC_WORDS + word];
}
destinationExtrinsics[destinationExtrinsicsOffset + index] = extrinsicWord;
if (word < INTRINSIC_WORDS) {
  var intrinsicWord = MISSING_FLOAT_WORD;
  if (cameraRow != MISSING_ROW) {
    intrinsicWord = sourceIntrinsics[sourceIntrinsicsOffset + cameraRow * INTRINSIC_WORDS + word];
  }
  destinationIntrinsics[destinationIntrinsicsOffset + cameraSide * INTRINSIC_WORDS + word] =
    intrinsicWord;
}`});let j=d[`output.validity`],M=o>0?n(e,`${r}-seed-offsets`,`uint32`,o):void 0,N=f&&M?n(e,`${r}-internal-iteration-limit`,`uint32`,1):void 0,P=N?`iterationLimit[iterationLimitOffset]`:`0u`;if(N&&S.push(ne(e,{id:`${r}-clear-iteration-limit`,operation:`GPUTwoViewTriangulation`,view:N,type:`u32`,value:`0u`})),M){let t=n(e,`${r}-diagnostics`,`float32`,o*9);C(`triangulate`,{invocationCount:o,bindings:[w(`pairState`,A),w(`intrinsics`,p),w(`extrinsics`,m),w(`observations`,_),w(`diagnostics`,t,`read_write`),...N?[w(`iterationLimit`,N,`atomic`)]:[]],declarations:f?ue+le:W,constants:f?{MAXIMUM_ITERATIONS:l}:void 0,body:f?pe:fe}),C(`evaluate-reprojection`,{invocationCount:o,bindings:[w(`pairState`,A),w(`intrinsics`,p),w(`extrinsics`,m),w(`observations`,_),w(`featureIds`,b),w(`parameters`,x),w(`diagnostics`,t,`read_write`),w(`validity`,j,`read_write`)],declarations:me,body:he}),C(`publish-diagnostics`,{invocationCount:o,bindings:[w(`diagnostics`,t),w(`points`,d[`output.points`],`read_write`),w(`depths`,d[`output.depths`],`read_write`),w(`parallax`,d[`output.parallax`],`read_write`),w(`reprojectionResiduals`,d[`output.reprojectionResiduals`],`read_write`)],body:`
let source = diagnosticsOffset + index * 9u;
let point = pointsOffset + index * 4u;
points[point] = diagnostics[source];
points[point + 1u] = diagnostics[source + 1u];
points[point + 2u] = diagnostics[source + 2u];
points[point + 3u] = 0.0;
let depth = depthsOffset + index * 2u;
depths[depth] = diagnostics[source + 4u];
depths[depth + 1u] = diagnostics[source + 5u];
parallax[parallaxOffset + index] = diagnostics[source + 6u];
let residual = reprojectionResidualsOffset + index * 2u;
reprojectionResiduals[residual] = diagnostics[source + 7u];
reprojectionResiduals[residual + 1u] = diagnostics[source + 8u];`}),S.push(...new y({id:`${r}-scan-seeds`,input:j,output:M,mode:`exclusive`}).getCommandNodes(e)),s>0&&C(`scatter-seeds`,{invocationCount:o,bindings:[w(`validity`,j),w(`offsets`,M),w(`points`,d[`output.points`]),w(`featureIds`,b),w(`ids`,d[`output.seed.ids`],`read_write`),w(`seedPoints`,d[`output.seed.points`],`read_write`),w(`sourceFeatureIds`,d[`output.seed.sourceFeatureIds`],`read_write`)],declarations:`override CAPACITY: u32;`,constants:{CAPACITY:s},body:`
if (validity[validityOffset + index] == 0u) { return; }
let slot = offsets[offsetsOffset + index];
if (slot >= CAPACITY) { return; }
ids[idsOffset + slot] = index;
let point = pointsOffset + index * 4u;
let seedPoint = seedPointsOffset + slot * 4u;
seedPoints[seedPoint] = points[point];
seedPoints[seedPoint + 1u] = points[point + 1u];
seedPoints[seedPoint + 2u] = points[point + 2u];
seedPoints[seedPoint + 3u] = points[point + 3u];
let source = featureIdsOffset + index * 2u;
let destination = sourceFeatureIdsOffset + slot * 2u;
sourceFeatureIds[destination] = featureIds[source];
sourceFeatureIds[destination + 1u] = featureIds[source + 1u];`})}C(`publish-seed-status`,{invocationCount:1,bindings:[w(`pairState`,A),...M?[w(`offsets`,M),w(`validity`,j)]:[],...N?[w(`iterationLimit`,N)]:[],w(`count`,d[`output.seed.status.count`],`read_write`),w(`requiredCount`,d[`output.seed.status.requiredCount`],`read_write`),w(`overflow`,d[`output.seed.status.overflow`],`read_write`),w(`complete`,d[`output.seed.status.complete`],`read_write`)],declarations:`${R}
override CAPACITY: u32;${M?`
override LAST_MATCH: u32;`:``}`,constants:M?{LAST_MATCH:o-1,CAPACITY:s}:{CAPACITY:s},body:`
let required = ${M?`offsets[offsetsOffset + LAST_MATCH] + validity[validityOffset + LAST_MATCH]`:`0u`};
let limitReached = ${P};
count[countOffset] = min(required, CAPACITY);
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = select(0u, 1u, required > CAPACITY);
complete[completeOffset] = select(
  0u, 1u, pairState[pairStateOffset + PAIR_READY] != 0u && required <= CAPACITY && limitReached == 0u
);`});let F=d[`output.seed.status.iterationLimitReached`],I=d[`output.seed.status.converged`];if(F||I){let e=f&&!!I,t=e?`select(0u, 1u, pairState[pairStateOffset + PAIR_READY] != 0u && limitReached == 0u)`:`0u`;C(`publish-iteration-status`,{invocationCount:1,bindings:[...N?[w(`iterationLimit`,N)]:[],...e?[w(`pairState`,A)]:[],...F?[w(`iterationLimitReached`,F,`read_write`)]:[],...I?[w(`converged`,I,`read_write`)]:[]],declarations:e?R:void 0,body:`
let limitReached = ${P};
${F?`iterationLimitReached[iterationLimitReachedOffset] = limitReached;`:``}
${I?`converged[convergedOffset] = ${t};`:``}`})}return S}var _e=[`count`,`requiredCount`,`overflow`,`complete`,`converged`,`iterationLimitReached`],ve=32,q=256,J=class{id;estimatedCommandNodeCount=ve;plan;constructor(e){this.plan=xe(e),this.id=this.plan.id,h(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,inputPorts:i,outputPorts:a,pairCount:o,matchCount:c}=this.plan,u={...i,...a};s(e,n,u);let f=e.device;t(n,f.type===`webgpu`,`graph.device must support WebGPU compute`);let p=f.limits;for(let[e,i]of Object.entries(u)){let a=r(i)*Uint32Array.BYTES_PER_ELEMENT;t(n,(i.byteOffset-a)%p.minStorageBufferOffsetAlignment===0,`${e} binding offset must be a multiple of ${p.minStorageBufferOffsetAlignment}`)}let m=Math.max(Math.max(1,c)*9,Math.max(1,o),8)*Uint32Array.BYTES_PER_ELEMENT;return l(f,n,`scratch`,m,`reduce matchCount or pairCount`),d(n,`scratch byteLength`,m,p.maxBufferSize,`maxBufferSize`),d(n,`storage bindings`,8,p.maxStorageBuffersPerShaderStage),d(n,`bindings per group`,8,p.maxBindingsPerBindGroup),d(n,`workgroup storage bytes`,3*q*Uint32Array.BYTES_PER_ELEMENT,p.maxComputeWorkgroupStorageSize),d(n,`workgroupSize.x`,q,p.maxComputeWorkgroupSizeX),d(n,`workgroup invocations`,q,p.maxComputeInvocationsPerWorkgroup),d(n,`dispatch workgroups`,Math.ceil(Math.max(1,o,c)/q),Math.min(p.maxComputeWorkgroupsPerDimension**3,2**53-1),`maxComputeWorkgroupsPerDimension cubed`),ge(e,this.plan)}};function ye(e){let{id:n=A,cameraCount:r,pairCount:a,matchCount:s,capacity:c,spatialContext:l,method:u=`midpoint`,maximumIterations:d=12}=i(e,[`id`,`cameraCount`,`pairCount`,`matchCount`,`capacity`,`spatialContext`,`method`,`maximumIterations`]);return t(n,u===`midpoint`||u===`dlt`,`method must be 'midpoint' or 'dlt'`),p(n,`cameraCount`,r,0,N),p(n,`pairCount`,a,0,M),p(n,`matchCount`,s,0,j),p(n,`capacity`,c,0,j),p(n,`maximumIterations`,d,0,12),{id:n,cameraCount:r,pairCount:a,matchCount:s,capacity:c,method:u,maximumIterations:d,spatialContext:o(`${n} spatialContext`,l,{coordinateSpaces:[`planar`],metrics:[`native`]})}}function be(e,n,r){t(e,!!n,`output must supply diagnostics, cameraPair and seed`);let o=i(n,[`points`,`depths`,`parallax`,`reprojectionResiduals`,`validity`,`cameraPair`,`seed`]);t(e,!!o.cameraPair,`output.cameraPair must supply camera destinations`),t(e,!!o.seed,`output.seed must supply compact seed destinations`);let s=i(o.cameraPair,[`pairRow`,`cameraRows`,`intrinsics`,`extrinsics`]),c=i(o.seed,[`ids`,`points`,`sourceFeatureIds`,`status`]);t(e,c.status!==null&&typeof c.status==`object`,`output.seed.status must supply count, requiredCount, overflow and complete`);let l=a(e,c.status,_e,`output.seed.status`,r);return{...o,cameraPair:s,seed:{...c,status:l}}}function xe(e){let t=ye(e),{id:n,cameraCount:r,pairCount:a,matchCount:o,capacity:s}=t,{output:l,...u}=i(e,[`intrinsics`,`extrinsics`,`pairs`,`mask`,`observations`,`featureIds`,`parameters`,`output`]),d=be(n,l,`views`),p={intrinsics:Y(n,`intrinsics`,u.intrinsics,`float32`,r*9),extrinsics:Y(n,`extrinsics`,u.extrinsics,`float32`,r*12),pairs:Y(n,`pairs`,u.pairs,`uint32x4`,a),mask:Y(n,`mask`,u.mask,`uint32`,a),observations:Y(n,`observations`,u.observations,`float32x4`,o),featureIds:Y(n,`featureIds`,u.featureIds,`uint32x2`,o),parameters:Y(n,`parameters`,u.parameters,`float32`,2)},m=d.cameraPair,h=d.seed,_=h.status,v={"output.points":Y(n,`output.points`,d.points,`float32x4`,o),"output.depths":Y(n,`output.depths`,d.depths,`float32x2`,o),"output.parallax":Y(n,`output.parallax`,d.parallax,`float32`,o),"output.reprojectionResiduals":Y(n,`output.reprojectionResiduals`,d.reprojectionResiduals,`float32x2`,o),"output.validity":Y(n,`output.validity`,d.validity,`uint32`,o),"output.cameraPair.pairRow":Y(n,`output.cameraPair.pairRow`,m.pairRow,`uint32`,1),"output.cameraPair.cameraRows":Y(n,`output.cameraPair.cameraRows`,m.cameraRows,`uint32x2`,1),"output.cameraPair.intrinsics":Y(n,`output.cameraPair.intrinsics`,m.intrinsics,`float32`,18),"output.cameraPair.extrinsics":Y(n,`output.cameraPair.extrinsics`,m.extrinsics,`float32`,24),"output.seed.ids":Y(n,`output.seed.ids`,h.ids,`uint32`,s),"output.seed.points":Y(n,`output.seed.points`,h.points,`float32x4`,s),"output.seed.sourceFeatureIds":Y(n,`output.seed.sourceFeatureIds`,h.sourceFeatureIds,`uint32x2`,s),"output.seed.status.count":Y(n,`output.seed.status.count`,_.count,`uint32`,1),"output.seed.status.requiredCount":Y(n,`output.seed.status.requiredCount`,_.requiredCount,`uint32`,1),"output.seed.status.overflow":Y(n,`output.seed.status.overflow`,_.overflow,`uint32`,1),"output.seed.status.complete":Y(n,`output.seed.status.complete`,_.complete,`uint32`,1),..._.converged===void 0?{}:{"output.seed.status.converged":Y(n,`output.seed.status.converged`,_.converged,`uint32`,1)},..._.iterationLimitReached===void 0?{}:{"output.seed.status.iterationLimitReached":Y(n,`output.seed.status.iterationLimitReached`,_.iterationLimitReached,`uint32`,1)}};g(n,v,p),c(n,v,{strictAlignedBindings:!0});let y={"output.validity":v[`output.validity`]};return o>0&&f(n,{"output.seed.status.count":v[`output.seed.status.count`],"output.seed.status.requiredCount":v[`output.seed.status.requiredCount`],"output.seed.status.overflow":v[`output.seed.status.overflow`],"output.seed.status.complete":v[`output.seed.status.complete`]},y),o>0&&s>0&&f(n,{"output.seed.ids":v[`output.seed.ids`],"output.seed.points":v[`output.seed.points`],"output.seed.sourceFeatureIds":v[`output.seed.sourceFeatureIds`]},{...y,"output.points":v[`output.points`]}),{...t,inputPorts:p,outputPorts:v}}function Y(n,r,i,a,o){return m(i,[a],`${n} ${r}`,n),u(n,r,i,o),t(n,(i.buffer.usage&e.STORAGE)!==0,`${r} buffer usage must include Buffer.STORAGE`),d(n,`${r} byte range end`,i.byteOffset+Math.max(1,i.length)*i.rowByteLength,i.buffer.byteLength,`buffer byteLength (including one binding row for empty views)`),i}var X=.55,Z=100,Q=.135,Se=.058,$=.23,Ce=E({parameters:k,caption:`Synthetic pinhole stereo in X–Z. Bright dots are the GPU’s compact sparse seed.`,createInputs:({world:e})=>{let t=[];for(let e=0;e<5;e++){let n=2.4+e*2.3;for(let r=0;r<6;r++){let i=(r-2.5)*.95+e%2*.18,a=(r+2*e)%6*1.7;t.push((i+X)/n*Z,0,(i-X)/n*Z,a)}}t.push(0,0,0,0),t.push(X/-2*Z,0,X/2*Z,0);let n=t.length/4,r=[Z,0,0,0,Z,0,0,0,1];return{world:e,matchCount:n,observations:Float32Array.from(t),featureIds:Uint32Array.from({length:n*2},(e,t)=>100+t),intrinsics:Float32Array.of(...r,...r),extrinsics:Float32Array.of(1,0,0,X,0,1,0,0,0,0,1,0,1,0,0,-.55,0,1,0,0,0,0,1,0)}},build(e,t){let{matchCount:n,world:r}=t,i=e.allocate(`thresholds`,`float32`,2),a=e.allocate(`midpoints`,`float32x4`,n),o=e.allocate(`seed-points`,`float32x4`,n),s=e.allocate(`seed-count`,`uint32`,1);e.graph.add(new J({cameraCount:2,pairCount:1,matchCount:n,capacity:n,intrinsics:e.upload(`intrinsics`,`float32`,t.intrinsics).view,extrinsics:e.upload(`extrinsics`,`float32`,t.extrinsics).view,pairs:e.upload(`pairs`,`uint32x4`,Uint32Array.of(0,1,0,n)).view,mask:e.upload(`mask`,`uint32`,Uint32Array.of(1)).view,observations:e.upload(`observations`,`float32x4`,t.observations).view,featureIds:e.upload(`feature-ids`,`uint32x2`,t.featureIds).view,parameters:i.view,output:{points:a.view,depths:e.allocate(`depths`,`float32x2`,n).view,parallax:e.allocate(`parallax`,`float32`,n).view,reprojectionResiduals:e.allocate(`residuals`,`float32x2`,n).view,validity:e.allocate(`validity`,`uint32`,n).view,cameraPair:{pairRow:e.allocate(`pair-row`,`uint32`,1).view,cameraRows:e.allocate(`camera-rows`,`uint32x2`,1).view,intrinsics:e.allocate(`selected-intrinsics`,`float32`,18).view,extrinsics:e.allocate(`selected-extrinsics`,`float32`,24).view},seed:{ids:e.allocate(`seed-ids`,`uint32`,n).view,points:o.view,sourceFeatureIds:e.allocate(`seed-feature-ids`,`uint32x2`,n).view,status:{count:s.view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}}}));function c(t,i,a){let o=e.allocate(t,`float32x2`,n);return O(e,{id:`${t}-project`,invocationCount:n,bindings:[{name:`sourcePoints`,buffer:i,access:`read`},{name:`positions`,buffer:o,access:`read_write`},...a?[{name:`seedCount`,buffer:s,access:`read`}]:[]],body:`
let destination = positionsOffset + index * 2u;
positions[destination] = -2.0;
positions[destination + 1u] = -2.0;
${a?`if (index >= seedCount[seedCountOffset]) { return; }`:``}
let sourceRow = sourcePointsOffset + index * 4u;
let horizontal = sourcePoints[sourceRow];
let depth = sourcePoints[sourceRow + 2u];
if ((bitcast<u32>(horizontal) & 0x7f800000u) == 0x7f800000u ||
    (bitcast<u32>(depth) & 0x7f800000u) == 0x7f800000u) { return; }
positions[destination] = ${r.width.toFixed(6)} * (0.5 + ${Q} * horizontal);
positions[destination + 1u] = ${$} + ${Se} * depth;`}),o}let l=c(`display-midpoints`,a,!1),u=c(`display-seed`,o,!0),d=r.width*(.5-Q*X),f=r.width*.57425,p=Float32Array.of(d,$,f,$);return{outputs:{midpoints:l,seed:u,cameras:e.upload(`camera-positions`,`float32x2`,p),baseline:e.upload(`baseline`,`float32x4`,p)},update:e=>i.write(ce({minimumParallax:e.minimumParallax*Math.PI/180,maximumReprojectionResidual:e.maximumReprojectionResidual}))}},interaction:D(k,{kind:`pad`,hint:`adjust seed thresholds`,x:`minimumParallax`,y:`maximumReprojectionResidual`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Parallax ≥ ${e.minimumParallax}° · error ≤ ${e.maximumReprojectionResidual} px`})}),draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.baseline},{layer:`dots`,context:!0,positions:e.cameras,radius:4.5},{layer:`dots`,positions:e.midpoints,radius:2.7,alpha:.42},{layer:`dots`,positions:e.seed,radius:3.7}]});export{Ce as default};