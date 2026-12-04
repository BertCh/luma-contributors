import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,I as n,_ as r,j as i,v as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as c,t as l}from"./sorted-segment-sums-CXGMYNg_.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{d,l as f,n as p}from"./construction-snapshot-DoJVhTks.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as h,r as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{d as v,o as ee,s as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as y}from"./counter-random-stream-kernels-8i3rYjhA.js";import{n as b}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{n as ne}from"./dense-solve-wgsl-TACaV1qx.js";import{n as x}from"./define-run-CmSjKmXo.js";import{a as S}from"./pointer-overlay-BrluZLp7.js";import{gg as C}from"./entry-preview-BpX85BBF.js";var w=`absolute-pose-consensus`,T=4294967295,re=Math.fround(34028234663852886e22*(1-2**-18)),E=Math.floor(T/8960)*256;function ie(e){r(w,`correspondenceCount`,e,1,E);let t=Float32Array.of(Math.min(2**63,Math.sqrt(re/e))),n=new Uint32Array(t.buffer),i=()=>t[0]<=2**63&&Math.fround(Math.fround(t[0]**2)*Math.fround(e))<=re;if(i())do n[0]++;while(i());for(;!i();)n[0]--;return t[0]}function D(t,n,i=new Uint32Array(11)){let a=w;O(a,t);let{inlierThreshold:o,seed:c=0,scenario:l=0,tolerance:u=1e-5,camera:d}=n,[f,p]=n.focalScaleRange??[.2,5];r(a,`seed`,c,0,4294967295),r(a,`scenario`,l,0,4294967295),s(a,`tolerance`,u,2**-126,1);let m=ie(n.correspondenceCount??E);s(a,`inlierThreshold`,o,2**-62,m),e(a,t===`rigid`||d!=null,`camera must supply pixel intrinsics in p3p or dlt mode`);let{focalLengthX:h,focalLengthY:g,principalPointX:_,principalPointY:v}=d??{focalLengthX:1,focalLengthY:1,principalPointX:0,principalPointY:0};s(a,`camera.focalLengthX`,h,2**-126,2**127),s(a,`camera.focalLengthY`,g,2**-126,2**127),s(a,`camera.principalPointX`,_,-(2**127),2**127),s(a,`camera.principalPointY`,v,-(2**127),2**127),s(a,`focalScaleRange[0]`,f,2**-126,2**127),s(a,`focalScaleRange[1]`,p,2**-126,2**127),e(a,f<=p,`focalScaleRange must be ordered [minimum, maximum]`),e(a,i.length>=11,`target.length must be at least 11`);let ee=new Float32Array([o,u,h,g,_,v,f,p,0,0,0]);return i.set(new Uint32Array(ee.buffer)),i[8]=c,i[9]=l,i[10]=ae(t),i}function O(t,n){e(t,n===`p3p`||n===`dlt`||n===`rigid`,`mode must be p3p, dlt or rigid`)}function ae(e){return e===`p3p`?1:e===`dlt`?2:3}function oe(e){return e===1?1:Math.floor(e/2)}var se=`
${h}
${g}

struct PoseModel {
  rotation: mat3x3f,
  translation: vec3f,
  focalScale: f32,
}

fn finitePosePoint(point: vec3f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z);
}

fn maxAbsPosePoint(point: vec3f) -> f32 {
  let magnitude = abs(point);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn makePose(rotation: mat3x3f, translation: vec3f, focalScale: f32) -> PoseModel {
  if (!finitePosePoint(rotation[0]) || !finitePosePoint(rotation[1]) || !finitePosePoint(rotation[2]) ||
      !finitePosePoint(translation) || !isFiniteValue(focalScale) || !(focalScale > 0.0)) { return PoseModel(); }
  return PoseModel(rotation, translation, focalScale);
}

fn packPoseComponent(model: PoseModel, component: u32) -> f32 {
  if (model.focalScale == 0.0) { return getNaN(); }
  if (component == 12u) { return model.focalScale; }
  let row = component / 4u;
  let column = component % 4u;
  if (column == 3u) { return model.translation[row]; }
  return model.rotation[column][row];
}

const CURRENT_MODEL = 0u;
const TRIAL_MODEL = 1u;
const ANCHOR_MODEL = 2u;
const INCUMBENT_MODEL = 3u;

const ITERATION = 0u;
const PHASE = 1u;
const INLIER_COUNT = 2u;
const TRUNCATED_COST = 3u;
const DAMPING = 4u;
const STEP = 5u;
const INCUMBENT_COUNT = 6u;
const INCUMBENT_COST = 7u;
const COMMIT_ROUND = 8u;

const LOCAL_PHASE = 0u;
const FINAL_PHASE = 1u;
const CONVERGED_PHASE = 2u;
const INVALID_PHASE = 3u;
`,ce=`
struct PoseParameters {
  thresholdSquared: f32,
  tolerance: f32,
  focalLength: vec2f,
  principalPoint: vec2f,
  focalScaleRange: vec2f,
  seed: u32,
  scenario: u32,
  valid: bool,
}

fn usableFocalScale(camera: PoseParameters, scale: f32) -> bool {
  let focal = camera.focalLength * scale;
  return scale >= camera.focalScaleRange.x && scale <= camera.focalScaleRange.y &&
    all(focal > vec2f(0.0)) && isFiniteValue(focal.x) && isFiniteValue(focal.y);
}

fn readPoseParameters() -> PoseParameters {
  let threshold = bitcast<f32>(parameters[parametersOffset]);
  let tolerance = bitcast<f32>(parameters[parametersOffset + 1u]);
  let focalLength = vec2f(bitcast<f32>(parameters[parametersOffset + 2u]), bitcast<f32>(parameters[parametersOffset + 3u]));
  let principalPoint = vec2f(bitcast<f32>(parameters[parametersOffset + 4u]), bitcast<f32>(parameters[parametersOffset + 5u]));
  let focalScaleRange = vec2f(bitcast<f32>(parameters[parametersOffset + 6u]), bitcast<f32>(parameters[parametersOffset + 7u]));
  let squared = threshold * threshold;
  let valid = isFiniteValue(threshold) && isFiniteValue(tolerance) && parameters[parametersOffset + 10u] == MODE &&
    threshold >= 0x1p-62 && threshold <= 0x1p63 && squared * f32(ROW_COUNT) <= ${re} &&
    tolerance >= 0x1p-126 && tolerance <= 1.0 &&
    (MODE == 3u || (
      focalLength.x >= 0x1p-126 && focalLength.y >= 0x1p-126 &&
      isFiniteValue(focalLength.x) && isFiniteValue(focalLength.y) &&
      isFiniteValue(principalPoint.x) && isFiniteValue(principalPoint.y) &&
      (MODE != 2u || (focalScaleRange.x >= 0x1p-126 && focalScaleRange.x <= focalScaleRange.y &&
       isFiniteValue(focalScaleRange.y)))
    ));
  return PoseParameters(squared, tolerance, focalLength, principalPoint, focalScaleRange,
    parameters[parametersOffset + 8u], parameters[parametersOffset + 9u], valid);
}
`;function le(e,t){return`
struct PoseCorrespondence {
  sourcePoint: vec3f,
  targetPoint: vec3f,
  eligible: bool,
}

fn readPoseCorrespondence(row: u32) -> PoseCorrespondence {
  let sourceStart = sourcePointsOffset + row * 3u;
  let targetStart = targetPointsOffset + row * ${e}u;
  let sourcePoint = vec3f(sourcePoints[sourceStart], sourcePoints[sourceStart + 1u], sourcePoints[sourceStart + 2u]);
  let targetPoint = vec3f(targetPoints[targetStart], targetPoints[targetStart + 1u],
    ${e===3?`targetPoints[targetStart + 2u]`:`0.0`});
  let eligible = finitePosePoint(sourcePoint) && finitePosePoint(targetPoint) ${t?`&& mask[maskOffset + row] != 0u`:``};
  return PoseCorrespondence(sourcePoint, targetPoint, eligible);
}

fn isPoseInlier(error: f32, thresholdSquared: f32) -> bool {
  return isFiniteValue(error) && error < thresholdSquared;
}

struct PosePixelResidual {
  difference: vec2f,
  projectable: bool,
}

fn getPosePixelResidual(camera: PoseParameters, pose: PoseModel, point: vec3f, targetPoint: vec2f) -> PosePixelResidual {
  if (!finitePosePoint(point) || !(point.z > 0.0)) { return PosePixelResidual(); }
  let projection = (point.xy / point.z) * (camera.focalLength * pose.focalScale);
  let difference = projection - (targetPoint - camera.principalPoint);
  return PosePixelResidual(difference, isFiniteValue(difference.x) && isFiniteValue(difference.y));
}

fn getPoseSquaredError(camera: PoseParameters, pose: PoseModel, correspondenceRow: PoseCorrespondence) -> f32 {
  let point = pose.rotation * correspondenceRow.sourcePoint + pose.translation;
  if (MODE == 3u) {
    let residual = point - correspondenceRow.targetPoint;
    return dot(residual, residual);
  }
  let residual = getPosePixelResidual(camera, pose, point, correspondenceRow.targetPoint.xy);
  if (!residual.projectable) { return getNaN(); }
  return dot(residual.difference, residual.difference);
}
`}function k(e,t=!1){let n=e[0].toUpperCase()+e.slice(1);return`
fn read${n}(modelIndex: u32) -> PoseModel {
  let start = ${e}Offset + modelIndex * 16u;
  let rotation = mat3x3f(
    vec3f(${e}[start], ${e}[start + 4u], ${e}[start + 8u]),
    vec3f(${e}[start + 1u], ${e}[start + 5u], ${e}[start + 9u]),
    vec3f(${e}[start + 2u], ${e}[start + 6u], ${e}[start + 10u])
  );
  return PoseModel(rotation, vec3f(${e}[start + 3u], ${e}[start + 7u], ${e}[start + 11u]), ${e}[start + 12u]);
}
${t?`
fn write${n}(modelIndex: u32, model: PoseModel) {
  let start = ${e}Offset + modelIndex * 16u;
  for (var component = 0u; component < 12u; component++) {
    let row = component / 4u;
    let column = component % 4u;
    var value = model.translation[row];
    if (column < 3u) { value = model.rotation[column][row]; }
    ${e}[start + component] = value;
  }
  ${e}[start + 12u] = model.focalScale;
}
`:``}
`}var ue=`
fn poseCauchyLoss(residual: f32, scale: f32) -> f32 {
  let magnitude = abs(residual);
  // Taking logarithms of magnitudes keeps this finite even when the residual square overflows.
  if (magnitude > scale) {
    let inverseRatio = scale / magnitude;
    return 2.0 * (log(magnitude) - log(scale)) + log(1.0 + inverseRatio * inverseRatio);
  }
  let scaled = magnitude / scale;
  let ratio = scaled * scaled;
  if (ratio < 1e-4) { return ratio * (1.0 - 0.5 * ratio); }
  return log(1.0 + ratio);
}

fn poseTruncatedLoss(residual: vec2f, threshold: f32) -> f32 {
  let scaled = clamp(residual / threshold, vec2f(-1.0), vec2f(1.0));
  return dot(scaled, scaled);
}

fn poseCostBetter(first: vec2u, second: vec2u) -> bool {
  return first.y < second.y || (first.y == second.y && first.x > second.x);
}
`,de=`
var<workgroup> poseCounts: array<u32, 64>;
var<workgroup> poseCosts: array<vec3f, 64>;
var<workgroup> poseInvalidProjections: array<u32, 64>;

fn sumPoseScore(lane: u32, count: u32, costs: vec3f, invalidProjection: u32) {
  poseCounts[lane] = count;
  poseCosts[lane] = costs;
  poseInvalidProjections[lane] = invalidProjection;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      poseCounts[lane] += poseCounts[lane + stride];
      poseCosts[lane] += poseCosts[lane + stride];
      poseInvalidProjections[lane] |= poseInvalidProjections[lane + stride];
    }
    workgroupBarrier();
  }
}
`,fe=`
${l}

fn sumPoseStatistic(localInvocationIndex: u32, partialSum: f32) {
  ${c()}
}
`,pe=`
${l}

fn maxPoseStatistic(localInvocationIndex: u32, partialSum: f32) {
  ${c(`max`)}
}
`,A=4,j=`
${b(A)}

struct HornRotation {
  rotation: mat3x3f,
  valid: bool,
}

// covariance[column][row] = sum(source[row] * target[column]).
fn hornRotation(covariance: mat3x3f) -> HornRotation {
  let xx = covariance[0][0];
  let xy = covariance[1][0];
  let xz = covariance[2][0];
  let yx = covariance[0][1];
  let yy = covariance[1][1];
  let yz = covariance[2][1];
  let zx = covariance[0][2];
  let zy = covariance[1][2];
  let zz = covariance[2][2];
  var matrix = array<f32, ${A**2}>(
    xx + yy + zz, 0.0, 0.0, 0.0,
    yz - zy, xx - yy - zz, 0.0, 0.0,
    zx - xz, xy + yx, -xx + yy - zz, 0.0,
    xy - yx, zx + xz, yz + zy, -xx - yy + zz
  );
  var vectors: array<f32, ${A**2}>;
  let eigen = getSymmetricEigen_${A}(&matrix, &vectors, ${A}u, 24u, 1e-7);
  let gap = eigen.values[3] - eigen.values[2];
  if (eigen.status != 0u || !(gap > 2e-6 * abs(eigen.values[3]))) {
    return HornRotation(mat3x3f(), false);
  }
  let quaternion = normalize(vec4f(vectors[3], vectors[7], vectors[11], vectors[15]));
  let scalar = quaternion.x;
  let axis = quaternion.yzw;
  let rotation = mat3x3f(
    vec3f(1.0 - 2.0 * dot(axis.yz, axis.yz), 2.0 * (axis.x * axis.y + scalar * axis.z), 2.0 * (axis.x * axis.z - scalar * axis.y)),
    vec3f(2.0 * (axis.y * axis.x - scalar * axis.z), 1.0 - 2.0 * dot(axis.xz, axis.xz), 2.0 * (axis.y * axis.z + scalar * axis.x)),
    vec3f(2.0 * (axis.z * axis.x + scalar * axis.y), 2.0 * (axis.z * axis.y - scalar * axis.x), 1.0 - 2.0 * dot(axis.xy, axis.xy))
  );
  return HornRotation(rotation, true);
}

fn outerProduct(first: vec3f, second: vec3f) -> mat3x3f {
  return mat3x3f(first * second.x, first * second.y, first * second.z);
}

fn poseFromCovariance(covariance: mat3x3f, sourceCenter: vec3f, targetCenter: vec3f) -> PoseModel {
  let solution = hornRotation(covariance);
  if (!solution.valid) { return PoseModel(); }
  return makePose(solution.rotation, targetCenter - solution.rotation * sourceCenter, 1.0);
}
`,M=`
fn fitRigidSample(sourcePoints: array<vec3f, 3>, targetPoints: array<vec3f, 3>) -> PoseModel {
  // Center relative to the first point to avoid losing the local baseline in the mean.
  let sourceSecond = sourcePoints[1] - sourcePoints[0];
  let sourceThird = sourcePoints[2] - sourcePoints[0];
  let targetSecond = targetPoints[1] - targetPoints[0];
  let targetThird = targetPoints[2] - targetPoints[0];
  let sourceScale = max(maxAbsPosePoint(sourceSecond), maxAbsPosePoint(sourceThird));
  let targetScale = max(maxAbsPosePoint(targetSecond), maxAbsPosePoint(targetThird));
  if (!(sourceScale > 0.0 && targetScale > 0.0) ||
      !isFiniteValue(sourceScale) || !isFiniteValue(targetScale)) { return PoseModel(); }
  let sourceMiddle = sourceSecond / sourceScale;
  let sourceLast = sourceThird / sourceScale;
  let targetMiddle = targetSecond / targetScale;
  let targetLast = targetThird / targetScale;
  let sourceMean = (sourceMiddle + sourceLast) / 3.0;
  let targetMean = (targetMiddle + targetLast) / 3.0;
  let covariance = outerProduct(sourceMiddle, targetMiddle) + outerProduct(sourceLast, targetLast) -
    3.0 * outerProduct(sourceMean, targetMean);
  let solution = hornRotation(covariance);
  if (!solution.valid) { return PoseModel(); }
  let translation = (targetPoints[0] - solution.rotation * sourcePoints[0]) +
    (targetMean * targetScale - solution.rotation * (sourceMean * sourceScale));
  return makePose(solution.rotation, translation, 1.0);
}
`,N=`
struct PositiveRoots {
  values: array<f32, 4>,
  count: u32,
}

fn evaluatePosePolynomial(coefficients: array<f32, 5>, degree: u32, value: f32) -> f32 {
  var product = coefficients[degree];
  for (var power = degree; power > 0u; power--) {
    product = fma(product, value, coefficients[power - 1u]);
  }
  return product;
}

fn appendPoseRoot(roots: ptr<function, PositiveRoots>, value: f32) {
  let count = (*roots).count;
  if (count >= 4u || !(value > 0.0) || value > 1.0) { return; }
  if (count > 0u && abs((*roots).values[count - 1u] - value) < 2e-6) { return; }
  (*roots).values[count] = value;
  (*roots).count = count + 1u;
}

// Derivative roots bracket all simple roots. Test interior extrema for repeated roots.
// Solve the polynomial and its reversal on [0, 1] so neither search needs a very large bound.
fn isolatePoseRoots(polynomial: array<f32, 5>) -> PositiveRoots {
  var magnitude = 0.0;
  for (var power = 0u; power < 5u; power++) { magnitude = max(magnitude, abs(polynomial[power])); }
  var roots: PositiveRoots;
  if (!(magnitude > 0.0) || !isFiniteValue(magnitude)) { return roots; }
  var degree = 4u;
  while (degree > 0u && abs(polynomial[degree]) < magnitude * 1e-9) { degree--; }
  if (degree == 0u) { return roots; }
  var coefficients: array<f32, 5>;
  var magnitudes: array<f32, 5>;
  var layers: array<array<f32, 5>, 5>;
  for (var power = 0u; power <= degree; power++) { layers[degree][power] = polynomial[power] / magnitude; }
  for (var level = degree; level > 1u; level--) {
    for (var power = 0u; power < level; power++) {
      layers[level - 1u][power] = f32(power + 1u) * layers[level][power + 1u];
    }
  }
  appendPoseRoot(&roots, -layers[1][0] / layers[1][1]);
  for (var level = 2u; level <= degree; level++) {
    coefficients = layers[level];
    for (var power = 0u; power <= level; power++) { magnitudes[power] = abs(coefficients[power]); }
    var next: PositiveRoots;
    var lower = 0.0;
    var lowerValue = coefficients[0];
    for (var interval = 0u; interval <= roots.count; interval++) {
      var upper = 1.0;
      if (interval < roots.count) { upper = roots.values[interval]; }
      let upperValue = evaluatePosePolynomial(coefficients, level, upper);
      if ((lowerValue < 0.0 && upperValue > 0.0) || (lowerValue > 0.0 && upperValue < 0.0)) {
        var left = lower;
        var right = upper;
        for (var iteration = 0u; iteration < 26u; iteration++) {
          let midpoint = (left + right) * 0.5;
          let value = evaluatePosePolynomial(coefficients, level, midpoint);
          if ((value < 0.0) == (lowerValue < 0.0)) { left = midpoint; } else { right = midpoint; }
        }
        appendPoseRoot(&next, (left + right) * 0.5);
      }
      if (abs(upperValue) <= 2e-7 * evaluatePosePolynomial(magnitudes, level, upper)) { appendPoseRoot(&next, upper); }
      lower = upper;
      lowerValue = upperValue;
    }
    roots = next;
  }
  return roots;
}

fn poseDepthResidual(depth: vec3f, chordSquared: vec3f, sideSquared: vec3f) -> vec3f {
  let difference = depth.yzx - depth.zxy;
  return difference * difference + depth.yzx * depth.zxy * chordSquared - sideSquared;
}

fn polishPoseDepth(initial: vec3f, chordSquared: vec3f, sideSquared: vec3f) -> vec3f {
  var depth = initial;
  // Newton polishing uses the original cosine-law equations with chord lengths to avoid
  // cancellation when the rays are nearly parallel. A bounded line search keeps depths positive.
  for (var iteration = 0u; iteration < 8u; iteration++) {
    let residual = poseDepthResidual(depth, chordSquared, sideSquared);
    let first = 2.0 * (depth.yzx - depth.zxy) + depth.zxy * chordSquared;
    let second = 2.0 * (depth.zxy - depth.yzx) + depth.yzx * chordSquared;
    let columnX = vec3f(0.0, second.y, first.z);
    let columnY = vec3f(first.x, 0.0, second.z);
    let columnZ = vec3f(second.x, first.y, 0.0);
    let determinant = dot(columnX, cross(columnY, columnZ));
    if (abs(determinant) < 1e-12) { break; }
    let step = -vec3f(dot(residual, cross(columnY, columnZ)), dot(columnX, cross(residual, columnZ)),
      dot(columnX, cross(columnY, residual))) / determinant;
    var fraction = 1.0;
    for (var attempt = 0u; attempt < 6u; attempt++) {
      let trial = depth + fraction * step;
      let trialResidual = poseDepthResidual(trial, chordSquared, sideSquared);
      if (all(trial > vec3f(0.0)) && dot(trialResidual, trialResidual) < dot(residual, residual)) {
        depth = trial;
        break;
      }
      fraction *= 0.5;
    }
  }
  return depth;
}

fn fitGrunert(points: array<vec3f, 3>, rays: array<vec3f, 3>) -> array<PoseModel, 4> {
  var result: array<PoseModel, 4>;
  let firstEdge = points[2] - points[1];
  let middleEdge = points[2] - points[0];
  let lastEdge = points[1] - points[0];
  let worldScale = max(maxAbsPosePoint(firstEdge), max(maxAbsPosePoint(middleEdge), maxAbsPosePoint(lastEdge)));
  if (!(worldScale > 0.0) || !isFiniteValue(worldScale)) { return result; }
  let firstSide = firstEdge / worldScale;
  let middleSide = middleEdge / worldScale;
  let lastSide = lastEdge / worldScale;
  let side = vec3f(dot(firstSide, firstSide), dot(middleSide, middleSide), dot(lastSide, lastSide));
  let scale = max(side.x, max(side.y, side.z));
  if (!(min(side.x, min(side.y, side.z)) > 1e-8 * scale)) { return result; }
  let normal = cross(middleSide, lastSide) / scale;
  if (!(dot(normal, normal) > 1e-8)) { return result; }

  let firstChord = rays[1] - rays[2];
  let middleChord = rays[0] - rays[2];
  let lastChord = rays[0] - rays[1];
  let chord = vec3f(dot(firstChord, firstChord), dot(middleChord, middleChord), dot(lastChord, lastChord));
  if (!(min(chord.x, min(chord.y, chord.z)) > 0.0)) { return result; }
  let cosine = vec3f(1.0) - 0.5 * chord;
  let ratio = side / side.y;
  let difference = (side.x - side.z) / side.y;
  // Eliminate the middle depth using offsets of both depth ratios from one. For close rays
  // this keeps the small chord terms explicit instead of subtracting nearly equal quartic terms.
  // With third offset t and middle offset w, M(t) * w = N(t) and
  // w*w + chord.z*w + Q(t) = 0. The quartic is N*(N + chord.z*M) + Q*M*M.
  let denominator = vec2f(chord.x - chord.z, chord.x - 2.0);
  let numerator = vec3f(difference * chord.y - denominator.x, difference * chord.y - chord.x, difference - 1.0);
  let remaining = vec3f(chord.z - ratio.z * chord.y, -ratio.z * chord.y, -ratio.z);
  let denominatorSquared = vec3f(denominator.x * denominator.x, 2.0 * denominator.x * denominator.y,
    denominator.y * denominator.y);
  let mixed = numerator + chord.z * vec3f(denominator, 0.0);
  var polynomial: array<f32, 5>;
  for (var row = 0u; row < 3u; row++) {
    for (var column = 0u; column < 3u; column++) {
      polynomial[row + column] += numerator[row] * mixed[column] + remaining[row] * denominatorSquared[column];
    }
  }
  let positive = isolatePoseRoots(polynomial);
  let negative = isolatePoseRoots(array<f32, 5>(polynomial[0], -polynomial[1], polynomial[2], -polynomial[3], polynomial[4]));
  let inverse = isolatePoseRoots(array<f32, 5>(polynomial[4], polynomial[3], polynomial[2], polynomial[1], polynomial[0]));
  let atZero = abs(polynomial[0]) <= 2e-7 *
    (abs(numerator.x * mixed.x) + abs(remaining.x * denominatorSquared.x));
  let normalized = side / scale;
  let depthScale = sqrt(scale) * worldScale;
  var accepted: array<vec3f, 4>;
  var count = 0u;
  let nearCount = positive.count + negative.count;
  for (var root = 0u; root < nearCount + inverse.count + u32(atZero) && count < 4u; root++) {
    var thirdOffset = 0.0;
    if (root < positive.count) {
      thirdOffset = positive.values[root];
    } else if (root < nearCount) {
      thirdOffset = -negative.values[root - positive.count];
    } else if (root < nearCount + inverse.count) {
      thirdOffset = 1.0 / inverse.values[root - nearCount];
    }
    let thirdRatio = 1.0 + thirdOffset;
    if (!(thirdRatio > 0.0)) { continue; }
    let radialScale = thirdOffset * thirdOffset + thirdRatio * chord.y;
    if (!(radialScale > 0.0)) { continue; }
    let firstDepth = sqrt(normalized.y / radialScale);
    let divisor = fma(denominator.y, thirdOffset, denominator.x);
    let dividend = fma(fma(numerator.z, thirdOffset, numerator.y), thirdOffset, numerator.x);
    // At a singular Grunert denominator the remaining cosine-law equation is quadratic.
    let discriminant = max(0.0, normalized.z / (firstDepth * firstDepth) - chord.z * (1.0 - 0.25 * chord.z));
    let initialRatios = vec3f(
      1.0 + dividend / select(1.0, divisor, abs(divisor) > 1e-7),
      cosine.z - sqrt(discriminant), cosine.z + sqrt(discriminant));
    for (var branch = 0u; branch < 3u && count < 4u; branch++) {
      if (!(initialRatios[branch] > 0.0)) { continue; }
      let depths = polishPoseDepth(firstDepth * vec3f(1.0, initialRatios[branch], thirdRatio), chord, normalized);
      let residual = poseDepthResidual(depths, chord, normalized);
      if (!(dot(residual, residual) <= 4e-9)) { continue; }
      var distinct = true;
      for (var prior = 0u; prior < count; prior++) {
        if (length(depths - accepted[prior]) <= 2e-4 * length(depths)) { distinct = false; }
      }
      if (!distinct) { continue; }
      let targetPoints = array<vec3f, 3>(rays[0] * depths.x * depthScale, rays[1] * depths.y * depthScale,
        rays[2] * depths.z * depthScale);
      let model = fitRigidSample(points, targetPoints);
      if (model.focalScale > 0.0) {
        accepted[count] = depths;
        result[count] = model;
        count++;
      }
    }
  }
  return result;
}
`,P=`
${b(12)}

fn fitNormalizedDLT(points: array<vec3f, 6>, imagePoints: array<vec2f, 6>, camera: PoseParameters) -> PoseModel {
  var offsetCenter = vec3f(0.0);
  for (var point = 0u; point < 6u; point++) { offsetCenter += (points[point] - points[0]) / 6.0; }
  var worldScale = 0.0;
  for (var point = 0u; point < 6u; point++) {
    worldScale += length((points[point] - points[0]) - offsetCenter) / 6.0;
  }
  if (!(worldScale > 0.0) || !isFiniteValue(worldScale)) { return PoseModel(); }
  var largestVolume = 0.0;
  for (var first = 1u; first < 4u; first++) {
    let firstEdge = (points[first] - points[0]) / worldScale;
    for (var second = first + 1u; second < 5u; second++) {
      let normal = cross(firstEdge, (points[second] - points[0]) / worldScale);
      for (var third = second + 1u; third < 6u; third++) {
        largestVolume = max(largestVolume, abs(dot(normal, (points[third] - points[0]) / worldScale)));
      }
    }
  }
  if (!(largestVolume > 1e-5)) { return PoseModel(); }
  // Correct the aspect ratio without using the magnitude of the nominal focal length.
  let nominalFocal = max(camera.focalLength.x, camera.focalLength.y);
  let focalAspect = camera.focalLength / nominalFocal;
  var correctedImage: array<vec2f, 6>;
  var imageCenter = vec2f(0.0);
  for (var point = 0u; point < 6u; point++) {
    correctedImage[point] = (imagePoints[point] - camera.principalPoint) / focalAspect;
    imageCenter += correctedImage[point] / 6.0;
  }
  var imageScale = 0.0;
  for (var point = 0u; point < 6u; point++) {
    imageScale += length(correctedImage[point] - imageCenter) / (6.0 * sqrt(2.0));
  }
  if (!(imageScale > 0.0) || !isFiniteValue(imageScale)) { return PoseModel(); }
  var gram: array<f32, 144>;
  for (var point = 0u; point < 6u; point++) {
    let world = vec4f(((points[point] - points[0]) - offsetCenter) / worldScale, 1.0);
    let image = (correctedImage[point] - imageCenter) / imageScale;
    let first = array<f32, 12>(world.x, world.y, world.z, 1.0, 0.0, 0.0, 0.0, 0.0,
      -image.x * world.x, -image.x * world.y, -image.x * world.z, -image.x);
    let second = array<f32, 12>(0.0, 0.0, 0.0, 0.0, world.x, world.y, world.z, 1.0,
      -image.y * world.x, -image.y * world.y, -image.y * world.z, -image.y);
    for (var row = 0u; row < 12u; row++) {
      for (var column = 0u; column <= row; column++) {
        gram[row * 12u + column] += first[row] * first[column] + second[row] * second[column];
      }
    }
  }
  var vectors: array<f32, 144>;
  let eigen = getSymmetricEigen_12(&gram, &vectors, 12u, 40u, 1e-7);
  if (eigen.status != 0u || !(eigen.values[1] > 5e-8 * eigen.values[11]) ||
    !(eigen.values[1] - eigen.values[0] > 5e-8 * eigen.values[11])) { return PoseModel(); }
  let bottom = length(vec3f(vectors[96], vectors[108], vectors[120]));
  if (!(bottom > 1e-8)) { return PoseModel(); }
  let depthRow = vec4f(vectors[96], vectors[108], vectors[120], vectors[132]) / bottom;
  // Left multiply by the inverse image similarity. World similarity is undone below.
  let firstRow = (imageScale / bottom) * vec4f(vectors[0], vectors[12], vectors[24], vectors[36]) + imageCenter.x * depthRow;
  let secondRow = (imageScale / bottom) * vec4f(vectors[48], vectors[60], vectors[72], vectors[84]) + imageCenter.y * depthRow;
  let fittedFocal = (length(firstRow.xyz) + length(secondRow.xyz)) * 0.5;
  if (!(fittedFocal > 0.0) || !isFiniteValue(fittedFocal)) { return PoseModel(); }
  let estimatedScale = fittedFocal / nominalFocal;
  let focalScale = clamp(estimatedScale, camera.focalScaleRange.x, camera.focalScaleRange.y);
  if (!usableFocalScale(camera, focalScale)) { return PoseModel(); }
  let focal = nominalFocal * focalScale;
  let first = firstRow / focal;
  let second = secondRow / focal;
  let determinant = dot(normalize(first.xyz), cross(normalize(second.xyz), depthRow.xyz));
  if (!isFiniteValue(determinant) || !(abs(determinant) > 1e-8)) { return PoseModel(); }
  let direction = select(-1.0, 1.0, determinant > 0.0);
  // These columns are the rows of the approximate projection rotation, i.e. its transpose.
  let solution = hornRotation(direction * mat3x3f(first.xyz, second.xyz, depthRow.xyz));
  if (!solution.valid) { return PoseModel(); }
  var localTranslation = direction * vec3f(first.w, second.w, depthRow.w);
  if (focalScale == camera.focalScaleRange.x || focalScale == camera.focalScaleRange.y) {
    // Fit translation with the constrained focal and proper rotation. Eliminating the
    // horizontal and vertical translations leaves a scalar least-squares fit for depth.
    let rayCenter = imageCenter / focal;
    var targetCenter = vec2f(0.0);
    var spread = 0.0;
    var crossSum = 0.0;
    for (var point = 0u; point < 6u; point++) {
      let ray = correctedImage[point] / focal;
      let rotated = solution.rotation * (((points[point] - points[0]) - offsetCenter) / worldScale);
      let rightHandSide = ray * rotated.z - rotated.xy;
      let centeredRay = ray - rayCenter;
      targetCenter += rightHandSide / 6.0;
      spread += dot(centeredRay, centeredRay);
      crossSum += dot(centeredRay, rightHandSide);
    }
    if (!(spread > 0.0)) { return PoseModel(); }
    let depth = -crossSum / spread;
    localTranslation = vec3f(targetCenter + rayCenter * depth, depth);
  }
  let translation = worldScale * localTranslation - solution.rotation * points[0] - solution.rotation * offsetCenter;
  return makePose(solution.rotation, translation, focalScale);
}
`;function me(e){return`
${y}
${j}
${e===`dlt`?P:M}
${e===`p3p`?N:``}

// Sparse partial Fisher-Yates: each draw chooses one available row, without retries.
fn drawPoseSample(hypothesis: u32, camera: PoseParameters) -> array<u32, SAMPLE_SIZE> {
  var selected: array<u32, SAMPLE_SIZE>;
  var locations: array<u32, SAMPLE_SIZE>;
  for (var draw = 0u; draw < SAMPLE_SIZE; draw++) {
    let word = counterRandomUint32(CounterRandomKey(camera.seed, camera.scenario, hypothesis, 0u, draw));
    locations[draw] = philoxMulHiLo(word, ROW_COUNT - draw).x;
    var row = locations[draw];
    for (var previous = draw; previous > 0u; previous--) {
      let offset = previous - 1u;
      if (row == locations[offset]) { row = ROW_COUNT - previous; }
    }
    selected[draw] = row;
  }
  return selected;
}
`}var F=7,he=`
fn readRefinementScale(component: u32) -> f32 {
  return max(refinementScales[refinementScalesOffset + component], 0x1p-126);
}
`,ge=`
fn getCameraDepthStatistic(
  camera: PoseParameters, pose: PoseModel, anchor: PoseModel, phase: u32,
  correspondenceRow: PoseCorrespondence
) -> f32 {
  let point = pose.rotation * correspondenceRow.sourcePoint + pose.translation;
  let residual = getPosePixelResidual(camera, pose, point, correspondenceRow.targetPoint.xy);
  if (!residual.projectable) { return 0.0; }
  if (phase == FINAL_PHASE) {
    if (!isPoseInlier(getPoseSquaredError(camera, anchor, correspondenceRow), camera.thresholdSquared)) { return 0.0; }
  } else if (all(abs(residual.difference) > vec2f(sqrt(camera.thresholdSquared)))) {
    return 0.0;
  }
  return point.z;
}
`,_e=`
fn getCameraStatistic(
  component: u32, camera: PoseParameters, pose: PoseModel, anchor: PoseModel, phase: u32,
  correspondenceRow: PoseCorrespondence
) -> f32 {
  let rotated = pose.rotation * correspondenceRow.sourcePoint;
  let point = rotated + pose.translation;
  if (!(point.z > 0.0)) { return 0.0; }
  let focal = camera.focalLength * pose.focalScale;
  let projected = (point.xy / point.z) * focal;
  let sample = getPosePixelResidual(camera, pose, point, correspondenceRow.targetPoint.xy);
  if (!sample.projectable) { return 0.0; }
  let residual = sample.difference;
  let squaredError = residual * residual;
  var weight = select(vec2f(0.0), vec2f(1.0), squaredError <= vec2f(camera.thresholdSquared));
  if (phase == FINAL_PHASE) {
    if (!(isPoseInlier(getPoseSquaredError(camera, anchor, correspondenceRow), camera.thresholdSquared))) { return 0.0; }
    let scaleSquared = 0.25 * camera.thresholdSquared;
    weight = vec2f(1.0) / (vec2f(1.0) + squaredError / scaleSquared);
  }
  if (all(weight == vec2f(0.0))) { return 0.0; }
  // Differentiate in units of the current depth scale before forming products for JᵀWJ.
  let direction = rotated / point.z;
  let depthRatio = readRefinementScale(0u) / point.z;
  let derivative = array<vec2f, 7>(
    vec2f(-projected.x * direction.y, -projected.y * direction.y - focal.y * direction.z),
    vec2f(focal.x * direction.z + projected.x * direction.x, projected.y * direction.x),
    vec2f(-focal.x * direction.y, focal.y * direction.x),
    vec2f(focal.x * depthRatio, 0.0), vec2f(0.0, focal.y * depthRatio),
    -projected * depthRatio, projected
  );
  let weightedComponents = weight > vec2f(0.0);
  // Dense symmetric lower triangle, then the gradient.
  if (component >= 28u) {
    return dot(weight * residual, select(vec2f(0.0), derivative[component - 28u], weightedComponents));
  }
  var row = 0u;
  var column = component;
  for (var width = 1u; column >= width && width < 7u; width++) {
    row++;
    column -= width;
  }
  let first = select(vec2f(0.0), derivative[row], weightedComponents);
  let second = select(vec2f(0.0), derivative[column], weightedComponents);
  return dot(weight * first, second);
}
`,ve=`
fn getRigidCenterStatistic(component: u32, correspondenceRow: PoseCorrespondence) -> f32 {
  if (component == 0u) { return 1.0; }
  if (component <= 3u) { return correspondenceRow.sourcePoint[component - 1u] / readRefinementScale(0u); }
  return correspondenceRow.targetPoint[component - 4u] / readRefinementScale(1u);
}
`,I=`
struct PoseRigidCenters {
  count: f32,
  sourceMean: vec3f,
  targetMean: vec3f,
}
fn readRigidCenters() -> PoseRigidCenters {
  let count = centerSums[centerSumsOffset];
  let sourceMean = vec3f(centerSums[centerSumsOffset + 1u], centerSums[centerSumsOffset + 2u], centerSums[centerSumsOffset + 3u]) / max(count, 1.0);
  let targetMean = vec3f(centerSums[centerSumsOffset + 4u], centerSums[centerSumsOffset + 5u], centerSums[centerSumsOffset + 6u]) / max(count, 1.0);
  return PoseRigidCenters(count, sourceMean, targetMean);
}
`,ye=`
${I}
fn getRigidCovarianceStatistic(component: u32, correspondenceRow: PoseCorrespondence) -> f32 {
  let centers = readRigidCenters();
  let sourceLocal = correspondenceRow.sourcePoint / readRefinementScale(0u) - centers.sourceMean;
  let targetLocal = correspondenceRow.targetPoint / readRefinementScale(1u) - centers.targetMean;
  return sourceLocal[component % 3u] * targetLocal[component / 3u];
}
`,be=`
${ne(F)}

fn poseRodrigues(delta: vec3f) -> mat3x3f {
  let angleSquared = dot(delta, delta);
  let angle = sqrt(angleSquared);
  var first = 1.0 - angleSquared / 6.0;
  var second = 0.5 - angleSquared / 24.0;
  if (angle > 0.01) {
    first = sin(angle) / angle;
    let halfSine = sin(angle * 0.5);
    second = 2.0 * halfSine * halfSine / angleSquared;
  }
  let skew = mat3x3f(vec3f(0.0, delta.z, -delta.y), vec3f(-delta.z, 0.0, delta.x), vec3f(delta.y, -delta.x, 0.0));
  let identity = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  return identity + first * skew + second * (skew * skew);
}

fn proposeCamera(camera: PoseParameters, pose: PoseModel, damping: f32) -> PoseModel {
  var normal: array<f32, ${F**2}>;
  var delta: array<f32, ${F}>;
  let freeFocal = MODE == 2u && camera.focalScaleRange.x < camera.focalScaleRange.y;
  let size = select(6u, ${F}u, freeFocal);
  for (var row = 0u; row < size; row++) {
    for (var column = 0u; column <= row; column++) {
      normal[row * ${F}u + column] = foldedStatistics[foldedStatisticsOffset + row * (row + 1u) / 2u + column];
    }
    let diagonal = row * ${F}u + row;
    normal[diagonal] += damping * max(normal[diagonal], 1e-24);
    delta[row] = -foldedStatistics[foldedStatisticsOffset + 28u + row];
  }
  var factor = factorDenseCholesky_${F}(&normal, size, true, 1e-12);
  if (factor.status != 0u || !solveDenseCholesky_${F}(&normal, &factor, &delta)) {
    state[stateOffset + STEP] = bitcast<u32>(1e30);
    return PoseModel();
  }
  let angular = vec3f(delta[0], delta[1], delta[2]);
  let linear = vec3f(delta[3], delta[4], delta[5]);
  let focalScale = pose.focalScale * exp(delta[6]);
  state[stateOffset + STEP] = bitcast<u32>(max(max(length(angular), length(linear)), abs(delta[6])));
  if ((MODE == 2u && !usableFocalScale(camera, focalScale)) || length(angular) > 3.141593) { return PoseModel(); }
  return makePose(poseRodrigues(angular) * pose.rotation, pose.translation + linear * readRefinementScale(0u), focalScale);
}
`,xe=`
${j}
${I}

fn poseRigidStatistic(component: u32) -> f32 {
  return foldedStatistics[foldedStatisticsOffset + component];
}
fn proposeRigid(pose: PoseModel) -> PoseModel {
  let centers = readRigidCenters();
  if (!(centers.count >= 3.0)) { return PoseModel(); }
  let covariance = mat3x3f(
    vec3f(poseRigidStatistic(0u), poseRigidStatistic(1u), poseRigidStatistic(2u)),
    vec3f(poseRigidStatistic(3u), poseRigidStatistic(4u), poseRigidStatistic(5u)),
    vec3f(poseRigidStatistic(6u), poseRigidStatistic(7u), poseRigidStatistic(8u))
  );
  let candidate = poseFromCovariance(covariance, centers.sourceMean * readRefinementScale(0u),
    centers.targetMean * readRefinementScale(1u));
  let linear = candidate.translation - pose.translation;
  let linearScale = maxAbsPosePoint(linear);
  var linearStep = linearScale;
  if (linearScale > 0.0 && isFiniteValue(linearScale)) { linearStep *= length(linear / linearScale); }
  let step = linearStep +
    length(candidate.rotation[0] - pose.rotation[0]) + length(candidate.rotation[1] - pose.rotation[1]) +
    length(candidate.rotation[2] - pose.rotation[2]);
  state[stateOffset + STEP] = bitcast<u32>(step);
  return candidate;
}
`,Se=`GPUAbsolutePoseConsensus`,L=64,Ce=5;function we(e,t){let{id:n,props:r,hypothesisSlotCount:i,hypothesisBatchSize:a,correspondenceTileCount:o,maximumIterations:s}=t,{source:c,target:l,mode:u,hypothesisCount:f,mask:p,output:m}=r,h=c.length,g=u===`rigid`,y=g?9:35,b=a,ne=u===`p3p`?4:1,x=Math.ceil(f/b),S=b*ne,C=oe(s),w=Math.ceil(C/x),T=Math.ceil(h/256),re=u===`dlt`?6:3,E=[],ie=`
const ROW_COUNT = ${h}u;
const SAMPLE_SIZE = ${re}u;
const MODE = ${ae(u)}u;
const TILE_COUNT = ${o}u;
${se}`,D=`${ce}
${le(u===`rigid`?3:2,!!p)}`,O=[v(`sourcePoints`,c),v(`targetPoints`,l),v(`parameters`,r.parameters),...p?[v(`mask`,p)]:[]],A=d(e,`${n}-hypotheses`,`float32`,S*16),j=d(e,`${n}-models`,`float32`,64),M=d(e,`${n}-state`,`uint32`,9),N=z(`scores`,o,S,2,`uint32`),P=N[N.length-1].view,F=d(e,`${n}-rank-keys`,`uint32`,S),I=d(e,`${n}-rank-minimum-cost`,`uint32`,1),we=d(e,`${n}-rank-maximum-count`,`uint32`,1),R=d(e,`${n}-rank-winner`,`uint32`,1);function z(t,r,i,a,o,s=L){let c=[],l=r;for(;;){if(c.push({count:l,view:d(e,`${n}-${t}-${c.length}`,o,i*l*a)}),l===1)return c;l=Math.ceil(l/s)}}function B(t,r,i,a,o,s=!1,c,l=L){E.push(te(e,{id:`${n}-${t}`,operation:Se,bindings:r,invocationCount:i,workgroupSize:l,declarations:`${ie}\n${a}`,body:o,guardIndex:!s,...c}))}let Te=u===`rigid`?`writeHypotheses(index, fitRigidSample(points, targets));`:u===`dlt`?`writeHypotheses(index, fitNormalizedDLT(points, targets, camera));`:`
    let solutions = fitGrunert(points, targets);
    for (var root = 0u; root < 4u; root++) { writeHypotheses(index * 4u + root, solutions[root]); }`,Ee=m.hypotheses?.sampleRows;function De(e,t,n){B(`${e}-generate`,[...O,v(`hypotheses`,A,`read_write`),...Ee?[v(`sampleRows`,Ee,`read_write`)]:[]],n,`${D}
${k(`hypotheses`,!0)}
${me(u)}`,`
let camera = readPoseParameters();
let globalSample = index + ${t}u;
let sample = drawPoseSample(globalSample, camera);
var points: array<vec3f, SAMPLE_SIZE>;
var targets: array<${u===`dlt`?`vec2f`:`vec3f`}, SAMPLE_SIZE>;
var valid = camera.valid;
for (var item = 0u; item < SAMPLE_SIZE; item++) {
  ${Ee?`sampleRows[sampleRowsOffset + globalSample * SAMPLE_SIZE + item] = sample[item];`:``}
  let correspondenceRow = readPoseCorrespondence(sample[item]);
  valid = valid && correspondenceRow.eligible;
  points[item] = correspondenceRow.sourcePoint;
  targets[item] = ${u===`rigid`?`correspondenceRow.targetPoint`:u===`dlt`?`correspondenceRow.targetPoint.xy`:`normalize(vec3f((correspondenceRow.targetPoint.xy - camera.principalPoint) / camera.focalLength, 1.0))`};
}
if (!valid) {
  ${u===`p3p`?`for (var root = 0u; root < 4u; root++) { writeHypotheses(index * 4u + root, PoseModel()); }`:`writeHypotheses(index, PoseModel());`}
  return;
}
${Te}`)}let V=e=>`
fn storePoseScore(outputIndex: u32) {
  let start = partialScoresOffset + outputIndex * ${e?Ce:2}u;
  partialScores[start] = poseCounts[0];
  partialScores[start + 1u] = bitcast<u32>(poseCosts[0].x);
  ${e?`partialScores[start + 2u] = bitcast<u32>(poseCosts[0].y); partialScores[start + 3u] = bitcast<u32>(poseCosts[0].z); partialScores[start + 4u] = poseInvalidProjections[0];`:``}
}`;function H(e,t,n,r=!1,i){let a=r?`models`:`hypotheses`;B(e,[...O,v(a,r?j:A),v(`partialScores`,t,`read_write`),...r?[v(`state`,M)]:[]],n*o*L,`${D}
${k(a)}
${ue}
${de}
${V(r)}`,`
let slot = workgroupIndex / TILE_COUNT;
let tile = workgroupIndex % TILE_COUNT;
let row = tile * ${L}u + localInvocationIndex;
var count = 0u;
var costs = vec3f(0.0);
var invalidProjection = 0u;
if (row < ROW_COUNT && slot < ${n}u) {
  let camera = readPoseParameters();
  let pose = ${r?`readModels(TRIAL_MODEL)`:`readHypotheses(slot)`};
  let correspondenceRow = readPoseCorrespondence(row);
  if (camera.valid && correspondenceRow.eligible && pose.focalScale > 0.0) {
    let error = getPoseSquaredError(camera, pose, correspondenceRow);
    count = select(0u, 1u, isPoseInlier(error, camera.thresholdSquared));
    costs.x = select(camera.thresholdSquared, error, count != 0u);
    ${r&&g?`
    let oldError = getPoseSquaredError(camera, readModels(CURRENT_MODEL), correspondenceRow);
    let oldCost = select(camera.thresholdSquared, oldError, isPoseInlier(oldError, camera.thresholdSquared));
    // Cancel common truncated penalties before the reduction rounds away small improvements.
    costs.y = costs.x - oldCost;`:r?`
    let finalPhase = state[stateOffset + PHASE] == FINAL_PHASE;
    if (!finalPhase || isPoseInlier(getPoseSquaredError(camera, readModels(ANCHOR_MODEL), correspondenceRow), camera.thresholdSquared)) {
      let current = readModels(CURRENT_MODEL);
      let previousResidual = getPosePixelResidual(camera, current,
        current.rotation * correspondenceRow.sourcePoint + current.translation, correspondenceRow.targetPoint.xy);
      let trialResidual = getPosePixelResidual(camera, pose,
        pose.rotation * correspondenceRow.sourcePoint + pose.translation, correspondenceRow.targetPoint.xy);
      let threshold = sqrt(camera.thresholdSquared);
      if (finalPhase) {
        invalidProjection = select(0u, 1u, !trialResidual.projectable || !previousResidual.projectable);
        if (invalidProjection == 0u) {
          let scale = threshold * 0.5;
          costs.y = poseCauchyLoss(previousResidual.difference.x, scale) + poseCauchyLoss(previousResidual.difference.y, scale);
          costs.z = poseCauchyLoss(trialResidual.difference.x, scale) + poseCauchyLoss(trialResidual.difference.y, scale);
        }
      } else {
        costs.y = select(2.0, poseTruncatedLoss(previousResidual.difference, threshold), previousResidual.projectable);
        costs.z = select(2.0, poseTruncatedLoss(trialResidual.difference, threshold), trialResidual.projectable);
      }
    }`:``}
  }
}
sumPoseScore(localInvocationIndex, count, costs, invalidProjection);
if (localInvocationIndex == 0u && workgroupIndex < ${n}u * TILE_COUNT) {
  storePoseScore(workgroupIndex);
}`,!0,i)}function Oe(e,t,n,r,i){for(let a=1;a<t.length;a++){let o=t[a-1],s=t[a];B(`${e}-${a}`,[v(`previousScores`,o.view),v(`partialScores`,s.view,`read_write`)],n*s.count*L,`${de}\n${V(r)}`,`
let slot = workgroupIndex / ${s.count}u;
let tile = (workgroupIndex % ${s.count}u) * ${L}u + localInvocationIndex;
var count = 0u;
var costs = vec3f(0.0);
var invalidProjection = 0u;
if (slot < ${n}u && tile < ${o.count}u) {
  let position = previousScoresOffset + (slot * ${o.count}u + tile) * ${r?Ce:2}u;
  count = previousScores[position];
  costs.x = bitcast<f32>(previousScores[position + 1u]);
  ${r?`costs.y = bitcast<f32>(previousScores[position + 2u]); costs.z = bitcast<f32>(previousScores[position + 3u]); invalidProjection = previousScores[position + 4u];`:``}
}
sumPoseScore(localInvocationIndex, count, costs, invalidProjection);
if (localInvocationIndex == 0u && workgroupIndex < ${n*s.count}u) {
  storePoseScore(workgroupIndex);
}`,!0,i?.(a))}}let U=k(`models`,!0),W=v(`state`,M,`read_write`),G=v(`models`,j,`read_write`),ke=[v(`scores`,P),v(`keys`,F,`read_write`)];function Ae(t,r){let i=`let start = scoresOffset + index * 2u;`,a=v(`minimumCost`,I),o=v(`maximumCount`,we),s=(r,i,a)=>{let o=new _({id:`${n}-${t}-${r}`,input:F,output:a,operation:i});E.push(...o.getCommandNodes(e))};B(`${t}-rank-costs`,ke,S,``,`
var key = 0xffffffffu;
if (index < ${r}u) {
  ${i}
  key = select(key, scores[start + 1u], scores[start] >= SAMPLE_SIZE);
}
keys[keysOffset + index] = key;`),s(`rank-min-cost`,`min`,I),B(`${t}-rank-counts`,[...ke,a],S,``,`
var key = 0u;
if (index < ${r}u) {
  ${i}
  let count = scores[start];
  key = select(key, count, count >= SAMPLE_SIZE && scores[start + 1u] == minimumCost[minimumCostOffset]);
}
keys[keysOffset + index] = key;`),s(`rank-max-count`,`max`,we),B(`${t}-rank-slots`,[...ke,a,o],S,``,`
var key = 0xffffffffu;
if (index < ${r}u) {
  ${i}
  let count = scores[start];
  let eligible = count >= SAMPLE_SIZE && count == maximumCount[maximumCountOffset] &&
    scores[start + 1u] == minimumCost[minimumCostOffset];
  key = select(key, index, eligible);
}
keys[keysOffset + index] = key;`),s(`rank-first-slot`,`min`,R)}let je=g?2:1,K=s>0?z(`refinement-scales`,T,je,1,`float32`,256):[],Me=K.length?v(`refinementScales`,K[K.length-1].view):void 0,q=s>0?z(`statistics`,T,y,1,`float32`,256):[],J=s>0&&g?z(`rigid-centers`,T,7,1,`float32`,256):[],Y=J.length?v(`centerSums`,J[J.length-1].view):void 0,X=s>0?z(`trial-scores`,o,1,Ce,`uint32`):[],Z=s>0?ee(e,{id:`${n}-active-dispatch`,operation:Se,shapes:[...K.map(e=>[e.count*je*256,256]),...J.map(e=>[e.count*7*256,256]),...q.map(e=>[e.count*y*256,256]),[1,L],...X.map(e=>[e.count*L,L])]}):void 0,Q=x*w,Ne=Q+s,Pe=[1,L],$=[Math.ceil(Ne/2),Math.floor(Ne/2)].map((t,r)=>t>0?ee(e,{id:`${n}-commit-dispatch-${r}`,operation:Se,shapes:Array.from({length:t},()=>Pe)}):void 0),Fe=e=>({...$[e%2].binding,name:`commitDispatch`}),Ie=e=>`
state[stateOffset + COMMIT_ROUND] = ${e};
let commitStart = commitDispatchOffset + (${e} / 2u) * 3u;
commitDispatch[commitStart] = 1u;
commitDispatch[commitStart + 1u] = 1u;
commitDispatch[commitStart + 2u] = 1u;`;B(`initialize-incumbent`,[W,...$.flatMap((e,t)=>e?[{...e.binding,name:`commitBank${t}`}]:[])],Math.max(1,Math.ceil(Ne/2)),``,`
if (index == 0u) {
  state[stateOffset + ITERATION] = 0u;
  state[stateOffset + INCUMBENT_COUNT] = 0u;
  state[stateOffset + INCUMBENT_COST] = 0xffffffffu;
}
${$.map((e,t)=>e?`if (index < ${e.view.length/3}u) { commitBank${t}[commitBank${t}Offset + index * 3u] = 0u; }`:``).join(`
`)}`);function Le(e,t,n,r,i,a,o,s=`sum`){let c=s===`sum`?fe:pe,l=s===`sum`?`sumPoseStatistic`:`maxPoseStatistic`;B(e,[...O,v(`models`,j),...g?[]:[v(`state`,M)],v(`partialStatistics`,t[0].view,`read_write`),...i],T*n*256,`${D}
${k(`models`)}
${c}
${a}`,`
let component = workgroupIndex / ${T}u;
let row = (workgroupIndex % ${T}u) * 256u + localInvocationIndex;
var value = 0.0;
if (row < ROW_COUNT && component < ${n}u) {
  let correspondenceRow = readPoseCorrespondence(row);
  if (correspondenceRow.eligible) {
    let camera = readPoseParameters();
    let pose = readModels(CURRENT_MODEL);
    ${o}
  }
}
${l}(localInvocationIndex, value);
if (localInvocationIndex == 0u && component < ${n}u) {
  partialStatistics[partialStatisticsOffset + workgroupIndex] = partialSums[0];
}`,!0,Z.getGate(r),256);for(let i=1;i<t.length;i++){let a=t[i-1],o=t[i];B(`${e}-fold-${i}`,[v(`previousStatistics`,a.view),v(`partialStatistics`,o.view,`read_write`)],o.count*n*256,c,`
let component = workgroupIndex / ${o.count}u;
let tile = (workgroupIndex % ${o.count}u) * 256u + localInvocationIndex;
var value = 0.0;
if (component < ${n}u && tile < ${a.count}u) {
  value = previousStatistics[previousStatisticsOffset + component * ${a.count}u + tile];
}
${l}(localInvocationIndex, value);
if (localInvocationIndex == 0u && component < ${n}u) {
  partialStatistics[partialStatisticsOffset + workgroupIndex] = partialSums[0];
}`,!0,Z.getGate(r+i),256)}}function Re(e,t,n){let i=`isPoseInlier(getPoseSquaredError(camera, pose, correspondenceRow), camera.thresholdSquared)`;Le(`${e}-scales`,K,je,0,[],g?``:ge,g?`if (${i}) {
          value = maxAbsPosePoint(select(correspondenceRow.sourcePoint, correspondenceRow.targetPoint, component == 1u));
        }`:`value = getCameraDepthStatistic(camera, pose, readModels(ANCHOR_MODEL), state[stateOffset + PHASE], correspondenceRow);`,`max`),Y&&Le(`${e}-rigid-centers`,J,7,K.length,[Me],`${he}\n${ve}`,`if (${i}) { value = getRigidCenterStatistic(component, correspondenceRow); }`),Le(`${e}-statistics`,q,y,K.length+J.length,[Me,...Y?[Y]:[]],`${he}\n${g?ye:_e}`,g?`if (${i}) { value = getRigidCovarianceStatistic(component, correspondenceRow); }`:`value = getCameraStatistic(component, camera, pose, readModels(ANCHOR_MODEL), state[stateOffset + PHASE], correspondenceRow);`);let a=K.length+J.length+q.length;B(`${e}-propose`,[v(`parameters`,r.parameters),G,W,v(`foldedStatistics`,q[q.length-1].view),Me,...Y?[Y]:[]],1,`${ce}
${U}
${he}
${g?xe:be}`,`
let pose = readModels(CURRENT_MODEL);
let trial = ${g?`proposeRigid(pose)`:`proposeCamera(readPoseParameters(), pose, bitcast<f32>(state[stateOffset + DAMPING]))`};
writeModels(TRIAL_MODEL, trial);`,!1,Z.getGate(a));let o=a+1;H(`${e}-score`,X[0].view,1,!0,Z.getGate(o)),Oe(`${e}-fold-score`,X,1,!0,e=>Z.getGate(o+e)),B(`${e}-commit`,[v(`parameters`,r.parameters),G,W,v(`trialScores`,X[X.length-1].view),Z.binding,...n===void 0?[]:[Fe(n)]],1,`${ce}\n${U}\n${ue}`,`
let phase = state[stateOffset + PHASE];
let budget = select(${s}u, ${C}u, phase == LOCAL_PHASE);
if (phase >= CONVERGED_PHASE || state[stateOffset + ITERATION] >= budget) { return; }
state[stateOffset + ITERATION]++;
let camera = readPoseParameters();
let trial = readModels(TRIAL_MODEL);
let current = vec2u(state[stateOffset + INLIER_COUNT], state[stateOffset + TRUNCATED_COST]);
let proposed = vec2u(trialScores[trialScoresOffset], trialScores[trialScoresOffset + 1u]);
var oldObjective = bitcast<f32>(current.y);
var newObjective = bitcast<f32>(proposed.y);
var improved = false;
if (MODE == 3u) {
  let difference = bitcast<f32>(trialScores[trialScoresOffset + 2u]);
  improved = difference < 0.0 || (difference == 0.0 && proposed.x > current.x);
} else {
  oldObjective = bitcast<f32>(trialScores[trialScoresOffset + 2u]);
  newObjective = bitcast<f32>(trialScores[trialScoresOffset + 3u]);
  improved = newObjective < oldObjective;
}
let requiresSupport = MODE == 3u || phase == FINAL_PHASE;
let usable = trial.focalScale > 0.0 && (!requiresSupport || proposed.x >= SAMPLE_SIZE) &&
  trialScores[trialScoresOffset + 4u] == 0u;
let accepted = usable && improved;
var damping = bitcast<f32>(state[stateOffset + DAMPING]);
if (accepted) {
  writeModels(CURRENT_MODEL, trial);
  state[stateOffset + INLIER_COUNT] = proposed.x;
  state[stateOffset + TRUNCATED_COST] = proposed.y;
  damping = max(damping * 0.25, 1e-9);
  let incumbent = vec2u(state[stateOffset + INCUMBENT_COUNT], state[stateOffset + INCUMBENT_COST]);
  if (phase == LOCAL_PHASE && proposed.x >= SAMPLE_SIZE && (MODE == 3u || poseCostBetter(proposed, incumbent))) {
    writeModels(INCUMBENT_MODEL, trial);
    state[stateOffset + INCUMBENT_COUNT] = proposed.x;
    state[stateOffset + INCUMBENT_COST] = proposed.y;
  }
} else {
  damping = min(damping * 8.0, 1e8);
}
state[stateOffset + DAMPING] = bitcast<u32>(damping);
let small = usable && bitcast<f32>(state[stateOffset + STEP]) <= camera.tolerance;
let objectiveFlat = MODE != 3u && accepted && oldObjective - newObjective <= camera.tolerance * max(1e-12, oldObjective);
let stationary = small || objectiveFlat;
if (stationary) {
  state[stateOffset + PHASE] = CONVERGED_PHASE;
}
if (stationary || state[stateOffset + ITERATION] >= budget) {
  ${Z.disarmWGSL}
  return;
}
${n===void 0?``:`let nextRound = state[stateOffset + COMMIT_ROUND] + 1u;
${Ie(`nextRound`)}`}`,!1,$[t%2].getGate(Math.floor(t/2)))}function ze(e,t,n){m.hypotheses&&B(`${e}-publish-hypotheses`,[v(`hypotheses`,A),v(`scores`,P),v(`outputHypotheses`,m.hypotheses.transforms,`read_write`),v(`outputCounts`,m.hypotheses.inlierCount,`read_write`),v(`outputCosts`,m.hypotheses.truncatedCost,`read_write`)],n,k(`hypotheses`),`
let pose = readHypotheses(index);
let globalSlot = index + ${t}u;
outputCounts[outputCountsOffset + globalSlot] = scores[scoresOffset + 2u * index];
outputCosts[outputCostsOffset + globalSlot] = select(getNaN(), bitcast<f32>(scores[scoresOffset + 2u * index + 1u]), pose.focalScale > 0.0);
for (var component = 0u; component < 13u; component++) {
  outputHypotheses[outputHypothesesOffset + 13u * globalSlot + component] = packPoseComponent(pose, component);
}`)}for(let e=0;e<x;e++){let t=`batch-${e}`,n=e*S,r=e*b,a=e*w,o=Math.min(S,i-n);De(t,r,Math.min(b,f-r)),H(`${t}-score`,N[0].view,o),Oe(`${t}-fold-scores`,N,o,!1),ze(t,n,o),Ae(t,o),B(`${t}-begin`,[v(`winner`,R),v(`hypotheses`,A),v(`scores`,P),G,W,...Z?[Z.binding,Fe(a)]:[]],1,`${k(`hypotheses`)}\n${U}\n${ue}`,`
state[stateOffset + PHASE] = INVALID_PHASE;
${Z?.disarmWGSL??``}
let slot = winner[winnerOffset];
if (slot == 0xffffffffu) { return; }
let candidate = vec2u(scores[scoresOffset + slot * 2u], scores[scoresOffset + slot * 2u + 1u]);
let incumbent = vec2u(state[stateOffset + INCUMBENT_COUNT], state[stateOffset + INCUMBENT_COST]);
if (!poseCostBetter(candidate, incumbent)) { return; }
let model = readHypotheses(slot);
writeModels(INCUMBENT_MODEL, model);
state[stateOffset + INCUMBENT_COUNT] = candidate.x;
state[stateOffset + INCUMBENT_COST] = candidate.y;
${w>0?`
if (state[stateOffset + ITERATION] >= ${C}u) { return; }
writeModels(CURRENT_MODEL, model);
writeModels(ANCHOR_MODEL, model);
state[stateOffset + INLIER_COUNT] = candidate.x;
state[stateOffset + TRUNCATED_COST] = candidate.y;
state[stateOffset + DAMPING] = bitcast<u32>(0.001);
state[stateOffset + PHASE] = LOCAL_PHASE;
${Z.armWGSL}
${Ie(`${a}u`)}`:``}`);for(let e=0;e<w;e++)Re(`${t}-refine-${e}`,a+e,e+1<w?a+e+1:void 0)}B(`begin-final`,[G,W,...Z?[Z.binding,Fe(Q)]:[]],1,U,`
let count = state[stateOffset + INCUMBENT_COUNT];
state[stateOffset + INLIER_COUNT] = count;
state[stateOffset + TRUNCATED_COST] = bitcast<u32>(getNaN());
state[stateOffset + PHASE] = INVALID_PHASE;
${Z?.disarmWGSL??``}
if (count < SAMPLE_SIZE) {
  writeModels(CURRENT_MODEL, PoseModel());
  return;
}
let best = readModels(INCUMBENT_MODEL);
writeModels(CURRENT_MODEL, best);
writeModels(ANCHOR_MODEL, best);
state[stateOffset + TRUNCATED_COST] = state[stateOffset + INCUMBENT_COST];
state[stateOffset + DAMPING] = bitcast<u32>(0.001);
state[stateOffset + PHASE] = FINAL_PHASE;
${Z?`if (state[stateOffset + ITERATION] < ${s}u) {
  ${Z.armWGSL}
  ${Ie(`${Q}u`)}
}`:``}`);for(let e=0;e<s;e++)Re(`final-refine-${e}`,Q+e,e+1<s?Q+e+1:void 0);return B(`publish-transform-mask`,[...O,v(`models`,j),v(`outputTransform`,m.transform,`read_write`),v(`outputInliers`,m.inliers,`read_write`)],Math.max(h,13),`${D}\n${k(`models`)}`,`
let pose = readModels(CURRENT_MODEL);
if (index < 13u) { outputTransform[outputTransformOffset + index] = packPoseComponent(pose, index); }
if (index < ROW_COUNT) {
  let camera = readPoseParameters();
  let correspondenceRow = readPoseCorrespondence(index);
  var inlier = false;
  if (correspondenceRow.eligible && pose.focalScale > 0.0) {
    inlier = isPoseInlier(getPoseSquaredError(camera, pose, correspondenceRow), camera.thresholdSquared);
  }
  outputInliers[outputInliersOffset + index] = select(0u, 1u, inlier);
}`),B(`publish-summary`,[v(`state`,M),v(`outputInlierCount`,m.inlierCount,`read_write`),v(`outputCost`,m.truncatedCost,`read_write`),v(`outputValidity`,m.validity,`read_write`),v(`outputIteration`,m.status.iterationCount,`read_write`),v(`outputConverged`,m.status.converged,`read_write`),v(`outputLimit`,m.status.iterationLimitReached,`read_write`)],1,``,`
let phase = state[stateOffset + PHASE];
outputInlierCount[outputInlierCountOffset] = state[stateOffset + INLIER_COUNT];
outputCost[outputCostOffset] = bitcast<f32>(state[stateOffset + TRUNCATED_COST]);
outputValidity[outputValidityOffset] = select(1u, 0u, phase == INVALID_PHASE);
outputIteration[outputIterationOffset] = state[stateOffset + ITERATION];
outputConverged[outputConvergedOffset] = select(0u, 1u, phase == CONVERGED_PHASE);
outputLimit[outputLimitOffset] = select(0u, 1u, phase < CONVERGED_PHASE);`),E}var R=[`iterationCount`,`converged`,`iterationLimitReached`],z=class s{id;props;maximumIterations;hypothesisSlotCount;hypothesisBatchSize;correspondenceTileCount;estimatedCommandNodeCount;constructor(t){let i=p(t,[`id`,`mode`,`source`,`target`,`mask`,`spatialContext`,`hypothesisCount`,`hypothesisBatchSize`,`maximumIterations`,`parameters`,`output`]),s=i.id??`absolute-pose-consensus`;this.id=s,O(s,i.mode),e(s,i.output!=null,`output must supply the caller-owned views`),e(s,i.source!=null,`source must be a packed float32x3 view`);let c=p(i.output,[`transform`,`inliers`,`inlierCount`,`truncatedCost`,`validity`,`status`,`hypotheses`]);e(s,c.status!=null,`output.status must supply iterationCount, converged and iterationLimitReached`),f(s,c.status,R);let l=p(c.status,R),d=c.hypotheses&&p(c.hypotheses,[`transforms`,`inlierCount`,`truncatedCost`,`sampleRows`]),m=u(`${s} spatialContext`,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`});this.props=Object.freeze({...i,spatialContext:m,output:Object.freeze({...c,status:l,hypotheses:d})}),this.maximumIterations=i.maximumIterations??24;let h=i.source.length,g=i.mode===`dlt`?6:3,_=i.mode===`p3p`?4:1;this.correspondenceTileCount=Math.ceil(h/64),r(s,`source.length`,h,g,E);let v=Math.floor(T/(this.correspondenceTileCount*64*_));r(s,`hypothesisCount`,i.hypothesisCount,1,v),this.hypothesisSlotCount=_*i.hypothesisCount,this.hypothesisBatchSize=i.hypothesisBatchSize??Math.min(i.hypothesisCount,256),r(s,`hypothesisBatchSize`,this.hypothesisBatchSize,1,i.hypothesisCount),r(s,`maximumIterations`,this.maximumIterations,0,2**53-1);let ee=Math.ceil(i.hypothesisCount/this.hypothesisBatchSize);this.estimatedCommandNodeCount=Te(this.correspondenceTileCount,_*this.hypothesisBatchSize,ee,this.maximumIterations,!!d,i.mode===`rigid`),a(`${s} maximumIterations and hypothesisBatchSize`,this.estimatedCommandNodeCount);let te=[this.checkView(`source`,i.source,`float32x3`,h),this.checkView(`target`,i.target,i.mode===`rigid`?`float32x3`:`float32x2`,h),this.checkView(`parameters`,i.parameters,`uint32`,11),...i.mask?[this.checkView(`mask`,i.mask,`uint32`,h)]:[]],y=[this.checkView(`output.transform`,c.transform,`float32`,13),this.checkView(`output.inliers`,c.inliers,`uint32`,h),this.checkView(`output.inlierCount`,c.inlierCount,`uint32`,1),this.checkView(`output.truncatedCost`,c.truncatedCost,`float32`,1),this.checkView(`output.validity`,c.validity,`uint32`,1),...R.map(e=>this.checkView(`output.status.${e}`,l[e],`uint32`,1)),...d?[this.checkView(`output.hypotheses.transforms`,d.transforms,`float32`,this.hypothesisSlotCount*13),this.checkView(`output.hypotheses.inlierCount`,d.inlierCount,`uint32`,this.hypothesisSlotCount),this.checkView(`output.hypotheses.truncatedCost`,d.truncatedCost,`float32`,this.hypothesisSlotCount),...d.sampleRows?[this.checkView(`output.hypotheses.sampleRows`,d.sampleRows,`uint32`,i.hypothesisCount*g)]:[]]:[]],b=new Map;for(let[t,r]of y){let i=n(r),a=b.get(i);e(s,a===void 0,`output views must use distinct buffers: ${a} and ${t} share storage`),b.set(i,t)}o(s,y.map(([,e])=>e),te.map(([,e])=>e)),this.views=[...te,...y]}static fromRigidCorrespondences(e){return new s({...e,mode:`rigid`})}views;checkView(t,n,a,o){return e(this.id,n!=null,`${t} must be a packed ${a} view of length ${o}`),i(n,[a],`${this.id} ${t}`),r(this.id,`${t}.length`,n.length,o,o),[t,n]}getCommandNodes(e){m(e,this.id,Object.fromEntries(this.views));let n=(n,i)=>{t(e.device,this.id,n,i,`Reduce hypothesisBatchSize or correspondence count`),r(this.id,`${n} byteLength (device.limits.maxBufferSize)`,i,0,e.device.limits.maxBufferSize)},i=(this.props.mode===`p3p`?4:1)*this.hypothesisBatchSize;return n(`hypothesisBatchSize transform slots`,i*16*4),n(`hypothesisBatchSize score tiles`,i*this.correspondenceTileCount*2*4),this.maximumIterations>0&&n(`source.length refinement tiles`,35*Math.ceil(this.props.source.length/256)*4),we(e,this)}};function B(e){let t=0;for(;e>1;)e=Math.ceil(e/64),t++;return t}function Te(e,t,n,r,i,a){let o=B(e),s=3*(B(t)+2),c=6+o+Number(i),l=5+3*o+(a?1+o:0),u=oe(r),d=n*Math.ceil(u/n)+r;return 4+n*(c+s)+d*l}var Ee=840,De=520,V=81,H={focalLengthX:620,focalLengthY:600,principalPointX:420,principalPointY:260},Oe=[.25,.68,1,1],U=[1,.53,.24,1];function W(e,t,n,r){let[i,a,o]=e.subarray(t*3,t*3+3),s=e=>n[e]*i+n[e+1]*a+n[e+2]*o+n[e+3],c=s(8);return[H.principalPointX+r*n[12]*s(0)/c,H.principalPointY+H.focalLengthY*n[12]*s(4)/c,c]}function G({random:e,world:t,seed:n}){let r=Math.sin(.31),i=Math.cos(.31),a=Math.sin(-.27),o=Math.cos(-.27),s=[i,-r*o,r*a,.6,r,i*o,-i*a,-1.6,0,a,o,2,1],c=new Float32Array(243),l=new Float32Array(162),u=new Float32Array(l.length),d=.9*Math.min(t.width/Ee,1/De),f=(e,n)=>[t.width/2+(e-H.principalPointX)*d,.5-(n-H.principalPointY)*d];for(let t=0;t<V;t++){c.set([7*e()-3.5,4*e()-2,4+8*e()],t*3);let[n,r]=W(c,t,s,H.focalLengthX),i=2*Math.PI*e(),a=t%4==0?65+75*e():1+17*e(),o=n+a*Math.cos(i),d=r+a*Math.sin(i);l.set([o,d],t*2),u.set(f(o,d),t*2)}return{source:c,target:l,observations:u,displayScale:d,seed:n,toWorld:f}}var ke=x({parameters:C,caption:`P3P fits a camera from synthetic 3D points and noisy pixel matches. Blue dots show reprojections. Lines link them to observed pixels, with rejected observations in orange.`,createInputs:G,build(e,t){let n=e.upload(`source`,`float32x3`,t.source),r=e.upload(`target`,`float32x2`,t.target),i=e.allocate(`pose-parameters`,`uint32`,11),a=e.allocate(`transform`,`float32`,13),o=e.allocate(`inliers`,`uint32`,V),s=e.allocate(`inlier-count`,`uint32`,1);return e.graph.add(new z({mode:`p3p`,source:n.view,target:r.view,parameters:i.view,hypothesisCount:48,maximumIterations:8,output:{transform:a.view,inliers:o.view,inlierCount:s.view,truncatedCost:e.allocate(`truncated-cost`,`float32`,1).view,validity:e.allocate(`validity`,`uint32`,1).view,status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}})),{outputs:{observations:e.upload(`observations`,`float32x2`,t.observations),transform:a,inliers:o,inlierCount:s},update:e=>i.write(D(`p3p`,{camera:{...H,focalLengthX:e.focalLengthX},inlierThreshold:e.inlierThreshold,correspondenceCount:V,seed:t.seed}))}},async afterRun({inputs:e,outputs:t,values:n,upload:r}){let[i,a]=await Promise.all([t.transform.buffer.readAsync(),t.inliers.buffer.readAsync()]),o=new Float32Array(i.buffer,i.byteOffset,13);if(!Number.isFinite(o[12]))return null;let s=new Uint32Array(a.buffer,a.byteOffset,V),c=[],l=[],u=[];for(let t=0;t<V;t++){let[r,i,a]=W(e.source,t,o,n.focalLengthX),d=e.observations[t*2],f=e.observations[t*2+1];if(s[t]||l.push(d,f),a<=0||!Number.isFinite(r)||!Number.isFinite(i))continue;let[p,m]=e.toWorld(r,i);c.push(p,m),u.push(d,f,p,m)}return{fitted:r(`fitted-pixels`,`float32x2`,Float32Array.from(c)),rejected:l.length?r(`rejected-pixels`,`float32x2`,Float32Array.from(l)):null,residuals:r(`pixel-residuals`,`float32x4`,Float32Array.from(u))}},interaction:S(C,{kind:`pad`,hint:`focal length and cutoff`,x:`focalLengthX`,y:`inlierThreshold`,decorate:(e,t,{inputs:n,outputs:r,peek:i})=>{let a=i(r.inlierCount)?.[0];return{glyphs:[{shape:`crosshair`,at:[t.x,t.y],size:5},{shape:`ring`,at:[t.x,t.y],radius:e.inlierThreshold*n.displayScale}],readout:`focalLengthX ${e.focalLengthX}px · inlierThreshold ${e.inlierThreshold}px${a===void 0?``:` · ${a}/${V} inliers`}`}}}),draw:({outputs:e,extra:t})=>[{layer:`dots`,positions:e.observations,context:!0,radius:4},...t?[{layer:`lines`,segments:t.residuals,color:Oe,alpha:.42},{layer:`dots`,positions:t.fitted,color:Oe,radius:2.8}]:[],...t?.rejected?[{layer:`dots`,positions:t.rejected,color:U,radius:3.1}]:[]]});export{ke as default};