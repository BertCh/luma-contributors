import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t,t as n}from"./splat-camera-BetDbJH-.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{C as o,N as s,O as c,P as l,_ as u,j as d,v as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as p,s as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as g}from"./splat-training-parameters-D_ksldL_.js";import{p as ee,r as _}from"./wgsl-common-BKrfDSni.js";import{u as v}from"./splat-frame-port-TZgT9z1c.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{b}from"./spatial-context-DmS4L1rK.js";import{a as te,i as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C}from"./pointer-overlay-BrluZLp7.js";import{n as w,o as T,t as E}from"./display-DupAEhRQ.js";import{r as D}from"./graph-k_NDdRny.js";import{gr as O}from"./entry-preview-BpX85BBF.js";var k=`gpu-splat-training-projection-adjoint`,A=256,j=2**16,ne=2**20,re=2**-8,ie=4096,M=1e-4,N=2**118,P=h,F=`
${_}
${ee}
${v}

const TRAINING_WORDS: u32 = 9u;
const COVARIANCE_WORDS: u32 = 6u;
const SCENE_GRADIENT_WORDS: u32 = 9u;
const CAMERA_GRADIENT_WORDS: u32 = 10u;
const CAMERA_ROW_WORDS: u32 = 11u;
const MAXIMUM_POSITION_MAGNITUDE: f32 = ${P(j)};
const MAXIMUM_COVARIANCE_MAGNITUDE: f32 = ${P(ne)};
const MAXIMUM_MEAN_MAGNITUDE: f32 = ${P(g)};
const MAXIMUM_LOG_DIAGONAL: f32 = ${P(3)};
const ROTATION_TOLERANCE: f32 = ${P(M)};

fn isProjectionFinite3(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getProjectionProduct3(first: f32, second: f32, third: f32) -> FrameDyadic {
  let parts = getFrameFloatParts(third);
  var product = getFrameScaledProduct(first, second, vec2u(0u, parts.mantissa), parts.exponent);
  product.negative ^= parts.negative;
  return product;
}

fn negateProjectionTerm(term: FrameDyadic) -> FrameDyadic {
  return FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}

struct ProjectionDyadicSum {
  value: FrameDyadic,
  resolved: bool,
}

fn sumProjectionTerms(terms: array<FrameDyadic, 9>) -> ProjectionDyadicSum {
  var exponent = FRAME_DYADIC_ZERO.exponent;
  for (var termIndex = 0u; termIndex < 9u; termIndex++) {
    if (terms[termIndex].words.x != 0u) { exponent = max(exponent, terms[termIndex].exponent); }
  }
  var sum = vec4u(0u);
  var discardedBits = false;
  for (var termIndex = 0u; termIndex < 9u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.x == 0u) { continue; }
    let shift = u32(exponent - term.exponent);
    let magnitude = shiftFrameWordsRight(term.words, shift);
    discardedBits = discardedBits || any(shiftFrameWordsLeft(magnitude, shift) != term.words);
    sum = addFrameWords(sum, select(magnitude, negateFrameWords(magnitude), term.negative != 0u));
  }
  let negative = (sum.x >> 31u) != 0u;
  let magnitude = select(sum, negateFrameWords(sum), negative);
  // Fewer than nine units can be discarded. If any were discarded, retain only results
  // with at least 34 leading bits so the sign is certified and the relative error is < 2^-30.
  let resolved = !discardedBits || getFrameLeadingBit(magnitude) >= 34;
  return ProjectionDyadicSum(normalizeFrameWords(magnitude, exponent, select(0u, 1u, negative)), resolved);
}

fn isProjectionPositive(sum: ProjectionDyadicSum) -> bool {
  return sum.resolved && sum.value.words.x != 0u && sum.value.negative == 0u;
}

fn isProjectionPositiveDefinite(first: vec3f, remaining: vec3f) -> bool {
  // Sylvester's criterion on the original float32 words, before a square root or division.
  if (!(first.x > 0.0)) { return false; }
  let leadingMinor = sumProjectionTerms(array<FrameDyadic, 9>(
    getFrameProduct(first.x, remaining.x), negateProjectionTerm(getFrameProduct(first.y, first.y)),
    FRAME_DYADIC_ZERO,
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO,
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO));
  if (!isProjectionPositive(leadingMinor)) { return false; }
  let determinant = sumProjectionTerms(array<FrameDyadic, 9>(
    getProjectionProduct3(first.x, remaining.x, remaining.z),
    getProjectionProduct3(first.y, first.z, remaining.y),
    getProjectionProduct3(first.y, first.z, remaining.y),
    negateProjectionTerm(getProjectionProduct3(first.x, remaining.y, remaining.y)),
    negateProjectionTerm(getProjectionProduct3(remaining.x, first.z, first.z)),
    negateProjectionTerm(getProjectionProduct3(remaining.z, first.y, first.y)),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO));
  return isProjectionPositive(determinant);
}

fn contractProjectionCovariance(left: vec3f, covariance: mat3x3f, right: vec3f) -> f32 {
  let sum = sumProjectionTerms(array<FrameDyadic, 9>(
    getProjectionProduct3(left.x, covariance[0].x, right.x),
    getProjectionProduct3(left.x, covariance[1].x, right.y),
    getProjectionProduct3(left.x, covariance[2].x, right.z),
    getProjectionProduct3(left.y, covariance[0].y, right.x),
    getProjectionProduct3(left.y, covariance[1].y, right.y),
    getProjectionProduct3(left.y, covariance[2].y, right.z),
    getProjectionProduct3(left.z, covariance[0].z, right.x),
    getProjectionProduct3(left.z, covariance[1].z, right.y),
    getProjectionProduct3(left.z, covariance[2].z, right.z)));
  if (!sum.resolved) { return getNaN(); }
  return getFrameDyadicValue(sum.value);
}

fn getProjectionCovarianceAxis(covariance: mat3x3f, axis: vec3f) -> vec3f {
  let first = getFrameCameraCoordinate(covariance[0], axis, 0.0);
  let second = getFrameCameraCoordinate(covariance[1], axis, 0.0);
  let third = getFrameCameraCoordinate(covariance[2], axis, 0.0);
  return vec3f(first, second, third);
}

fn getProjectionResidualComponent(vertical: f32, horizontal: f32, slope: f32) -> f32 {
  let residual = sumFrameTerms(getFrameProduct(vertical, 1.0),
    negateProjectionTerm(getFrameProduct(horizontal, slope)), FRAME_DYADIC_ZERO,
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return getFrameDyadicValue(residual);
}

fn readProjectionCameraColumn(word: u32) -> vec3f {
  return vec3f(camera[cameraOffset + word], camera[cameraOffset + word + 1u],
    camera[cameraOffset + word + 2u]);
}

fn isProjectionRotation(rotation: mat3x3f) -> bool {
  let first = rotation[0];
  let second = rotation[1];
  let third = rotation[2];
  if (!isProjectionFinite3(first) || !isProjectionFinite3(second) || !isProjectionFinite3(third)) {
    return false;
  }
  return all(abs(vec3f(dot(first, first), dot(second, second), dot(third, third)) - vec3f(1.0))
      <= vec3f(ROTATION_TOLERANCE)) &&
    all(abs(vec3f(dot(first, second), dot(first, third), dot(second, third)))
      <= vec3f(ROTATION_TOLERANCE)) && dot(cross(first, second), third) > 0.0;
}

// Local temporaries only. The storage ABI uses scalar words, including the packed XYZ rows.
struct TrainingProjection {
  valid: bool,
  pixelMean: vec2f,
  // [log(Lxx), Lyx, log(Lyy)] for the unchanged projected training step.
  weightCovariance: vec3f,
  centre: vec3f,
  rotatedPosition: vec3f,
  rotation: mat3x3f,
  covariance: mat3x3f,
  ratio: vec2f,
  focalOverDepth: vec2f,
  cameraHorizontal: vec3f,
  cameraVertical: vec3f,
  worldHorizontal: vec3f,
  worldVertical: vec3f,
}

fn projectTrainingGaussian(rowIndex: u32) -> TrainingProjection {
  var result: TrainingProjection;
  let positionWord = positionsOffset + rowIndex * 3u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u],
    positions[positionWord + 2u]);
  let rotation = mat3x3f(readProjectionCameraColumn(0u), readProjectionCameraColumn(4u),
    readProjectionCameraColumn(8u));
  let translation = readProjectionCameraColumn(12u);
  let focalLength = vec2f(camera[cameraOffset + ${t.scaleX}u],
    camera[cameraOffset + ${t.scaleY}u]);
  let principalPoint = vec2f(camera[cameraOffset + ${t.principalPointX}u],
    camera[cameraOffset + ${t.principalPointY}u]);
  let nearDepth = camera[cameraOffset + ${t.near}u];
  let farDepth = camera[cameraOffset + ${t.far}u];
  if (!isProjectionFinite3(position) || !isProjectionFinite3(translation) ||
      any(abs(position) > vec3f(MAXIMUM_POSITION_MAGNITUDE)) ||
      any(abs(translation) > vec3f(MAXIMUM_POSITION_MAGNITUDE)) ||
      !isProjectionRotation(rotation) ||
      !all(vec4f(camera[cameraOffset + 3u], camera[cameraOffset + 7u], camera[cameraOffset + 11u],
        camera[cameraOffset + 15u]) == vec4f(0.0, 0.0, 0.0, 1.0)) ||
      !isFiniteValue(focalLength.x) || !isFiniteValue(focalLength.y) ||
      any(focalLength <= vec2f(0.0)) ||
      any(focalLength > vec2f(${P(ie)})) ||
      !isFiniteValue(principalPoint.x) || !isFiniteValue(principalPoint.y) ||
      any(abs(principalPoint) > vec2f(MAXIMUM_MEAN_MAGNITUDE)) ||
      !isFiniteValue(nearDepth) || !isFiniteValue(farDepth) || nearDepth <= 0.0 ||
      farDepth <= nearDepth) {
    return result;
  }

  let centre = getSplatCameraSpacePoint(position, rotation, translation);
  if (!isProjectionFinite3(centre) || centre.z <= ${P(re)} ||
      centre.z <= nearDepth || centre.z >= farDepth) {
    return result;
  }
  let pixelMean = vec2f(getSplatPerspectivePixelCoordinate(centre.x, focalLength.x, centre.z),
    getSplatPerspectivePixelCoordinate(centre.y, focalLength.y, centre.z)) + principalPoint;
  if (!isFiniteValue(pixelMean.x) || !isFiniteValue(pixelMean.y) ||
      any(abs(pixelMean) > vec2f(MAXIMUM_MEAN_MAGNITUDE))) {
    return result;
  }

  let covarianceWord = covariancesOffset + rowIndex * COVARIANCE_WORDS;
  let first = vec3f(covariances[covarianceWord], covariances[covarianceWord + 1u],
    covariances[covarianceWord + 2u]);
  let remaining = vec3f(covariances[covarianceWord + 3u], covariances[covarianceWord + 4u],
    covariances[covarianceWord + 5u]);
  if (!isProjectionFinite3(first) || !isProjectionFinite3(remaining) ||
      any(abs(first) > vec3f(MAXIMUM_COVARIANCE_MAGNITUDE)) ||
      any(abs(remaining) > vec3f(MAXIMUM_COVARIANCE_MAGNITUDE))) {
    return result;
  }
  if (!isProjectionPositiveDefinite(first, remaining)) { return result; }
  let covariance = mat3x3f(first, vec3f(first.y, remaining.xy), vec3f(first.z, remaining.yz));

  let ratio = centre.xy / centre.z;
  let focalOverDepth = focalLength / centre.z;
  let cameraHorizontal = focalOverDepth.x * vec3f(1.0, 0.0, -ratio.x);
  let cameraVertical = focalOverDepth.y * vec3f(0.0, 1.0, -ratio.y);
  let worldHorizontal = transpose(rotation) * cameraHorizontal;
  let worldVertical = transpose(rotation) * cameraVertical;
  let varianceX = contractProjectionCovariance(worldHorizontal, covariance, worldHorizontal);
  let covarianceXY = contractProjectionCovariance(worldHorizontal, covariance, worldVertical);
  if (!isFiniteValue(varianceX) || !isFiniteValue(covarianceXY) || varianceX <= 0.0) {
    return result;
  }
  let horizontalLength = sqrt(varianceX);
  let logDiagonalX = log(horizontalLength);
  if (!isFiniteValue(logDiagonalX) || abs(logDiagonalX) > MAXIMUM_LOG_DIAGONAL) { return result; }
  let skew = covarianceXY / horizontalLength;
  if (!isFiniteValue(skew) || abs(skew) > ${P(16)}) { return result; }
  // The Schur complement is the variance of Y - (XY / XX) X. Contract that residual axis
  // against the original covariance, without subtracting separately rounded screen variances.
  let slope = covarianceXY / varianceX;
  let residualAxis = vec3f(
    getProjectionResidualComponent(worldVertical.x, worldHorizontal.x, slope),
    getProjectionResidualComponent(worldVertical.y, worldHorizontal.y, slope),
    getProjectionResidualComponent(worldVertical.z, worldHorizontal.z, slope));
  if (!isProjectionFinite3(residualAxis)) { return result; }
  let residualVariance = contractProjectionCovariance(residualAxis, covariance, residualAxis);
  if (!isFiniteValue(residualVariance) || residualVariance <= 0.0) { return result; }
  let logDiagonalY = log(sqrt(residualVariance));
  if (!isFiniteValue(logDiagonalY) || abs(logDiagonalY) > MAXIMUM_LOG_DIAGONAL) {
    return result;
  }

  result.valid = true;
  result.pixelMean = pixelMean;
  result.weightCovariance = vec3f(logDiagonalX, skew, logDiagonalY);
  result.centre = centre;
  result.rotatedPosition = getSplatCameraSpacePoint(position, rotation, vec3f(0.0));
  result.rotation = rotation;
  result.covariance = covariance;
  result.ratio = ratio;
  result.focalOverDepth = focalOverDepth;
  result.cameraHorizontal = cameraHorizontal;
  result.cameraVertical = cameraVertical;
  result.worldHorizontal = worldHorizontal;
  result.worldVertical = worldVertical;
  return result;
}`,I=`
  let projection = projectTrainingGaussian(index);
  let appearanceWord = appearanceOffset + 4u * index;
  let color = vec3f(appearance[appearanceWord], appearance[appearanceWord + 1u],
    appearance[appearanceWord + 2u]);
  let opacityLogit = appearance[appearanceWord + 3u];
  let valid = projection.valid && isProjectionFinite3(color) &&
    all(abs(color) <= vec3f(${P(16)})) &&
    isFiniteValue(opacityLogit) && abs(opacityLogit) <= ${P(32)};
  validity[validityOffset + index] = select(0u, 1u, valid);
  invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
  let outputWord = weightsOffset + TRAINING_WORDS * index;
  if (!valid) {
    depths[depthsOffset + index] = getNaN();
    for (var component = 0u; component < TRAINING_WORDS; component++) {
      weights[outputWord + component] = getNaN();
    }
    return;
  }
  depths[depthsOffset + index] = projection.centre.z;
  weights[outputWord] = color.x;
  weights[outputWord + 1u] = color.y;
  weights[outputWord + 2u] = color.z;
  weights[outputWord + 3u] = opacityLogit;
  weights[outputWord + 4u] = projection.pixelMean.x;
  weights[outputWord + 5u] = projection.pixelMean.y;
  weights[outputWord + 6u] = projection.weightCovariance.x;
  weights[outputWord + 7u] = projection.weightCovariance.y;
  weights[outputWord + 8u] = projection.weightCovariance.z;
`,L=`
${F}

struct TrainingProjectionAdjoint {
  scene: array<f32, SCENE_GRADIENT_WORDS>,
  cameraTerms: array<f32, CAMERA_GRADIENT_WORDS>,
}

fn getProjectionMagnitudeExponent(value: f32) -> i32 {
  // Upper exponent bound, clamped to zero so a shrinking factor cannot conceal an overflow
  // in an earlier multiplication. Inputs are finite, including the unweighted contractions.
  return max(0, i32((bitcast<u32>(abs(value)) >> 23u) & 255u) - 126);
}

fn fitsProjectionPullback(projection: TrainingProjection, cotangentMagnitude: f32,
    covarianceHorizontal: vec3f, covarianceVertical: vec3f) -> bool {
  let cotangentExponent = getProjectionMagnitudeExponent(cotangentMagnitude);
  let covarianceAxisExponent = getProjectionMagnitudeExponent(max(
    getFrameLargestMagnitude(covarianceHorizontal), getFrameLargestMagnitude(covarianceVertical)));
  let worldAxisExponent = getProjectionMagnitudeExponent(max(
    getFrameLargestMagnitude(projection.worldHorizontal), getFrameLargestMagnitude(projection.worldVertical)));
  let cameraAxisExponent = getProjectionMagnitudeExponent(max(
    getFrameLargestMagnitude(projection.cameraHorizontal), getFrameLargestMagnitude(projection.cameraVertical)));
  let ratioExponent = getProjectionMagnitudeExponent(max(abs(projection.ratio.x), abs(projection.ratio.y)));
  let scaleExponent = getProjectionMagnitudeExponent(max(projection.focalOverDepth.x, projection.focalOverDepth.y));
  let inverseDepthExponent = getProjectionMagnitudeExponent(1.0 / projection.centre.z);
  let positionExponent = getProjectionMagnitudeExponent(getFrameLargestMagnitude(projection.rotatedPosition));
  // Two covariance terms and the factor of two cost two bits. A rotation costs three
  // more bits, bounding its three entries of magnitude < 2 per output component.
  let cameraBar = covarianceAxisExponent + 5;
  let centreBar = max(cameraAxisExponent + 2,
    cameraBar + ratioExponent + scaleExponent + inverseDepthExponent + 4) + 1;
  let rotationBar = max(centreBar + positionExponent, cameraBar + cameraAxisExponent) + 3;
  let focalBar = max(ratioExponent, cameraBar + ratioExponent + inverseDepthExponent + 1) + 1;
  let bound = max(max(centreBar + 3, rotationBar), max(focalBar, 2 * worldAxisExponent + 4));
  return cotangentExponent + bound <= 126;
}

fn differentiateTrainingProjection(projection: TrainingProjection, meanAdjoint: vec2f,
    covarianceAdjoint: vec3f, depthAdjoint: f32, covarianceHorizontal: vec3f,
    covarianceVertical: vec3f) -> TrainingProjectionAdjoint {
  let horizontal = projection.worldHorizontal;
  let vertical = projection.worldVertical;
  // The input cotangent is for one symmetric screen XY entry, so it appears once in each row.
  let worldHorizontalAdjoint = covarianceAdjoint.x * (2.0 * covarianceHorizontal) +
    covarianceAdjoint.y * covarianceVertical;
  let worldVerticalAdjoint = covarianceAdjoint.y * covarianceHorizontal +
    covarianceAdjoint.z * (2.0 * covarianceVertical);
  let cameraHorizontalAdjoint = projection.rotation * worldHorizontalAdjoint;
  let cameraVerticalAdjoint = projection.rotation * worldVerticalAdjoint;
  let ratio = projection.ratio;
  let focalOverDepth = projection.focalOverDepth;
  let inverseDepth = 1.0 / projection.centre.z;
  // J = [[fx/z, 0, -fx*x/z²], [0, fy/z, -fy*y/z²]]. Vary both z powers in J's last column.
  let centreAdjoint = meanAdjoint.x * projection.cameraHorizontal +
    meanAdjoint.y * projection.cameraVertical + vec3f(0.0, 0.0, depthAdjoint) +
    inverseDepth * vec3f(
      -focalOverDepth.x * cameraHorizontalAdjoint.z,
      -focalOverDepth.y * cameraVerticalAdjoint.z,
      focalOverDepth.x * (-cameraHorizontalAdjoint.x + 2.0 * ratio.x * cameraHorizontalAdjoint.z) +
      focalOverDepth.y * (-cameraVerticalAdjoint.y + 2.0 * ratio.y * cameraVerticalAdjoint.z));
  let positionAdjoint = transpose(projection.rotation) * centreAdjoint;
  // For C = Cᵀ, a packed off-diagonal word varies both entries of the full matrix.
  let diagonalAdjoint = covarianceAdjoint.x * (horizontal * horizontal) +
    covarianceAdjoint.y * (horizontal * vertical) + covarianceAdjoint.z * (vertical * vertical);
  let crossAdjoint = covarianceAdjoint.x * (2.0 * horizontal.xxy * horizontal.yzz) +
    covarianceAdjoint.y * (horizontal.xxy * vertical.yzz + vertical.xxy * horizontal.yzz) +
    covarianceAdjoint.z * (2.0 * vertical.xxy * vertical.yzz);
  // dR = [dRotation]× R with additive translation held fixed in camera coordinates.
  let rotationAdjoint = cross(projection.rotatedPosition, centreAdjoint) +
    cross(cameraHorizontalAdjoint, projection.cameraHorizontal) +
    cross(cameraVerticalAdjoint, projection.cameraVertical);
  let focalAdjoint = meanAdjoint * ratio + inverseDepth * vec2f(
    cameraHorizontalAdjoint.x - ratio.x * cameraHorizontalAdjoint.z,
    cameraVerticalAdjoint.y - ratio.y * cameraVerticalAdjoint.z);
  return TrainingProjectionAdjoint(
    array<f32, SCENE_GRADIENT_WORDS>(positionAdjoint.x, positionAdjoint.y, positionAdjoint.z,
      diagonalAdjoint.x, crossAdjoint.x, crossAdjoint.y, diagonalAdjoint.y, crossAdjoint.z,
      diagonalAdjoint.z),
    array<f32, CAMERA_GRADIENT_WORDS>(rotationAdjoint.x, rotationAdjoint.y, rotationAdjoint.z,
      centreAdjoint.x, centreAdjoint.y, centreAdjoint.z, focalAdjoint.x, focalAdjoint.y,
      meanAdjoint.x, meanAdjoint.y));
}`;function R(e){return`
  let projection = projectTrainingGaussian(index);
  let inputWord = projectedGradientsOffset + TRAINING_WORDS * index;
  let meanAdjoint = vec2f(projectedGradients[inputWord + 4u], projectedGradients[inputWord + 5u]);
  let covarianceAdjoint = vec3f(projectedGradients[inputWord + 6u],
    projectedGradients[inputWord + 7u], projectedGradients[inputWord + 8u]);
  let depthAdjoint = ${e?`depthAdjoints[depthAdjointsOffset + index]`:`0.0`};
  var adjoint: TrainingProjectionAdjoint;
  var valid = projection.valid && projectionValidity[projectionValidityOffset + index] != 0u &&
    isProjectionFinite3(vec3f(meanAdjoint, depthAdjoint)) &&
    isProjectionFinite3(covarianceAdjoint);
  if (valid) {
    let covarianceHorizontal = getProjectionCovarianceAxis(projection.covariance, projection.worldHorizontal);
    let covarianceVertical = getProjectionCovarianceAxis(projection.covariance, projection.worldVertical);
    let cotangentMagnitude = max(getFrameLargestMagnitude(vec3f(meanAdjoint, depthAdjoint)),
      getFrameLargestMagnitude(covarianceAdjoint));
    valid = isProjectionFinite3(covarianceHorizontal) && isProjectionFinite3(covarianceVertical) &&
      fitsProjectionPullback(projection, cotangentMagnitude, covarianceHorizontal, covarianceVertical);
    if (valid) {
      adjoint = differentiateTrainingProjection(projection, meanAdjoint, covarianceAdjoint, depthAdjoint,
        covarianceHorizontal, covarianceVertical);
    }
    for (var component = 0u; component < SCENE_GRADIENT_WORDS; component++) {
      valid = valid && isFiniteValue(adjoint.scene[component]);
    }
    for (var component = 0u; component < CAMERA_GRADIENT_WORDS; component++) {
      let value = adjoint.cameraTerms[component];
      valid = valid && isFiniteValue(value) &&
        abs(value) <= ${P(N)};
    }
  }
  let sceneWord = gradientsOffset + SCENE_GRADIENT_WORDS * index;
  for (var component = 0u; component < SCENE_GRADIENT_WORDS; component++) {
    gradients[sceneWord + component] = select(getNaN(), adjoint.scene[component], valid);
  }
  let cameraWord = cameraPartialsOffset + CAMERA_ROW_WORDS * index;
  for (var component = 0u; component < CAMERA_GRADIENT_WORDS; component++) {
    cameraPartials[cameraWord + component] = select(0.0, adjoint.cameraTerms[component], valid);
  }
  cameraPartials[cameraWord + CAMERA_GRADIENT_WORDS] = select(1.0, 0.0, valid);
`}var z=[`complete`,`invalidCount`,`approximation`];function B(e,t,n,r,i){d(n,[r],`${e} ${t}`,e),s(e,t,n,i)}function V(e,t){let{positions:n,covariances:r,camera:i}=t;d(n,[`float32x3`],`${e} positions`,e);let a=n.length;return u(e,`positions.length`,a,1,A,`GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS`),B(e,`covariances`,r,`float32`,a*6),B(e,`camera`,i,`float32`,24),{splatCount:a,spatialContext:b(e,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]})}}function H(t,n){e(t,typeof n==`object`&&!!n,`output.status must be an object`);let r=a(t,n,z);for(let e of z)B(t,`output.status.${e}`,r[e],`uint32`,1);return r}function U(e,t,n,r,i){let a={"output.status.complete":r.complete,"output.status.invalidCount":r.invalidCount,"output.status.approximation":r.approximation},o={...i,...a};x(e,{...n,...o},{separateDispatches:!0}),x(e,n),x(e,o),l(e,n,t);for(let[n,r]of Object.entries(t))x(e,{...o,[n]:r},{separateDispatches:!0});return{...t,...n,...o}}function W(e,t,n,r,i,a){te(e,t,n),c(t,`storage bindings per projection kernel`,r,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let s=(a?i*11:i)*Uint32Array.BYTES_PER_ELEMENT;o(e.device,t,`projection scratch`,s,`reduce positions.length`),u(t,`projection scratch byteLength`,s,0,e.device.limits.maxBufferSize)}function G(e,t,n,i,a){let o=r(e,`${t}-invalid-count`,`uint32`,1),s=p;return[...new y({id:`${t}-reduce-invalid`,input:i,output:o,operation:`sum`}).getCommandNodes(e),m(e,{id:`${t}-publish`,operation:n,variant:`publish`,invocationCount:1,bindings:[s(`invalidCount`,o),s(`complete`,a.complete,`read_write`),s(`publishedInvalidCount`,a.invalidCount,`read_write`),s(`approximation`,a.approximation,`read_write`)],body:`
  let rejected = invalidCount[invalidCountOffset];
  complete[completeOffset] = select(0u, 1u, rejected == 0u);
  publishedInvalidCount[publishedInvalidCountOffset] = rejected;
  approximation[approximationOffset] = 1u;`})]}var K=`GPUSplatTrainingProjection`,q=class{id;output;spatialContext;estimatedCommandNodeCount=4;props;bindings;splatCount;constructor(t){let n=i(t,[`id`,`positions`,`covariances`,`camera`,`spatialContext`,`appearance`,`output`]),r=n.id??`gpu-splat-training-projection`;this.id=r;let{splatCount:a,spatialContext:o}=V(r,n),{positions:s,covariances:c,camera:l,appearance:u}=n;B(r,`appearance`,u,`float32x4`,a),e(r,n.output!=null,`output must be given`);let d=i(n.output,[`depths`,`weights`,`validity`,`status`]),{depths:p,weights:m,validity:h}=d,g=H(r,d.status);B(r,`output.depths`,p,`float32`,a),B(r,`output.weights`,m,`float32`,a*9),B(r,`output.validity`,h,`uint32`,a),this.bindings=U(r,{positions:s,covariances:c,camera:l,appearance:u},{"output.depths":p,"output.weights":m,"output.validity":h},g),f(r,this.estimatedCommandNodeCount),this.props=n,this.output=Object.freeze({...d,status:g}),this.splatCount=a,this.spatialContext=o}getCommandNodes(e){let{id:t,props:n,output:i,splatCount:a}=this;W(e,t,this.bindings,8,a,!1);let o=r(e,`${t}-invalid-rows`,`uint32`,a),s=p;return[m(e,{id:`${t}-project`,operation:K,variant:`perspective`,invocationCount:a,bindings:[s(`positions`,n.positions),s(`covariances`,n.covariances),s(`camera`,n.camera),s(`appearance`,n.appearance),s(`weights`,i.weights,`read_write`),s(`depths`,i.depths,`read_write`),s(`validity`,i.validity,`read_write`),s(`invalidRows`,o,`read_write`)],declarations:F,body:I}),...G(e,t,K,o,i.status)]}},J=100,ae=58,Y=[45,29],X=48,oe=[`complete`,`invalidCount`,`approximation`];function Z(e,t){return D(e,t,oe).views}function Q({world:e}){return{world:e,positions:Float32Array.of(-4,-.8,4.4,-.1,.45,3.25),covariances:Float32Array.from([.31,-.045,.061,.24,-.033,.37,.17,.036,-.029,.25,.04,.31]),appearance:Float32Array.of(.1,.8,.4,-.3,.7,.2,.1,.4)}}function $(e,t,r){let i=({focalLengthX:e,focalLengthY:t})=>n({kind:`perspective`,viewMatrix:[.8,0,-.6,0,0,1,0,0,.6,0,.8,0,-.3,.2,.6,1],focalLength:[e,t],principalPoint:Y,near:.5,far:8}),a=e.upload(`positions`,`float32x3`,t.positions),o=e.upload(`covariances`,`float32`,t.covariances),s=e.upload(`camera`,`float32`,i(r)),c=e.upload(`appearance`,`float32x4`,t.appearance),l=a.length,u=e.allocate(`projected-weights`,`float32`,l*9),d=e.allocate(`depths`,`float32`,l),f=e.allocate(`projection-validity`,`uint32`,l),p={positions:a.view,covariances:o.view,camera:s.view};return e.graph.add(new q({...p,appearance:c.view,output:{weights:u.view,depths:d.view,validity:f.view,status:Z(e,`projection`)}})),{scene:p,splatCount:l,weights:u,validity:f,update:e=>s.write(i(e))}}var se=S({parameters:O,caption:`Two-standard-deviation outlines from projected covariance. The dot marks the principal point.`,createInputs:Q,build(e,t,n){let{splatCount:r,weights:i,validity:a,update:o}=$(e,t,n),s=t.world.width/J,c=t.world.height/ae,l=e.upload(`principal-point`,`float32x2`,Float32Array.of(Y[0]*s,t.world.height-Y[1]*c)),u=e.allocate(`ellipse-segments`,`float32x4`,r*X);return w(e,{id:`display-projection-ellipses`,count:u.length,bindings:{weights:{buffer:i,type:`f32`,access:`read`},validity:{buffer:a,type:`u32`,access:`read`},ellipses:{buffer:u,type:`f32`,access:`read_write`}},declarations:`
fn ellipsePoint(angle: f32, centre: vec2f, factor: vec3f) -> vec2f {
  let direction = 2.0 * vec2f(cos(angle), sin(angle));
  let pixel = centre + vec2f(factor.x * direction.x, dot(factor.yz, direction));
  return vec2f(pixel.x * ${T(s)},
    ${T(t.world.height)} - pixel.y * ${T(c)});
}`,body:`
let splat = index / ${X}u;
let segment = index % ${X}u;
let word = weightsOffset + splat * 9u;
var endpoints = vec4f(${E});
if (validity[validityOffset + splat] != 0u) {
  let centre = vec2f(weights[word + 4u], weights[word + 5u]);
  let factor = vec3f(exp(weights[word + 6u]), weights[word + 7u], exp(weights[word + 8u]));
  let angleStep = 6.28318530718 / ${T(X)};
  endpoints = vec4f(ellipsePoint(f32(segment) * angleStep, centre, factor),
    ellipsePoint(f32(segment + 1u) * angleStep, centre, factor));
}
let destination = ellipsesOffset + index * 4u;
ellipses[destination] = endpoints.x;
ellipses[destination + 1u] = endpoints.y;
ellipses[destination + 2u] = endpoints.z;
ellipses[destination + 3u] = endpoints.w;`}),{outputs:{principalPoint:l,ellipses:u},update:o}},interaction:C(O,{kind:`pad`,hint:`adjust focal lengths`,x:`focalLengthX`,y:`focalLengthY`,decorate({focalLengthX:e,focalLengthY:t},n){return{glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`focalLength ${e} × ${t} px`}}}),draw:({outputs:e})=>[{layer:`dots`,positions:e.principalPoint,context:!0,radius:3},{layer:`lines`,segments:e.ellipses,radius:1.8}]});export{V as a,$ as addTrainingProjection,Z as allocateTrainingProjectionStatus,A as c,Q as createTrainingProjectionInputs,se as default,B as i,k as l,W as n,L as o,U as r,R as s,H as t};