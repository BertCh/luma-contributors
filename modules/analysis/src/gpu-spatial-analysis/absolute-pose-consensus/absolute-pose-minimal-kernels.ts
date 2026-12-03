// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/index';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import type {GPUAbsolutePoseConsensusMode} from './absolute-pose-consensus-parameters';

// Horn's quaternion eigenproblem has four components, with bounded Jacobi work per fit.
const POSE_HORN_ORDER = 4;
const POSE_HORN_MAXIMUM_SWEEPS = 24;

export const ABSOLUTE_POSE_HORN_WGSL = /* wgsl */ `
${getSymmetricEigenWGSL(POSE_HORN_ORDER)}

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
  var matrix = array<f32, ${POSE_HORN_ORDER ** 2}>(
    xx + yy + zz, 0.0, 0.0, 0.0,
    yz - zy, xx - yy - zz, 0.0, 0.0,
    zx - xz, xy + yx, -xx + yy - zz, 0.0,
    xy - yx, zx + xz, yz + zy, -xx - yy + zz
  );
  var vectors: array<f32, ${POSE_HORN_ORDER ** 2}>;
  let eigen = getSymmetricEigen_${POSE_HORN_ORDER}(&matrix, &vectors, ${POSE_HORN_ORDER}u, ${POSE_HORN_MAXIMUM_SWEEPS}u, 1e-7);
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
`;

const RIGID_SAMPLE_WGSL = /* wgsl */ `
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
`;

const GRUNERT_WGSL = /* wgsl */ `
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
`;

const DLT_WGSL = /* wgsl */ `
${getSymmetricEigenWGSL(12)}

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
`;

export function getAbsolutePoseMinimalWGSL(mode: GPUAbsolutePoseConsensusMode): string {
  return /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}
${ABSOLUTE_POSE_HORN_WGSL}
${mode === 'dlt' ? DLT_WGSL : RIGID_SAMPLE_WGSL}
${mode === 'p3p' ? GRUNERT_WGSL : ''}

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
`;
}
