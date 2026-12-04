// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {getSymmetricEigenWGSL} from '../../../analysis-core/kernels/symmetric-eigen-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  getPointCloudICPMergeSource,
  POINT_CLOUD_ICP_MERGE_BLOCK_COUNT
} from '../pointcloud-icp-reduction';
import {POINT_CLOUD_PLANE_ICP_BLOCK_WORDS} from '../pointcloud-plane-icp';

// Match GPUPointCloudFeatures.output.covariance.
export const GENERALIZED_ICP_COVARIANCE_WORDS = 6;
// Weight, rotated source position (3), weighted whitened residual (3), lower whitening matrix (6),
// covariance contribution to the three angular Jacobian columns (9), matched target position (3).
export const GENERALIZED_ICP_PAIR_WORDS = 25;
// The centered 6 by 6 pose system, followed by a target centroid (3) and target scatter (9).
export const GENERALIZED_ICP_MOMENT_WORDS = POINT_CLOUD_PLANE_ICP_BLOCK_WORDS + 12;
// Float32 Cholesky rejects pivots near its rounding noise on the equilibrated systems.
const COVARIANCE_PIVOT_TOLERANCE = 1e-6;
const REGISTRATION_PIVOT_TOLERANCE = 1e-5;
const TARGET_SCATTER_RANK_TOLERANCE = 1e-6;
// Limit each linearized solve to a small angular step before updating correspondences and weights.
const MAXIMUM_ROTATION_STEP = 0.25;

export const GENERALIZED_ICP_COVARIANCE_WGSL =
  IS_FINITE_VALUE_WGSL +
  getDenseCholeskyWGSL(3) +
  /* wgsl */ `
fn covarianceFromWords(diagonalX: f32, crossXY: f32, crossXZ: f32,
    diagonalY: f32, crossYZ: f32, diagonalZ: f32) -> mat3x3f {
  return mat3x3f(
    vec3f(diagonalX, crossXY, crossXZ),
    vec3f(crossXY, diagonalY, crossYZ),
    vec3f(crossXZ, crossYZ, diagonalZ)
  );
}

fn factorCovariance(covariance: mat3x3f, lower: ptr<function, array<f32, 9>>) -> DenseCholesky_3 {
  for (var row = 0u; row < 3u; row++) {
    for (var column = 0u; column <= row; column++) {
      (*lower)[row * 3u + column] = covariance[column][row];
    }
  }
  return factorDenseCholesky_3(lower, 3u, true, ${COVARIANCE_PIVOT_TOLERANCE});
}

fn covarianceJacobianColumn(
    rotatedSourceCovariance: mat3x3f, whitening: mat3x3f, residual: vec3f, axis: vec3f
) -> vec3f {
  let left = mat3x3f(
    cross(axis, rotatedSourceCovariance[0]),
    cross(axis, rotatedSourceCovariance[1]),
    cross(axis, rotatedSourceCovariance[2])
  );
  // C' = [axis]× S - S [axis]×, with S = R C_source Rᵀ. If C = A Aᵀ,
  // W = A⁻¹ is lower triangular, and W C' Wᵀ = W A' + (W A')ᵀ.
  // Taking the lower triangle and halving the diagonal gives W A'.
  let transformed = whitening * (left + transpose(left)) * transpose(whitening);
  let lower = mat3x3f(
    vec3f(0.5 * transformed[0][0], transformed[0][1], transformed[0][2]),
    vec3f(0.0, 0.5 * transformed[1][1], transformed[1][2]),
    vec3f(0.0, 0.0, 0.5 * transformed[2][2])
  );
  // The normal equations use minus the residual derivative, as for the position term.
  return lower * residual;
}
`;

export const GENERALIZED_ICP_VALIDATE_COVARIANCE_BODY = /* wgsl */ `
let base = covarianceWordsOffset + index * ${GENERALIZED_ICP_COVARIANCE_WORDS}u;
let covariance = covarianceFromWords(
  covarianceWords[base], covarianceWords[base + 1u], covarianceWords[base + 2u],
  covarianceWords[base + 3u], covarianceWords[base + 4u], covarianceWords[base + 5u]
);
var lower: array<f32, 9>;
if (factorCovariance(covariance, &lower).status != 0u) {
  atomicStore(&invalidCovariance[invalidCovarianceOffset], 1u);
}
`;

/** Whiten in the target frame with L⁻¹D, where LLᵀ = D (C_target + R C_source Rᵀ) D. */
export function getGeneralizedICPPairBody(loadTransform: string, weightSource: string): string {
  return /* wgsl */ `
let base = index * ${GENERALIZED_ICP_PAIR_WORDS}u;
writePairs(base, 0.0);
let matchedRow = readMatchIds(index);
if (matchedRow == 0xffffffffu) { return; }
${loadTransform}
let sourceBase = index * ${GENERALIZED_ICP_COVARIANCE_WORDS}u;
let targetBase = matchedRow * ${GENERALIZED_ICP_COVARIANCE_WORDS}u;
let sourceMatrix = covarianceFromWords(
  readSourceCovariance(sourceBase), readSourceCovariance(sourceBase + 1u),
  readSourceCovariance(sourceBase + 2u), readSourceCovariance(sourceBase + 3u),
  readSourceCovariance(sourceBase + 4u), readSourceCovariance(sourceBase + 5u)
);
let targetMatrix = covarianceFromWords(
  readTargetCovariance(targetBase), readTargetCovariance(targetBase + 1u),
  readTargetCovariance(targetBase + 2u), readTargetCovariance(targetBase + 3u),
  readTargetCovariance(targetBase + 4u), readTargetCovariance(targetBase + 5u)
);
var lower: array<f32, 9>;
let rotatedSourceCovariance = rotation * sourceMatrix * transpose(rotation);
let factorization = factorCovariance(targetMatrix + rotatedSourceCovariance, &lower);
if (factorization.status != 0u) { return; }

// Solve L W = D by rows. W is triangular because D is diagonal.
var whitenFirst = vec3f(factorization.scale[0] / lower[0], 0.0, 0.0);
var whitenSecond = vec3f(-lower[3] * whitenFirst.x, factorization.scale[1], 0.0) / lower[4];
var whitenThird =
  (vec3f(0.0, 0.0, factorization.scale[2]) - lower[6] * whitenFirst - lower[7] * whitenSecond) / lower[8];
let position = rotation * readSource(index);
let matchedPosition = readTargetPositions(matchedRow);
let difference = matchedPosition - (position + translation);
var residual = vec3f(dot(whitenFirst, difference), dot(whitenSecond, difference), dot(whitenThird, difference));
// Three squares at this component limit still sum to a finite float32.
if (any(abs(residual) > vec3f(0x1p+63f))) { return; }
let distanceSquared = dot(residual, residual);
if (!isFiniteValue(distanceSquared)) { return; }
${weightSource}
if (!(weight > 0.0) || !isFiniteValue(weight)) { return; }
let rootWeight = sqrt(weight);
let whitening = transpose(mat3x3f(whitenFirst, whitenSecond, whitenThird));
var covarianceColumns: mat3x3f;
for (var axis = 0u; axis < 3u; axis++) {
  var generator = vec3f(0.0);
  generator[axis] = 1.0;
  let column = rootWeight * covarianceJacobianColumn(
    rotatedSourceCovariance, whitening, residual, generator
  );
  if (!isFiniteValue(column.x) || !isFiniteValue(column.y) || !isFiniteValue(column.z)) { return; }
  covarianceColumns[axis] = column;
}
whitenFirst *= rootWeight;
whitenSecond *= rootWeight;
whitenThird *= rootWeight;
residual *= rootWeight;
if (!isFiniteValue(whitenFirst.x) || !isFiniteValue(whitenSecond.x) || !isFiniteValue(whitenSecond.y) ||
    !isFiniteValue(whitenThird.x) || !isFiniteValue(whitenThird.y) || !isFiniteValue(whitenThird.z)) { return; }
writePairs(base, weight);
writePairs(base + 1u, position.x);
writePairs(base + 2u, position.y);
writePairs(base + 3u, position.z);
writePairs(base + 4u, residual.x);
writePairs(base + 5u, residual.y);
writePairs(base + 6u, residual.z);
writePairs(base + 7u, whitenFirst.x);
writePairs(base + 8u, whitenSecond.x);
writePairs(base + 9u, whitenSecond.y);
writePairs(base + 10u, whitenThird.x);
writePairs(base + 11u, whitenThird.y);
writePairs(base + 12u, whitenThird.z);
for (var axis = 0u; axis < 3u; axis++) {
  for (var component = 0u; component < 3u; component++) {
    writePairs(base + 13u + axis * 3u + component, covarianceColumns[axis][component]);
  }
}
writePairs(base + 22u, matchedPosition.x);
writePairs(base + 23u, matchedPosition.y);
writePairs(base + 24u, matchedPosition.z);
`;
}

/** Accumulate the plane solver's layout. A whitened row w has Jacobian [offset × w, w]. */
export function getGeneralizedICPMomentsBody(sourceCount: number): string {
  const blockSize = POINT_CLOUD_ICP_MERGE_BLOCK_COUNT;
  return /* wgsl */ `
let begin = index * ${blockSize}u;
let end = min(begin + ${blockSize}u, ${sourceCount}u);
var centre = vec3f(0.0);
var totalWeight = 0.0;
var targetCentre = vec3f(0.0);
var count = 0.0;
for (var point = begin; point < end; point++) {
  let base = point * ${GENERALIZED_ICP_PAIR_WORDS}u;
  let weight = readPairs(base);
  if (!(weight > 0.0)) { continue; }
  let position = vec3f(readPairs(base + 1u), readPairs(base + 2u), readPairs(base + 3u));
  totalWeight += weight;
  centre += (position - centre) * (weight / totalWeight);
  let matchedPosition = vec3f(readPairs(base + 22u), readPairs(base + 23u), readPairs(base + 24u));
  count += 1.0;
  targetCentre += (matchedPosition - targetCentre) / count;
}
var system: array<f32, 36>;
var right: array<f32, 6>;
var residualSum = 0.0;
var targetScatter: mat3x3f;
for (var point = begin; point < end; point++) {
  let base = point * ${GENERALIZED_ICP_PAIR_WORDS}u;
  if (!(readPairs(base) > 0.0)) { continue; }
  let position = vec3f(readPairs(base + 1u), readPairs(base + 2u), readPairs(base + 3u));
  let residual = vec3f(readPairs(base + 4u), readPairs(base + 5u), readPairs(base + 6u));
  let whiteningRows = mat3x3f(
    vec3f(readPairs(base + 7u), 0.0, 0.0),
    vec3f(readPairs(base + 8u), readPairs(base + 9u), 0.0),
    vec3f(readPairs(base + 10u), readPairs(base + 11u), readPairs(base + 12u))
  );
  let targetOffset = vec3f(readPairs(base + 22u), readPairs(base + 23u), readPairs(base + 24u)) - targetCentre;
  targetScatter += mat3x3f(targetOffset * targetOffset.x, targetOffset * targetOffset.y, targetOffset * targetOffset.z);
  residualSum += dot(residual, residual);
  for (var component = 0u; component < 3u; component++) {
    let whitened = whiteningRows[component];
    let rotational = cross(position - centre, whitened) + vec3f(
      readPairs(base + 13u + component),
      readPairs(base + 16u + component),
      readPairs(base + 19u + component)
    );
    var jacobian = array<f32, 6>(rotational.x, rotational.y, rotational.z, whitened.x, whitened.y, whitened.z);
    for (var row = 0u; row < 6u; row++) {
      right[row] += jacobian[row] * residual[component];
      for (var column = 0u; column < 6u; column++) {
        system[row * 6u + column] += jacobian[row] * jacobian[column];
      }
    }
  }
}
let result = index * ${GENERALIZED_ICP_MOMENT_WORDS}u;
writeMoments(result, count);
writeMoments(result + 1u, totalWeight);
writeMoments(result + 2u, residualSum);
for (var entry = 0u; entry < 36u; entry++) { writeMoments(result + 3u + entry, system[entry]); }
for (var entry = 0u; entry < 6u; entry++) { writeMoments(result + 39u + entry, right[entry]); }
writeMoments(result + 45u, centre.x);
writeMoments(result + 46u, centre.y);
writeMoments(result + 47u, centre.z);
for (var axis = 0u; axis < 3u; axis++) {
  writeMoments(result + 48u + axis, targetCentre[axis]);
  for (var row = 0u; row < 3u; row++) {
    writeMoments(result + 51u + axis * 3u + row, targetScatter[axis][row]);
  }
}
`;
}

export function getGeneralizedICPMergeBody(inputCount: number): string {
  return getPointCloudICPMergeSource(true, `${inputCount}u`, {
    stride: GENERALIZED_ICP_MOMENT_WORDS,
    declarations: '\nvar targetCentre = vec3f(0.0); var targetScatter: mat3x3f;',
    accumulateCentroid: /* wgsl */ `
 let blockTarget = vec3f(readPartials(base + 48u), readPartials(base + 49u), readPartials(base + 50u));
 targetCentre += (blockTarget - targetCentre) * (readPartials(base) / count);`,
    accumulateMoments: /* wgsl */ `
 let targetOffset = vec3f(readPartials(base + 48u), readPartials(base + 49u), readPartials(base + 50u)) - targetCentre;
 for (var column = 0u; column < 3u; column++) {
   for (var row = 0u; row < 3u; row++) {
     targetScatter[column][row] += readPartials(base + 51u + column * 3u + row)
       + readPartials(base) * targetOffset[column] * targetOffset[row];
   }
 }`,
    publish: /* wgsl */ `
for (var column = 0u; column < 3u; column++) {
  writeMoments(outputBase + 48u + column, targetCentre[column]);
  for (var row = 0u; row < 3u; row++) {
    writeMoments(outputBase + 51u + column * 3u + row, targetScatter[column][row]);
  }
}`
  });
}

export const GENERALIZED_ICP_SOLVE_WGSL =
  GET_NAN_WGSL +
  IS_FINITE_VALUE_WGSL +
  getDenseCholeskyWGSL(6) +
  getSymmetricEigenWGSL(3, false) +
  /* wgsl */ `
fn getGeneralizedICPVectorLength(value: vec3f) -> f32 {
  let scale = max(abs(value.x), max(abs(value.y), abs(value.z)));
  if (scale == 0.0) { return 0.0; }
  return scale * length(value / scale);
}
`;

export function getGeneralizedICPSolveBody(
  loadTransform: string,
  maximumDistance: string,
  translationTolerance: string,
  rotationTolerance: string,
  status: {converged: number; insufficientMatches: number; degenerate: number}
): string {
  return /* wgsl */ `
let iteration = u32(readState(19u));
let count = readMoments(0u);
let weight = readMoments(1u);
var residual = 0.0;
if (weight > 0.0) { residual = sqrt(readMoments(2u) / weight); }
writeState(17u, count);
writeState(18u, select(getNaN(), residual, isFiniteValue(residual)));
writeState(19u, f32(iteration + 1u));
writeHistory(iteration, vec3f(count, readState(18u), 0.0));
if (count < 3.0) { writeState(16u, ${status.insufficientMatches}.0); return; }
if (!isFiniteValue(residual)) { writeState(16u, ${status.degenerate}.0); return; }
// Repeated matches to a point or line can make the source Jacobian look full rank.
// Require two observable directions in the distinct geometry on the target side.
var targetScatter: array<f32, 9>;
for (var entry = 0u; entry < 9u; entry++) { targetScatter[entry] = readMoments(51u + entry); }
let targetSpectrum = getSymmetricEigen_3(&targetScatter, 3u, 8u, 1e-7);
if (targetSpectrum.status != 0u || !(targetSpectrum.values[2] > 0.0) ||
    !(targetSpectrum.values[1] > ${TARGET_SCATTER_RANK_TOLERANCE} * targetSpectrum.values[2])) {
  writeState(16u, ${status.degenerate}.0);
  return;
}
var system: array<f32, 36>;
var right: array<f32, 6>;
for (var entry = 0u; entry < 36u; entry++) { system[entry] = readMoments(3u + entry); }
for (var entry = 0u; entry < 6u; entry++) { right[entry] = readMoments(39u + entry); }
var factorization = factorDenseCholesky_6(&system, 6u, true, ${REGISTRATION_PIVOT_TOLERANCE});
if (factorization.status != 0u || !solveDenseCholesky_6(&system, &factorization, &right)) {
  writeState(16u, ${status.degenerate}.0);
  return;
}

let angular = vec3f(right[0], right[1], right[2]);
let linear = vec3f(right[3], right[4], right[5]);
let angle = getGeneralizedICPVectorLength(angular);
let displacement = getGeneralizedICPVectorLength(linear);
let distanceLimit = ${maximumDistance};
if (!isFiniteValue(angle) || !isFiniteValue(displacement) || !(distanceLimit > 0.0) ||
    !isFiniteValue(distanceLimit)) {
  writeState(16u, ${status.degenerate}.0);
  return;
}
var stepScale = 1.0;
if (angle > ${MAXIMUM_ROTATION_STEP}) { stepScale = ${MAXIMUM_ROTATION_STEP} / angle; }
if (displacement > distanceLimit) { stepScale = min(stepScale, distanceLimit / displacement); }
let axis = angular / select(angle, 1.0, angle == 0.0);
let stepAngle = angle * stepScale;
let sine = sin(stepAngle);
let halfSine = sin(0.5 * stepAngle);
let versine = 2.0 * halfSine * halfSine;
let identity = mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1));
let outer = mat3x3f(axis * axis.x, axis * axis.y, axis * axis.z);
let skew = mat3x3f(vec3f(0,axis.z,-axis.y), vec3f(-axis.z,0,axis.x), vec3f(axis.y,-axis.x,0));
let rotationChange = (outer - identity) * versine + skew * sine;
let centre = vec3f(readMoments(45u), readMoments(46u), readMoments(47u));
${loadTransform}
let updatedRotation = (identity + rotationChange) * rotation;
// The centroid was accumulated from R p, without t. Rotation is about (centre + t).
let updatedTranslation = translation + (linear * stepScale - rotationChange * centre);
if (!isFiniteValue(updatedTranslation.x) || !isFiniteValue(updatedTranslation.y) ||
    !isFiniteValue(updatedTranslation.z)) {
  writeState(16u, ${status.degenerate}.0);
  return;
}
for (var column = 0u; column < 3u; column++) {
  for (var row = 0u; row < 3u; row++) {
    writeState(column * 4u + row, updatedRotation[column][row]);
  }
}
writeState(12u, updatedTranslation.x);
writeState(13u, updatedTranslation.y);
writeState(14u, updatedTranslation.z);
let step = displacement * stepScale;
let rotationStep = max(max(length(rotationChange[0]), length(rotationChange[1])), length(rotationChange[2]));
if (stepScale == 1.0 && step <= ${translationTolerance} && rotationStep <= ${rotationTolerance}) {
  writeState(16u, ${status.converged}.0);
}
writeHistory(iteration, vec3f(count, residual, step));
`;
}
