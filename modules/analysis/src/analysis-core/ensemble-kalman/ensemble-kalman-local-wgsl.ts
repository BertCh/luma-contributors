// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../kernels/uint64-wgsl';
import {ENSEMBLE_KALMAN_EIGEN_TOLERANCE} from './ensemble-kalman-parameters';

/**
 * One-sided Jacobi on the local whitened anomalies Q. By rotating its columns and accumulating
 * the same rotations in V, the column norms give the spectrum of Q^T Q and V its eigenvectors.
 * Adding the identity only after rotation gives the spectrum of M = I + Q^T Q without
 * squaring the condition number or losing the identity in the stored diagonal.
 */
export function getLocalEnsembleTransformWGSL(
  width: number,
  maximumIterations: number
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${UINT64_WGSL}
const GRID_WIDTH: u32 = ${width}u;
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
const EIGEN_TOLERANCE: f32 = ${ENSEMBLE_KALMAN_EIGEN_TOLERANCE};
const LOCAL_WORKSPACE_STRIDE: u32 = WEIGHT_COUNT + OBSERVATION_COUNT * PROJECTED_STRIDE;
override FIRST_CELL: u32;

fn getRadiusSquaredFloor(radius: f32) -> vec2u {
  if (radius < 1.0) { return vec2u(0u); }
  // All offsets are smaller than 2^20, so a radius of 2^21 covers the whole grid.
  if (radius >= 2097152.0) { return vec2u(0xffffffffu); }
  let bits = bitcast<u32>(radius);
  let significand = 0x800000u | (bits & 0x7fffffu);
  let biasedExponent = (bits >> 23u) & 0xffu;
  // radius = significand * 2^(biasedExponent - 150). The distance squared is integral,
  // so comparison with the floor of the exact squared float32 radius is inclusive.
  return shiftRightUint64(multiplyUint32Wide(significand, significand), 2u * (150u - biasedExponent));
}

fn isObservationInRange(cell: u32, observationCell: u32, radiusSquared: vec2u) -> bool {
  let horizontal = u32(abs(i32(cell % GRID_WIDTH) - i32(observationCell % GRID_WIDTH)));
  let vertical = u32(abs(i32(cell / GRID_WIDTH) - i32(observationCell / GRID_WIDTH)));
  let squaredDistance = addUint64(
    multiplyUint32Wide(horizontal, horizontal), multiplyUint32Wide(vertical, vertical)
  );
  return isLessOrEqualUint64(squaredDistance, radiusSquared);
}

fn gatherLocalObservations(cell: u32, first: u32) -> u32 {
  let radiusSquared = getRadiusSquaredFloor(parameters[parametersOffset + 1u]);
  var selectedCount = 0u;
  for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
    let projected = projectionOffset + observation * PROJECTED_STRIDE;
    let innovation = projection[projected + ENSEMBLE_MEMBER_COUNT];
    if (!isFiniteValue(innovation)) { continue; }
    let observationCell = observationCells[observationCellsOffset + observation];
    if (!isObservationInRange(cell, observationCell, radiusSquared)) { continue; }
    let destination = first + selectedCount * PROJECTED_STRIDE;
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      workspace[destination + member] = projection[projected + member];
    }
    workspace[destination + ENSEMBLE_MEMBER_COUNT] = innovation;
    selectedCount++;
  }
  return selectedCount;
}

struct LocalRotation {
  cosine: f32,
  sine: f32,
  resolved: bool,
  usable: bool,
}

fn getLocalRotation(first: u32, rowCount: u32, lower: u32, upper: u32) -> LocalRotation {
  var scale = vec2f(1.0);
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * PROJECTED_STRIDE;
    let pair = vec2f(workspace[entry + lower], workspace[entry + upper]);
    if (!isFiniteValue(pair.x) || !isFiniteValue(pair.y)) {
      return LocalRotation(1.0, 0.0, false, false);
    }
    scale = max(scale, abs(pair));
  }
  var squareSum = vec2f(0.0);
  var crossSum = 0.0;
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * PROJECTED_STRIDE;
    let pair = vec2f(workspace[entry + lower], workspace[entry + upper]) / scale;
    squareSum += pair * pair;
    crossSum += pair.x * pair.y;
  }
  let prior = vec2f(1.0) / scale;
  let norm = sqrt(squareSum + prior * prior);
  // Bound each off-diagonal entry relative to both precision diagonals. A large,
  // independent mode cannot mask coupling among the small modes of the inverse/root.
  if (abs(crossSum) <= (EIGEN_TOLERANCE * norm.x) * norm.y) {
    return LocalRotation(1.0, 0.0, true, true);
  }
  let ratios = scale / max(scale.x, scale.y);
  let difference = squareSum.y * ratios.y * ratios.y - squareSum.x * ratios.x * ratios.x;
  let twiceCoupling = 2.0 * crossSum * ratios.x * ratios.y;
  let angleScale = max(abs(difference), abs(twiceCoupling));
  if (!(angleScale > 0.0) || twiceCoupling == 0.0) {
    return LocalRotation(1.0, 0.0, false, true);
  }
  let gap = difference / angleScale;
  let coupling = twiceCoupling / angleScale;
  let direction = select(-1.0, 1.0, difference >= 0.0);
  let tangent = direction * coupling / (abs(gap) + length(vec2f(gap, coupling)));
  let cosine = inverseSqrt(1.0 + tangent * tangent);
  return LocalRotation(cosine, cosine * tangent, false, true);
}

fn rotateLocalColumns(
  first: u32, rowCount: u32, stride: u32, lower: u32, upper: u32, rotation: LocalRotation
) {
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * stride;
    let left = workspace[entry + lower];
    let right = workspace[entry + upper];
    workspace[entry + lower] = rotation.cosine * left - rotation.sine * right;
    workspace[entry + upper] = rotation.sine * left + rotation.cosine * right;
  }
}

fn diagonalizeLocalEnsemble(vectors: u32, observations: u32, rowCount: u32) -> bool {
  for (var row = 0u; row < ENSEMBLE_MEMBER_COUNT; row++) {
    for (var column = 0u; column < ENSEMBLE_MEMBER_COUNT; column++) {
      workspace[vectors + row * ENSEMBLE_MEMBER_COUNT + column] = select(0.0, 1.0, row == column);
    }
  }
  for (var sweep = 0u; sweep <= MAXIMUM_ITERATIONS; sweep++) {
    var resolved = true;
    for (var lower = 0u; lower + 1u < ENSEMBLE_MEMBER_COUNT; lower++) {
      for (var upper = lower + 1u; upper < ENSEMBLE_MEMBER_COUNT; upper++) {
        let rotation = getLocalRotation(observations, rowCount, lower, upper);
        if (!rotation.usable) { return false; }
        if (rotation.resolved) { continue; }
        resolved = false;
        if (sweep < MAXIMUM_ITERATIONS && rotation.sine != 0.0) {
          rotateLocalColumns(observations, rowCount, PROJECTED_STRIDE, lower, upper, rotation);
          rotateLocalColumns(vectors, ENSEMBLE_MEMBER_COUNT, ENSEMBLE_MEMBER_COUNT, lower, upper, rotation);
        }
      }
    }
    // A certification pass performs no rotations, so earlier pairs cannot go stale.
    if (resolved) { return true; }
    if (sweep == MAXIMUM_ITERATIONS) {
      atomicStore(&diagnostics[diagnosticsOffset + ITERATION_LIMIT_REACHED], 1u);
      return true;
    }
    atomicMax(&diagnostics[diagnosticsOffset + ITERATION_COUNT], sweep + 1u);
  }
  return false;
}

struct LocalModeWeights {
  inverseRoot: f32,
  innovationWeight: f32,
}

fn getLocalModeWeights(first: u32, rowCount: u32, mode: u32) -> LocalModeWeights {
  var scale = 1.0;
  for (var row = 0u; row < rowCount; row++) {
    scale = max(scale, abs(workspace[first + row * PROJECTED_STRIDE + mode]));
  }
  var squareSum = 0.0;
  var innovation = 0.0;
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * PROJECTED_STRIDE;
    let component = workspace[entry + mode] / scale;
    squareSum += component * component;
    innovation += component * workspace[entry + ENSEMBLE_MEMBER_COUNT];
  }
  let prior = 1.0 / scale;
  let scaledNorm = sqrt(squareSum + prior * prior);
  return LocalModeWeights(prior / scaledNorm, innovation / scaledNorm);
}

fn publishLocalTransform(cell: u32, vectors: u32, observations: u32, rowCount: u32) {
  let ensemble = loadEnsembleBackground(cell);
  if (!ensemble.usable || !diagonalizeLocalEnsemble(vectors, observations, rowCount)) {
    invalidateEnsembleCell(cell);
    return;
  }
  let inflationRoot = sqrt(parameters[parametersOffset]);
  var estimate: array<f32, ENSEMBLE_MEMBER_COUNT>;
  var meanCorrection = 0.0;
  for (var mode = 0u; mode < ENSEMBLE_MEMBER_COUNT; mode++) {
    let weightsForMode = getLocalModeWeights(observations, rowCount, mode);
    var stateProjection = 0.0;
    for (var component = 0u; component < ENSEMBLE_MEMBER_COUNT; component++) {
      let vectorComponent = workspace[vectors + component * ENSEMBLE_MEMBER_COUNT + mode];
      stateProjection += ensemble.anomalies[component] * vectorComponent;
    }
    let spread = (inflationRoot * weightsForMode.inverseRoot) * stateProjection;
    meanCorrection += spread * weightsForMode.innovationWeight;
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      estimate[member] += spread * workspace[vectors + member * ENSEMBLE_MEMBER_COUNT + mode];
    }
  }
  var spreadMean = 0.0;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    spreadMean += estimate[member] / f32(ENSEMBLE_MEMBER_COUNT);
  }
  let meanDisplacement = ensemble.displacement + meanCorrection / sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u));
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    estimate[member] = ensemble.anchor + (meanDisplacement + (estimate[member] - spreadMean));
  }
  publishEnsembleCell(cell, &estimate);
}
`,
    body: /* wgsl */ `
let cell = FIRST_CELL + index;
if (!hasEnsembleParameters()) {
  invalidateEnsembleCell(cell);
  return;
}
let vectors = workspaceOffset + index * LOCAL_WORKSPACE_STRIDE;
let observations = vectors + WEIGHT_COUNT;
let rowCount = gatherLocalObservations(cell, observations);
if (rowCount == 0u) {
  publishInflatedBackground(cell);
  return;
}
publishLocalTransform(cell, vectors, observations, rowCount);
`
  };
}
