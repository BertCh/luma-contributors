// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Online QR of the whitened augmented ensemble operator [I; Q]. The first k rows start
 * in triangular form. Each accepted observation is folded into that factor with Givens
 * rotations, which also rotate all k right-hand sides [sqrt(k-1) I; d + perturbations].
 * Solving the triangular systems directly gives the normalized analysis member weights.
 */
export function getStochasticWeightsWGSL(memberCount: number): {
  declarations: string;
  body: string;
} {
  return {
    declarations: /* wgsl */ `
fn solveStochasticEnsembleWeights() {
  weights[weightsOffset + WEIGHT_COUNT] = WEIGHTS_UNUSABLE;
  let triangleFirst = workspaceOffset;
  let rightHandSideFirst = workspaceOffset + WEIGHT_COUNT;
  let ensembleNormalizer = sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u));
  for (var row = 0u; row < ENSEMBLE_MEMBER_COUNT; row++) {
    for (var column = 0u; column < ENSEMBLE_MEMBER_COUNT; column++) {
      let entry = row * ENSEMBLE_MEMBER_COUNT + column;
      workspace[triangleFirst + entry] = select(0.0, 1.0, row == column);
      workspace[rightHandSideFirst + entry] = select(0.0, ensembleNormalizer, row == column);
    }
  }
  var hasObservation = false;
  for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
    let projectedFirst = projectionOffset + observation * PROJECTED_STRIDE;
    let innovation = projection[projectedFirst + ENSEMBLE_MEMBER_COUNT];
    if (!isFiniteValue(innovation)) { continue; }
    hasObservation = true;
    var observationRow: array<f32, ${memberCount}>;
    var observedRightHandSide: array<f32, ${memberCount}>;
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      observationRow[member] = projection[projectedFirst + member];
      observedRightHandSide[member] =
        innovation + perturbations[perturbationsOffset + observation * ENSEMBLE_MEMBER_COUNT + member];
    }
    for (var pivot = 0u; pivot < ENSEMBLE_MEMBER_COUNT; pivot++) {
      let pivotOffset = pivot * ENSEMBLE_MEMBER_COUNT;
      let bottom = observationRow[pivot];
      if (bottom == 0.0) { continue; }
      let top = workspace[triangleFirst + pivotOffset + pivot];
      let scale = max(abs(top), abs(bottom));
      let scaledTop = top / scale;
      let scaledBottom = bottom / scale;
      let scaledLength = length(vec2f(scaledTop, scaledBottom));
      let diagonal = scale * scaledLength;
      if (!isFiniteValue(diagonal) || !(diagonal > 0.0)) { return; }
      let cosine = scaledTop / scaledLength;
      let sine = scaledBottom / scaledLength;
      workspace[triangleFirst + pivotOffset + pivot] = diagonal;
      for (var column = pivot + 1u; column < ENSEMBLE_MEMBER_COUNT; column++) {
        let entry = triangleFirst + pivotOffset + column;
        let upperValue = workspace[entry];
        let lowerValue = observationRow[column];
        workspace[entry] = cosine * upperValue + sine * lowerValue;
        observationRow[column] = cosine * lowerValue - sine * upperValue;
      }
      for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
        let entry = rightHandSideFirst + pivotOffset + member;
        let upperValue = workspace[entry];
        let lowerValue = observedRightHandSide[member];
        workspace[entry] = cosine * upperValue + sine * lowerValue;
        observedRightHandSide[member] = cosine * lowerValue - sine * upperValue;
      }
    }
  }
  if (!hasObservation) {
    weights[weightsOffset + WEIGHT_COUNT] = WEIGHTS_NO_OBSERVATIONS;
    return;
  }
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    let firstWeight = weightsOffset + member * ENSEMBLE_MEMBER_COUNT;
    // Back substitution reads only coefficients already written on this submission.
    for (var remaining = ENSEMBLE_MEMBER_COUNT; remaining > 0u; remaining--) {
      let row = remaining - 1u;
      let first = row * ENSEMBLE_MEMBER_COUNT;
      var coefficient = workspace[rightHandSideFirst + first + member];
      for (var column = row + 1u; column < ENSEMBLE_MEMBER_COUNT; column++) {
        coefficient -= workspace[triangleFirst + first + column] * weights[firstWeight + column];
      }
      coefficient /= workspace[triangleFirst + first + row];
      if (!isFiniteValue(coefficient)) { return; }
      weights[firstWeight + row] = coefficient;
    }
  }
  weights[weightsOffset + WEIGHT_COUNT] = WEIGHTS_USABLE;
}
`,
    body: 'solveStochasticEnsembleWeights();'
  };
}

export const APPLY_STOCHASTIC_ENSEMBLE_WGSL = /* wgsl */ `
if (!hasEnsembleParameters() || weights[weightsOffset + WEIGHT_COUNT] == WEIGHTS_UNUSABLE) {
  invalidateEnsembleCell(index);
  return;
}
if (weights[weightsOffset + WEIGHT_COUNT] == WEIGHTS_NO_OBSERVATIONS) {
  publishInflatedBackground(index);
  return;
}
let ensemble = loadEnsembleBackground(index);
if (!ensemble.usable) {
  invalidateEnsembleCell(index);
  return;
}
let stateScale = sqrt(parameters[parametersOffset]) / sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u));
var estimate: array<f32, ENSEMBLE_MEMBER_COUNT>;
for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
  var centered = 0.0;
  for (var component = 0u; component < ENSEMBLE_MEMBER_COUNT; component++) {
    centered += ensemble.anomalies[component] *
      weights[weightsOffset + member * ENSEMBLE_MEMBER_COUNT + component];
  }
  estimate[member] = ensemble.anchor + (ensemble.displacement + stateScale * centered);
}
publishEnsembleCell(index, &estimate);
`;
