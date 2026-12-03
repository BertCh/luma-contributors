// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';

/** Last scratch word is a runtime zero for the rounded observation difference. */
export const ENSEMBLE_KALMAN_DIAGNOSTIC_WORD_COUNT = 5;

// A normalized, whitened observation anomaly is Q = sqrt(inflation / (k - 1)) Y / sqrt(R).
// The projection row is [Q_0, ..., Q_(k-1), (observation - mean) / sqrt(R)].
// Its last entry is NaN for a skipped row. Coefficients of skipped rows are never read.
export function getEnsembleKalmanDeclarations(
  memberCount: number,
  cellCount: number,
  observationCount: number
): string {
  return /* wgsl */ `
const ENSEMBLE_MEMBER_COUNT: u32 = ${memberCount}u;
const GRID_CELL_COUNT: u32 = ${cellCount}u;
const OBSERVATION_COUNT: u32 = ${observationCount}u;
const PROJECTED_STRIDE: u32 = ENSEMBLE_MEMBER_COUNT + 1u;
const WEIGHT_COUNT: u32 = ENSEMBLE_MEMBER_COUNT * ENSEMBLE_MEMBER_COUNT;
const WEIGHTS_UNUSABLE: f32 = 0.0;
const WEIGHTS_USABLE: f32 = 1.0;
const WEIGHTS_NO_OBSERVATIONS: f32 = 2.0;

const INVALID_COUNT: u32 = 0u;
const UNRESOLVED_COUNT: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const ITERATION_LIMIT_REACHED: u32 = 3u;
const ROUNDING_BARRIER_ZERO: u32 = ${ENSEMBLE_KALMAN_DIAGNOSTIC_WORD_COUNT - 1}u;

${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
`;
}

export function getEnsembleBackgroundWGSL(memberCount: number, isLocal: boolean): string {
  return /* wgsl */ `
struct EnsembleBackground {
  anchor: f32,
  displacement: f32,
  anomalies: array<f32, ${memberCount}>,
  usable: bool,
}

fn hasEnsembleParameters() -> bool {
  let inflation = parameters[parametersOffset];
  ${
    isLocal
      ? `
  let localizationRadius = parameters[parametersOffset + 1u];
  if (!isFiniteValue(localizationRadius) || localizationRadius < 0.0) { return false; }`
      : ''
  }
  return isFiniteValue(inflation) && inflation >= 1.0;
}

fn loadEnsembleBackground(cell: u32) -> EnsembleBackground {
  var ensemble: EnsembleBackground;
  let first = backgroundOffset + cell * ENSEMBLE_MEMBER_COUNT;
  let anchor = background[first];
  if (!isFiniteValue(anchor)) { return ensemble; }
  var displacement = 0.0;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    let memberValue = background[first + member];
    if (!isFiniteValue(memberValue)) { return ensemble; }
    let difference = memberValue - anchor;
    if (!isFiniteValue(difference)) { return ensemble; }
    ensemble.anomalies[member] = difference;
    displacement += difference / f32(ENSEMBLE_MEMBER_COUNT);
  }
  if (!isFiniteValue(displacement)) { return ensemble; }
  ensemble.anchor = anchor;
  ensemble.displacement = displacement;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    ensemble.anomalies[member] -= displacement;
    if (!isFiniteValue(ensemble.anomalies[member])) { return ensemble; }
  }
  ensemble.usable = true;
  return ensemble;
}
`;
}

export function getEnsembleProjectionBody(hasMask: boolean, isStochastic: boolean): string {
  return /* wgsl */ `
let projectedFirst = projectionOffset + index * PROJECTED_STRIDE;
let innovationIndex = projectedFirst + ENSEMBLE_MEMBER_COUNT;
projection[innovationIndex] = getNaN();
if (!hasEnsembleParameters()) { return; }
${hasMask ? 'if (observationMask[observationMaskOffset + index] == 0u) { return; }' : ''}
let cell = observationCells[observationCellsOffset + index];
let observed = observationValues[observationValuesOffset + 2u * index];
let variance = observationValues[observationValuesOffset + 2u * index + 1u];
if (cell >= GRID_CELL_COUNT || !isFiniteValue(observed) ||
    !isFiniteValue(variance) || !(variance > 0.0)) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  return;
}
let ensemble = loadEnsembleBackground(cell);
let deviation = sqrt(variance);
// Fast math can reassociate plain subtractions and round anchor + displacement first.
// The diagnostics reset supplies a runtime zero that no analysis shader changes.
let runtimeZero = atomicLoad(&diagnostics[diagnosticsOffset + ROUNDING_BARRIER_ZERO]);
let relativeObservation = getRoundedDifference(observed, ensemble.anchor, runtimeZero);
let innovation = (relativeObservation - ensemble.displacement) / deviation;
let scale = sqrt(parameters[parametersOffset]) / sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u)) / deviation;
if (!ensemble.usable || !isFiniteValue(innovation) || !isFiniteValue(scale)) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  return;
}
for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
  let coefficient = ensemble.anomalies[member] * scale;
  ${
    isStochastic
      ? `
  let perturbation = perturbations[perturbationsOffset + index * ENSEMBLE_MEMBER_COUNT + member];
  let usablePerturbation = isFiniteValue(perturbation) && isFiniteValue(innovation + perturbation);`
      : `
  let usablePerturbation = true;`
  }
  if (!usablePerturbation || !isFiniteValue(coefficient)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
    return;
  }
  projection[projectedFirst + member] = coefficient;
}
projection[innovationIndex] = innovation;
`;
}

export function getEnsembleOutputWGSL(memberCount: number): string {
  return /* wgsl */ `
fn invalidateEnsembleCell(cell: u32) {
  let first = analysisValuesOffset + cell * ENSEMBLE_MEMBER_COUNT;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    analysisValues[first + member] = getNaN();
  }
  validity[validityOffset + cell] = 0u;
  atomicAdd(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT], 1u);
}

fn publishEnsembleCell(cell: u32, values: ptr<function, array<f32, ${memberCount}>>) {
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    if (!isFiniteValue((*values)[member])) {
      invalidateEnsembleCell(cell);
      return;
    }
  }
  let first = analysisValuesOffset + cell * ENSEMBLE_MEMBER_COUNT;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    analysisValues[first + member] = (*values)[member];
  }
  validity[validityOffset + cell] = 1u;
}

fn publishInflatedBackground(cell: u32) {
  let inflation = parameters[parametersOffset];
  let first = backgroundOffset + cell * ENSEMBLE_MEMBER_COUNT;
  var estimate: array<f32, ${memberCount}>;
  if (inflation == 1.0) {
    // Identity updates require only finite members, even if centering would overflow.
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      estimate[member] = background[first + member];
    }
    publishEnsembleCell(cell, &estimate);
    return;
  }
  let ensemble = loadEnsembleBackground(cell);
  if (!ensemble.usable) {
    invalidateEnsembleCell(cell);
    return;
  }
  let inflationRoot = sqrt(inflation);
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    estimate[member] = ensemble.anchor +
      (ensemble.displacement + inflationRoot * ensemble.anomalies[member]);
  }
  publishEnsembleCell(cell, &estimate);
}
`;
}

export const INFLATE_ENSEMBLE_BACKGROUND_WGSL = /* wgsl */ `
if (!hasEnsembleParameters()) {
  invalidateEnsembleCell(index);
  return;
}
publishInflatedBackground(index);
`;

export const PUBLISH_ENSEMBLE_STATUS_WGSL = /* wgsl */ `
let invalidRows = atomicLoad(&diagnostics[diagnosticsOffset + INVALID_COUNT]);
let unresolvedCells = atomicLoad(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT]);
let sweepCount = atomicLoad(&diagnostics[diagnosticsOffset + ITERATION_COUNT]);
let limited = atomicLoad(&diagnostics[diagnosticsOffset + ITERATION_LIMIT_REACHED]);
let solved = unresolvedCells == 0u && limited == 0u;
approximation[approximationOffset] = limited;
complete[completeOffset] = select(0u, 1u, solved && invalidRows == 0u);
converged[convergedOffset] = select(0u, 1u, solved);
invalidCount[invalidCountOffset] = invalidRows;
iterationCount[iterationCountOffset] = sweepCount;
iterationLimitReached[iterationLimitReachedOffset] = limited;
unresolvedCount[unresolvedCountOffset] = unresolvedCells;
`;
