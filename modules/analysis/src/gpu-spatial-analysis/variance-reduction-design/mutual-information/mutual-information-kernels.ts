// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DESIGN_CANDIDATE_WGSL,
  DESIGN_COVARIANCE_WGSL,
  DESIGN_OBSERVATION_WGSL
} from '../variance-reduction-kernels';
import {IS_FINITE_VALUE_WGSL, IS_NAN_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';

export const SITE_POSITIONS_WGSL = /* wgsl */ `
${DESIGN_OBSERVATION_WGSL}
${DESIGN_CANDIDATE_WGSL}
fn readSite(row: u32) -> vec2f {
  if (row >= CANDIDATE_START) { return readCandidate(row - CANDIDATE_START); }
  if (row >= TARGET_COUNT) { return readObservation(row - TARGET_COUNT); }
  let offset = targetsOffset + 2u * row;
  return vec2f(targets[offset], targets[offset + 1u]);
}

fn hasCoincidentSite(position: vec2f, startRow: u32, endRow: u32) -> bool {
  // Searches only the fixed design list: at most 256 targets or 32 observations.
  for (var site = startRow; site < endRow; site++) {
    if (all(position == readSite(site))) { return true; }
  }
  return false;
}
`;

export const PRIOR_COVARIANCE_WGSL = IS_FINITE_VALUE_WGSL + DESIGN_COVARIANCE_WGSL;

export const INITIALIZE_STATE_WGSL = /* wgsl */ `
state[stateOffset + VALIDITY] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + ACTIVE_TARGET_COUNT] = 0u;
for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
  state[stateOffset + SELECTED_FLAGS + candidate] = 0u;
}
if (!loadCovarianceParameters() || !validDesignParameters()) { return; }
for (var site = 0u; site < SITE_COUNT; site++) {
  let position = readSite(site);
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return; }
}
let noise = measurementErrorFraction();
var activeTargetCount = 0u;
for (var site = 0u; site < TARGET_COUNT; site++) {
  let position = readSite(site);
  let redundant = hasCoincidentSite(position, 0u, site) ||
    (noise == 0.0 && hasCoincidentSite(position, TARGET_COUNT, CANDIDATE_START));
  let activeFlag = u32(!redundant);
  state[stateOffset + TARGET_FLAGS + site] = activeFlag;
  activeTargetCount += activeFlag;
}
state[stateOffset + ACTIVE_TARGET_COUNT] = activeTargetCount;
state[stateOffset + NOISE] = bitcast<u32>(noise);
state[stateOffset + LATENT_VARIANCE] = bitcast<u32>(covarianceStructures[0u].y + covarianceStructures[0u].z);
state[stateOffset + VALIDITY] = 1u;
`;

export const INITIALIZE_COVARIANCE_WGSL = /* wgsl */ `
let row = index / SITE_COUNT;
let column = index % SITE_COUNT;
if (column > row || !loadCovarianceParameters()) { return; }
covariances[covariancesOffset + index] = processCovariance(readSite(row), readSite(column));
`;

export const CONDITIONAL_COVARIANCE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

fn measurementNoise() -> f32 { return bitcast<f32>(state[stateOffset + NOISE]); }
fn latentVariance() -> f32 { return bitcast<f32>(state[stateOffset + LATENT_VARIANCE]); }

fn isResolvedPivot(latentPivot: f32, noise: f32) -> bool {
  let pivot = latentPivot + noise;
  return isFiniteValue(pivot) &&
    latentPivot >= -ORDER_TOLERANCE * latentVariance() &&
    pivot >= MINIMUM_NORMAL && pivot > PIVOT_TOLERANCE * (latentVariance() + noise);
}
fn lowerTriangleEntry(first: u32, second: u32) -> u32 {
  return max(first, second) * SITE_COUNT + min(first, second);
}
fn conditionalCovariance(first: u32, second: u32) -> f32 {
  return covariances[covariancesOffset + lowerTriangleEntry(first, second)];
}
`;

export const PREPARE_OBSERVATION_WGSL = /* wgsl */ `
if (state[stateOffset + VALIDITY] == 0u) { return; }
state[stateOffset + PIVOT] = 0u;
if (state[stateOffset + ACTIVE_TARGET_COUNT] == 0u) { return; }
let site = CONDITIONING_ROW;
let noise = measurementNoise();
if (noise == 0.0 && hasCoincidentSite(readSite(site), TARGET_COUNT, site)) { return; }
let latentPivot = conditionalCovariance(site, site);
if (!isResolvedPivot(latentPivot, noise)) {
  state[stateOffset + VALIDITY] = 0u;
  disarmPreparation();
  return;
}
state[stateOffset + CONDITIONED_SITE] = site;
state[stateOffset + PIVOT] = bitcast<u32>(latentPivot + noise);
`;

export const CONDITION_COVARIANCE_WGSL = /* wgsl */ `
let pivot = bitcast<f32>(state[stateOffset + PIVOT]);
if (pivot == 0.0 || state[stateOffset + ACTIVE_TARGET_COUNT] == 0u) { return; }
let site = state[stateOffset + CONDITIONED_SITE];
let row = index / SITE_COUNT;
let column = index % SITE_COUNT;
let removedObservationEnd = select(CANDIDATE_START, site + 1u, IS_OBSERVATION);
if (column > row || row == site || column == site ||
    (row >= TARGET_COUNT && row < removedObservationEnd) ||
    (column >= TARGET_COUNT && column < removedObservationEnd)) { return; }
let destination = covariancesOffset + index;
// Each lower-triangle cell has one writer; the conditioned row and column are read-only.
if (measurementNoise() == 0.0) {
  let position = readSite(site);
  if (all(readSite(row) == position) || all(readSite(column) == position)) {
    covariances[destination] = 0.0;
    return;
  }
}
covariances[destination] -= conditionalCovariance(row, site) *
  (conditionalCovariance(column, site) / pivot);
`;

export const TARGET_FACTOR_WGSL = /* wgsl */ `
fn targetFactorEntry(row: u32, column: u32) -> u32 {
  return targetFactorOffset + row * TARGET_COUNT + column;
}
fn isUnknownTarget(row: u32) -> bool {
  return state[stateOffset + TARGET_FLAGS + row] != 0u;
}
`;

export const FACTOR_WORKGROUP_WGSL = /* wgsl */ `
var<workgroup> shouldFactor: u32;
var<workgroup> factorFailed: atomic<u32>;
`;

export const FACTOR_TARGETS_WGSL = /* wgsl */ `
if (localInvocationIndex == 0u) {
  // The score pass writes zeros for selected rows without consulting the factor.
  shouldFactor = u32(state[stateOffset + VALIDITY] != 0u &&
    state[stateOffset + ACTIVE_TARGET_COUNT] != 0u &&
    state[stateOffset + ITERATION_COUNT] < CANDIDATE_COUNT);
  atomicStore(&factorFailed, 0u);
}
if (workgroupUniformLoad(&shouldFactor) == 0u) { return; }
workgroupBarrier();
// The single workgroup factors the conditional covariance of the unknown targets.
// Each column has one diagonal writer and disjoint off-diagonal writers.
for (var column = 0u; column < TARGET_COUNT; column++) {
  let useColumn = isUnknownTarget(column);
  let diagonalEntry = targetFactorEntry(column, column);
  if (localInvocationIndex == 0u && atomicLoad(&factorFailed) == 0u) {
    var diagonal = 0.0;
    if (useColumn) {
      diagonal = conditionalCovariance(column, column);
      for (var component = 0u; component < column; component++) {
        let loading = targetFactor[targetFactorEntry(column, component)];
        diagonal -= loading * loading;
      }
      if (!isResolvedPivot(diagonal, 0.0)) { atomicStore(&factorFailed, 1u); }
    }
    targetFactor[diagonalEntry] = sqrt(max(0.0, diagonal));
  }
  storageBarrier();
  workgroupBarrier();
  if (atomicLoad(&factorFailed) == 0u) {
    for (var row = column + 1u + localInvocationIndex; row < TARGET_COUNT; row += FACTOR_WORKGROUP_SIZE) {
      var loading = 0.0;
      if (useColumn && isUnknownTarget(row)) {
        var crossCovariance = conditionalCovariance(row, column);
        for (var component = 0u; component < column; component++) {
          crossCovariance -= targetFactor[targetFactorEntry(row, component)] *
            targetFactor[targetFactorEntry(column, component)];
        }
        loading = crossCovariance / targetFactor[diagonalEntry];
        if (!isFiniteValue(loading)) { atomicStore(&factorFailed, 1u); }
      }
      targetFactor[targetFactorEntry(row, column)] = loading;
    }
  }
  storageBarrier();
  workgroupBarrier();
}
if (localInvocationIndex == 0u && atomicLoad(&factorFailed) != 0u) {
  state[stateOffset + VALIDITY] = 0u;
}
`;

export const SCORE_CANDIDATE_WGSL = /* wgsl */ `
fn candidateGain(candidate: u32) -> f32 {
  if (state[stateOffset + VALIDITY] == 0u) { return getNaN(); }
  if (state[stateOffset + ACTIVE_TARGET_COUNT] == 0u ||
      state[stateOffset + SELECTED_FLAGS + candidate] != 0u) { return 0.0; }
  let site = CANDIDATE_START + candidate;
  let position = readSite(site);
  let noise = measurementNoise();
  if (noise == 0.0) {
    if (hasCoincidentSite(position, TARGET_COUNT, CANDIDATE_START)) { return 0.0; }
    let iterations = state[stateOffset + ITERATION_COUNT];
    for (var iteration = 0u; iteration < iterations; iteration++) {
      let picked = state[stateOffset + SELECTIONS + iteration];
      if (all(position == readCandidate(picked))) { return 0.0; }
    }
  }

  let candidateVariance = conditionalCovariance(site, site);
  if (!isResolvedPivot(candidateVariance, noise)) { return getNaN(); }
  var projection: array<f32, TARGET_COUNT>;
  var explained = 0.0;
  var residual = 0.0;
  var coincident = false;
  for (var row = 0u; row < TARGET_COUNT; row++) {
    if (isUnknownTarget(row) && all(position == readSite(row))) {
      coincident = true;
      break;
    }
  }
  if (coincident) {
    if (noise == 0.0) {
      var infinityBits = 0x7f800000u;
      return bitcast<f32>(infinityBits);
    }
    explained = max(0.0, candidateVariance);
    residual = noise;
  } else {
    // If L Lᵀ is the conditional target covariance, L⁻¹ times the conditional
    // cross-covariance has squared norm equal to the target-explained variance.
    for (var row = 0u; row < TARGET_COUNT; row++) {
      var value = 0.0;
      if (isUnknownTarget(row)) {
        value = conditionalCovariance(site, row);
        for (var component = 0u; component < row; component++) {
          value -= targetFactor[targetFactorEntry(row, component)] * projection[component];
        }
        value /= targetFactor[targetFactorEntry(row, row)];
      }
      projection[row] = value;
      explained += value * value;
    }
    let remainingVariance = candidateVariance - explained;
    if (!isResolvedPivot(remainingVariance, noise)) { return getNaN(); }
    residual = remainingVariance + noise;
  }
  let ratioIncrement = explained / residual;
  if (!isFiniteValue(ratioIncrement)) { return getNaN(); }
  if (ratioIncrement < 1e-4) {
    return 0.5 * ratioIncrement * (1.0 - 0.5 * ratioIncrement);
  }
  return 0.5 * log(1.0 + ratioIncrement);
}
`;

export const FIND_CHOICE_WGSL = /* wgsl */ `
${IS_NAN_VALUE_WGSL}
struct Choice {
  row: u32,
  gainBits: u32,
  valid: bool,
}

fn findChoice() -> Choice {
  var choice = Choice(MISSING_ROW, 0u, state[stateOffset + VALIDITY] != 0u);
  if (!choice.valid) { return choice; }
  for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
    let gain = scores[scoresOffset + candidate];
    if (isNanValue(gain)) { return Choice(MISSING_ROW, 0u, false); }
    // Unsigned float bit patterns order nonnegative gains, including positive infinity.
    let gainBits = bitcast<u32>(gain);
    if (gainBits > choice.gainBits) { choice = Choice(candidate, gainBits, true); }
  }
  return choice;
}
`;

export const CHOOSE_CANDIDATE_WGSL = /* wgsl */ `
let choice = findChoice();
if (choice.row == MISSING_ROW) {
  state[stateOffset + VALIDITY] = u32(choice.valid);
  return;
}
let site = CANDIDATE_START + choice.row;
let noise = measurementNoise();
let iteration = state[stateOffset + ITERATION_COUNT];
state[stateOffset + SELECTIONS + iteration] = choice.row;
state[stateOffset + SELECTION_GAINS + iteration] = choice.gainBits;
state[stateOffset + SELECTED_FLAGS + choice.row] = 1u;
state[stateOffset + ITERATION_COUNT] = iteration + 1u;
state[stateOffset + CONDITIONED_SITE] = site;
state[stateOffset + PIVOT] = bitcast<u32>(conditionalCovariance(site, site) + noise);
if (noise == 0.0) {
  let position = readSite(site);
  for (var row = 0u; row < TARGET_COUNT; row++) {
    let flag = stateOffset + TARGET_FLAGS + row;
    if (state[flag] != 0u && all(position == readSite(row))) {
      state[flag] = 0u;
      state[stateOffset + ACTIVE_TARGET_COUNT] -= 1u;
    }
  }
}
`;
