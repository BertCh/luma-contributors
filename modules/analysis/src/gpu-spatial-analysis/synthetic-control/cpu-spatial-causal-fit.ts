// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {computeSpatialWeightsValidationOnCPU} from '../spatial-weights/cpu-spatial-weights-validation-operation';
import {
  MAXIMUM_CAUSAL_TOLERANCE,
  MINIMUM_CAUSAL_TOLERANCE,
  SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE,
  SPATIAL_SYNTHETIC_CONTROL_INFERENCE,
  validateSpatialCausalPanel,
  validateSpatialSyntheticControlOptions,
  type SpatialCausalPanelOptions,
  type SpatialSyntheticControlOptions
} from './spatial-causal-parameters';

type PanelRows = {outcomes: Float32Array; parameters: Float32Array};

function isUsableTolerance(value: number): boolean {
  return (
    Number.isFinite(value) && value >= MINIMUM_CAUSAL_TOLERANCE && value <= MAXIMUM_CAUSAL_TOLERANCE
  );
}

function scalar(value: number): Uint32Array {
  return Uint32Array.of(value);
}

function missingRows(length: number): Float32Array {
  return new Float32Array(length).fill(NaN);
}

function projectSimplex(values: number[]): number[] {
  const ordered = values.slice().sort((first, second) => second - first);
  let prefix = 0;
  let threshold = 0;
  for (let index = 0; index < ordered.length; index++) {
    prefix += ordered[index];
    const candidate = (prefix - 1) / (index + 1);
    if (ordered[index] > candidate) threshold = candidate;
  }
  const projected = values.map(value => Math.max(value - threshold, 0));
  const mass = projected.reduce((sum, value) => sum + value, 0);
  return projected.map(value => value / mass);
}

/** Cross-products of two stored float32 RMSPEs are exact in float64. */
export function isSpatialPlaceboAtLeastAsExtreme(
  firstPre: number,
  firstPost: number,
  secondPre: number,
  secondPost: number
): boolean {
  if (secondPost === 0) return true;
  if (firstPost === 0) return false;
  return firstPost * secondPre >= secondPost * firstPre;
}

/**
 * Preferred CPU synthetic control for resident host panels.
 * What differs from the GPU contributor:
 * - Float64 fitting, prediction and error accumulation can change stopping counts,
 *   numerically tied placebo ranks and which near-zero RMSPE rounds to zero.
 * - Omits GPU-only panel and iteration caps and the GPU minimum scaled-contrast limit.
 */
export function computeSpatialSyntheticControlOnCPU(
  rows: PanelRows,
  options: SpatialSyntheticControlOptions
) {
  const id = 'spatial-synthetic-control';
  const maximumIterations = validateSpatialSyntheticControlOptions(id, options, false);
  const {periodCount, preTreatmentPeriodCount, treatedUnitRow, unitCount} = options;
  validateViewLength(id, 'outcomes', rows.outcomes, periodCount * unitCount);
  validateViewLength(id, 'parameters', rows.parameters, 1);
  const weights = missingRows(unitCount);
  const counterfactual = missingRows(periodCount);
  const effects = missingRows(periodCount);
  const fitErrors = missingRows(unitCount * 2);
  const placeboStatistics = missingRows(unitCount);
  const pValue = missingRows(1);
  const validity = new Uint32Array(unitCount);
  const complete = scalar(0);
  const iterationCount = scalar(0);
  const converged = scalar(0);
  const iterationLimitReached = scalar(0);
  const unresolvedCount = scalar(unitCount);
  const result = {
    weights,
    counterfactual,
    effects,
    fitErrors,
    placeboStatistics,
    pValue,
    validity,
    complete,
    iterationCount,
    converged,
    iterationLimitReached,
    unresolvedCount
  };
  const tolerance = rows.parameters[0];
  if (!isUsableTolerance(tolerance) || !rows.outcomes.every(Number.isFinite)) {
    return {...result, inference: SPATIAL_SYNTHETIC_CONTROL_INFERENCE};
  }
  const outcome = (unit: number, period: number) => rows.outcomes[unit * periodCount + period];
  const units = Array.from({length: unitCount}, (_, unit) => unit);
  const donorCount = unitCount - 1;
  for (const assignment of units) {
    const donors = units.filter(unit => unit !== assignment);
    const design = donors.map(unit =>
      Array.from(
        {length: preTreatmentPeriodCount},
        (_, period) => outcome(unit, period) - outcome(assignment, period)
      )
    );
    const gram = design.map(row =>
      design.map(column => row.reduce((sum, value, period) => sum + value * column[period], 0))
    );
    const bound = gram.reduce(
      (maximum, row) =>
        Math.max(
          maximum,
          row.reduce((sum, value) => sum + Math.abs(value), 0)
        ),
      0
    );
    const gradientAt = (weights: number[]) =>
      gram.map(row => row.reduce((sum, value, column) => sum + value * weights[column], 0));
    const simplexGap = (gradient: number[], weights: number[]) => {
      const minimum = gradient.reduce((first, second) => Math.min(first, second));
      return gradient.reduce((sum, value, index) => sum + weights[index] * (value - minimum), 0);
    };
    let donorWeights = donors.map(() => 1 / donorCount);
    let gradient = gradientAt(donorWeights);
    const initialGap = simplexGap(gradient, donorWeights);
    let stopped = initialGap === 0;
    let iterations = 0;
    while (!stopped && iterations < maximumIterations) {
      donorWeights = projectSimplex(
        gradient.map((value, index) => donorWeights[index] - value / bound)
      );
      gradient = gradientAt(donorWeights);
      stopped = simplexGap(gradient, donorWeights) <= tolerance * initialGap;
      iterations++;
    }
    const predictions = new Float64Array(periodCount);
    const gaps = new Float64Array(periodCount);
    let preSquare = 0;
    let postSquare = 0;
    for (let period = 0; period < periodCount; period++) {
      predictions[period] = donors.reduce(
        (sum, donor, index) => sum + donorWeights[index] * outcome(donor, period),
        0
      );
      gaps[period] = donors.reduce(
        (sum, donor, index) =>
          sum + donorWeights[index] * (outcome(assignment, period) - outcome(donor, period)),
        0
      );
      if (period < preTreatmentPeriodCount) preSquare += gaps[period] ** 2;
      else postSquare += gaps[period] ** 2;
    }
    const pre = Math.sqrt(preSquare / preTreatmentPeriodCount);
    const post = Math.sqrt(postSquare / (periodCount - preTreatmentPeriodCount));
    const valid =
      Number.isFinite(Math.fround(pre)) &&
      Number.isFinite(Math.fround(post)) &&
      (assignment !== treatedUnitRow || gaps.every(value => Number.isFinite(Math.fround(value))));
    if (assignment === treatedUnitRow) {
      iterationCount[0] = iterations;
      converged[0] = Number(valid && stopped);
      iterationLimitReached[0] = Number(valid && !stopped);
    }
    if (!valid) continue;
    if (stopped) unresolvedCount[0]--;
    validity[assignment] = 1;
    fitErrors[assignment * 2] = pre;
    fitErrors[assignment * 2 + 1] = post;
    placeboStatistics[assignment] = post === 0 ? 0 : post / (pre + post);
    if (assignment === treatedUnitRow) {
      weights[assignment] = 0;
      donors.forEach((donor, index) => {
        weights[donor] = donorWeights[index];
      });
      counterfactual.set(predictions);
      effects.set(gaps);
    }
  }
  if (unresolvedCount[0] === 0) {
    const observed = treatedUnitRow * 2;
    let exceedances = 0;
    for (let unit = 0; unit < unitCount; unit++) {
      if (
        isSpatialPlaceboAtLeastAsExtreme(
          fitErrors[unit * 2],
          fitErrors[unit * 2 + 1],
          fitErrors[observed],
          fitErrors[observed + 1]
        )
      )
        exceedances++;
    }
    pValue[0] = exceedances / unitCount;
    complete[0] = 1;
  }
  return {...result, inference: SPATIAL_SYNTHETIC_CONTROL_INFERENCE};
}

export type CPUSpatialDifferenceInDifferencesRows = PanelRows & {
  treatment: Uint32Array;
  clusterIds: Uint32Array;
  offsets: Uint32Array;
  neighbors: Uint32Array;
  weights: Float32Array;
  /** True when any attached loss word is nonzero or a completeness certificate is zero. */
  inputIncomplete?: boolean;
};

/**
 * Preferred CPU spillover DiD for resident host panels.
 * What differs from the GPU contributor:
 * - Float64 accumulation, exposure products and rank decisions can differ near the GPU threshold.
 * - Validates the contents of uploaded CSR arrays and flags malformed CSR as incomplete.
 *   The GPU route relies on the documented spatial-weights port invariants or attached validation.
 * - Omits GPU-only panel and CSR capacity limits.
 */
export function computeSpatialDifferenceInDifferencesOnCPU(
  rows: CPUSpatialDifferenceInDifferencesRows,
  options: SpatialCausalPanelOptions
) {
  const id = 'spatial-difference-in-differences';
  const {unitCount, periodCount, preTreatmentPeriodCount} = options;
  validateSpatialCausalPanel(id, options, false, false);
  validateViewLength(id, 'outcomes', rows.outcomes, unitCount * periodCount);
  validateViewLength(id, 'parameters', rows.parameters, 1);
  validateViewLength(id, 'treatment', rows.treatment, unitCount);
  validateViewLength(id, 'clusterIds', rows.clusterIds, unitCount);
  validateViewLength(id, 'offsets', rows.offsets, unitCount + 1);
  validateViewLength(id, 'weights', rows.weights, rows.neighbors.length);
  validateRequirement(
    id,
    rows.neighbors.length <= 0xffffffff,
    'neighbors length must fit uint32 offsets'
  );
  const exposure = missingRows(unitCount);
  const coefficients = missingRows(3);
  const standardErrors = missingRows(3);
  const validity = scalar(0);
  const clusterCount = scalar(0);
  const complete = scalar(0);
  const invalidCount = scalar(0);
  const inputIncomplete = scalar(0);
  const result = {
    exposure,
    coefficients,
    standardErrors,
    validity,
    clusterCount,
    complete,
    invalidCount,
    inputIncomplete,
    inference: SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE
  };
  const exposures = new Float64Array(unitCount);
  if (
    rows.inputIncomplete ||
    computeSpatialWeightsValidationOnCPU(rows.offsets, rows.neighbors, rows.weights)
      .invalidCount[0] !== 0
  ) {
    inputIncomplete[0] = 1;
    return result;
  }
  for (let unit = 0; unit < unitCount; unit++) {
    const begin = rows.offsets[unit];
    const end = rows.offsets[unit + 1];
    for (let slot = begin; slot < end; slot++) {
      const neighbor = rows.neighbors[slot];
      exposures[unit] += rows.weights[slot] * rows.treatment[neighbor];
    }
  }
  exposure.set(exposures);
  const tolerance = rows.parameters[0];
  if (!isUsableTolerance(tolerance)) return result;
  const changes = new Float64Array(unitCount);
  const counts = [0, 0];
  const exposureOrigins = [0, 0];
  const changeOrigins = [0, 0];
  const changeSums = [0, 0];
  const exposureSums = [0, 0];
  const clusters = new Map<number, number[]>();
  for (let unit = 0; unit < unitCount; unit++) {
    const begin = unit * periodCount;
    const postTreatmentPeriodCount = periodCount - preTreatmentPeriodCount;
    let total = 0;
    let remainder = 0;
    for (let period = 0; period < periodCount; period++) {
      const weight =
        period < preTreatmentPeriodCount ? -postTreatmentPeriodCount : preTreatmentPeriodCount;
      const term = rows.outcomes[begin + period] * weight;
      const next = total + term;
      remainder += Math.abs(total) >= Math.abs(term) ? total - next + term : term - next + total;
      total = next;
    }
    const treatmentGroup = rows.treatment[unit];
    const label = rows.clusterIds[unit];
    const change = (total + remainder) / (postTreatmentPeriodCount * preTreatmentPeriodCount);
    if (
      !Number.isFinite(Math.fround(change)) ||
      !Number.isFinite(exposure[unit]) ||
      treatmentGroup > 1 ||
      label >= unitCount
    ) {
      invalidCount[0]++;
      continue;
    }
    changes[unit] = change;
    if (counts[treatmentGroup] === 0) {
      changeOrigins[treatmentGroup] = change;
      exposureOrigins[treatmentGroup] = exposures[unit];
    }
    counts[treatmentGroup]++;
    changeSums[treatmentGroup] += change - changeOrigins[treatmentGroup];
    exposureSums[treatmentGroup] += exposures[unit] - exposureOrigins[treatmentGroup];
    if (!clusters.has(label)) clusters.set(label, [0, 0, 0]);
  }
  if (invalidCount[0]) return result;
  clusterCount[0] = clusters.size;
  if (!counts[0] || !counts[1]) return result;
  const exposureMeans = exposureSums.map((sum, group) => sum / counts[group]);
  const changeMeans = changeSums.map((sum, group) => sum / counts[group]);
  const centeredExposure = exposures.map(
    (value, unit) =>
      value - exposureOrigins[rows.treatment[unit]] - exposureMeans[rows.treatment[unit]]
  );
  const centeredChange = changes.map(
    (value, unit) => value - changeOrigins[rows.treatment[unit]] - changeMeans[rows.treatment[unit]]
  );
  const exposureSquare = centeredExposure.reduce((sum, value) => sum + value * value, 0);
  const exposureScale = exposures.reduce((maximum, value) => Math.max(maximum, value), 0);
  if (exposureSquare <= unitCount * (exposureScale * tolerance) ** 2) return result;
  const slope =
    centeredExposure.reduce((sum, value, unit) => sum + value * centeredChange[unit], 0) /
    exposureSquare;
  const exposureDifference =
    exposureOrigins[1] - exposureOrigins[0] + (exposureMeans[1] - exposureMeans[0]);
  const changeDifference = changeOrigins[1] - changeOrigins[0] + (changeMeans[1] - changeMeans[0]);
  const controlExposure = exposureOrigins[0] + exposureMeans[0];
  const values = [
    changeOrigins[0] + changeMeans[0] - slope * controlExposure,
    changeDifference - slope * exposureDifference,
    slope
  ];
  if (!values.every(value => Number.isFinite(Math.fround(value)))) return result;
  coefficients.set(values);
  validity[0] = 1;
  if (clusters.size < 2) return result;
  for (let unit = 0; unit < unitCount; unit++) {
    const scores = clusters.get(rows.clusterIds[unit])!;
    const treatmentGroup = rows.treatment[unit];
    const residual = centeredChange[unit] - slope * centeredExposure[unit];
    scores[treatmentGroup] += residual / counts[treatmentGroup];
    scores[2] += (residual * centeredExposure[unit]) / exposureSquare;
  }
  const squares = [0, 0, 0];
  for (const [control, treated, spillover] of clusters.values()) {
    squares[0] += (control - controlExposure * spillover) ** 2;
    squares[1] += (treated - control - exposureDifference * spillover) ** 2;
    squares[2] += spillover ** 2;
  }
  const correction = (clusters.size / (clusters.size - 1)) * ((unitCount - 1) / (unitCount - 3));
  const errors = squares.map(square => Math.sqrt(correction * square));
  if (!errors.every(value => Number.isFinite(Math.fround(value)))) return result;
  standardErrors.set(errors);
  complete[0] = 1;
  return result;
}
