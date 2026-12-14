// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../../analysis-core/operations/contributor-output-declarations';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getCPUOperationFloat32Rows} from '../../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../../analysis-core/operations/gpu-contributor-operation';
import {getCPUVecchiaCorrelation} from '../../spatial-interpolation/cpu-vecchia-evaluation';
import {MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE} from '../../spatial-interpolation/prediction-covariance';
import {MINIMUM_NORMAL_FLOAT32} from '../variance-reduction-parameters';
import {
  captureMutualInformationOperation,
  type KrigingMutualInformationOperationProps
} from './gpu-kriging-mutual-information-operation';
import {GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH} from './mutual-information-parameters';

/** At most 32 MiB for the joint covariance and target factor together. */
const MAXIMUM_CPU_MATRIX_ELEMENTS = 4 * 1024 * 1024;
/** Bounds the combined conditioning, target-factor and projection work. */
const MAXIMUM_CPU_UPDATE_ELEMENTS = 64 * 1024 * 1024;
const PIVOT_TOLERANCE = 64 * Number.EPSILON;
const ORDER_TOLERANCE = 4 * PIVOT_TOLERANCE;
const MISSING_ROW = 0xffffffff;

/** Uses the same packed coordinates and encoded parameters as the GPU contributor. */
export type CPUKrigingMutualInformationInput = {
  observationPositions: Float32Array;
  candidatePositions: Float32Array;
  targetPositions: Float32Array;
  parameters: Float32Array;
  maximumIterations: number;
};

export type CPUKrigingMutualInformationResult = {
  mutualInformation: Float32Array;
  selectedCandidateRows: Uint32Array;
  selectedMutualInformation: Float32Array;
  validity: Uint32Array;
  status: {iterationCount: Uint32Array; converged: Uint32Array; iterationLimitReached: Uint32Array};
};

function validateCPUDesignShape(
  id: string,
  observationCount: number,
  candidateCount: number,
  targetCount: number,
  maximumIterations: number
): void {
  validateCapacity(id, 'observationCount', observationCount, 0);
  validateCapacity(id, 'candidateCount', candidateCount);
  validateCapacity(id, 'targetCount', targetCount);
  validateCapacity(id, 'maximumIterations', maximumIterations, 0, candidateCount);
  const jointElements = (observationCount + targetCount + candidateCount) ** 2;
  const targetElements = targetCount ** 2;
  const covarianceUpdates =
    jointElements * observationCount + (targetCount + candidateCount) ** 2 * maximumIterations;
  const factorWork = targetElements * (targetCount + candidateCount) * (maximumIterations + 1);
  validateMaximumCount(
    id,
    'joint covariance plus target factor elements',
    jointElements + targetElements,
    MAXIMUM_CPU_MATRIX_ELEMENTS
  );
  validateMaximumCount(
    id,
    'covariance updates plus target factor and projection work',
    covarianceUpdates + factorWork,
    MAXIMUM_CPU_UPDATE_ELEMENTS
  );
}

/**
 * Prefer this float64 version when the input views already reside on the host.
 *
 * What differs from the GPU contributor
 *
 * - Covariance, pivots and scores are computed in float64. Near-singular pivots can
 *   remain usable and near ties can resolve differently. Exact computed ties use the
 *   lower input row in either form. Outputs are rounded to float32 once.
 * - Dense scratch and update budgets replace the GPU's separate row and pick caps.
 */
export function computeKrigingMutualInformationOnCPU(
  input: CPUKrigingMutualInformationInput
): CPUKrigingMutualInformationResult {
  const id = 'computeKrigingMutualInformationOnCPU';
  const {observationPositions, targetPositions, candidatePositions, parameters, maximumIterations} =
    input;
  for (const [name, positions] of [
    ['observationPositions', observationPositions],
    ['targetPositions', targetPositions],
    ['candidatePositions', candidatePositions]
  ] as const) {
    validateRequirement(
      id,
      positions.length % 2 === 0,
      `${name} must contain packed coordinate pairs`
    );
  }
  const targetCount = targetPositions.length / 2;
  const observationCount = observationPositions.length / 2;
  const candidateCount = candidatePositions.length / 2;
  validateCPUDesignShape(id, observationCount, candidateCount, targetCount, maximumIterations);
  validateViewLength(id, 'parameters', parameters, GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH);

  const result: CPUKrigingMutualInformationResult = {
    mutualInformation: new Float32Array(candidateCount).fill(NaN),
    selectedCandidateRows: new Uint32Array(maximumIterations).fill(MISSING_ROW),
    selectedMutualInformation: new Float32Array(maximumIterations).fill(NaN),
    validity: new Uint32Array(1),
    status: {
      iterationCount: new Uint32Array(1),
      converged: new Uint32Array(1),
      iterationLimitReached: new Uint32Array(1)
    }
  };
  const [scale, noise, noiseFlag, , modelCode, nugget, sill, range] = parameters;
  const latentVariance = sill + nugget;
  // Match the order and precision of the packed-header check in validDesignParameters.
  const encodedLatentVariance = Math.fround(nugget + sill);
  const encodedTotalVariance = Math.fround(encodedLatentVariance + noise);
  const normalizationError = Math.abs(Math.fround(encodedTotalVariance - 1));
  if (
    !Number.isFinite(scale) ||
    scale < MINIMUM_NORMAL_FLOAT32 ||
    !Number.isInteger(modelCode) ||
    modelCode < 0 ||
    modelCode > MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE ||
    !((noiseFlag === 0 && noise === 0) || (noiseFlag === 1 && noise >= MINIMUM_NORMAL_FLOAT32)) ||
    !(nugget >= 0 && sill >= 0 && latentVariance > 0) ||
    !(normalizationError <= Math.fround(4e-7)) ||
    !Number.isFinite(range) ||
    range < MINIMUM_NORMAL_FLOAT32
  ) {
    return result;
  }

  const candidateStart = targetCount + observationCount;
  const siteCount = candidateStart + candidateCount;
  const positions = new Float32Array(2 * siteCount);
  positions.set(targetPositions);
  positions.set(observationPositions, 2 * targetCount);
  positions.set(candidatePositions, 2 * candidateStart);
  if (!positions.every(Number.isFinite)) {
    return result;
  }

  function samePosition(first: number, second: number): boolean {
    return (
      positions[2 * first] === positions[2 * second] &&
      positions[2 * first + 1] === positions[2 * second + 1]
    );
  }

  function hasCoincidence(site: number, start: number, end: number): boolean {
    for (let previous = start; previous < end; previous++) {
      if (samePosition(site, previous)) {
        return true;
      }
    }
    return false;
  }

  const covariance = new Float64Array(siteCount ** 2);
  for (let row = 0; row < siteCount; row++) {
    for (let column = 0; column <= row; column++) {
      const distance = Math.hypot(
        positions[2 * row] - positions[2 * column],
        positions[2 * row + 1] - positions[2 * column + 1]
      );
      const value =
        sill * getCPUVecchiaCorrelation(modelCode, distance / range) +
        (samePosition(row, column) ? nugget : 0);
      covariance[row * siteCount + column] = value;
      covariance[column * siteCount + row] = value;
    }
  }

  function getPivot(latentPivot: number, measurementNoise: number): number {
    const pivot = latentPivot + measurementNoise;
    return Number.isFinite(pivot) &&
      latentPivot >= -ORDER_TOLERANCE * latentVariance &&
      pivot > PIVOT_TOLERANCE * (latentVariance + measurementNoise)
      ? pivot
      : NaN;
  }

  function condition(site: number, pivot: number, removedObservationEnd: number): void {
    for (let row = 0; row < siteCount; row++) {
      if (row === site || (row >= targetCount && row < removedObservationEnd)) {
        continue;
      }
      const rowOffset = row * siteCount;
      const left = covariance[rowOffset + site];
      const rowKnown = noise === 0 && samePosition(row, site);
      for (let column = 0; column <= row; column++) {
        if (column === site || (column >= targetCount && column < removedObservationEnd)) {
          continue;
        }
        const exact = rowKnown || (noise === 0 && samePosition(column, site));
        const value = exact
          ? 0
          : covariance[rowOffset + column] - left * (covariance[site * siteCount + column] / pivot);
        covariance[rowOffset + column] = value;
        covariance[column * siteCount + row] = value;
      }
    }
  }

  let unknownTargets = Array.from({length: targetCount}, (_, row) => row).filter(
    row =>
      !hasCoincidence(row, 0, row) &&
      !(noise === 0 && hasCoincidence(row, targetCount, candidateStart))
  );
  if (unknownTargets.length > 0) {
    for (let site = targetCount; site < candidateStart; site++) {
      if (noise === 0 && hasCoincidence(site, targetCount, site)) {
        continue;
      }
      const pivot = getPivot(covariance[site * siteCount + site], noise);
      if (Number.isNaN(pivot)) {
        return result;
      }
      condition(site, pivot, site + 1);
    }
  }

  const targetFactor = new Float64Array(unknownTargets.length ** 2);
  const projection = new Float64Array(unknownTargets.length);
  function factorUnknownTargets(): boolean {
    const count = unknownTargets.length;
    for (let row = 0; row < count; row++) {
      const rowOffset = row * count;
      const covarianceOffset = unknownTargets[row] * siteCount;
      for (let column = 0; column <= row; column++) {
        let value = covariance[covarianceOffset + unknownTargets[column]];
        for (let component = 0; component < column; component++) {
          value -= targetFactor[rowOffset + component] * targetFactor[column * count + component];
        }
        if (row === column) {
          if (Number.isNaN(getPivot(value, 0))) {
            return false;
          }
          targetFactor[rowOffset + column] = Math.sqrt(value);
        } else {
          const loading = value / targetFactor[column * count + column];
          if (!Number.isFinite(loading)) {
            return false;
          }
          targetFactor[rowOffset + column] = loading;
        }
      }
    }
    return true;
  }

  const unavailable = Uint8Array.from({length: candidateCount}, (_, candidate) =>
    Number(noise === 0 && hasCoincidence(candidateStart + candidate, targetCount, candidateStart))
  );
  function gainForCandidate(candidate: number): number {
    if (unknownTargets.length === 0 || unavailable[candidate]) {
      return 0;
    }
    const site = candidateStart + candidate;
    const covarianceOffset = site * siteCount;
    const candidateVariance = covariance[covarianceOffset + site];
    if (Number.isNaN(getPivot(candidateVariance, noise))) {
      return NaN;
    }
    if (unknownTargets.some(targetRow => samePosition(site, targetRow))) {
      return noise === 0 ? Infinity : 0.5 * Math.log1p(Math.max(0, candidateVariance) / noise);
    }

    let explained = 0;
    const count = unknownTargets.length;
    for (let row = 0; row < count; row++) {
      let value = covariance[covarianceOffset + unknownTargets[row]];
      const rowOffset = row * count;
      for (let column = 0; column < row; column++) {
        value -= targetFactor[rowOffset + column] * projection[column];
      }
      value /= targetFactor[rowOffset + row];
      projection[row] = value;
      explained += value * value;
    }
    const residual = getPivot(candidateVariance - explained, noise);
    return Number.isFinite(explained) && !Number.isNaN(residual)
      ? 0.5 * Math.log1p(explained / residual)
      : NaN;
  }

  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    if (!factorUnknownTargets()) {
      return result;
    }
    let bestCandidate = MISSING_ROW;
    let bestGain = 0;
    let valid = true;
    for (let candidate = 0; candidate < candidateCount; candidate++) {
      const gain = gainForCandidate(candidate);
      if (iteration === 0) {
        result.mutualInformation[candidate] = gain;
      }
      valid = valid && !Number.isNaN(gain);
      if (gain > bestGain) {
        bestGain = gain;
        bestCandidate = candidate;
      }
    }
    if (!valid) {
      return result;
    }
    if (bestCandidate === MISSING_ROW || iteration === maximumIterations) {
      result.validity[0] = 1;
      result.status.converged[0] = Number(bestCandidate === MISSING_ROW);
      result.status.iterationLimitReached[0] = Number(bestCandidate !== MISSING_ROW);
      return result;
    }

    const site = candidateStart + bestCandidate;
    result.selectedCandidateRows[iteration] = bestCandidate;
    result.selectedMutualInformation[iteration] = bestGain;
    result.status.iterationCount[0] = iteration + 1;
    unavailable[bestCandidate] = 1;
    if (noise === 0) {
      for (let candidate = 0; candidate < candidateCount; candidate++) {
        if (samePosition(candidateStart + candidate, site)) {
          unavailable[candidate] = 1;
        }
      }
    }
    if (noise === 0) {
      unknownTargets = unknownTargets.filter(targetRow => !samePosition(site, targetRow));
    }
    if (unknownTargets.length > 0) {
      condition(site, getPivot(covariance[site * siteCount + site], noise), candidateStart);
    }
  }
  return result;
}

/** Runs the CPU implementation on the same graph values as the GPU operation. */
export class CPUKrigingMutualInformationOperation extends CPUAnalysisOperation {
  constructor(props: KrigingMutualInformationOperationProps) {
    const operation = captureMutualInformationOperation(props);
    const {id, observationCount, candidateCount, targetCount, maximumIterations, inputs, outputs} =
      operation;
    validateCPUDesignShape(id, observationCount, candidateCount, targetCount, maximumIterations);
    validateOperationGraphNames(
      id,
      inputs,
      Object.fromEntries(Object.entries(outputs).map(([port, output]) => [port, output.value]))
    );
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: values}) {
        const observationPositions = getCPUOperationFloat32Rows(
          id,
          values,
          'observationPositions',
          'float32x2'
        );
        const candidatePositions = getCPUOperationFloat32Rows(
          id,
          values,
          'candidatePositions',
          'float32x2'
        );
        const targetPositions = getCPUOperationFloat32Rows(
          id,
          values,
          'targetPositions',
          'float32x2'
        );
        const parameters = getCPUOperationFloat32Rows(id, values, 'parameters', 'float32');
        validateViewLength(
          id,
          'observationPositions components',
          observationPositions,
          observationCount * 2
        );
        validateViewLength(
          id,
          'candidatePositions components',
          candidatePositions,
          candidateCount * 2
        );
        validateViewLength(id, 'targetPositions components', targetPositions, targetCount * 2);
        const {status, ...result} = computeKrigingMutualInformationOnCPU({
          observationPositions,
          candidatePositions,
          targetPositions,
          parameters,
          maximumIterations
        });
        return Object.fromEntries(
          Object.entries({...result, ...status}).map(([port, rows]) => [
            outputs[port as keyof typeof outputs].value,
            rows
          ])
        );
      }
    });
  }
}
