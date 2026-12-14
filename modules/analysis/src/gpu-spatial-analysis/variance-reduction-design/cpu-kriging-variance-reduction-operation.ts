// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getCPUOperationFloat32Rows} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {getCPUVecchiaCorrelation} from '../spatial-interpolation/cpu-vecchia-evaluation';
import {MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE} from '../spatial-interpolation/prediction-covariance';
import {
  captureVarianceReductionOperation,
  type KrigingVarianceReductionOperationProps
} from './gpu-kriging-variance-reduction-operation';
import {
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  MINIMUM_NORMAL_FLOAT32
} from './variance-reduction-parameters';

/** Scratch budget for the CPU's dense float64 rectangle (32 MiB). */
const MAXIMUM_CPU_COVARIANCE_ELEMENTS = 4 * 1024 * 1024;
/** Keeps worst-case CPU observation conditioning and greedy update work bounded. */
const MAXIMUM_CPU_COVARIANCE_UPDATES = 64 * 1024 * 1024;
const MISSING_ROW = 0xffffffff;
const CPU_PIVOT_TOLERANCE = 64 * Number.EPSILON;

/** Packed float32 inputs in the contributor's layouts. */
export type CPUKrigingVarianceReductionInput = {
  observationPositions: Float32Array;
  candidatePositions: Float32Array;
  targetPositions: Float32Array;
  parameters: Float32Array;
  maximumIterations: number;
};

/** Result rows and diagnostics, each packed to the same shape as the GPU operation. */
export type CPUKrigingVarianceReductionResult = {
  varianceReduction: Float32Array;
  selectedCandidateRows: Uint32Array;
  selectedVarianceReduction: Float32Array;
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
  const measuredCount = observationCount + candidateCount;
  const covarianceElements = measuredCount * (measuredCount + targetCount);
  validateMaximumCount(
    id,
    '(observationCount + candidateCount) * (observationCount + candidateCount + targetCount)',
    covarianceElements,
    MAXIMUM_CPU_COVARIANCE_ELEMENTS
  );
  validateMaximumCount(
    id,
    'covariance elements * (observationCount + maximumIterations + 1)',
    covarianceElements * (observationCount + maximumIterations + 1),
    MAXIMUM_CPU_COVARIANCE_UPDATES
  );
}

/**
 * Prefer this float64 calculation when the inputs are already on the CPU.
 *
 * What differs from the GPU contributor
 *
 * - The CPU eliminates the observations one at a time in the joint covariance rectangle.
 *   It uses a float64 pivot floor and no LU condition estimate, so well-defined designs close
 *   to singularity can be accepted or scored differently. A nonredundant candidate
 *   below the float64 pivot floor reports numerical failure.
 * - It evaluates the shared closed-form covariances in float64 and rounds published gains once.
 *   Near ties can select a different row. Exact computed ties still pick the lower row.
 * - A dense float64 scratch budget and update budget replace GPU-specific row and iteration caps.
 */
export function computeKrigingVarianceReductionOnCPU(
  input: CPUKrigingVarianceReductionInput
): CPUKrigingVarianceReductionResult {
  const id = 'computeKrigingVarianceReductionOnCPU';
  const {observationPositions, candidatePositions, targetPositions, parameters, maximumIterations} =
    input;
  for (const [name, positions] of [
    ['observationPositions', observationPositions],
    ['candidatePositions', candidatePositions],
    ['targetPositions', targetPositions]
  ] as const) {
    validateRequirement(
      id,
      positions.length % 2 === 0,
      `${name} must contain packed coordinate pairs`
    );
  }
  const observationCount = observationPositions.length / 2;
  const candidateCount = candidatePositions.length / 2;
  const targetCount = targetPositions.length / 2;
  validateCPUDesignShape(id, observationCount, candidateCount, targetCount, maximumIterations);
  validateViewLength(id, 'parameters', parameters, GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH);
  const result: CPUKrigingVarianceReductionResult = {
    varianceReduction: new Float32Array(candidateCount).fill(NaN),
    selectedCandidateRows: new Uint32Array(maximumIterations).fill(MISSING_ROW),
    selectedVarianceReduction: new Float32Array(maximumIterations).fill(NaN),
    validity: new Uint32Array(1),
    status: {
      iterationCount: new Uint32Array(1),
      converged: new Uint32Array(1),
      iterationLimitReached: new Uint32Array(1)
    }
  };
  const [scale, errorFraction, errorFlag, , code, nugget, sill, range] = parameters;
  if (
    !(
      Number.isFinite(scale) &&
      scale >= MINIMUM_NORMAL_FLOAT32 &&
      Number.isInteger(code) &&
      code >= 0 &&
      code <= MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE &&
      ((errorFlag === 0 && errorFraction === 0) ||
        (errorFlag === 1 && errorFraction >= MINIMUM_NORMAL_FLOAT32)) &&
      nugget >= 0 &&
      sill >= 0 &&
      sill + nugget > 0 &&
      Math.abs(nugget + sill + errorFraction - 1) <= 4e-7 &&
      Number.isFinite(range) &&
      range >= MINIMUM_NORMAL_FLOAT32
    )
  )
    return result;

  const measurementCount = observationCount + candidateCount;
  const rowCount = measurementCount + targetCount;
  const positions = new Float32Array(rowCount * 2);
  positions.set(observationPositions);
  positions.set(candidatePositions, observationPositions.length);
  positions.set(targetPositions, measurementCount * 2);
  if (!positions.every(Number.isFinite)) return result;

  function samePosition(first: number, second: number): boolean {
    return (
      positions[2 * first] === positions[2 * second] &&
      positions[2 * first + 1] === positions[2 * second + 1]
    );
  }

  const residual = new Float64Array(rowCount * measurementCount);
  for (let row = 0; row < rowCount; row++) {
    for (let column = 0; column < measurementCount; column++) {
      const distance = Math.hypot(
        positions[2 * row] - positions[2 * column],
        positions[2 * row + 1] - positions[2 * column + 1]
      );
      residual[row * measurementCount + column] =
        sill * getCPUVecchiaCorrelation(code, distance / range) +
        (samePosition(row, column) ? nugget : 0) +
        (row === column ? errorFraction : 0);
    }
  }

  const selected = new Uint8Array(measurementCount);
  const known = new Uint8Array(rowCount);
  function condition(picked: number): void {
    const pivot = residual[picked * measurementCount + picked];
    selected[picked] = 1;
    if (errorFlag === 0) {
      for (let row = 0; row < rowCount; row++) {
        if (samePosition(row, picked)) known[row] = 1;
      }
    }
    for (let row = 0; row < rowCount; row++) {
      if (selected[row]) continue;
      const left = residual[row * measurementCount + picked] / pivot;
      for (let column = 0; column < measurementCount; column++) {
        if (selected[column]) continue;
        const entry = row * measurementCount + column;
        if (known[row] || known[column]) {
          residual[entry] = 0;
          continue;
        }
        const prior = residual[entry];
        const adjustment = left * residual[picked * measurementCount + column];
        const conditional = prior - adjustment;
        // A cancelled target residual within the rounding of its operands does not
        // establish a positive gain. Keep this tolerance local to the subtraction.
        const roundingError = 4 * Number.EPSILON * (Math.abs(prior) + Math.abs(adjustment));
        residual[entry] =
          row >= measurementCount && Math.abs(conditional) <= roundingError ? 0 : conditional;
      }
    }
  }

  for (let observation = 0; observation < observationCount; observation++) {
    if (!(residual[observation * measurementCount + observation] > CPU_PIVOT_TOLERANCE)) {
      return result;
    }
    condition(observation);
  }

  function getGain(candidate: number): number {
    if (selected[candidate] || known[candidate]) return 0;
    const pivot = residual[candidate * measurementCount + candidate];
    if (!Number.isFinite(pivot) || pivot <= CPU_PIVOT_TOLERANCE) return NaN;
    const rootScale = Math.sqrt(scale);
    const deviation = Math.sqrt(pivot);
    let total = 0;
    for (let row = measurementCount; row < rowCount; row++) {
      const standardized = (residual[row * measurementCount + candidate] / deviation) * rootScale;
      total += standardized ** 2;
    }
    const encoded = Math.fround(total);
    if (!Number.isFinite(encoded)) return NaN;
    return encoded === 0 ? 0 : total;
  }

  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    let bestCandidate = MISSING_ROW;
    let bestGain = 0;
    let valid = true;
    for (let candidate = observationCount; candidate < measurementCount; candidate++) {
      const gain = getGain(candidate);
      const row = candidate - observationCount;
      if (iteration === 0) result.varianceReduction[row] = gain;
      if (!Number.isFinite(gain)) valid = false;
      if (gain > bestGain) {
        bestGain = gain;
        bestCandidate = candidate;
      }
    }
    result.status.iterationCount[0] = iteration;
    if (!valid) return result;
    if (bestCandidate === MISSING_ROW || iteration === maximumIterations) {
      result.validity[0] = 1;
      result.status.converged[0] = Number(bestCandidate === MISSING_ROW);
      result.status.iterationLimitReached[0] = Number(bestCandidate !== MISSING_ROW);
      return result;
    }
    result.selectedCandidateRows[iteration] = bestCandidate - observationCount;
    result.selectedVarianceReduction[iteration] = bestGain;
    condition(bestCandidate);
  }
  return result;
}

/** Runs the CPU implementation on the same graph values as the GPU operation. */
export class CPUKrigingVarianceReductionOperation extends CPUAnalysisOperation {
  constructor(props: KrigingVarianceReductionOperationProps) {
    const operation = captureVarianceReductionOperation(props);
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
        const {status, ...result} = computeKrigingVarianceReductionOnCPU({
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
