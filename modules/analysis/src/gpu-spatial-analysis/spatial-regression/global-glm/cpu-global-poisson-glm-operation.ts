// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../../analysis-core/operations/contributor-output-declarations';
import {
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {
  fitCPURegressionWithQR,
  getCPURegressionSingularValueRange
} from '../cpu-regression-linear-algebra';
import {
  getGlobalPoissonGLMOperationPorts,
  type GlobalPoissonGLMOperationProps
} from './gpu-global-poisson-glm-operation';
import {
  GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS,
  GLOBAL_POISSON_GLM_ID,
  GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN,
  GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_OFFSET,
  GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_PREDICTOR,
  GLOBAL_POISSON_GLM_MAXIMUM_RESPONSE,
  GLOBAL_POISSON_GLM_MAXIMUM_TOLERANCE,
  GLOBAL_POISSON_GLM_MINIMUM_TOLERANCE,
  GLOBAL_POISSON_GLM_STATUS,
  GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT,
  validateGlobalPoissonGLMOptions,
  type GlobalPoissonGLMOptions,
  type GlobalPoissonGLMStatusCode
} from './global-poisson-glm-parameters';

export type CPUGlobalPoissonGLMInput = {
  response: Float32Array;
  predictors?: Float32Array;
  offset?: Float32Array;
  mask?: Uint32Array;
  parameters: Float32Array;
};

export type CPUGlobalPoissonGLMResult = {
  fittedMeans: Float32Array;
  coefficients: Float32Array;
  validity: Uint32Array;
  validCount: Uint32Array;
  invalidCount: Uint32Array;
  iterationCount: Uint32Array;
  converged: Uint32Array;
  iterationLimitReached: Uint32Array;
  code: Uint32Array;
};

/**
 * Fit the same log-link Poisson model to packed host rows, rounding to float32 on publication.
 *
 * What differs from the GPU contributor
 * - Rank is checked on a QR factor of the weighted, centered and scaled design in binary64.
 *   Conditioning and iteration counts can differ from the float32 information-matrix solve.
 * - Published float32 coefficients must reproduce the binary64 log means on admitted rows
 *   within tolerance. Fitted means are evaluated from the published coefficients.
 * - The CPU accepts up to 64 predictors and drops the GPU row and graph-unrolling limits.
 *   Packed input lengths and iteration counts still fit in uint32.
 */
export function computeGlobalPoissonGLMOnCPU(
  input: CPUGlobalPoissonGLMInput,
  options: GlobalPoissonGLMOptions,
  id = GLOBAL_POISSON_GLM_ID
): CPUGlobalPoissonGLMResult {
  const {response, predictors, offset, mask, parameters} = input;
  const {predictorCount, maximumIterations = GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS} =
    options;
  const rowCount = response.length;
  const coefficientCount = predictorCount + 1;
  validateGlobalPoissonGLMOptions(id, options, rowCount, false);
  validateRequirement(
    id,
    (predictorCount === 0) === (predictors === undefined),
    'predictors must be supplied exactly when predictorCount is positive'
  );
  if (predictors !== undefined)
    validateViewLength(id, 'predictors', predictors, rowCount * predictorCount);
  if (offset !== undefined) validateViewLength(id, 'offset', offset, rowCount);
  if (mask !== undefined) validateViewLength(id, 'mask', mask, rowCount);
  validateViewLength(id, 'parameters', parameters, GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT);

  const fittedMeans = new Float32Array(rowCount).fill(NaN);
  const coefficients = new Float32Array(coefficientCount).fill(NaN);
  const eligible = new Uint8Array(rowCount);
  const designRow = new Float64Array(coefficientCount);
  const origin = new Float64Array(coefficientCount);
  const scale = new Float64Array(coefficientCount);
  scale[0] = 1;
  designRow[0] = 1;
  const loadPredictors = (row: number) => {
    for (let column = 1; column < coefficientCount; column++) {
      designRow[column] = predictors![row * predictorCount + column - 1];
    }
  };
  const loadScaledPredictors = (row: number) => {
    loadPredictors(row);
    for (let column = 1; column < coefficientCount; column++) {
      designRow[column] = (designRow[column] - origin[column]) / scale[column];
    }
  };
  const multiplyDesign = (vector: ArrayLike<number>) => {
    let value = vector[0];
    for (let column = 1; column < coefficientCount; column++) {
      value += designRow[column] * vector[column];
    }
    return value;
  };
  let validCount = 0;
  let invalidCount = 0;
  let responseSum = 0;
  let exposureSum = 0;
  for (let row = 0; row < rowCount; row++) {
    if (mask?.[row] === 0) continue;
    const observed = response[row];
    const offsetValue = offset?.[row] ?? 0;
    loadPredictors(row);
    const valid =
      Number.isInteger(observed) &&
      observed >= 0 &&
      observed <= GLOBAL_POISSON_GLM_MAXIMUM_RESPONSE &&
      Number.isFinite(offsetValue) &&
      Math.abs(offsetValue) <= GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_OFFSET &&
      designRow.every(
        value =>
          Number.isFinite(value) && Math.abs(value) <= GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_PREDICTOR
      );
    if (!valid) {
      invalidCount++;
      continue;
    }
    if (validCount === 0) origin.set(designRow);
    for (let column = 1; column < coefficientCount; column++) {
      scale[column] = Math.max(scale[column], Math.abs(designRow[column] - origin[column]));
    }
    eligible[row] = 1;
    validCount++;
    responseSum += observed;
    exposureSum += Math.exp(offsetValue);
  }

  const tolerance = parameters[0];
  let code: GlobalPoissonGLMStatusCode = GLOBAL_POISSON_GLM_STATUS.OK;
  if (
    !Number.isFinite(tolerance) ||
    tolerance < Math.fround(GLOBAL_POISSON_GLM_MINIMUM_TOLERANCE) ||
    tolerance > Math.fround(GLOBAL_POISSON_GLM_MAXIMUM_TOLERANCE)
  ) {
    code = GLOBAL_POISSON_GLM_STATUS.INVALID_PARAMETERS;
  } else if (validCount === 0) {
    code = GLOBAL_POISSON_GLM_STATUS.NO_USABLE_ROWS;
  } else if (validCount < coefficientCount) {
    code = GLOBAL_POISSON_GLM_STATUS.RANK_DEFICIENT;
  } else if (responseSum === 0) {
    code = GLOBAL_POISSON_GLM_STATUS.ZERO_RESPONSE;
  } else if (scale.some(value => value === 0)) {
    code = GLOBAL_POISSON_GLM_STATUS.RANK_DEFICIENT;
  }

  const estimate = new Float64Array(coefficientCount);
  if (code === GLOBAL_POISSON_GLM_STATUS.OK)
    estimate[0] = Math.log(responseSum) - Math.log(exposureSum);
  const linearAt = (row: number) => multiplyDesign(estimate) + (offset?.[row] ?? 0);
  const upper = Array.from({length: coefficientCount}, () =>
    new Array<number>(coefficientCount).fill(0)
  );
  const projected = new Array<number>(coefficientCount).fill(0);
  const weightedRow = new Float64Array(coefficientCount);
  let iterationCount = 0;
  let converged = false;
  let useDescendingWeightOrder = false;

  while (code === GLOBAL_POISSON_GLM_STATUS.OK) {
    const update = !converged && iterationCount < maximumIterations;
    let orderedRows: number[] | undefined;
    if (useDescendingWeightOrder) {
      const logMeans = new Float64Array(rowCount);
      orderedRows = [];
      for (let row = 0; row < rowCount; row++) {
        if (!eligible[row]) continue;
        loadScaledPredictors(row);
        logMeans[row] = linearAt(row);
        orderedRows.push(row);
      }
      orderedRows.sort((left, right) => logMeans[right] - logMeans[left]);
    }
    projected.fill(0);
    for (const factorRow of upper) factorRow.fill(0);
    const factorRowCount = orderedRows?.length ?? rowCount;
    for (let position = 0; position < factorRowCount; position++) {
      const row = orderedRows?.[position] ?? position;
      if (!eligible[row]) continue;
      loadScaledPredictors(row);
      const linear = linearAt(row);
      if (
        !Number.isFinite(linear) ||
        Math.abs(linear) > GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN
      ) {
        code = GLOBAL_POISSON_GLM_STATUS.NUMERICAL_FAILURE;
        break;
      }
      const mean = Math.exp(linear);
      const weightRoot = Math.sqrt(mean);
      for (let column = 0; column < coefficientCount; column++) {
        weightedRow[column] = designRow[column] * weightRoot;
      }
      // Fold the weighted least-squares row into a square QR factor with Givens rotations.
      // (sqrt(mean) X)ᵀ ((y - mean) / sqrt(mean)) is the Poisson score.
      let right = update ? (response[row] - mean) / weightRoot : 0;
      for (let column = 0; column < coefficientCount; column++) {
        const incoming = weightedRow[column];
        if (incoming === 0) continue;
        const factorRow = upper[column];
        const diagonal = Math.hypot(factorRow[column], incoming);
        const cosine = factorRow[column] / diagonal;
        const sine = incoming / diagonal;
        factorRow[column] = diagonal;
        for (let other = column + 1; other < coefficientCount; other++) {
          const previous = factorRow[other];
          factorRow[other] = cosine * previous + sine * weightedRow[other];
          weightedRow[other] = cosine * weightedRow[other] - sine * previous;
        }
        const previousRight = projected[column];
        projected[column] = cosine * previousRight + sine * right;
        right = cosine * right - sine * previousRight;
      }
    }
    if (code !== GLOBAL_POISSON_GLM_STATUS.OK) break;
    // An orthogonal row transform preserves singular values. Test the small factor directly
    // so forming a Gram matrix cannot square the condition number or create spurious rank.
    const [minimum, maximum] = getCPURegressionSingularValueRange(upper);
    if (!(minimum > Math.max(64, validCount) * Number.EPSILON * maximum)) {
      code = GLOBAL_POISSON_GLM_STATUS.RANK_DEFICIENT;
      break;
    }
    if (!update) break;
    // When the information condition number reaches the binary64 rounding limit,
    // start the rotations with the strongest rows to retain weak score contributions.
    if (!useDescendingWeightOrder && minimum <= Math.sqrt(Number.EPSILON) * maximum) {
      useDescendingWeightOrder = true;
      continue;
    }

    const direction = fitCPURegressionWithQR(upper, projected)?.estimate;
    if (direction === undefined) {
      code = GLOBAL_POISSON_GLM_STATUS.NUMERICAL_FAILURE;
      break;
    }
    let maximumChange = 0;
    for (let row = 0; row < rowCount; row++) {
      if (!eligible[row]) continue;
      loadScaledPredictors(row);
      maximumChange = Math.max(maximumChange, Math.abs(multiplyDesign(direction)));
    }
    if (!Number.isFinite(maximumChange)) {
      code = GLOBAL_POISSON_GLM_STATUS.NUMERICAL_FAILURE;
      break;
    }
    const step = 1 / Math.max(1, maximumChange);
    for (let column = 0; column < coefficientCount; column++)
      estimate[column] += step * direction[column];
    iterationCount++;
    converged = maximumChange <= tolerance;
  }

  if (code === GLOBAL_POISSON_GLM_STATUS.OK) {
    let intercept = estimate[0];
    for (let column = 1; column < coefficientCount; column++) {
      const slope = estimate[column] / scale[column];
      intercept -= origin[column] * slope;
      coefficients[column] = slope;
    }
    coefficients[0] = intercept;
    if (!coefficients.every(Number.isFinite)) code = GLOBAL_POISSON_GLM_STATUS.NUMERICAL_FAILURE;
    for (let row = 0; row < rowCount && code === GLOBAL_POISSON_GLM_STATUS.OK; row++) {
      if (!eligible[row]) continue;
      loadScaledPredictors(row);
      const fittedLinear = linearAt(row);
      loadPredictors(row);
      const publishedLinear = multiplyDesign(coefficients) + (offset?.[row] ?? 0);
      if (
        Math.abs(publishedLinear - fittedLinear) > tolerance ||
        Math.abs(publishedLinear) > GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN
      ) {
        code = GLOBAL_POISSON_GLM_STATUS.COEFFICIENT_PRECISION_LOSS;
      } else {
        fittedMeans[row] = Math.exp(publishedLinear);
      }
    }
  }
  const usable = code === GLOBAL_POISSON_GLM_STATUS.OK;
  if (!usable) {
    coefficients.fill(NaN);
    fittedMeans.fill(NaN);
  }
  return {
    fittedMeans,
    coefficients,
    validity: Uint32Array.of(Number(usable)),
    code: Uint32Array.of(code),
    validCount: Uint32Array.of(validCount),
    invalidCount: Uint32Array.of(invalidCount),
    iterationCount: Uint32Array.of(iterationCount),
    converged: Uint32Array.of(Number(usable && converged)),
    iterationLimitReached: Uint32Array.of(Number(usable && !converged))
  };
}

/** Binary64 implementation of the same GPUGraph operation, with float32 graph vectors. */
export class CPUGlobalPoissonGLMOperation extends CPUAnalysisOperation {
  constructor(props: GlobalPoissonGLMOperationProps) {
    const {id, inputs, outputNames, outputs, rowCount, shape} = getGlobalPoissonGLMOperationPorts(
      props,
      false
    );
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: values}) {
        const response = getCPUOperationFloat32Rows(id, values, 'response');
        validateViewLength(id, 'response', response, rowCount);
        const result = computeGlobalPoissonGLMOnCPU(
          {
            response,
            predictors:
              inputs.predictors === undefined
                ? undefined
                : getCPUOperationFloat32Rows(id, values, 'predictors'),
            offset:
              inputs.offset === undefined
                ? undefined
                : getCPUOperationFloat32Rows(id, values, 'offset'),
            mask:
              inputs.mask === undefined ? undefined : getCPUOperationUint32Rows(id, values, 'mask'),
            parameters: getCPUOperationFloat32Rows(id, values, 'parameters')
          },
          shape,
          id
        );
        return Object.fromEntries(
          Object.entries(outputNames).map(([port, value]) => [
            value,
            result[port as keyof CPUGlobalPoissonGLMResult]
          ])
        );
      }
    });
  }
}
